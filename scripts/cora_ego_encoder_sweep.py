"""Cora ego collection, stage 2: encoder-only comparison of node features on the VALIDATION ego networks.

Usage (from the repository root, on the GPU laptop; resumable - re-run the same command after a crash):
    python scripts/cora_ego_encoder_sweep.py --split <run dir of cora_ego_split.py>/ego_split.npz
        [--config configs/hypstab/cora_ego.toml] [--run-dir artifacts/hypstab_runs/cora_ego_encoder_sweep]
        [--set section.key=value ...] [--smoke] [--zip] [--log-every 100]

Candidates (students 2026-12-09 19:01): features "laplacian_degree" vs "laplacian_degree_centre" x pe_dim 2 / 4 / 8.
Two stages as PROTEINS: every variant once (replicate 0), then replicates 1 .. replicates - 1 for the
encoder_sweep.finalists best. Every variant and replicate is trained on the same complete TRAIN ego networks and
scored on the SAME hidden validation edges / non-edges (encoder_validation.task_seed): primary share
encoder_validation.hidden_fraction (30%, early stopping + choice), report_fractions (10%) scored afterwards with the
chosen epoch's model. Features are always computed from the visible edges. The TEST ego networks are never passed to
any function here (the split file is loaded and its test part dropped at once).

The split file must come from scripts/cora_ego_split.py with the same [ego] / [split] values as this config (checked
against the config.toml saved next to it) and must pass the leakage audit again.

Saves in the run directory: config.toml, run_info.json, split_check.json (split file SHA-256, graph counts, audit),
references.json (common neighbours, Adamic-Adar, spectral, centre, centre_disconnected on the same pairs, per share), variants/<name>/
{encoder.pt, history.json, pair_scores.npz, result.json} (result.json = done marker), sweep_summary.csv,
sweep_overview.json (per variant: mean / min / max over replicates; "bootstrap": graph-level 95% intervals of every
AUC and of every variant's paired difference to spectral, centre and centre_disconnected, per share).
--smoke: 40 train / 10 validation graphs, 5 epochs, pe_dims [2], 2 replicates for 1 finalist (3 trainings).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import tomllib

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.cora_ego import (  # noqa: E402
    REFERENCE_NAMES, assert_no_leakage, bootstrap_aucs, cora_ego_config_from_dict, cora_ego_config_to_toml,
    encoder_pair_scores, load_pair_scores, load_split, pooled_auc, reference_pair_scores, save_pair_scores,
    to_collection_graphs, variant_config, variant_name)
from hypstab.collection.encoder import train_collection_encoder  # noqa: E402
from hypstab.collection.proteins import choose_finalists  # noqa: E402
from hypstab.runinfo import resolve_device, run_info, seed_everything  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "artifacts" / "hypstab_runs" / "cora_ego_encoder_sweep"


def open_run(config, run_dir: Path) -> torch.device:
    text = cora_ego_config_to_toml(config)
    saved = run_dir / "config.toml"
    if saved.exists():
        if saved.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{run_dir} holds a run with a DIFFERENT config; use another --run-dir")
        print(f"[sweep] resuming {run_dir}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        saved.write_text(text, encoding="utf-8")
    device = resolve_device(config.run.device)
    seed_everything(config.run.seed)
    (run_dir / "run_info.json").write_text(json.dumps(run_info(device), indent=2), encoding="utf-8")
    return device


def load_checked_split(path: Path, config) -> tuple[list, list, dict]:
    """(train, validation) ego graphs; the test part is dropped here. Checks the split's own config and leakage."""
    saved_config = path.parent / "config.toml"
    if not saved_config.exists():
        raise SystemExit(f"{saved_config} not found: the split file must stay in its cora_ego_split.py run dir")
    with saved_config.open("rb") as handle:
        saved = tomllib.load(handle)
    for section in ("ego", "split"):
        ours = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(getattr(config, section)).items()}
        if saved.get(section) != ours:
            raise SystemExit(f"[{section}] of {saved_config} differs from this config: {saved.get(section)} vs {ours}")
    split = load_split(path)
    audit = assert_no_leakage(split)
    check = {"split_file": str(path), "split_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "train_graphs": len(split.train), "validation_graphs": len(split.validation),
             "test_graphs_not_used": len(split.test), "leakage_audit": audit}
    train, validation = split.train, split.validation
    del split                                  # the test ego networks go no further
    return train, validation, check


def overview(rows: list[dict], references: dict, finalists: list[tuple[str, int]], fractions: list[float]) -> dict:
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["feature_mode"], row["pe_dim"]), []).append(row)
    table = []
    for (mode, pe), members in sorted(groups.items()):
        entry = {"feature_mode": mode, "pe_dim": pe, "finalist": (mode, pe) in finalists, "replicates": len(members)}
        for fraction in fractions:
            values = [m[f"auc_{fraction}"] for m in members]
            entry[f"auc_{fraction}"] = {"mean": float(np.mean(values)), "min": float(np.min(values)),
                                        "max": float(np.max(values))}
        table.append(entry)
    primary = f"auc_{fractions[0]}"
    best = max((r for r in table if r["finalist"]), key=lambda r: r[primary]["mean"])
    return {"variants": table, "finalists": [list(f) for f in finalists], "best_by_mean_primary": best,
            "primary_fraction": fractions[0], "references": references}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--zip", action="store_true", help="also write <run dir>.zip next to the run dir")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        raw = apply_overrides(tomllib.load(handle), args.overrides)
    if args.smoke:
        raw["encoder"]["max_epochs"] = 5
        raw["encoder_sweep"]["pe_dims"] = [2]
        raw["encoder_sweep"]["replicates"] = 2
        raw["encoder_sweep"]["finalists"] = 1
    config = cora_ego_config_from_dict(raw)
    run_dir = Path(args.run_dir) if args.run_dir else (DEFAULT_RUN_DIR.with_name(DEFAULT_RUN_DIR.name + "_smoke")
                                                       if args.smoke else DEFAULT_RUN_DIR)
    device = open_run(config, run_dir)
    train_ego, validation_ego, check = load_checked_split(Path(args.split), config)
    (run_dir / "split_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    train, validation = to_collection_graphs(train_ego), to_collection_graphs(validation_ego)
    if args.smoke:
        train, validation = train[:40], validation[:10]
    print(f"[sweep] run dir {run_dir} device {device}; train {len(train)} validation {len(validation)} "
          f"(test graphs not used); split sha256 {check['split_sha256'][:16]}", flush=True)

    ev = config.encoder_validation
    fractions = [ev.hidden_fraction] + list(ev.report_fractions)
    reference_scores = {f: reference_pair_scores(validation, f, ev.task_seed) for f in fractions}
    references = {str(f): {name: pooled_auc(reference_scores[f][name]) for name in REFERENCE_NAMES}
                  for f in fractions}
    (run_dir / "references.json").write_text(json.dumps(references, indent=2), encoding="utf-8")
    print(f"[sweep] references {references}", flush=True)

    def run_variant(mode: str, pe_dim: int, replicate: int) -> dict:
        name = variant_name(mode, pe_dim, replicate)
        out = run_dir / "variants" / name
        done = out / "result.json"
        if done.exists():
            row = json.loads(done.read_text(encoding="utf-8"))
            print(f"[sweep] {name} done before: {row['best_val_auc']:.4f}", flush=True)
            return row
        out.mkdir(parents=True, exist_ok=True)
        cfg = variant_config(config, mode, pe_dim, replicate)
        start = time.time()
        result = train_collection_encoder(train, validation, cfg, device, log_every=args.log_every,
                                          task_seed=ev.task_seed)
        torch.save(result.model.state_dict(), out / "encoder.pt")
        (out / "history.json").write_text(json.dumps(result.history), encoding="utf-8")
        row = {"variant": name, "feature_mode": mode, "pe_dim": pe_dim, "replicate": replicate,
               "encoder_seed": cfg.encoder.seed, "best_val_auc": result.history["best_val_auc"],
               "best_epoch": result.history["best_epoch"], "epochs_run": result.history["epochs_run"],
               "seconds": round(time.time() - start, 1)}
        scores = {f: encoder_pair_scores(result.model, validation, f, ev.task_seed, cfg, device) for f in fractions}
        save_pair_scores(out / "pair_scores.npz", scores)
        for fraction in fractions:
            row[f"auc_{fraction}"] = pooled_auc(scores[fraction])
        done.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(f"[sweep] {name}: " + ", ".join(f"AUC {f:.0%} {row[f'auc_{f}']:.4f}" for f in fractions)
              + f" (best epoch {row['best_epoch']}, {row['seconds']} s)", flush=True)
        return row

    sweep = config.encoder_sweep
    print("[sweep] stage 1: every variant once", flush=True)
    stage_one = [run_variant(mode, pe_dim, 0) for mode in sweep.feature_modes for pe_dim in sweep.pe_dims]
    finalists = choose_finalists(stage_one, sweep.finalists)
    (run_dir / "finalists.json").write_text(json.dumps(finalists), encoding="utf-8")
    print(f"[sweep] stage 2: replicates 1 .. {sweep.replicates - 1} for finalists {finalists}", flush=True)
    rows = list(stage_one)
    for mode, pe_dim in finalists:
        rows += [run_variant(mode, pe_dim, r) for r in range(1, sweep.replicates)]

    with (run_dir / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = overview(rows, references, finalists, fractions)
    sweep_cfg = config.encoder_sweep
    result["bootstrap"] = {}
    for fraction in fractions:
        methods = {row["variant"]: load_pair_scores(run_dir / "variants" / row["variant"] / "pair_scores.npz",
                                                    [fraction])[fraction] for row in rows}
        methods.update(reference_scores[fraction])
        result["bootstrap"][str(fraction)] = bootstrap_aucs(methods, ("spectral", "centre", "centre_disconnected", "degree_sum"),
                                                            sweep_cfg.bootstrap_samples, sweep_cfg.bootstrap_seed)
    (run_dir / "sweep_overview.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[sweep] best by mean (primary {fractions[0]:.0%}) {result['best_by_mean_primary']}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[sweep] zip {archive}", flush=True)
    return result


if __name__ == "__main__":
    main()
