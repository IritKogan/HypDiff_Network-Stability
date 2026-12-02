"""Decision 16 item 2 (module 3): encoder-only comparison of node features on the PROTEINS validation graphs.

Usage (from the repository root, on the GPU laptop; resumable - re-run the same command after a crash):
    python scripts/proteins_encoder_sweep.py [--config configs/hypstab/proteins_collection.toml]
        [--run-dir artifacts/hypstab_runs/proteins_encoder_sweep] [--set section.key=value ...] [--smoke] [--zip]
        [--log-every 100]

Two stages (students 2026-12-02): stage 1 trains every (feature mode, pe_dim) once (replicate 0); stage 2 trains
replicates 1 .. replicates - 1 only for the encoder_sweep.finalists best of stage 1 (validation AUC). All variants
use the same data, split and hidden validation edges (paired); the choice = best mean over a finalist's replicates. Only train graphs (complete) are used for training and only validation graphs
for early stopping / the score; test graphs are never read. k (communities) plays no role here: the encoder is
chosen before the diffusion stage.

Saves in the run directory: config.toml, run_info.json, proteins_summary.json, references.json (common neighbours,
Adamic-Adar, spectral on the same validation task), variants/<name>/{encoder.pt, history.json, result.json}
(result.json = done marker), sweep_summary.csv (one row per variant), sweep_overview.json (per feature mode and
pe_dim: mean / min / max of the best validation AUC over replicates, the best variant, references).
--smoke: 40 train / 10 validation graphs, 5 epochs, pe_dims [2], 2 replicates for 1 finalist (3 trainings)
-> checks both stages in ~1 min.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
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

from hypstab.collection.encoder import train_collection_encoder  # noqa: E402
from hypstab.collection.proteins import (  # noqa: E402
    choose_finalists,
    filter_graphs,
    load_proteins,
    proteins_config_from_dict,
    proteins_config_to_toml,
    proteins_reference_aucs,
    proteins_summary,
    save_proteins,
    variant_config,
    variant_name,
)
from hypstab.collection.data import split_graphs  # noqa: E402
from hypstab.runinfo import resolve_device, run_info, seed_everything  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "artifacts" / "hypstab_runs" / "proteins_encoder_sweep"


def open_run(config, run_dir: Path) -> torch.device:
    """New run: save config + run info. Existing run (resume): the saved config must be identical."""
    text = proteins_config_to_toml(config)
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


def overview(rows: list[dict], references: dict, finalists: list[tuple[str, int]]) -> dict:
    """Per (mode, pe_dim): mean / min / max over its replicates. The choice = the best MEAN among the finalists (only
    they have every replicate; a non-finalist has one value and is shown for reference)."""
    groups: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        groups.setdefault((row["feature_mode"], row["pe_dim"]), []).append(row["best_val_auc"])
    table = [{"feature_mode": mode, "pe_dim": pe, "finalist": (mode, pe) in finalists, "replicates": len(v),
              "mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
             for (mode, pe), v in sorted(groups.items())]
    best = max((r for r in table if r["finalist"]), key=lambda r: r["mean"])
    return {"variants": table, "finalists": [list(f) for f in finalists], "best_by_mean": best,
            "references": references}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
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
        raw["encoder_sweep"]["replicates"] = 2          # exercises stage 2: 2 variants + 1 more for the finalist
        raw["encoder_sweep"]["finalists"] = 1
    config = proteins_config_from_dict(raw)
    run_dir = Path(args.run_dir) if args.run_dir else (DEFAULT_RUN_DIR.with_name(DEFAULT_RUN_DIR.name + "_smoke")
                                                       if args.smoke else DEFAULT_RUN_DIR)
    device = open_run(config, run_dir)
    print(f"[sweep] run dir {run_dir} device {device}", flush=True)

    graphs = load_proteins(config.data, REPO_ROOT)
    filtered = filter_graphs(graphs, config.data)
    kept, excluded = filtered.kept, filtered.excluded_by_size
    if len(kept) != config.data.expected_kept_graphs:
        raise SystemExit(f"{len(kept)} graphs kept, config expects {config.data.expected_kept_graphs}")
    split = split_graphs(len(kept), config.split)
    save_proteins(run_dir / "proteins.npz", kept, excluded, split, filtered.excluded_complete)
    (run_dir / "proteins_summary.json").write_text(json.dumps(proteins_summary(graphs, kept, split,
                                excluded_complete=filtered.excluded_complete), indent=2),
                                                   encoding="utf-8")
    train = [kept[i] for i in split.train]
    validation = [kept[i] for i in split.validation]
    if args.smoke:
        train, validation = train[:40], validation[:10]
    print(f"[sweep] train graphs {len(train)} validation graphs {len(validation)} (test graphs not used)", flush=True)

    references = proteins_reference_aucs(validation, config.encoder_validation.hidden_fraction, config.encoder.seed)
    (run_dir / "references.json").write_text(json.dumps(references, indent=2), encoding="utf-8")
    print(f"[sweep] references {references}", flush=True)

    sweep = config.encoder_sweep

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
        result = train_collection_encoder(train, validation, cfg, device, log_every=args.log_every)
        torch.save(result.model.state_dict(), out / "encoder.pt")
        (out / "history.json").write_text(json.dumps(result.history), encoding="utf-8")
        row = {"variant": name, "feature_mode": mode, "pe_dim": pe_dim, "replicate": replicate,
               "encoder_seed": cfg.encoder.seed, "best_val_auc": result.history["best_val_auc"],
               "best_epoch": result.history["best_epoch"], "epochs_run": result.history["epochs_run"],
               "seconds": round(time.time() - start, 1)}
        done.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(f"[sweep] {name}: best val AUC {row['best_val_auc']:.4f} at epoch {row['best_epoch']} "
              f"({row['seconds']} s)", flush=True)
        return row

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
    result = overview(rows, references, finalists)
    (run_dir / "sweep_overview.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[sweep] overview {json.dumps(result['variants'])}", flush=True)
    print(f"[sweep] best by mean {result['best_by_mean']}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[sweep] zip {archive}", flush=True)
    return result


if __name__ == "__main__":
    main()
