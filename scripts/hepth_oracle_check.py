"""HepTh: oracle_target check BEFORE the diffusion pilot (second chat 2026-12-14). No communities, no denoiser.

oracle_target = the frozen encoder applied to the TARGET graph (visible edges + the centre's own removed citations
inside its neighbourhood), decoded with its Fermi-Dirac decoder on the centre's candidates. It USES THE HIDDEN EDGES:
it measures how good the diffusion's training target is for the recovery task (a reference, never a method).
Compared on the SAME examples / candidates / k with the encoder on the damaged graph, Adamic-Adar, common neighbours
and random, separately per attack, per window and per neighbourhood size. Never reads a test window.

Usage (from the repository root):
    python scripts/hepth_oracle_check.py --config configs/hypstab/hepth_diffusion.toml --encoder-run DIR
        [--edges PATH] [--out DIR] [--set section.key=value ...]
Settings: [oracle_check] of the diffusion config (groups, level, centres_per_damage, size_bins). Saves in --out:
config_diffusion.toml, config_base.toml, run_info.json, examples.json, oracle_rows.csv (one row per example and
method), oracle_summary.csv (recovery per group / method / attack: all, per window, per size bin), oracle_paired.json
(oracle_target minus adamic_adar / encoder per window), oracle_check.json (times, memory; written LAST).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from hypstab.collection import hepth as H  # noqa: E402
from hypstab.collection import hepth_diffusion as HD  # noqa: E402
from hypstab.collection import hepth_encoder as HE  # noqa: E402
from hypstab.runinfo import git_info, library_versions, resolve_device  # noqa: E402

_spec = importlib.util.spec_from_file_location("hepth_encoder_script", REPO_ROOT / "scripts" / "hepth_encoder.py")
ES = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ES)


def check_config(base: H.HepthConfig, level: float, centres: int) -> H.HepthConfig:
    """The encoder run's config restricted to ONE level and ``centres`` per damage. The damage order of a series
    does not depend on the levels (one permutation per window / attack / series), so the 30 % damage and the centre
    draw seeds are those of the full run at that level."""
    et = dataclasses.replace(base.encoder_training, report_levels=(level,), primary_level=level,
                             max_centres_per_damage=centres, val_max_centres_per_damage=centres)
    return dataclasses.replace(base, damage=dataclasses.replace(base.damage, levels=(level,)), encoder_training=et)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--encoder-run", required=True)
    parser.add_argument("--edges")
    parser.add_argument("--out")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import hashlib
    import tomllib
    import pandas as pd
    log = lambda m: print(m, flush=True)                                      # noqa: E731
    enc_run = Path(args.encoder_run)
    base_raw = tomllib.loads((enc_run / "config.toml").read_text(encoding="utf-8"))
    if args.edges:
        base_raw["data"]["edges_path"] = args.edges
    base = H.hepth_config_from_dict(base_raw)
    cfg = HD.pilot_config_from_dict(ES.apply_overrides(tomllib.loads(Path(args.config).read_text(encoding="utf-8")),
                                                       args.set))
    cfg.check_against(base)
    oc = cfg.oracle_check
    out = Path(args.out or Path(base.run.output_root) / f"{base.run.name}_oracle_check")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "oracle_check.json").exists():
        raise SystemExit(f"{out} holds a finished check; choose another --out")
    data_sha = hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest()
    if json.loads((enc_run / "run_info.json").read_text(encoding="utf-8")).get("data_sha256") != data_sha:
        raise SystemExit("the encoder run was trained on another data file (SHA-256 differs)")
    device = resolve_device(base.run.device)
    ES.atomic_write_text(out / "config_diffusion.toml", HD.pilot_config_to_toml(cfg))
    ES.atomic_write_text(out / "config_base.toml", H.hepth_config_to_toml(base))
    ES.atomic_write_text(out / "run_info.json", json.dumps({
        "git": git_info(), "versions": library_versions(), "device": str(device), "argv": sys.argv,
        "data_sha256": data_sha, "code_state": ES.code_state(),
        "encoder_run": {"path": str(enc_run), "encoder_sha256": ES.file_sha256(enc_run / "encoder.pt"),
                        "config_sha256": ES.file_sha256(enc_run / "config.toml")}}, indent=2))

    started = time.time()
    check = check_config(base, oc.level, oc.centres_per_damage)
    cit = H.load_hepth(check.data)
    split = H.chronological_split(cit.month, check.split)
    sets, stats = {}, {}
    for group in oc.groups:
        g, holdout = ("validation", True) if group == "holdout" else (group, False)
        sets[group], stats[group] = HE.build_examples(cit, split, check, g, holdout=holdout)
        log(f"[oracle check] {group}: {len(sets[group])} examples ({time.time() - started:.0f} s)")
    ES.atomic_write_text(out / "examples.json", json.dumps(stats, indent=2, default=float))

    from hypstab.training.autoencoder import build_autoencoder
    first = next(iter(sets.values()))[0]
    model = build_autoencoder(first.features.shape[1], check).to(device)
    model.load_state_dict(torch.load(enc_run / "encoder.pt", map_location="cpu", weights_only=True))
    model.eval()
    et = check.encoder_training
    rows, seconds = [], {}
    for group, exs in sets.items():
        t0 = time.time()
        methods = {
            "encoder": lambda: HE.model_scores(model, exs, check, device, et.batch_max_nodes),
            "oracle_target": lambda: HD.oracle_scores(model, exs, check, device, et.batch_max_nodes),
            "adamic_adar": lambda: [HE.adamic_adar(e.ex, "adamic_adar") for e in exs],
            "common_neighbours": lambda: [HE.adamic_adar(e.ex, "common_neighbours") for e in exs],
            "random": lambda: [np.zeros(len(e.ex.candidates)) for e in exs]}
        for name, scores in methods.items():
            t1 = time.time()
            part = HE.evaluate(exs, scores(), et.tie_seed, name)
            for r, e in zip(part, exs):
                r.update(group=group, nodes=int(len(e.ex.nodes)))
                r.pop("added_keys")
            rows += part
            seconds[f"{group}|{name}"] = time.time() - t1
        log(f"[oracle check] {group}: 5 methods scored ({time.time() - t0:.0f} s)")
    pd.DataFrame(rows).to_csv(out / "oracle_rows.csv", index=False)
    summary = HD.oracle_summary(rows, sets, oc.size_bins)
    pd.DataFrame(summary).to_csv(out / "oracle_summary.csv", index=False)
    paired = {}
    for group in sets:
        gr = [r for r in rows if r["group"] == group]
        paired[group] = {f"oracle_target minus {b}": HE.paired_by_window(gr, "oracle_target", b)
                         for b in ("adamic_adar", "encoder")}
    ES.atomic_write_text(out / "oracle_paired.json", json.dumps(paired, indent=2, default=float))
    for s in summary:
        if s["split"] == "all":
            log(f"{s['group']:<10} {s['attack']:<13} {s['method']:<17} recovery {s['recovery_expected']:.3f} "
                f"(realised {s['recovery_realised']:.3f}) examples {s['examples']} removed {s['removed']}")
    for group, block in paired.items():
        for comparison, values in block.items():
            for key, v in values.items():
                log(f"PAIRED {group} {comparison} {key}: {v['pooled_difference']:+.3f} "
                    f"(higher in {v['windows_a_higher']}/{v['windows']} windows)")
    ES.atomic_write_text(out / "oracle_check.json", json.dumps(
        {"seconds_total": time.time() - started, "seconds_scoring": seconds, "peak_rss_mb": ES.peak_rss_mb(),
         "examples": {g: len(v) for g, v in sets.items()}}, indent=2))
    log(f"done -> {out} ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
