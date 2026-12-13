"""HepTh pilot: train the encoder for the recovery task and compare it with simple baselines on VALIDATION windows.

Usage (from the repository root):
    python scripts/hepth_encoder.py --config configs/hypstab/hepth.toml [--edges PATH] [--run-dir DIR]
        [--smoke]                       the LAST 3 training windows, 1 validation window, 10 centres per damage, 3 epochs
        [--resume]                      continue an interrupted run from its checkpoint.pt (same config required)
        [--set section.key=value ...]   override config values (TOML syntax); saved in the run's config.toml

Never reads a test window. Saves in the run directory: config.toml, run_info.json, examples.json (counts, coverage,
examples without a covered positive), history.csv (per epoch: train loss, 30 % validation recovery, mean AUC inside
centres), encoder.pt (best epoch), evaluation_holdout.csv (the same on validation series never used for early stopping: holdout_val_series),
evaluation.csv (one row per validation example and method: m, covered, k,
expected hits, realised hits, neutral pairs added, AUC), repairs.npz (the pairs every realised repair added),
pe.csv (per removed citation; never-removed citations are absent = "not measured"), summary.json (per method /
attack / level: pooled recovery over all removed citations, per-window recovery, coverage, neutral pairs added).
Methods: encoder (this run), adamic_adar, common_neighbours, random (all candidates tied) - same examples, same
candidates, same k.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from hypstab.collection import hepth as H  # noqa: E402
from hypstab.collection import hepth_encoder as HE  # noqa: E402
from hypstab.runinfo import git_info, library_versions, resolve_device  # noqa: E402


def apply_overrides(raw: dict, items: list[str]) -> dict:
    import tomllib
    for item in items:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        raw.setdefault(section, {})[name] = tomllib.loads(f"v = {value}")["v"]
    return raw


def code_state() -> dict:
    """Commit, the porcelain status lines and the SHA-256 of `git diff HEAD` (changes to TRACKED files), so a run
    records exactly which code ran; untracked files (e.g. the data file) are listed but do not change the hash."""
    import hashlib
    import subprocess

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
                                  check=True).stdout
        except Exception:
            return None
    diff = git("diff", "HEAD")
    status = git("status", "--porcelain")
    return {"commit": (git("rev-parse", "HEAD") or "").strip() or None,
            "status_lines": None if status is None else status.splitlines(),
            "tracked_changes_sha256": None if diff is None else hashlib.sha256(diff.encode()).hexdigest(),
            "tracked_changes": bool(diff.strip()) if diff is not None else None}


def _rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20)
    except Exception:
        try:
            import os
            with open("/proc/self/statm") as handle:
                return round(int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20)
        except Exception:
            return None


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    keys = sorted({(r["method"], r["attack"], r["level"]) for r in rows})
    for method, attack, level in keys:
        sel = [r for r in rows if (r["method"], r["attack"], r["level"]) == (method, attack, level)]
        removed = sum(r["m"] for r in sel)
        windows = sorted({r["window"] for r in sel})
        per_window = {int(w): sum(r["expected_hits"] for r in sel if r["window"] == w)
                      / max(sum(r["m"] for r in sel if r["window"] == w), 1) for w in windows}
        aucs = [r["auc_in_centre"] for r in sel if not np.isnan(r["auc_in_centre"])]
        out[f"{method}|{attack}|{level}"] = {
            "examples": len(sel), "removed": removed,
            "recovery_expected": sum(r["expected_hits"] for r in sel) / max(removed, 1),
            "recovery_realised": sum(r["realised_hits"] for r in sel) / max(removed, 1),
            "coverage": sum(r["covered"] for r in sel) / max(removed, 1),
            "neutral_added": int(sum(r["neutral_added"] for r in sel)),
            "auc_in_centre_mean": float(np.mean(aucs)) if aucs else None,
            "recovery_per_window": per_window}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--edges")
    parser.add_argument("--run-dir")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import tomllib
    import pandas as pd
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.edges:
        raw["data"]["edges_path"] = args.edges
    if args.smoke:
        raw["encoder"]["max_epochs"], raw["encoder"]["patience"] = 3, 2
    config = H.hepth_config_from_dict(apply_overrides(raw, args.set))
    run_dir = Path(args.run_dir or Path(config.run.output_root) / f"{config.run.name}_encoder{'_smoke' if args.smoke else ''}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "encoder.pt").exists():
        raise SystemExit(f"{run_dir} already holds a trained encoder; choose another --run-dir")
    import hashlib
    data_sha = hashlib.sha256(Path(config.data.edges_path).read_bytes()).hexdigest()
    toml_text = H.hepth_config_to_toml(config)
    device = resolve_device(config.run.device)
    info = {"git": git_info(), "versions": library_versions(), "device": str(device), "smoke": args.smoke,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "argv": sys.argv,
            "data_sha256": data_sha, "code_state": code_state()}
    if args.resume:
        # every check BEFORE anything is written: the interrupted run's records are never overwritten
        if not (run_dir / "checkpoint.pt").exists():
            raise SystemExit(f"--resume: no checkpoint.pt in {run_dir}")
        if (run_dir / "config.toml").read_text(encoding="utf-8") != toml_text:
            raise SystemExit("--resume: the config differs from the interrupted run's config.toml")
        first = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        if first.get("data_sha256") != data_sha:
            raise SystemExit("--resume: the data file differs from the interrupted run's (SHA-256)")
        before, now = first.get("code_state") or {}, info["code_state"]
        if (before.get("commit"), before.get("tracked_changes_sha256")) != (now["commit"], now["tracked_changes_sha256"]):
            raise SystemExit("--resume: the code differs from the interrupted run's (commit or uncommitted changes to "
                             f"tracked files): before {before.get('commit')} / {before.get('tracked_changes_sha256')}, "
                             f"now {now['commit']} / {now['tracked_changes_sha256']}")
        number = len(list(run_dir.glob("run_info_resume_*.json"))) + 1
        (run_dir / f"run_info_resume_{number}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    else:
        if (run_dir / "checkpoint.pt").exists():
            raise SystemExit(f"{run_dir} holds an interrupted run; use --resume or another --run-dir")
        (run_dir / "config.toml").write_text(toml_text, encoding="utf-8")
        (run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    start = time.time()
    cit = H.load_hepth(config.data)
    split = H.chronological_split(cit.month, config.split)
    limits = dict(limit_windows=3, centre_cap=10) if args.smoke else {}
    train_ex, train_stats = HE.build_examples(cit, split, config, "train", **limits)
    limits_val = dict(limit_windows=1, centre_cap=10) if args.smoke else {}
    val_ex, val_stats = HE.build_examples(cit, split, config, "validation", **limits_val)
    stats = {"data": {"path": config.data.edges_path, "sha256": data_sha,
                      "source": "SNAP cit-HepTh (https://snap.stanford.edu/data/cit-HepTh.html)"},
             "citations": cit.stats, "split": vars(split), "train_first_year": config.encoder_training.train_first_year,
             "train": train_stats, "validation": val_stats, "seconds_to_build": time.time() - start,
             "process_rss_mb_after_build": _rss_mb()}
    (run_dir / "examples.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"examples: train {train_stats['examples']} (without covered positive "
          f"{train_stats['no_covered_positive']}), validation {val_stats['examples']}; all leakage checks passed; "
          f"{stats['seconds_to_build']:.0f} s; arrays {(train_stats['array_bytes'] + val_stats['array_bytes']) / 2**20:.0f} MB; "
          f"process RSS {stats['process_rss_mb_after_build']} MB", flush=True)

    model, history = HE.train_encoder(train_ex, val_ex, config, device, log=lambda m: print(m, flush=True),
                                      checkpoint_path=run_dir / "checkpoint.pt", resume=args.resume)
    torch.save(model.state_dict(), run_dir / "encoder.pt")
    pd.DataFrame(history.pop("history")).to_csv(run_dir / "history.csv", index=False)

    et = config.encoder_training
    rows = HE.evaluate(val_ex, HE.model_scores(model, val_ex, config, device, et.batch_max_nodes), et.tie_seed,
                       "encoder")
    for kind in ("adamic_adar", "common_neighbours"):
        rows += HE.evaluate(val_ex, [HE.adamic_adar(e.ex, kind) for e in val_ex], et.tie_seed, kind)
    rows += HE.evaluate(val_ex, [np.zeros(len(e.ex.candidates)) for e in val_ex], et.tie_seed, "random")
    holdout_rows = []
    if et.holdout_val_series > 0:
        hold_ex, hold_stats = HE.build_examples(cit, split, config, "validation", holdout=True, **limits_val)
        stats["holdout"] = hold_stats
        (run_dir / "examples.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        holdout_rows = HE.evaluate(hold_ex, HE.model_scores(model, hold_ex, config, device, et.batch_max_nodes),
                                   et.tie_seed, "encoder")
        for kind in ("adamic_adar", "common_neighbours"):
            holdout_rows += HE.evaluate(hold_ex, [HE.adamic_adar(e.ex, kind) for e in hold_ex], et.tie_seed, kind)
        holdout_rows += HE.evaluate(hold_ex, [np.zeros(len(e.ex.candidates)) for e in hold_ex], et.tie_seed, "random")
        pd.DataFrame([{k: v for k, v in r.items() if k != "added_keys"} for r in holdout_rows]).to_csv(
            run_dir / "evaluation_holdout.csv", index=False)
    np.savez_compressed(run_dir / "repairs.npz", **{f"{i}": np.array(r["added_keys"], dtype=np.int64)
                                                    for i, r in enumerate(rows)})
    examples_per_method = val_ex * 4
    pd.DataFrame(HE.pe_table(rows, examples_per_method)).to_csv(run_dir / "pe.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "added_keys"} for r in rows]).to_csv(
        run_dir / "evaluation.csv", index=False)
    summary = {"training": history, "results": summarise(rows),
               "results_holdout_series": summarise(holdout_rows) if holdout_rows else None,
               "seconds_total": time.time() - start}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    for key, value in summary["results"].items():
        print(f"{key:<45} recovery {value['recovery_expected']:.3f} (realised {value['recovery_realised']:.3f}) "
              f"coverage {value['coverage']:.3f} neutral added {value['neutral_added']}", flush=True)
    for key, value in (summary["results_holdout_series"] or {}).items():
        if key.endswith("|0.3"):
            print(f"HOLDOUT {key:<37} recovery {value['recovery_expected']:.3f} coverage {value['coverage']:.3f}",
                  flush=True)
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
