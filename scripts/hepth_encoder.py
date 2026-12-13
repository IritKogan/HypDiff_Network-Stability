"""HepTh pilot: train the encoder for the recovery task and compare it with simple baselines on VALIDATION windows.

Usage (from the repository root):
    python scripts/hepth_encoder.py --config configs/hypstab/hepth.toml [--edges PATH] [--run-dir DIR]
        [--smoke]                       the LAST 3 training windows, 1 validation window, 10 centres per damage, 3 epochs
        [--resume]                      continue an interrupted run (same config, data and tracked code required):
                                        from checkpoint.pt during training, or from encoder.pt at the evaluation
        [--compare-run DIR]             also evaluate an earlier run's encoder (DIR/encoder.pt, DIR/config.toml; the
                                        config may differ only in the features) on the SAME examples, paired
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


def atomic_write_text(path: Path, text: str) -> None:
    """Write to a temporary file in the same folder, then rename: the final name appears only when complete."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_lock(run: Path | None, data_sha: str) -> dict | None:
    """What identifies the earlier encoder of --compare-run: path and SHA-256 of its encoder.pt / config.toml.
    Its data must be the same file (SHA-256 in its run_info.json)."""
    if run is None:
        return None
    first = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if first.get("data_sha256") != data_sha:
        raise SystemExit(f"--compare-run: {run} was trained on another data file (SHA-256 differs)")
    return {"path": str(run), "encoder_sha256": file_sha256(run / "encoder.pt"),
            "config_sha256": file_sha256(run / "config.toml"), "data_sha256": first.get("data_sha256")}


def peak_rss_mb() -> float | None:
    """Peak resident memory of THIS process so far (Linux ru_maxrss, Windows psutil peak_wset), or None."""
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except ImportError:
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2**20)
        except Exception:
            return None


def evaluate_all(examples, model, config, device, previous=None) -> list[dict]:
    """Every method on the same examples: encoder, encoder_previous (if given: (model, config)), adamic_adar,
    common_neighbours, random."""
    et = config.encoder_training
    rows = HE.evaluate(examples, HE.model_scores(model, examples, config, device, et.batch_max_nodes), et.tie_seed,
                       "encoder")
    if previous is not None:
        prev_model, prev_config = previous
        prev_examples = HE.with_features(examples, prev_config)
        rows += HE.evaluate(prev_examples, HE.model_scores(prev_model, prev_examples, prev_config, device,
                                                           et.batch_max_nodes), et.tie_seed, "encoder_previous")
    for kind in ("adamic_adar", "common_neighbours"):
        rows += HE.evaluate(examples, [HE.adamic_adar(e.ex, kind) for e in examples], et.tie_seed, kind)
    rows += HE.evaluate(examples, [np.zeros(len(e.ex.candidates)) for e in examples], et.tie_seed, "random")
    return rows


LATER_KEYS = [("encoder_training", "holdout_val_series")]
COMPARE_IGNORED_ENCODER_KEYS = ("max_epochs", "patience")     # added in 7d05eae (after the first encoder run)


def load_previous(run: Path, config, device):
    """Encoder of an earlier run for the paired comparison. Its config must equal this one except features.mode /
    pe settings and run.name (same data, split, windows, damages, examples)."""
    from hypstab.training.autoencoder import build_autoencoder
    import tomllib
    raw = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    filled = []
    for section, key in LATER_KEYS:              # keys added after that run: the value the earlier code used = absent
        if key not in raw.get(section, {}):
            raw.setdefault(section, {})[key] = getattr(getattr(config, section), key)
            filled.append(f"{section}.{key}")
    if filled:
        print(f"[compare-run] keys added after that run, filled from this config (they did not exist then): {filled}",
              flush=True)
    prev = H.hepth_config_from_dict(raw)
    a, b = H.config_to_dict(prev), H.config_to_dict(config)
    for d in (a, b):
        d["features"] = {}
        d["run"] = {k: v for k, v in d["run"].items() if k != "name"}
        d["data"] = {k: v for k, v in d["data"].items() if k != "edges_path"}
        d["eigensolver"] = {k: v for k, v in d["eigensolver"].items() if k != "dense_fallback_max_nodes"}
        # training LENGTH only (the earlier encoder is already trained; --smoke shortens this run): reported, not
        # required equal
        d["encoder"] = {k: v for k, v in d["encoder"].items() if k not in COMPARE_IGNORED_ENCODER_KEYS}
    if a != b:
        diff = sorted(f"{s}.{k}" for s in b for k in set(a.get(s, {})) | set(b[s]) if a.get(s, {}).get(k) != b[s].get(k))
        raise SystemExit(f"--compare-run: {run} differs in more than the features: {diff}")
    length = {k: (getattr(prev.encoder, k), getattr(config.encoder, k)) for k in COMPARE_IGNORED_ENCODER_KEYS
              if getattr(prev.encoder, k) != getattr(config.encoder, k)}
    if length:
        print(f"[compare-run] training length differs (allowed; earlier, this run): {length}", flush=True)
    state = torch.load(run / "encoder.pt", map_location="cpu", weights_only=True)
    dim = state[next(k for k in state if k.endswith("weight"))].shape[1]
    model = build_autoencoder(dim, prev).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, prev


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--edges")
    parser.add_argument("--run-dir")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compare-run", help="an earlier run directory (encoder.pt + config.toml) to evaluate on "
                                              "the same examples (paired)")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import gc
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
    if (run_dir / "summary.json").exists():
        raise SystemExit(f"{run_dir} holds a finished run; choose another --run-dir")
    import hashlib
    data_sha = hashlib.sha256(Path(config.data.edges_path).read_bytes()).hexdigest()
    toml_text = H.hepth_config_to_toml(config)
    device = resolve_device(config.run.device)
    info = {"git": git_info(), "versions": library_versions(), "device": str(device), "smoke": args.smoke,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "argv": sys.argv,
            "data_sha256": data_sha, "code_state": code_state(),
            "code_state_note": "tracked_changes_sha256 covers changes to files git tracks; NEW untracked files "
                               "(even code) are only listed in status_lines, not hashed"}
    info["compare_run"] = compare_lock(Path(args.compare_run) if args.compare_run else None, data_sha)
    started = (run_dir / "checkpoint.pt").exists() or (run_dir / "encoder.pt").exists()
    if args.resume:
        # every check BEFORE anything is written: the interrupted run's records are never overwritten
        if not started:
            raise SystemExit(f"--resume: nothing to resume in {run_dir} (no checkpoint.pt / encoder.pt)")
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
        if first.get("compare_run") != info["compare_run"]:
            raise SystemExit("--resume: --compare-run differs from the interrupted run's (it must be the same earlier "
                             f"encoder, same files): before {first.get('compare_run')}, now {info['compare_run']}")
        number = len(list(run_dir.glob("run_info_resume_*.json"))) + 1
        (run_dir / f"run_info_resume_{number}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    else:
        if started:
            raise SystemExit(f"{run_dir} holds an interrupted run; use --resume or another --run-dir")
        atomic_write_text(run_dir / "config.toml", toml_text)
        atomic_write_text(run_dir / "run_info.json", json.dumps(info, indent=2))
    previous = load_previous(Path(args.compare_run), config, device) if args.compare_run else None

    start = time.time()
    memory = {}
    cit = H.load_hepth(config.data)
    split = H.chronological_split(cit.month, config.split)
    et = config.encoder_training
    limits_val = dict(limit_windows=1, centre_cap=10) if args.smoke else {}
    val_ex, val_stats = HE.build_examples(cit, split, config, "validation", **limits_val)
    stats_path = run_dir / ("examples.json" if not (run_dir / "examples.json").exists() else "examples_resume.json")
    stats = {"data": {"path": config.data.edges_path, "sha256": data_sha,
                      "source": "SNAP cit-HepTh (https://snap.stanford.edu/data/cit-HepTh.html)"},
             "citations": cit.stats, "split": vars(split), "train_first_year": et.train_first_year,
             "validation": val_stats}

    if not (run_dir / "encoder.pt").exists():                       # ---- phase 1: training (resumable per epoch)
        limits = dict(limit_windows=3, centre_cap=10) if args.smoke else {}
        train_ex, train_stats = HE.build_examples(cit, split, config, "train", **limits)
        stats["train"] = train_stats
        stats["seconds_to_build"] = time.time() - start
        memory["rss_mb_after_build"], memory["peak_rss_mb_after_build"] = _rss_mb(), peak_rss_mb()
        stats["memory"] = memory
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"examples: train {train_stats['examples']} (without covered positive "
              f"{train_stats['no_covered_positive']}), validation {val_stats['examples']}; all leakage checks passed; "
              f"{stats['seconds_to_build']:.0f} s; arrays {(train_stats['array_bytes'] + val_stats['array_bytes']) / 2**20:.0f} MB; "
              f"process RSS {memory['rss_mb_after_build']} MB", flush=True)
        model, history = HE.train_encoder(train_ex, val_ex, config, device, log=lambda m: print(m, flush=True),
                                          checkpoint_path=run_dir / "checkpoint.pt", resume=args.resume)
        pd.DataFrame(history.pop("history")).to_csv(run_dir / "history.csv", index=False)
        memory["seconds_training"] = time.time() - start - stats["seconds_to_build"]
        if device.type == "cuda":
            memory["cuda_peak_mb_training"] = torch.cuda.max_memory_allocated() / 2**20
            torch.cuda.reset_peak_memory_stats()
        atomic_write_text(run_dir / "training.json", json.dumps(history, indent=2, default=float))
        atomic_torch_save(model.state_dict(), run_dir / "encoder.pt")   # written LAST, atomically: training finished
        del train_ex
        gc.collect()                                                # training examples are not needed any more
    else:                                                           # ---- training finished earlier: evaluation only
        from hypstab.training.autoencoder import build_autoencoder
        print("[hepth encoder] encoder.pt found: training already finished, resuming at the evaluation", flush=True)
        history = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
        model = build_autoencoder(val_ex[0].features.shape[1], config).to(device)
        model.load_state_dict(torch.load(run_dir / "encoder.pt", map_location="cpu", weights_only=True))
        model.eval()
    memory["rss_mb_before_evaluation"] = _rss_mb()
    evaluation_start = time.time()

    # ---- phase 2: evaluation (validation series used for early stopping)
    rows = evaluate_all(val_ex, model, config, device, previous)
    np.savez_compressed(run_dir / "repairs.npz", **{f"{i}": np.array(r["added_keys"], dtype=np.int64)
                                                    for i, r in enumerate(rows)})
    methods = sorted({r["method"] for r in rows})
    pe_rows = []
    for method in methods:
        pe_rows += HE.pe_table([r for r in rows if r["method"] == method], val_ex)
    pd.DataFrame(pe_rows).to_csv(run_dir / "pe.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "added_keys"} for r in rows]).to_csv(
        run_dir / "evaluation.csv", index=False)

    # ---- phase 3: holdout series (never used for early stopping)
    holdout_rows = []
    if et.holdout_val_series > 0:
        hold_ex, hold_stats = HE.build_examples(cit, split, config, "validation", holdout=True, **limits_val)
        stats["holdout"] = hold_stats
        memory["rss_mb_after_holdout_build"] = _rss_mb()
        holdout_rows = evaluate_all(hold_ex, model, config, device, previous)
        np.savez_compressed(run_dir / "repairs_holdout.npz",
                            **{f"{i}": np.array(r["added_keys"], dtype=np.int64) for i, r in enumerate(holdout_rows)})
        pd.DataFrame([{k: v for k, v in r.items() if k != "added_keys"} for r in holdout_rows]).to_csv(
            run_dir / "evaluation_holdout.csv", index=False)
    memory["peak_rss_mb_end"] = peak_rss_mb()
    memory["seconds_evaluation"] = time.time() - evaluation_start
    if device.type == "cuda":
        memory["cuda_peak_mb_evaluation"] = torch.cuda.max_memory_allocated() / 2**20
    stats["memory"] = memory
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    paired = {}
    for name, rs in (("validation", rows), ("holdout", holdout_rows)):
        if not rs:
            continue
        paired[name] = {"encoder_minus_adamic_adar": HE.paired_by_window(rs, "encoder", "adamic_adar")}
        if previous is not None:
            paired[name]["encoder_minus_encoder_previous"] = HE.paired_by_window(rs, "encoder", "encoder_previous")
    summary = {"training": history, "compare_run": args.compare_run, "results": summarise(rows),
               "results_holdout_series": summarise(holdout_rows) if holdout_rows else None, "paired": paired,
               "memory": memory, "seconds_total_this_process": time.time() - start}
    atomic_write_text(run_dir / "summary.json", json.dumps(summary, indent=2, default=float))   # LAST: finished
    for key, value in summary["results"].items():
        print(f"{key:<45} recovery {value['recovery_expected']:.3f} (realised {value['recovery_realised']:.3f}) "
              f"coverage {value['coverage']:.3f} neutral added {value['neutral_added']}", flush=True)
    for key, value in (summary["results_holdout_series"] or {}).items():
        if key.endswith("|0.3"):
            print(f"HOLDOUT {key:<37} recovery {value['recovery_expected']:.3f} coverage {value['coverage']:.3f}",
                  flush=True)
    for name, block in paired.items():
        for comparison, values in block.items():
            for key, v in values.items():
                if key.endswith("|0.3"):
                    print(f"PAIRED {name} {comparison} {key}: {v['pooled_difference']:+.3f} "
                          f"(higher in {v['windows_a_higher']}/{v['windows']} windows)", flush=True)
    print(f"memory: {memory}", flush=True)
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
