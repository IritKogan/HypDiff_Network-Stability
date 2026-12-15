"""HepTh pilot: conditional latent diffusion on the frozen recovery encoder, compared on the SAME validation examples
with the encoder, its noise-only twin, Adamic-Adar, common neighbours and random. Never reads a test window.

With model.kind = "direct" (configs/hypstab/hepth_direct.toml) the same script trains and evaluates the DIRECT model:
no noise, no start_gap, no noise-only twin; method name "direct|<rule>", or "direct_rank|<rule>" with model.loss = "candidate_ranking" (hepth_direct_rank.toml),
or "direct_combined|<rule>" with "ranking_plus_mse" (hepth_direct_combined.toml).
Default run folder: ..._<method prefix>.

Usage (from the repository root):
    python scripts/hepth_diffusion.py --config configs/hypstab/hepth_diffusion.toml --encoder-run DIR
        [--edges PATH] [--run-dir DIR]
        [--smoke]                      last 3 training windows, 1 validation window, 5 centres per damage, 2 epochs
        [--resume]                     continue (same configs, data, encoder and tracked code; only
                                       communities.accepted_failures may differ)
        [--reference-run DIR ...]      losses with a ranking part: finished direct runs (x0_mse, candidate_ranking);
                                       their networks are scored on the SAME examples as "direct_mse|<rule>" /
                                       "direct_rank|<rule>" and compared. May be given once per loss
        [--set section.key=value ...]  override the diffusion config (TOML syntax); saved in the run

Phases (each resumable; progress printed):
  1. examples (train / validation / holdout series) from the encoder run's config, at the pilot's centre caps
  2. communities per rule, cached (communities_<rule>.pt); every partition in communities.csv (seed, k, iterations,
     convergence, community sizes). A partition that did not converge or has an empty community STOPS the run at
     once with community_failure.json (resume after the check; to accept THAT example, add its cache key to
     communities.accepted_failures)
  3. start_gap.csv: offset between the sampling start and the training x_{t*} per t*, centre / candidates / all
     nodes, with the share of coordinates that get no noise (sign 0) - diagnostic, uses hidden edges
  4. one denoiser per rule (checkpoint_<rule>.pt, denoiser_<rule>.pt written last, history_<rule>.csv)
  5. validation evaluation: every rule x t* x clip for the diffusion and its noise-only twin + encoder,
     adamic_adar, common_neighbours, random and oracle_target (DIAGNOSTIC: decodes the target encoding, uses the hidden
     edges); parts in eval_parts/ (resume skips finished ones)
  6. selection (best mean-over-attacks validation recovery at sampling.selection_level) and the holdout series:
     the selected setting, its noise-only twin and the baselines
     example_fingerprints.csv (phase 1): which citations were removed, which candidates - read by hepth_runs.py
  7. evaluation.csv, evaluation_holdout.csv, pe.csv, added_edges.csv.gz (every edge added by every method:
     recovered / negative / neutral), summary.json (written LAST)
"""

from __future__ import annotations

import argparse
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

RESUME_FREE_KEYS = (("communities", "accepted_failures"),)


def comparable_toml(text: str) -> dict:
    import tomllib
    raw = tomllib.loads(text)
    for section, key in RESUME_FREE_KEYS:
        raw.get(section, {}).pop(key, None)
    return raw


def save_part(path: Path, rows: list[dict], timing: dict) -> None:
    """One evaluated method: its rows AND its timing (seconds, examples, CUDA peak), so a resumed run's summary is
    complete."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"rows": rows, "timing": timing}, tmp)
    tmp.replace(path)


def load_part(path: Path) -> tuple[list[dict], dict | None]:
    part = torch.load(path, weights_only=False)
    if isinstance(part, list):                       # parts written before adf2aa0's successor: rows only
        return part, None
    return part["rows"], part["timing"]


def overall_cuda_peak(method_timing: dict) -> float | None:
    """Largest CUDA peak over the evaluated methods (the meter is reset before every method, so the peak read at
    the end would be the LAST method's only)."""
    peaks = [t["cuda_peak_mb"] for t in method_timing.values() if t and t.get("cuda_peak_mb") is not None]
    return max(peaks) if peaks else None


REFERENCE_NAMES = {"x0_mse": "direct_mse", "candidate_ranking": "direct_rank"}


def load_reference(path: Path, cfg, base_toml: str, data_sha: str, encoder_sha: str) -> tuple[str, dict, dict]:
    """(method prefix, network weights per rule, provenance) of a finished direct run with another loss that differs from this run only in the
    loss, the epoch limits and the evaluation; anything else that differs is refused."""
    import tomllib
    if not (path / "summary.json").exists():
        raise SystemExit(f"--reference-run: {path} is not a finished run")
    info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    raw = tomllib.loads((path / "config_diffusion.toml").read_text(encoding="utf-8"))
    mine = tomllib.loads(HD.pilot_config_to_toml(cfg))
    raw["model"].setdefault("loss", "x0_mse")                        # runs saved before the key existed (e4ad29f)
    loss = raw["model"]["loss"]
    if raw["model"]["kind"] != "direct" or loss not in REFERENCE_NAMES or loss == cfg.model.loss:
        raise SystemExit("--reference-run must be a direct model trained with the x0 MSE or the ranking loss, other than "
                         "this run's own loss")
    for c in (raw, mine):
        c["model"].pop("loss")
        c["model"].pop("mse_weight", None)
        for key in ("max_epochs", "patience"):
            c["denoiser"].pop(key)
        c["examples"].pop("evaluate_train", None)
        c["communities"].pop("accepted_failures")
    for section in ("model", "communities", "diffusion", "denoiser", "examples"):
        if raw[section] != mine[section]:
            raise SystemExit(f"--reference-run: [{section}] differs from this run's config")
    if info["data_sha256"] != data_sha or info["encoder_run"]["encoder_sha256"] != encoder_sha or \
            (path / "config_base.toml").read_text(encoding="utf-8") != base_toml:
        raise SystemExit("--reference-run: the data, the encoder or the encoder run's config differs")
    files = {rule: path / f"denoiser_{rule}.pt" for rule in cfg.communities.rules}
    return (REFERENCE_NAMES[loss], {rule: torch.load(f, map_location="cpu", weights_only=True) for rule, f in files.items()},
            {"path": str(path), "commit": info["git"]["commit"], "smoke": info["smoke"],
             "denoiser_sha256": {rule: ES.file_sha256(f) for rule, f in files.items()}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--encoder-run", required=True)
    parser.add_argument("--edges")
    parser.add_argument("--run-dir")
    parser.add_argument("--reference-run", action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import gc
    import hashlib
    import tomllib
    import pandas as pd
    log = lambda m: print(m, flush=True)                                     # noqa: E731
    enc_run = Path(args.encoder_run)
    base_raw = tomllib.loads((enc_run / "config.toml").read_text(encoding="utf-8"))
    if args.edges:
        base_raw["data"]["edges_path"] = args.edges
    base = H.hepth_config_from_dict(base_raw)
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke:
        raw["denoiser"]["max_epochs"], raw["denoiser"]["patience"] = 2, 2
    cfg = HD.pilot_config_from_dict(ES.apply_overrides(raw, args.set))
    cfg.check_against(base)
    direct, prefix = cfg.model.kind == "direct", cfg.model.method
    if args.reference_run and not cfg.model.ranking:
        raise SystemExit("--reference-run needs model.loss with a ranking part")
    run_dir = Path(args.run_dir or Path(base.run.output_root) / f"{base.run.name}_{prefix}{'_smoke' if args.smoke else ''}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "summary.json").exists():
        raise SystemExit(f"{run_dir} holds a finished run; choose another --run-dir")
    data_sha = hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest()
    enc_info = json.loads((enc_run / "run_info.json").read_text(encoding="utf-8"))
    if enc_info.get("data_sha256") != data_sha:
        raise SystemExit("the encoder run was trained on another data file (SHA-256 differs)")
    encoder_sha = ES.file_sha256(enc_run / "encoder.pt")
    pilot_toml, base_toml = HD.pilot_config_to_toml(cfg), H.hepth_config_to_toml(base)
    device = resolve_device(base.run.device)
    reference_states, reference_info = {}, {}
    for path in args.reference_run:
        name, states, provenance = load_reference(Path(path), cfg, base_toml, data_sha, encoder_sha)
        if name in reference_states:
            raise SystemExit(f"--reference-run: two runs of {name}")
        reference_states[name], reference_info[name] = states, provenance
    info = {"git": git_info(), "versions": library_versions(), "device": str(device), "smoke": args.smoke,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "argv": sys.argv,
            "data_sha256": data_sha, "code_state": ES.code_state(),
            "encoder_run": {"path": str(enc_run), "encoder_sha256": encoder_sha,
                            "config_sha256": ES.file_sha256(enc_run / "config.toml")},
            "reference_runs": reference_info}
    started_before = (run_dir / "run_info.json").exists()
    if args.resume:
        if not started_before:
            raise SystemExit(f"--resume: nothing to resume in {run_dir}")
        if comparable_toml((run_dir / "config_diffusion.toml").read_text(encoding="utf-8")) != comparable_toml(pilot_toml):
            raise SystemExit("--resume: the diffusion config differs (only communities.accepted_failures may change)")
        if (run_dir / "config_base.toml").read_text(encoding="utf-8") != base_toml:
            raise SystemExit("--resume: the encoder run's config differs")
        first = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        if first.get("data_sha256") != data_sha or first["encoder_run"]["encoder_sha256"] != encoder_sha:
            raise SystemExit("--resume: the data file or the encoder differs from the interrupted run's")
        shas = lambda refs: {k: v["denoiser_sha256"] for k, v in (refs or {}).items()}                  # noqa: E731
        if shas(first.get("reference_runs")) != shas(reference_info):
            raise SystemExit("--resume: the --reference-run differs from the interrupted run's")
        b, n = first.get("code_state") or {}, info["code_state"]
        if (b.get("commit"), b.get("tracked_changes_sha256")) != (n["commit"], n["tracked_changes_sha256"]):
            raise SystemExit("--resume: the code differs from the interrupted run's")
        number = len(list(run_dir.glob("run_info_resume_*.json"))) + 1
        ES.atomic_write_text(run_dir / f"run_info_resume_{number}.json",
                             json.dumps({**info, "config_diffusion": pilot_toml}, indent=2))
        ES.atomic_write_text(run_dir / f"config_diffusion_resume_{number}.toml", pilot_toml)
    else:
        if started_before:
            raise SystemExit(f"{run_dir} holds an interrupted run; use --resume or another --run-dir")
        ES.atomic_write_text(run_dir / "config_diffusion.toml", pilot_toml)
        ES.atomic_write_text(run_dir / "config_base.toml", base_toml)
        ES.atomic_write_text(run_dir / "run_info.json", json.dumps(info, indent=2))

    from hypstab.training.autoencoder import build_autoencoder
    t0, memory, seconds = time.time(), {}, {}

    # ---- 1. examples
    cit = H.load_hepth(base.data)
    split = H.chronological_split(cit.month, base.split)
    ex = cfg.examples
    small = 5
    tr_kw = dict(limit_windows=3, centre_cap=min(small, ex.train_max_centres_per_damage)) if args.smoke else \
        dict(centre_cap=ex.train_max_centres_per_damage)
    va_kw = dict(limit_windows=1, centre_cap=min(small, ex.val_max_centres_per_damage)) if args.smoke else \
        dict(centre_cap=ex.val_max_centres_per_damage)
    sets, stats = {}, {}
    sets["train"], stats["train"] = HE.build_examples(cit, split, base, "train", **tr_kw)
    sets["validation"], stats["validation"] = HE.build_examples(cit, split, base, "validation", **va_kw)
    if base.encoder_training.holdout_val_series > 0:
        sets["holdout"], stats["holdout"] = HE.build_examples(cit, split, base, "validation", holdout=True, **va_kw)
    seconds["examples"] = time.time() - t0
    memory["rss_mb_after_examples"] = ES._rss_mb()
    log(f"examples: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + f"; leakage checks passed; "
        f"{seconds['examples']:.0f} s; RSS {memory['rss_mb_after_examples']} MB")
    ES.atomic_write_text(run_dir / "examples.json", json.dumps(stats, indent=2, default=float))
    pd.DataFrame([row for name, examples in sets.items() for row in HD.example_fingerprints(examples, name)]).to_csv(
        run_dir / "example_fingerprints.csv", index=False)

    model = build_autoencoder(sets["train"][0].features.shape[1], base).to(device)
    model.load_state_dict(torch.load(enc_run / "encoder.pt", map_location="cpu", weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ---- 2. communities
    t1 = time.time()
    parts, records = {}, []
    for rule in cfg.communities.rules:
        cache = HD.CommunityCache(run_dir / f"communities_{rule}.pt")
        for name, examples in sets.items():
            log(f"[communities {rule}] {name}: {len(examples)} examples")
            try:
                parts[(rule, name)] = HD.ensure_partitions(model, examples, rule, cfg, base, encoder_sha, cache,
                                                           device, log, records=records)
            except HD.CommunityFailure as failure:
                ES.atomic_write_text(run_dir / "community_failure.json",
                                     json.dumps({"group": name, **failure.details}, indent=2))
                raise SystemExit(
                    f"STOPPED: K-means {failure.details['problem']} ({name}, rule {rule}, window "
                    f"{failure.details['window']}, {failure.details['attack']}, series {failure.details['series']}, "
                    f"level {failure.details['level']}, centre {failure.details['centre']}, "
                    f"{failure.details['nodes']} nodes, k {failure.details['k']}). Details: "
                    f"{run_dir / 'community_failure.json'}. Check it; to accept THIS example only, add its key to "
                    f"communities.accepted_failures (--set 'communities.accepted_failures=[\"{failure.details['cache_key']}\"]', "
                    f"keeping keys accepted before) and run again with --resume. The partitions computed so far are "
                    f"kept; any other problematic example stops the run again.")
    pd.DataFrame(records).to_csv(run_dir / "communities.csv", index=False)
    seconds["communities"] = time.time() - t1
    flagged = [r for r in records if r["accepted_failure"]]
    log(f"[communities] {len(records)} partitions, {len(flagged)} flagged (accepted), {seconds['communities']:.0f} s")

    # ---- 3. start gap (diagnostic)
    gap_rows = []
    for rule in () if direct else cfg.communities.rules:
        gap_rows += HD.start_gap(model, sets["validation"], parts[(rule, "validation")], rule, cfg, base, device)
    if not direct:
        pd.DataFrame(gap_rows).to_csv(run_dir / "start_gap.csv", index=False)

    untrained = {}                                  # direct model before training = the encoder? scores and edges
    for rule in cfg.communities.rules if direct else ():
        untrained[rule] = HD.untrained_check(model, sets["validation"], parts[(rule, "validation")], cfg, base, device,
                                             base.encoder_training.tie_seed)
        for key, v in untrained[rule]["repairs"].items():
            log(f"UNTRAINED {rule} vs encoder {key}: same added edges {v['same_added_edges']:.3f}, Jaccard "
                f"{v['mean_jaccard']:.3f} ({v['examples']} examples); largest score difference over all "
                f"{untrained[rule]['max_abs_score_difference']:.2e}")

    # ---- 4. denoisers
    t2 = time.time()
    denoisers, training = {}, {}
    primary = [i for i, e in enumerate(sets["validation"]) if e.level == base.encoder_training.primary_level]
    val_primary = [sets["validation"][i] for i in primary]
    for rule in cfg.communities.rules:
        final, ckpt = run_dir / f"denoiser_{rule}.pt", run_dir / f"checkpoint_{rule}.pt"
        val_parts = [parts[(rule, "validation")][i] for i in primary]
        if final.exists():
            den = HD.build_denoiser(base.encoder.dim, cfg).to(device)
            den.load_state_dict(torch.load(final, map_location="cpu", weights_only=True))
            den.eval()
            training[rule] = json.loads((run_dir / f"training_{rule}.json").read_text(encoding="utf-8"))
            log(f"[denoiser {rule}] finished earlier, loaded")
        else:
            den, hist = HD.train_denoiser(model, sets["train"], parts[(rule, "train")], val_primary, val_parts, rule,
                                          cfg, base, device, log, ckpt, resume=args.resume and ckpt.exists())
            pd.DataFrame(hist["history"]).to_csv(run_dir / f"history_{rule}.csv", index=False)
            training[rule] = {k: v for k, v in hist.items() if k != "history"}
            ES.atomic_write_text(run_dir / f"training_{rule}.json", json.dumps(training[rule], indent=2, default=float))
            ES.atomic_torch_save(den.state_dict(), final)                         # LAST: training finished
        denoisers[rule] = den
    seconds["training"] = time.time() - t2
    if device.type == "cuda":
        memory["cuda_peak_mb_training"] = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
    references: dict[str, dict] = {}
    for name, states in reference_states.items():
        references[name] = {}
        for rule, state in states.items():
            net = HD.build_denoiser(base.encoder.dim, cfg).to(device)
            net.load_state_dict(state)
            references[name][rule] = net.eval()
    if not cfg.examples.evaluate_train:
        del sets["train"]
    gc.collect()

    # ---- 5-6. evaluation
    et = base.encoder_training
    parts_dir = run_dir / "eval_parts"
    parts_dir.mkdir(exist_ok=True)
    method_seconds = {}                       # per group / method: wall time (and CUDA peak) of computing it

    def method_rows(group: str, method: str, compute) -> list[dict]:
        path = parts_dir / f"{group}__{method.replace('|', '__')}.pt"
        if path.exists():
            rows, timing = load_part(path)
            method_seconds[f"{group}|{method}"] = timing if timing is not None else {"note": "timing not recorded"}
            log(f"[evaluate {group}] {method}: loaded from {path.name}")
            return rows
        started = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        scores, extra = compute()
        rows = HE.evaluate(sets[group], scores, et.tie_seed, method)
        if extra is not None:
            for r, x in zip(rows, extra):
                r.update(x)
        timing = {"seconds": time.time() - started, "examples": len(rows),
                  "cuda_peak_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None}
        method_seconds[f"{group}|{method}"] = timing
        save_part(path, rows, timing)
        lv = [r for r in rows if r["level"] == cfg.sampling.selection_level]
        log(f"[evaluate {group}] {method}: recovery at {cfg.sampling.selection_level} expected "
            f"{HE.recovery(rows, cfg.sampling.selection_level):.4f}, realised "
            f"{sum(r['realised_hits'] for r in lv) / max(sum(r['m'] for r in lv), 1):.4f} "
            f"({time.time() - started:.0f} s)")
        return rows

    def baselines(group: str) -> list[dict]:
        exs = sets[group]
        rows = method_rows(group, "encoder", lambda: (HE.model_scores(model, exs, base, device, et.batch_max_nodes),
                                                      None))
        for kind in ("adamic_adar", "common_neighbours"):
            rows += method_rows(group, kind, lambda kind=kind: ([HE.adamic_adar(e.ex, kind) for e in exs], None))
        rows += method_rows(group, "random", lambda: ([np.zeros(len(e.ex.candidates)) for e in exs], None))
        rows += method_rows(group, "oracle_target",
                            lambda: (HD.oracle_scores(model, exs, base, device, et.batch_max_nodes), None))
        return rows

    def diffusion_rows(group: str, kind: str, rule: str, t_star: int, clip: bool) -> list[dict]:
        name = HD.setting_name(kind, rule, t_star, clip)
        den = denoisers[rule] if kind == "diffusion" else None
        return method_rows(group, name, lambda: HD.sample_scores(den, model, sets[group], parts[(rule, group)], cfg,
                                                                 base, t_star, clip, device, log, name))

    def direct_rows(group: str, rule: str) -> list[dict]:
        out = []
        for name, nets in ((prefix, denoisers), *references.items()):
            if rule in nets:
                out += method_rows(group, f"{name}|{rule}", lambda nets=nets: HD.direct_scores(
                    nets[rule], model, sets[group], parts[(rule, group)], cfg, base, device))
        return out

    t3 = time.time()
    rows = baselines("validation")
    for rule in cfg.communities.rules if direct else ():
        rows += direct_rows("validation", rule)
    for rule in () if direct else cfg.communities.rules:
        for t_star in cfg.sampling.t_stars:
            for clip in cfg.sampling.clip_options:
                for kind in ("diffusion", "noise_only"):
                    rows += diffusion_rows("validation", kind, rule, t_star, clip)
    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    agreements = {}                                 # realised repairs: same count vs exactly the same edges
    for name in sorted(by_method):
        if name.startswith(("direct|", "direct_combined|", "direct_rank|", "direct_mse|", "diffusion|", "noise_only|")):
            agreements[f"{name} vs encoder"] = HD.agreement(by_method[name], by_method["encoder"])
    for rule in () if direct else cfg.communities.rules:
        for clip in cfg.sampling.clip_options:
            for kind in ("diffusion", "noise_only"):
                ts = cfg.sampling.t_stars
                for a_, b_ in zip(ts, ts[1:]):
                    na, nb = HD.setting_name(kind, rule, a_, clip), HD.setting_name(kind, rule, b_, clip)
                    agreements[f"{na} vs {nb}"] = HD.agreement(by_method[na], by_method[nb])
    for k, v in agreements.items():
        log(f"[agreement] {k}: same number correct {v['same_correct_count']:.3f}, same added edges "
            f"{v['same_added_edges']:.3f}")
    selected, selection = HD.select_setting(rows, f"{prefix}|", cfg.sampling.selection_level)
    if direct:
        sel_rule = selected.split("|")[1]
    else:
        _, sel_rule, t_tag, clip_tag = selected.split("|")
        sel = (sel_rule, int(t_tag[1:]), bool(int(clip_tag[4:])))
    log(f"[selection] {selected} (mean over attacks at {cfg.sampling.selection_level}: expected "
        f"{selection[selected]['expected']:.4f}, realised repair {selection[selected]['realised']:.4f})")
    seconds["evaluation_validation"] = time.time() - t3
    holdout_rows = []
    if "holdout" in sets:
        t4 = time.time()
        holdout_rows = baselines("holdout")
        if direct:
            holdout_rows += direct_rows("holdout", sel_rule)
        for kind in () if direct else ("diffusion", "noise_only"):
            holdout_rows += diffusion_rows("holdout", kind, *sel)
        seconds["evaluation_holdout"] = time.time() - t4
    train_rows = []
    if "train" in sets:                                        # diagnostic: does it recover what it was trained on?
        t5 = time.time()
        train_rows = baselines("train") + direct_rows("train", sel_rule)
        seconds["evaluation_train"] = time.time() - t5
    memory["cuda_peak_mb_evaluation"] = overall_cuda_peak(method_seconds)    # max over methods (None on CPU)
    memory["peak_rss_mb_end"] = ES.peak_rss_mb()

    # ---- 7. outputs
    drop = lambda rs: [{k: v for k, v in r.items() if k != "added_keys"} for r in rs]      # noqa: E731
    pd.DataFrame(drop(rows)).to_csv(run_dir / "evaluation.csv", index=False)
    if holdout_rows:
        pd.DataFrame(drop(holdout_rows)).to_csv(run_dir / "evaluation_holdout.csv", index=False)
    if train_rows:
        pd.DataFrame(drop(train_rows)).to_csv(run_dir / "evaluation_train.csv", index=False)
    pe_rows = []
    for method in sorted({r["method"] for r in rows}):
        pe_rows += HE.pe_table([r for r in rows if r["method"] == method], sets["validation"])
    pd.DataFrame(pe_rows).to_csv(run_dir / "pe.csv", index=False)
    sel_twin = None if direct else HD.setting_name("noise_only", *sel)
    sel_references = [f"{name}|{sel_rule}" for name in references]
    comparisons = [(selected, b) for b in ("encoder", *sel_references, "adamic_adar", "random", sel_twin) if b]
    for ref in sel_references:
        comparisons += [(ref, "encoder"), (ref, "adamic_adar")]
    groups = [(name, rs) for name, rs in (("validation", rows), ("holdout", holdout_rows), ("train", train_rows)) if rs]
    added = []
    for name, rs in groups:
        for method in sorted({r["method"] for r in rs}):
            table = HD.added_edges_table([r for r in rs if r["method"] == method], sets[name])
            added += [{"group": name, **line} for line in table]
    pd.DataFrame(added).to_csv(run_dir / "added_edges.csv.gz", index=False)
    bootstrap = {name: {f"{a} minus {b}": HD.paired_bootstrap(rs, a, b, cfg.comparison)
                        for a, b in comparisons} for name, rs in groups}
    similarity = {name: {f"{selected} vs {b}": HD.repair_similarity(rs, selected, b)
                         for b in ("encoder", *sel_references)}
                  for name, rs in groups}
    errors = {name: HD.latent_errors(denoisers[sel_rule], model, sets[name], parts[(sel_rule, name)], cfg, base, device)
              for name, _ in groups} if direct else None
    paired = {}
    for name, rs in groups:
        paired[name] = {f"{a} minus {b}": HE.paired_by_window(rs, a, b) for a, b in comparisons}
    summary = {"selected": selected, "selection_scores": selection, "training": training,
               "communities": {"partitions": len(records), "flagged_accepted": len(flagged)},
               "start_gap_median": {f"{r}|{part}|{metric}": float(np.nanmedian([g[metric.format(part=part)]
                                                                                 for g in gap_rows if g["rule"] == r]))
                                    for r in (() if direct else cfg.communities.rules) for part in ("centre", "candidates", "all")
                                    for metric in ["zero_noise_share_{part}"]
                                    + [f"offset_ratio_{{part}}_t{t}" for t in cfg.sampling.t_stars]
                                    + [f"offset_zero_noise_{{part}}_t{t}" for t in cfg.sampling.t_stars]},
               "results": ES.summarise(rows), "results_holdout": ES.summarise(holdout_rows) if holdout_rows else None,
               "results_train": ES.summarise(train_rows) if train_rows else None, "reference_runs": reference_info,
               "paired": paired, "paired_bootstrap": bootstrap, "repair_similarity": similarity,
               "latent_errors": errors, "untrained_check": untrained or None, "memory": memory, "seconds": seconds,
               "seconds_per_method": method_seconds,
               "agreement_validation": agreements,
               "note": "oracle_target decodes the encoding of the TARGET graph (uses the hidden edges): a diagnostic "
                       "reference, never a method"}
    ES.atomic_write_text(run_dir / "summary.json", json.dumps(summary, indent=2, default=float))
    level = cfg.sampling.selection_level
    for key, value in summary["results"].items():
        if key.endswith(f"|{level}") and (key.split("|")[0] in ("encoder", "adamic_adar", "oracle_target", "random")
                                          or key.startswith(selected + "|") or key.startswith(tuple(f"{r}|" for r in sel_references))
                                          or (sel_twin and key.startswith(sel_twin + "|"))):
            log(f"{key:<55} recovery {value['recovery_expected']:.3f} (realised {value['recovery_realised']:.3f})")
    for name, block in paired.items():
        for comparison, values in block.items():
            for key, v in values.items():
                if key.endswith(f"|{level}"):
                    log(f"PAIRED {name} {comparison} {key}: {v['pooled_difference']:+.3f} "
                        f"(higher in {v['windows_a_higher']}/{v['windows']} windows)")
    for name, block in bootstrap.items():
        for comparison, values in block.items():
            for key, v in values.items():
                if key.endswith(f"|{level}"):
                    for kind, x in v.items():
                        log(f"BOOTSTRAP {name} {comparison} {key} {kind}: {x['difference']:+.3f}, whole windows "
                            f"[{x['window']['low']:+.3f}, {x['window']['high']:+.3f}], higher in "
                            f"{x['windows_a_higher']}/{x['windows']} windows")
    for name, block in similarity.items():
        for comparison, values in block.items():
            for key, v in values.items():
                if key.endswith(f"|{level}"):
                    log(f"SIMILARITY {name} {comparison} {key}: same added edges {v['same_added_edges']:.3f}, "
                        f"Jaccard {v['mean_jaccard']:.3f} ({v['examples']} examples, {v['examples_k0_left_out']} with "
                        f"k = 0 left out)")
    for name, block in (errors or {}).items():
        for key, v in block.items():
            if key.endswith(f"|{level}"):
                log(f"MSE {name} {key}: " + "; ".join(
                    f"{part} model {v[f'model_{part}']:.5f} / condition {v[f'condition_{part}']:.5f} / correction "
                    f"{v[f'correction_{part}']:.2e}" for part in HD.NODE_SETS))
    for name, block in (("holdout", summary["results_holdout"]), ("train", summary["results_train"])):
        for key, value in (block or {}).items():
            if key.endswith(f"|{level}"):
                log(f"{name} {key:<50} recovery realised {value['recovery_realised']:.3f} (expected "
                    f"{value['recovery_expected']:.3f})")
    for rule, t in training.items():
        if t.get("ranking_examples"):
            log(f"[ranking loss {rule}] examples {t['ranking_examples']}")
    log(f"seconds {seconds}; memory {memory}")
    log(f"done -> {run_dir}")


if __name__ == "__main__":
    main()
