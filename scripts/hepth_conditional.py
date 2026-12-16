"""Train and evaluate the HepTh conditional diffusion from noise (hypstab/collection/hepth_conditional.py).

Usage (from the repository root):
    python scripts/hepth_conditional.py --config configs/hypstab/hepth_conditional.toml --encoder-run DIR
        --reference-run DIR ...    the finished direct runs of the SAME training seed: ranking_plus_mse (needed: the primary
                                   comparison) and candidate_ranking; scored here on the same examples
        [--run-dir DIR] [--edges FILE] [--smoke] [--resume] [--set section.key=value ...]
        [--allow-no-reference]     run without the primary comparison (says so in the summary)

Only the training and validation periods are read, never the test windows. Outputs: evaluation.csv, evaluation_holdout.csv,
added_edges.csv.gz, pe.csv, history.csv, step_diagnostics.csv, start_signal.csv, noise_seeds.csv, epoch_check.csv,
example_fingerprints.csv, communities.csv, summary.json. Every evaluated pass is saved in eval_parts/ and skipped by --resume.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import tomllib

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection import hepth as H  # noqa: E402
from hypstab.collection import hepth_conditional as HC  # noqa: E402
from hypstab.collection import hepth_diffusion as HD  # noqa: E402
from hypstab.collection import hepth_encoder as HE  # noqa: E402

_spec = importlib.util.spec_from_file_location("hepth_diffusion_script", REPO_ROOT / "scripts" / "hepth_diffusion.py")
DS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DS)
ES = DS.ES
REFERENCES = {"ranking_plus_mse": "direct_combined", "candidate_ranking": "direct_rank"}


class Meter:
    """Largest values SEEN, None = not measured: PyTorch's allocated and reserved peaks, the memory used on the whole device
    (total - free, every process, with the CUDA context) at the moments ``sample`` was called - that one can miss a short
    peak - and this process's peak RAM. Saved with every checkpoint and evaluated part, merged back by --resume."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.peak = dict.fromkeys(("allocated_mb", "reserved_mb", "device_used_mb_sampled", "rss_mb"))

    def merge(self, other: dict | None) -> None:
        self.peak = HC.merge_peaks(self.peak, other or {})

    def sample(self) -> None:
        now = {"rss_mb": ES.peak_rss_mb()}
        if self.cuda:
            free, total = torch.cuda.mem_get_info()
            now.update(allocated_mb=torch.cuda.max_memory_allocated() / 2**20, reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
                       device_used_mb_sampled=(total - free) / 2**20)
        self.merge(now)


def load_reference(path: Path, cfg: HC.ConditionalConfig, base_toml: str, data_sha: str, encoder_sha: str,
                   smoke: bool):
    """(method prefix, weights, config, provenance) of a finished direct run with the same encoder, data, damages, examples,
    communities, network, optimiser and training seed. Its loss is what names it; epoch limits may differ. A full run needs FULL
    references (a smoke model saw a handful of examples); a smoke run may use full or smoke ones."""
    if not (path / "summary.json").exists():
        raise SystemExit(f"--reference-run: {path} is not a finished run")
    info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    if info["smoke"] and not smoke:
        raise SystemExit(f"--reference-run: {path} is a smoke run; a full run must be compared with a fully trained model")
    raw = tomllib.loads((path / "config_diffusion.toml").read_text(encoding="utf-8"))
    mine = tomllib.loads(HD.pilot_config_to_toml(cfg))
    loss = raw["model"].get("loss", "x0_mse")
    if raw["model"].get("kind") != "direct" or loss not in REFERENCES:
        raise SystemExit(f"--reference-run: {path} must be a direct model trained with one of {list(REFERENCES)}")
    if loss == "ranking_plus_mse" and raw["model"]["mse_weight"] != cfg.model.mse_weight:
        raise SystemExit(f"--reference-run: {path} has another mse_weight")
    for c in (raw, mine):
        c["examples"].pop("evaluate_train", None)
        c["communities"].pop("accepted_failures")
        for key in ("max_epochs", "patience"):
            c["denoiser"].pop(key)
    for section in ("communities", "denoiser", "examples"):
        if raw[section] != mine[section]:
            raise SystemExit(f"--reference-run: [{section}] differs from this run's config (the training seed must match too)")
    if info["data_sha256"] != data_sha or info["encoder_run"]["encoder_sha256"] != encoder_sha or \
            (path / "config_base.toml").read_text(encoding="utf-8") != base_toml:
        raise SystemExit("--reference-run: the data, the encoder or the encoder run's config differs")
    file = path / f"denoiser_{cfg.communities.rules[0]}.pt"
    return (REFERENCES[loss], torch.load(file, map_location="cpu", weights_only=True), raw,
            {"path": str(path), "commit": info["git"]["commit"], "smoke": info["smoke"], "loss": loss,
             "training_seed": raw["denoiser"]["seed"], "denoiser_sha256": ES.file_sha256(file)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--encoder-run", required=True)
    parser.add_argument("--reference-run", action="append", default=[])
    parser.add_argument("--allow-no-reference", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument("--edges")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import hashlib
    import pandas as pd
    from hypstab.runinfo import git_info, library_versions
    from hypstab.training.autoencoder import build_autoencoder
    log = lambda m: print(m, flush=True)                                     # noqa: E731
    enc_run = Path(args.encoder_run)
    base_raw = tomllib.loads((enc_run / "config.toml").read_text(encoding="utf-8"))
    if args.edges:
        base_raw["data"]["edges_path"] = args.edges
    base = H.hepth_config_from_dict(base_raw)
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke:
        raw["denoiser"]["max_epochs"], raw["denoiser"]["patience"] = 2, 2
        raw["epoch_choice"]["check_epochs"] = [0, 1]
    cfg = HC.conditional_config_from_dict(ES.apply_overrides(raw, args.set))
    cfg.check_against(base)
    rule, level, margin = cfg.communities.rules[0], cfg.sampling.selection_level, cfg.comparison.practical_margin
    run_dir = Path(args.run_dir or Path(base.run.output_root) / f"{base.run.name}_conditional{'_smoke' if args.smoke else ''}")
    if (run_dir / "summary.json").exists():
        raise SystemExit(f"{run_dir} holds a finished run; choose another --run-dir")
    data_sha = hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest()
    if json.loads((enc_run / "run_info.json").read_text(encoding="utf-8")).get("data_sha256") != data_sha:
        raise SystemExit("the encoder run was trained on another data file (SHA-256 differs)")
    encoder_sha = ES.file_sha256(enc_run / "encoder.pt")
    cfg_toml, base_toml = HD.pilot_config_to_toml(cfg), H.hepth_config_to_toml(base)
    device = DS.resolve_device(base.run.device)
    references, reference_info = {}, {}
    for path in args.reference_run:
        name, state, ref_raw, provenance = load_reference(Path(path), cfg, base_toml, data_sha, encoder_sha, args.smoke)
        if name in references:
            raise SystemExit(f"--reference-run: two runs of {name}")
        references[name], reference_info[name] = (state, ref_raw), provenance
    if "direct_combined" not in references and not args.allow_no_reference:
        raise SystemExit("the primary comparison needs --reference-run <direct ranking_plus_mse run of the same seed> "
                         "(or --allow-no-reference)")
    info = {"git": git_info(), "versions": library_versions(), "device": str(device), "smoke": args.smoke,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "argv": sys.argv, "data_sha256": data_sha,
            "code_state": ES.code_state(),
            "encoder_run": {"path": str(enc_run), "encoder_sha256": encoder_sha, "config_sha256": ES.file_sha256(enc_run / "config.toml")},
            "reference_runs": reference_info}
    run_dir.mkdir(parents=True, exist_ok=True)
    started_before = (run_dir / "run_info.json").exists()
    if args.resume:
        if not started_before:
            raise SystemExit(f"--resume: nothing to resume in {run_dir}")
        first = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        shas = lambda refs: {k: v["denoiser_sha256"] for k, v in refs.items()}                          # noqa: E731
        code = lambda x: (x["code_state"]["commit"], x["code_state"]["tracked_changes_sha256"])          # noqa: E731
        for what, same in (
                ("config", DS.comparable_toml((run_dir / "config_diffusion.toml").read_text(encoding="utf-8")) == DS.comparable_toml(cfg_toml)),
                ("encoder run's config", (run_dir / "config_base.toml").read_text(encoding="utf-8") == base_toml),
                ("data file or encoder", (first["data_sha256"], first["encoder_run"]["encoder_sha256"]) == (data_sha, encoder_sha)),
                ("--reference-run", shas(first["reference_runs"]) == shas(reference_info)),
                ("smoke setting", first["smoke"] == args.smoke), ("code", code(first) == code(info))):
            if not same:
                raise SystemExit(f"--resume: the {what} differs from the interrupted run's")
        number = len(list(run_dir.glob("run_info_resume_*.json"))) + 1
        ES.atomic_write_text(run_dir / f"run_info_resume_{number}.json", json.dumps({**info, "config_diffusion": cfg_toml}, indent=2))
    else:
        if started_before:
            raise SystemExit(f"{run_dir} holds an interrupted run; use --resume or another --run-dir")
        ES.atomic_write_text(run_dir / "config_diffusion.toml", cfg_toml)
        ES.atomic_write_text(run_dir / "config_base.toml", base_toml)
        ES.atomic_write_text(run_dir / "run_info.json", json.dumps(info, indent=2))

    parts_dir = run_dir / "eval_parts"
    parts_dir.mkdir(exist_ok=True)
    meter, seconds = Meter(device), {}

    def saved(name: str, compute):
        """compute() once; kept with its time and GPU peaks so that --resume loses neither."""
        path = parts_dir / f"{name}.pt"
        if path.exists():
            part = torch.load(path, weights_only=False)
            log(f"[{name}] loaded from {path.name}")
        else:
            began = time.time()
            part = {"value": compute(), "seconds": time.time() - began}
            meter.sample()
            part["peaks"] = dict(meter.peak)
            HD._save_atomic(part, path)
        seconds[name] = part["seconds"]
        meter.merge(part["peaks"])
        return part["value"]

    # ---- 1. examples and communities (as the direct runs)
    began = time.time()
    cit = H.load_hepth(base.data)
    split = H.chronological_split(cit.month, base.split)
    small = lambda cap: min(5, cap) if args.smoke else cap                                              # noqa: E731
    tr_kw = {"centre_cap": small(cfg.examples.train_max_centres_per_damage), **({"limit_windows": 3} if args.smoke else {})}
    va_kw = {"centre_cap": small(cfg.examples.val_max_centres_per_damage), **({"limit_windows": 1} if args.smoke else {})}
    sets, stats = {}, {}
    sets["train"], stats["train"] = HE.build_examples(cit, split, base, "train", **tr_kw)
    sets["validation"], stats["validation"] = HE.build_examples(cit, split, base, "validation", **va_kw)
    if base.encoder_training.holdout_val_series > 0:
        sets["holdout"], stats["holdout"] = HE.build_examples(cit, split, base, "validation", holdout=True, **va_kw)
    seconds["examples"] = time.time() - began
    log("examples: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + f"; leakage checks passed; {seconds['examples']:.0f} s")
    ES.atomic_write_text(run_dir / "examples.json", json.dumps(stats, indent=2, default=float))
    pd.DataFrame([row for name, examples in sets.items() for row in HD.example_fingerprints(examples, name)]).to_csv(
        run_dir / "example_fingerprints.csv", index=False)
    model = build_autoencoder(sets["train"][0].features.shape[1], base).to(device)
    model.load_state_dict(torch.load(enc_run / "encoder.pt", map_location="cpu", weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    began, parts, records = time.time(), {}, []
    cache = HD.CommunityCache(run_dir / f"communities_{rule}.pt")
    for name, examples in sets.items():
        log(f"[communities {rule}] {name}: {len(examples)} examples")
        try:
            parts[name] = HD.ensure_partitions(model, examples, rule, cfg, base, encoder_sha, cache, device, log, records=records)
        except HD.CommunityFailure as failure:
            ES.atomic_write_text(run_dir / "community_failure.json", json.dumps({"group": name, **failure.details}, indent=2))
            raise SystemExit(f"STOPPED: K-means {failure.details['problem']}; details in {run_dir / 'community_failure.json'}; to accept "
                             f"THIS example only, add its cache_key to communities.accepted_failures and --resume")
    pd.DataFrame(records).to_csv(run_dir / "communities.csv", index=False)
    seconds["communities"] = time.time() - began

    # ---- 2. training
    primary = [i for i, e in enumerate(sets["validation"]) if e.level == level]
    val_primary, val_parts = [sets["validation"][i] for i in primary], [parts["validation"][i] for i in primary]
    final, ckpt = run_dir / f"denoiser_{rule}.pt", run_dir / f"checkpoint_{rule}.pt"
    if final.exists():
        denoiser = HD.build_denoiser(base.encoder.dim, cfg).to(device)
        denoiser.load_state_dict(torch.load(final, map_location="cpu", weights_only=True))
        denoiser.eval()
        training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
        log("[train] finished earlier, loaded")
    else:
        denoiser, training = HC.train_conditional(model, sets["train"], parts["train"], val_primary, val_parts, cfg, base, device, log,
                                                  ckpt, args.resume and ckpt.exists(), run_dir, meter)
        pd.DataFrame(training.pop("history")).to_csv(run_dir / "history.csv", index=False)
        meter.sample()
        training["peaks"] = dict(meter.peak)
        ES.atomic_write_text(run_dir / "training.json", json.dumps(training, indent=2, default=float))
        ES.atomic_torch_save(denoiser.state_dict(), final)                           # LAST: training finished
    history = pd.read_csv(run_dir / "history.csv")
    seconds["training"] = float(history["seconds"].sum())                            # complete after a resume too
    meter.merge(training["peaks"])
    log(f"[train] best epoch {training['best_epoch']} of {training['epochs_run']}, {seconds['training']:.0f} s")

    # ---- 3. evaluation: baselines, references, the full chain
    tie = base.encoder_training.tie_seed
    ref_nets = {}
    for name, (state, ref_raw) in references.items():
        net = HD.build_denoiser(base.encoder.dim, cfg).to(device)
        net.load_state_dict(state)
        ref_nets[name] = (net.eval(), HC.direct_view(ref_raw, cfg))

    def rows_of(group: str, scored: dict) -> list[dict]:
        out = []
        for method, (scores, info_rows) in scored.items():
            rs = HE.evaluate(sets[group], scores, tie, method)
            for r, extra in zip(rs, info_rows or [{}] * len(rs)):
                r.update(extra)
            out += rs
        return out

    def baselines(group: str) -> dict:
        exs, nodes = sets[group], base.encoder_training.batch_max_nodes
        return {"encoder": (HE.model_scores(model, exs, base, device, nodes), None),
                "adamic_adar": ([HE.adamic_adar(e.ex, "adamic_adar") for e in exs], None),
                "random": ([np.zeros(len(e.ex.candidates)) for e in exs], None),
                "oracle_target": (HD.oracle_scores(model, exs, base, device, nodes), None)}

    results, diagnosed = {}, None
    for group in [g for g in ("validation", "holdout") if g in sets]:
        rows = saved(f"{group}__baselines", lambda: rows_of(group, baselines(group)))
        for name, (net, view) in ref_nets.items():
            rows += saved(f"{group}__{name}", lambda: rows_of(group, HC.direct_pass(
                net, model, sets[group], parts[group], view, base, device, name)))

        def chain() -> dict:
            diag = HC.StepDiagnostics(cfg, base, HC.schedule_of(cfg, base.geometry.curvature)) if group == "validation" else None
            scored = HC.conditional_pass(denoiser, model, sets[group], parts[group], cfg, base, device, cfg.sampling.noise_seed,
                                         True, diag, log, group, meter)
            return {"rows": rows_of(group, scored), "diagnostics": diag.finish() if diag else None}

        part = saved(f"{group}__conditional", chain)
        rows += part["rows"]
        diagnosed = part["diagnostics"] or diagnosed
        results[group] = rows

    # ---- 4. dependence on the start noise; short against full chain
    noise_table = []
    main = [r for r in results["validation"] if r["method"] == "cond_diffusion" and r["level"] == level]
    for seed in cfg.sampling.extra_noise_seeds:
        rs = saved(f"validation_primary__noise_{seed}", lambda: HE.evaluate(val_primary, HC.conditional_pass(
            denoiser, model, val_primary, val_parts, cfg, base, device, seed, False, None, log, f"noise {seed}", meter)["cond_diffusion"][0],
            tie, "other_noise"))
        noise_table.append((seed, rs))
    noise_rows = []
    for seed, rs in [(cfg.sampling.noise_seed, main), *noise_table]:
        similar = HD.repair_similarity(main + [{**r, "method": "other"} for r in rs], "cond_diffusion", "other")
        for attack in H.ATTACKS:
            mine = [r for r in rs if r["attack"] == attack]
            noise_rows.append({"noise_seed": seed, "result_seed": seed == cfg.sampling.noise_seed, "attack": attack,
                               "recovery_realised": sum(r["realised_hits"] for r in mine) / max(sum(r["m"] for r in mine), 1),
                               "same_added_edges_as_result": similar[f"{attack}|{level}"]["same_added_edges"]})
    check = None
    if cfg.epoch_choice.check_epochs:
        def run_check() -> dict:
            states = {e: torch.load(run_dir / f"snapshot_epoch_{e}.pt", map_location="cpu", weights_only=True)
                      for e in cfg.epoch_choice.check_epochs if (run_dir / f"snapshot_epoch_{e}.pt").exists()}
            states[training["best_epoch"]] = {k: v.cpu() for k, v in denoiser.state_dict().items()}
            return HC.epoch_check(states, model, val_primary, val_parts, cfg, base, device, log)
        check = saved("epoch_check", run_check)
        pd.DataFrame(check["table"]).to_csv(run_dir / "epoch_check.csv", index=False)

    # ---- 5. outputs
    drop = lambda rs: [{k: v for k, v in r.items() if k != "added_keys"} for r in rs]                  # noqa: E731
    pd.DataFrame(drop(results["validation"])).to_csv(run_dir / "evaluation.csv", index=False)
    if "holdout" in results:
        pd.DataFrame(drop(results["holdout"])).to_csv(run_dir / "evaluation_holdout.csv", index=False)
    of = lambda group, method: [r for r in results[group] if r["method"] == method]                    # noqa: E731
    methods = {g: list(dict.fromkeys(r["method"] for r in rs)) for g, rs in results.items()}
    pd.DataFrame([{"group": g, **line} for g in results for m in methods[g] for line in HD.added_edges_table(of(g, m), sets[g])]).to_csv(
        run_dir / "added_edges.csv.gz", index=False)
    pd.DataFrame([r for m in methods["validation"] for r in HE.pe_table(of("validation", m), sets["validation"])]).to_csv(
        run_dir / "pe.csv", index=False)
    pd.DataFrame(diagnosed["steps"]).to_csv(run_dir / "step_diagnostics.csv", index=False)
    pd.DataFrame(diagnosed["start"]).to_csv(run_dir / "start_signal.csv", index=False)
    pd.DataFrame(noise_rows).to_csv(run_dir / "noise_seeds.csv", index=False)
    against = [m for m in ("direct_combined", "direct_rank", "encoder", "adamic_adar", "random", "cond_one_step",
                           "cond_model_sized_random_direction") if m in methods["validation"]]
    comparisons = [("cond_diffusion", b) for b in against]
    comparisons += [(a, "encoder") for a in ("cond_one_step", "cond_centre_only", "cond_others_only", "direct_combined",
                                             "direct_combined_centre_only", "direct_combined_others_only") if a in methods["validation"]]
    if "direct_combined" in ref_nets:
        comparisons.append(("cond_one_step", "direct_combined"))
    bootstrap = {g: {f"{a} minus {b}": HD.paired_bootstrap(rs, a, b, cfg.comparison) for a, b in comparisons} for g, rs in results.items()}
    similarity = {g: {f"cond_diffusion vs {b}": HD.repair_similarity(rs, "cond_diffusion", b) for b in against} for g, rs in results.items()}
    primary_name = "cond_diffusion minus direct_combined"
    screen = HC.screening(bootstrap["validation"][primary_name], level, margin) if primary_name in bootstrap["validation"] else None
    meter.sample()
    evaluation = {f"{g}__{n}": seconds[f"{g}__{n}"] for g in results for n in ("baselines", "conditional", *ref_nets)}
    extras = {k: v for k, v in seconds.items() if k == "epoch_check" or "__noise_" in k}
    cost = HC.cost_report(history["seconds"].tolist(), evaluation, extras, meter.peak, cfg, args.smoke)
    summary = {"selected": "cond_diffusion", "training": training, "communities": {"partitions": len(records)},
               "results": ES.summarise(results["validation"]),
               "results_holdout": ES.summarise(results["holdout"]) if "holdout" in results else None,
               "paired_bootstrap": bootstrap, "repair_similarity": similarity, "screening_after_one_seed": screen,
               "start_check": diagnosed["start_check"], "noise_seeds": noise_rows, "epoch_check": check, "cost": cost,
               "seconds": seconds, "reference_runs": reference_info,
               "notes": ["the extra series are other damages in the same validation windows, not an independent test",
                         "the differences between two methods as implemented do not isolate one component",
                         "step diagnostics are descriptive; they do not prove why a chain does well or badly"]}
    ES.atomic_write_text(run_dir / "summary.json", json.dumps(summary, indent=2, default=float))

    for g in results:
        for key, v in ES.summarise(results[g]).items():
            if key.endswith(f"|{level}"):
                log(f"{g} {key:<62} recovery realised {v['recovery_realised']:.3f} (expected {v['recovery_expected']:.3f})")
    for g, block in bootstrap.items():
        for name, values in block.items():
            for key, v in values.items():
                if key.endswith(f"|{level}"):
                    x = v["realised"]
                    log(f"BOOTSTRAP {g} {name} {key}: {x['difference']:+.3f}, whole windows [{x['window']['low']:+.3f}, "
                        f"{x['window']['high']:+.3f}], higher in {x['windows_a_higher']}/{x['windows']} windows")
    for row in diagnosed["steps"]:
        log(f"STEP {row['step']:>4} from {row['source']:<9} {row['attack']:<13} recovery {row['recovery_realised']:.3f} rank loss "
            f"{row['rank_loss']:.3f} | x0 MSE centre {row['x0_mse_centre']:.3f} candidates {row['x0_mse_candidates']:.4f} all "
            f"{row['x0_mse_all']:.4f} | gap/noise centre {row['gap_over_noise_centre']:.2f} all {row['gap_over_noise_all']:.2f}")
    c = diagnosed["start_check"]
    log(f"START CHECK first-prediction repairs different from the pure-noise start: {c['first_prediction_repairs_different_from_pure_noise_start']} "
        f"(limit {c['limit']}) -> {'EXCEEDED: report and discuss' if c['exceeds_limit'] else 'within the limit'}")
    for row in noise_rows:
        log(f"NOISE SEED {row['noise_seed']} {row['attack']}: recovery realised {row['recovery_realised']:.3f}, same edges as the result "
            f"{row['same_added_edges_as_result']:.3f}")
    if check:
        for name in ("short_loss_vs_full_loss", "short_loss_vs_full_recovery"):
            log(f"EPOCH CHECK {name}, {check['pairs']} pairs of checked epochs: " + ", ".join(f"{k} {v}" for k, v in check[name].items()))
        log(f"EPOCH CHECK best among the checked epochs only: {check['best_among_checked_epochs']}; the chosen epoch stays "
            f"{training['best_epoch']}")
    m, p = cost["measured"], cost["projection_full_run"]
    log(f"COST MEASURED {m['epochs']} epochs, {m['mean_seconds_per_epoch']:.0f} s each = {m['training_hours']:.2f} h; evaluation "
        f"{m['evaluation_hours']:.2f} h; not counted: {({k: round(v, 2) for k, v in m['not_counted_extras_hours'].items()})} h")
    if p:
        log(f"COST PROJECTED to a full run (estimate): {p['hours_from']:.2f} h with {p['epochs_from']} epochs to {p['hours_to']:.2f} h with "
            f"{p['epochs_to']} epochs")
    log(f"COST time: {cost['time']} ({cfg.limits.hours_per_seed} h); GPU memory: {cost['gpu_memory']} ({cfg.limits.gpu_gb} GB); peaks "
        f"{cost['peaks']}")
    log(f"SCREENING after one seed: {screen if screen else 'no direct_combined reference, no primary comparison'}")
    log(f"done -> {run_dir}")


if __name__ == "__main__":
    main()
