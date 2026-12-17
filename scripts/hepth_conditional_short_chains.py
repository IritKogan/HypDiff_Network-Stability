"""DIAGNOSTIC of a finished HepTh conditional diffusion run: do NEW chains with three or four steps, with the weights of a saved epoch, recover
more than its first step? No training. It never chooses a route and never changes the run.

Usage (from the repository root):
    python scripts/hepth_conditional_short_chains.py --config configs/hypstab/hepth_short_chains.toml --run DIR --first-step DIR
        --trajectory DIR --encoder-run DIR --output NEW_DIR [--allow-smoke]

--run = a finished NON-smoke run of scripts/hepth_conditional.py; --first-step, --trajectory = the finished outputs of
hepth_conditional_first_step.py and hepth_conditional_trajectory.py for it. All are read, never written. Validation windows only, primary level.

A new chain with few steps is not the same as stopping inside the chain of 1000 steps (the trajectory check).
1. Same examples (fingerprints), candidates, partitions (cache), weights (SHA-256) and start noise as before.
2. Per noise seed ONE pass: every graph is encoded once, and every result is decoded once from that encoding. ``stopped`` is the x0
   prediction at its last step inside the pass of ``stopped_then_end``, so the two share exactly the same start. Never a noisy state.
3. CHECK: the first step must agree with the saved one, else the script STOPS before any route is evaluated.
4. Per seed and attack: recovery of the first step, the three routes and the saved direct model; every route minus the first step and minus the
   direct model, and stopped_then_end minus stopped (paired, whole-window bootstrap). Labels are used for the evaluation only.

READING, fixed before the results: a route shows a GAIN over the first step in an attack iff the interval is above 0 with BOTH noise seeds. The
steps were chosen after the trajectory had been seen on the same examples, one training seed; the noise seeds share examples and weights. So
even a gain is a lead for another evaluation, not a result, and no gain does not refute another training.
Outputs: table.csv, differences.csv, examples.csv, consistency.json, summary.json.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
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
from hypstab.config import ConfigError, _build  # noqa: E402

_spec = importlib.util.spec_from_file_location("hepth_conditional_trajectory_script", REPO_ROOT / "scripts" / "hepth_conditional_trajectory.py")
TS = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = TS                                                 # dataclasses look their module up
_spec.loader.exec_module(TS)
FS, MS, ES, CS = TS.FS, TS.MS, TS.ES, TS.CS
ROUTES = ("to_end", "stopped", "stopped_then_end")


@dataclass(frozen=True)
class RoutesSection:
    to_end: tuple[int, ...]
    stopped: tuple[int, ...]
    stopped_then_end: tuple[int, ...]

    def validate(self) -> None:
        for name in ROUTES:
            steps = getattr(self, name)
            if len(steps) < 2 or list(steps) != sorted(set(steps), reverse=True) or steps[-1] < 0:
                raise ConfigError(f"routes.{name}: at least two steps, strictly decreasing, >= 0")
        if self.to_end[-1] != 0 or self.stopped[-1] == 0 or self.stopped_then_end != (*self.stopped, 0):
            raise ConfigError("routes: to_end ends at 0; stopped ends above 0; stopped_then_end = stopped + [0]")


@dataclass(frozen=True)
class ConsistencySection:
    max_first_step_difference: float
    min_same_hits: float

    def validate(self) -> None:
        if not all(0 <= v <= 1 for v in (self.max_first_step_difference, self.min_same_hits)):
            raise ConfigError("consistency: every value in [0, 1]")


@dataclass(frozen=True)
class ShortChainsConfig:
    epoch: int
    noise_seeds: tuple[int, ...]
    routes: RoutesSection
    consistency: ConsistencySection

    def validate(self) -> None:
        self.routes.validate()
        self.consistency.validate()
        if self.epoch < 0 or len(self.noise_seeds) != 2 or len(set(self.noise_seeds)) != 2:
            raise ConfigError("epoch >= 0; noise_seeds: exactly two different ones")

    def check_against(self, cfg: HC.ConditionalConfig) -> None:
        if {getattr(self.routes, name)[0] for name in ROUTES} != {cfg.diffusion.timesteps - 1}:
            raise ConfigError("every route must start at the run's first step (timesteps - 1)")
        if set(self.noise_seeds) != {cfg.epoch_choice.noise_seed, cfg.sampling.noise_seed}:
            raise ConfigError("noise_seeds must be the run's epoch-check seed and its result seed")


def config_from_dict(raw: dict) -> ShortChainsConfig:
    config = _build(ShortChainsConfig, raw, prefix="")
    config.validate()
    return config


@torch.no_grad()
def route_scores(denoiser, model, examples, parts, cfg: HC.ConditionalConfig, base, device, noise_seed: int,
                 routes: RoutesSection) -> tuple[dict[str, list], dict[str, list]]:
    """({first_step | route: candidate logits}, {the same: size of the correction}). One encoding per graph, one decoding per result; the
    target is never computed."""
    schedule, out, info = HC.schedule_of(cfg, base.geometry.curvature), {}, {}
    denoiser.eval()
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = HD.batch_latents(model, examples, idx, parts, base, device, with_target=False)
        adj = HD.visible_block_adjacency(examples, idx, lat.offsets, device)
        noise = HC.start_noise(examples, idx, lat, noise_seed)
        end = HC.reverse_chain(denoiser, lat, adj, noise, schedule, list(routes.to_end))[0]
        last = routes.stopped[-1]
        then_end, first, kept = HC.reverse_chain(denoiser, lat, adj, noise, schedule, list(routes.stopped_then_end), (last,))
        x0_at_stop = kept[last][1].to(device)                                # (x_t, x0 prediction): the prediction, not the noisy state
        HC._scores({"first_step": first, "to_end": end, "stopped": x0_at_stop, "stopped_then_end": then_end}, lat, examples, idx, model,
                   base, out, info)
    return out, info


def gains(differences: list[dict], seeds: tuple[int, ...]) -> dict:
    """The fixed reading: per route and attack, is the interval against the first step above 0 with every noise seed?"""
    low = {(d["noise_seed"], d["attack"], d["a"]): d["low"] for d in differences if d["b"] == "first_step"}
    return {route: {attack: all(low[seed, attack, route] > 0 for seed in seeds) for attack in H.ATTACKS} for route in ROUTES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--config", "--run", "--first-step", "--trajectory", "--encoder-run", "--output"):
        parser.add_argument(name, required=True)
    parser.add_argument("--allow-smoke", action="store_true", help="tests only")
    args = parser.parse_args()

    import pandas as pd
    from hypstab.runinfo import git_info, library_versions, resolve_device
    from hypstab.training.autoencoder import build_autoencoder
    log = lambda m: print(m, flush=True)                                     # noqa: E731
    started = time.time()
    run, first_dir, path_dir, enc_run, out_dir = (Path(p) for p in (args.run, args.first_step, args.trajectory, args.encoder_run, args.output))
    raw_text = Path(args.config).read_text(encoding="utf-8")
    conf = config_from_dict(tomllib.loads(raw_text))
    for folder in (run, first_dir, path_dir):
        if not (folder / "summary.json").exists():
            raise SystemExit(f"{folder} is not finished")
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; choose another --output")
    run_info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if run_info["smoke"] and not args.allow_smoke:
        raise SystemExit(f"{run} is a smoke run")
    base = H.hepth_config_from_dict(tomllib.loads((run / "config_base.toml").read_text(encoding="utf-8")))
    cfg = HC.load_conditional_config(run / "config_diffusion.toml")
    conf.check_against(cfg)
    encoder_sha = ES.file_sha256(enc_run / "encoder.pt")
    if hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest() != run_info["data_sha256"] or \
            encoder_sha != run_info["encoder_run"]["encoder_sha256"]:
        raise SystemExit("the data file or the encoder differs from the run's")
    rule, level, margin = cfg.communities.rules[0], cfg.sampling.selection_level, cfg.comparison.practical_margin
    chosen = json.loads((run / "training.json").read_text(encoding="utf-8"))["best_epoch"]
    weights = run / (f"denoiser_{rule}.pt" if conf.epoch == chosen else f"snapshot_epoch_{conf.epoch}.pt")
    old = json.loads((first_dir / "summary.json").read_text(encoding="utf-8"))
    path = json.loads((path_dir / "summary.json").read_text(encoding="utf-8"))
    sha = ES.file_sha256(weights) if weights.exists() else None
    if sha is None or old["weights_sha256"].get(str(conf.epoch)) != sha or path["weights_sha256"] != sha or path["epoch"] != conf.epoch:
        raise SystemExit(f"the weights of epoch {conf.epoch} are missing or are not those of {first_dir} and {path_dir}")

    # ---- 1. the run's own validation examples, partitions and weights; the saved first step and direct model on exactly these examples
    cit = H.load_hepth(base.data)
    split = H.chronological_split(cit.month, base.split)
    cap = cfg.examples.val_max_centres_per_damage
    kw = {"centre_cap": min(5, cap), "limit_windows": 1} if run_info["smoke"] else {"centre_cap": cap}
    examples = HE.build_examples(cit, split, base, "validation", **kw)[0]
    prints = pd.read_csv(run / "example_fingerprints.csv")
    theirs = prints[prints["group"] == "validation"].reset_index(drop=True)
    mine = pd.DataFrame(HD.example_fingerprints(examples, "validation"))
    if not theirs.astype(str).equals(mine[list(theirs.columns)].astype(str)):
        raise SystemExit("STOPPED: the examples are not the run's (fingerprints differ)")
    examples = [e for e in examples if e.level == level]
    log(f"examples: {len(examples)} validation at level {level}, fingerprints as in the run")
    here = [{"window": e.window, "attack": e.attack, "level": e.level, "series": e.series, "centre": e.ex.centre, "m": e.ex.m} for e in examples]
    saved_first = pd.read_csv(first_dir / "first_step.csv")
    saved_first = saved_first[saved_first["method"] == f"first_step_epoch_{conf.epoch}"]
    direct_file = run / "eval_parts" / "validation__direct_combined.pt"
    if not direct_file.exists():
        raise SystemExit("the run has no direct_combined reference: nothing to compare with")
    direct = [r for r in torch.load(direct_file, weights_only=False)["value"] if r["method"] == "direct_combined" and r["level"] == level]
    for name, saved in (("first step", saved_first.to_dict("records")), ("direct model", direct)):
        wrong = TS.same_examples(here, saved)
        if wrong:
            raise SystemExit(f"STOPPED: the examples of the saved {name} are not the run's: {wrong}; nothing was computed")
    device = resolve_device(base.run.device)
    model = build_autoencoder(examples[0].features.shape[1], base).to(device)
    model.load_state_dict(torch.load(enc_run / "encoder.pt", map_location="cpu", weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with tempfile.TemporaryDirectory() as tmp:                               # a copy: the run's folder is never written
        cache = HD.CommunityCache(Path(shutil.copy(run / f"communities_{rule}.pt", Path(tmp) / "communities.pt")))
        MS.require_cached({"validation": examples}, cache, rule, cfg, base, encoder_sha)
        parts = HD.ensure_partitions(model, examples, rule, cfg, base, encoder_sha, cache, device, log)
    net = HD.build_denoiser(base.encoder.dim, cfg).to(device)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    tie, result_seed, meter = base.encoder_training.tie_seed, cfg.sampling.noise_seed, CS.Meter(device)

    # ---- 2. one pass per noise seed; 3. the first step is checked before any route is evaluated
    passes = {}
    for seed in conf.noise_seeds:
        passes[seed] = route_scores(net, model, examples, parts, cfg, base, device, seed, conf.routes)
        meter.sample()
    key = ["window", "attack", "series", "centre"]
    saved_check = next(c for c in old["epoch_check_noise"] if c["epoch"] == conf.epoch)
    first_rows, checks = {}, []
    for seed in conf.noise_seeds:
        first_rows[seed] = HE.evaluate(examples, passes[seed][0]["first_step"], tie, "first_step")
        joined = pd.DataFrame(first_rows[seed])[[*key, "realised_hits"]].merge(saved_first[[*key, "realised_hits"]], on=key,
                                                                               suffixes=("", "_saved"), validate="one_to_one")
        for attack in H.ATTACKS:
            new, same = FS.recovery(first_rows[seed], attack), None
            if seed == result_seed:
                before = FS.recovery(saved_first.to_dict("records"), attack)
                j = joined[joined["attack"] == attack]
                same = float((j["realised_hits"] == j["realised_hits_saved"]).mean())
            else:
                before = saved_check[f"first_step_{attack}"]                 # for this seed only the recovery was saved
            ok = abs(new - before) <= conf.consistency.max_first_step_difference + 1e-12 and \
                (same is None or same >= conf.consistency.min_same_hits)
            checks.append({"noise_seed": seed, "attack": attack, "new": new, "saved": float(before), "same_hits": same, "ok": bool(ok)})
            log(f"CONSISTENCY first step, noise {seed} {attack}: {new:.4f}, saved {before:.4f}" + (
                "" if same is None else f", same NUMBER of recovered citations in {same:.3f} of the examples") + f" -> {'ok' if ok else 'DIFFERENT'}")
    out_dir.mkdir(parents=True)
    ES.atomic_write_text(out_dir / "config_short_chains.toml", raw_text)
    ES.atomic_write_text(out_dir / "consistency.json", json.dumps({"first_step": checks}, indent=2))
    if not all(c["ok"] for c in checks):
        raise SystemExit("STOPPED: the saved first step did not come out again; no route was evaluated")

    # ---- 4. evaluation
    table, differences, per_example = [], [], []
    pairs = [(route, other) for route in ROUTES for other in ("first_step", "direct_combined")] + [("stopped_then_end", "stopped")]
    pairs.append(("first_step", "direct_combined"))
    for seed in conf.noise_seeds:
        scores, info = passes[seed]
        rows = first_rows[seed] + [r for route in ROUTES for r in HE.evaluate(examples, scores[route], tie, route)]
        for name in ("first_step", *ROUTES, "direct_combined"):
            mine = [r for r in rows if r["method"] == name] if name != "direct_combined" else direct
            for attack in H.ATTACKS:
                line = {"noise_seed": seed, "method": name, "attack": attack, "recovery_realised": FS.recovery(mine, attack)}
                if name in scores:
                    here_info = [x for x, e in zip(info[name], examples, strict=True) if e.attack == attack]
                    line.update({k: float(np.nanmean([x[k] for x in here_info])) for k in here_info[0] if k.startswith("correction_ms_")})
                table.append(line)
        for a, b in pairs:
            for name, block in HD.paired_bootstrap(rows + direct, a, b, cfg.comparison).items():
                differences.append({"noise_seed": seed, "attack": name.split("|")[0], "a": a, "b": b, **HC.describe_difference(block, margin)})
        per_example += [{"noise_seed": seed, **{k: v for k, v in r.items() if k != "added_keys"}} for r in rows]
    pd.DataFrame(table).to_csv(out_dir / "table.csv", index=False)
    pd.DataFrame(differences).to_csv(out_dir / "differences.csv", index=False)
    pd.DataFrame(per_example).to_csv(out_dir / "examples.csv", index=False)
    marked = path.get("seeds_not_valid", [])
    summary = {"purpose": "exploratory diagnostic of a finished run; no route is chosen and the run's result does not change", "argv": sys.argv,
               "git": git_info(), "code_state": ES.code_state(), "versions": library_versions(), "device": str(device), "run": str(run),
               "first_step": str(first_dir), "trajectory": str(path_dir), "epoch": conf.epoch, "weights_sha256": sha, "level": level,
               "examples": len(examples), "routes": {name: list(getattr(conf.routes, name)) for name in ROUTES},
               "steps_chosen_after_seeing_validation": True, "result_seed": result_seed, "consistency": {"first_step": checks},
               "marked_not_valid_in_the_trajectory_check": marked, "table": table, "differences": differences,
               "gain_over_first_step_with_both_noise_seeds": gains(differences, conf.noise_seeds), "practical_margin": margin,
               "peaks": meter.peak, "seconds": time.time() - started,
               "notes": ["validation windows only", "the steps were chosen after the trajectory had been seen on the same validation examples",
                         "the best route is not a result; a gain would need another evaluation",
                         "two noise seeds, one training seed: not independent replications",
                         "a route's result is the network's x0 prediction at its last step, decoded once",
                         "a seed marked in the trajectory check had two decodings of one step; here every result is decoded once"]}
    ES.atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2, default=float))
    log("EXPLORATORY: the steps were chosen after the trajectory had been seen on these validation examples; no route is a result")
    for seed in conf.noise_seeds:
        log(f"NOISE {seed} ({'result' if seed == result_seed else 'epoch-check'} seed)"
            + (" - marked NOT VALID in the earlier trajectory check (two decodings of step 0); first step reproduced here" if seed in marked else ""))
        for attack in H.ATTACKS:
            log(f"  {attack}: " + ", ".join(f"{t['method']} {t['recovery_realised']:.3f}" for t in table
                                            if (t["noise_seed"], t["attack"]) == (seed, attack)))
            for d in differences:
                if (d["noise_seed"], d["attack"]) == (seed, attack):
                    log(f"    {d['a']} minus {d['b']}: {d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}], higher in "
                        f"{d['windows_higher']}/{d['windows']} -> {d['observed']}")
    log(f"GAIN over the first step with both noise seeds: {summary['gain_over_first_step_with_both_noise_seeds']}")
    log(f"done in {time.time() - started:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
