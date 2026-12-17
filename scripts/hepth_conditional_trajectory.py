"""DIAGNOSTIC of a finished HepTh conditional diffusion run: WHERE along the full chain of a later saved epoch does the recovery fall, and
does any step improve on the first one? No training. It never chooses a step or an epoch and never changes the run.

Usage (from the repository root):
    python scripts/hepth_conditional_trajectory.py --config configs/hypstab/hepth_trajectory.toml --run DIR --first-step DIR
        --encoder-run DIR --output NEW_DIR [--allow-smoke]

--run = a finished NON-smoke run of scripts/hepth_conditional.py; --first-step = the finished output of
scripts/hepth_conditional_first_step.py for that run. Both are read, never written. Validation windows only, the primary damage level.

1. The validation examples must have the run's fingerprints, the partitions come from its cache, the weights are those of --first-step.
2. CONSISTENCY, first step: the saved file must hold exactly the same examples, each once; then, with both noise seeds, the first step must
   agree with the saved values. Else the script STOPS before the long chains.
3. Per noise seed the whole chain (every step). At the fixed steps, per attack: realised recovery of the prediction, ranking loss, and x0 MSE
   and mean squared correction (prediction - condition) for the centre / the candidates / the whole neighbourhood. The same from a state
   built with the TARGET (as in training) and from the CONDITION, by the run's own StepDiagnostics.
   Every row of trajectory.csv, step 0 included, holds only values of the diagnostics' own encoding: recovery, loss, MSE and correction belong
   together. The chain's own output is evaluated apart (end_check_noise_*.json, end_of_chain).
4. CONSISTENCY, end of the chain: with the epoch-check seed the pooled recovery is compared with the run's saved full chain (else flagged).
   Agreement of pooled values is a consistency check, not a proof that every repair is identical. When it fails or there is no saved
   value, or when step 0 as measured adds another SET of edges than the chain's own output in any example, the data are kept for
   inspection (end_check_noise_*.json lists the exchanged edges and their scores), that seed is marked as not valid and NO joint reading
   of the two seeds is made.

READING, fixed before the results. Every step is compared with the FIRST step of the same seed and attack (paired, whole-window bootstrap).
  early_rise      steps whose interval is above 0 with BOTH seeds in the same attack
  lasting_drop    the earliest step from which on every measured step is below the first one by more than the practical margin, both seeds
Many steps are looked at on the same validation examples, one training seed: a rise can be chance, and the best step is NOT a result of the
experiment. An early fall does not show that another training (variant B) fails, a rise does not show that a short chain generalises or
beats the direct model. The seeds share their examples: they are not independent replications.
Outputs: trajectory.csv, differences.csv, examples.csv, end_check_noise_*.json, consistency.json, summary.json.
"""

from __future__ import annotations

import argparse
import dataclasses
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


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                                          # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


FS = _script("hepth_conditional_first_step")
CS = _script("hepth_conditional")
MS, ES = FS.MS, FS.ES


@dataclass(frozen=True)
class ConsistencySection:
    max_first_step_difference: float
    min_same_hits: float
    max_chain_end_difference: float

    def validate(self) -> None:
        if not all(0 <= v <= 1 for v in (self.max_first_step_difference, self.min_same_hits, self.max_chain_end_difference)):
            raise ConfigError("consistency: every value in [0, 1]")


@dataclass(frozen=True)
class TrajectoryConfig:
    epoch: int
    steps: tuple[int, ...]
    noise_seeds: tuple[int, ...]
    consistency: ConsistencySection

    def validate(self) -> None:
        self.consistency.validate()
        if self.epoch < 0 or list(self.steps) != sorted(set(self.steps), reverse=True) or len(self.steps) < 3 or self.steps[-1] != 0:
            raise ConfigError("epoch >= 0; steps: at least three, strictly decreasing, ending at 0")
        if len(set(self.noise_seeds)) != 2 or len(self.noise_seeds) != 2:
            raise ConfigError("noise_seeds: exactly two different ones")

    def check_against(self, cfg: HC.ConditionalConfig) -> None:
        if self.steps[0] != cfg.diffusion.timesteps - 1:
            raise ConfigError("steps must start at the run's first step (timesteps - 1)")
        if set(self.noise_seeds) != {cfg.epoch_choice.noise_seed, cfg.sampling.noise_seed}:
            raise ConfigError("noise_seeds must be the run's epoch-check seed and its result seed")


def config_from_dict(raw: dict) -> TrajectoryConfig:
    config = _build(TrajectoryConfig, raw, prefix="")
    config.validate()
    return config


def same_examples(new: list[dict], saved: list[dict]) -> str | None:
    """None when both lists hold exactly the same examples (key and number of removed citations), each once; else what is wrong. Checked
    BEFORE any tolerance: a share of agreeing examples means nothing when some are missing."""
    identity = lambda r: (int(r["window"]), str(r["attack"]), round(float(r["level"]), 6), int(r["series"]), int(r["centre"]), int(r["m"]))  # noqa: E731
    a, b = [identity(r) for r in new], [identity(r) for r in saved]
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        return f"duplicates: {len(a) - len(set(a))} new, {len(b) - len(set(b))} saved"
    if set(a) != set(b):
        return f"{len(set(a) - set(b))} examples missing from the saved ones, {len(set(b) - set(a))} only among the saved ones"
    return None


def compare_final_repairs(own: list[dict], final: list[dict], own_scores: list[dict] | None = None,
                          final_scores: list[dict] | None = None) -> dict:
    """The last step as the diagnostics measured it (own) against the chain's output (final): the SETS of added edges of every example; the
    ranking order is not part of a repair (second chat). An equal recovery is not enough: another wrong edge, or opposite changes in two
    examples, leave it unchanged. The two routes encode the graphs separately; on a GPU that can change the last digits of a score.
    With the scores ({edge: score} per row) the size of the difference, and for every changed example the scores of the exchanged edges."""
    problem = same_examples(own, final)
    if problem:
        raise ValueError(f"the final examples differ: {problem}")
    key = lambda r: (int(r["window"]), str(r["attack"]), round(float(r["level"]), 6), int(r["series"]), int(r["centre"]))     # noqa: E731
    other, changed, order_only, largest = {key(r): i for i, r in enumerate(final)}, [], 0, []
    for i, a in enumerate(own):
        j = other[key(a)]
        b = final[j]
        x, y = (own_scores[i], final_scores[j]) if own_scores is not None else ({}, {})
        if x.keys() != y.keys():
            raise ValueError("the two routes scored different candidates")
        gap = max((abs(x[e] - y[e]) for e in x), default=0.0)
        largest.append(gap)
        out, into = sorted(set(a["added_keys"]) - set(b["added_keys"])), sorted(set(b["added_keys"]) - set(a["added_keys"]))
        if out or into:
            row = {**dict(zip(("window", "attack", "level", "series", "centre"), key(a))), "k": len(a["added_keys"]),
                   "only_in_step_0": out, "only_in_final": into}
            if x:
                row.update(max_abs_score_difference=gap, score_range_of_the_candidates=max(y.values()) - min(y.values()),
                           scores_in_step_0={str(e): x[e] for e in out + into}, scores_in_final={str(e): y[e] for e in out + into})
            changed.append(row)
        elif a["added_keys"] != b["added_keys"]:
            order_only += 1
    return {"examples": len(own), "different_sets": len(changed), "exchanged_edges": sum(len(c["only_in_final"]) for c in changed),
            "order_only": order_only, "max_abs_score_difference": max(largest, default=0.0) if own_scores is not None else None,
            "differences": changed}


def edge_scores(examples: list, scores: list) -> list[dict]:
    """{undirected edge key: score} per example, with the keys of HE.evaluate."""
    out = []
    for e, s in zip(examples, scores, strict=True):
        c = e.ex.candidates
        out.append(dict(zip(H.undirected_keys(e.ex.nodes[c[:, 0]], e.ex.nodes[c[:, 1]], e.node_count).tolist(), map(float, s))))
    return out


def rank_loss(examples: list, scores: list, attack: str) -> float | None:
    """Mean ranking loss of the rankable examples of one attack, as StepDiagnostics; None when there is none."""
    losses = [float(HD.example_ranking_loss(torch.as_tensor(s, dtype=torch.float64), e.ex.label))
              for e, s in zip(examples, scores, strict=True) if e.attack == attack and HD.rankable(e)]
    return float(np.mean(losses)) if losses else None


def reading(differences: list[dict], steps: tuple[int, ...], seeds: tuple[int, ...], margin: float) -> dict:
    """The two fixed summaries per attack. ``differences`` = one row per seed, attack and step after the first."""
    table, out = {(d["noise_seed"], d["attack"], d["step"]): d for d in differences}, {}
    later = [s for s in sorted(steps, reverse=True)][1:]
    for attack in H.ATTACKS:
        rise = [s for s in later if all(table[seed, attack, s]["low"] > 0 for seed in seeds)]
        drop = None
        for s in reversed(later):                                            # from the end of the chain backwards
            if not all(table[seed, attack, s]["difference"] < -margin for seed in seeds):
                break
            drop = s
        out[attack] = {"early_rise": rise, "lasting_drop": drop}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--config", "--run", "--first-step", "--encoder-run", "--output"):
        parser.add_argument(name, required=True)
    parser.add_argument("--allow-smoke", action="store_true", help="tests only")
    args = parser.parse_args()

    import pandas as pd
    from hypstab.runinfo import git_info, library_versions, resolve_device
    from hypstab.training.autoencoder import build_autoencoder
    log = lambda m: print(m, flush=True)                                     # noqa: E731
    started = time.time()
    run, first_dir, enc_run, out_dir = (Path(p) for p in (args.run, args.first_step, args.encoder_run, args.output))
    raw_text = Path(args.config).read_text(encoding="utf-8")
    conf = config_from_dict(tomllib.loads(raw_text))
    for folder in (run, first_dir):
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
    cfg = dataclasses.replace(cfg, diagnostics=dataclasses.replace(cfg.diagnostics, steps=conf.steps))       # only WHERE it is measured
    cfg.validate()
    encoder_sha = ES.file_sha256(enc_run / "encoder.pt")
    if hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest() != run_info["data_sha256"] or \
            encoder_sha != run_info["encoder_run"]["encoder_sha256"]:
        raise SystemExit("the data file or the encoder differs from the run's")
    rule, level, margin = cfg.communities.rules[0], cfg.sampling.selection_level, cfg.comparison.practical_margin
    chosen = json.loads((run / "training.json").read_text(encoding="utf-8"))["best_epoch"]
    weights = run / (f"denoiser_{rule}.pt" if conf.epoch == chosen else f"snapshot_epoch_{conf.epoch}.pt")
    old = json.loads((first_dir / "summary.json").read_text(encoding="utf-8"))
    if not weights.exists() or old["weights_sha256"].get(str(conf.epoch)) != ES.file_sha256(weights):
        raise SystemExit(f"the weights of epoch {conf.epoch} are missing or are not those of {first_dir}")

    # ---- 1. the run's own validation examples and partitions, primary level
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
    T, tie, meter = cfg.diffusion.timesteps, base.encoder_training.tie_seed, CS.Meter(device)
    result_seed, check_seed = cfg.sampling.noise_seed, cfg.epoch_choice.noise_seed

    # ---- 2. the saved first step must come out again, before the long chains
    key = ["window", "attack", "series", "centre"]
    saved_rows = pd.read_csv(first_dir / "first_step.csv")
    saved_rows = saved_rows[saved_rows["method"] == f"first_step_epoch_{conf.epoch}"]
    wrong = same_examples([{"window": e.window, "attack": e.attack, "level": e.level, "series": e.series, "centre": e.ex.centre, "m": e.ex.m}
                           for e in examples], saved_rows.to_dict("records"))
    if wrong:
        raise SystemExit(f"STOPPED: the examples of the saved first step are not the run's: {wrong}; nothing was computed")
    saved_check = next(c for c in old["epoch_check_noise"] if c["epoch"] == conf.epoch)
    first_checks = []
    for seed in conf.noise_seeds:
        rows = HE.evaluate(examples, FS.chain_scores(net, model, examples, parts, cfg, base, device, seed, [T - 1])[0], tie, "first")
        joined = pd.DataFrame(rows)[[*key, "realised_hits"]].merge(saved_rows[[*key, "realised_hits"]], on=key, how="inner",
                                                                   suffixes=("", "_saved"), validate="one_to_one")
        for attack in H.ATTACKS:
            new = FS.recovery(rows, attack)
            if seed == result_seed:
                s = saved_rows[saved_rows["attack"] == attack]
                before, j = s["realised_hits"].sum() / max(s["m"].sum(), 1), joined[joined["attack"] == attack]
                same = float((j["realised_hits"] == j["realised_hits_saved"]).mean())
            else:
                before, same = saved_check[f"first_step_{attack}"], None                       # only the recovery was saved
            ok = abs(new - before) <= conf.consistency.max_first_step_difference + 1e-12 and \
                (same is None or same >= conf.consistency.min_same_hits)
            first_checks.append({"noise_seed": seed, "attack": attack, "new": new, "saved": float(before), "same_hits": same, "ok": bool(ok)})
            log(f"CONSISTENCY first step, noise {seed} {attack}: {new:.4f}, saved {before:.4f}"
                + ("" if same is None else f", same NUMBER of recovered citations in {same:.3f} of the examples") + f" -> {'ok' if ok else 'DIFFERENT'}")
    out_dir.mkdir(parents=True)
    ES.atomic_write_text(out_dir / "config_trajectory.toml", raw_text)
    ES.atomic_write_text(out_dir / "consistency.json", json.dumps({"first_step": first_checks}, indent=2))
    if not all(c["ok"] for c in first_checks):
        raise SystemExit("STOPPED: the saved first step did not come out again; no chain was run")

    # ---- 3. the whole chain per noise seed, measured at the fixed steps
    schedule = HC.schedule_of(cfg, base.geometry.curvature)
    table, differences, per_example, seconds, end, measured = [], [], [], {}, {}, {}
    for seed in conf.noise_seeds:
        began, diag = time.time(), HC.StepDiagnostics(cfg, base, schedule)
        final = HC.conditional_pass(net, model, examples, parts, cfg, base, device, seed, False, diag, log, f"noise {seed}", meter)
        output = final["cond_diffusion"][0]
        table += [{"noise_seed": seed, **row} for row in diag.finish()["steps"]]
        rows = []
        for step in conf.steps:
            by = diag.scores[step, "own"]
            rows += HE.evaluate(diag.examples, [by[i] for i in range(len(diag.examples))], tie, f"t{step}")
        output_rows = HE.evaluate(examples, output, tie, "output")           # the chain's own output: kept apart from the measured steps
        end[seed] = {**{a: FS.recovery(output_rows, a) for a in H.ATTACKS}, "pooled": FS.recovery(output_rows)}
        for step in conf.steps[1:]:
            for name, block in HD.paired_bootstrap(rows, f"t{step}", f"t{T - 1}", cfg.comparison).items():
                differences.append({"noise_seed": seed, "attack": name.split("|")[0], "step": step, **HC.describe_difference(block, margin)})
        per_example += [{"noise_seed": seed, "step": int(r["method"][1:]), **{k: v for k, v in r.items() if k not in ("added_keys", "method")}}
                        for r in rows]
        seconds[str(seed)] = time.time() - began
        pd.DataFrame(table).to_csv(out_dir / "trajectory.csv", index=False)
        pd.DataFrame(differences).to_csv(out_dir / "differences.csv", index=False)
        pd.DataFrame(per_example).to_csv(out_dir / "examples.csv", index=False)
        step_0 = [diag.scores[0, "own"][i] for i in range(len(diag.examples))]          # only now: the data of this chain are on disk
        step_0_rows = [r for r in rows if r["method"] == "t0"]
        check = compare_final_repairs(step_0_rows, output_rows, edge_scores(diag.examples, step_0), edge_scores(examples, output))
        check["recovery"] = {a: {"step_0": FS.recovery(step_0_rows, a), "final": end[seed][a]} for a in H.ATTACKS}
        check["rank_loss"] = {a: {"step_0": rank_loss(diag.examples, step_0, a), "final": rank_loss(examples, output, a)} for a in H.ATTACKS}
        ES.atomic_write_text(out_dir / f"end_check_noise_{seed}.json", json.dumps(check, indent=2))
        measured[seed] = {k: v for k, v in check.items() if k != "differences"}
        log(f"CONSISTENCY step 0 against the output of the chain, noise {seed}: other edges in {check['different_sets']} of {check['examples']} "
            f"examples ({check['exchanged_edges']} edges exchanged), only another order in {check['order_only']}, largest score difference "
            f"{check['max_abs_score_difference']:.3g} -> {'DIFFERENT' if check['different_sets'] else 'ok'}; ranking loss step 0 / output "
            + ", ".join(f"{a} {v['step_0']} / {v['final']}" for a, v in check["rank_loss"].items()))

    # ---- 4. end of the chain against the run's epoch check, outputs
    chain_end = {"noise_seed": check_seed, "new_pooled": end[check_seed]["pooled"], "saved_pooled": saved_check["saved_full_chain_pooled"]}
    chain_end["consistent"] = None if chain_end["saved_pooled"] is None else bool(
        abs(chain_end["new_pooled"] - chain_end["saved_pooled"]) <= conf.consistency.max_chain_end_difference + 1e-12)
    ES.atomic_write_text(out_dir / "consistency.json", json.dumps(
        {"first_step": first_checks, "step_0_measurement": {str(k): v for k, v in measured.items()}, "chain_end": chain_end}, indent=2))
    unmeasured = [seed for seed in conf.noise_seeds if measured[seed]["different_sets"]]
    not_valid = sorted({*unmeasured, *([] if chain_end["consistent"] is True else [check_seed])})
    valid = not not_valid                                                    # one seed that is not valid withholds the joint reading
    withheld = None if valid else f"step 0 as measured adds other edges than the output of the chain (noise {unmeasured}), see " \
        "end_check_noise_*.json" if unmeasured else \
        "the end of the chain is not consistent with the saved value" if chain_end["consistent"] is False else \
        "the run saved no full-chain value to check against"
    summary = {"purpose": "diagnostic of a finished run; no step or epoch is chosen and the run's result does not change", "argv": sys.argv,
               "git": git_info(), "code_state": ES.code_state(), "versions": library_versions(), "device": str(device), "run": str(run),
               "first_step": str(first_dir), "epoch": conf.epoch, "chosen_epoch_of_the_run": chosen, "steps": list(conf.steps),
               "weights_sha256": ES.file_sha256(weights), "level": level, "examples": len(examples), "result_seed": result_seed,
               "epoch_check_seed": check_seed, "consistency": {"first_step": first_checks, "chain_end": chain_end,
                                                         "step_0_measurement": {str(k): v for k, v in measured.items()}}, "end_of_chain": end,
               "direct_combined": {r["attack"]: r["recovery_realised"] for r in old["table"] if r["method"] == "direct_combined"},
               "reading": reading(differences, conf.steps, conf.noise_seeds, margin) if valid else None, "reading_withheld": withheld,
               "seeds_not_valid": not_valid, "practical_margin": margin, "peaks": meter.peak,
               "seconds_per_chain": seconds, "seconds": time.time() - started,
               "notes": ["validation windows only", "many steps looked at on the same examples: the best step is not a result",
                         "the two noise seeds share examples and weights: not independent replications",
                         "correction = mean of (prediction - condition)^2; both it and the x0 MSE are mean squares per coordinate",
                         "same_hits compares the NUMBER of recovered citations per example, not which edges were added",
                         "pooled agreement is a consistency check, not a proof of identical repairs"]}
    ES.atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2, default=float))
    diff = {(d["noise_seed"], d["attack"], d["step"]): d for d in differences}
    for seed in conf.noise_seeds:
        for attack in H.ATTACKS:
            log(f"NOISE {seed} ({'result' if seed == result_seed else 'epoch check'} seed), {attack}"
                f"{'' if seed not in not_valid else ' [NOT VALID, for inspection only]'}, direct model "
                f"{summary['direct_combined'].get(attack, float('nan')):.3f}; MSE and correction: centre / candidates / all")
            for r in [r for r in table if (r["noise_seed"], r["attack"], r["source"]) == (seed, attack, "own")]:
                d = diff.get((seed, attack, r["step"]))
                log(f"  t {r['step']:>4}: recovery {r['recovery_realised']:.3f}" + (f" ({d['difference']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}])"
                    if d else " (first step)          ") + " | x0 MSE " + " / ".join(f"{r[f'x0_mse_{n}']:.4g}" for n in ("centre", "candidates", "all"))
                    + " | correction " + " / ".join(f"{r[f'correction_{n}']:.4g}" for n in ("centre", "candidates", "all")))
    state = {None: "no saved value", True: "consistent", False: "NOT CONSISTENT: do not read the chain of this seed"}[chain_end["consistent"]]
    log(f"CONSISTENCY end of the chain, noise {check_seed}, pooled: {chain_end['new_pooled']:.4f}, saved {chain_end['saved_pooled']} -> {state}")
    log(f"READING {summary['reading']}" if valid else f"READING WITHHELD: {withheld}; the data are kept for inspection only")
    log(f"peaks {meter.peak}")
    log(f"done in {time.time() - started:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
