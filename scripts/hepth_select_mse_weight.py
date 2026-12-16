"""Choose model.mse_weight of the combined direct model by the rule of configs/hypstab/hepth_mse_weight_choice.toml, fixed
before any weight result. Reads VALIDATION rows only; the extra series and the test windows are never read here.

Usage (from the repository root):
    python scripts/hepth_select_mse_weight.py --ranking-run DIR ... --combined-run DIR ... --output FILE.json
        [--rule FILE.toml]
        [--partial]    a table over the runs that exist, never a selection

Give every run once (three ranking runs, nine combined runs); weight and training seed are read from the runs themselves.
Each combined run is paired with the pure ranking run of the SAME training seed. Stops, saying what is missing or differs,
unless all runs are finished, have the same network settings, damages and candidates (hypstab/collection/hepth_runs.py)
and both attacks with removed citations. The x0 MSE reached is reported next to each weight: a larger weight does not by
itself mean a map closer to the target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection import hepth_diffusion as HD  # noqa: E402
from hypstab.collection import hepth_runs as HR  # noqa: E402


def load(paths: list[str], loss: str, key) -> dict:
    runs = {}
    for path in paths:
        run = HR.load_run(path)
        if run.loss != loss:
            raise HR.RunMismatch(f"{run.path}: expected the loss {loss}, got {run.loss}")
        if key(run) in runs:
            raise HR.RunMismatch(f"two {loss} runs with the same setting {key(run)}: {runs[key(run)].path}, {run.path}")
        runs[key(run)] = run
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranking-run", action="append", required=True)
    parser.add_argument("--combined-run", action="append", required=True)
    parser.add_argument("--rule", default=str(REPO_ROOT / "configs" / "hypstab" / "hepth_mse_weight_choice.toml"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    rule = HD.load_weight_choice_config(args.rule)
    try:
        ranking = load(args.ranking_run, "candidate_ranking", lambda r: r.seed)
        combined = load(args.combined_run, "ranking_plus_mse", lambda r: (float(r.config["model"]["mse_weight"]), r.seed))
        first = next(iter(ranking.values()))
        strip = lambda run: {**run.config["denoiser"], "seed": None}                                   # noqa: E731
        checks = {}
        for run in [*ranking.values(), *combined.values()]:
            if strip(run) != strip(first) or run.config["diffusion"] != first.config["diffusion"] or \
                    run.config["model"]["direct_t"] != first.config["model"]["direct_t"]:
                raise HR.RunMismatch(f"{run.path}: network or training settings differ from {first.path} (only the "
                                     f"training seed and the loss may)")
            if run is not first:
                checks[str(run.path)] = HR.require_same_examples(first, run, ("validation",))
        with_prints = [r for r in [*ranking.values(), *combined.values()]
                       if (r.path / "example_fingerprints.csv").exists()]
        for run in with_prints[1:]:                           # direct fingerprints among all the runs that have them
            HR.require_same_examples(with_prints[0], run, ("validation",))
        result = HD.select_mse_weight_over_seeds({s: r.rows("validation", r.method) for s, r in ranking.items()},
                                                 {k: r.rows("validation", r.method) for k, r in combined.items()},
                                                 rule, args.partial)
    except ValueError as error:                                   # RunMismatch, or an incomplete input
        raise SystemExit(f"STOPPED: {error}")
    result["ranking_x0_mse"] = {s: HR.validation_mse(r, rule.level) for s, r in ranking.items()}
    for w, v in result["weights"].items():
        for s, block in v["per_seed"].items():
            block["x0_mse"] = HR.validation_mse(combined[w, s], rule.level)
    result["runs"] = {"ranking": args.ranking_run, "combined": args.combined_run}
    result["checked_against_first_ranking_run_by"] = checks
    result["runs_without_fingerprints"] = [str(r.path) for r in [*ranking.values(), *combined.values()]
                                           if r not in with_prints]
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")

    show = lambda d: ", ".join(f"{k} {v:.4f}" for k, v in d.items())                                   # noqa: E731
    for s, v in result["ranking_recovery"].items():
        print(f"ranking seed {s}: realised recovery {show(v)} | x0 MSE {show(result['ranking_x0_mse'][s])}")
    for w, v in result["weights"].items():
        for s, b in v["per_seed"].items():
            print(f"mse_weight {w:g} seed {s}: realised recovery {show(b['recovery'])} | drop {show(b['drop'])} | x0 MSE "
                  f"{show(b['x0_mse'])}")
        print(f"mse_weight {w:g} MEAN DROP over {len(v['per_seed'])} seeds: {show(v['mean_drop'])} -> "
              f"{'passes' if v['passes'] else 'fails'} (at most {rule.max_recovery_drop:g})")
    if result["runs_without_fingerprints"]:
        print(f"NOTE: no direct fingerprints of the removed citations / candidates in {result['runs_without_fingerprints']}; "
              f"matched by the data, config, visible neighbourhoods, counts and encoder hits")
    if args.partial:
        print(f"PARTIAL CHECK: no selection is made; missing: {result['missing'] or 'nothing'}")
        return
    print(f"SELECTED mse_weight: {result['selected'] if result['selected'] is not None else 'none passes - no choice'}")


if __name__ == "__main__":
    main()
