"""Choose model.mse_weight of the combined direct model by the rule fixed before the runs. Reads VALIDATION rows only;
the extra series and the test windows are never read here.

Usage (from the repository root):
    python scripts/hepth_select_mse_weight.py --ranking-run DIR --combined-run DIR [--combined-run DIR ...] --output FILE.json
        [--partial]    a small check with fewer weights: prints the table, never a selection

Every weight of comparison.mse_weight_candidates and both attacks (with removed citations) must be there; otherwise the
script stops and says what is missing. Largest weight whose realised recovery at sampling.selection_level is at most comparison.max_recovery_drop (from the
combined runs' saved config) below the pure ranking run, for every attack; no choice when none passes. Refuses runs whose
damages or candidates differ (hypstab/collection/hepth_runs.py) or whose network settings / training seed differ. The x0
MSE actually reached is reported next to each weight: a larger weight does not by itself mean a map closer to the target.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranking-run", required=True)
    parser.add_argument("--combined-run", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    try:
        ranking = HR.load_run(args.ranking_run)
        if ranking.loss != "candidate_ranking":
            raise HR.RunMismatch(f"{ranking.path}: expected the loss candidate_ranking, got {ranking.loss}")
        runs, checks, rules = {}, {}, set()
        for path in args.combined_run:
            run = HR.load_run(path)
            if run.loss != "ranking_plus_mse":
                raise HR.RunMismatch(f"{run.path}: expected the loss ranking_plus_mse, got {run.loss}")
            for section in ("diffusion", "denoiser"):
                if run.config[section] != ranking.config[section]:
                    raise HR.RunMismatch(f"{run.path}: [{section}] differs from the ranking run (the same training seed "
                                         f"is required)")
            weight = float(run.config["model"]["mse_weight"])
            if weight in runs:
                raise HR.RunMismatch(f"two runs with mse_weight {weight}")
            checks[weight] = HR.require_same_examples(ranking, run, ("validation",))
            for other in runs.values():
                HR.require_same_examples(other, run, ("validation",))
            runs[weight] = run
            rules.add((run.config["sampling"]["selection_level"], run.config["comparison"]["max_recovery_drop"],
                       tuple(run.config["comparison"]["mse_weight_candidates"])))
        if len(rules) != 1:
            raise HR.RunMismatch("the combined runs use different selection rules")
        level, max_drop, required = rules.pop()
        result = HD.select_mse_weight(ranking.rows("validation", ranking.method),
                                      {w: r.rows("validation", r.method) for w, r in runs.items()}, level, max_drop, required,
                                      args.partial)
    except ValueError as error:                                   # RunMismatch, or an incomplete input
        raise SystemExit(f"STOPPED: {error}")
    result["ranking_mse"] = HR.validation_mse(ranking, level)
    for w, run in runs.items():
        result["weights"][w]["x0_mse"] = HR.validation_mse(run, level)
        result["weights"][w]["same_examples_checked_by"] = checks[w]
    result["runs"] = {"ranking": args.ranking_run, "combined": args.combined_run}
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    show = lambda d: ", ".join(f"{k} {v:.4f}" for k, v in d.items())                                   # noqa: E731
    print(f"ranking model at {level}: realised recovery {show(result['ranking_recovery'])} | x0 MSE "
          f"{show(result['ranking_mse'])}")
    for w, v in result["weights"].items():
        print(f"mse_weight {w:g}: realised recovery {show(v['recovery'])} | drop {show(v['drop'])} | x0 MSE "
              f"{show(v['x0_mse'])} -> {'passes' if v['passes'] else 'fails'}")
    if args.partial:
        print("PARTIAL CHECK: no selection is made")
        return
    print(f"SELECTED mse_weight: {result['selected'] if result['selected'] is not None else 'none passes - no choice'}")


if __name__ == "__main__":
    main()
