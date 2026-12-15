"""Paired comparison of the models of two FINISHED runs on the same damages and candidates (no GPU, no training).

Usage (from the repository root):
    python scripts/hepth_compare_runs.py --run-a DIR --run-b DIR --output FILE.json

For runs that cannot load each other as --reference-run, e.g. the ranking model trained with another seed against the
earlier x0-MSE model. Refuses runs whose damages or candidates differ (hypstab/collection/hepth_runs.py). The training
seeds and losses of both runs are printed and saved: with different seeds the difference includes training randomness,
not only the loss. Interval settings: [comparison] of run A, or the defaults given there if run B is older.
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
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        a, b = HR.load_run(args.run_a), HR.load_run(args.run_b)
        groups = ("validation", "holdout")
        checks = HR.require_same_examples(a, b, groups)
        c = a.config["comparison"]
        section = HD.PilotComparisonSection(c["bootstrap_samples"], c["bootstrap_seed"], c["interval"],
                                            c.get("max_recovery_drop", 0.0),
                                            tuple(c.get("mse_weight_candidates", (1.0,))))   # these two: not used here
        comparison = {}
        for group in groups:
            rows = [{**r, "method": name} for name, run in (("A", a), ("B", b)) for r in run.rows(group, run.method)]
            comparison[group] = HD.paired_bootstrap(rows, "A", "B", section)
    except HR.RunMismatch as error:
        raise SystemExit(f"STOPPED: {error}")
    sides = {name: {"run": str(run.path), "method": run.method, "loss": run.loss, "training_seed": run.seed,
                    "commit": run.info["git"]["commit"]} for name, run in (("A", a), ("B", b))}
    Path(args.output).write_text(json.dumps({**sides, "same_training_seed": a.seed == b.seed,
                                             "same_examples_checked_by": checks, "A_minus_B": comparison}, indent=2),
                                 encoding="utf-8")
    for name, side in sides.items():
        print(f"{name}: {side['run']} {side['method']}, loss {side['loss']}, training seed {side['training_seed']}")
    if a.seed != b.seed:
        print("NOTE: different training seeds - the difference includes training randomness")
    print(f"same examples checked by: {', '.join(checks)}")
    level = a.config["sampling"]["selection_level"]
    for group, block in comparison.items():
        for key, v in block.items():
            if key.endswith(f"|{level}"):
                for kind, x in v.items():
                    print(f"A minus B {group} {key} {kind}: {x['difference']:+.4f}, whole windows "
                          f"[{x['window']['low']:+.4f}, {x['window']['high']:+.4f}], higher in "
                          f"{x['windows_a_higher']}/{x['windows']} windows")


if __name__ == "__main__":
    main()
