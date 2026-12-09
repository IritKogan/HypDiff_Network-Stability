"""Cora ego collection, stage 1: ego networks, leakage-free split over nodes, structure comparison (CPU only).

Usage (from the repository root):
    python scripts/cora_ego_split.py --config configs/hypstab/cora_ego.toml [--run-dir DIR]
        [--graph-npz PATH]              read the edges from a hypstab run's graph.npz instead of Planetoid
        [--previous-split PATH ...]     ego_split.npz of a DISCARDED split: report how much the new test /
                                        validation graphs overlap the groups that were looked at there
        [--set section.key=value ...]   override config values (TOML syntax); saved in the run's config.toml

Saves in the run directory: config.toml, run_info.json, ego_split.npz (node lists + edges per group, Cora ids),
leakage_audit.json (all counts must be 0; the script stops otherwise), overlap.json (overlap INSIDE each group, and
with the previous splits), structure.json.

TEST GRAPHS ARE NOT LOOKED AT (students 2026-12-09): structure.json compares the training groups with the
VALIDATION graphs only (size, edges, density, degree, clustering; MMD degree / clustering / spectre). Of the test
graphs only counts are reported (graphs, nodes, edges, overlap) - their structure is evaluated only after every
setting has been chosen on validation. Training groups: all, unchanged only, truncated only, and random subsets
of "all" of the unchanged group's size (so a difference between all / unchanged is not only one of group size).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tomllib

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.cora_ego import (  # noqa: E402
    assert_no_leakage, compare_groups, cora_ego_config_from_dict, cross_overlap, group_overlap, load_cora_edges,
    load_edges_npz, load_split, save_split, split_ego_networks, structure_summary, write_json)
from hypstab.runinfo import start_run  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402

MATCHED_SUBSETS = 5


def structure_report(split, seed: int) -> dict:
    """Training groups vs VALIDATION only; the test graphs are not passed to any structure measure."""
    unchanged = [g for g in split.train if g.unchanged]
    truncated = [g for g in split.train if not g.unchanged]
    groups = {"validation": split.validation, "train_all": split.train,
              "train_unchanged": unchanged, "train_truncated": truncated}
    report = {"groups": {name: structure_summary(graphs) for name, graphs in groups.items() if graphs},
              "mmd": {}}
    for name in ("train_all", "train_unchanged", "train_truncated"):
        if groups[name]:
            report["mmd"][f"{name}_vs_validation"] = compare_groups(split.validation, groups[name])
    if unchanged:
        rng = np.random.default_rng(seed)
        matched = []
        for _ in range(MATCHED_SUBSETS):
            pick = rng.choice(len(split.train), size=len(unchanged), replace=False)
            matched.append(compare_groups(split.validation, [split.train[i] for i in pick]))
        report["mmd"]["train_all_matched_size_vs_validation"] = {
            key: {"mean": float(np.mean([m[key] for m in matched])), "min": float(np.min([m[key] for m in matched])),
                  "max": float(np.max([m[key] for m in matched]))} for key in matched[0]}
        report["matched_subsets"] = MATCHED_SUBSETS
    report["test_counts_only"] = {"graphs": len(split.test),
                                  "node_slots": int(sum(g.node_count for g in split.test)),
                                  "edge_slots": int(sum(len(g.edges) for g in split.test))}
    return report


def overlap_report(split, previous: list[str]) -> dict:
    report = {"inside_group": {"test": group_overlap(split.test), "validation": group_overlap(split.validation),
                               "train": group_overlap(split.train)},
              "with_previous_splits": {}}
    for path in previous:
        old = load_split(path)
        looked_at = old.test + old.validation
        report["with_previous_splits"][str(path)] = {
            "new_test_vs_old_test_and_validation": cross_overlap(split.test, looked_at),
            "new_validation_vs_old_test_and_validation": cross_overlap(split.validation, looked_at),
            "new_test_vs_old_test": cross_overlap(split.test, old.test),
        }
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--graph-npz", default=None)
    parser.add_argument("--previous-split", action="append", default=[])
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        config = cora_ego_config_from_dict(apply_overrides(tomllib.load(handle), args.overrides))
    run_dir, _ = start_run(config, args.run_dir)
    if args.graph_npz:
        node_count, edges = load_edges_npz(args.graph_npz, config.data)
    else:
        node_count, edges = load_cora_edges(config.data)

    split = split_ego_networks(node_count, edges, config.ego, config.split)
    audit = assert_no_leakage(split)
    save_split(run_dir / "ego_split.npz", split)
    write_json(run_dir / "leakage_audit.json", audit)
    overlap = overlap_report(split, args.previous_split)
    write_json(run_dir / "overlap.json", overlap)
    report = structure_report(split, config.run.seed)
    report["edge_source"] = args.graph_npz or "planetoid"
    report["held_out_nodes"] = int(len(split.held_out_nodes))
    write_json(run_dir / "structure.json", report)
    print(json.dumps({"run_dir": str(run_dir),
                      "graphs": {"test": len(split.test), "validation": len(split.validation),
                                 "train": len(split.train),
                                 "train_unchanged": sum(g.unchanged for g in split.train)},
                      "leakage": audit, "overlap": overlap, "mmd": report["mmd"]}, indent=2))
    return report


if __name__ == "__main__":
    main()
