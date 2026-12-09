"""Cora ego collection, stage 1: ego networks, leakage-free split over nodes, structure comparison (CPU only).

Usage (from the repository root):
    python scripts/cora_ego_split.py --config configs/hypstab/cora_ego.toml [--run-dir DIR]
        [--graph-npz PATH]              read the edges from a hypstab run's graph.npz instead of Planetoid
        [--set section.key=value ...]   override config values (TOML syntax); saved in the run's config.toml

Saves in the run directory: config.toml, run_info.json, ego_split.npz (node lists + edges per group, Cora ids),
leakage_audit.json (all counts must be 0; the script stops otherwise), structure.json (per group: size, edges,
density, degree, clustering; MMD degree / clustering / spectre of every training group against test and
validation, and of validation against test as the reference "two groups of real neighbourhoods").
Training groups: all, unchanged only, truncated only, and random subsets of "all" of the unchanged group's size
(so a difference between all / unchanged is not only a difference in group size).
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
    assert_no_leakage, compare_groups, cora_ego_config_from_dict, load_cora_edges, load_edges_npz,
    save_split, split_ego_networks, structure_summary, write_json)
from hypstab.runinfo import start_run  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402

MATCHED_SUBSETS = 5


def structure_report(split, seed: int) -> dict:
    unchanged = [g for g in split.train if g.unchanged]
    truncated = [g for g in split.train if not g.unchanged]
    groups = {"test": split.test, "validation": split.validation, "train_all": split.train,
              "train_unchanged": unchanged, "train_truncated": truncated}
    report = {"groups": {name: structure_summary(graphs) for name, graphs in groups.items() if graphs},
              "mmd": {}}
    report["mmd"]["validation_vs_test"] = compare_groups(split.test, split.validation)
    for name in ("train_all", "train_unchanged", "train_truncated"):
        if groups[name]:
            report["mmd"][f"{name}_vs_test"] = compare_groups(split.test, groups[name])
            report["mmd"][f"{name}_vs_validation"] = compare_groups(split.validation, groups[name])
    if unchanged:
        rng = np.random.default_rng(seed)
        matched = []
        for _ in range(MATCHED_SUBSETS):
            pick = rng.choice(len(split.train), size=len(unchanged), replace=False)
            matched.append(compare_groups(split.test, [split.train[i] for i in pick]))
        report["mmd"]["train_all_matched_size_vs_test"] = {
            key: {"mean": float(np.mean([m[key] for m in matched])), "min": float(np.min([m[key] for m in matched])),
                  "max": float(np.max([m[key] for m in matched]))} for key in matched[0]}
        report["matched_subsets"] = MATCHED_SUBSETS
    return report


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--graph-npz", default=None)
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
    report = structure_report(split, config.run.seed)
    report["edge_source"] = args.graph_npz or "planetoid"
    report["held_out_nodes"] = int(len(split.held_out_nodes))
    write_json(run_dir / "structure.json", report)
    print(json.dumps({"run_dir": str(run_dir),
                      "graphs": {k: v["graphs"] for k, v in report["groups"].items()},
                      "leakage": audit, "mmd": report["mmd"]}, indent=2))
    return report


if __name__ == "__main__":
    main()
