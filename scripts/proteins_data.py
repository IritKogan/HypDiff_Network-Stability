"""Decision 16, module 1: load PROTEINS, keep graphs with < 100 nodes, split 80 / 10 / 10, save + summary.

Usage (from the repository root; CPU only):
    python scripts/proteins_data.py --config configs/hypstab/proteins_collection.toml [--run-dir DIR]
        [--set section.key=value ...]   override config values (TOML syntax); saved in the run's config.toml

Downloads the source archive once into data.cache_dir (checked by SHA-256). Saves in the run directory:
config.toml, run_info.json, proteins.npz (kept graphs, node tags, graph labels, excluded source indices, split),
proteins_summary.json (unfiltered / excluded / kept / per-split numbers).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.proteins import (  # noqa: E402
    filter_graphs, load_proteins, proteins_config_from_dict, proteins_summary, save_proteins)
from hypstab.collection.data import split_graphs  # noqa: E402
from hypstab.runinfo import start_run  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        config = proteins_config_from_dict(apply_overrides(tomllib.load(handle), args.overrides))
    run_dir, _ = start_run(config, args.run_dir)

    graphs = load_proteins(config.data, REPO_ROOT)
    filtered = filter_graphs(graphs, config.data)
    kept, excluded = filtered.kept, filtered.excluded_by_size
    if len(kept) != config.data.expected_kept_graphs:
        raise SystemExit(f"{len(kept)} graphs kept, config expects {config.data.expected_kept_graphs}")
    split = split_graphs(len(kept), config.split)
    save_proteins(run_dir / "proteins.npz", kept, excluded, split, filtered.excluded_complete)
    summary = proteins_summary(graphs, kept, split,
                                excluded_complete=filtered.excluded_complete)
    (run_dir / "proteins_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "kept": summary["kept"]["graphs"],
                      "excluded": summary["excluded_by_size"]["graphs"],
                      "split": {k: v["graphs"] for k, v in summary["split"].items()}}, indent=2))
    return summary


if __name__ == "__main__":
    main()
