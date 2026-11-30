"""Decision 15, stages 1-3: generate the SBM collection, split it, train the encoder, report validation AUC.

Usage (from the repository root):
    python scripts/collection_encoder.py --config configs/hypstab/sbm_collection.toml [--run-dir DIR]
        [--set section.key=value ...]   override config values (TOML syntax); saved in the run's config.toml
        [--log-every 25] [--zip]

Saves in the run directory: config.toml, run_info.json, collection.npz (graphs + split; block labels for analysis
only), collection_summary.json, encoder.pt, encoder_history.json (loss + validation AUC per epoch), summary.json
(best validation AUC next to the reference scores true_blocks / common_neighbours / spectral, run time).
Test graphs are generated and saved but never used here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import tomllib

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.config import collection_config_from_dict  # noqa: E402
from hypstab.collection.data import (  # noqa: E402
    collection_summary, generate_sbm_collection, save_collection, split_graphs)
from hypstab.collection.encoder import reference_aucs, train_collection_encoder  # noqa: E402
from hypstab.runinfo import start_run  # noqa: E402


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """--set section.key=value (value in TOML syntax). Same rule as scripts/hypstab_train.py."""
    for item in overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise SystemExit(f"--set expects SECTION.KEY=VALUE, got {item!r}")
        path, value = item.split("=", 1)
        section, key = path.strip().split(".", 1)
        if section not in raw or key not in raw[section]:
            raise SystemExit(f"--set: unknown config key {path!r}")
        raw[section][key] = tomllib.loads(f"v = {value.strip()}")["v"]
    return raw


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--zip", action="store_true", help="also write <run dir>.zip")
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        config = collection_config_from_dict(apply_overrides(tomllib.load(handle), args.overrides))
    run_dir, device = start_run(config, args.run_dir)
    print(f"[collection] run dir {run_dir} device {device}", flush=True)

    start = time.time()
    graphs = generate_sbm_collection(config.collection)
    split = split_graphs(len(graphs), config.split)
    save_collection(run_dir / "collection.npz", graphs, split)
    summary_collection = collection_summary(graphs)
    (run_dir / "collection_summary.json").write_text(json.dumps(summary_collection, indent=2), encoding="utf-8")
    print(f"[collection] {summary_collection}", flush=True)

    train = [graphs[i] for i in split.train]
    validation = [graphs[i] for i in split.validation]
    result = train_collection_encoder(train, validation, config, device, log_every=args.log_every)
    torch.save(result.model.state_dict(), run_dir / "encoder.pt")
    (run_dir / "encoder_history.json").write_text(json.dumps(result.history), encoding="utf-8")

    summary = {
        "best_val_auc": result.history["best_val_auc"],
        "best_epoch": result.history["best_epoch"],
        "epochs_run": result.history["epochs_run"],
        "references_val_auc": reference_aucs(validation, config),
        "seconds": round(time.time() - start, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[collection] {json.dumps(summary)}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[collection] zip {archive}", flush=True)
    return summary


if __name__ == "__main__":
    main()
