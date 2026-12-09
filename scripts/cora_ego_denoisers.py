"""Cora ego collection: train the generative denoisers (pilot: MLP, one per k candidate) on the TRAIN ego networks.

Usage (from the repository root, on the GPU laptop; resumable - re-run the same command after a crash):
    python scripts/cora_ego_denoisers.py --split docs/results/cora_ego_split_2026-12-09/ego_split.npz
        --encoder <cora_ego_encoder_sweep>/variants/lap_centre_pe4_r0/encoder.pt
        [--config configs/hypstab/cora_ego.toml] [--run-dir artifacts/hypstab_runs/cora_ego_denoisers]
        [--set section.key=value ...] [--smoke] [--zip] [--log-every 250]

Encoder = the chosen one (features from the config; its weights are copied into the run dir with their SHA-256).
For every k candidate of [community] and every architecture of [denoiser]: k per train graph from its size
(community_count), latents of the COMPLETE train ego networks, a fixed share of them held out for the stopping
rule ([denoiser_training]; never trained on), training up to denoiser.epochs with checkpoints, the kept model = the
lowest hold-out loss (hypstab/collection/cora_ego_denoiser.py). Validation and test ego networks are never used.

Saves in the run directory: config.toml, run_info.json, encoder.pt, encoder_source.json, split_check.json,
holdout.json (held-out train positions), checkpoints/<name>.ckpt (resume points), denoisers/<name>.pt (kept model)
+ <name>.json (losses, hold-out curve, best epoch, stop reason, seconds, seconds per epoch, k distribution; the .json
marks a finished denoiser). Names: <arch>_L<layers>_<s5|s10|k3fixed>.
--smoke: 40 train graphs, 30 epochs, checks every 10 epochs, first candidate only -> pipeline + time per epoch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import tomllib

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.cora_ego import (  # noqa: E402
    cora_ego_config_from_dict, k_candidates, to_collection_graphs)
from hypstab.collection.cora_ego_denoiser import holdout_positions, train_with_holdout  # noqa: E402
from hypstab.collection.diffusion import community_count, graph_latent  # noqa: E402
from hypstab.collection.encoder import encode_graphs  # noqa: E402
from hypstab.collection.proteins import community_setting_tag  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402
from scripts.cora_ego_encoder_sweep import load_checked_split, open_run  # noqa: E402
from scripts.cora_ego_k_check import load_encoder  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "artifacts" / "hypstab_runs" / "cora_ego_denoisers"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--log-every", type=int, default=250)
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        raw = apply_overrides(tomllib.load(handle), args.overrides)
    if args.smoke:
        raw["denoiser"]["epochs"] = 30
        for key, value in (("eval_every", 10), ("patience", 20), ("checkpoint_every", 10)):
            raw["denoiser_training"][key] = value
    config = cora_ego_config_from_dict(raw)
    run_dir = Path(args.run_dir) if args.run_dir else (DEFAULT_RUN_DIR.with_name(DEFAULT_RUN_DIR.name + "_smoke")
                                                       if args.smoke else DEFAULT_RUN_DIR)
    device = open_run(config, run_dir)
    train_ego, _, check = load_checked_split(Path(args.split), config)
    (run_dir / "split_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    encoder_bytes = Path(args.encoder).read_bytes()
    source = {"encoder_file": str(args.encoder), "encoder_sha256": hashlib.sha256(encoder_bytes).hexdigest(),
              "features": [config.features.mode, config.features.pe_dim], "encoder_seed": config.encoder.seed}
    saved_source = run_dir / "encoder_source.json"
    if saved_source.exists() and json.loads(saved_source.read_text())["encoder_sha256"] != source["encoder_sha256"]:
        raise SystemExit("this run dir was started with a different encoder file")
    saved_source.write_text(json.dumps(source, indent=2), encoding="utf-8")
    (run_dir / "encoder.pt").write_bytes(encoder_bytes)
    encoder = load_encoder(Path(args.encoder), config, device)

    graphs = to_collection_graphs(train_ego)
    if args.smoke:
        graphs = graphs[:40]
    tr = config.denoiser_training
    fit_pos, held_pos = holdout_positions(len(graphs), tr.holdout_fraction, tr.seed)
    (run_dir / "holdout.json").write_text(json.dumps({"fit": fit_pos.tolist(), "holdout": held_pos.tolist()}),
                                          encoding="utf-8")
    embeddings = encode_graphs(encoder, graphs, [g.edges for g in graphs], config, device)
    print(f"[denoisers] run dir {run_dir} device {device}; train graphs {len(graphs)} (fit {len(fit_pos)}, "
          f"hold-out {len(held_pos)}); validation / test not used", flush=True)

    candidates = k_candidates(config.community)[:1] if args.smoke else k_candidates(config.community)
    (run_dir / "denoisers").mkdir(exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    summary = {}
    for cand, rule, value in candidates:
        ks = [community_count(g.node_count, rule, value) for g in graphs]
        for arch in config.denoiser.architectures:
            for layers in (config.denoiser.attention_layers if arch == "attention" else (0,)):
                name = f"{arch}_L{layers}_{cand}"
                done = run_dir / "denoisers" / f"{name}.json"
                if done.exists():
                    summary[name] = json.loads(done.read_text())["summary"]
                    print(f"[denoisers] {name} done before", flush=True)
                    continue
                start = time.time()
                latents = [graph_latent(e, g.index, k, config) for e, g, k in zip(embeddings, graphs, ks)]
                kmeans_seconds = time.time() - start
                result = train_with_holdout([latents[i] for i in fit_pos], [latents[i] for i in held_pos], arch,
                                            config, tr, device, tag=community_setting_tag(rule, value),
                                            attention_layers=layers, size_buckets=tr.size_buckets,
                                            checkpoint=run_dir / "checkpoints" / f"{name}.ckpt",
                                            log_every=args.log_every)
                seconds = time.time() - start
                torch.save(result["model"].state_dict(), run_dir / "denoisers" / f"{name}.pt")
                h = result["history"]
                summary[name] = {"best_epoch": h["best_epoch"], "best_holdout_loss": h["best_holdout_loss"],
                                 "epochs_run": h["epochs_run"], "stopped": h["stopped"],
                                 "skipped_epochs": len(h["skipped_epochs"]), "seconds_this_call": round(seconds, 1),
                                 "kmeans_seconds": round(kmeans_seconds, 1),
                                 "k_distribution": {str(int(k)): int(c) for k, c in zip(*np.unique(ks, return_counts=True))}}
                done.write_text(json.dumps({"summary": summary[name], "history": h}), encoding="utf-8")
                print(f"[denoisers] {name}: {summary[name]}", flush=True)
    (run_dir / "denoisers_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[denoisers] zip {archive}", flush=True)
    return summary


if __name__ == "__main__":
    main()
