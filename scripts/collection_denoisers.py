"""Decision 15, stages 4-5: per-graph communities on the TRAIN graphs + generative denoisers.

Uses a finished stage 1-3 run (scripts/collection_encoder.py): its config.toml, collection.npz and encoder.pt.
For every k in --k (default: community.k_candidates) and every architecture in --architectures (default:
denoiser.architectures; "attention" once per denoiser.attention_layers value) one denoiser is trained on the
COMPLETE train graphs (validation / test graphs are never touched here).

Usage (from the repository root):
    python scripts/collection_denoisers.py --run-dir <encoder run dir> [--k 5 10] [--architectures mlp attention]
        [--epochs N]   override denoiser.epochs (smoke tests only; recorded in the history)
        [--log-every 500]

Saves in <run dir>/denoisers/: <architecture>_L<layers>_k<k>.pt + .json (loss per epoch, seconds, device).
Resumable: a denoiser whose .json exists is skipped (run ONE at a time on the laptop); --force retrains and
overwrites the selected ones (e.g. --architectures gcn --force after the 2026-12-01 gcn fix).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.config import load_collection_config  # noqa: E402
from hypstab.collection.data import load_collection  # noqa: E402
from hypstab.collection.diffusion import graph_latent, train_generative_denoiser  # noqa: E402
from hypstab.collection.encoder import encode_graphs  # noqa: E402
from hypstab.runinfo import resolve_device, run_info  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402


def variants(config, architectures: list[str]) -> list[tuple[str, int]]:
    out = []
    for architecture in architectures:
        if architecture == "attention":
            out += [("attention", layers) for layers in config.denoiser.attention_layers]
        else:
            out.append((architecture, 0))
    return out


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--k", type=int, nargs="*", default=None)
    parser.add_argument("--architectures", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--force", action="store_true", help="retrain even if the denoiser exists")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    config = load_collection_config(run_dir / "config.toml")
    device = resolve_device(config.run.device)
    graphs, split = load_collection(run_dir / "collection.npz")
    train = [graphs[i] for i in split.train]
    encoder_state = torch.load(run_dir / "encoder.pt", map_location=device)
    feature_dim = encoder_state["encoder.layers.0.linear.weight"].shape[1]
    model = build_autoencoder(feature_dim, config).to(device)
    model.load_state_dict(encoder_state)
    model.eval()
    embeddings = encode_graphs(model, train, [g.edges for g in train], config, device)

    ks = args.k or list(config.community.k_candidates)
    architectures = args.architectures or list(config.denoiser.architectures)
    out_dir = run_dir / "denoisers"
    out_dir.mkdir(exist_ok=True)
    info = run_info(device)
    results = []
    for k in ks:
        if k not in config.community.k_candidates:
            raise SystemExit(f"k = {k} is not in community.k_candidates {list(config.community.k_candidates)}")
        latents = None
        for architecture, layers in variants(config, architectures):
            name = f"{architecture}_L{layers}_k{k}"
            if (out_dir / f"{name}.json").exists() and not args.force:
                print(f"[denoisers] {name}: done, skipped", flush=True)
                continue
            if latents is None:
                start = time.time()
                latents = [graph_latent(e, g.index, k, config) for g, e in zip(train, embeddings)]
                print(f"[denoisers] k = {k}: communities of {len(train)} train graphs in "
                      f"{time.time() - start:.0f} s", flush=True)
            start = time.time()
            result = train_generative_denoiser(latents, [g.edges for g in train], architecture, config, device,
                                               attention_layers=layers, epochs=args.epochs,
                                               log_every=args.log_every)
            seconds = round(time.time() - start, 1)
            torch.save(result.model.state_dict(), out_dir / f"{name}.pt")
            history = dict(result.history, seconds=seconds, epochs_override=args.epochs, run_info=info)
            (out_dir / f"{name}.json").write_text(json.dumps(history), encoding="utf-8")
            losses = result.history["train_loss"]
            summary = {"name": name, "seconds": seconds, "final_loss": losses[-1],
                       "skipped": len(result.history["skipped_epochs"])}
            print(f"[denoisers] {json.dumps(summary)}", flush=True)
            results.append(summary)
    return results


if __name__ == "__main__":
    main()
