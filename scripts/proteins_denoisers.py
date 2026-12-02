"""Decision 16 item 4 (module 4): train the generative denoisers on the PROTEINS train graphs.

Usage (from the repository root, on the GPU laptop; resumable - re-run the same command after a crash):
    python scripts/proteins_denoisers.py
        [--config configs/hypstab/proteins_collection.toml]
        [--encoder-dir artifacts/hypstab_runs/proteins_encoder_sweep/variants/lap_tags_pe8_r0]
        [--run-dir artifacts/hypstab_runs/proteins_denoisers] [--set section.key=value ...]
        [--smoke] [--zip] [--log-every 1000]

Encoder: the chosen sweep variant (features.mode / pe_dim / encoder.seed must match the config; replicate 0 = the
config seed, so the run is reproducible from the config alone). Its encoder.pt is copied into the run directory.
For every community setting in [community] (k from the graph size, or fixed) and every architecture in
denoiser.architectures ("attention" once per denoiser.attention_layers value), one denoiser is trained on the
COMPLETE train graphs. Validation / test graphs are never read here.

Saves in the run directory: config.toml, run_info.json, encoder.pt, encoder_source.json, communities.json (per
setting: k per train graph summary + K-means seconds), denoisers/<arch>_L<layers>_<s5|s10|s20|k3>.pt + .json (loss
per epoch, seconds, k per graph). A denoiser whose .json exists is skipped.
--smoke: 40 train graphs, 20 epochs, first setting only -> checks the pipeline in ~1 min.
"""

from __future__ import annotations

import argparse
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

from hypstab.collection.diffusion import community_count, graph_latent, train_generative_denoiser  # noqa: E402
from hypstab.collection.encoder import encode_graphs  # noqa: E402
from hypstab.collection.proteins import (  # noqa: E402
    community_setting_name,
    community_setting_tag,
    community_settings,
    denoiser_file_name,
    prepare_proteins,
    proteins_config_from_dict,
    proteins_config_to_toml,
)
from hypstab.runinfo import resolve_device, run_info, seed_everything  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402

DEFAULT_ENCODER = REPO_ROOT / "artifacts" / "hypstab_runs" / "proteins_encoder_sweep" / "variants" / "lap_tags_pe8_r0"
DEFAULT_RUN_DIR = REPO_ROOT / "artifacts" / "hypstab_runs" / "proteins_denoisers"
# Sections of the sweep's config that must be identical (the encoder was trained with them).
SAME_SECTIONS = ("geometry", "data", "split", "decoder", "encoder_validation")


def check_encoder(config, encoder_dir: Path) -> dict:
    """The sweep variant must be the configured encoder: same mode / pe_dim / seed and the same other settings."""
    result = json.loads((encoder_dir / "result.json").read_text(encoding="utf-8"))
    expected = (config.features.mode, config.features.pe_dim, config.encoder.seed)
    found = (result["feature_mode"], result["pe_dim"], result["encoder_seed"])
    if found != expected:
        raise SystemExit(f"encoder {encoder_dir} has (mode, pe_dim, seed) {found}, config expects {expected}")
    with (encoder_dir.parents[1] / "config.toml").open("rb") as handle:
        sweep = tomllib.load(handle)
    mine = tomllib.loads(proteins_config_to_toml(config))
    for section in SAME_SECTIONS:
        if sweep[section] != mine[section]:
            raise SystemExit(f"encoder run differs in [{section}]: {sweep[section]} vs {mine[section]}")
    for key in ("pe_augment", "tag_count"):
        if sweep["features"][key] != mine["features"][key]:
            raise SystemExit(f"encoder run differs in features.{key}")
    if {k: v for k, v in sweep["encoder"].items() if k != "seed"} != \
            {k: v for k, v in mine["encoder"].items() if k != "seed"}:
        raise SystemExit("encoder run differs in [encoder]")
    return result


def open_run(config, run_dir: Path) -> torch.device:
    text = proteins_config_to_toml(config)
    saved = run_dir / "config.toml"
    if saved.exists():
        if saved.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{run_dir} holds a run with a DIFFERENT config; use another --run-dir")
        print(f"[denoisers] resuming {run_dir}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        saved.write_text(text, encoding="utf-8")
    device = resolve_device(config.run.device)
    seed_everything(config.run.seed)
    (run_dir / "run_info.json").write_text(json.dumps(run_info(device), indent=2), encoding="utf-8")
    return device


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    parser.add_argument("--encoder-dir", default=str(DEFAULT_ENCODER))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--log-every", type=int, default=1000)
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        raw = apply_overrides(tomllib.load(handle), args.overrides)
    if args.smoke:
        raw["denoiser"]["epochs"] = 20
    config = proteins_config_from_dict(raw)
    encoder_dir = Path(args.encoder_dir)
    source = check_encoder(config, encoder_dir)
    run_dir = Path(args.run_dir) if args.run_dir else (
        DEFAULT_RUN_DIR.with_name(DEFAULT_RUN_DIR.name + "_smoke") if args.smoke else DEFAULT_RUN_DIR)
    device = open_run(config, run_dir)
    shutil.copyfile(encoder_dir / "encoder.pt", run_dir / "encoder.pt")
    (run_dir / "encoder_source.json").write_text(json.dumps({"dir": str(encoder_dir), **source}, indent=2),
                                                 encoding="utf-8")
    print(f"[denoisers] run dir {run_dir} device {device} encoder {encoder_dir.name} "
          f"(val AUC {source['best_val_auc']:.4f})", flush=True)

    kept, _, split, _ = prepare_proteins(config, REPO_ROOT)
    train = [kept[i] for i in split.train]
    if args.smoke:
        train = train[:40]
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    model = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    model.load_state_dict(state)
    model.eval()
    embeddings = encode_graphs(model, train, [g.edges for g in train], config, device)
    print(f"[denoisers] {len(train)} train graphs encoded (nodes {min(g.node_count for g in train)}-"
          f"{max(g.node_count for g in train)})", flush=True)

    settings = community_settings(config.community)[:1 if args.smoke else None]
    variants = [(a, layers) for a in config.denoiser.architectures
                for layers in (config.denoiser.attention_layers if a == "attention" else (0,))]
    out_dir = run_dir / "denoisers"
    out_dir.mkdir(exist_ok=True)
    communities_path = run_dir / "communities.json"
    communities = json.loads(communities_path.read_text()) if communities_path.exists() else {}
    info = run_info(device)
    results = []
    for rule, value in settings:
        latents = None
        for architecture, layers in variants:
            name = denoiser_file_name(architecture, layers, rule, value)
            if (out_dir / f"{name}.json").exists():
                print(f"[denoisers] {name}: done, skipped", flush=True)
                continue
            if latents is None:
                start = time.time()
                latents = [graph_latent(e, g.index, community_count(g.node_count, rule, value), config)
                           for g, e in zip(train, embeddings)]
                ks = np.array([lat.k for lat in latents])
                communities[community_setting_name(rule, value)] = {
                    "rule": rule, "value": value, "seconds": round(time.time() - start, 1),
                    "k_mean": float(ks.mean()), "k_min": int(ks.min()), "k_max": int(ks.max()),
                    "share_k1": float((ks == 1).mean())}
                communities_path.write_text(json.dumps(communities, indent=2), encoding="utf-8")
                print(f"[denoisers] {community_setting_name(rule, value)}: "
                      f"{communities[community_setting_name(rule, value)]}", flush=True)
            start = time.time()
            result = train_generative_denoiser(latents, [g.edges for g in train], architecture, config, device,
                                               attention_layers=layers, log_every=args.log_every,
                                               community_tag=community_setting_tag(rule, value),
                                               size_buckets=config.denoiser_batching.size_buckets)
            seconds = round(time.time() - start, 1)
            torch.save(result.model.state_dict(), out_dir / f"{name}.pt")
            history = dict(result.history, seconds=seconds, rule=rule, value=value, run_info=info)
            (out_dir / f"{name}.json").write_text(json.dumps(history), encoding="utf-8")
            losses = np.array(result.history["train_loss"], dtype=float)
            tail = losses[-min(1000, len(losses)):]
            summary = {"name": name, "seconds": seconds, "final_loss_mean_last_1000": float(np.nanmean(tail)),
                       "skipped": len(result.history["skipped_epochs"])}
            print(f"[denoisers] {json.dumps(summary)}", flush=True)
            results.append(summary)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[denoisers] zip {archive}", flush=True)
    return results


if __name__ == "__main__":
    main()
