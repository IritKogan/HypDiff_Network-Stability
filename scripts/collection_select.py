"""Decision 15, validation selection: compare every repair setting on the VALIDATION graphs (never test graphs).

Uses a stage 1-5 run dir (scripts/collection_encoder.py + scripts/collection_denoisers.py). For the first
selection.validation_graphs validation graphs, selection.series random damage series at selection.damage_fraction
(nested rule of the main experiment) and selection.reconstructions repairs per damaged graph, every setting is run
on the SAME damaged graphs with the SAME noise (paired):
  no_diffusion, common_neighbours, adamic_adar                      (once)
  clamp_only                                                         (per k)
  guidance_only  (noise + known-edge guidance, no trained network)   (per k, t*, guidance, clip)
  diffusion      (per trained denoiser: architecture / layers / k, and t*, guidance, clip)
Filters (--k, --architectures, --t-star, --guidance, --methods) run a subset; finished settings are skipped
(resumable). Output: <run dir>/selection/<setting>.json and selection_summary.csv (one row per setting).

Columns: return_rate (share of removed edges that came back, over all repairs), within / between block (block labels
for ANALYSIS only), oracle_return_rate (a predictor that knows the true blocks and adds m pairs uniformly among
within-block candidates), mmd_degree / mmd_clustering / mmd_spectre of the repaired graphs vs the ORIGINAL validation
graphs (HypDiff's MMD), the same MMDs for the damaged graphs without repair (first row), diversity = mean Jaccard of
the added edge sets between repairs of one damaged graph (1 = identical), seconds per damaged graph.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection.config import load_collection_config  # noqa: E402
from hypstab.collection.data import load_collection  # noqa: E402
from hypstab.collection.realism import added_jaccard_diversity, adjacency_from_keys, realism  # noqa: E402
from hypstab.collection.repair import (  # noqa: E402
    RepairSetting,
    candidate_pairs,
    damage_series_for_graph,
    load_denoiser,
    repair_damaged_graphs,
    repair_noise_seed,
    split_damage,
)
from hypstab.data.split import pair_keys  # noqa: E402
from hypstab.runinfo import resolve_device  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402

BATCH_MARKER = 10**6     # noise seed of a whole validation batch: SeedSequence([repair.seed, 21, 10**6, series, 0])


def settings(config, args) -> list[RepairSetting]:
    rep, den = config.repair, config.denoiser
    ks = args.k or list(config.community.k_candidates)
    t_stars = args.t_star or list(rep.t_star_candidates)
    guidance = args.guidance if args.guidance is not None else list(rep.guidance_candidates)
    clips = list(config.diffusion.clip_x0_candidates)
    architectures = args.architectures or list(den.architectures)
    out = [RepairSetting("no_diffusion"), RepairSetting("common_neighbours"), RepairSetting("adamic_adar")]
    out += [RepairSetting("clamp_only", k=k) for k in ks]
    out += [RepairSetting("guidance_only", "", 0, k, t, g, c)
            for k, t, g, c in itertools.product(ks, t_stars, guidance, clips)]
    for architecture in architectures:
        layers = list(den.attention_layers) if architecture == "attention" else [0]
        out += [RepairSetting("diffusion", architecture, l, k, t, g, c)
                for l, k, t, g, c in itertools.product(layers, ks, t_stars, guidance, clips)]
    if args.methods:
        out = [s for s in out if s.method in args.methods]
    return out


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--architectures", nargs="*", default=None)
    parser.add_argument("--k", type=int, nargs="*", default=None)
    parser.add_argument("--t-star", type=int, nargs="*", default=None)
    parser.add_argument("--guidance", type=float, nargs="*", default=None)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    config = load_collection_config(run_dir / "config.toml")
    sel = config.selection
    device = resolve_device(config.run.device)
    graphs, split = load_collection(run_dir / "collection.npz")
    val = [graphs[i] for i in split.validation[:sel.validation_graphs]]
    n = val[0].node_count
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    encoder.eval()
    dim = config.encoder.dim

    # damaged validation graphs: series s, the single level selection.damage_fraction
    batches = []
    for s in range(sel.series):
        visible, removed = [], []
        for g in val:
            series = damage_series_for_graph(g, (sel.damage_fraction,), ("random",), sel.series,
                                             config.perturbation.seed)["random"][s]
            v, r = split_damage(g, series, 0)
            visible.append(v)
            removed.append(r)
        batches.append((s, visible, removed))

    reference = [adjacency_from_keys(pair_keys(g.edges, n), n) for g in val]
    out_dir = run_dir / "selection"
    out_dir.mkdir(exist_ok=True)
    rows: list[dict] = []

    # reference row: damaged graphs, nothing added; oracle value from the true blocks (analysis only)
    damaged = [adjacency_from_keys(pair_keys(v, n), n) for _, vis, _ in batches for v in vis]
    oracle_hits, oracle_total = 0.0, 0
    for _, vis, rem in batches:
        for g, v, r in zip(val, vis, rem):
            cand = candidate_pairs(v, n)
            within_cand = int(np.sum(g.blocks[cand[:, 0]] == g.blocks[cand[:, 1]]))
            within_removed = int(np.sum(g.blocks[r[:, 0]] == g.blocks[r[:, 1]]))
            oracle_hits += within_removed * min(1.0, len(r) / max(within_cand, 1))
            oracle_total += len(r)
    rows.append(dict(setting="damaged_graph_no_repair", oracle_return_rate=oracle_hits / oracle_total,
                     **realism(reference, damaged)))
    print(f"[select] reference: {json.dumps(rows[0])}", flush=True)

    denoisers: dict[str, torch.nn.Module] = {}
    for setting in settings(config, args):
        path = out_dir / f"{setting.name}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
            continue
        denoiser = None
        if setting.method == "diffusion":
            key = f"{setting.architecture}_L{setting.attention_layers}_k{setting.k}"
            if key not in denoisers:
                denoisers.clear()
                denoisers[key] = load_denoiser(run_dir / "denoisers", setting, dim, config, device)
            denoiser = denoisers[key]
        start = time.time()
        hits_w = hits_b = total_w = total_b = 0
        repaired, diversity = [], []
        for s, visible, removed in batches:
            results = repair_damaged_graphs(encoder, denoiser, setting, val, visible, removed, sel.reconstructions,
                                            repair_noise_seed(config.repair.seed, BATCH_MARKER, s, 0), config, device)
            for g, v, r, res in zip(val, visible, removed, results):
                within = g.blocks[r[:, 0]] == g.blocks[r[:, 1]]
                hits_w += int(res.hits[:, within].sum())
                hits_b += int(res.hits[:, ~within].sum())
                total_w += int(within.sum()) * res.hits.shape[0]
                total_b += int((~within).sum()) * res.hits.shape[0]
                vis_keys = pair_keys(v, n)
                repaired += [adjacency_from_keys(np.concatenate([vis_keys, row]), n) for row in res.added]
                diversity.append(added_jaccard_diversity(res.added))
        row = dict(setting=setting.name, method=setting.method, architecture=setting.architecture,
                   attention_layers=setting.attention_layers, k=setting.k, t_star=setting.t_star,
                   guidance=setting.guidance, clip_x0=setting.clip_x0,
                   return_rate=(hits_w + hits_b) / (total_w + total_b),
                   return_rate_within=hits_w / max(total_w, 1), return_rate_between=hits_b / max(total_b, 1),
                   diversity_mean_jaccard=float(np.mean(diversity)),
                   seconds_per_damaged_graph=(time.time() - start) / (len(batches) * len(val)),
                   **realism(reference, repaired))
        path.write_text(json.dumps(row), encoding="utf-8")
        rows.append(row)
        print(f"[select] {json.dumps(row)}", flush=True)

    fields = sorted({key for row in rows for key in row}, key=lambda k: (k != "setting", k))
    with (run_dir / "selection_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
