"""Pilot 2 (2026-12-01 evening): start x step x guidance x network, with per-pair frequencies. VALIDATION graphs only.

On the same damaged validation graphs as stage A / pilot 1 (noise seed rule of stage A; the SAME noise for every
setting of one damaged graph), with k = pilot.k and the denoiser pilot.architecture:
  starts   damaged = the current method (damaged embedding + noise at t)
           centres = the community centres of the damaged graph + noise at t (hypstab/collection/noise_start.py)
  steps    pilot.t_values, the same for both starts
  guidance pilot.guidance; with / without the trained network (everything else identical)
  diagnostic (ANALYSIS ONLY, leaks by design): centres start with the frame (features, communities, mean / std) of the
           COMPLETE graph; the known edges for guidance and the candidate pairs stay those of the damaged graph
  baselines no_diffusion, clamp_only, common_neighbours, adamic_adar
For every row: return rate, recovered / wrong edges per repair, wrong share between blocks, diversity, MMD, and the
FREQUENCY measures (does a pair added in many of the K repairs tend to be a removed edge?). Per-pair counts are saved.

Usage (from the repository root):
    python scripts/collection_noise_start_pilot2.py --run-dir <collection run dir>
        [--pilot-config configs/hypstab/noise_start_pilot2.toml]

Output (resumable; refuses a different pilot config): <run dir>/noise_start_pilot2/
    pilot_config.toml, run_info.json, provenance_<frame>.json, rows/<row>.json, counts/<row>.npz (per graph: candidate
    pair keys, count out of K, removed flag), summary.csv. Nothing else in the run dir is written.
"""

from __future__ import annotations

import argparse
import csv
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
from hypstab.collection.noise_start import (  # noqa: E402
    FrequencyPilotConfig,
    NoiseStartPilotConfig,
    block_separation_auc,
    build_frames,
    frame_provenance,
    frequency_measures,
    load_frequency_pilot_config,
    pair_counts,
    repair_measures,
    run_chain,
    top_m_from_points,
)
from hypstab.collection.realism import adjacency_from_keys, realism  # noqa: E402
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
from hypstab.runinfo import resolve_device, run_info  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402

STAGE_A_MARKER = 10**6       # = collection_select.BATCH_MARKER: stage A's noise seed rule


def chain_pilot(pilot: FrequencyPilotConfig, t: int) -> NoiseStartPilotConfig:
    """The fields run_chain reads (architecture, layers, clip, t_start) in pilot 1's config type."""
    return NoiseStartPilotConfig(validation_graphs=pilot.validation_graphs, real_reference_graphs=0,
                                 reconstructions=pilot.reconstructions, t_start=t, architecture=pilot.architecture,
                                 attention_layers=pilot.attention_layers, k_values=(pilot.k,), clip_x0=pilot.clip_x0,
                                 guidance=pilot.guidance, current_t_star=t, damage_fraction=pilot.damage_fraction,
                                 series=pilot.series)


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pilot-config", default=str(REPO_ROOT / "configs" / "hypstab" / "noise_start_pilot2.toml"))
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    config = load_collection_config(run_dir / "config.toml")
    pilot, pilot_text = load_frequency_pilot_config(args.pilot_config, config)
    device = resolve_device(config.run.device)
    out = run_dir / "noise_start_pilot2"
    (out / "rows").mkdir(parents=True, exist_ok=True)
    (out / "counts").mkdir(exist_ok=True)
    saved = out / "pilot_config.toml"
    if saved.exists() and saved.read_text(encoding="utf-8") != pilot_text:
        raise SystemExit(f"{saved} differs from {args.pilot_config}: use a copy of the run dir for another config")
    saved.write_text(pilot_text, encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(run_info(device), indent=2), encoding="utf-8")

    graphs, split = load_collection(run_dir / "collection.npz")
    val = [graphs[i] for i in split.validation[:pilot.validation_graphs]]
    n = val[0].node_count
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    encoder.eval()
    reference = [adjacency_from_keys(pair_keys(g.edges, n), n) for g in val]
    K, k = pilot.reconstructions, pilot.k
    denoiser = load_denoiser(run_dir / "denoisers",
                             RepairSetting("diffusion", pilot.architecture, pilot.attention_layers, k),
                             config.encoder.dim, config, device)
    rows: list[dict] = []

    for s in range(pilot.series):
        visible, removed = [], []
        for g in val:
            series = damage_series_for_graph(g, (pilot.damage_fraction,), ("random",), pilot.series,
                                             config.perturbation.seed)["random"][s]
            v, r = split_damage(g, series, 0)
            visible.append(v)
            removed.append(r)
        seed = repair_noise_seed(config.repair.seed, STAGE_A_MARKER, s, 0)
        candidates = [candidate_pairs(v, n) for v in visible]
        cand_keys = [c[:, 0] * n + c[:, 1] for c in candidates]

        def record(name: str, compute) -> None:
            path = out / "rows" / f"{name}.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                return
            start = time.time()
            info, added, points = compute()
            counts = [pair_counts(a, ck) for a, ck in zip(added, cand_keys)]
            measures, adjacency = repair_measures(val, visible, removed, added)
            row = dict(row=name, series=s, **info, **measures,
                       **frequency_measures(val, visible, removed, counts, pilot.frequency_bins),
                       **realism(reference, adjacency))
            if points is not None:
                row["block_separation_auc"] = float(np.mean(
                    [block_separation_auc(points[b * K + j], g.blocks, config)
                     for b, g in enumerate(val) for j in range(K)]))
            row["seconds"] = time.time() - start
            np.savez_compressed(
                out / "counts" / f"{name}.npz", graph_index=np.array([g.index for g in val]),
                offsets=np.concatenate([[0], np.cumsum([len(c) for c in counts])]),
                pair_keys=np.concatenate(cand_keys), counts=np.concatenate(counts).astype(np.int32),
                removed=np.concatenate([np.isin(ck, pair_keys(r, n)) for ck, r in zip(cand_keys, removed)]),
                reconstructions=K)
            path.write_text(json.dumps(row), encoding="utf-8")
            rows.append(row)
            print(f"[pilot2] {name}: return {row['return_rate']:.4f} frequency_auc {row['frequency_auc']:.3f} "
                  f"diversity {row['diversity_mean_jaccard']:.3f} mmd_degree {row['mmd_degree']:.4f} "
                  f"({row['seconds']:.0f} s)", flush=True)

        tag = f"s{s}"
        oracle_path = out / "rows" / f"{tag}_damaged_no_repair.json"
        if not oracle_path.exists():
            hits = total = 0.0
            for g, v, r, c in zip(val, visible, removed, candidates):
                within_cand = int(np.sum(g.blocks[c[:, 0]] == g.blocks[c[:, 1]]))
                within_removed = int(np.sum(g.blocks[r[:, 0]] == g.blocks[r[:, 1]]))
                hits += within_removed * min(1.0, len(r) / max(within_cand, 1))
                total += len(r)
            oracle_path.write_text(json.dumps(dict(
                row=oracle_path.stem, series=s, method="damaged graph, nothing added",
                oracle_return_rate=hits / total, removed_per_graph=total / len(val),
                **realism(reference, [adjacency_from_keys(pair_keys(v, n), n) for v in visible]))), encoding="utf-8")
        rows.append(json.loads(oracle_path.read_text(encoding="utf-8")))

        for setting in (RepairSetting("no_diffusion"), RepairSetting("common_neighbours"),
                        RepairSetting("adamic_adar"), RepairSetting("clamp_only", k=k)):
            def baseline(setting=setting):
                results = repair_damaged_graphs(encoder, None, setting, val, visible, removed, K, seed, config, device)
                return dict(method=setting.name, k=setting.k), [res.added for res in results], None
            record(f"{tag}_{setting.name}", baseline)

        frames = {"damaged graph": build_frames(encoder, val, visible, k, K, config, device)}
        if pilot.diagnostic_complete_frame:
            frames["complete graph"] = build_frames(encoder, val, [g.edges for g in val], k, K, config, device)
        for source, frame in frames.items():
            prov = out / f"provenance_{tag}_{source.split()[0]}.json"
            if not prov.exists():
                prov.write_text(json.dumps(frame_provenance(
                    frame, val, visible if source == "damaged graph" else [g.edges for g in val], source,
                    chain_pilot(pilot, max(pilot.t_values)), seed, config, device, k), indent=2), encoding="utf-8")

        def chain_row(frame, start: str, t: int, g_strength: float, net, frame_name: str):
            def compute():
                points = run_chain(frame, net, chain_pilot(pilot, t), k, g_strength, visible, seed, config, device,
                                   from_noise=(start == "centres"), t_star=t)
                added = top_m_from_points(points, visible, removed, K, config)
                return (dict(method=f"{start} start, {'network' if net is not None else 'no network'}",
                             frame=frame_name, start=start, k=k, t=t, guidance=g_strength,
                             network=net is not None), added, points)
            return compute

        for start in pilot.starts:
            for t in pilot.t_values:
                for g_strength in pilot.guidance:
                    for label, net in (("network", denoiser), ("no_network", None)):
                        record(f"{tag}_{start}_t{t}_g{g_strength:g}_{label}",
                               chain_row(frames["damaged graph"], start, t, g_strength, net, "damaged graph"))
        if pilot.diagnostic_complete_frame:
            for g_strength in pilot.diagnostic_guidance:
                for label, net in (("network", denoiser), ("no_network", None)):
                    record(f"{tag}_DIAGNOSTIC_complete_frame_centres_t{pilot.diagnostic_t}_g{g_strength:g}_{label}",
                           chain_row(frames["complete graph"], "centres", pilot.diagnostic_t, g_strength, net,
                                     "complete graph (diagnostic, leaks)"))

    flat = []
    for row in rows:
        row = dict(row)
        for label, value in (row.pop("frequency_bins", None) or {}).items():
            row[f"bin_{label}_pairs"] = value["pairs"]
            row[f"bin_{label}_share_original"] = value["share_original"]
        flat.append(row)
    fields = sorted({key for row in flat for key in row}, key=lambda key: (key != "row", key))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
    return rows


if __name__ == "__main__":
    main()
