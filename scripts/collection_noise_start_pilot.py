"""Pilot 2026-12-01: start the reverse chain from NOISE ONLY (hypstab/collection/noise_start.py). VALIDATION graphs only.

Part A - generation, no damage: frame (communities, mean / std, signs, features) from the COMPLETE validation graph;
         start = every node at its community centre + noise at t_start; chain WITH vs WITHOUT the trained network
         (same frame, same noise, same clip, same decoding); keep the M = |E| best pairs of each sample.
Part B - repair: frame from the DAMAGED graph (the same damaged graphs as stage A: selection series rule); the same
         two chains + the CURRENT method (start from the damaged embedding at current_t_star, with / without network)
         and the deterministic baselines, all on the same damaged graphs and the same noise seed.

Usage (from the repository root):
    python scripts/collection_noise_start_pilot.py --run-dir <collection run dir>
        [--pilot-config configs/hypstab/noise_start_pilot.toml] [--parts A B]

Output (resumable; refuses a different pilot config): <run dir>/noise_start_pilot/
    pilot_config.toml, run_info.json, provenance_<part>_k<k>.json (where centres / mean / std come from and one
    worked start state), rows/<row>.json, summary.csv. Nothing else in the run dir is written.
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
from hypstab.collection.encoder import encode_graphs  # noqa: E402
from hypstab.collection.noise_start import (  # noqa: E402
    block_separation_auc,
    build_frames,
    frame_provenance,
    generation_measures,
    load_pilot_config,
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

STAGE_A_MARKER = 10**6       # = collection_select.BATCH_MARKER: part B uses stage A's noise seed rule
PART_A_MARKER = 2 * 10**6


def chain_aucs(points, graphs, k_rec, config) -> float:
    return float(np.mean([block_separation_auc(points[b * k_rec + j], g.blocks, config)
                          for b, g in enumerate(graphs) for j in range(k_rec)]))


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pilot-config", default=str(REPO_ROOT / "configs" / "hypstab" / "noise_start_pilot.toml"))
    parser.add_argument("--parts", nargs="*", default=["A", "B"], choices=["A", "B"])
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    config = load_collection_config(run_dir / "config.toml")
    pilot, pilot_text = load_pilot_config(args.pilot_config, config)
    device = resolve_device(config.run.device)
    out = run_dir / "noise_start_pilot"
    (out / "rows").mkdir(parents=True, exist_ok=True)
    saved = out / "pilot_config.toml"
    if saved.exists() and saved.read_text(encoding="utf-8") != pilot_text:
        raise SystemExit(f"{saved} differs from {args.pilot_config}: use a copy of the run dir for another config")
    saved.write_text(pilot_text, encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps(run_info(device), indent=2), encoding="utf-8")

    graphs, split = load_collection(run_dir / "collection.npz")
    val = [graphs[i] for i in split.validation[:pilot.validation_graphs]]
    floor = [graphs[i] for i in split.validation[pilot.validation_graphs:
                                                 pilot.validation_graphs + pilot.real_reference_graphs]]
    n = val[0].node_count
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    encoder.eval()
    reference = [adjacency_from_keys(pair_keys(g.edges, n), n) for g in val]
    K = pilot.reconstructions
    rows: list[dict] = []

    def record(name: str, compute) -> None:
        path = out / "rows" / f"{name}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            return
        start = time.time()
        row = dict(row=name, **compute())
        row["seconds"] = time.time() - start
        path.write_text(json.dumps(row), encoding="utf-8")
        rows.append(row)
        print(f"[pilot] {json.dumps(row)}", flush=True)

    def denoiser_for(k: int):
        setting = RepairSetting("diffusion", pilot.architecture, pilot.attention_layers, k)
        return load_denoiser(run_dir / "denoisers", setting, config.encoder.dim, config, device)

    # ------------------------------------------------------------------ part A: generation from the complete frame
    if "A" in args.parts:
        complete = [g.edges for g in val]
        if floor:
            record("A_real_vs_real", lambda: dict(
                part="A", method="real graphs (validation 10-19) vs the 10 reference graphs",
                **realism(reference, [adjacency_from_keys(pair_keys(g.edges, n), n) for g in floor])))

        def complete_decoded():
            points = torch.stack(encode_graphs(encoder, val, complete, config, device))
            measures, adjacency = generation_measures(points, val, 1, config)
            return dict(part="A", method="complete graph encoded and decoded (no chain)", **measures,
                        **realism(reference, adjacency))
        record("A_complete_decoded", complete_decoded)

        seed_a = repair_noise_seed(config.repair.seed, PART_A_MARKER, 0, 0)
        for k in pilot.k_values:
            frame = build_frames(encoder, val, complete, k, K, config, device)
            prov = out / f"provenance_A_k{k}.json"
            if not prov.exists():
                prov.write_text(json.dumps(frame_provenance(frame, val, complete, "complete graph", pilot, seed_a,
                                                            config, device, k), indent=2), encoding="utf-8")
            denoiser = denoiser_for(k)
            for label, net in (("network", denoiser), ("no_network", None)):
                def generate(net=net, label=label):
                    points = run_chain(frame, net, pilot, k, 0.0, complete, seed_a, config, device, from_noise=True)
                    measures, adjacency = generation_measures(points, val, K, config)
                    return dict(part="A", method=f"noise start, {label}", k=k, guidance=0.0, **measures,
                                **realism(reference, adjacency))
                record(f"A_noise_start_{label}_k{k}", generate)

    # ------------------------------------------------------------------ part B: repair from the damaged frame
    if "B" in args.parts:
        for s in range(pilot.series):
            visible, removed = [], []
            for g in val:
                series = damage_series_for_graph(g, (pilot.damage_fraction,), ("random",), pilot.series,
                                                 config.perturbation.seed)["random"][s]
                v, r = split_damage(g, series, 0)
                visible.append(v)
                removed.append(r)
            seed_b = repair_noise_seed(config.repair.seed, STAGE_A_MARKER, s, 0)
            tag = f"s{s}"

            def damaged_row():
                damaged = [adjacency_from_keys(pair_keys(v, n), n) for v in visible]
                hits = total = 0.0
                for g, v, r in zip(val, visible, removed):
                    cand = candidate_pairs(v, n)
                    within_cand = int(np.sum(g.blocks[cand[:, 0]] == g.blocks[cand[:, 1]]))
                    within_removed = int(np.sum(g.blocks[r[:, 0]] == g.blocks[r[:, 1]]))
                    hits += within_removed * min(1.0, len(r) / max(within_cand, 1))
                    total += len(r)
                return dict(part="B", method="damaged graph, nothing added", oracle_return_rate=hits / total,
                            removed_per_graph=total / len(val), **realism(reference, damaged))
            record(f"B_{tag}_damaged_no_repair", damaged_row)

            def baseline(setting: RepairSetting):
                def compute():
                    results = repair_damaged_graphs(encoder, None, setting, val, visible, removed, K, seed_b,
                                                    config, device)
                    measures, adjacency = repair_measures(val, visible, removed, [res.added for res in results])
                    return dict(part="B", method=setting.name, k=setting.k, **measures,
                                **realism(reference, adjacency))
                return compute
            for name in ("no_diffusion", "common_neighbours", "adamic_adar"):
                record(f"B_{tag}_{name}", baseline(RepairSetting(name)))

            for k in pilot.k_values:
                record(f"B_{tag}_clamp_only_k{k}", baseline(RepairSetting("clamp_only", k=k)))
                frame = build_frames(encoder, val, visible, k, K, config, device)
                prov = out / f"provenance_B_{tag}_k{k}.json"
                if not prov.exists():
                    prov.write_text(json.dumps(frame_provenance(frame, val, visible, "damaged graph", pilot, seed_b,
                                                                config, device, k), indent=2), encoding="utf-8")
                denoiser = denoiser_for(k)
                for g_strength in pilot.guidance:
                    for start_name, from_noise in (("noise_start", True), ("current", False)):
                        for label, net in (("network", denoiser), ("no_network", None)):
                            def repair(net=net, label=label, from_noise=from_noise, start_name=start_name,
                                       g_strength=g_strength):
                                t = pilot.t_start if from_noise else pilot.current_t_star
                                points = run_chain(frame, net, pilot, k, g_strength, visible, seed_b, config,
                                                   device, from_noise=from_noise, t_star=t)
                                added = top_m_from_points(points, visible, removed, K, config)
                                measures, adjacency = repair_measures(val, visible, removed, added)
                                return dict(part="B", method=f"{start_name}, {label}", k=k, t_start=t,
                                            guidance=g_strength, block_separation_auc=chain_aucs(points, val, K, config),
                                            **measures, **realism(reference, adjacency))
                            record(f"B_{tag}_{start_name}_{label}_k{k}_g{g_strength:g}", repair)

    fields = sorted({key for row in rows for key in row}, key=lambda key: (key != "row", key))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
