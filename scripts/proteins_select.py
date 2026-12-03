"""Decision 16 items 5-7 (modules 6-7): run-time measurement and validation selection on PROTEINS.

Usage (from the repository root, on the GPU laptop; resumable - re-run the same command after a crash):
    python scripts/proteins_select.py --time 3          # module 6: time a few settings on 3 validation graphs
    python scripts/proteins_select.py --stage a [--zip] # stage A: guidance 0, the whole grid
    python scripts/proteins_select.py --stage b [--zip] # stage B: guidance candidates on the stage-A winner
    python scripts/proteins_select.py --counts NAME ... [--zip]   # per-pair counts of chosen stage-A settings
        [--run-dir artifacts/hypstab_runs/proteins_denoisers] [--config configs/hypstab/proteins_collection.toml]
        [--set section.key=value ...]

Uses the denoiser run directory (encoder.pt, denoisers/*.pt). The CURRENT config must equal that run's config in
every section the run trained with (checked); the selection sections come from the current config and are saved
in <run dir>/selection/config.toml (a resume with a different config is refused).

Every setting is run on the SAME damaged validation graphs (one random series at selection.damage_fraction, the
nested rule of the main experiment), in the SAME batches (graphs sorted by size) with the SAME noise seeds (paired).
Validation graphs only; test graphs are never read.
Stage A (guidance 0): no_diffusion, common_neighbours, adamic_adar; clamp_only per community setting; guidance_only
(noise, no network) and diffusion (per architecture) per community setting x t* x clip.
Stage B: repair.guidance_candidates > 0 for the stage-A winner and its matching guidance_only setting.
Rule (students 2026-12-02): a diffusion setting passes if its three MMDs are not worse than guidance_only with the
same community / t* / guidance / clip, and its mean excess similarity <= selection.excess_similarity_max; the
winner = the passing setting with the highest frequency_auc. Deterministic baselines are reported by score_auc.

Output in <run dir>/selection/: <setting>.json, selection_summary.csv (one row per setting), choice_<stage>.json.
--counts NAME ... (students 2026-12-02, uncertainty check of "direction 2"): re-runs the named stage-A settings on the
SAME damaged graphs / batches / seeds and saves, per damaged graph, every candidate pair's count over the K repairs,
its score averaged over the repairs and whether it is a removed edge: <run dir>/selection_counts/<name>.npz.
--time N writes timing.json: seconds per damaged graph for representative settings and a projection of stage A and
of the test run (time ~ t*, from the t* = 999 measurement; no other source).
"""

from __future__ import annotations

import argparse
import csv
import itertools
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

from hypstab.collection.diffusion import build_denoiser  # noqa: E402
from hypstab.collection.measures import graph_measures, pool_measures, realism_of_repairs, repaired_adjacency  # noqa: E402,E501
from hypstab.collection.proteins import (  # noqa: E402
    community_settings,
    denoiser_file_name,
    prepare_proteins,
    proteins_config_from_dict,
    proteins_config_to_toml,
)
from hypstab.collection.realism import realism  # noqa: E402
from hypstab.collection.repair import (  # noqa: E402
    RepairSetting,
    damage_series_for_graph,
    repair_damaged_graphs,
    repair_noise_seed,
    split_damage,
)
from hypstab.collection.realism import adjacency_from_keys  # noqa: E402
from hypstab.data.split import pair_keys  # noqa: E402
from hypstab.runinfo import resolve_device, run_info  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "artifacts" / "hypstab_runs" / "proteins_denoisers"
TRAINED_SECTIONS = ("geometry", "data", "split", "features", "encoder", "encoder_validation", "decoder", "community",
                    "diffusion", "denoiser", "denoiser_batching")
BATCH_MARKER = 10**6
MMDS = ("mmd_degree", "mmd_clustering", "mmd_spectre")


# --------------------------------------------------------------------------- settings / rule


def community_of(rule: str, value: int) -> dict:
    return {"community_rule": rule, "k": value}


def stage_a_settings(config) -> list[RepairSetting]:
    out = [RepairSetting("no_diffusion"), RepairSetting("common_neighbours"), RepairSetting("adamic_adar")]
    communities = community_settings(config.community)
    t_stars, clips = config.repair.t_star_candidates, config.diffusion.clip_x0_candidates
    out += [RepairSetting("clamp_only", **community_of(r, v)) for r, v in communities]
    out += [RepairSetting("guidance_only", "", 0, v, t, 0.0, c, r)
            for (r, v), t, c in itertools.product(communities, t_stars, clips)]
    for architecture in config.denoiser.architectures:
        layers = config.denoiser.attention_layers if architecture == "attention" else (0,)
        out += [RepairSetting("diffusion", architecture, l, v, t, 0.0, c, r)
                for l, (r, v), t, c in itertools.product(layers, communities, t_stars, clips)]
    return out


def stage_b_settings(config, winner: dict) -> list[RepairSetting]:
    out = []
    for g in config.repair.guidance_candidates:
        if g == 0:
            continue
        out.append(RepairSetting("guidance_only", "", 0, winner["k"], winner["t_star"], g, winner["clip_x0"],
                                 winner["community_rule"]))
        out.append(RepairSetting("diffusion", winner["architecture"], winner["attention_layers"], winner["k"],
                                 winner["t_star"], g, winner["clip_x0"], winner["community_rule"]))
    return out


def matching_key(row: dict) -> tuple:
    return (row["community_rule"], row["k"], row["t_star"], row["guidance"], row["clip_x0"])


def apply_rule(rows: list[dict], excess_max: float) -> dict:
    """Mark every diffusion row (passes_realism / passes_diversity) and return the winner (or None)."""
    noise_only = {matching_key(r): r for r in rows if r.get("method") == "guidance_only"}
    candidates = []
    for row in rows:
        if row.get("method") != "diffusion":
            continue
        reference = noise_only.get(matching_key(row))
        row["passes_realism"] = bool(reference is not None and all(row[m] <= reference[m] for m in MMDS))
        row["passes_diversity"] = bool(row["excess_similarity"] <= excess_max)
        if row["passes_realism"] and row["passes_diversity"]:
            candidates.append(row)
    winner = max(candidates, key=lambda r: r["frequency_auc"]) if candidates else None
    baselines = {r["setting"]: {"score_auc": r["score_auc"], "frequency_auc": r["frequency_auc"],
                                "return_rate": r["return_rate"]}
                 for r in rows if r.get("method") in ("no_diffusion", "clamp_only", "common_neighbours", "adamic_adar")}
    return {"winner": winner, "passing": len(candidates),
            "diffusion_settings": sum(r.get("method") == "diffusion" for r in rows), "baselines": baselines}


# --------------------------------------------------------------------------- run


def load_config(args, run_dir: Path):
    from scripts.collection_encoder import apply_overrides

    with open(args.config, "rb") as handle:
        raw = apply_overrides(tomllib.load(handle), args.overrides)
    config = proteins_config_from_dict(raw)
    with (run_dir / "config.toml").open("rb") as handle:
        trained = tomllib.load(handle)
    mine = tomllib.loads(proteins_config_to_toml(config))
    for section in TRAINED_SECTIONS:
        if trained.get(section) != mine[section]:
            raise SystemExit(f"[{section}] of {args.config} differs from the denoiser run {run_dir}")
    return config


def open_selection(config, out_dir: Path) -> None:
    text = proteins_config_to_toml(config)
    saved = out_dir / "config.toml"
    out_dir.mkdir(parents=True, exist_ok=True)
    if saved.exists() and saved.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{out_dir} was made with a DIFFERENT config; use another --run-dir")
    saved.write_text(text, encoding="utf-8")


def build_batches(config, graphs, series_ids=None) -> list[dict]:
    """Damaged validation graphs, sorted by size, cut into batches of selection.graphs_per_batch (same for all).

    ``series_ids`` = the REAL series numbers to use (default 0 .. selection.series - 1, as stage A). Every series
    has its own random stream (experiment.damage._series_rng), so series s is the same whatever else is drawn, and
    the batch noise seed uses the real id s (series 0 = stage A's seeds; new ids = new seeds)."""
    sel = config.selection
    series_ids = tuple(range(sel.series)) if series_ids is None else tuple(series_ids)
    drawn = max(series_ids) + 1
    order = sorted(range(len(graphs)), key=lambda i: (graphs[i].node_count, graphs[i].index))
    batches = []
    for s in series_ids:
        for b, start in enumerate(range(0, len(order), sel.graphs_per_batch)):
            members = [graphs[i] for i in order[start:start + sel.graphs_per_batch]]
            visible, removed = [], []
            for g in members:
                series = damage_series_for_graph(g, (sel.damage_fraction,), ("random",), drawn,
                                                 config.perturbation.seed)["random"][s]
                if series.series_index != s:
                    raise AssertionError("damage series id mismatch")
                v, r = split_damage(g, series, 0)
                visible.append(v)
                removed.append(r)
            batches.append({"series": s, "batch": b, "graphs": members, "visible": visible, "removed": removed,
                            "seed": repair_noise_seed(config.repair.seed, BATCH_MARKER, s, b)})
    return batches


def run_counts(setting, encoder, denoiser, batches, config, device, path: Path) -> dict:
    """Per damaged graph: candidate keys, count over the K repairs, mean score, removed flag (concatenated)."""
    from hypstab.collection.noise_start import pair_counts

    sel = config.selection
    parts = {name: [] for name in ("graph_index", "node_count", "candidate_key", "count", "mean_score", "removed")}
    measures = []
    for batch in batches:
        results = repair_damaged_graphs(encoder, denoiser, setting, batch["graphs"], batch["visible"],
                                        batch["removed"], sel.reconstructions, batch["seed"], config, device)
        for g, r, res in zip(batch["graphs"], batch["removed"], results):
            measures.append(graph_measures(g.node_count, r, res.added, res.hits, res.candidate_keys,
                                           res.mean_score, sel.frequency_bins))
            size = len(res.candidate_keys)
            parts["graph_index"].append(np.full(size, g.index))
            parts["node_count"].append(np.full(size, g.node_count))
            parts["candidate_key"].append(res.candidate_keys)
            parts["count"].append(pair_counts(res.added, res.candidate_keys))
            parts["mean_score"].append(res.mean_score.astype(np.float64))
            parts["removed"].append(np.isin(res.candidate_keys, pair_keys(r, g.node_count)))
    np.savez_compressed(path, reconstructions=sel.reconstructions,
                        **{k: np.concatenate(v) for k, v in parts.items()})
    return dict(setting=setting.name, **pool_measures(measures, sel.frequency_bins))


def run_setting(setting, encoder, denoiser, batches, config, device) -> dict:
    sel = config.selection
    start = time.time()
    measures, repaired, complete = [], [], []
    for batch in batches:
        results = repair_damaged_graphs(encoder, denoiser, setting, batch["graphs"], batch["visible"],
                                        batch["removed"], sel.reconstructions, batch["seed"], config, device)
        for g, v, r, res in zip(batch["graphs"], batch["visible"], batch["removed"], results):
            measures.append(graph_measures(g.node_count, r, res.added, res.hits, res.candidate_keys,
                                           res.mean_score, sel.frequency_bins))
            for row in res.added[:sel.realism_repairs_per_graph]:
                repaired.append(repaired_adjacency(g.node_count, v, row))
                complete.append((g.node_count, g.edges))
    seconds = time.time() - start
    pooled = pool_measures(measures, sel.frequency_bins)
    return dict(setting=setting.name, method=setting.method, architecture=setting.architecture,
                attention_layers=setting.attention_layers, community_rule=setting.community_rule, k=setting.k,
                t_star=setting.t_star, guidance=setting.guidance, clip_x0=setting.clip_x0,
                seconds_per_damaged_graph=seconds / len(measures), **pooled,
                **realism_of_repairs(complete, repaired))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--stage", choices=("a", "b"), default=None)
    parser.add_argument("--time", type=int, default=0, help="measure run time on this many validation graphs")
    parser.add_argument("--counts", nargs="+", default=None, help="stage-A setting names: save per-pair counts")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    if sum([args.stage is not None, args.time > 0, args.counts is not None]) != 1:
        parser.error("give exactly one of --stage, --time or --counts")

    run_dir = Path(args.run_dir)
    config = load_config(args, run_dir)
    out_dir = run_dir / ("selection_timing" if args.time else "selection_counts" if args.counts else "selection")
    open_selection(config, out_dir)
    device = resolve_device(config.run.device)
    kept, _, split, _ = prepare_proteins(config, REPO_ROOT)
    validation = [kept[i] for i in split.validation[:config.selection.validation_graphs]]
    if args.time:
        validation = validation[:args.time]
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    encoder.eval()
    batches = build_batches(config, validation)
    print(f"[select] {len(validation)} validation graphs, {len(batches)} batches, K = "
          f"{config.selection.reconstructions}, device {device}", flush=True)

    if args.time:
        settings = timing_settings(config)
    elif args.counts:
        grid = {s.name: s for s in stage_a_settings(config)}
        unknown = [n for n in args.counts if n not in grid]
        if unknown:
            raise SystemExit(f"not stage-A settings: {unknown}")
        settings = [grid[n] for n in args.counts]
    elif args.stage == "a":
        settings = stage_a_settings(config)
    else:
        choice_a = out_dir / "choice_a.json"
        if not choice_a.exists():
            raise SystemExit("run stage a first")
        winner = json.loads(choice_a.read_text())["winner"]
        if winner is None:
            raise SystemExit("stage a has no passing diffusion setting: nothing to refine")
        settings = stage_b_settings(config, winner)

    rows = []
    if not args.time and not args.counts:
        reference = out_dir / "damaged_graph_no_repair.json"
        if not reference.exists():
            damaged = [adjacency_from_keys(pair_keys(v, g.node_count), g.node_count)
                       for b in batches for g, v in zip(b["graphs"], b["visible"])]
            complete = [adjacency_from_keys(pair_keys(g.edges, g.node_count), g.node_count)
                        for b in batches for g in b["graphs"]]
            reference.write_text(json.dumps(dict(setting="damaged_graph_no_repair", **realism(complete, damaged))))
        print(f"[select] reference {reference.read_text()}", flush=True)

    loaded: dict[str, torch.nn.Module] = {}
    for setting in settings:
        path = out_dir / f"{setting.name}.json"
        if path.exists() and not args.time:
            rows.append(json.loads(path.read_text()))
            continue
        if args.counts and setting.method != "diffusion":
            row = run_counts(setting, encoder, None, batches, config, device, out_dir / f"{setting.name}.npz")
            path.write_text(json.dumps(row), encoding="utf-8")
            rows.append(row)
            print(f"[select] counts {setting.name}: freq AUC {row['frequency_auc']:.4f}", flush=True)
            continue
        denoiser = None
        if setting.method == "diffusion":
            name = denoiser_file_name(setting.architecture, setting.attention_layers, setting.community_rule,
                                      setting.k)
            if name not in loaded:
                loaded.clear()
                model = build_denoiser(setting.architecture, config.encoder.dim, config, setting.attention_layers)
                model.load_state_dict(torch.load(run_dir / "denoisers" / f"{name}.pt", map_location=device))
                loaded[name] = model.to(device).eval()
            denoiser = loaded[name]
        if args.counts:
            row = run_counts(setting, encoder, denoiser, batches, config, device, out_dir / f"{setting.name}.npz")
            path.write_text(json.dumps(row), encoding="utf-8")
            rows.append(row)
            print(f"[select] counts {setting.name}: freq AUC {row['frequency_auc']:.4f}", flush=True)
            continue
        row = run_setting(setting, encoder, denoiser, batches, config, device)
        path.write_text(json.dumps(row), encoding="utf-8")
        rows.append(row)
        print(f"[select] {setting.name}: freq AUC {row['frequency_auc']:.3f} score AUC {row['score_auc']:.3f} "
              f"return {row['return_rate']:.3f} (random {row['random_reference']:.3f}) excess sim "
              f"{row['excess_similarity']:.2f} MMD deg {row['mmd_degree']:.4f} "
              f"{row['seconds_per_damaged_graph']:.2f} s/graph", flush=True)

    if args.counts:
        if args.zip:
            archive = shutil.make_archive(str(run_dir.parent / "proteins_selection_counts"), "zip", root_dir=out_dir)
            print(f"[select] zip {archive}", flush=True)
        return {"settings": [r["setting"] for r in rows]}

    if args.time:
        result = timing_projection(config, rows, len(split.test))
        (out_dir / "timing.json").write_text(json.dumps({"rows": rows, **result, "run_info": run_info(device)},
                                                        indent=2), encoding="utf-8")
        print(f"[select] projection {json.dumps(result)}", flush=True)
        return result

    if args.stage == "b":
        rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))
                if p.name not in ("damaged_graph_no_repair.json", "choice_a.json", "choice_b.json")]
    choice = apply_rule(rows, config.selection.excess_similarity_max)
    (out_dir / f"choice_{args.stage}.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    fields = sorted({key for row in rows for key in row if key != "frequency_bins"},
                    key=lambda k: (k != "setting", k))
    with (out_dir / f"selection_summary_{args.stage}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[select] stage {args.stage}: {choice['passing']} of {choice['diffusion_settings']} diffusion settings pass;"
          f" winner {choice['winner']['setting'] if choice['winner'] else None}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir.parent / f"proteins_selection_{args.stage}"), "zip",
                                      root_dir=out_dir)
        print(f"[select] zip {archive}", flush=True)
    return choice


# --------------------------------------------------------------------------- timing (module 6)


def timing_settings(config) -> list[RepairSetting]:
    rule, value = community_settings(config.community)[0]
    t_max = max(config.repair.t_star_candidates)
    out = [RepairSetting("no_diffusion"), RepairSetting("common_neighbours"), RepairSetting("adamic_adar"),
           RepairSetting("clamp_only", community_rule=rule, k=value),
           RepairSetting("guidance_only", "", 0, value, t_max, 0.0, True, rule)]
    for architecture in config.denoiser.architectures:
        layers = config.denoiser.attention_layers if architecture == "attention" else (0,)
        out += [RepairSetting("diffusion", architecture, l, value, t_max, 0.0, True, rule) for l in layers]
    return out


def timing_projection(config, rows: list[dict], test_graphs: int) -> dict:
    """Stage A and test-run time from the measured seconds per damaged graph (chain time taken ~ t*)."""
    per = {r["setting"]: r["seconds_per_damaged_graph"] for r in rows}
    t_max = max(config.repair.t_star_candidates)
    by_method = {}
    for r in rows:
        key = r["method"] if r["method"] != "diffusion" else f"diffusion_{r['architecture']}"
        by_method[key] = r["seconds_per_damaged_graph"]
    sel = config.selection
    graphs = sel.validation_graphs * sel.series
    total = 0.0
    for s in stage_a_settings(config):
        key = s.method if s.method != "diffusion" else f"diffusion_{s.architecture}"
        seconds = by_method[key] * (s.t_star / t_max if s.method in ("diffusion", "guidance_only") else 1.0)
        total += seconds * graphs
    slowest = max(v for k, v in by_method.items() if k.startswith("diffusion"))
    return {"seconds_per_damaged_graph": per, "stage_a_hours": total / 3600,
            "test_run_hours_at_t999_per_method": slowest * test_graphs * config.perturbation.series / 3600}


if __name__ == "__main__":
    main()
