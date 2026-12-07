"""Guidance pilot on PROTEINS validation graphs (students 2026-12-07; config [guidance_pilot]).

Usage (from the repository root):
    python scripts/proteins_guidance_pilot.py --time [--run-dir artifacts/hypstab_runs/proteins_denoisers]
        GPU laptop, FIRST. guidance_pilot.timing_graphs validation graphs x the first series, the network and its twin
        at the largest and the zero strength; the first batch of every setting is warm-up and not timed. Prints the
        seconds per damaged graph and the projected time of --run.
    python scripts/proteins_guidance_pilot.py --run [--zip]
        GPU laptop. The 103 validation graphs x guidance_pilot.series_ids x (reference + network and twin at every
        strength). Same batches and noise seeds per (series, batch) for every setting (as the confirmation run).
        Resumable: one file per (setting, series), written atomically.
    python scripts/proteins_guidance_pilot.py --analyse DIR
        CPU. Separate comparisons for every strength g (all reported): network(g) - network(0) [PRIMARY: return rate,
        next to diversity], network(g) - twin(g), network(g) - baseline (encoder + randomness, computed here).
Validation graphs only; test graphs are never read. DEVELOPMENT after the first test results were seen.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection import confirmation as cf  # noqa: E402
from hypstab.collection.diffusion import build_denoiser  # noqa: E402
from hypstab.collection.noise_start import pair_counts  # noqa: E402
from hypstab.collection.proteins import denoiser_file_name, prepare_proteins  # noqa: E402
from hypstab.collection.repair import repair_damaged_graphs  # noqa: E402
from hypstab.data.split import pair_keys  # noqa: E402
from hypstab.runinfo import resolve_device, run_info  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402
from scripts.proteins_select import DEFAULT_RUN_DIR, build_batches, load_config, open_selection, stage_a_settings  # noqa: E402,E501

METRICS = ("return_rate", "frequency_auc", "excess_similarity", "distinct")


def pilot_settings(config) -> dict:
    """reference, then network(g) and twin(g) for every strength g (names carry the strength)."""
    gp = config.guidance_pilot
    grid = {s.name: s for s in stage_a_settings(config)}
    for name in (gp.reference, gp.network, gp.twin):
        if name not in grid:
            raise SystemExit(f"guidance_pilot setting {name} is not a stage-A setting")
    net, twin = grid[gp.network], grid[gp.twin]
    if net.method != "diffusion" or twin.method != "guidance_only" or net.guidance != 0 or twin.guidance != 0 or (
            net.community_rule, net.k, net.t_star, net.clip_x0) != (twin.community_rule, twin.k, twin.t_star,
                                                                    twin.clip_x0):
        raise SystemExit("guidance_pilot: network / twin must be a guidance-0 diffusion setting and its twin")
    out = {gp.reference: grid[gp.reference]}
    for g in gp.strengths:
        out[replace(net, guidance=g).name] = replace(net, guidance=g)
    for g in gp.strengths:
        out[replace(twin, guidance=g).name] = replace(twin, guidance=g)
    return out


def names_for(config) -> tuple[list[str], list[str]]:
    gp = config.guidance_pilot
    s = pilot_settings(config)
    nets = [n for n, v in s.items() if v.method == "diffusion"]
    twins = [n for n, v in s.items() if v.method == "guidance_only"]
    assert [s[n].guidance for n in nets] == list(gp.strengths) == [s[n].guidance for n in twins]
    return nets, twins


def load_models(config, run_dir: Path, device):
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    return encoder.eval()


def load_denoiser(config, run_dir: Path, setting, device):
    if setting.method != "diffusion":
        return None
    file = denoiser_file_name(setting.architecture, setting.attention_layers, setting.community_rule, setting.k)
    denoiser = build_denoiser(setting.architecture, config.encoder.dim, config, setting.attention_layers)
    denoiser.load_state_dict(torch.load(run_dir / "denoisers" / f"{file}.pt", map_location=device))
    return denoiser.to(device).eval()


def repair_records(config, encoder, denoiser, setting, batches, device) -> list[dict]:
    K = config.selection.reconstructions
    records = []
    for batch in batches:
        results = repair_damaged_graphs(encoder, denoiser, setting, batch["graphs"], batch["visible"],
                                        batch["removed"], K, batch["seed"], config, device)
        for g, v, r, res in zip(batch["graphs"], batch["visible"], batch["removed"], results):
            keys = res.candidate_keys
            records.append(dict(graph_index=g.index, series=batch["series"], node_count=g.node_count,
                                removed_count=len(r), noise_seed=batch["seed"], candidate_key=keys,
                                count=pair_counts(res.added, keys), mean_score=res.mean_score,
                                removed=np.isin(keys, pair_keys(r, g.node_count)), added=res.added,
                                visible_key=pair_keys(v, g.node_count)))
    return records


def series_batches(config, graphs, s: int) -> list[dict]:
    out = build_batches(config, graphs, [s])
    for b in out:
        b["series"] = s
    return out


def run(args, timing: bool) -> dict:
    run_dir = Path(args.run_dir)
    config = load_config(args, run_dir)
    gp = config.guidance_pilot
    out_dir = run_dir / ("guidance_pilot_time" if timing else "guidance_pilot")
    open_selection(config, out_dir)
    (out_dir / "repairs").mkdir(exist_ok=True)
    settings = pilot_settings(config)
    device = resolve_device(config.run.device)
    kept, _, split, _ = prepare_proteins(config, REPO_ROOT)
    validation = [kept[i] for i in split.validation[:config.selection.validation_graphs]]
    infos_path = out_dir / "run_info.json"
    infos = json.loads(infos_path.read_text()) if infos_path.exists() else []
    infos.append(run_info(device))
    infos_path.write_text(json.dumps(infos, indent=2, default=str), encoding="utf-8")
    encoder = load_models(config, run_dir, device)
    if timing:
        nets, twins = names_for(config)
        chosen = [nets[0], nets[-1], twins[0], twins[-1]]
        graphs = sorted(validation, key=lambda g: (g.node_count, g.index))
        step = max(1, len(graphs) // gp.timing_graphs)
        graphs = graphs[::step][:gp.timing_graphs]           # spread over the sizes, like the full run
        seconds = {}
        for name in chosen:
            denoiser = load_denoiser(config, run_dir, settings[name], device)
            batches = series_batches(config, graphs, gp.first_series)
            repair_records(config, encoder, denoiser, settings[name], batches[:1], device)   # warm-up
            start = time.time()
            recs = repair_records(config, encoder, denoiser, settings[name], batches[1:], device)
            seconds[name] = (time.time() - start) / max(1, len(recs))
            print(f"[guidance] time {name}: {seconds[name]:.2f} s/damaged graph", flush=True)
        damaged = len(validation) * gp.series
        per_net = {g: seconds[nets[0]] if g == 0 else seconds[nets[-1]] for g in gp.strengths}
        per_twin = {g: seconds[twins[0]] if g == 0 else seconds[twins[-1]] for g in gp.strengths}
        hours = (sum(per_net.values()) + sum(per_twin.values())) * damaged / 3600
        result = {"seconds_per_damaged_graph": seconds, "damaged_graphs_per_setting": damaged,
                  "projected_run_hours": hours, "note": "positive strengths timed at the largest one"}
        (out_dir / "time_estimate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[guidance] estimate {json.dumps(result)}", flush=True)
        return result
    print(f"[guidance] {len(validation)} validation graphs, series {gp.series_ids}, {len(settings)} settings, "
          f"K = {config.selection.reconstructions}, device {device}", flush=True)
    for name, setting in settings.items():
        denoiser = load_denoiser(config, run_dir, setting, device)
        for s in gp.series_ids:
            path = out_dir / "repairs" / f"{name}__series{s}.npz"
            if path.exists():
                continue
            start = time.time()
            records = repair_records(config, encoder, denoiser, setting, series_batches(config, validation, s),
                                     device)
            tmp = path.with_name(path.stem + ".tmp.npz")
            cf.save_repairs(tmp, config.selection.reconstructions, records)
            tmp.replace(path)
            rate = np.mean([r["count"][r["removed"]].sum() / (config.selection.reconstructions * r["removed_count"])
                            for r in records])
            print(f"[guidance] {name} series {s}: {len(records)} damaged graphs, return rate {rate:.3f}, "
                  f"{(time.time() - start) / len(records):.2f} s/damaged graph", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir.parent / "proteins_guidance_pilot"), "zip", root_dir=out_dir)
        print(f"[guidance] zip {archive}", flush=True)
    return {"out_dir": str(out_dir)}


# --------------------------------------------------------------------------- analysis (CPU)


def analyse(directory: Path) -> dict:
    from hypstab.collection import diverse_baseline as db
    from scripts.proteins_confirm import load_saved_config

    config, filled = load_saved_config(directory)
    gp, conf = config.guidance_pilot, config.confirmation
    settings = pilot_settings(config)
    nets, twins = names_for(config)
    data = {}
    for name in settings:
        paths = [directory / "repairs" / f"{name}__series{s}.npz" for s in gp.series_ids]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing files (run not finished?): {missing}")
        data[name] = cf.load_repairs(paths)
    data = cf.align(data)                                   # same damaged graphs, candidates, noise seeds
    ref = data[gp.reference]
    data["baseline"] = db.make_baseline(ref, gp.baseline_temperature, gp.baseline_seed)
    graphs = np.unique(ref.graph_index)
    node_of_graph = np.array([ref.node_count[ref.graph_index == g][0] for g in graphs])
    group, names, group_info = cf.size_groups(node_of_graph)
    measures = {name: db.damaged_measures(d) for name, d in data.items()}
    per_graph = {f"{m}:{name}": db.graph_means(ref, measures[name][m], graphs) for name in data for m in METRICS}
    within = cf.within_graph_auc(ref, ref.mean_score, {name: d.count.astype(float) for name, d in data.items()},
                                 conf.strata)
    multiplicities = cf.bootstrap_multiplicities(len(graphs), conf.bootstrap, conf.bootstrap_seed)

    def contrast(a: str, b: str) -> dict:
        plain = cf.within_statistics({"per_graph": per_graph}, multiplicities,
                                     {m: (f"{m}:{a}", f"{m}:{b}") for m in METRICS}, conf.confidence)
        strat = cf.within_statistics({"per_graph": within["per_graph"]}, multiplicities,
                                     {"stratified_auc": (a, b)}, conf.confidence)
        return {"a": a, "b": b, **plain["contrasts"], **strat["contrasts"]}

    by_strength = {}
    for g, net, twin in zip(gp.strengths, nets, twins):
        row = {"vs_twin": contrast(net, twin), "vs_baseline": contrast(net, "baseline")}
        if g > 0:
            row["vs_unguided_PRIMARY"] = contrast(net, nets[0])
        ex = float(per_graph[f"excess_similarity:{net}"].mean())
        row["excess_similarity"] = ex
        row["meets_diversity_threshold"] = ex <= config.selection.excess_similarity_max
        by_strength[f"{g:g}"] = row
    realism = {name: cf.setting_measures(d, config.selection.realism_repairs_per_graph) for name, d in data.items()}
    groups = {}
    for i, gname in enumerate(["all", *names]):
        mask = np.ones(len(graphs), bool) if i == 0 else group == i - 1
        groups[gname] = {name: {m: float(per_graph[f"{m}:{name}"][mask].mean()) for m in METRICS} for name in data}
    summary = {"filled_from_current_config": filled, "size_groups": group_info,
               "commits": sorted({(i.get("git") or {}).get("commit") for i in
                                  json.loads((directory / "run_info.json").read_text())}),
               "note": "DEVELOPMENT on validation graphs after the first test results were seen; all strengths "
                       "reported; the best strength is not proof",
               "by_strength": by_strength, "realism_first_repair": realism, "groups": groups}
    (directory / "guidance_pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = report(summary)
    (directory / "guidance_pilot_report.txt").write_text(text, encoding="utf-8")
    print(text)
    return summary


def report(s: dict) -> str:
    lines = ["GUIDANCE PILOT (validation; development after the first test results). a - b, 95% interval over graphs",
             f"commits {s['commits']}; config filled from current file: {s['filled_from_current_config']}"]
    for g, row in s["by_strength"].items():
        lines += ["", f"== guidance {g}: mean excess similarity {row['excess_similarity']:.3f} "
                      f"(meets threshold: {row['meets_diversity_threshold']})"]
        for label in ("vs_unguided_PRIMARY", "vs_twin", "vs_baseline"):
            if label not in row:
                continue
            c = row[label]
            lines.append(f"  {label} ({c['a']} - {c['b']})")
            for m in (*METRICS, "stratified_auc"):
                v = c[m]
                lines.append(f"    {m}: {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
    lines += ["", "== means by size group"]
    for gname, vals in s["groups"].items():
        for name, m in vals.items():
            lines.append(f"  [{gname}] {name}: " + ", ".join(f"{k} {x:.3f}" for k, x in m.items()))
    lines += ["", "== MMD (first repair of every damaged graph)"]
    for name, m in s["realism_first_repair"].items():
        lines.append(f"  {name}: " + ", ".join(f"{k} {x:.4f}" for k, x in m.items() if k.startswith("mmd")))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--time", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyse", default=None)
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    if args.analyse:
        return analyse(Path(args.analyse))
    return run(args, timing=args.time)


if __name__ == "__main__":
    main()
