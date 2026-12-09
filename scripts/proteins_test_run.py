"""The first PROTEINS TEST run (Decision 16 item 7; config [test_run], fixed 2026-12-03 before any test graph is read).

Usage (from the repository root):
    python scripts/proteins_test_run.py --smoke [--run-dir artifacts/hypstab_runs/proteins_denoisers]
        GPU laptop, FIRST. test_run.smoke_graphs VALIDATION graphs x smoke_series series, every method and level, the
        real models and K: checks the pipeline, measures run time and file sizes, writes the projected size of the full
        run (<run dir>/test_run_smoke/size_estimate.json). Never reads a test graph.
    python scripts/proteins_test_run.py --run [--zip]
        GPU laptop. The 104 TEST graphs x test_run.series series x every level x every GPU method. Resumable: one file per
        (method, level, block of series_per_file series), written atomically; re-run the same command after a stop.
        Refuses to start without the smoke estimate or with too little free disk (test_run.disk_safety_factor).
        Keep the computer from SLEEPING (Windows power settings): a sleeping computer does not run.
    python scripts/proteins_test_run.py --analyse DIR
        CPU. DIR = <run dir>/test_run or <run dir>/test_run_targeted_weighted (or the unzipped zip). Adds the encoder + randomness baseline and uniformly
        random repairs from the reference's saved scores; writes test_run_summary.json, test_run_report.txt and
        edge_pe.csv. Definitions: hypstab/collection/test_run.py.

The attack is test_run.attack (first run: random; second run: targeted_weighted, own damage stream, folders
test_run_smoke_targeted_weighted / test_run_targeted_weighted). The repair noise seeds do not depend on the attack, so
the two runs are paired too (same seed per (series, batch); only the removed edges differ).

Every method gets the SAME damaged graphs: nested cumulative levels per (graph, series) and the same noise seed per
(series, batch) for every method and level (paired; the damaged graphs differ between levels, the seed does not).
"""

from __future__ import annotations

import argparse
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
from hypstab.collection.repair import (  # noqa: E402
    damage_series_for_graph,
    repair_damaged_graphs,
    repair_noise_seed,
    split_damage,
)
from hypstab.data.split import pair_keys  # noqa: E402
from hypstab.runinfo import resolve_device, run_info  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402
from scripts.proteins_select import DEFAULT_RUN_DIR, load_config, open_selection, stage_a_settings  # noqa: E402

TEST_MARKER = 2 * 10**6          # separates the test run's noise seeds from the selection / confirmation seeds


def output_names(attack: str) -> tuple[str, str]:
    """(smoke folder, run folder) inside the run dir. "random" keeps the first run's names (test_run_smoke /
    test_run); another attack gets its own folders, so its files, config and size estimate never mix with them."""
    suffix = "" if attack == "random" else f"_{attack}"
    return f"test_run_smoke{suffix}", f"test_run{suffix}"


def level_tag(fraction: float) -> str:
    return f"L{int(round(fraction * 100)):02d}"


def repair_file(out_dir: Path, setting: str, fraction: float, first: int, last: int) -> Path:
    return out_dir / "repairs" / f"{setting}__{level_tag(fraction)}__s{first:03d}-{last:03d}.npz"


def series_blocks(series_ids: list[int], size: int) -> list[list[int]]:
    return [series_ids[i:i + size] for i in range(0, len(series_ids), size)]


def resolve_test_settings(config) -> dict:
    grid = {s.name: s for s in stage_a_settings(config)}
    tr = config.test_run
    unknown = [n for n in tr.settings if n not in grid]
    if unknown:
        raise SystemExit(f"test_run settings that are not stage-A settings: {unknown}")
    out = {n: grid[n] for n in tr.settings}
    if out[tr.reference].method in ("diffusion", "guidance_only"):
        raise SystemExit("test_run.reference must be a deterministic predictor")
    for net, twin in zip(tr.networks, tr.noise_twins):
        a, b = out[net], out[twin]
        if a.method != "diffusion" or b.method != "guidance_only" or (
                a.community_rule, a.k, a.t_star, a.guidance, a.clip_x0) != (
                b.community_rule, b.k, b.t_star, b.guidance, b.clip_x0):
            raise SystemExit(f"{twin} is not the matching noise-only twin of {net}")
    return out


def level_batches(config, graphs, series_ids: list[int], level: int) -> list[dict]:
    """Damaged graphs of ``level`` for the given series, sorted by size, in batches (same for every method)."""
    tr, per_batch = config.test_run, config.selection.graphs_per_batch
    drawn = max(series_ids) + 1
    order = sorted(range(len(graphs)), key=lambda i: (graphs[i].node_count, graphs[i].index))
    damage = {g.index: damage_series_for_graph(g, tr.damage_fractions, (tr.attack,), drawn,
                                               config.perturbation.seed)[tr.attack] for g in graphs}
    batches = []
    for s in series_ids:
        for b, start in enumerate(range(0, len(order), per_batch)):
            members = [graphs[i] for i in order[start:start + per_batch]]
            visible, removed = [], []
            for g in members:
                series = damage[g.index][s]
                if series.series_index != s:
                    raise AssertionError("damage series id mismatch")
                v, r = split_damage(g, series, level)
                visible.append(v)
                removed.append(r)
            batches.append({"series": s, "graphs": members, "visible": visible, "removed": removed,
                            "seed": repair_noise_seed(tr.seed, TEST_MARKER, s, b)})
    return batches


def check_disk(run_dir: Path, out_dir: Path, factor: float, skip: bool, smoke_name: str = "test_run_smoke") -> dict:
    estimate_path = run_dir / smoke_name / "size_estimate.json"
    free = shutil.disk_usage(out_dir).free
    if not estimate_path.exists():
        if skip:
            return {"free_bytes": free, "checked": False}
        raise SystemExit("run --smoke first: it measures the file sizes (size_estimate.json); "
                         "or pass --skip-disk-check")
    projected = json.loads(estimate_path.read_text())["projected_full_run_bytes"]
    done = sum(p.stat().st_size for p in (out_dir / "repairs").glob("*.npz"))
    needed = max(0.0, projected * factor - done)
    if free < needed and not skip:
        raise SystemExit(f"not enough free disk: {free / 1e9:.2f} GB free, {needed / 1e9:.2f} GB needed "
                         f"(projected {projected / 1e9:.2f} GB x {factor})")
    return {"free_bytes": free, "projected_bytes": projected, "needed_bytes": needed, "checked": True}


def run(args, smoke: bool) -> dict:
    run_dir = Path(args.run_dir)
    config = load_config(args, run_dir)
    tr = config.test_run
    smoke_name, run_name = output_names(tr.attack)
    out_dir = run_dir / (smoke_name if smoke else run_name)
    open_selection(config, out_dir)       # saves config.toml; a different config in the same folder is refused
    (out_dir / "repairs").mkdir(exist_ok=True)
    settings = resolve_test_settings(config)
    kept, _, split, _ = prepare_proteins(config, REPO_ROOT)
    if smoke:
        graphs = [kept[i] for i in split.validation[:tr.smoke_graphs]]
        series_ids = list(range(tr.smoke_series))
    else:
        graphs = [kept[i] for i in split.test]
        series_ids = list(range(tr.series))
    disk = None if smoke else check_disk(run_dir, out_dir, tr.disk_safety_factor, args.skip_disk_check, smoke_name)
    (out_dir / "graphs.json").write_text(json.dumps(
        [{"index": g.index, "node_count": g.node_count, "edges": len(g.edges), "graph_class": g.graph_label}
         for g in graphs], indent=1), encoding="utf-8")
    device = resolve_device(config.run.device)
    info_path = out_dir / "run_info.json"
    infos = json.loads(info_path.read_text()) if info_path.exists() else []
    infos.append({**run_info(device), "disk": disk, "role": "smoke (validation graphs)" if smoke else "test"})
    info_path.write_text(json.dumps(infos, indent=2, default=str), encoding="utf-8")
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    encoder.eval()
    K = config.selection.reconstructions
    print(f"[test] {'SMOKE on validation' if smoke else 'TEST'}: {len(graphs)} graphs, series {len(series_ids)}, "
          f"attack {tr.attack}, levels {tr.damage_fractions}, K = {K}, device {device}", flush=True)
    timing = {}
    for name, setting in settings.items():
        denoiser = None
        if setting.method == "diffusion":
            file = denoiser_file_name(setting.architecture, setting.attention_layers, setting.community_rule,
                                      setting.k)
            denoiser = build_denoiser(setting.architecture, config.encoder.dim, config, setting.attention_layers)
            denoiser.load_state_dict(torch.load(run_dir / "denoisers" / f"{file}.pt", map_location=device))
            denoiser = denoiser.to(device).eval()
        for level, fraction in enumerate(tr.damage_fractions):
            for block in series_blocks(series_ids, tr.series_per_file):
                path = repair_file(out_dir, name, fraction, block[0], block[-1])
                if path.exists():
                    continue
                start, records = time.time(), []
                for batch in level_batches(config, graphs, block, level):
                    results = repair_damaged_graphs(encoder, denoiser, setting, batch["graphs"], batch["visible"],
                                                    batch["removed"], K, batch["seed"], config, device)
                    for g, v, r, res in zip(batch["graphs"], batch["visible"], batch["removed"], results):
                        keys = res.candidate_keys
                        records.append(dict(graph_index=g.index, series=batch["series"], node_count=g.node_count,
                                            removed_count=len(r), noise_seed=batch["seed"], candidate_key=keys,
                                            count=pair_counts(res.added, keys), mean_score=res.mean_score,
                                            removed=np.isin(keys, pair_keys(r, g.node_count)), added=res.added,
                                            visible_key=pair_keys(v, g.node_count)))
                tmp = path.with_name(path.stem + ".tmp.npz")
                cf.save_repairs(tmp, K, records)
                tmp.replace(path)
                seconds = time.time() - start
                timing.setdefault(name, []).append(seconds / len(records))
                rate = np.mean([rec["count"][rec["removed"]].sum() / (K * rec["removed_count"]) for rec in records])
                print(f"[test] {tr.attack} {name} {level_tag(fraction)} series {block[0]}-{block[-1]}: {len(records)} damaged "
                      f"graphs, return rate {rate:.3f}, {seconds / len(records):.2f} s/damaged graph", flush=True)
    result = {"out_dir": str(out_dir)}
    if smoke:
        result.update(size_estimate(config, out_dir, len(split.test), timing))
        (out_dir / "size_estimate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[test] smoke estimate: {json.dumps(result)}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir.parent / out_dir.name), "zip", root_dir=out_dir)
        print(f"[test] zip {archive}", flush=True)
    return result


def size_estimate(config, out_dir: Path, test_graphs: int, timing: dict) -> dict:
    """Bytes and seconds per damaged graph per method (measured in the smoke run) x the full run."""
    tr = config.test_run
    files = list((out_dir / "repairs").glob("*.npz"))
    damaged_smoke = tr.smoke_graphs * tr.smoke_series * len(tr.damage_fractions) * len(tr.settings)
    per_damaged = sum(p.stat().st_size for p in files) / damaged_smoke
    damaged_full = test_graphs * tr.series * len(tr.damage_fractions)
    seconds = {name: float(np.mean(v)) for name, v in timing.items()}
    return {"bytes_per_damaged_graph": per_damaged, "test_graphs": test_graphs,
            "projected_full_run_bytes": per_damaged * damaged_full * len(tr.settings),
            "seconds_per_damaged_graph": seconds,
            "projected_full_run_hours": sum(seconds.values()) * damaged_full / 3600 if seconds else None,
            "note": "smoke graphs are validation graphs of the first positions; their sizes differ from the test "
                    "graphs, so the projection is rough"}


# --------------------------------------------------------------------------- analysis (CPU)

METRICS = ("return_rate", "frequency_auc", "excess_similarity", "distinct")


def pre_set_contrasts(tr) -> list[tuple[str, str, str]]:
    """(label, a, b): a - b. Fixed with the config; the first four are the PRIMARY comparisons."""
    out = [("primary_vs_noise_twin", tr.primary, tr.noise_twins[0]), ("primary_vs_baseline", tr.primary, "baseline"),
           ("primary_vs_clamp", tr.primary, tr.reference), ("primary_vs_random", tr.primary, "random")]
    for c, twin in zip(tr.consistency, tr.noise_twins[1:]):
        out += [(f"consistency_vs_noise_twin:{c}", c, twin), (f"consistency_vs_baseline:{c}", c, "baseline")]
    return out


def analyse(directory: Path) -> dict:
    import csv

    from hypstab.collection import diverse_baseline as db
    from hypstab.collection import test_run as trh
    from scripts.proteins_confirm import load_saved_config
    from scripts.proteins_diverse_baseline import duplicates_summary

    config, filled = load_saved_config(directory)
    tr, conf = config.test_run, config.confirmation
    graphs_info = json.loads((directory / "graphs.json").read_text())
    graph_class = {g["index"]: g["graph_class"] for g in graphs_info}
    infos = json.loads((directory / "run_info.json").read_text())
    commits = sorted({(i.get("git", {}) or {}).get("commit") for i in infos})
    series_count = None if "smoke" in directory.name else tr.series
    levels, summary_levels, edge_rows = {}, {}, []
    for fraction in tr.damage_fractions:
        tag = level_tag(fraction)
        data = trh.load_level(directory, tr.settings, tag, series_count)
        ref = data[tr.reference]
        data["baseline"] = db.make_baseline(ref, tr.baseline_temperature, tr.baseline_seed)
        data["random"] = db.make_baseline(ref, 1.0, tr.random_seed, uniform=True)
        levels[tag] = ref
        graphs = np.unique(ref.graph_index)
        node_of_graph = np.array([ref.node_count[ref.graph_index == g][0] for g in graphs])
        group, names, group_info = cf.size_groups(node_of_graph)
        classes = np.array([graph_class[int(g)] for g in graphs])
        measures = {name: db.damaged_measures(d) for name, d in data.items()}
        per_graph = {f"{m}:{name}": db.graph_means(ref, measures[name][m], graphs)
                     for name in data for m in METRICS}
        within = cf.within_graph_auc(ref, ref.mean_score, {**{name: d.count.astype(float) for name, d in data.items()},
                                                           "reference_score": ref.mean_score}, conf.strata)
        multiplicities = cf.bootstrap_multiplicities(len(graphs), conf.bootstrap, conf.bootstrap_seed)
        contrasts = {}
        for label, a, b in pre_set_contrasts(tr):
            plain = cf.within_statistics({"per_graph": per_graph}, multiplicities,
                                         {m: (f"{m}:{a}", f"{m}:{b}") for m in METRICS}, conf.confidence)
            strat = cf.within_statistics({"per_graph": within["per_graph"]}, multiplicities,
                                         {"stratified_auc": (a, b)}, conf.confidence)
            contrasts[label] = {"a": a, "b": b, **plain["contrasts"], **strat["contrasts"]}
        q1 = cf.within_statistics({"per_graph": within["per_graph"]}, multiplicities,
                                  {"primary_count_vs_reference_score": (tr.primary, "reference_score")},
                                  conf.confidence)["contrasts"]
        first = [d for d in range(len(ref)) if ref.series[d] < tr.realism_series]
        realism = {name: cf.setting_measures(cf._subset(d, first), config.selection.realism_repairs_per_graph)
                   for name, d in data.items()}
        groups = {}
        for i, gname in enumerate(["all", *names, *[f"class {c}" for c in sorted(set(classes.tolist()))]]):
            if i == 0:
                mask = np.ones(len(graphs), bool)
            elif i <= len(names):
                mask = group == i - 1
            else:
                mask = classes == int(gname.split()[-1])
            groups[gname] = {"graphs": int(mask.sum()), **{
                name: {m: float(per_graph[f"{m}:{name}"][mask].mean()) for m in METRICS} for name in data}}
        usable = within["usable_damaged"]
        summary_levels[tag] = {
            "graphs": len(graphs), "damaged_graphs": len(ref), "size_groups": group_info,
            "contrasts": contrasts, "primary_count_vs_reference_score": q1,
            "stratified_auc": {name: float(np.nanmean(v)) for name, v in within["per_graph"].items()},
            "stratified_coverage": {"usable_damaged_graphs": int(usable.sum()),
                                    "excluded_damaged_graphs": int((~usable).sum()),
                                    "lost_removed_edges": int(within["lost_removed"].sum())},
            "realism_first_series": realism, "groups": groups,
            "calibration": {name: db.calibration_table(d, config.diverse_baseline.calibration_bins)
                            for name, d in data.items()},
            "duplicates": {name: duplicates_summary(measures[name], d, graphs, group, names)
                           for name, d in data.items()},
        }
        pe_summary = {}
        for name, d in data.items():
            rows = trh.edge_pe(d)
            for r in rows:
                r.update(method=name, level=tag, graph_class=graph_class[r["graph_index"]])
            edge_rows += rows
            pe = np.array([r["p_e"] for r in rows])
            ref_pe = np.array([r["random_reference"] for r in rows])
            pe_summary[name] = {"edges": len(rows), "p_e": trh.edge_quantiles(pe),
                                "p_e_minus_random": trh.edge_quantiles(pe - ref_pe),
                                "histogram_0.05": np.histogram(pe, bins=np.linspace(0, 1, 21))[0].tolist()}
        summary_levels[tag]["edge_pe"] = pe_summary
    nested = trh.check_nested([levels[level_tag(f)] for f in tr.damage_fractions])
    with (directory / "edge_pe.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "level", "graph_index", "graph_class", "edge_key", "n_e",
                                                    "p_e", "random_reference"])
        writer.writeheader()
        writer.writerows(edge_rows)
    summary = {"commits": commits, "dirty": sorted({bool((i.get("git", {}) or {}).get("dirty")) for i in infos}),
               "filled_from_current_config": filled, "nested_pairs_checked": nested,
               "attack": tr.attack,
               "settings": {"reference": tr.reference, "primary": tr.primary, "consistency": list(tr.consistency),
                            "noise_twins": list(tr.noise_twins), "baseline_temperature": tr.baseline_temperature},
               "levels": summary_levels}
    (directory / "test_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = test_report(summary)
    (directory / "test_run_report.txt").write_text(text, encoding="utf-8")
    print(text)
    return summary


def test_report(s: dict) -> str:
    lines = ["PROTEINS TEST RUN (settings fixed 2026-12-03 before the test graphs were read)",
             f"commits {s['commits']} dirty {s['dirty']}; nested (graph, series) pairs checked "
             f"{s['nested_pairs_checked']}; config filled from current file: {s['filled_from_current_config']}",
             f"attack {s['attack']}", f"settings {json.dumps(s['settings'])}", "", "a - b with 95% interval over GRAPHS (positive = a higher)"]
    for tag, lv in s["levels"].items():
        lines += ["", f"== {tag}: {lv['graphs']} graphs, {lv['damaged_graphs']} damaged graphs; stratified coverage "
                      f"{json.dumps(lv['stratified_coverage'])}"]
        for label, c in lv["contrasts"].items():
            lines.append(f"  {label} ({c['a']} - {c['b']})")
            for m in (*METRICS, "stratified_auc"):
                v = c[m]
                lines.append(f"    {m}: {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
        v = lv["primary_count_vs_reference_score"]["primary_count_vs_reference_score"]
        lines.append(f"  primary count vs reference score (stratified): {v['estimate']:+.4f} "
                     f"[{v['low']:+.4f}, {v['high']:+.4f}]")
        lines.append("  means (all graphs): " + "; ".join(
            f"{name}: " + ", ".join(f"{m} {x:.3f}" for m, x in vals.items())
            for name, vals in lv["groups"]["all"].items() if name != "graphs"))
        for name, r in lv["realism_first_series"].items():
            lines.append(f"  MMD {name}: " + ", ".join(f"{k} {x:.4f}" for k, x in r.items() if k.startswith("mmd")))
        for name, pe in lv["edge_pe"].items():
            lines.append(f"  p_e {name}: edges {pe['edges']}, quantiles {json.dumps(pe['p_e'])}, minus random "
                         f"median {pe['p_e_minus_random']['q50']:+.3f}")
        for name, rows in lv["calibration"].items():
            lines.append(f"  calibration {name}: " + "; ".join(
                f"{r['bin']}: {r['pairs']}" + ("" if not r["pairs"] else
                                               f", {r['mean_count_share']:.2f} -> {r['share_original']:.2f}")
                for r in rows))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--analyse", default=None, help="test-run folder to analyse (CPU)")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--skip-disk-check", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    if args.analyse:
        return analyse(Path(args.analyse))
    return run(args, smoke=args.smoke)


if __name__ == "__main__":
    main()
