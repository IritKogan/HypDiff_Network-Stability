"""Confirmation of the PROTEINS uncertainty check (students 2026-12-03; config [confirmation]).

Usage (from the repository root):
    python scripts/proteins_confirm.py --run [--zip] [--run-dir artifacts/hypstab_runs/proteins_denoisers]
        GPU laptop. Repairs the validation graphs under the NEW damage series confirmation.series_ids with every
        setting in confirmation.settings (same batches / noise seeds for every setting = paired). Resumable: one file
        per (setting, series) in <run dir>/confirmation/repairs/. Saves every repair's added edges, the per-pair
        counts, the setting's mean score, the removed flags and the visible edges.
    python scripts/proteins_confirm.py --analyse DIR
        CPU. DIR = the confirmation folder (or the unzipped zip). Uses the config SAVED in DIR (the run's own).
        Writes DIR/confirmation_summary.json and DIR/confirmation_report.txt.

Validation graphs only (test graphs are never read). The analysis definitions are in
hypstab/collection/confirmation.py; the decision rule is fixed in the config comment of [confirmation].
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tomllib

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection import confirmation as cf  # noqa: E402
from hypstab.collection.diffusion import build_denoiser  # noqa: E402
from hypstab.collection.noise_start import pair_counts  # noqa: E402
from hypstab.collection.proteins import denoiser_file_name, prepare_proteins, proteins_config_from_dict  # noqa: E402
from hypstab.collection.repair import damage_series_for_graph, repair_damaged_graphs, split_damage  # noqa: E402
from hypstab.data.split import pair_keys  # noqa: E402
from hypstab.runinfo import resolve_device, run_info  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402
from scripts.proteins_select import DEFAULT_RUN_DIR, build_batches, load_config, open_selection, stage_a_settings  # noqa: E402,E501


def settings_by_name(config) -> dict:
    grid = {s.name: s for s in stage_a_settings(config)}
    unknown = [n for n in config.confirmation.settings if n not in grid]
    if unknown:
        raise SystemExit(f"confirmation settings that are not stage-A settings: {unknown}")
    out = {n: grid[n] for n in config.confirmation.settings}
    if out[config.confirmation.reference].method in ("diffusion", "guidance_only"):
        raise SystemExit("confirmation.reference must be a deterministic predictor")
    for net, twin in zip(config.confirmation.networks, config.confirmation.noise_twins):
        a, b = out[net], out[twin]
        if a.method != "diffusion" or b.method != "guidance_only":
            raise SystemExit(f"{net} / {twin}: need a diffusion setting and its guidance_only twin")
        if (a.community_rule, a.k, a.t_star, a.guidance, a.clip_x0) != (b.community_rule, b.k, b.t_star, b.guidance,
                                                                         b.clip_x0):
            raise SystemExit(f"{twin} is not the matching noise-only twin of {net}")
    return out


def damage_duplicates(config, graphs) -> dict:
    """Removed edge sets of series 0 .. last id per graph: report identical sets (not forbidden)."""
    sel, ids = config.selection, config.confirmation.series_ids
    drawn = max(ids) + 1
    sets = {}
    for g in graphs:
        series = damage_series_for_graph(g, (sel.damage_fraction,), ("random",), drawn, config.perturbation.seed)
        sets[g.index] = {s.series_index: np.sort(pair_keys(split_damage(g, s, 0)[1], g.node_count))
                         for s in series["random"]}
    return {"all_series": cf.duplicate_damage(sets),
            "new_series_only": cf.duplicate_damage({g: {s: v for s, v in d.items() if s in ids}
                                                    for g, d in sets.items()})}


def run(args) -> None:
    run_dir = Path(args.run_dir)
    config = load_config(args, run_dir)
    out_dir = run_dir / "confirmation"
    open_selection(config, out_dir)
    (out_dir / "repairs").mkdir(exist_ok=True)
    settings = settings_by_name(config)
    device = resolve_device(config.run.device)
    kept, _, split, _ = prepare_proteins(config, REPO_ROOT)
    validation = [kept[i] for i in split.validation[:config.selection.validation_graphs]]
    (out_dir / "damage_duplicates.json").write_text(json.dumps(damage_duplicates(config, validation), indent=2))
    (out_dir / "run_info.json").write_text(json.dumps(run_info(device), indent=2, default=str))
    state = torch.load(run_dir / "encoder.pt", map_location=device)
    encoder = build_autoencoder(state["encoder.layers.0.linear.weight"].shape[1], config).to(device)
    encoder.load_state_dict(state)
    encoder.eval()
    K = config.selection.reconstructions
    print(f"[confirm] {len(validation)} validation graphs, series {config.confirmation.series_ids}, K = {K}, "
          f"device {device}", flush=True)
    for name, setting in settings.items():
        denoiser = None
        if setting.method == "diffusion":
            file = denoiser_file_name(setting.architecture, setting.attention_layers, setting.community_rule,
                                      setting.k)
            denoiser = build_denoiser(setting.architecture, config.encoder.dim, config, setting.attention_layers)
            denoiser.load_state_dict(torch.load(run_dir / "denoisers" / f"{file}.pt", map_location=device))
            denoiser = denoiser.to(device).eval()
        for s in config.confirmation.series_ids:
            path = out_dir / "repairs" / f"{name}__series{s}.npz"
            if path.exists():
                continue
            records = []
            for batch in build_batches(config, validation, [s]):
                results = repair_damaged_graphs(encoder, denoiser, setting, batch["graphs"], batch["visible"],
                                                batch["removed"], K, batch["seed"], config, device)
                for g, v, r, res in zip(batch["graphs"], batch["visible"], batch["removed"], results):
                    keys = res.candidate_keys
                    records.append(dict(graph_index=g.index, series=s, node_count=g.node_count,
                                        removed_count=len(r), noise_seed=batch["seed"], candidate_key=keys,
                                        count=pair_counts(res.added, keys), mean_score=res.mean_score,
                                        removed=np.isin(keys, pair_keys(r, g.node_count)), added=res.added,
                                        visible_key=pair_keys(v, g.node_count)))
            tmp = path.with_suffix(".tmp.npz")
            cf.save_repairs(tmp, K, records)
            tmp.replace(path)
            rate = np.mean([rec["count"][rec["removed"]].sum() / (K * rec["removed_count"]) for rec in records])
            print(f"[confirm] {name} series {s}: {len(records)} damaged graphs, return rate {rate:.3f}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir.parent / "proteins_confirmation"), "zip", root_dir=out_dir)
        print(f"[confirm] zip {archive}", flush=True)


# --------------------------------------------------------------------------- analysis (CPU)


LATER_SECTIONS = ("diverse_baseline", "test_run", "guidance_pilot")   # sections added to the config after a run was saved


def load_saved_config(directory: Path, current: str | Path | None = None):
    """The config SAVED with a run; sections added to the project later (LATER_SECTIONS) are taken from the current
    config file and listed in the second return value. Everything the run used comes from the saved file."""
    with (directory / "config.toml").open("rb") as handle:
        raw = tomllib.load(handle)
    with Path(current or REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml").open("rb") as handle:
        now = tomllib.load(handle)
    filled = [s for s in LATER_SECTIONS if s not in raw]
    for section in filled:
        raw[section] = now[section]
    for (section, key), value in LATER_KEYS.items():
        if section not in filled and key not in raw[section]:
            raw[section][key] = value
            filled.append(f"{section}.{key}")
    return proteins_config_from_dict(raw), filled


# keys added to an existing section later, with the value the code used before the key existed (not the current one)
LATER_KEYS = {("test_run", "attack"): "random"}      # 1d588f7 .. 005051d: level_batches hard-coded "random"


def analyse(directory: Path) -> dict:
    config, _ = load_saved_config(directory)
    conf = config.confirmation
    settings_by_name(config)
    data = {}
    for name in conf.settings:
        paths = [directory / "repairs" / f"{name}__series{s}.npz" for s in conf.series_ids]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing files (run not finished?): {missing}")
        data[name] = cf.load_repairs(paths)
    data = cf.align(data)
    ref = data[conf.reference]
    noisy = [*conf.networks, *conf.noise_twins]
    scores = {"reference_score": ref.mean_score, **{f"count:{n}": data[n].count.astype(np.float64) for n in noisy}}
    contrasts = {f"q1:{n}": (f"count:{n}", "reference_score") for n in noisy}
    contrasts.update({f"q2:{net}": (f"count:{net}", f"count:{twin}")
                      for net, twin in zip(conf.networks, conf.noise_twins)})

    graphs = np.unique(ref.graph_index)
    node_of_graph = np.array([ref.node_count[ref.graph_index == g][0] for g in graphs])
    group, group_names, group_info = cf.size_groups(node_of_graph)
    group_of_damaged = group[np.searchsorted(graphs, ref.graph_index)]
    multiplicities = cf.bootstrap_multiplicities(len(graphs), conf.bootstrap, conf.bootstrap_seed)
    removed_per_damaged = ref.removed_count

    def lost_by_group(lost):
        return {name: {"lost_removed": int(lost[group_of_damaged == i].sum()),
                       "removed": int(removed_per_damaged[group_of_damaged == i].sum())}
                for i, name in enumerate(group_names)}

    results = {}
    series_count = len(conf.series_ids)
    for n_strata, role in ((conf.strata, "main"), (conf.sensitivity_strata, "sensitivity")):
        within = cf.within_graph_auc(ref, ref.mean_score, scores, n_strata)
        pooled = cf.pooled_matrices(ref, ref.mean_score, scores, n_strata)
        usable = within["usable_damaged"]
        usable_per_graph = np.array([int(usable[ref.graph_index == g].sum()) for g in graphs])
        all_usable = usable_per_graph == series_count
        coverage = {
            "damaged_graphs": len(ref), "usable_damaged_graphs": int(usable.sum()),
            "excluded_damaged_graphs": int((~usable).sum()),
            "graphs": len(graphs), "graphs_included": int((usable_per_graph > 0).sum()),
            "graphs_by_usable_damaged": {str(k): int(np.sum(usable_per_graph == k)) for k in range(series_count + 1)},
            "by_size": {name: {"graphs": int(np.sum(group == i)),
                               "damaged_graphs": int(np.sum(group_of_damaged == i)),
                               "usable_damaged_graphs": int(usable[group_of_damaged == i].sum()),
                               "graphs_with_all_usable": int(np.sum(all_usable & (group == i))),
                               **lost_by_group(within["lost_removed"])[name]}
                        for i, name in enumerate(group_names)},
        }
        results[f"strata_{n_strata}"] = {
            "role": role,
            "within": {**cf.within_statistics(within, multiplicities, contrasts, conf.confidence),
                       "coverage": coverage},
            # reported only: the same within-graph analysis on graphs whose damaged graphs were ALL usable
            "within_all_usable": cf.within_statistics(within, multiplicities, contrasts, conf.confidence,
                                                      graph_mask=all_usable),
            "within_by_size": {name: cf.within_statistics(within, multiplicities, contrasts, conf.confidence,
                                                          graph_mask=group == i)
                               for i, name in enumerate(group_names)},
            "pooled": {**cf.pooled_statistics(pooled, multiplicities, contrasts, conf.confidence),
                       "coverage": {"by_size": lost_by_group(pooled["lost_removed"])}},
        }

    measures = {name: cf.setting_measures(d, config.selection.realism_repairs_per_graph) for name, d in data.items()}
    main = results[f"strata_{conf.strata}"]
    primary_net, primary_twin = conf.networks[0], conf.noise_twins[0]
    excess_max = config.selection.excess_similarity_max

    def q2_ok(view, net):
        return bool(main[view]["contrasts"][f"q2:{net}"]["positive"]
                    and measures[net]["excess_similarity"] <= excess_max)

    decision = {
        "question_1_primary": {"setting": primary_net, **main["within"]["contrasts"][f"q1:{primary_net}"]},
        "question_2_primary": {"network": primary_net, "twin": primary_twin,
                               **main["within"]["contrasts"][f"q2:{primary_net}"],
                               "excess_similarity": measures[primary_net]["excess_similarity"],
                               "excess_similarity_max": excess_max,
                               "network_contributes": q2_ok("within", primary_net)},
        "question_2_consistency": {f"{view}:{net}": q2_ok(view, net)
                                   for view in ("within", "pooled") for net in conf.networks},
    }
    decision["question_2_consistent_in_all_four"] = all(decision["question_2_consistency"].values())
    decision["question_1_consistency"] = {f"{view}:{n}": main[view]["contrasts"][f"q1:{n}"]["positive"]
                                          for view in ("within", "pooled") for n in noisy}
    dup_path = directory / "damage_duplicates.json"
    summary = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(conf).items()},
               "size_groups": group_info, "decision": decision, "measures": measures, "results": results,
               "damage_duplicates": json.loads(dup_path.read_text()) if dup_path.exists() else None}
    (directory / "confirmation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (directory / "confirmation_report.txt").write_text(report(summary), encoding="utf-8")
    print(report(summary))
    return summary


def report(summary: dict) -> str:
    d = summary["decision"]
    lines = ["CONFIRMATION (fixed in advance; positive = lower bound > 0)", ""]
    q1, q2 = d["question_1_primary"], d["question_2_primary"]
    lines.append(f"Q1 primary  {q1['setting']}: count - reference score = {q1['estimate']:+.4f} "
                 f"[{q1['low']:+.4f}, {q1['high']:+.4f}] positive={q1['positive']}")
    lines.append(f"Q2 primary  {q2['network']} - {q2['twin']} = {q2['estimate']:+.4f} "
                 f"[{q2['low']:+.4f}, {q2['high']:+.4f}] positive={q2['positive']}; excess similarity "
                 f"{q2['excess_similarity']:.3f} (max {q2['excess_similarity_max']}) -> network contributes: "
                 f"{q2['network_contributes']}")
    lines.append(f"Q2 consistency {d['question_2_consistency']} all four: {d['question_2_consistent_in_all_four']}")
    lines.append(f"Q1 consistency {d['question_1_consistency']}")
    for key, block in summary["results"].items():
        lines += ["", f"== {key} ({block['role']})"]
        views = [("within", block["within"]), ("pooled", block["pooled"]),
                 ("within, graphs with ALL damaged graphs usable (reported only)", block["within_all_usable"])]
        views += [(f"within, {name} (reported only)", v) for name, v in block["within_by_size"].items()]
        for view, stats in views:
            graphs = f" ({stats['graphs']} graphs)" if "graphs" in stats else ""
            lines.append(f"  {view}{graphs}: AUC " + ", ".join(f"{k} {v:.4f}" for k, v in stats["auc"].items()))
            for label, c in stats["contrasts"].items():
                lines.append(f"    {label}: {c['estimate']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}]"
                             + (f" ({c['skipped_resamples']} resamples skipped)" if c["skipped_resamples"] else ""))
            if "coverage" in stats:
                lines.append(f"    coverage {json.dumps(stats['coverage'])}")
    lines += ["", "NOTE pooled strata: the strata boundaries are quantiles over ALL candidate pairs WITHOUT weights, so",
              "graphs with many candidate pairs (large graphs) influence where the boundaries fall more than small",
              "ones; equal graph weights enter only the AUC. The pooled view is a consistency check; boundaries with",
              "equal graph weights were NOT computed (possible later check).",
              f"size groups: {json.dumps(summary['size_groups'])}"]
    lines += ["", "== measures (graph means; MMD on the first repair of each damaged graph)"]
    for name, m in summary["measures"].items():
        lines.append(f"  {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()))
    lines += ["", f"damage duplicates: {json.dumps(summary['damage_duplicates'])}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyse", default=None, help="confirmation folder to analyse (CPU)")
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    if args.run == (args.analyse is not None):
        parser.error("give exactly one of --run or --analyse")
    if args.run:
        return run(args)
    return analyse(Path(args.analyse))


if __name__ == "__main__":
    main()
