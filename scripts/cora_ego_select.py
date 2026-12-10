"""Cora ego collection: the VALIDATION selection stage of the diffusion pilot ([selection] protocol, fixed
2026-12-09 23:02 before any denoiser existed). Test ego networks are dropped on loading.

Usage (from the repository root, on the GPU laptop; resumable per method):
    python scripts/cora_ego_select.py --stage search --split <ego_split.npz> --encoder <encoder.pt>
        --denoisers <cora_ego_denoisers run dir> [--run-dir DIR] [--smoke] [--zip]
    python scripts/cora_ego_select.py --stage confirm ... --search-dir <the search run dir>

SEARCH (series 0 .. search_series - 1 = the k-check damages): every MLP diffusion setting (k candidate x t* x clip)
and its noise-only twin, the deterministic baselines (no_diffusion, clamp per k, CN, AA, centre,
centre_disconnected, degree_sum), K real uniform random repairs; the pre-set rule picks the diffusion setting
(choice.json); then encoder + randomness for every temperature of the grid, and the temperature whose mean excess
similarity is closest to the chosen setting's (LABEL-FREE: only the added pair sets are used) -> choice.json.
CONFIRM (the next confirmation_series series): the chosen setting, its twin, the deterministic baselines, encoder +
randomness at the chosen temperature and its grid neighbours, random repairs.
Per method a file methods/<name>.json (per damaged graph measures + MMD) = resume marker, and repairs/<name>.npz =
every repair itself (key g<graph>_s<series> -> (K, m) local pair keys i * n + j of the added edges; 1 row for a
deterministic method); damages.npz = the visible / removed edges of every damaged graph (same key form) and node
counts; inputs.json = SHA-256 of the split, encoder and denoiser files (a resume or confirm with other files is
refused). summary.json = means,
graph-level bootstrap (optimistic: 25 overlapping graphs) and paired differences of the chosen setting.
--smoke: 4 validation graphs, 1 series, K 10, t* 100 only, first k candidate only.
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
    RULE_NAMES, cora_ego_config_from_dict, k_candidates, rule_scores, to_collection_graphs)
from hypstab.collection.cora_ego_select import (  # noqa: E402
    bootstrap_graphs, choose_setting, deterministic_measures, gumbel_noise, match_temperature,
    stochastic_measures, tie_orders, top_m)
from hypstab.collection.diffusion import build_denoiser, community_count, graph_latent  # noqa: E402
from hypstab.collection.encoder import encode_graphs  # noqa: E402
from hypstab.collection.realism import adjacency_from_keys, realism  # noqa: E402
from hypstab.collection.repair import (  # noqa: E402
    RepairSetting, StackedLatents, _to_ball, candidate_pairs, damage_series_for_graph, fermi_dirac_scores,
    repair_noise_seed, reverse_chain, split_damage)
from hypstab.data.split import pair_keys  # noqa: E402
from scripts.collection_encoder import apply_overrides  # noqa: E402
from scripts.cora_ego_encoder_sweep import load_checked_split, open_run  # noqa: E402
from scripts.cora_ego_k_check import load_encoder  # noqa: E402

DEFAULT_ROOT = REPO_ROOT / "artifacts" / "hypstab_runs"


class Damaged:
    """The damaged validation graphs of one stage, with cached encodings / latents."""

    def __init__(self, graphs, series_ids, config, encoder, device):
        kc = config.k_check
        self.graphs, self.series_ids, self.config, self.encoder, self.device = graphs, series_ids, config, encoder, device
        self.items = {}          # (series, position) -> dict
        total = max(series_ids) + 1
        for pos, g in enumerate(graphs):
            series = damage_series_for_graph(g, [kc.damage_fraction], [kc.attack], total, kc.perturbation_seed)[kc.attack]
            for s in series_ids:
                visible, removed = split_damage(g, series[s], 0)
                cand = candidate_pairs(visible, g.node_count)
                keys = cand[:, 0] * g.node_count + cand[:, 1]
                self.items[(s, pos)] = {"visible": visible, "removed": removed, "cand": cand, "keys": keys,
                                        "is_removed": np.isin(keys, pair_keys(removed, g.node_count))}
        self._emb, self._lat = {}, {}

    def embeddings(self, s):
        if s not in self._emb:
            vis = [self.items[(s, p)]["visible"] for p in range(len(self.graphs))]
            self._emb[s] = encode_graphs(self.encoder, self.graphs, vis, self.config, self.device)
        return self._emb[s]

    def latents(self, s, rule, value):
        key = (s, rule, value)
        if key not in self._lat:
            self._lat[key] = [graph_latent(e, g.index, community_count(g.node_count, rule, value), self.config)
                              for e, g in zip(self.embeddings(s), self.graphs)]
        return self._lat[key]


def deterministic_scores(name: str, dam: Damaged, s: int) -> list[np.ndarray]:
    cfg = dam.config
    out = []
    for pos, g in enumerate(dam.graphs):
        it = dam.items[(s, pos)]
        if name == "no_diffusion":
            out.append(fermi_dirac_scores(dam.embeddings(s)[pos].unsqueeze(0), it["cand"], cfg)[0])
        elif name.startswith("clamp_"):
            rule, value = CANDIDATES[name[len("clamp_"):]]
            lat = dam.latents(s, rule, value)[pos]
            out.append(fermi_dirac_scores(_to_ball(lat.x0.clamp(-1.0, 1.0), lat, cfg).unsqueeze(0), it["cand"], cfg)[0])
        else:
            out.append(rule_scores(it["visible"], g.node_count, g.centre, it["cand"])[name])
    return out


def chain_scores(setting: RepairSetting, denoiser, dam: Damaged, s: int, k: int) -> list[np.ndarray]:
    """(K, P) Fermi-Dirac scores of the K repairs of every damaged graph of series s (one batch, paired seed)."""
    cfg, sel = dam.config, dam.config.selection
    latents = dam.latents(s, setting.community_rule, setting.k)
    stacked = StackedLatents.build(latents, k)
    vis = [dam.items[(s, p)]["visible"] for p in range(len(dam.graphs))]
    x0_hat = reverse_chain(stacked, denoiser, setting, vis, repair_noise_seed(sel.repair_seed, 0, s, 0), cfg,
                           dam.device)
    points = stacked.to_ball(x0_hat, cfg)
    return [fermi_dirac_scores(points[b * k:(b + 1) * k, :g.node_count], dam.items[(s, b)]["cand"], cfg)
            for b, g in enumerate(dam.graphs)]


def run_method(name: str, kind: str, dam: Damaged, k: int, reference, scorer) -> dict:
    """kind 'deterministic' -> scorer(s) gives one score vector per graph; 'stochastic' -> (K, P) per graph."""
    sel = dam.config.selection
    rows, repaired, repairs = [], [], {}
    for s in dam.series_ids:
        scores = scorer(s)
        for pos, g in enumerate(dam.graphs):
            it = dam.items[(s, pos)]
            m, P = len(it["removed"]), len(it["keys"])
            ties = tie_orders(sel.repair_seed, g.index, s, k, P)
            if kind == "deterministic":
                measures = deterministic_measures(scores[pos], it["is_removed"])
                added_all = top_m(scores[pos][None], it["keys"], m, ties[:1])
                added0 = added_all[0]
            else:
                added = added_all = top_m(scores[pos], it["keys"], m, ties)
                measures = stochastic_measures(added, it["keys"], it["is_removed"], sel.possible_repairs_cap)
                added0 = added[sel.mmd_repair_index]
            repairs[f"g{g.index}_s{s}"] = np.asarray(added_all, dtype=np.int64)   # (K or 1, m) local pair keys
            rows.append({"graph": int(g.index), "series": int(s), "nodes": g.node_count, "m": m, "candidates": P,
                         **measures})
            keys = np.concatenate([pair_keys(it["visible"], g.node_count), added0])
            repaired.append(adjacency_from_keys(keys, g.node_count))
    return {"method": name, "kind": kind, "rows": rows, "mmd": realism(reference, repaired)}, repairs


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_inputs(run_dir: Path, inputs: dict) -> None:
    """inputs.json = SHA-256 of the split, encoder and denoisers; a resume with other model files is refused."""
    path = run_dir / "inputs.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["sha256"] != inputs["sha256"]:
            raise SystemExit(f"{run_dir} was started with DIFFERENT input files: {saved['sha256']} vs "
                             f"{inputs['sha256']}; use another --run-dir")
    else:
        path.write_text(json.dumps(inputs, indent=2), encoding="utf-8")


def save_damages(path: Path, dam) -> None:
    """The visible and removed edges (local pair keys) of every damaged graph, so the repairs can be rebuilt."""
    arrays = {}
    for (s, pos), it in dam.items.items():
        g = dam.graphs[pos]
        arrays[f"g{g.index}_s{s}_visible"] = pair_keys(it["visible"], g.node_count)
        arrays[f"g{g.index}_s{s}_removed"] = pair_keys(it["removed"], g.node_count)
        arrays[f"g{g.index}_nodes"] = np.int64(g.node_count)
    np.savez_compressed(path, **arrays)


CANDIDATES: dict[str, tuple[str, int]] = {}


def means_of(result: dict) -> dict:
    out = {}
    for key in ("within_auc", "return_rate", "excess_similarity", "distinct"):
        vals = [r[key] for r in result["rows"] if key in r and r[key] is not None and np.isfinite(r[key])]
        if vals:
            out[key] = float(np.mean(vals))
    if result["kind"] == "stochastic":
        out["graphs_over_threshold"] = None     # filled by the caller (needs the threshold)
    out["mmd"] = result["mmd"]
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("search", "confirm"), required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--denoisers", required=True)
    parser.add_argument("--search-dir", default=None)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "hypstab" / "cora_ego.toml"))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args(argv)

    with open(args.config, "rb") as handle:
        raw = apply_overrides(tomllib.load(handle), args.overrides)
    if args.smoke:
        raw["selection"].update({"reconstructions": 10, "t_star_candidates": [100], "search_series": 1,
                                 "confirmation_series": 1, "bootstrap_samples": 100})
        raw["community"]["per_size_candidates"] = raw["community"]["per_size_candidates"][:1]
        raw["community"]["fixed_candidates"] = []
    config = cora_ego_config_from_dict(raw)
    sel = config.selection
    name = f"cora_ego_select_{args.stage}" + ("_smoke" if args.smoke else "")
    run_dir = Path(args.run_dir) if args.run_dir else DEFAULT_ROOT / name
    device = open_run(config, run_dir)
    _, validation_ego, check = load_checked_split(Path(args.split), config)
    (run_dir / "split_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    if args.smoke:
        validation_ego = validation_ego[:4]
    graphs = to_collection_graphs(validation_ego)
    reference = [g.adjacency() for g in validation_ego]          # the COMPLETE validation ego networks (MMD)
    encoder = load_encoder(Path(args.encoder), config, device)
    CANDIDATES.clear()
    CANDIDATES.update({cand: (rule, value) for cand, rule, value in k_candidates(config.community)})
    denoisers = {}
    for cand in CANDIDATES:
        model = build_denoiser("mlp", config.encoder.dim, config, 0)
        model.load_state_dict(torch.load(Path(args.denoisers) / "denoisers" / f"mlp_L0_{cand}.pt", map_location=device))
        denoisers[cand] = model.to(device).eval()
    inputs = {"split": str(args.split), "encoder": str(args.encoder), "denoisers": str(args.denoisers),
              "sha256": {"split": file_sha256(Path(args.split)), "encoder": file_sha256(Path(args.encoder)),
                         **{f"denoiser_{c}": file_sha256(Path(args.denoisers) / "denoisers" / f"mlp_L0_{c}.pt")
                            for c in CANDIDATES}}}
    check_inputs(run_dir, inputs)

    if args.stage == "search":
        series_ids = list(range(sel.search_series))
    else:
        series_ids = list(range(sel.search_series, sel.search_series + sel.confirmation_series))
    choice_path = run_dir / "choice.json"
    if args.stage == "confirm":
        if not args.search_dir:
            raise SystemExit("--stage confirm needs --search-dir")
        searched = json.loads((Path(args.search_dir) / "inputs.json").read_text(encoding="utf-8"))
        if searched["sha256"] != inputs["sha256"]:
            raise SystemExit("the search run used DIFFERENT split / encoder / denoiser files than this confirm run")
        choice = json.loads((Path(args.search_dir) / "choice.json").read_text(encoding="utf-8"))
        if choice["chosen"] is None:
            raise SystemExit("the search chose no setting (none passed the diversity threshold); nothing to confirm")
    dam = Damaged(graphs, series_ids, config, encoder, device)
    k = sel.reconstructions
    (run_dir / "methods").mkdir(exist_ok=True)
    (run_dir / "repairs").mkdir(exist_ok=True)
    save_damages(run_dir / "damages.npz", dam)
    print(f"[select {args.stage}] run dir {run_dir} device {device}; {len(graphs)} validation graphs x series "
          f"{series_ids}; K {k}; test not used", flush=True)

    def setting_of(method, cand, t, clip):
        rule, value = CANDIDATES[cand]
        return RepairSetting(method=method, architecture="mlp" if method == "diffusion" else "", attention_layers=0,
                             k=value, t_star=t, guidance=0.0, clip_x0=clip, community_rule=rule)

    def run(name, kind, scorer):
        path = run_dir / "methods" / f"{name}.json"
        repairs_path = run_dir / "repairs" / f"{name}.npz"
        if path.exists() and repairs_path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        start = time.time()
        result, repairs = run_method(name, kind, dam, k, reference, scorer)
        result["seconds"] = round(time.time() - start, 1)
        np.savez_compressed(repairs_path, **repairs)       # written before the json: the json is the resume marker
        path.write_text(json.dumps(result), encoding="utf-8")
        print(f"[select {args.stage}] {name}: {means_of(result)} ({result['seconds']} s)", flush=True)
        return result

    def chain_scorer(setting, cand):
        return lambda s: chain_scores(setting, denoisers[cand] if setting.method == "diffusion" else None, dam, s, k)

    def gumbel_scorer(temperature):
        def scorer(s):
            base = deterministic_scores("no_diffusion", dam, s)
            return [b[None, :] + temperature * gumbel_noise(sel.repair_seed, g.index, s, k, len(b))
                    for b, g in zip(base, graphs)]
        return scorer

    results = {}
    deterministic = ["no_diffusion"] + [f"clamp_{c}" for c in CANDIDATES] + list(RULE_NAMES)
    for name_ in deterministic:
        results[name_] = run(name_, "deterministic", lambda s, n=name_: deterministic_scores(n, dam, s))
    results["random"] = run("random", "stochastic",
                            lambda s: [np.zeros((k, len(dam.items[(s, p)]["keys"]))) for p in range(len(graphs))])

    if args.stage == "search":
        settings = [(m_, c_, t_, clip_) for c_ in CANDIDATES for t_ in sel.t_star_candidates
                    for clip_ in config.diffusion.clip_x0_candidates for m_ in ("diffusion", "guidance_only")]
        for method, cand, t, clip in settings:
            st = setting_of(method, cand, t, clip)
            results[st.name] = run(st.name, "stochastic", chain_scorer(st, cand))
        means = {n: means_of(r) for n, r in results.items()}
        choice = choose_setting(means, sel.excess_similarity_max)
        if choice["chosen"] is not None:
            target = means[choice["chosen"]]["excess_similarity"]
            excess = {}
            for temperature in sel.gumbel_temperatures:
                r = run(f"gumbel_T{temperature:g}", "stochastic", gumbel_scorer(temperature))
                results[r["method"]] = r
                excess[temperature] = means_of(r)["excess_similarity"]
            choice["gumbel"] = match_temperature(excess, target)
        choice_path.write_text(json.dumps(choice, indent=2), encoding="utf-8")
        chosen = choice["chosen"]
    else:
        choice_path.write_text(json.dumps(choice, indent=2), encoding="utf-8")
        chosen = choice["chosen"]
        parts = chosen.split("_")   # diffusion_mlp_L0_<cand>_t<t>_g0_clip<c>
        cand, t, clip = parts[3], int(parts[4][1:]), bool(int(parts[6][4:]))
        for method in ("diffusion", "guidance_only"):
            st = setting_of(method, cand, t, clip)
            results[st.name] = run(st.name, "stochastic", chain_scorer(st, cand))
        for temperature in [choice["gumbel"]["temperature"]] + choice["gumbel"]["neighbours"]:
            r = run(f"gumbel_T{temperature:g}", "stochastic", gumbel_scorer(temperature))
            results[r["method"]] = r

    # summary: means, graphs over the diversity threshold, bootstrap, paired differences of the chosen setting
    means = {n: means_of(r) for n, r in results.items()}
    for n, r in results.items():
        if r["kind"] == "stochastic":
            means[n]["graphs_over_threshold"] = int(sum(
                np.isfinite(x["excess_similarity"]) and x["excess_similarity"] > sel.excess_similarity_max
                for x in r["rows"]))
    summary = {"stage": args.stage, "series": series_ids, "graphs": len(graphs), "reconstructions": k,
               "choice": choice, "means": means, "bootstrap": {}}
    if chosen is not None:
        twin = chosen.replace("diffusion_mlp_L0_", "guidance_only_")
        gumbel = f"gumbel_T{choice['gumbel']['temperature']:g}" if "gumbel" in choice else None
        compare = [(chosen, o) for o in (twin, gumbel, "degree_sum", "no_diffusion", "random", "adamic_adar") if o]
        for metric in ("within_auc", "return_rate"):
            values = {n: {} for n in results}
            for n, r in results.items():
                for row in r["rows"]:
                    values[n].setdefault(row["graph"], []).append(row[metric])
            summary["bootstrap"][metric] = bootstrap_graphs(values, compare, sel.bootstrap_samples, sel.bootstrap_seed)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[select {args.stage}] choice {json.dumps(choice)}", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir)
        print(f"[select {args.stage}] zip {archive}", flush=True)
    return summary


if __name__ == "__main__":
    main()
