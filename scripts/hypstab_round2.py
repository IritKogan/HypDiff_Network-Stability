"""Decision 14, round 2: number of communities k x radial delta (x denoiser package) per network, validation only.

Usage (from the repository root):
    python scripts/hypstab_round2.py --plan configs/hypstab/round2.toml --run-dir artifacts/round2_cora
        [--only NETWORK ...] [--seeds R ...] [--k K ...] [--delta D ...] [--package NAME ...]
        [--resume] [--smoke] [--device auto|cpu|cuda] [--zip]

For every network and seed (replicate) r:
1. the encoder (configs/hypstab/<network>.toml = the round-1 recipe) is trained ONCE on the train edges and
   saved; every combination below reuses it;
2. for every k: hyperbolic K-means on the train-graph embeddings ONCE (shared by all deltas / packages);
3. for every (delta, package): a denoiser is trained on the train edges (hypstab/training/denoiser.py) and the
   validation protocol is run (hypstab/evaluation/validation.py): no_diffusion, clamp_only and diffusion AUC
   (validation edges vs validation negatives). Pool edges and control pairs are never read.
--seeds / --k / --delta / --package restrict the run to a subset of the plan (e.g. extra seeds for the best
combinations later); finished results are never recomputed, and round2_summary.csv lists every finished result
in the run dir.

Outputs: <run_dir>/plan.toml, run_info.json, round2_summary.csv and per network / seed:
  <network>/seed_<r>/encoder/{autoencoder.pt, history.json, metrics.json, done}
  <network>/seed_<r>/communities/k_<k>.pt (+ k_<k>.json)
  <network>/seed_<r>/results/k<k>__d<delta>__<package>/{config.toml, denoiser_history.json, metrics.json}
The encoder and communities are kept (small) so later checks (e.g. cluster stability) use the same embedding;
denoiser weights are not kept.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import sys
import time
import tomllib
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hypstab.config import HypstabConfig, config_from_dict, config_to_dict, config_to_toml  # noqa: E402
from hypstab.data.features import with_train_edge_features  # noqa: E402
from hypstab.data.graph import GraphData, load_graph  # noqa: E402
from hypstab.data.split import EdgeSplit, split_edges  # noqa: E402
from hypstab.evaluation.validation import validation_report  # noqa: E402
from hypstab.experiment.models import member_seed  # noqa: E402
from hypstab.metrics import adjusted_rand_index  # noqa: E402
from hypstab.models.hgcn import normalized_adjacency  # noqa: E402
from hypstab.models.kmeans import KMeansResult  # noqa: E402
from hypstab.runinfo import resolve_device, run_info, seed_everything  # noqa: E402
from hypstab.training.autoencoder import HyperbolicAutoencoder, build_autoencoder, train_autoencoder  # noqa: E402
from hypstab.training.communities import CommunityContext, fit_communities  # noqa: E402
from hypstab.training.denoiser import train_denoiser  # noqa: E402

SMOKE = {"encoder.max_epochs": 4, "encoder.patience": 4, "denoiser.epochs": 3, "recovery.reconstructions": 2}
DONE = "done"
# Sections the shared encoder depends on: identical for every combination of one (network, seed) (checked).
ENCODER_SECTIONS = ("run", "geometry", "data", "split", "encoder", "decoder")


# --------------------------------------------------------------------------- plan


def set_key(raw: dict, dotted: str, value: Any) -> None:
    section, key = dotted.split(".", 1)
    if section not in raw or key not in raw[section]:
        raise KeyError(f"unknown config key {dotted!r}")
    raw[section][key] = value


def load_plan(path: Path) -> dict:
    plan = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for name in ("round", "network", "denoiser_package"):
        if name not in plan:
            raise ValueError(f"plan: missing [{name}]")
    r = plan["round"]
    if not r.get("seeds") or not r.get("k_values") or not r.get("deltas"):
        raise ValueError("plan: non-empty seeds, k_values and deltas are required")
    if len({p["name"] for p in plan["denoiser_package"]}) != len(plan["denoiser_package"]):
        raise ValueError("plan: denoiser package names must be unique")
    return plan


def _subset(name: str, chosen: list | None, allowed: list) -> list:
    if chosen is None:
        return list(allowed)
    unknown = [v for v in chosen if v not in allowed]
    if unknown:
        raise SystemExit(f"--{name}: {unknown} not in the plan ({allowed})")
    return [v for v in allowed if v in chosen]


def combination_id(k: int, delta: float, package: str) -> str:
    return f"k{k}__d{delta:g}__{package}"


def build_raw(base: dict, replicate: int, k: int | None = None, delta: float | None = None,
              package: dict | None = None, smoke: bool = False, device: str | None = None) -> dict:
    """Raw config of one combination (k / delta / package None = the encoder-only config)."""
    raw = copy.deepcopy(base)
    for section in ("encoder", "community", "denoiser"):
        set_key(raw, f"{section}.seed", member_seed(base[section]["seed"], replicate))
    if k is not None:
        set_key(raw, "community.n_clusters", k)
    if delta is not None:
        set_key(raw, "diffusion.radial_delta", delta)
    if package is not None:
        for key, value in package["overrides"].items():
            set_key(raw, key, value)
    if smoke:
        for key, value in SMOKE.items():
            set_key(raw, key, value)
    if device is not None:
        set_key(raw, "run.device", device)
    return raw


def build_jobs(plan: dict, configs_dir: Path, only: list[str] | None = None, seeds: list[int] | None = None,
               ks: list[int] | None = None, deltas: list[float] | None = None, packages: list[str] | None = None,
               smoke: bool = False, device: str | None = None) -> list[dict]:
    """One job per (network, seed): its encoder config and every (k, delta, package) combination, validated."""
    r = plan["round"]
    networks = _subset("only", only, [n["name"] for n in plan["network"]])
    seed_list = _subset("seeds", seeds, r["seeds"]) if seeds is None else [int(s) for s in seeds]
    if any(s < 0 for s in seed_list):
        raise SystemExit("--seeds: replicate indices must be >= 0")
    k_list = _subset("k", ks, r["k_values"])
    delta_list = _subset("delta", deltas, r["deltas"])
    package_list = [p for p in plan["denoiser_package"]
                    if p["name"] in _subset("package", packages, [p["name"] for p in plan["denoiser_package"]])]
    jobs = []
    for network in networks:
        base = tomllib.loads((configs_dir / f"{network}.toml").read_text(encoding="utf-8"))
        for replicate in seed_list:
            encoder_raw = build_raw(base, replicate, smoke=smoke, device=device)
            encoder_config = config_from_dict(encoder_raw)
            combos = []
            for k in k_list:
                for delta in delta_list:
                    for package in package_list:
                        raw = build_raw(base, replicate, k, delta, package, smoke, device)
                        config = config_from_dict(raw)   # validates now (incl. the t* guard for delta)
                        shared = config_to_dict(config)
                        if any(shared[s] != config_to_dict(encoder_config)[s] for s in ENCODER_SECTIONS):
                            raise ValueError(f"{network}: package {package['name']!r} changes the encoder")
                        combos.append({"id": combination_id(k, delta, package["name"]), "k": k, "delta": delta,
                                       "package": package["name"], "raw": raw})
            jobs.append({"network": network, "seed_index": replicate, "encoder_raw": encoder_raw,
                         "combinations": combos})
    return jobs


# --------------------------------------------------------------------------- steps


def load_data(config: HypstabConfig) -> tuple[GraphData, EdgeSplit]:
    d, s = config.data, config.split
    graph = load_graph(d.dataset, d.root, d.download, config.synthetic, d.features)
    split = split_edges(graph.edges, graph.node_count, s.train_fraction, s.val_fraction, s.pool_fraction,
                        s.control_pairs, s.seed)
    return with_train_edge_features(graph, split.train, d.features), split


def get_encoder(graph: GraphData, split: EdgeSplit, config: HypstabConfig, device: torch.device,
                directory: Path) -> tuple[HyperbolicAutoencoder, torch.Tensor, dict]:
    """Train (and save) the encoder of one (network, seed), or load it if it is finished."""
    adjacency = normalized_adjacency(graph.node_count, split.train, device, config.encoder.adjacency_norm)
    if (directory / DONE).is_file():
        model = build_autoencoder(graph.features.shape[1], config).to(device)
        model.load_state_dict(torch.load(directory / "autoencoder.pt", map_location=device))
        model.eval()
        return model, adjacency, json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    seed_everything(config.run.seed)
    started = time.perf_counter()
    result = train_autoencoder(graph, split, config, device)
    h = result.history
    metrics = {"best_val_auc": h["best_val_auc"], "best_epoch": h["best_epoch"], "epochs_run": h["epochs_run"],
               "edge_drop_skipped_epochs": len(h["edge_drop_skipped_epochs"]),
               "seconds": round(time.perf_counter() - started, 2), "seed": config.encoder.seed}
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(result.model.state_dict(), directory / "autoencoder.pt")
    (directory / "config.toml").write_text(config_to_toml(config), encoding="utf-8")
    (directory / "history.json").write_text(json.dumps(h), encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (directory / DONE).write_text("ok\n", encoding="utf-8")   # written last
    result.model.eval()
    return result.model, adjacency, metrics


def get_communities(model: HyperbolicAutoencoder, graph: GraphData, adjacency: torch.Tensor,
                    config: HypstabConfig, device: torch.device, directory: Path) -> tuple[CommunityContext, dict]:
    """K-means for one k (train-graph embeddings), saved; loaded if finished (shared by all deltas)."""
    k = config.community.n_clusters
    path, info_path = directory / f"k_{k}.pt", directory / f"k_{k}.json"
    if path.is_file() and info_path.is_file():
        saved = torch.load(path, map_location=device)
        km = KMeansResult(centers=saved["centers"], labels=saved["labels"], inertia=saved["inertia"],
                          iterations=saved["iterations"], converged=saved["converged"])
        return (CommunityContext(labels=km.labels, centers=km.centers, kmeans=km),
                json.loads(info_path.read_text(encoding="utf-8")))
    started = time.perf_counter()
    context = fit_communities(model, graph.features.to(device), adjacency, config)
    summary = context.summary()
    sizes = summary["sizes"]
    info = {"k": k, "seed": config.community.seed, "seconds": round(time.perf_counter() - started, 2),
            "iterations": summary["iterations"], "converged": summary["converged"], "inertia": summary["inertia"],
            "size_min": min(sizes), "size_max": max(sizes), "empty": sum(1 for s in sizes if s == 0),
            # agreement with the class labels / SBM blocks (analysis only; never used in training)
            "ari_vs_classes": None if graph.class_labels is None else
            adjusted_rand_index(context.labels.cpu().numpy(), graph.class_labels)}
    directory.mkdir(parents=True, exist_ok=True)
    km = context.kmeans
    torch.save({"labels": context.labels.cpu(), "centers": context.centers.cpu(), "inertia": km.inertia,
                "iterations": km.iterations, "converged": km.converged}, path)
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return context, info


def run_combination(graph: GraphData, split: EdgeSplit, config: HypstabConfig, device: torch.device,
                    model: HyperbolicAutoencoder, adjacency: torch.Tensor, context: CommunityContext) -> dict:
    """Train one denoiser (train edges only) and run the validation protocol."""
    seed_everything(config.run.seed)
    started = time.perf_counter()
    diffusion, history = train_denoiser(graph, split, config, device, model, context)
    denoiser_seconds = time.perf_counter() - started
    started = time.perf_counter()
    report = validation_report(model, graph.features.to(device), adjacency, split, context, config, diffusion)
    losses = np.asarray(history["loss"], dtype=float)
    tail = losses[-min(100, len(losses)):]
    metrics = {
        "diffusion_auc": report["diffusion"]["auc"],
        "no_diffusion_auc": report["no_diffusion"]["auc"],
        "clamp_only_auc": report["clamp_only"]["auc"],
        "diffusion_auc_per_reconstruction_mean": report["diffusion"]["auc_per_reconstruction_mean"],
        "probability_std_across_K_mean": report["diffusion"]["probability_std_across_K_mean"],
        "reconstructions": report["diffusion"]["K"],
        "t_star": report["diffusion"]["t_star"],
        "denoiser_seed": config.denoiser.seed,
        "denoiser_epochs": config.denoiser.epochs,
        "denoiser_learning_rate": config.denoiser.learning_rate,
        "denoiser_skipped_epochs": len(history["skipped_epochs"]),
        "denoiser_final_loss_mean_last100": float(np.nanmean(tail)) if np.isfinite(tail).any() else None,
        "denoiser_seconds": round(denoiser_seconds, 2),
        "validation_seconds": round(time.perf_counter() - started, 2),
    }
    return {"metrics": metrics, "history": history}


# --------------------------------------------------------------------------- summary


SUMMARY_KEYS = ("network", "seed_index", "k", "delta", "package", "diffusion_auc", "clamp_only_auc",
                "no_diffusion_auc", "diffusion_auc_per_reconstruction_mean", "probability_std_across_K_mean",
                "reconstructions", "denoiser_skipped_epochs", "denoiser_final_loss_mean_last100",
                "encoder_best_val_auc", "kmeans_iterations", "kmeans_size_min", "kmeans_size_max",
                "kmeans_empty", "kmeans_ari_vs_classes", "kmeans_seconds", "denoiser_seconds", "validation_seconds")


def collect_rows(run_dir: Path) -> list[dict]:
    """Every finished result in the run dir (sorted), whatever subset produced it."""
    rows = []
    for path in sorted(Path(run_dir).glob("*/seed_*/results/*/metrics.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        rows.append({key: saved.get(key) for key in SUMMARY_KEYS})
    rows.sort(key=lambda r: (r["network"], r["seed_index"], r["k"], r["delta"], r["package"]))
    return rows


def write_summary(run_dir: Path, rows: list[dict]) -> Path:
    path = Path(run_dir) / "round2_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_KEYS))
        writer.writeheader()
        writer.writerows(rows)
    return path


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", default=str(REPO_ROOT / "configs" / "hypstab" / "round2.toml"))
    parser.add_argument("--configs-dir", default=str(REPO_ROOT / "configs" / "hypstab"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume", action="store_true", help="continue a run dir; finished results are kept")
    parser.add_argument("--smoke", action="store_true", help="tiny epochs / K (pipeline check only)")
    parser.add_argument("--only", nargs="*", default=None, help="network names (default: all in the plan)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="replicate indices (default: plan)")
    parser.add_argument("--k", nargs="*", type=int, default=None, help="subset of the plan's k_values")
    parser.add_argument("--delta", nargs="*", type=float, default=None, help="subset of the plan's deltas")
    parser.add_argument("--package", nargs="*", default=None, help="subset of the plan's denoiser packages")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    plan_text = Path(args.plan).read_text(encoding="utf-8")
    if (run_dir / "plan.toml").exists():
        if not args.resume:
            raise SystemExit(f"{run_dir} already contains a run; use --resume to continue it")
        if (run_dir / "plan.toml").read_text(encoding="utf-8") != plan_text:
            raise SystemExit("--resume: the plan differs from the saved plan.toml")
        saved_info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
        if saved_info.get("smoke") != args.smoke:
            raise SystemExit("--resume: --smoke must match the original run")
    plan = load_plan(Path(args.plan))
    jobs = build_jobs(plan, Path(args.configs_dir), args.only, args.seeds, args.k, args.delta, args.package,
                      args.smoke, args.device)
    total = sum(len(j["combinations"]) for j in jobs)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plan.toml").write_text(plan_text, encoding="utf-8")
    device = resolve_device(jobs[0]["encoder_raw"]["run"]["device"])
    info = run_info(device) | {"smoke": args.smoke, "selection": {"only": args.only, "seeds": args.seeds,
                                                                  "k": args.k, "delta": args.delta,
                                                                  "package": args.package}}
    if not (run_dir / "run_info.json").exists():
        (run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (run_dir / "last_invocation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"run dir: {run_dir} | device: {device} | combinations: {total} | smoke: {args.smoke}", flush=True)

    data: dict[str, tuple[GraphData, EdgeSplit]] = {}
    started = time.perf_counter()
    index = 0
    for job in jobs:
        encoder_config = config_from_dict(job["encoder_raw"])
        if job["network"] not in data:
            data[job["network"]] = load_data(encoder_config)
        graph, split = data[job["network"]]
        base_dir = run_dir / job["network"] / f"seed_{job['seed_index']}"
        model, adjacency, encoder_metrics = get_encoder(graph, split, encoder_config, device, base_dir / "encoder")
        print(f"== {job['network']} seed {job['seed_index']}: encoder val AUC {encoder_metrics['best_val_auc']:.4f} "
              f"({encoder_metrics['seconds']:.0f} s)", flush=True)
        for combo in job["combinations"]:
            index += 1
            out = base_dir / "results" / combo["id"]
            label = f"[{index}/{total}] {job['network']} s{job['seed_index']} {combo['id']}"
            if (out / "metrics.json").is_file():
                print(f"{label}: loaded", flush=True)
                continue
            config = config_from_dict(combo["raw"])
            context, kmeans_info = get_communities(model, graph, adjacency, config, device, base_dir / "communities")
            result = run_combination(graph, split, config, device, model, adjacency, context)
            metrics = {"network": job["network"], "seed_index": job["seed_index"], "k": combo["k"],
                       "delta": combo["delta"], "package": combo["package"], **result["metrics"],
                       "encoder_best_val_auc": encoder_metrics["best_val_auc"],
                       "kmeans_iterations": kmeans_info["iterations"], "kmeans_size_min": kmeans_info["size_min"],
                       "kmeans_size_max": kmeans_info["size_max"], "kmeans_empty": kmeans_info["empty"],
                       "kmeans_ari_vs_classes": kmeans_info["ari_vs_classes"],
                       "kmeans_seconds": kmeans_info["seconds"]}
            out.mkdir(parents=True, exist_ok=True)
            (out / "config.toml").write_text(config_to_toml(config), encoding="utf-8")
            (out / "denoiser_history.json").write_text(json.dumps(result["history"]), encoding="utf-8")
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")  # written last
            elapsed = (time.perf_counter() - started) / 60
            print(f"{label}: diffusion {metrics['diffusion_auc']:.4f} | clamp {metrics['clamp_only_auc']:.4f} | "
                  f"no_diffusion {metrics['no_diffusion_auc']:.4f} (denoiser {metrics['denoiser_seconds']:.0f} s; "
                  f"elapsed {elapsed:.1f} min)", flush=True)

    rows = collect_rows(run_dir)
    print(f"summary: {write_summary(run_dir, rows)} ({len(rows)} results)", flush=True)
    if args.zip:
        archive = shutil.make_archive(str(run_dir), "zip", root_dir=run_dir.parent, base_dir=run_dir.name)
        print(f"zip: {archive}", flush=True)
    return rows


if __name__ == "__main__":
    main()
