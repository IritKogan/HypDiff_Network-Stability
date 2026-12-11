"""HepTh pilot: time and memory of the EXISTING pipeline pieces on large neighbourhoods (no diffusion, no training).

Usage (from the repository root; the GPU laptop or any CPU):
    python scripts/hepth_pipeline_benchmark.py --config configs/hypstab/hepth.toml [--run-dir DIR]
        [--edges PATH]                  cit-HepTh.txt.gz (overrides data.edges_path)
        [--set section.key=value ...]   override config values (TOML syntax); saved in the run's config.toml

What it does (benchmark.group = validation only; test windows are never built):
  1. reads the citations, splits by month, builds every window of the group, damages each with the configured
     attack / series / level, builds the neighbourhood + candidates of EVERY centre with a removed citation and runs
     the leakage checks (hypstab.collection.hepth.check_example) on all of them;
  2. picks the neighbourhoods closest to benchmark.target_sizes (+ the largest) and times, one by one:
     neighbourhood, features (sparse), features OLD dense path, candidates direct, candidates OLD all-pairs,
     encoder forward per batch size (UNTRAINED encoder: cost only), K-means communities per rule
     (communities.rules) unchunked and chunked, each in a FRESH process so its measured peak memory is its own
     (cluster sizes from an untrained encoder are mechanics only, not a quality check), Fermi-Dirac scoring of the
     candidates, and the whole chain for one graph;
  3. writes benchmark.csv (one row per example x stage x batch: status, seconds, numpy peak MB (tracemalloc),
     process peak RSS MB where the platform reports it, CUDA peak MB), sizes.csv (every neighbourhood: nodes,
     candidates, m, covered), summary.json, config.toml, run_info.json.
A stage that fails (solver error, out of memory) is recorded with its error and the next stage runs: nothing is
skipped silently. The OLD dense / all-pairs stages run only up to benchmark.compare_old_max_nodes (else "skipped").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from hypstab.collection import hepth as H  # noqa: E402
from hypstab.collection.data import node_features  # noqa: E402
from hypstab.collection.repair import candidate_pairs  # noqa: E402
from hypstab.models.hgcn import normalized_adjacency  # noqa: E402
from hypstab.models.kmeans import hyperbolic_kmeans  # noqa: E402
from hypstab.runinfo import git_info, library_versions, resolve_device  # noqa: E402
from hypstab.training.autoencoder import build_autoencoder  # noqa: E402


def apply_overrides(raw: dict, items: list[str]) -> dict:
    import tomllib
    for item in items:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        raw.setdefault(section, {})[name] = tomllib.loads(f"v = {value}")["v"]
    return raw


def rss_peak_mb() -> float | None:
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1024 if sys.platform != "darwin" else peak / 2**20
    except ImportError:          # Windows
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 2**20
        except Exception:
            return None


def current_rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        try:
            with open("/proc/self/statm") as handle:
                import os
                return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
        except Exception:
            return None


def _kmeans_child(points, k, c, seed, max_iter, manifold, chunk, device, queue):
    """Runs in a FRESH process (multiprocessing spawn, also on Windows) so that its peak memory is its own."""
    import torch as _torch
    from hypstab.models.kmeans import hyperbolic_kmeans as _km
    x = _torch.as_tensor(points, device=device)
    if device.startswith("cuda"):
        _torch.cuda.reset_peak_memory_stats()
        _torch.cuda.synchronize()
    import threading
    before = current_rss_mb()
    peak = [before or 0.0]
    stop = threading.Event()

    def sample():                     # ru_maxrss is inherited across fork/exec on Linux -> sample the RSS instead
        while not stop.is_set():
            value = current_rss_mb()
            if value is not None and value > peak[0]:
                peak[0] = value
            time.sleep(0.002)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    try:
        result = _km(x, k, c, seed, max_iter, manifold=manifold, chunk_size=chunk)
        if device.startswith("cuda"):
            _torch.cuda.synchronize()
        sizes = _torch.bincount(result.labels, minlength=k).cpu().numpy()
        out = {"status": "ok", "seconds": time.perf_counter() - start, "iterations": result.iterations,
               "converged": result.converged, "empty_clusters": int((sizes == 0).sum()),
               "cluster_size_min": int(sizes.min()), "cluster_size_max": int(sizes.max()),
               "labels": result.labels.cpu().numpy()}
    except Exception as error:
        out = {"status": f"error: {type(error).__name__}: {str(error)[:160]}", "seconds": time.perf_counter() - start}
    stop.set()
    sampler.join()
    out["rss_before_mb"], out["process_peak_rss_mb"] = before, (peak[0] if before is not None else None)
    out["cuda_peak_mb"] = _torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
    queue.put(out)


def kmeans_isolated(points: torch.Tensor, k: int, config, chunk: int | None, device: torch.device,
                    timeout: float = 3600.0) -> dict:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_kmeans_child, args=(points.detach().cpu().numpy(), k, config.geometry.curvature,
                                                     config.communities.seed, config.communities.max_iter,
                                                     config.geometry.manifold, chunk, str(device), queue))
    proc.start()
    try:
        out = queue.get(timeout=timeout)
    except Exception:
        out = {"status": f"failed: process exit code {proc.exitcode} (killed or out of memory?)"}
    proc.join(10)
    if proc.is_alive():
        proc.kill()
    return out


def timed(fn, device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        value = fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        status = "ok"
    except torch.cuda.OutOfMemoryError as error:  # type: ignore[attr-defined]
        value, status = None, f"out_of_memory: {str(error)[:120]}"
    except Exception as error:  # recorded, never skipped silently
        value, status = None, f"error: {type(error).__name__}: {str(error)[:160]}"
    seconds = time.perf_counter() - start
    _, numpy_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cuda_peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return value, {"status": status, "seconds": seconds, "numpy_peak_mb": numpy_peak / 2**20,
                   "process_peak_rss_mb": rss_peak_mb(), "cuda_peak_mb": cuda_peak}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir")
    parser.add_argument("--edges")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    import tomllib
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.edges:
        raw["data"]["edges_path"] = args.edges
    config = H.hepth_config_from_dict(apply_overrides(raw, args.set))
    run_dir = Path(args.run_dir or Path(config.run.output_root) / f"{config.run.name}_benchmark")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.toml").write_text(H.hepth_config_to_toml(config), encoding="utf-8")
    device = resolve_device(config.run.device)
    info = {"git": git_info(), "versions": library_versions(), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "argv": sys.argv}
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    b, f, e = config.benchmark, config.features, config.eigensolver
    cit = H.load_hepth(config.data)
    split = H.chronological_split(cit.month, config.split)
    print(f"citations {cit.stats} | split train<= {split.train_end} validation<= {split.validation_end}", flush=True)

    # ---- 1. every centre of every window: neighbourhood, candidates, leakage checks
    examples, sizes, windows = [], [], []
    for wi, start in enumerate(H.window_starts(split, b.group, config.window.months)):
        end = min(start + config.window.months - 1, split.bounds(b.group)[1])
        window = H.build_window(cit, start, end)
        order, _ = H.damage_order(window, b.attack, config.damage, wi, b.series_index)
        removed = H.removed_mask(window, order, b.level)
        adjacency = H.visible_adjacency(window, removed)
        windows.append({"window": wi, "start": start, "end": end, **window.counts})
        for centre in np.unique(window.target_owner[removed]):
            ex = H.centre_example(window, removed, adjacency, int(centre), config.neighbourhood.radius)
            H.check_example(window, removed, ex)
            examples.append((wi, ex))
            sizes.append({"window": wi, "centre": int(centre), "nodes": len(ex.nodes), "edges": len(ex.edges),
                          "candidates": len(ex.candidates), "m": ex.m, "covered": len(ex.removed_local),
                          "neutral": int((ex.label == -1).sum()),
                          "k": ex.k})
    import pandas as pd
    sizes_df = pd.DataFrame(sizes)
    sizes_df.to_csv(run_dir / "sizes.csv", index=False)
    print(f"examples {len(examples)} (all leakage checks passed) | nodes quantiles "
          f"{sizes_df.nodes.quantile([.5, .9, .99, 1]).round().to_dict()}", flush=True)

    # ---- 2. benchmark the picked examples
    picks = {f"near_{t}": int(np.argmin(np.abs(sizes_df.nodes.values - t))) for t in b.target_sizes}
    if b.include_largest:
        picks["largest"] = int(np.argmax(sizes_df.nodes.values))
    torch.manual_seed(b.encoder_init_seed)
    rows = []
    for label, index in picks.items():
        wi, ex = examples[index]
        n = len(ex.nodes)
        feats_kw = e.kwargs()

        def record(stage, measure, batch=1):
            rows.append({"example": label, "nodes": n, "edges": len(ex.edges), "candidates": len(ex.candidates),
                         "stage": stage, "batch": batch, **measure})
            print(f"{label:>12} n={n:>5} {stage:<28} b={batch} {measure['status']:<6} "
                  f"{measure['seconds']:.3f}s numpy {measure['numpy_peak_mb']:.0f}MB"
                  + (f" cuda {measure['cuda_peak_mb']:.0f}MB" if measure["cuda_peak_mb"] is not None else ""),
                  flush=True)

        features, m = timed(lambda: node_features(ex.edges, n, f.mode, f.pe_dim, centre=ex.centre_local, **feats_kw),
                            device)
        record("features_sparse", m)
        if n <= b.compare_old_max_nodes:
            old_features, m = timed(lambda: node_features(ex.edges, n, "laplacian_degree_centre", f.pe_dim,
                                                          centre=ex.centre_local), device)
            if old_features is not None and features is not None:
                u, v = old_features[:, :f.pe_dim].double(), features[:, :f.pe_dim].double()
                m["status"] += (f" | max |P_old - P_new| {float((u @ u.T - v @ v.T).abs().max()):.1e}"
                                f" | other columns equal {bool(torch.equal(old_features[:, f.pe_dim:], features[:, f.pe_dim:]))}")
            record("features_old_dense", m)
            _, m = timed(lambda: (lambda cp: cp[(cp[:, 0] == ex.centre_local) | (cp[:, 1] == ex.centre_local)])(
                candidate_pairs(ex.edges, n)), device)
            record("candidates_old_all_pairs", m)
        else:
            for stage in ("features_old_dense", "candidates_old_all_pairs"):
                rows.append({"example": label, "nodes": n, "stage": stage, "batch": 1,
                             "status": f"skipped: n > compare_old_max_nodes ({b.compare_old_max_nodes})"})
        _, m = timed(lambda: H.centre_candidates(ex.edges, n, ex.centre_local), device)
        record("candidates_direct", m)
        if features is None:
            continue
        model = build_autoencoder(features.shape[1], config).to(device).eval()
        points = None
        for batch in b.batch_sizes:
            def encode():
                x = features.repeat(batch, 1).to(device)
                edges = np.concatenate([ex.edges + i * n for i in range(batch)])
                adj = normalized_adjacency(n * batch, edges, device, config.encoder.adjacency_norm)
                with torch.no_grad():
                    return model.encode(x, adj)
            out, m = timed(encode, device)
            record("encoder_forward", m, batch)
            if batch == 1 and out is not None:
                points = out
        if points is None:
            continue
        labels_by_rule = {}
        for rule in config.communities.rules:
            k = H.community_count(n, rule, config.communities)
            estimate_gb = 3 * n * k * points.shape[1] * 8 / 2**30      # (n, k, dim) float64 + temporaries
            for chunk in (None, config.communities.chunk_size):
                stage = f"kmeans_{rule}_{'chunked' if chunk else 'unchunked'}"
                if chunk is None and estimate_gb > b.kmeans_memory_limit_gb:
                    rows.append({"example": label, "nodes": n, "stage": stage, "batch": 1,
                                 "status": f"not run: estimated {estimate_gb:.2f} GB > limit (k={k})"})
                    print(f"{label:>12} n={n:>5} {stage:<28} NOT RUN (estimated {estimate_gb:.2f} GB, k={k})",
                          flush=True)
                    continue
                out = kmeans_isolated(points, k, config, chunk, device)
                labels = out.pop("labels", None)
                if labels is not None:
                    if rule in labels_by_rule:
                        out["same_labels_as_unchunked"] = bool(np.array_equal(labels, labels_by_rule[rule]))
                    labels_by_rule[rule] = labels
                out["status"] = f"{out['status']} (k={k}, estimate {estimate_gb:.2f} GB)"
                out["memory_increase_mb"] = (None if out.get("process_peak_rss_mb") is None
                                             or out.get("rss_before_mb") is None
                                             else out["process_peak_rss_mb"] - out["rss_before_mb"])
                rows.append({"example": label, "nodes": n, "edges": len(ex.edges), "stage": stage, "batch": 1, **out})
                print(f"{label:>12} n={n:>5} {stage:<28} {out['status']} {out.get('seconds', 0):.2f}s "
                      f"peak+{out['memory_increase_mb'] or 0:.0f}MB empty={out.get('empty_clusters')} "
                      f"sizes {out.get('cluster_size_min')}..{out.get('cluster_size_max')} "
                      f"same={out.get('same_labels_as_unchunked')}", flush=True)
        k = H.community_count(n, config.communities.rules[0], config.communities)
        k_ok = True
        pairs = torch.as_tensor(ex.candidates, device=device)
        _, m = timed(lambda: model.edge_logits(points, pairs), device)
        record("fermi_dirac_scores", m)

        def whole():
            x = node_features(ex.edges, n, f.mode, f.pe_dim, centre=ex.centre_local, **feats_kw).to(device)
            adj = normalized_adjacency(n, ex.edges, device, config.encoder.adjacency_norm)
            with torch.no_grad():
                p = model.encode(x, adj)
                if k_ok:
                    hyperbolic_kmeans(p, k, config.geometry.curvature, config.communities.seed,
                                      config.communities.max_iter, manifold=config.geometry.manifold,
                                      chunk_size=config.communities.chunk_size)
                cand = torch.as_tensor(H.centre_candidates(ex.edges, n, ex.centre_local), device=device)
                return model.edge_logits(p, cand)
        _, m = timed(whole, device)
        m["status"] += f" (K-means rule {config.communities.rules[0]}, chunked)"
        record("whole_chain_one_graph", m)

    pd.DataFrame(rows).to_csv(run_dir / "benchmark.csv", index=False)
    summary = {"citations": cit.stats, "split": vars(split), "windows": windows, "examples": len(examples),
               "nodes_quantiles": sizes_df.nodes.quantile([.5, .9, .99, 1]).to_dict(),
               "coverage": float(sizes_df.covered.sum() / max(sizes_df.m.sum(), 1)),
               "fewer_candidates_than_m": int((sizes_df.candidates < sizes_df.m).sum()),
               "neutral_candidates": int(sizes_df.neutral.sum()),
               "examples_with_a_neutral_candidate": int((sizes_df.neutral > 0).sum()),
               "picked": {k: int(sizes_df.nodes.values[i]) for k, i in picks.items()}}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"done -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
