"""Short, representative GPU memory measurement of the HepTh conditional diffusion. It changes no setting, trains a throw-away
network and writes only its own output folder; it gives no result about the method.

Usage (from the repository root; close programs that are not needed first):
    python scripts/hepth_conditional_memory.py --run DIR --encoder-run DIR --output NEW_DIR [--epochs 2] [--interval 0.02]

--run = a finished NON-smoke run of scripts/hepth_conditional.py (the timing run): its config, examples and community partitions are
used as they are (stops when a partition is missing from its cache), and its reference models are loaded as in the run. Phases, each with its own peaks:
  start      before CUDA is used by this process (nvidia-smi, all programs) and just after the CUDA context and the models are loaded
  training   --epochs full epochs over every training batch, with the short-chain validation, exactly as in a run
  sampling   the run's own evaluation code (direct_pass of every reference, then conditional_pass with EVERY chain step, decoding
             variant and step diagnostic) on the largest batch by nodes and the largest by visible edges of each evaluated group,
             each together with the batch before it, so that what is left from one batch while the next starts is included.
             The other batches are not sampled: a sample of the run, not a guarantee of its peak.
Device use (total - free: every process, the CUDA context, the driver) is polled every --interval seconds by a thread; a shorter
peak can still be missed. A phase whose polling failed or gave no value is NOT MEASURED, and then so is the verdict (unless a measured
phase is already outside the limit). ``allocated`` is part of ``reserved``, and ``reserved`` is part of the device use: never add them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import tomllib

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hypstab.collection import hepth as H  # noqa: E402
from hypstab.collection import hepth_conditional as HC  # noqa: E402
from hypstab.collection import hepth_diffusion as HD  # noqa: E402
from hypstab.collection import hepth_encoder as HE  # noqa: E402

_spec = importlib.util.spec_from_file_location("hepth_diffusion_script", REPO_ROOT / "scripts" / "hepth_diffusion.py")
DS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DS)
ES = DS.ES
MB = 2**20


def nvidia_smi() -> str | None:
    """The driver's own numbers for the whole card, in MiB; None when the tool is missing."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv"], capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


class PhasePeaks:
    """Peaks per phase. ``device_used_mb_polled`` is None without a GPU, without a single valid reading, or when any reading of the
    phase failed (``poll_error`` says why): a failed measurement must never look like a small one."""

    def __init__(self, cuda: bool, interval: float):
        self.cuda, self.interval, self.phases = cuda, interval, {}

    def run(self, name: str, work):
        started, seen, errors, stop = time.time(), [], [], threading.Event()

        def poll() -> None:
            try:
                while not stop.is_set():
                    free, total = torch.cuda.mem_get_info()
                    if not 0 <= free <= total or total <= 0:
                        raise ValueError(f"impossible reading: free {free}, total {total}")
                    if total - free > 0:
                        seen.append(total - free) if not seen else seen.__setitem__(0, max(seen[0], total - free))
                        count[0] += 1
                    stop.wait(self.interval)
            except Exception as error:                                       # noqa: BLE001 - reported, the phase is not measured
                errors.append(f"{type(error).__name__}: {error}")

        count, thread = [0], None
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
            thread = threading.Thread(target=poll, daemon=True)
            thread.start()
        try:
            return work()
        finally:
            row = dict.fromkeys(("allocated_mb", "reserved_mb", "device_used_mb_polled", "polls", "poll_error"))
            if self.cuda:
                stop.set()
                thread.join()
                error = errors[0] if errors else None if count[0] else "no valid reading"
                row = {"allocated_mb": torch.cuda.max_memory_allocated() / MB, "reserved_mb": torch.cuda.max_memory_reserved() / MB,
                       "device_used_mb_polled": None if error else seen[0] / MB, "polls": count[0], "poll_error": error}
            self.phases[name] = {**row, "seconds": time.time() - started}


def judge(phases: dict[str, dict], limit_gb: float) -> tuple[str, float | None]:
    """(verdict, largest measured device use in MB). "within" needs a valid measurement of EVERY phase."""
    used = [p["device_used_mb_polled"] for p in phases.values()]
    measured = [u for u in used if u is not None]
    top = max(measured, default=None)
    if top is not None and top / 1024 > limit_gb:
        return "outside the limit", top
    return ("not measured" if not phases or len(measured) < len(used) else "within the limit"), top


def representative_examples(examples, max_nodes: int) -> tuple[list[list[int]], list[dict]]:
    """Spans of consecutive examples, each = the batch before + the largest batch (by nodes; by visible edges) of the run's own
    grouping. Batching a span again gives exactly those batches (checked)."""
    groups = [list(map(int, g)) for g in HE.batches(examples, np.arange(len(examples)), max_nodes)]
    nodes = [sum(len(examples[i].ex.nodes) for i in g) for g in groups]
    edges = [sum(len(examples[i].ex.edges) for i in g) for g in groups]
    spans, sizes = [], []
    for last in dict.fromkeys((int(np.argmax(nodes)), int(np.argmax(edges)))):
        taken = range(max(last - 1, 0), last + 1)
        span = [i for b in taken for i in groups[b]]
        again = HE.batches([examples[i] for i in span], np.arange(len(span)), max_nodes)
        if [[span[j] for j in g] for g in again] != [groups[b] for b in taken]:
            raise RuntimeError("the span does not reproduce the run's batches")
        spans.append(span)
        sizes += [{"batch": b, "of": len(groups), "examples": len(groups[b]), "nodes": nodes[b], "visible_edges": edges[b]} for b in taken]
    return spans, sizes


def require_cached(sets: dict, cache: HD.CommunityCache, rule: str, cfg, base, encoder_sha: str) -> None:
    missing = {name: sum(cache.get(HD.cache_key(e, rule, cfg.communities, base, encoder_sha)) is None for e in examples)
               for name, examples in sets.items()}
    if any(missing.values()):
        raise SystemExit(f"STOPPED: partitions missing from the run's cache: {missing}. The measurement must use the run's own partitions; "
                         f"nothing was computed")


def load_references(run_info: dict, rule: str) -> dict[str, tuple[dict, dict]]:
    """{method: (weights, config)} of the run's own --reference-run folders, checked by SHA-256."""
    out = {}
    for name, ref in run_info["reference_runs"].items():
        path = Path(ref["path"])
        file = path / f"denoiser_{rule}.pt"
        if not file.exists():
            raise SystemExit(f"STOPPED: the run's reference model {name} is not at {file} (run from the repository root)")
        if ES.file_sha256(file) != ref["denoiser_sha256"]:
            raise SystemExit(f"STOPPED: {file} is not the reference model the run used (SHA-256 differs)")
        out[name] = (torch.load(file, map_location="cpu", weights_only=True),
                     tomllib.loads((path / "config_diffusion.toml").read_text(encoding="utf-8")))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--encoder-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("--allow-smoke", action="store_true", help="tests only: a smoke run's batches are not representative")
    args = parser.parse_args()
    if args.epochs < 1 or args.interval <= 0:
        raise SystemExit("--epochs >= 1, --interval > 0")
    log = lambda m: print(m, flush=True)                                     # noqa: E731
    run, enc_run, out_dir = Path(args.run), Path(args.encoder_run), Path(args.output)
    if not (run / "summary.json").exists():
        raise SystemExit(f"{run} is not a finished run")
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; choose another --output")
    first = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if first["smoke"] and not args.allow_smoke:
        raise SystemExit(f"{run} is a smoke run: its batches are too small to be representative")
    before = nvidia_smi()                                                    # before this process touches CUDA
    log(f"nvidia-smi before: {before}")

    import dataclasses
    from hypstab.runinfo import git_info, library_versions, resolve_device
    from hypstab.training.autoencoder import build_autoencoder
    base = H.hepth_config_from_dict(tomllib.loads((run / "config_base.toml").read_text(encoding="utf-8")))
    full = HC.load_conditional_config(run / "config_diffusion.toml")
    cfg = dataclasses.replace(full, denoiser=dataclasses.replace(full.denoiser, max_epochs=args.epochs))      # only the length
    encoder_sha = ES.file_sha256(enc_run / "encoder.pt")
    if hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest() != first["data_sha256"] or \
            encoder_sha != first["encoder_run"]["encoder_sha256"]:
        raise SystemExit("the data file or the encoder differs from the run's")
    rule = cfg.communities.rules[0]
    reference_files = load_references(first, rule)
    cit = H.load_hepth(base.data)
    split = H.chronological_split(cit.month, base.split)
    small = lambda cap: min(5, cap) if first["smoke"] else cap                                           # noqa: E731
    tr = {"centre_cap": small(cfg.examples.train_max_centres_per_damage), **({"limit_windows": 3} if first["smoke"] else {})}
    va = {"centre_cap": small(cfg.examples.val_max_centres_per_damage), **({"limit_windows": 1} if first["smoke"] else {})}
    sets = {"train": HE.build_examples(cit, split, base, "train", **tr)[0],
            "validation": HE.build_examples(cit, split, base, "validation", **va)[0]}
    if base.encoder_training.holdout_val_series > 0:
        sets["holdout"] = HE.build_examples(cit, split, base, "validation", holdout=True, **va)[0]
    log("examples: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))

    require_cached(sets, HD.CommunityCache(run / f"communities_{rule}.pt"), rule, cfg, base, encoder_sha)
    out_dir.mkdir(parents=True)
    shutil.copy(run / f"communities_{rule}.pt", out_dir / f"communities_{rule}.pt")          # the run's folder is never written
    device = resolve_device(base.run.device)
    peaks, parts, loaded = PhasePeaks(device.type == "cuda", args.interval), {}, {}

    def load() -> None:
        model = build_autoencoder(sets["train"][0].features.shape[1], base).to(device)
        model.load_state_dict(torch.load(enc_run / "encoder.pt", map_location="cpu", weights_only=True))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        loaded["model"] = model

    peaks.run("start: context and encoder", load)
    model = loaded["model"]
    cache = HD.CommunityCache(out_dir / f"communities_{rule}.pt")
    peaks.run("communities", lambda: parts.update({name: HD.ensure_partitions(model, exs, rule, cfg, base, encoder_sha, cache, device, log)
                                                   for name, exs in sets.items()}))
    level = cfg.sampling.selection_level
    primary = [i for i, e in enumerate(sets["validation"]) if e.level == level]
    denoiser, _ = peaks.run(f"training: {args.epochs} epochs", lambda: HC.train_conditional(
        model, sets["train"], parts["train"], [sets["validation"][i] for i in primary], [parts["validation"][i] for i in primary], cfg,
        base, device, log))
    schedule, references, sizes = HC.schedule_of(cfg, base.geometry.curvature), {}, {}

    def load_reference_models() -> None:
        for name, (state, config) in reference_files.items():
            net = HD.build_denoiser(base.encoder.dim, cfg).to(device)
            net.load_state_dict(state)
            references[name] = (net.eval(), HC.direct_view(config, cfg))

    peaks.run("reference models", load_reference_models)

    def sample(group: str) -> None:
        spans, sizes[group] = representative_examples(sets[group], cfg.denoiser.batch_max_nodes)
        log(f"[{group}] {sizes[group]}")
        for span in spans:
            exs, ps = [sets[group][i] for i in span], [parts[group][i] for i in span]
            for name, (net, view) in references.items():
                HC.direct_pass(net, model, exs, ps, view, base, device, name)
            HC.conditional_pass(denoiser, model, exs, ps, cfg, base, device, cfg.sampling.noise_seed, True,
                                HC.StepDiagnostics(cfg, base, schedule) if group == "validation" else None, log, group)

    for group in [g for g in ("validation", "holdout") if g in sets]:
        peaks.run(f"sampling: {group}", lambda: sample(group))

    capacity = torch.cuda.mem_get_info()[1] / MB if device.type == "cuda" else None
    verdict, used = judge(peaks.phases, cfg.limits.gpu_gb)
    top = {k: max((p[k] for p in peaks.phases.values() if p[k] is not None), default=None) for k in ("allocated_mb", "reserved_mb")}
    failed = {name: p["poll_error"] for name, p in peaks.phases.items() if p["poll_error"]}
    report = {"purpose": "memory only; the network is thrown away, nothing here is a result about the method", "argv": sys.argv,
              "git": git_info(), "code_state": ES.code_state(), "versions": library_versions(), "measured_run": str(run),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "nvidia_smi_before": before,
              "nvidia_smi_after": nvidia_smi(), "capacity_mb_reported": capacity, "phases": peaks.phases,
              "largest": {**top, "device_used_mb_polled": used}, "phases_not_measured": failed, "reference_models": list(references),
              "sampling_batches": sizes, "training_batch_max_nodes": cfg.denoiser.batch_max_nodes, "chain_steps": schedule.timesteps,
              "limit_gpu_gb": cfg.limits.gpu_gb, "verdict": verdict,
              "free_at_the_peak_mb": capacity - used if used is not None and capacity is not None else None,
              "notes": ["allocated is part of reserved, reserved is part of the device use",
                        "device use beyond reserved is not attributed: CUDA context, driver and other programs are not separated",
                        "polling can miss a peak shorter than the interval; only the largest evaluation batches were sampled; a longer run can "
                        "still reach a higher peak"]}
    ES.atomic_write_text(out_dir / "memory.json", json.dumps(report, indent=2))
    show = lambda v: "not measured" if v is None else f"{v / 1024:.2f} GiB"                              # noqa: E731
    for name, p in peaks.phases.items():
        log(f"PEAK {name:<28} allocated {show(p['allocated_mb'])}, reserved {show(p['reserved_mb'])}, device use "
            f"{show(p['device_used_mb_polled'])} ({p['polls']} readings, {p['seconds']:.0f} s)")
    for name, error in failed.items():
        log(f"NOT MEASURED {name}: {error}")
    log(f"CAPACITY reported {show(capacity)}; largest device use {show(used)}; free at that moment {show(report['free_at_the_peak_mb'])}")
    log(f"VERDICT {verdict} ({cfg.limits.gpu_gb} GiB)")
    log(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
