"""DIAGNOSTIC of a finished HepTh conditional diffusion run: is the FIRST prediction (t = T-1, from noise) of its later saved epochs
good, and worse only after the chain? No training. It never chooses an epoch and never changes the run or its result.

Usage (from the repository root):
    python scripts/hepth_conditional_first_step.py --config configs/hypstab/hepth_first_step.toml --run DIR --encoder-run DIR
        --output NEW_DIR [--allow-smoke]

--run = a finished NON-smoke run of scripts/hepth_conditional.py. Its config, community partitions, weights and saved results are read,
never written. Validation windows only (the run's validation examples), never the test windows.

1. The validation examples are built again and must have the run's fingerprints (same damages, candidates, visible graph).
2. CHECK: the first step of the chosen epoch must reproduce the run's saved cond_one_step (same noise seed, same batches). If not, the
   script writes reproduction.json and STOPS before any other epoch is scored.
3. The first step of the chosen epoch and of every epoch of the config with the RESULT noise seed, per attack, next to the run's saved
   rows (encoder, Adamic-Adar, direct models, full chain). The full chain per attack exists for the chosen epoch only.
4. With the run's EPOCH-CHECK noise seed: first step and output of the short chain per attack, next to the pooled values of the short
   and the full chain that the run's epoch_check saved. The short chain must reproduce the saved value (else flagged).

READING. Exploratory, one training seed, epochs looked at on the validation examples themselves: the best of them is not an unbiased
estimate. A good first step with a worse chain is evidence about this run, not a proof of the cause nor that another training (variant
B) would help; a weak first step does not isolate one cause either.
Outputs: first_step.csv (every example), table.csv, reproduction.json, summary.json.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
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
from hypstab.config import ConfigError, _build  # noqa: E402

_spec = importlib.util.spec_from_file_location("hepth_conditional_memory_script", REPO_ROOT / "scripts" / "hepth_conditional_memory.py")
MS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MS)
ES = MS.ES
SAVED = ("encoder", "adamic_adar", "direct_combined", "direct_rank", "cond_diffusion", "cond_one_step")


@dataclass(frozen=True)
class ReproductionSection:
    max_recovery_difference: float
    min_same_repairs: float
    max_short_chain_difference: float

    def validate(self) -> None:
        if not all(0 <= v <= 1 for v in (self.max_recovery_difference, self.min_same_repairs, self.max_short_chain_difference)):
            raise ConfigError("reproduction: every value in [0, 1]")


@dataclass(frozen=True)
class FirstStepConfig:
    epochs: tuple[int, ...]
    reproduction: ReproductionSection

    def validate(self) -> None:
        self.reproduction.validate()
        if not self.epochs or min(self.epochs) < 0 or len(set(self.epochs)) != len(self.epochs):
            raise ConfigError("epochs: at least one, distinct, >= 0")


def config_from_dict(raw: dict) -> FirstStepConfig:
    config = _build(FirstStepConfig, raw, prefix="")
    config.validate()
    return config


@torch.no_grad()
def chain_scores(denoiser, model, examples, parts, cfg: HC.ConditionalConfig, base, device, noise_seed: int,
                 steps: list[int]) -> tuple[list, list]:
    """(candidate logits of the first prediction, of the last one) of a chain over ``steps``, batched as conditional_pass. The target
    is never computed."""
    schedule, out, info = HC.schedule_of(cfg, base.geometry.curvature), {}, {}
    if steps[0] != schedule.timesteps - 1:
        raise ValueError("the chain must start at the last noise step")
    denoiser.eval()
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = HD.batch_latents(model, examples, idx, parts, base, device, with_target=False)
        adj = HD.visible_block_adjacency(examples, idx, lat.offsets, device)
        final, first, _ = HC.reverse_chain(denoiser, lat, adj, HC.start_noise(examples, idx, lat, noise_seed), schedule, steps)
        HC._scores({"first": first, "final": final}, lat, examples, idx, model, base, out, info)
    return out["first"], out["final"]


def recovery(rows: list[dict], attack: str | None = None) -> float:
    """Realised hits / removed citations; both attacks together without ``attack``."""
    mine = [r for r in rows if attack is None or r["attack"] == attack]
    return sum(r["realised_hits"] for r in mine) / max(sum(r["m"] for r in mine), 1)


def named(rows: list[dict], method: str) -> list[dict]:
    return [{**r, "method": method} for r in rows]


def reproduction(new: list[dict], saved: list[dict], rule: ReproductionSection) -> dict:
    """Per attack: the same first step computed again against the run's saved one (rows of the primary level)."""
    both, per_attack = named(new, "new") + named(saved, "saved"), {}
    level = {r["level"] for r in both}
    if len(level) != 1:
        raise ValueError("reproduction: rows of one level only")
    similar = HD.repair_similarity(both, "new", "saved")                       # raises when the examples differ
    for attack in H.ATTACKS:
        a, b = recovery(new, attack), recovery(saved, attack)
        same = similar[f"{attack}|{next(iter(level))}"]["same_added_edges"]
        per_attack[attack] = {"new": a, "saved": b, "same_added_edges": same,
                              "ok": abs(a - b) <= rule.max_recovery_difference + 1e-12 and same >= rule.min_same_repairs}
    return {"ok": all(v["ok"] for v in per_attack.values()), "per_attack": per_attack}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--encoder-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-smoke", action="store_true", help="tests only")
    args = parser.parse_args()

    import pandas as pd
    from hypstab.runinfo import git_info, library_versions, resolve_device
    from hypstab.training.autoencoder import build_autoencoder
    log = lambda m: print(m, flush=True)                                     # noqa: E731
    started = time.time()
    run, enc_run, out_dir = Path(args.run), Path(args.encoder_run), Path(args.output)
    raw_text = Path(args.config).read_text(encoding="utf-8")
    check = config_from_dict(tomllib.loads(raw_text))
    if not (run / "summary.json").exists():
        raise SystemExit(f"{run} is not a finished run")
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; choose another --output")
    first = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if first["smoke"] and not args.allow_smoke:
        raise SystemExit(f"{run} is a smoke run")
    base = H.hepth_config_from_dict(tomllib.loads((run / "config_base.toml").read_text(encoding="utf-8")))
    cfg = HC.load_conditional_config(run / "config_diffusion.toml")
    encoder_sha = ES.file_sha256(enc_run / "encoder.pt")
    if hashlib.sha256(Path(base.data.edges_path).read_bytes()).hexdigest() != first["data_sha256"] or \
            encoder_sha != first["encoder_run"]["encoder_sha256"]:
        raise SystemExit("the data file or the encoder differs from the run's")
    rule, level = cfg.communities.rules[0], cfg.sampling.selection_level
    chosen = json.loads((run / "training.json").read_text(encoding="utf-8"))["best_epoch"]
    files = {chosen: run / f"denoiser_{rule}.pt",
             **{e: run / f"snapshot_epoch_{e}.pt" for e in check.epochs if e != chosen}}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"weights not found: {missing}")
    saved_rows = [r for name in ("baselines", "direct_combined", "direct_rank") if (run / "eval_parts" / f"validation__{name}.pt").exists()
                  for r in torch.load(run / "eval_parts" / f"validation__{name}.pt", weights_only=False)["value"]]
    saved_rows += torch.load(run / "eval_parts" / "validation__conditional.pt", weights_only=False)["value"]["rows"]
    saved_rows = [r for r in saved_rows if r["level"] == level and r["method"] in SAVED]
    if not any(r["method"] == "direct_combined" for r in saved_rows):
        raise SystemExit("the run has no direct_combined reference: nothing to compare with")

    # ---- 1. the run's own validation examples and partitions
    cit = H.load_hepth(base.data)
    split = H.chronological_split(cit.month, base.split)
    cap = cfg.examples.val_max_centres_per_damage
    kw = {"centre_cap": min(5, cap), "limit_windows": 1} if first["smoke"] else {"centre_cap": cap}
    examples = HE.build_examples(cit, split, base, "validation", **kw)[0]
    prints = pd.read_csv(run / "example_fingerprints.csv")
    old = prints[prints["group"] == "validation"].reset_index(drop=True)
    new = pd.DataFrame(HD.example_fingerprints(examples, "validation"))
    if not old.astype(str).equals(new[list(old.columns)].astype(str)):
        raise SystemExit("STOPPED: the examples are not the run's (fingerprints differ)")
    log(f"examples: {len(examples)} validation, fingerprints as in the run")
    device = resolve_device(base.run.device)
    model = build_autoencoder(examples[0].features.shape[1], base).to(device)
    model.load_state_dict(torch.load(enc_run / "encoder.pt", map_location="cpu", weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with tempfile.TemporaryDirectory() as tmp:                               # a copy: the run's folder is never written
        copy = Path(shutil.copy(run / f"communities_{rule}.pt", Path(tmp) / "communities.pt"))
        cache = HD.CommunityCache(copy)
        MS.require_cached({"validation": examples}, cache, rule, cfg, base, encoder_sha)
        parts = HD.ensure_partitions(model, examples, rule, cfg, base, encoder_sha, cache, device, log)
    at_level = [i for i, e in enumerate(examples) if e.level == level]
    primary, primary_parts = [examples[i] for i in at_level], [parts[i] for i in at_level]

    T, tie = cfg.diffusion.timesteps, base.encoder_training.tie_seed
    net = HD.build_denoiser(base.encoder.dim, cfg).to(device)

    def first_step(epoch: int) -> list[dict]:
        """The run's noise seed and batches (ALL validation levels, as the run scored them); rows of the primary level."""
        net.load_state_dict(torch.load(files[epoch], map_location="cpu", weights_only=True))
        scores = chain_scores(net, model, examples, parts, cfg, base, device, cfg.sampling.noise_seed, [T - 1])[0]
        return [r for r in HE.evaluate(examples, scores, tie, f"first_step_epoch_{epoch}") if r["level"] == level]

    # ---- 2. the saved first step of the chosen epoch must come out again
    out_dir.mkdir(parents=True)
    ES.atomic_write_text(out_dir / "config_first_step.toml", raw_text)
    rows = {chosen: first_step(chosen)}
    repeated = reproduction(rows[chosen], [r for r in saved_rows if r["method"] == "cond_one_step"], check.reproduction)
    ES.atomic_write_text(out_dir / "reproduction.json", json.dumps({"epoch": chosen, **repeated}, indent=2))
    for attack, v in repeated["per_attack"].items():
        log(f"REPRODUCTION epoch {chosen} {attack}: first step {v['new']:.4f}, saved {v['saved']:.4f}, same added edges "
            f"{v['same_added_edges']:.3f} -> {'ok' if v['ok'] else 'NOT REPRODUCED'}")
    if not repeated["ok"]:
        raise SystemExit("STOPPED: the saved first step was not reproduced; no other epoch was scored")

    # ---- 3. first step per epoch, result noise seed
    for epoch in sorted(set(files) - {chosen}):
        rows[epoch] = first_step(epoch)
        log(f"[first step] epoch {epoch} done, {time.time() - started:.0f} s")
    epochs = sorted(rows)
    everything = saved_rows + [r for e in epochs for r in rows[e]]
    methods = list(dict.fromkeys(r["method"] for r in everything if r["method"] != "cond_one_step"))
    table = [{"method": m, "epoch": next((e for e in epochs if m == f"first_step_epoch_{e}"), chosen if m == "cond_diffusion" else None),
              "noise_seed": cfg.sampling.noise_seed if m == "cond_diffusion" or m.startswith("first_step") else None, "attack": attack,
              "recovery_realised": recovery([r for r in everything if r["method"] == m], attack)} for m in methods for attack in H.ATTACKS]
    compared = {}
    for e in epochs:
        for other in ("direct_combined", "encoder"):
            blocks = HD.paired_bootstrap(everything, f"first_step_epoch_{e}", other, cfg.comparison)
            compared[f"first_step_epoch_{e} minus {other}"] = {
                key.split("|")[0]: HC.describe_difference(b, cfg.comparison.practical_margin) for key, b in blocks.items()}

    # ---- 4. first step and short chain, epoch-check noise seed, next to the run's epoch_check
    saved_check = {}
    if (run / "epoch_check.csv").exists():
        saved_check = {int(r["epoch"]): r for r in pd.read_csv(run / "epoch_check.csv").to_dict("records")}
    steps, chains = HC.chain_steps(T, cfg.epoch_choice.chain_steps), []
    for e in epochs:
        net.load_state_dict(torch.load(files[e], map_location="cpu", weights_only=True))
        a, b = (HE.evaluate(primary, s, tie, "x") for s in chain_scores(
            net, model, primary, primary_parts, cfg, base, device, cfg.epoch_choice.noise_seed, steps))
        old_row = saved_check.get(e)
        line = {"epoch": e, "noise_seed": cfg.epoch_choice.noise_seed, "short_chain_steps": len(steps)}
        for name, rs in (("first_step", a), ("short_chain", b)):
            line.update({f"{name}_{attack}": recovery(rs, attack) for attack in H.ATTACKS}, **{f"{name}_pooled": recovery(rs)})
        line["saved_short_chain_pooled"] = old_row and old_row["short_recovery_realised"]
        line["saved_full_chain_pooled"] = old_row and old_row["full_recovery_realised"]
        line["short_chain_reproduced"] = old_row and bool(
            abs(line["short_chain_pooled"] - old_row["short_recovery_realised"]) <= check.reproduction.max_short_chain_difference + 1e-12)
        chains.append(line)

    # ---- 5. outputs
    pd.DataFrame([{k: v for k, v in r.items() if k != "added_keys"} for e in epochs for r in rows[e]]).to_csv(
        out_dir / "first_step.csv", index=False)
    pd.DataFrame(table).to_csv(out_dir / "table.csv", index=False)
    summary = {"purpose": "diagnostic of a finished run; no epoch is chosen and the run's result does not change", "argv": sys.argv,
               "git": git_info(), "code_state": ES.code_state(), "versions": library_versions(), "device": str(device),
               "run": str(run), "run_commit": first["git"]["commit"], "chosen_epoch_of_the_run": chosen, "epochs": epochs,
               "weights_sha256": {str(e): ES.file_sha256(files[e]) for e in epochs}, "level": level, "examples": len(primary),
               "reproduction": repeated, "table": table, "comparisons": compared, "epoch_check_noise": chains,
               "seconds": time.time() - started,
               "notes": ["validation windows only; the test windows were not read for any score",
                         "several epochs looked at on the same validation examples: the best one is not an unbiased estimate",
                         "the full chain per attack exists for the chosen epoch only; for the others the run saved it pooled over both "
                         "attacks, with the epoch-check noise seed",
                         "neither outcome isolates one cause or shows that another training would help"]}
    ES.atomic_write_text(out_dir / "summary.json", json.dumps(summary, indent=2, default=float))
    log(f"RESULT NOISE SEED {cfg.sampling.noise_seed}, recovery realised at {level}")
    for m in methods:
        log(f"  {m:<24} " + ", ".join(f"{t['attack']} {t['recovery_realised']:.3f}" for t in table if t["method"] == m))
    for name, block in compared.items():
        for attack, v in block.items():
            log(f"DIFFERENCE {name} {attack}: {v['difference']:+.3f}, whole windows [{v['low']:+.3f}, {v['high']:+.3f}], higher in "
                f"{v['windows_higher']}/{v['windows']} -> {v['observed']}")
    show = lambda v: "not saved" if v is None else f"{v:.3f}"                                            # noqa: E731
    for c in chains:
        state = {None: "no saved value", True: "reproduced", False: "NOT REPRODUCED: do not read this line"}[c["short_chain_reproduced"]]
        log(f"EPOCH-CHECK NOISE epoch {c['epoch']}: first step " + " / ".join(f"{c[f'first_step_{a}']:.3f}" for a in H.ATTACKS)
            + f" (pooled {c['first_step_pooled']:.3f}), {len(steps)}-step chain " + " / ".join(f"{c[f'short_chain_{a}']:.3f}" for a in H.ATTACKS)
            + f" (pooled {c['short_chain_pooled']:.3f}, saved {show(c['saved_short_chain_pooled'])}: {state}), full chain saved pooled "
            f"{show(c['saved_full_chain_pooled'])}   [{' / '.join(H.ATTACKS)}]")
    log(f"done in {time.time() - started:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
