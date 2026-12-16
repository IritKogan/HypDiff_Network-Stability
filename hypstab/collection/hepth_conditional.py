"""HepTh conditional diffusion that starts from noise, trained with ranking + mse_weight * x0 MSE (plan 2026-12-16).

A VARIATION BASED ON HypDiff, not HypDiff's own process: radial_delta = 0 (so a_999 = 0.00635 instead of 0.392) and noise
also in the coordinates whose sign sgn(logmap0(community centre)) is 0.

TRAINING. One t ~ uniform{0..T-1} per example. x_t = a_t x0 + s_t n, x0 = the target encoding (visible graph + the
centre's removed citations) in the CONDITION's frame (communities, mean and std from the damaged graph only, as in
hepth_diffusion.py). x0_hat = f(x_t, c0, t | visible edges). Loss = hepth_diffusion's ranking loss + mse_weight * x0 MSE.
n = sgn |e| where sgn != 0 (folded, HypDiff), n = e where sgn = 0; e ~ N(0, 1). The same law in sampling.

SAMPLING. Starts at x_{T-1} = s_{T-1} n. It holds neither the target nor the condition's encoding, but its LAW depends on
the damaged graph through the signs. Then deterministic DDIM over the given steps; the result is x0_hat at t = 0. No clip and
no division by a_t. The target is never computed inside ``reverse_chain``; it is read only afterwards for measurements.

EPOCH CHOICE. A small-t input contains the target, so a loss averaged over t can be low without any use of the condition.
The best epoch is therefore the lowest validation combined loss of the OUTPUT OF A SHORT CHAIN from noise
(epoch_choice.chain_steps). Results always use every step. ``epoch_check`` compares the short and the full chain on a few
fixed epochs; it is reported and never changes the chosen epoch.

METHODS from one sampling pass ("cond_..."):
  cond_diffusion         the final output
  cond_one_step          the first prediction (t = T-1) of the same network and noise: what do the steps add?
  cond_centre_only       the final correction applied to the centre only; cond_others_only: to every other node only
  cond_model_sized_random_direction   MODEL-DEPENDENT DIAGNOSTIC, not an independent random baseline: the condition + a random
                         direction with the final correction's size at every node
The independent baselines stay the encoder and the random repair.
"""

from __future__ import annotations

import copy
import itertools
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path
import tomllib
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

from hypstab.collection import hepth as H
from hypstab.collection import hepth_diffusion as HD
from hypstab.collection import hepth_encoder as HE
from hypstab.config import ConfigError, _build
from hypstab.diffusion.schedule import DiffusionSchedule

SAMPLE_STREAM = 1201                # random streams of this module (other ids than hepth_diffusion / hepth_encoder)
DIRECTION_STREAM = 1202
FOLDED_VARIANCE = 1.0 - 2.0 / math.pi
SOURCES = ("target", "own", "condition")
METHODS = ("cond_diffusion", "cond_one_step", "cond_centre_only", "cond_others_only", "cond_model_sized_random_direction")


# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class ModelSection:
    loss: str                          # "ranking_plus_mse"
    mse_weight: float

    def validate(self) -> None:
        if self.loss != "ranking_plus_mse" or not (np.isfinite(self.mse_weight) and self.mse_weight > 0):
            raise ConfigError("model: loss = ranking_plus_mse with a finite mse_weight > 0")


@dataclass(frozen=True)
class DiffusionSection:
    timesteps: int
    radial_delta: float
    noise: str                         # "folded_gaussian": folded where the sign is non-zero, Gaussian where it is 0

    def validate(self) -> None:
        if self.noise != "folded_gaussian":
            raise ConfigError("diffusion.noise must be folded_gaussian")
        if self.radial_delta != 0:
            raise ConfigError("diffusion.radial_delta must be 0: the chain starts from noise alone")
        DiffusionSchedule(self.timesteps, self.radial_delta, 1.0)


@dataclass(frozen=True)
class ExamplesSection:
    train_max_centres_per_damage: int
    val_max_centres_per_damage: int

    def validate(self) -> None:
        if min(self.train_max_centres_per_damage, self.val_max_centres_per_damage) < 1:
            raise ConfigError("examples: centres per damage >= 1")


@dataclass(frozen=True)
class SamplingSection:
    selection_level: float             # the primary damage level
    noise_seed: int                    # the start noise of the results, fixed in advance
    extra_noise_seeds: tuple[int, ...]  # how much the result depends on the noise; none is ever selected

    def validate(self) -> None:
        seeds = (self.noise_seed, *self.extra_noise_seeds)
        if min(seeds) < 0 or len(set(seeds)) != len(seeds):
            raise ConfigError("sampling: distinct noise seeds >= 0")


@dataclass(frozen=True)
class EpochChoiceSection:
    chain_steps: int                   # short chain of the epoch criterion
    noise_seed: int
    check_epochs: tuple[int, ...]      # epochs whose short and full chains are compared (those reached; + the best one)

    def validate(self) -> None:
        if self.chain_steps < 2 or self.noise_seed < 0:
            raise ConfigError("epoch_choice: chain_steps >= 2, noise_seed >= 0")
        if any(e < 0 for e in self.check_epochs) or len(set(self.check_epochs)) != len(self.check_epochs):
            raise ConfigError("epoch_choice.check_epochs: distinct, >= 0")


@dataclass(frozen=True)
class DiagnosticsSection:
    steps: tuple[int, ...]
    t_ranges: tuple[int, ...]          # increasing edges; the training loss parts are recorded per range
    start_different_share: float       # report when the start's residual signal changes more repairs than this
    direction_seed: int

    def validate(self) -> None:
        if not self.steps or len(set(self.steps)) != len(self.steps) or min(self.steps) < 0:
            raise ConfigError("diagnostics.steps: distinct, >= 0")
        if len(self.t_ranges) < 2 or list(self.t_ranges) != sorted(set(self.t_ranges)) or self.t_ranges[0] != 0:
            raise ConfigError("diagnostics.t_ranges: increasing edges from 0")
        if not 0 <= self.start_different_share <= 1 or self.direction_seed < 0:
            raise ConfigError("diagnostics: start_different_share in [0, 1], direction_seed >= 0")


@dataclass(frozen=True)
class ComparisonSection:
    bootstrap_samples: int
    bootstrap_seed: int
    interval: float
    practical_margin: float            # 0.01 = one percentage point; a screening threshold, NOT a proof of equivalence

    def validate(self) -> None:
        if self.bootstrap_samples < 1 or self.bootstrap_seed < 0 or not 0 < self.interval < 1 or \
                not 0 <= self.practical_margin < 1:
            raise ConfigError("comparison: bootstrap_samples >= 1, seed >= 0, 0 < interval < 1, 0 <= practical_margin < 1")


@dataclass(frozen=True)
class LimitsSection:
    hours_per_seed: float
    gpu_gb: float
    full_run_epochs: int               # epoch limit of a full run; a timing run with fewer epochs is projected to it

    def validate(self) -> None:
        if min(self.hours_per_seed, self.gpu_gb, self.full_run_epochs) <= 0:
            raise ConfigError("limits > 0")


@dataclass(frozen=True)
class ConditionalConfig:
    model: ModelSection
    communities: HD.PilotCommunitiesSection
    diffusion: DiffusionSection
    denoiser: HD.PilotDenoiserSection
    examples: ExamplesSection
    sampling: SamplingSection
    epoch_choice: EpochChoiceSection
    diagnostics: DiagnosticsSection
    comparison: ComparisonSection
    limits: LimitsSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        T = self.diffusion.timesteps
        if len(self.communities.rules) != 1:
            raise ConfigError("communities.rules: exactly one rule")
        if self.denoiser.output != "residual":
            raise ConfigError("denoiser.output must be residual (as the direct model)")
        if self.epoch_choice.chain_steps > T or max(self.diagnostics.steps) >= T or self.diagnostics.t_ranges[-1] != T:
            raise ConfigError("chain_steps <= timesteps, diagnostics.steps < timesteps, t_ranges must end at timesteps")
        if T - 1 not in self.diagnostics.steps:
            raise ConfigError("diagnostics.steps must hold the first step (timesteps - 1): the start check needs it")

    def check_against(self, base: H.HepthConfig) -> None:
        if self.sampling.selection_level != base.encoder_training.primary_level:
            raise ConfigError("sampling.selection_level must be the encoder run's primary level")
        if self.examples.train_max_centres_per_damage > base.encoder_training.max_centres_per_damage or \
                self.examples.val_max_centres_per_damage > base.encoder_training.val_max_centres_per_damage:
            raise ConfigError("examples: centres per damage cannot exceed the encoder run's")


def conditional_config_from_dict(raw: dict) -> ConditionalConfig:
    config = _build(ConditionalConfig, raw, prefix="")
    config.validate()
    return config


def load_conditional_config(path: str | Path) -> ConditionalConfig:
    return conditional_config_from_dict(tomllib.loads(Path(path).read_text(encoding="utf-8")))


def schedule_of(cfg: ConditionalConfig, curvature: float) -> DiffusionSchedule:
    return DiffusionSchedule(cfg.diffusion.timesteps, cfg.diffusion.radial_delta, curvature)


# --------------------------------------------------------------------------- noise and chain


def shape_noise(e: Tensor, signs: Tensor) -> Tensor:
    """Folded noise sgn |e| where the sign is non-zero, e itself where it is 0: every coordinate gets noise."""
    return torch.where(signs != 0, e.abs() * signs, e)


def example_seed(seed: int, stream: int, e: HE.Example) -> int:
    return int(np.random.SeedSequence([seed, stream, e.window, H.ATTACKS.index(e.attack), e.series,
                                       int(round(e.level * 1000)), int(e.ex.centre)]).generate_state(1)[0])


def normal_per_example(examples, idx, lat: HD.BatchLatents, seed: int, stream: int) -> Tensor:
    """N(0, 1) per coordinate; an example's values depend on the seed and its identity only, not on the batch."""
    dim = lat.c0.shape[1]
    return torch.cat([torch.randn((len(examples[i].ex.nodes), dim),
                                  generator=torch.Generator().manual_seed(example_seed(seed, stream, examples[i])))
                      for i in idx]).to(lat.c0.device, lat.c0.dtype)


def start_noise(examples, idx, lat: HD.BatchLatents, seed: int) -> Tensor:
    return shape_noise(normal_per_example(examples, idx, lat, seed, SAMPLE_STREAM), lat.signs)


def chain_steps(timesteps: int, count: int) -> list[int]:
    """``count`` evenly spaced steps from timesteps - 1 down to 0, both included."""
    if not 1 <= count <= timesteps:
        raise ValueError("1 <= count <= timesteps")
    if count == 1:
        return [timesteps - 1]
    return [int(x) for x in np.round(np.linspace(timesteps - 1, 0, count)).astype(int)]


def at(schedule: DiffusionSchedule, step: int) -> tuple[float, float]:
    return float(schedule.signal[step]), float(schedule.noise[step])


def predict(denoiser, x_t: Tensor, lat: HD.BatchLatents, step: int, schedule, adjacency) -> Tensor:
    t = torch.full((x_t.shape[0],), step / schedule.timesteps, device=x_t.device, dtype=x_t.dtype)
    return denoiser(x_t, lat.c0, t, adjacency)


@torch.no_grad()
def reverse_chain(denoiser, lat: HD.BatchLatents, adjacency, noise: Tensor, schedule: DiffusionSchedule,
                  steps: list[int], keep: tuple[int, ...] = ()) -> tuple[Tensor, Tensor, dict[int, tuple[Tensor, Tensor]]]:
    """Deterministic DDIM from s * noise. Returns (final x0_hat, first x0_hat, {step: (x_t, x0_hat)} on the CPU for the
    steps in ``keep``). ``lat`` must come without a target."""
    if lat.x0 is not None:
        raise ValueError("the chain must not be given the target")
    x_t = at(schedule, steps[0])[1] * noise
    first, kept = None, {}
    for i, step in enumerate(steps):
        x0_hat = predict(denoiser, x_t, lat, step, schedule, adjacency)
        if first is None:
            first = x0_hat
        if step in keep:
            kept[step] = (x_t.cpu(), x0_hat.cpu())
        if i + 1 < len(steps):
            a, s = at(schedule, step)
            a_next, s_next = at(schedule, steps[i + 1])
            x_t = a_next * x0_hat + s_next * (x_t - a * x0_hat) / s
    if not torch.isfinite(x0_hat).all():
        raise RuntimeError("non-finite output of the reverse chain")
    return x0_hat, first, kept


# --------------------------------------------------------------------------- training


def training_loss(denoiser, model, examples, idx, parts, cfg: ConditionalConfig, base, schedule, t_rng, generator,
                  device) -> tuple[Tensor, list[dict]]:
    """(batch loss, per-example records: t, ranking loss, x0 MSE over all nodes / the centre)."""
    lat = HD.batch_latents(model, examples, idx, parts, base, device, with_target=True)
    t = t_rng.integers(0, schedule.timesteps, size=len(idx))
    t_node = torch.as_tensor(HD.per_node(t, lat.offsets), device=device)
    a, s = schedule.coefficients(t_node, lat.x0.dtype)
    e = torch.randn(lat.x0.shape, generator=generator, dtype=torch.float32).to(device, lat.x0.dtype)
    x_t = a * lat.x0 + s * shape_noise(e, lat.signs)
    pred = denoiser(x_t, lat.c0, t_node.to(lat.x0.dtype) / schedule.timesteps,
                    HD.visible_block_adjacency(examples, idx, lat.offsets, device))
    logits = HD.batch_logits(HD.to_ball(pred, lat, base), model, examples, idx, lat.offsets)
    rank = torch.stack([HD.example_ranking_loss(x, examples[i].ex.label) for x, i in zip(logits, idx)])
    sq = (pred - lat.x0) ** 2
    with torch.no_grad():
        per_node = sq.mean(dim=1).cpu().numpy()
        r = rank.detach().cpu().numpy()
    records = [{"t": int(t[j]), "rank": float(r[j]), "mse_all": float(per_node[lat.offsets[j]:lat.offsets[j + 1]].mean()),
                "mse_centre": float(per_node[lat.offsets[j] + examples[i].ex.centre_local])} for j, i in enumerate(idx)]
    return rank.mean() + cfg.model.mse_weight * sq.mean(), records


def by_t_range(records: list[dict], edges: tuple[int, ...]) -> dict[str, float]:
    out = {}
    for lo, hi in zip(edges, edges[1:]):
        rs = [r for r in records if lo <= r["t"] < hi]
        for key in ("rank", "mse_all", "mse_centre"):
            out[f"train_{key}_t{lo}_{hi - 1}"] = float(np.mean([r[key] for r in rs])) if rs else float("nan")
    return out


@torch.no_grad()
def chain_validation(denoiser, model, examples, parts, cfg: ConditionalConfig, base, schedule, device,
                     count: int) -> dict[str, float]:
    """Output of a ``count``-step chain from noise: the direct model's criterion (ranking + w * MSE, both over the
    rankable examples) and, reported only, the recovery over all examples and the centre's MSE."""
    denoiser.eval()
    rank, sums, scores = [], {"all": [0.0, 0], "centre": [0.0, 0]}, [None] * len(examples)
    steps = chain_steps(schedule.timesteps, count)
    for idx in HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes):
        lat = HD.batch_latents(model, examples, idx, parts, base, device, with_target=False)
        adj = HD.visible_block_adjacency(examples, idx, lat.offsets, device)
        noise = start_noise(examples, idx, lat, cfg.epoch_choice.noise_seed)
        final, _, _ = reverse_chain(denoiser, lat, adj, noise, schedule, steps)
        HD._decode(final, final, lat, examples, idx, model, base, scores, [None] * len(examples))
        x0 = HD.batch_latents(model, examples, idx, parts, base, device, with_target=True).x0      # measured afterwards
        sq = ((final - x0) ** 2).sum(dim=1).cpu().numpy()
        for j, i in enumerate(idx):
            if HD.rankable(examples[i]):
                rank.append(float(HD.example_ranking_loss(torch.as_tensor(scores[i]), examples[i].ex.label)))
                sl = slice(lat.offsets[j], lat.offsets[j + 1])
                sums["all"][0] += float(sq[sl].sum())
                sums["all"][1] += (sl.stop - sl.start) * final.shape[1]
                sums["centre"][0] += float(sq[lat.offsets[j] + examples[i].ex.centre_local])
                sums["centre"][1] += final.shape[1]
    if not rank:
        raise ValueError("no validation example can enter the ranking loss")
    rows = HE.evaluate(examples, scores, base.encoder_training.tie_seed, "x")
    removed = max(sum(r["m"] for r in rows), 1)
    r, mse = float(np.mean(rank)), sums["all"][0] / sums["all"][1]
    return {"loss": r + cfg.model.mse_weight * mse, "rank": r, "mse_all": mse, "mse_centre": sums["centre"][0] / sums["centre"][1],
            "recovery_realised": sum(x["realised_hits"] for x in rows) / removed,
            "recovery_expected": sum(x["expected_hits"] for x in rows) / removed}


def train_conditional(model, train_ex, train_parts, val_ex, val_parts, cfg: ConditionalConfig, base: H.HepthConfig, device,
                      log=print, checkpoint_path=None, resume: bool = False, snapshot_dir: Path | None = None, meter=None):
    """As hepth_diffusion.train_denoiser (same initial weights for the same seed, same rankable examples, optimiser and
    patience), with a random t and noise per example and the epoch criterion of ``chain_validation``."""
    d, code = cfg.denoiser, H.COMMUNITY_RULES.index(cfg.communities.rules[0])
    schedule = schedule_of(cfg, base.geometry.curvature)
    torch.manual_seed(int(np.random.SeedSequence([d.seed, code]).generate_state(1)[0]))
    t_rng = np.random.default_rng([d.seed, HD.T_STREAM, code])
    order_rng = np.random.default_rng([d.seed, HE.ORDER_STREAM, code])
    generator = torch.Generator().manual_seed(int(np.random.SeedSequence([d.seed, HD.NOISE_STREAM, code]).generate_state(1)[0]))
    usable = np.array([i for i, e in enumerate(train_ex) if HD.rankable(e)], dtype=np.int64)
    if not len(usable):
        raise ValueError("no training example can enter the loss")
    denoiser = HD.build_denoiser(base.encoder.dim, cfg).to(device)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=d.learning_rate)
    history, best, best_epoch, best_state, first = [], np.inf, -1, None, 0
    if resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        denoiser.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch, best_state = state["history"], state["best"], state["best_epoch"], state["best_state"]
        t_rng.bit_generator.state, order_rng.bit_generator.state = state["t_rng"], state["order_rng"]
        generator.set_state(state["generator"])
        if meter is not None:
            meter.merge(state["peaks"])                      # what was measured before the interruption
        first = state["epoch"] + 1
        log(f"[train] resumed after epoch {state['epoch']}")
    for epoch in range(first, d.max_epochs):
        if best_epoch >= 0 and epoch - best_epoch > d.patience:          # ``patience`` epochs without improvement are allowed,
            break                                                        # as the direct model: best_epoch + 1 + patience in all
        denoiser.train()
        started, losses, records = time.time(), [], []
        for idx in HE.batches(train_ex, order_rng.permutation(usable), d.batch_max_nodes):
            optimizer.zero_grad()
            loss, recs = training_loss(denoiser, model, train_ex, idx, train_parts, cfg, base, schedule, t_rng, generator, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in denoiser.parameters() if p.grad is not None):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            if d.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(denoiser.parameters(), d.grad_clip_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
            records += recs
        train_seconds = time.time() - started
        val = chain_validation(denoiser, model, val_ex, val_parts, cfg, base, schedule, device, cfg.epoch_choice.chain_steps)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **by_t_range(records, cfg.diagnostics.t_ranges),
                        **{f"val_chain_{k}": v for k, v in val.items()}, "train_seconds": train_seconds,
                        "seconds": time.time() - started})
        log(f"[train] epoch {epoch} loss {history[-1]['train_loss']:.5f} | validation, {cfg.epoch_choice.chain_steps}-step chain "
            f"from noise: {val['loss']:.5f} = rank {val['rank']:.5f} + {cfg.model.mse_weight:g} * MSE {val['mse_all']:.5f} "
            f"(centre MSE {val['mse_centre']:.4f}) | recovery realised {val['recovery_realised']:.4f} "
            f"({train_seconds:.0f} + {history[-1]['seconds'] - train_seconds:.0f} s)")
        if meter is not None:
            meter.sample()
        if val["loss"] < best:
            best, best_epoch, best_state = val["loss"], epoch, copy.deepcopy(denoiser.state_dict())
        if snapshot_dir is not None and epoch in cfg.epoch_choice.check_epochs:
            HD._save_atomic(denoiser.state_dict(), Path(snapshot_dir) / f"snapshot_epoch_{epoch}.pt")
        if checkpoint_path is not None:
            HD._save_atomic({"epoch": epoch, "model": denoiser.state_dict(), "optimizer": optimizer.state_dict(),
                             "history": history, "best": best, "best_epoch": best_epoch, "best_state": best_state,
                             "t_rng": t_rng.bit_generator.state, "order_rng": order_rng.bit_generator.state,
                             "generator": generator.get_state(), "peaks": dict(meter.peak) if meter is not None else {}},
                            checkpoint_path)
    denoiser.load_state_dict(best_state)
    denoiser.eval()
    return denoiser, {"history": history, "best_epoch": best_epoch, "best_val_loss": best, "epochs_run": len(history),
                      "epoch_selected_by": f"lowest validation combined loss of the output of a {cfg.epoch_choice.chain_steps}"
                                           f"-step chain from noise, rankable examples at the primary level (NOT the recovery)",
                      "ranking_examples": {"train": HD.ranking_exclusions(train_ex),
                                           "validation_primary_level": HD.ranking_exclusions(val_ex)},
                      "early_stopped": len(history) < d.max_epochs}


def epoch_check(states: dict[int, dict], model, examples, parts, cfg: ConditionalConfig, base, device, log=print) -> dict:
    """Short versus full chain on a few fixed epochs: loss and recovery of both, and how many epoch pairs both chains put in
    the same order, in the opposite order, or cannot tell apart (ties, counted separately). Reported; the chosen epoch never changes because of it."""
    schedule, table = schedule_of(cfg, base.geometry.curvature), []
    net = HD.build_denoiser(base.encoder.dim, cfg).to(device)
    for epoch in sorted(states):
        net.load_state_dict(states[epoch])
        row = {"epoch": epoch}
        for name, count in (("short", cfg.epoch_choice.chain_steps), ("full", schedule.timesteps)):
            started = time.time()
            v = chain_validation(net, model, examples, parts, cfg, base, schedule, device, count)
            row.update({f"{name}_{k}": x for k, x in v.items()}, **{f"{name}_seconds": time.time() - started})
        table.append(row)
        log(f"[epoch check] epoch {epoch}: loss short {row['short_loss']:.4f} / full {row['full_loss']:.4f}, recovery realised "
            f"short {row['short_recovery_realised']:.4f} / full {row['full_recovery_realised']:.4f}")
    pairs = list(itertools.combinations(table, 2))

    def order(x: str, y: str, sign: int) -> dict[str, int]:
        """Epoch pairs by how x and y order them (sign -1: a low x should go with a high y). A tie is NOT agreement."""
        out = dict.fromkeys(("same_order", "opposite_order", "tied_in_short_only", "tied_in_full_only", "tied_in_both"), 0)
        for p, q in pairs:
            dx, dy = sign * (p[x] - q[x]), p[y] - q[y]
            out["tied_in_both" if dx == 0 and dy == 0 else "tied_in_short_only" if dx == 0 else "tied_in_full_only" if dy == 0
                else "same_order" if dx * dy > 0 else "opposite_order"] += 1
        return out

    best = lambda key, pick: pick(table, key=lambda r: r[key])["epoch"] if table else None                 # noqa: E731
    return {"table": table, "pairs": len(pairs), "short_loss_vs_full_loss": order("short_loss", "full_loss", 1),
            "short_loss_vs_full_recovery": order("short_loss", "full_recovery_realised", -1),
            "best_among_checked_epochs": {"short_loss": best("short_loss", min), "full_loss": best("full_loss", min),
                                          "full_recovery": best("full_recovery_realised", max)},
            "note": "only the checked epochs were scored with the full chain; a better epoch may exist outside them"}


# --------------------------------------------------------------------------- scores


def only_on(x0_hat: Tensor, lat: HD.BatchLatents, examples, idx, centre: bool) -> Tensor:
    """The correction applied to the centres only (centre = True) or to every other node only; the condition elsewhere."""
    mask = torch.zeros(x0_hat.shape[0], 1, dtype=torch.bool, device=x0_hat.device)
    mask[torch.as_tensor([int(lat.offsets[j]) + examples[i].ex.centre_local for j, i in enumerate(idx)], device=x0_hat.device)] = True
    return torch.where(mask if centre else ~mask, x0_hat, lat.c0)


def model_sized_random_direction(x0_hat: Tensor, lat: HD.BatchLatents, normal: Tensor) -> Tensor:
    size = (x0_hat - lat.c0).norm(dim=1, keepdim=True)
    return lat.c0 + size * normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _scores(preds: dict[str, Tensor], lat, examples, idx, model, base, out: dict, info: dict) -> None:
    for name, x in preds.items():
        if name not in out:
            out[name], info[name] = [None] * len(examples), [None] * len(examples)
        HD._decode(x, x, lat, examples, idx, model, base, out[name], info[name])


def direct_view(reference_config: dict, cfg: ConditionalConfig) -> SimpleNamespace:
    """What hepth_diffusion.direct_input / build_denoiser read, for a finished direct run."""
    return SimpleNamespace(denoiser=cfg.denoiser, model=SimpleNamespace(direct_t=reference_config["model"]["direct_t"]),
                           diffusion=SimpleNamespace(timesteps=reference_config["diffusion"]["timesteps"]))


@torch.no_grad()
def direct_pass(denoiser, model, examples, parts, view, base, device, name: str) -> dict[str, tuple[list, list]]:
    """A finished direct model: its own output, and its correction on the centre only / on the other nodes only."""
    out, info = {}, {}
    denoiser.eval()
    for idx in HE.batches(examples, np.arange(len(examples)), view.denoiser.batch_max_nodes):
        lat = HD.batch_latents(model, examples, idx, parts, base, device, with_target=False)
        x_in, t_norm = HD.direct_input(lat, view)
        x = denoiser(x_in, lat.c0, t_norm, HD.visible_block_adjacency(examples, idx, lat.offsets, device))
        _scores({name: x, f"{name}_centre_only": only_on(x, lat, examples, idx, True),
                 f"{name}_others_only": only_on(x, lat, examples, idx, False)}, lat, examples, idx, model, base, out, info)
    return {k: (out[k], info[k]) for k in out}


class StepDiagnostics:
    """What happens along the chain, per attack, for the examples of the primary level: at each chosen step the network's
    prediction from three inputs built with the SAME start noise n: target (a x0 + s n, as in training), own (the chain's
    state) and condition (a c0 + s n). Uses the hidden edges; never an input of the chain. DESCRIPTIVE: a gap alone does not
    prove that a state left the training distribution, nor why a chain does well or badly.

    gap_rms_<set>              rms of (own state - training state with the same n)
    gap_over_noise_<set>       the same per coordinate in units of the noise's standard deviation (folded: 0.603 s)
    wrong_side_share_<set>     share of the folded coordinates whose implied noise (x_t - a x0) / s has the opposite sign of
                               the folded noise: values training never shows for this target (0 for real training states)
    """

    def __init__(self, cfg: ConditionalConfig, base, schedule):
        self.cfg, self.base, self.schedule = cfg, base, schedule
        self.sums: dict = {}
        self.scores: dict = {}
        self.examples: list[HE.Example] = []
        self.start: list[dict] = []

    def _add(self, key, name, value, count) -> None:
        cell = self.sums.setdefault(key, {}).setdefault(name, [0.0, 0])
        cell[0] += float(value)
        cell[1] += int(count)

    @torch.no_grad()
    def batch(self, denoiser, model, examples, idx, parts, noise: Tensor, adjacency, kept: dict, device) -> None:
        level = self.cfg.sampling.selection_level
        wanted = [j for j, i in enumerate(idx) if examples[i].level == level]
        if not wanted:
            return
        lat = HD.batch_latents(model, examples, idx, parts, self.base, device, with_target=True)
        v = torch.where(lat.signs != 0, FOLDED_VARIANCE, 1.0)
        position = len(self.examples)
        self.examples += [examples[idx[j]] for j in wanted]
        local = {j: {n: torch.as_tensor(r, dtype=torch.long, device=device) for n, r in HD.node_sets(
            examples, [idx[j]], np.array([0, lat.offsets[j + 1] - lat.offsets[j]])).items()} for j in wanted}
        for step, (own_x, own_pred) in kept.items():
            a, s = at(self.schedule, step)
            train_x = a * lat.x0 + s * noise
            states = {"target": train_x, "own": own_x.to(device), "condition": a * lat.c0 + s * noise}
            for source, x_t in states.items():
                pred = own_pred.to(device) if source == "own" else predict(denoiser, x_t, lat, step, self.schedule, adjacency)
                points = HD.to_ball(pred, lat, self.base)
                values = {"mse": (pred - lat.x0) ** 2, "correction": (pred - lat.c0) ** 2, "gap2": (x_t - train_x) ** 2,
                          "gap_noise2": (x_t - train_x) ** 2 / (s * s * v)}
                wrong = ((x_t - a * lat.x0) / s * lat.signs < -1e-3) & (lat.signs != 0)
                for p, j in enumerate(wanted):
                    e, sl = examples[idx[j]], slice(lat.offsets[j], lat.offsets[j + 1])
                    key = (step, source, e.attack)
                    for name, r in local[j].items():
                        for kind, val in values.items():
                            block = val[sl][r]
                            self._add(key, f"{kind}_{name}", block.sum(), block.numel())
                        self._add(key, f"wrong_{name}", wrong[sl][r].sum(), (lat.signs[sl][r] != 0).sum())
                    pairs = torch.as_tensor(e.ex.candidates.astype(np.int64) + lat.offsets[j], device=device)
                    logit = model.edge_logits(points, pairs).cpu() if len(pairs) else torch.zeros(0)
                    self.scores.setdefault((step, source), {})[position + p] = logit.numpy().astype(np.float64)
                    if HD.rankable(e):
                        self._add(key, "rank", HD.example_ranking_loss(logit.double(), e.ex.label), 1)
        a = at(self.schedule, self.schedule.timesteps - 1)[0]
        s = at(self.schedule, self.schedule.timesteps - 1)[1]
        for j in wanted:
            sl = slice(lat.offsets[j], lat.offsets[j + 1])
            row = HD.describe(examples[idx[j]])
            for name, r in local[j].items():
                unit = a * a / (s * s * v[sl][r])
                row[f"answer_signal_{name}"] = float((unit * (lat.x0[sl][r] - lat.c0[sl][r]) ** 2).sum())
                row[f"total_signal_{name}"] = float((unit * lat.x0[sl][r] ** 2).sum())
            self.start.append(row)

    def finish(self) -> dict:
        """{"steps": rows, "start": per-example residual signal of the first step, "start_check": ...}."""
        tie, rows, repairs = self.base.encoder_training.tie_seed, [], {}
        for (step, source), by_example in self.scores.items():
            ev = HE.evaluate(self.examples, [by_example[i] for i in range(len(self.examples))], tie, source)
            repairs[step, source] = ev
            for attack in H.ATTACKS:
                rs = [r for r in ev if r["attack"] == attack]
                if not rs:
                    continue
                cells = self.sums[step, source, attack]
                ratio = lambda n: cells[n][0] / cells[n][1] if n in cells and cells[n][1] else float("nan")     # noqa: E731
                row = {"step": step, "source": source, "attack": attack, "examples": len(rs),
                       "recovery_realised": sum(r["realised_hits"] for r in rs) / max(sum(r["m"] for r in rs), 1),
                       "rank_loss": ratio("rank")}
                for name in HD.NODE_SETS:
                    row.update({f"x0_mse_{name}": ratio(f"mse_{name}"), f"correction_{name}": ratio(f"correction_{name}"),
                                f"gap_rms_{name}": math.sqrt(ratio(f"gap2_{name}")),
                                f"gap_over_noise_{name}": math.sqrt(ratio(f"gap_noise2_{name}")),
                                f"wrong_side_share_{name}": ratio(f"wrong_{name}")})
                rows.append(row)
        first = self.schedule.timesteps - 1
        different = {}
        for other in ("target", "condition"):
            pairs = [(x, y) for x, y in zip(repairs[first, "own"], repairs[first, other]) if x["k"] > 0]
            different[other] = float(np.mean([set(x["added_keys"]) != set(y["added_keys"]) for x, y in pairs])) if pairs \
                else float("nan")
        limit = self.cfg.diagnostics.start_different_share
        check = {"first_prediction_repairs_different_from_pure_noise_start": different, "limit": limit,
                 "exceeds_limit": bool(different["target"] > limit),
                 "median_signal": {k: float(np.median([r[k] for r in self.start])) for k in self.start[0]
                                   if k.startswith(("answer_signal", "total_signal"))},
                 "max_answer_signal_all": float(max(r["answer_signal_all"] for r in self.start)),
                 "note": "signal = sum over coordinates of (a_T-1 * value)^2 / noise variance; answer = x0 - c0, total = x0"}
        return {"steps": sorted(rows, key=lambda r: (-r["step"], r["source"], r["attack"])), "start": self.start,
                "start_check": check}


@torch.no_grad()
def conditional_pass(denoiser, model, examples, parts, cfg: ConditionalConfig, base, device, noise_seed: int,
                     variants: bool = True, diagnostics: StepDiagnostics | None = None, log=print, label: str = "",
                     meter=None) -> dict[str, tuple[list, list]]:
    """Every step of the chain for every example. {method: (candidate logits, correction sizes)}; only cond_diffusion
    without ``variants``."""
    schedule = schedule_of(cfg, base.geometry.curvature)
    steps = chain_steps(schedule.timesteps, schedule.timesteps)
    keep = tuple(cfg.diagnostics.steps) if diagnostics is not None else ()
    out, info, started = {}, {}, time.time()
    denoiser.eval()
    groups = HE.batches(examples, np.arange(len(examples)), cfg.denoiser.batch_max_nodes)
    for b, idx in enumerate(groups):
        lat = HD.batch_latents(model, examples, idx, parts, base, device, with_target=False)
        adj = HD.visible_block_adjacency(examples, idx, lat.offsets, device)
        noise = start_noise(examples, idx, lat, noise_seed)
        final, first, kept = reverse_chain(denoiser, lat, adj, noise, schedule, steps, keep)
        preds = {"cond_diffusion": final}
        if variants:
            normal = normal_per_example(examples, idx, lat, cfg.diagnostics.direction_seed, DIRECTION_STREAM)
            preds.update({"cond_one_step": first, "cond_centre_only": only_on(final, lat, examples, idx, True),
                          "cond_others_only": only_on(final, lat, examples, idx, False),
                          "cond_model_sized_random_direction": model_sized_random_direction(final, lat, normal)})
        _scores(preds, lat, examples, idx, model, base, out, info)
        if diagnostics is not None:
            diagnostics.batch(denoiser, model, examples, idx, parts, noise, adj, kept, device)
        if meter is not None:
            meter.sample()
        if (b + 1) % 10 == 0 or b + 1 == len(groups):
            log(f"[sample {label}] batch {b + 1}/{len(groups)}, {time.time() - started:.0f} s")
    return {k: (out[k], info[k]) for k in out}


# --------------------------------------------------------------------------- cost


def merge_peaks(a: dict, b: dict) -> dict:
    """Largest value per meter; None = not measured."""
    out = {}
    for key in {**a, **b}:
        seen = [x[key] for x in (a, b) if x.get(key) is not None]
        out[key] = max(seen) if seen else None
    return out


def cost_report(epoch_seconds: list[float], evaluation: dict[str, float], extras: dict[str, float], peaks: dict,
                cfg: ConditionalConfig, smoke: bool) -> dict:
    """MEASURED time of this run, and separately the PROJECTION to a full run: mean seconds per epoch times patience + 1
    (the earliest possible stop) up to limits.full_run_epochs, plus the measured evaluation. The epoch check and the extra
    noise seeds are listed on their own. No projection from a smoke run (fewer examples). Verdicts are against the limits;
    memory without a GPU measurement is "not measured", never "within"."""
    limit, mean = cfg.limits, float(np.mean(epoch_seconds))
    sampling, hour = sum(evaluation.values()), 3600.0
    out = {"measured": {"epochs": len(epoch_seconds), "mean_seconds_per_epoch": mean, "training_hours": sum(epoch_seconds) / hour,
                        "evaluation_hours": sampling / hour, "evaluation_seconds": dict(evaluation),
                        "counted_hours": (sum(epoch_seconds) + sampling) / hour,
                        "not_counted_extras_hours": {k: v / hour for k, v in extras.items()}},
           "peaks": dict(peaks)}
    if smoke:
        out["projection_full_run"], out["time"] = None, "no projection from a smoke run"
    else:
        low, high = ((n * mean + sampling) / hour for n in (min(cfg.denoiser.patience + 1, limit.full_run_epochs), limit.full_run_epochs))
        out["projection_full_run"] = {
            "epochs_from": min(cfg.denoiser.patience + 1, limit.full_run_epochs), "epochs_to": limit.full_run_epochs,
            "hours_from": low, "hours_to": high,
            "note": "an estimate from this run's mean epoch; the real length depends on early stopping"}
        out["time"] = "within the limit" if high <= limit.hours_per_seed else "outside the limit" if low > limit.hours_per_seed \
            else "depends on early stopping"
    used = [peaks[k] for k in ("reserved_mb", "device_used_mb_sampled") if peaks.get(k) is not None]
    out["gpu_memory"] = "not measured" if not used else \
        "within the limit" if max(used) / 1024 <= limit.gpu_gb else "outside the limit"
    out["limits"] = {"hours_per_seed": limit.hours_per_seed, "gpu_gb": limit.gpu_gb}
    return out


# --------------------------------------------------------------------------- reading the result


def describe_difference(block: dict, margin: float) -> dict:
    """One seed, one attack: where the realised difference and its whole-window interval lie. Words for a SAMPLE:
      above_zero               the interval is above 0
      within_practical_margin  not above_zero, observed difference >= -margin. NOT a proof that the methods are equivalent
      below_practical_margin   observed difference < -margin
    """
    r = block["realised"]
    where = "above_zero" if r["window"]["low"] > 0 else \
        "within_practical_margin" if r["difference"] >= -margin - 1e-12 else "below_practical_margin"
    return {"difference": r["difference"], "low": r["window"]["low"], "high": r["window"]["high"],
            "windows_higher": r["windows_a_higher"], "windows": r["windows"], "observed": where}


def screening(validation: dict[str, dict], level: float, margin: float) -> dict:
    """After ONE seed: whether two more seeds are worth their cost. Continue iff the observed difference to the direct
    model is at least -margin in every attack. A cost decision, not a conclusion about the method: when it says stop, report
    an early stop after one seed."""
    per_attack = {key.split("|")[0]: describe_difference(block, margin) for key, block in validation.items()
                  if float(key.split("|")[1]) == level}
    if set(per_attack) != set(H.ATTACKS):
        raise ValueError(f"screening needs both attacks at {level}, got {sorted(per_attack)}")
    go = all(v["observed"] != "below_practical_margin" for v in per_attack.values())
    return {"per_attack": per_attack, "practical_margin": margin, "run_more_seeds": go,
            "meaning": "cost screening after one seed, not a conclusion about the method"}
