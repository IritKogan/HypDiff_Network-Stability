"""Cora ego collection: generative denoiser training with a held-out stopping rule, checkpoints and resume.

The training step is a DOCUMENTED COPY of hypstab.collection.diffusion.train_generative_denoiser (same seeds,
streams, size groups, masked x0 MSE, non-finite skips): with the stopping rule switched off it gives the same losses
epoch for epoch (tested). Added here (students 2026-12-09 23:02: "cap 10,000 epochs, monitor convergence, keep the
model by a rule fixed in advance, checkpoints + resume"):

- HOLD-OUT (stopping only): a fixed share of the TRAIN ego networks (seeded) is not trained on; every `eval_every`
  epochs the denoising loss on them is measured with FIXED draws (t and noise drawn once from their own seed, so
  the number is comparable between epochs and does not touch the training random streams). Validation and test ego
  networks are never used (their edges are evaluation targets: project rule).
- RULE: the kept model = the epoch with the LOWEST hold-out loss; training stops when it has not improved for
  `patience` epochs, or at the cap `denoiser.epochs`.
- CHECKPOINTS every `checkpoint_every` epochs (model, optimiser, all random states, history, best model); a run that
  stopped is resumed from the last checkpoint and continues exactly as without the interruption (tested on CPU).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hypstab.collection.diffusion import (
    ARCHITECTURE_CODES,
    NOISE_STREAM,
    T_STREAM,
    GraphLatent,
    build_denoiser,
    coefficients,
    folded_noise,
    pad_stack,
    schedule_of,
)

HOLDOUT_STREAM = 31


def holdout_positions(count: int, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(fit positions, hold-out positions) of `count` train graphs; at least one graph on each side."""
    if not 0.0 < fraction < 1.0 or count < 2:
        raise ValueError("need 0 < fraction < 1 and at least 2 graphs")
    order = np.random.default_rng([seed, HOLDOUT_STREAM]).permutation(count)
    held = min(count - 1, max(1, int(np.floor(fraction * count + 0.5))))
    return np.sort(order[held:]), np.sort(order[:held])


def _groups(latents: list[GraphLatent], size_buckets: int, device) -> list[tuple]:
    sizes = [lat.x0.shape[0] for lat in latents]
    if len(set(sizes)) == 1:
        return [(np.arange(len(latents)), torch.stack([lat.x0 for lat in latents]).to(device),
                 torch.stack([lat.signs for lat in latents]).to(device), None)]
    order = np.argsort(np.asarray(sizes), kind="stable")
    out = []
    for group in [g for g in np.array_split(order, min(size_buckets, len(latents))) if len(g)]:
        x0_g, mask_g = pad_stack([latents[i].x0.to(device) for i in group])
        signs_g, _ = pad_stack([latents[i].signs.to(device) for i in group])
        out.append((group, x0_g, signs_g, mask_g))
    return out


def _seeds(den_seed: int, architecture: str, tag: int, layers: int) -> tuple[int, list, int]:
    code = ARCHITECTURE_CODES[architecture]
    model_seed = int(np.random.SeedSequence([den_seed, code, tag, layers]).generate_state(1)[0])
    t_words = [den_seed, T_STREAM, code, tag, layers]
    noise_seed = int(np.random.SeedSequence([den_seed, NOISE_STREAM, code, tag, layers]).generate_state(1)[0])
    return model_seed, t_words, noise_seed


@dataclass
class FixedDraws:
    """Hold-out evaluation draws: R x (t per graph, noise per group), fixed once."""
    groups: list[tuple]
    t: list[torch.Tensor]          # R tensors (G,)
    noise: list[list[torch.Tensor]]  # R lists, one tensor per group
    real_values: float


def fixed_draws(latents: list[GraphLatent], draws: int, seed: int, config, size_buckets: int, device) -> FixedDraws:
    schedule = schedule_of(config)
    groups = _groups(latents, size_buckets, device)
    rng = np.random.default_rng([seed, HOLDOUT_STREAM, 1])
    gen = torch.Generator(device=device).manual_seed(int(np.random.SeedSequence([seed, HOLDOUT_STREAM, 2])
                                                          .generate_state(1)[0]))
    ts, noises = [], []
    for _ in range(draws):
        ts.append(torch.as_tensor(rng.integers(0, schedule.timesteps, size=len(latents)), device=device))
        noises.append([folded_noise(signs, gen, config.diffusion.angular_noise) for _, _, signs, _ in groups])
    real = float(sum(lat.x0.shape[0] for lat in latents)) * latents[0].x0.shape[1]
    return FixedDraws(groups, ts, noises, real)


@torch.no_grad()
def holdout_loss(model, draws: FixedDraws, config) -> float:
    schedule = schedule_of(config)
    model.eval()
    total = 0.0
    for t_all, noise_list in zip(draws.t, draws.noise):
        for (group, x0, signs, mask), noise in zip(draws.groups, noise_list):
            t = t_all[torch.as_tensor(group, device=x0.device)]
            a, s = coefficients(schedule, t, x0.dtype)
            x_t = a * x0 + s * noise
            if mask is None:
                total += float(((model(x_t, t.to(x0.dtype) / schedule.timesteps, None) - x0) ** 2).sum())
            else:
                prediction = model(x_t, t.to(x0.dtype) / schedule.timesteps, None, mask)
                total += float(((prediction - x0) ** 2 * mask.unsqueeze(-1).to(x0.dtype)).sum())
    return total / (draws.real_values * len(draws.t))


def train_with_holdout(fit: list[GraphLatent], holdout: list[GraphLatent], architecture: str, config, training,
                       device, tag: int, attention_layers: int = 0, size_buckets: int = 1,
                       checkpoint: Path | None = None, log_every: int = 0, stop: bool = True,
                       interrupt_after: int | None = None) -> dict[str, Any]:
    """Train on `fit`, keep the epoch with the lowest hold-out loss (see module docstring).

    Returns {"model": best model (eval), "last_model", "history"}. `stop=False` disables early stopping (the cap
    only) - used by the equality test with train_generative_denoiser. `interrupt_after` (tests only) saves a
    checkpoint after that epoch and returns None, as a crash after a checkpoint would leave it.
    """
    if architecture == "gcn":
        raise ValueError("the gcn denoiser is not used with graphs of different sizes")
    den = config.denoiser
    model_seed, t_words, noise_seed = _seeds(den.seed, architecture, tag, attention_layers)
    torch.manual_seed(model_seed)
    t_rng = np.random.default_rng(t_words)
    noise = torch.Generator(device=device).manual_seed(noise_seed)
    batches = _groups(fit, size_buckets, device)
    real_values = float(sum(lat.x0.shape[0] for lat in fit)) * fit[0].x0.shape[1]
    schedule = schedule_of(config)
    dim = fit[0].x0.shape[1]
    model = build_denoiser(architecture, dim, config, attention_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=den.learning_rate)
    draws = fixed_draws(holdout, training.holdout_draws, training.seed, config, size_buckets, device)

    state = {"epoch": -1, "losses": [], "skipped": [], "holdout": [], "best_loss": float("inf"), "best_epoch": -1,
             "best_state": None, "stopped": "cap"}
    if checkpoint is not None and checkpoint.exists():
        # Load on the CPU: the random-generator states must stay CPU ByteTensors (set_state refuses CUDA tensors);
        # load_state_dict copies the model / optimiser values to their own device.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        t_rng.bit_generator.state = saved["t_rng"]
        noise.set_state(saved["noise"])
        torch.set_rng_state(saved["torch_rng"])
        state = saved["state"]
        if log_every:
            print(f"[denoiser {architecture} tag={tag}] resumed after epoch {state['epoch']}", flush=True)

    def save_checkpoint():
        if checkpoint is None:
            return
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "t_rng": t_rng.bit_generator.state, "noise": noise.get_state(),
                    "torch_rng": torch.get_rng_state(), "state": state}, tmp)
        tmp.replace(checkpoint)   # atomic: a crash leaves the previous checkpoint intact

    finished = state.get("finished", False)
    epoch = state["epoch"]
    while not finished and epoch + 1 < den.epochs:
        epoch += 1
        model.train()
        t_all = torch.as_tensor(t_rng.integers(0, schedule.timesteps, size=len(fit)), device=device)
        optimizer.zero_grad()
        loss = torch.zeros((), device=device)
        bad = False
        for group, x0, signs, mask in batches:
            t = t_all[torch.as_tensor(group, device=device)]
            a, s = coefficients(schedule, t, x0.dtype)
            x_t = a * x0 + s * folded_noise(signs, noise, config.diffusion.angular_noise)
            if mask is None:
                part = F.mse_loss(model(x_t, t.to(x0.dtype) / schedule.timesteps, None), x0)
            else:
                prediction = model(x_t, t.to(x0.dtype) / schedule.timesteps, None, mask)
                part = ((prediction - x0) ** 2 * mask.unsqueeze(-1).to(x0.dtype)).sum() / real_values
            if not torch.isfinite(part):
                bad = True
                break
            part.backward()
            loss = loss + part.detach()
        if not bad:
            bad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
        if bad:
            state["skipped"].append(epoch)
            state["losses"].append(float("nan"))
            if len(state["skipped"]) > den.nonfinite_max_skips:
                raise RuntimeError(f"more than {den.nonfinite_max_skips} non-finite denoiser epochs")
        else:
            optimizer.step()
            state["losses"].append(float(loss.detach()))
        state["epoch"] = epoch
        if (epoch + 1) % training.eval_every == 0 or epoch + 1 == den.epochs:
            value = holdout_loss(model, draws, config)
            state["holdout"].append([epoch, value])
            if value < state["best_loss"]:
                state["best_loss"], state["best_epoch"] = value, epoch
                state["best_state"] = copy.deepcopy(model.state_dict())
            if log_every:
                print(f"[denoiser {architecture} tag={tag}] epoch {epoch} train {state['losses'][-1]:.4f} "
                      f"holdout {value:.4f} (best {state['best_loss']:.4f} @ {state['best_epoch']})", flush=True)
            if stop and epoch - state["best_epoch"] >= training.patience:
                state["stopped"] = "patience"
                finished = True
        if (epoch + 1) % training.checkpoint_every == 0 or finished or epoch + 1 == den.epochs:
            state["finished"] = finished or epoch + 1 == den.epochs
            save_checkpoint()
        if interrupt_after is not None and epoch == interrupt_after:
            save_checkpoint()
            return None

    last = copy.deepcopy(model).eval()
    best = build_denoiser(architecture, dim, config, attention_layers).to(device)
    best.load_state_dict(state["best_state"] if state["best_state"] is not None else model.state_dict())
    history = {"architecture": architecture, "tag": tag, "attention_layers": attention_layers,
               "train_loss": state["losses"], "skipped_epochs": state["skipped"], "holdout_loss": state["holdout"],
               "best_epoch": state["best_epoch"], "best_holdout_loss": state["best_loss"],
               "epochs_run": state["epoch"] + 1, "stopped": state["stopped"],
               "fit_graphs": [lat.graph_index for lat in fit], "holdout_graphs": [lat.graph_index for lat in holdout],
               "k_per_fit_graph": [lat.k for lat in fit]}
    return {"model": best.eval(), "last_model": last, "history": history}
