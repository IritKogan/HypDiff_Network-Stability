"""Tests for PROTEINS module 4: community settings, size buckets in denoiser training, the denoiser script."""

from __future__ import annotations

import json
from pathlib import Path
import tomllib

import numpy as np
import pytest
import torch

import hypstab.collection.diffusion as diffusion
from hypstab.collection.diffusion import GraphLatent, train_generative_denoiser
from hypstab.collection.proteins import (
    community_setting_name,
    community_setting_tag,
    community_settings,
    denoiser_file_name,
    load_proteins_config,
    proteins_config_from_dict,
)
from hypstab.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "hypstab" / "proteins_collection.toml"
CONFIG = load_proteins_config(CONFIG_PATH)
CPU = torch.device("cpu")


def _raw() -> dict:
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)


def test_community_settings_names_and_tags():
    settings = community_settings(CONFIG.community)
    assert settings == [("per_size", 5), ("per_size", 10), ("per_size", 20), ("fixed", 3)]
    assert [community_setting_name(*s) for s in settings] == ["s5", "s10", "s20", "k3"]
    tags = [community_setting_tag(*s) for s in settings]
    assert len(set(tags)) == 4 and tags[-1] == 1003
    assert denoiser_file_name("attention", 2, "per_size", 10) == "attention_L2_s10"
    assert denoiser_file_name("mlp", 0, "fixed", 3) == "mlp_L0_k3"


def test_denoiser_config_values_and_checks():
    assert CONFIG.denoiser.architectures == ("attention", "mlp") and CONFIG.denoiser.attention_layers == (2,)
    assert (CONFIG.denoiser.epochs, CONFIG.denoiser.learning_rate) == (10000, 1e-4)
    assert CONFIG.denoiser_batching.size_buckets == 8
    raw = _raw()
    raw["denoiser"]["architectures"] = ["attention", "gcn"]
    with pytest.raises(ConfigError, match="gcn"):
        proteins_config_from_dict(raw)
    raw = _raw()
    raw["community"]["per_size_candidates"] = []
    raw["community"]["fixed_candidates"] = []
    with pytest.raises(ConfigError, match="at least one"):
        proteins_config_from_dict(raw)
    raw = _raw()
    raw["denoiser_batching"]["size_buckets"] = 0
    with pytest.raises(ConfigError, match="size_buckets"):
        proteins_config_from_dict(raw)


def _latents(sizes: list[int], dim: int = 6) -> list[GraphLatent]:
    out = []
    for i, n in enumerate(sizes):
        g = torch.Generator().manual_seed(i)
        centers = 0.2 * torch.rand((2, dim), generator=g) - 0.1
        labels = torch.arange(n) % 2
        out.append(GraphLatent(i, torch.randn((n, dim), generator=g), torch.tensor(0.0), torch.tensor(1.0),
                               centers[labels], torch.sign(centers)[labels], labels, 2))
    return out


@pytest.mark.parametrize("architecture", ["attention", "mlp"])
def test_size_buckets_give_the_same_loss_and_update(monkeypatch, architecture):
    """With the noise switched off (so both runs see identical inputs), groups of similar size give the same loss
    and the same parameters after the step as one padded batch: only the fake-node work differs."""
    monkeypatch.setattr(diffusion, "folded_noise", lambda signs, generator, mode: torch.zeros_like(signs))
    latents = _latents([4, 30, 7, 12, 25, 5, 18])
    edges = [np.zeros((0, 2), dtype=np.int64)] * len(latents)
    one = train_generative_denoiser(latents, edges, architecture, CONFIG, CPU, attention_layers=2, epochs=3,
                                    community_tag=10, size_buckets=1)
    many = train_generative_denoiser(latents, edges, architecture, CONFIG, CPU, attention_layers=2, epochs=3,
                                     community_tag=10, size_buckets=3)
    np.testing.assert_allclose(one.history["train_loss"], many.history["train_loss"], rtol=1e-5)
    for (name, a), b in zip(one.model.state_dict().items(), many.model.state_dict().values()):
        if name.endswith("in_proj_bias"):
            # The attention KEY bias (middle third) has an exactly-zero true gradient (adding the same number to
            # every key's score leaves the softmax unchanged); Adam turns float noise there into +-lr steps.
            width = a.shape[0] // 3
            keep = torch.ones_like(a, dtype=torch.bool)
            keep[width:2 * width] = False
            a, b = a[keep], b[keep]
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_size_buckets_more_than_graphs_and_equal_sizes():
    latents = _latents([5, 9])
    edges = [np.zeros((0, 2), dtype=np.int64)] * 2
    result = train_generative_denoiser(latents, edges, "mlp", CONFIG, CPU, epochs=2, community_tag=5, size_buckets=8)
    assert len(result.history["train_loss"]) == 2 and np.isfinite(result.history["train_loss"]).all()
    same = _latents([6, 6])
    result = train_generative_denoiser(same, edges, "mlp", CONFIG, CPU, epochs=2, size_buckets=8)
    assert np.isfinite(result.history["train_loss"]).all()


def _cached() -> bool:
    return (REPO_ROOT / CONFIG.data.cache_dir / Path(CONFIG.data.source_url).name).exists()


@pytest.mark.skipif(not _cached(), reason="PROTEINS archive not cached")
def test_denoiser_script_smoke_with_a_smoke_encoder(tmp_path):
    from scripts.proteins_denoisers import main as denoisers
    from scripts.proteins_encoder_sweep import main as sweep

    sweep_dir = tmp_path / "sweep"
    sweep(["--smoke", "--run-dir", str(sweep_dir), "--log-every", "0"])
    encoder_dir = sweep_dir / "variants" / "lap_tags_pe2_r0"
    common = ["--smoke", "--encoder-dir", str(encoder_dir), "--log-every", "0",
              "--set", "features.pe_dim=2", "--set", "encoder.max_epochs=5"]
    run_dir = tmp_path / "den"
    results = denoisers(common + ["--run-dir", str(run_dir)])
    assert [r["name"] for r in results] == ["attention_L2_s5", "mlp_L0_s5"]
    assert (run_dir / "encoder.pt").exists() and (run_dir / "denoisers" / "mlp_L0_s5.pt").exists()
    history = json.loads((run_dir / "denoisers" / "attention_L2_s5.json").read_text())
    assert history["rule"] == "per_size" and history["value"] == 5 and len(history["k_per_graph"]) == 40
    assert denoisers(common + ["--run-dir", str(run_dir)]) == []                     # resumed: nothing to do
    with pytest.raises(SystemExit, match="mode, pe_dim, seed"):
        denoisers(["--smoke", "--encoder-dir", str(encoder_dir), "--run-dir", str(tmp_path / "x"),
                   "--set", "encoder.max_epochs=5"])                                  # pe_dim 8 vs encoder pe 2
