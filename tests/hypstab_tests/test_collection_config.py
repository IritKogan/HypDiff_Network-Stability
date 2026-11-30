"""Tests for hypstab/collection/config.py (Decision 15, stage 0)."""

from __future__ import annotations

import copy
from pathlib import Path
import tomllib

import pytest

from hypstab.collection.config import (
    collection_config_from_dict,
    collection_config_to_toml,
    load_collection_config,
)
from hypstab.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs" / "hypstab" / "sbm_collection.toml"


@pytest.fixture()
def raw() -> dict:
    with CONFIG.open("rb") as handle:
        return tomllib.load(handle)


def _expect_error(raw: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        collection_config_from_dict(raw)


def test_config_loads_with_approved_values():
    config = load_collection_config(CONFIG)
    assert config.collection.graphs == 500 and config.collection.nodes == 100
    assert (config.collection.p_in, config.collection.p_out) == (0.21, 0.025)
    assert config.collection.shuffle_nodes is True
    assert (config.split.train_graphs, config.split.validation_graphs, config.split.test_graphs) == (400, 50, 50)
    assert config.features.mode == "laplacian_degree"
    assert (config.features.pe_dim, config.features.pe_augment) == (4, "sign")
    assert config.encoder.edge_drop_mode == "none"
    assert (config.encoder.dim, config.encoder.learning_rate, config.encoder.weight_decay) == (256, 0.001, 1e-5)
    assert (config.diffusion.timesteps, config.diffusion.radial_delta) == (1000, 0.4)
    assert config.diffusion.angular_noise == "folded"
    assert set(config.diffusion.clip_x0_candidates) == {False, True}
    assert config.denoiser.architectures[0] == "attention"
    assert set(config.denoiser.architectures) == {"attention", "mlp", "gcn"}
    assert config.denoiser.widths == (64, 128, 256, 128, 256, 128)
    assert (config.denoiser.epochs, config.denoiser.learning_rate) == (10000, 1e-4)
    assert config.repair.reconstructions == 100 and config.repair.add_rule == "top_m"
    assert config.perturbation.damage_fractions == (0.30,)
    assert config.perturbation.attacks == ("random",)
    assert config.perturbation.series == 50
    assert (config.selection.validation_graphs, config.selection.reconstructions) == (10, 10)
    assert config.selection.damage_fraction == 0.30
    assert max(config.community.k_candidates) <= 20


def test_toml_round_trip(raw):
    config = collection_config_from_dict(raw)
    again = collection_config_from_dict(tomllib.loads(collection_config_to_toml(config)))
    assert again == config


@pytest.mark.parametrize("section", ["collection", "split", "repair", "selection", "encoder_validation"])
def test_missing_key_rejected(raw, section):
    bad = copy.deepcopy(raw)
    bad[section].pop(next(iter(bad[section])))
    _expect_error(bad, "missing key")


def test_missing_section_rejected(raw):
    bad = copy.deepcopy(raw)
    del bad["selection"]
    _expect_error(bad, "missing key")


def test_unknown_key_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["collection"]["nodes"] = 100
    _expect_error(bad, "unknown key")


def test_wrong_type_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["collection"]["graphs"] = "500"
    _expect_error(bad, "must be an integer")


def test_split_must_cover_the_collection(raw):
    bad = copy.deepcopy(raw)
    bad["split"]["test_graphs"] = 49
    _expect_error(bad, "sum to 499")


def test_selection_graphs_within_validation(raw):
    bad = copy.deepcopy(raw)
    bad["selection"]["validation_graphs"] = 51
    _expect_error(bad, "selection.validation_graphs")


def test_k_must_be_below_graph_size(raw):
    bad = copy.deepcopy(raw)
    bad["community"]["k_candidates"] = [3, 100]
    _expect_error(bad, "k_candidates must be <")


def test_t_star_must_be_a_valid_step(raw):
    bad = copy.deepcopy(raw)
    bad["repair"]["t_star_candidates"] = [100, 1000]   # steps are 0 .. T-1
    _expect_error(bad, "t_star_candidates")


def test_edge_drop_not_allowed(raw):
    bad = copy.deepcopy(raw)
    bad["encoder"]["edge_drop_mode"] = "fixed"
    bad["encoder"]["edge_drop_fraction"] = 0.02
    _expect_error(bad, "Decision 15")


@pytest.mark.parametrize(
    "section, key, value, match",
    [
        ("denoiser", "architectures", ["attention", "transformer"], "denoiser.architectures"),
        ("denoiser", "architectures", ["mlp", "mlp"], "without repeats"),
        ("denoiser", "architectures", [], "non-empty"),
        ("diffusion", "clip_x0_candidates", [], "non-empty"),
        ("repair", "guidance_candidates", [-1.0], ">= 0"),
        ("repair", "add_rule", "threshold", "repair.add_rule"),
        ("selection", "baselines", ["oracle"], "selection.baselines"),
        ("features", "mode", "original", "features.mode"),
        ("features", "pe_augment", "flip", "features.pe_augment"),
        ("features", "pe_dim", 0, "pe_dim"),
        ("features", "pe_dim", 100, "pe_dim must be <"),
        ("collection", "p_in", 1.5, r"collection.p_in"),
        ("encoder_validation", "hidden_fraction", 0.0, "hidden_fraction"),
        ("perturbation", "damage_fractions", [0.3, 0.2], "strictly increasing"),
    ],
)
def test_bad_values_rejected(raw, section, key, value, match):
    bad = copy.deepcopy(raw)
    bad[section][key] = value
    _expect_error(bad, match)
