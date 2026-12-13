"""Strict TOML configuration for the SBM-collection experiment (Decision 15 + refinements 2026-11-30).

Same rules as hypstab/config.py: every key is required, unknown keys are rejected, types and ranges are
checked, and ``collection_config_to_toml`` -> ``collection_config_from_dict`` gives back an equal object.

Sections reused unchanged from hypstab/config.py: [run], [geometry], [encoder], [decoder], [perturbation].
New sections: [collection], [split] (over GRAPHS), [features], [encoder_validation], [community]
(per-graph K-means with candidate k), [diffusion] (candidate clip_x0), [denoiser] (generative, three
architectures), [repair] (candidate t* / guidance), [selection] (validation comparison).

Lists named ``*_candidates`` (and denoiser.architectures / attention_layers) are the values compared on the
VALIDATION graphs; the chosen ones are recorded by the selection step, never picked on test graphs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from pathlib import Path
import tomllib
from typing import Any

from hypstab.config import (
    ANGULAR_NOISE,
    ConfigError,
    DecoderSection,
    EncoderSection,
    GeometrySection,
    PerturbationSection,
    RunSection,
    _build,
    _choice,
    _toml_value,
    config_to_dict,
)

# identity_degree: upstream graph-level [I_n, (deg + 1) / n]; laplacian_degree (students 2026-11-30): [U_k, (deg + 1) / n]
# with U_k = the k = pe_dim eigenvectors of the normalised Laplacian after the trivial one (Dwivedi et al. 2020)
# laplacian_degree_tags (Decision 16 item 2, option (c)): laplacian_degree + one-hot node tag (PROTEINS)
FEATURE_MODES = ("identity", "identity_degree", "laplacian_degree", "laplacian_degree_tags",
                 "laplacian_degree_centre",    # centre: Cora ego collection (students 2026-12-09)
                 "laplacian_degree_centre_sparse",   # same columns, sparse eigensolver (HepTh pilot 2026-12-11)
                 "laplacian_degree_centre_cn_sparse")   # + log(1 + common neighbours with the centre) (2026-12-13)
PE_AUGMENTS = ("none", "sign", "rotation")              # training-only augmentation of the eigenvector columns
ARCHITECTURES = ("attention", "mlp", "gcn")             # students 2026-11-30 evening
ADD_RULES = ("top_m",)                                  # add exactly m = number of removed edges
BASELINES = ("no_diffusion", "clamp_only", "guidance_only", "common_neighbours", "adamic_adar")


def _unique_nonempty(key: str, values: tuple) -> None:
    if not values or len(set(values)) != len(values):
        raise ConfigError(f"{key} must be a non-empty list without repeats, got {list(values)}")


@dataclass(frozen=True)
class CollectionSection:
    seed: int
    graphs: int
    blocks: int
    nodes_per_block: int
    p_in: float
    p_out: float
    shuffle_nodes: bool

    @property
    def nodes(self) -> int:
        return self.blocks * self.nodes_per_block

    def validate(self) -> None:
        for name in ("graphs", "blocks", "nodes_per_block"):
            if getattr(self, name) < 1:
                raise ConfigError(f"collection.{name} must be >= 1, got {getattr(self, name)}")
        if self.nodes < 2:
            raise ConfigError("collection: a graph needs at least 2 nodes")
        for name in ("p_in", "p_out"):
            if not 0 <= getattr(self, name) <= 1:
                raise ConfigError(f"collection.{name} must be in [0, 1], got {getattr(self, name)}")
        if self.seed < 0:
            raise ConfigError("collection.seed must be >= 0")


@dataclass(frozen=True)
class GraphSplitSection:
    seed: int
    train_graphs: int
    validation_graphs: int
    test_graphs: int

    def validate(self) -> None:
        for name in ("train_graphs", "validation_graphs", "test_graphs"):
            if getattr(self, name) < 1:
                raise ConfigError(f"split.{name} must be >= 1, got {getattr(self, name)}")
        if self.seed < 0:
            raise ConfigError("split.seed must be >= 0")


@dataclass(frozen=True)
class FeaturesSection:
    mode: str
    pe_dim: int
    pe_augment: str
    tag_count: int           # number of node-tag values (PROTEINS 3); 0 = the dataset has no node tags

    def validate(self) -> None:
        _choice("features.mode", self.mode, FEATURE_MODES)
        if self.pe_dim < 1:
            raise ConfigError(f"features.pe_dim must be >= 1, got {self.pe_dim}")
        _choice("features.pe_augment", self.pe_augment, PE_AUGMENTS)
        if self.tag_count < 0:
            raise ConfigError(f"features.tag_count must be >= 0, got {self.tag_count}")
        if self.mode == "laplacian_degree_tags" and self.tag_count < 1:
            raise ConfigError("features.mode laplacian_degree_tags needs features.tag_count >= 1")


@dataclass(frozen=True)
class EncoderValidationSection:
    hidden_fraction: float

    def validate(self) -> None:
        if not 0 < self.hidden_fraction < 1:
            raise ConfigError(f"encoder_validation.hidden_fraction must be in (0, 1), got {self.hidden_fraction}")


@dataclass(frozen=True)
class CollectionCommunitySection:
    k_candidates: tuple[int, ...]
    max_iter: int
    frechet_steps: int
    frechet_tol: float
    seed: int

    def validate(self) -> None:
        _unique_nonempty("community.k_candidates", self.k_candidates)
        if any(k < 1 for k in self.k_candidates):
            raise ConfigError(f"community.k_candidates must be >= 1, got {list(self.k_candidates)}")
        for name in ("max_iter", "frechet_steps"):
            if getattr(self, name) < 1:
                raise ConfigError(f"community.{name} must be >= 1, got {getattr(self, name)}")
        if not self.frechet_tol > 0 or self.seed < 0:
            raise ConfigError("community.frechet_tol must be > 0 and community.seed >= 0")


@dataclass(frozen=True)
class CollectionDiffusionSection:
    timesteps: int
    radial_delta: float
    angular_noise: str
    clip_x0_candidates: tuple[bool, ...]

    def validate(self) -> None:
        if self.timesteps < 2:
            raise ConfigError(f"diffusion.timesteps must be >= 2, got {self.timesteps}")
        if not (math.isfinite(self.radial_delta) and self.radial_delta >= 0):
            raise ConfigError(f"diffusion.radial_delta must be >= 0, got {self.radial_delta}")
        _choice("diffusion.angular_noise", self.angular_noise, ANGULAR_NOISE)
        _unique_nonempty("diffusion.clip_x0_candidates", self.clip_x0_candidates)


@dataclass(frozen=True)
class CollectionDenoiserSection:
    seed: int
    architectures: tuple[str, ...]
    widths: tuple[int, ...]
    attention_layers: tuple[int, ...]
    attention_heads: int
    epochs: int
    learning_rate: float
    nonfinite_max_skips: int

    def validate(self) -> None:
        _unique_nonempty("denoiser.architectures", self.architectures)
        for name in self.architectures:
            _choice("denoiser.architectures", name, ARCHITECTURES)
        if not self.widths or any(w < 1 for w in self.widths):
            raise ConfigError(f"denoiser.widths must be a non-empty list of integers >= 1, got {list(self.widths)}")
        _unique_nonempty("denoiser.attention_layers", self.attention_layers)
        if any(n < 1 for n in self.attention_layers):
            raise ConfigError(f"denoiser.attention_layers must be >= 1, got {list(self.attention_layers)}")
        if self.attention_heads < 1 or self.epochs < 1:
            raise ConfigError("denoiser.attention_heads and denoiser.epochs must be >= 1")
        if self.learning_rate <= 0 or self.seed < 0 or self.nonfinite_max_skips < 0:
            raise ConfigError("denoiser.learning_rate must be > 0, seed >= 0, nonfinite_max_skips >= 0")


@dataclass(frozen=True)
class RepairSection:
    seed: int
    reconstructions: int
    t_star_candidates: tuple[int, ...]
    guidance_candidates: tuple[float, ...]
    add_rule: str

    def validate(self) -> None:
        if self.reconstructions < 1 or self.seed < 0:
            raise ConfigError("repair.reconstructions must be >= 1 and repair.seed >= 0")
        _unique_nonempty("repair.t_star_candidates", self.t_star_candidates)
        if any(t < 1 for t in self.t_star_candidates):
            raise ConfigError(f"repair.t_star_candidates must be >= 1, got {list(self.t_star_candidates)}")
        _unique_nonempty("repair.guidance_candidates", self.guidance_candidates)
        if any(not (math.isfinite(g) and g >= 0) for g in self.guidance_candidates):
            raise ConfigError(f"repair.guidance_candidates must be finite and >= 0, got {list(self.guidance_candidates)}")
        _choice("repair.add_rule", self.add_rule, ADD_RULES)


@dataclass(frozen=True)
class SelectionSection:
    validation_graphs: int
    reconstructions: int
    series: int
    damage_fraction: float
    baselines: tuple[str, ...]

    def validate(self) -> None:
        for name in ("validation_graphs", "reconstructions", "series"):
            if getattr(self, name) < 1:
                raise ConfigError(f"selection.{name} must be >= 1, got {getattr(self, name)}")
        if not 0 < self.damage_fraction < 1:
            raise ConfigError(f"selection.damage_fraction must be in (0, 1), got {self.damage_fraction}")
        if len(set(self.baselines)) != len(self.baselines):
            raise ConfigError("selection.baselines must not repeat")
        for name in self.baselines:
            _choice("selection.baselines", name, BASELINES)


@dataclass(frozen=True)
class CollectionConfig:
    run: RunSection
    geometry: GeometrySection
    collection: CollectionSection
    split: GraphSplitSection
    features: FeaturesSection
    encoder: EncoderSection
    encoder_validation: EncoderValidationSection
    decoder: DecoderSection
    community: CollectionCommunitySection
    diffusion: CollectionDiffusionSection
    denoiser: CollectionDenoiserSection
    repair: RepairSection
    perturbation: PerturbationSection
    selection: SelectionSection

    def validate(self) -> None:
        for f in fields(self):
            getattr(self, f.name).validate()
        # Cross-section checks.
        split_total = self.split.train_graphs + self.split.validation_graphs + self.split.test_graphs
        if split_total != self.collection.graphs:
            raise ConfigError(f"split graph counts sum to {split_total}, collection.graphs = {self.collection.graphs}")
        if self.selection.validation_graphs > self.split.validation_graphs:
            raise ConfigError("selection.validation_graphs must be <= split.validation_graphs")
        n = self.collection.nodes
        if self.features.pe_dim >= n:
            raise ConfigError(f"features.pe_dim must be < the number of nodes per graph ({n})")
        if max(self.community.k_candidates) >= n:
            raise ConfigError(f"community.k_candidates must be < the number of nodes per graph ({n})")
        if self.encoder.edge_drop_mode != "none":
            raise ConfigError("encoder.edge_drop_mode must be 'none' for the collection (Decision 15)")
        from hypstab.diffusion.schedule import DiffusionSchedule

        schedule = DiffusionSchedule(self.diffusion.timesteps, self.diffusion.radial_delta,
                                     self.geometry.curvature)
        for t_star in self.repair.t_star_candidates:
            try:
                schedule.check_t_star(t_star)
            except ValueError as error:
                raise ConfigError(f"repair.t_star_candidates: {error}") from None


def load_collection_config(path: str | Path) -> CollectionConfig:
    """Read and validate a collection TOML config file."""
    with Path(path).open("rb") as handle:
        return collection_config_from_dict(tomllib.load(handle))


def collection_config_from_dict(raw: dict[str, Any]) -> CollectionConfig:
    config = _build(CollectionConfig, raw, prefix="")
    config.validate()
    return config


def collection_config_to_toml(config: CollectionConfig) -> str:
    """Resolved config as TOML text (one table per section); saved with every run."""
    lines: list[str] = []
    for section, table in config_to_dict(config).items():
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, value in table.items():
            lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"
