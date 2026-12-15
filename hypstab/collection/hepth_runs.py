"""Finished HepTh direct / diffusion runs read back for comparisons BETWEEN runs (second chat 2026-12-15).

Two runs may be compared example by example only if they used the same damages and candidates. ``require_same_examples``
refuses otherwise. It checks:
  1. the data file and the encoder (SHA-256) and the complete encoder-run config (damage, windows, split, candidates);
  2. the [examples] section and smoke setting (which centres are evaluated);
  3. the community cache keys of ALL examples: each is a SHA-256 over the example's identity, the damage settings and the
     bytes of its VISIBLE damaged neighbourhood (nodes, edges, features). With the same original graph (1), the same
     visible edges mean the same removed citations in it;
  4. per evaluated example: removed, covered, k and number of candidates of the encoder rows, and the encoder's realised
     hits (the same frozen encoder on the same candidates);
  5. example_fingerprints.csv (SHA-256 of the removed citations themselves and of the candidate pairs with labels) when
     BOTH runs have it. Runs before that file existed are checked by 1-4; which checks were used is returned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import tomllib

import pandas as pd

IDENTITY = ["window", "attack", "level", "series", "centre"]
FILES = {"validation": "evaluation.csv", "holdout": "evaluation_holdout.csv", "train": "evaluation_train.csv"}


class RunMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Run:
    path: Path
    config: dict            # config_diffusion.toml
    info: dict              # run_info.json
    summary: dict

    @property
    def loss(self) -> str:
        return self.config["model"].get("loss", "x0_mse")         # runs saved before the key existed (e4ad29f)

    @property
    def seed(self) -> int:
        return self.config["denoiser"]["seed"]

    @property
    def method(self) -> str:
        return self.summary["selected"]

    def rows(self, group: str, method: str) -> list[dict]:
        path = self.path / FILES[group]
        if not path.exists():
            raise RunMismatch(f"{self.path}: no {group} evaluation")
        table = pd.read_csv(path)
        rows = table[table["method"] == method]
        if rows.empty:
            raise RunMismatch(f"{self.path}: method {method} was not evaluated on {group}")
        return rows.to_dict("records")


def load_run(path: str | Path) -> Run:
    path = Path(path)
    if not (path / "summary.json").exists():
        raise RunMismatch(f"{path} is not a finished run")
    read = lambda name: (path / name).read_text(encoding="utf-8")                                      # noqa: E731
    return Run(path, tomllib.loads(read("config_diffusion.toml")), json.loads(read("run_info.json")),
               json.loads(read("summary.json")))


def require_same_examples(a: Run, b: Run, groups: tuple[str, ...]) -> list[str]:
    """Raises RunMismatch unless both runs evaluated the same damages and candidates; returns the checks made."""
    def same(what: str, x, y) -> None:
        if x != y:
            raise RunMismatch(f"{a.path.name} and {b.path.name}: different {what}")

    same("data file", a.info["data_sha256"], b.info["data_sha256"])
    same("encoder", a.info["encoder_run"]["encoder_sha256"], b.info["encoder_run"]["encoder_sha256"])
    base = [tomllib.loads((r.path / "config_base.toml").read_text(encoding="utf-8")) for r in (a, b)]
    for c in base:
        c["data"].pop("edges_path")                               # where the file lies; its content is checked above
    same("encoder-run config (damage, windows, split, candidates)", *base)
    same("examples per damage", *({k: v for k, v in r.config["examples"].items() if k != "evaluate_train"} for r in (a, b)))
    same("smoke setting", a.info["smoke"], b.info["smoke"])
    same("community settings", *({k: v for k, v in r.config["communities"].items() if k != "accepted_failures"}
                                 for r in (a, b)))
    keys = [sorted(pd.read_csv(r.path / "communities.csv")["cache_key"]) for r in (a, b)]
    same("visible damaged neighbourhoods (cache keys)", *keys)
    columns = IDENTITY + ["m", "covered", "k", "candidates", "realised_hits"]
    for group in groups:
        same(f"{group} examples (removed, covered, k, candidates, encoder hits)", *(
            pd.DataFrame(r.rows(group, "encoder"))[columns].sort_values(IDENTITY).values.tolist() for r in (a, b)))
    checks = ["data", "encoder", "config", "visible neighbourhoods", "counts and encoder hits"]
    prints = [r.path / "example_fingerprints.csv" for r in (a, b)]
    if all(p.exists() for p in prints):
        tables = [pd.read_csv(p) for p in prints]
        for group in groups:
            same(f"{group} removed citations or candidates (fingerprints)", *(
                t[t["group"] == group].sort_values(IDENTITY).values.tolist() for t in tables))
        checks.append("fingerprints of removed citations and candidates")
    return checks


def validation_mse(run: Run, level: float) -> dict[str, float]:
    """x0 MSE over all nodes of the run's own network on the validation examples at ``level``, per attack."""
    return {key.split("|")[0]: v["model_all"] for key, v in run.summary["latent_errors"]["validation"].items()
            if float(key.split("|")[1]) == level}
