"""Tests for Decision 14 round 2 (scripts/hypstab_round2.py, configs/hypstab/round2.toml)."""

from __future__ import annotations

import csv
import importlib.util
import inspect
import json
from pathlib import Path
import tomllib

import pytest
import torch

from hypstab.config import config_from_dict, config_to_toml
from hypstab.experiment.models import member_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs" / "hypstab"
PLAN = CONFIGS / "round2.toml"


@pytest.fixture(scope="module")
def r2():
    spec = importlib.util.spec_from_file_location("hypstab_round2", REPO_ROOT / "scripts" / "hypstab_round2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def jobs(r2):
    return r2.build_jobs(r2.load_plan(PLAN), CONFIGS)


def test_plan_values(r2):
    plan = r2.load_plan(PLAN)
    assert plan["round"]["seeds"] == [0]
    assert plan["round"]["k_values"] == [3, 7, 20, 50, 100, 200, 500]
    assert plan["round"]["deltas"] == [0.4, 0.5]
    assert [n["name"] for n in plan["network"]] == ["cora", "cora_structure", "sbm", "ba"]
    ours = next(p for p in plan["denoiser_package"] if p["name"] == "ours")["overrides"]
    assert ours == {"denoiser.learning_rate": 0.001, "denoiser.epochs": 5000}


def test_k_list_matches_round1(r2):
    round1 = tomllib.loads((CONFIGS / "round1.toml").read_text(encoding="utf-8"))
    assert r2.load_plan(PLAN)["round"]["k_values"] == round1["round"]["k_values"]


def test_ours_package_equals_base_configs(r2):
    """Package "ours" changes nothing in the main configs (it only writes their values out)."""
    plan = r2.load_plan(PLAN)
    ours = next(p for p in plan["denoiser_package"] if p["name"] == "ours")["overrides"]
    for network in ("cora", "cora_structure", "sbm", "ba"):
        base = tomllib.loads((CONFIGS / f"{network}.toml").read_text(encoding="utf-8"))
        for dotted, value in ours.items():
            section, key = dotted.split(".")
            assert base[section][key] == value


def test_jobs_count_and_ids(jobs):
    assert len(jobs) == 4                                   # 4 networks x 1 seed
    for job in jobs:
        assert len(job["combinations"]) == 14               # 7 k x 2 delta x 1 package
        assert len({c["id"] for c in job["combinations"]}) == 14
    assert jobs[0]["combinations"][0]["id"] == "k3__d0.4__ours"


def test_each_combination_changes_only_its_keys(jobs):
    allowed = {("community", "n_clusters"), ("diffusion", "radial_delta"), ("denoiser", "learning_rate"),
               ("denoiser", "epochs")}
    for job in jobs:
        base = tomllib.loads((CONFIGS / f"{job['network']}.toml").read_text(encoding="utf-8"))
        for combo in job["combinations"]:
            for section, values in combo["raw"].items():
                for key, value in values.items():
                    if base[section][key] != value:
                        assert (section, key) in allowed, (job["network"], combo["id"], section, key)
            config = config_from_dict(combo["raw"])
            assert config.community.n_clusters == combo["k"]
            assert config.diffusion.radial_delta == combo["delta"]


def test_encoder_config_shared_by_all_combinations(r2, jobs):
    for job in jobs:
        encoder = tomllib.loads(config_to_toml(config_from_dict(job["encoder_raw"])))
        for combo in job["combinations"]:
            raw = tomllib.loads(config_to_toml(config_from_dict(combo["raw"])))
            for section in r2.ENCODER_SECTIONS:
                assert raw[section] == encoder[section]


def test_seeds_replicates(r2):
    plan = r2.load_plan(PLAN)
    jobs = r2.build_jobs(plan, CONFIGS, only=["ba"], seeds=[0, 2], ks=[50], deltas=[0.5])
    base = tomllib.loads((CONFIGS / "ba.toml").read_text(encoding="utf-8"))
    assert [j["seed_index"] for j in jobs] == [0, 2]
    zero, two = (j["combinations"][0]["raw"] for j in jobs)
    for section in ("encoder", "community", "denoiser"):
        assert zero[section]["seed"] == base[section]["seed"]
        assert two[section]["seed"] == member_seed(base[section]["seed"], 2) != base[section]["seed"]
    assert [c["id"] for c in jobs[0]["combinations"]] == ["k50__d0.5__ours"]


def test_subset_must_be_in_plan(r2):
    plan = r2.load_plan(PLAN)
    with pytest.raises(SystemExit, match="--k"):
        r2.build_jobs(plan, CONFIGS, ks=[30])
    with pytest.raises(SystemExit, match="--delta"):
        r2.build_jobs(plan, CONFIGS, deltas=[0.45])
    with pytest.raises(SystemExit, match="--only"):
        r2.build_jobs(plan, CONFIGS, only=["imdb"])


def test_measures_validation_pairs_only(r2):
    """Pool edges / control pairs are never read by the round-2 steps (training leakage: other tests)."""
    for function in (r2.run_combination, r2.get_encoder, r2.get_communities, r2.main):
        source = inspect.getsource(function)
        assert "split.pool" not in source and "control_pairs" not in source


def tiny_plan(tmp_path: Path) -> Path:
    text = PLAN.read_text(encoding="utf-8").replace("k_values = [3, 7, 20, 50, 100, 200, 500]",
                                                    "k_values = [2, 3]")
    path = tmp_path / "plan.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_end_to_end_resume_seeds_and_zip(r2, tmp_path, capsys):
    plan = tiny_plan(tmp_path)
    run_dir = tmp_path / "round2"
    args = ["--plan", str(plan), "--run-dir", str(run_dir), "--smoke", "--only", "ba", "--device", "cpu"]
    rows = r2.main(args + ["--zip"])
    assert len(rows) == 2 * 2                                 # 2 k x 2 delta, 1 seed, 1 package
    assert (tmp_path / "round2.zip").exists()
    with (run_dir / "round2_summary.csv").open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 4 and {"diffusion_auc", "clamp_only_auc", "no_diffusion_auc", "kmeans_seconds",
                                "denoiser_seconds"} <= set(table[0])
    seed_dir = run_dir / "ba" / "seed_0"
    assert (seed_dir / "encoder" / "autoencoder.pt").exists()
    assert sorted(p.name for p in (seed_dir / "communities").glob("*.pt")) == ["k_2.pt", "k_3.pt"]
    assert not list(run_dir.rglob("denoiser.pt"))
    # the clamp_only AUC depends only on k: both deltas share one K-means
    by_k = {}
    for row in rows:
        by_k.setdefault(row["k"], set()).add(row["clamp_only_auc"])
    assert all(len(v) == 1 for v in by_k.values())
    assert len({row["no_diffusion_auc"] for row in rows}) == 1   # one shared encoder
    saved = json.loads((seed_dir / "results" / "k2__d0.4__ours" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["reconstructions"] == 2 and saved["denoiser_epochs"] == 3
    config = tomllib.loads((seed_dir / "results" / "k2__d0.4__ours" / "config.toml").read_text(encoding="utf-8"))
    assert config["community"]["n_clusters"] == 2 and config["diffusion"]["radial_delta"] == 0.4

    with pytest.raises(SystemExit, match="--resume"):
        r2.main(args)
    capsys.readouterr()
    again = r2.main(args + ["--resume"])
    assert capsys.readouterr().out.count("loaded") == 4
    assert [r["diffusion_auc"] for r in again] == [r["diffusion_auc"] for r in rows]

    # extra seed for one combination later: only that one is trained; the summary keeps everything
    more = r2.main(args + ["--resume", "--seeds", "1", "--k", "3", "--delta", "0.5"])
    assert len(more) == 5
    assert (run_dir / "ba" / "seed_1" / "results" / "k3__d0.5__ours" / "metrics.json").exists()
    assert not (run_dir / "ba" / "seed_1" / "results" / "k2__d0.4__ours").exists()

    with pytest.raises(SystemExit, match="--smoke"):
        r2.main([a for a in args if a != "--smoke"] + ["--resume"])
    plan.write_text(plan.read_text(encoding="utf-8").replace("k_values = [2, 3]", "k_values = [2]"),
                    encoding="utf-8")
    with pytest.raises(SystemExit, match="plan differs"):
        r2.main(args + ["--resume"])


def test_resumed_encoder_and_communities_give_identical_results(r2, tmp_path):
    """Loading the saved encoder / K-means gives the same validation numbers as the fresh run (CPU)."""
    plan = tiny_plan(tmp_path)
    args = ["--plan", str(plan), "--smoke", "--only", "ba", "--device", "cpu", "--k", "2", "--delta", "0.4"]
    first = r2.main(args + ["--run-dir", str(tmp_path / "a")])
    # copy the encoder + communities only, then recompute the combination from them
    import shutil
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    shutil.rmtree(tmp_path / "b" / "ba" / "seed_0" / "results")
    second = r2.main(args + ["--run-dir", str(tmp_path / "b"), "--resume"])
    for key in ("diffusion_auc", "clamp_only_auc", "no_diffusion_auc"):
        assert second[0][key] == pytest.approx(first[0][key], abs=1e-12)


def test_round2b_plan(r2):
    plan = r2.load_plan(CONFIGS / "round2b.toml")
    assert plan["round"]["seeds"] == [0, 1, 2] and plan["round"]["deltas"] == [0.4]
    packages = {p["name"]: p["overrides"] for p in plan["denoiser_package"]}
    assert packages == {"ours": {"denoiser.learning_rate": 0.001, "denoiser.epochs": 5000, "denoiser.hidden_dim": 128},
                        "paper": {"denoiser.learning_rate": 0.0001, "denoiser.epochs": 10000,
                                  "denoiser.hidden_dim": 256}}
    for network, k in (("cora", 100), ("cora_structure", 50)):
        jobs = r2.build_jobs(plan, CONFIGS, only=[network], ks=[k])
        assert [j["seed_index"] for j in jobs] == [0, 1, 2]
        for job in jobs:
            assert [c["id"] for c in job["combinations"]] == [f"k{k}__d0.4__ours", f"k{k}__d0.4__paper"]
            paper = config_from_dict(job["combinations"][1]["raw"]).denoiser
            assert (paper.learning_rate, paper.epochs, paper.hidden_dim) == (1e-4, 10000, 256)
    # seed 0 / "ours" = the round-2a combination exactly
    a = r2.build_jobs(r2.load_plan(PLAN), CONFIGS, only=["cora"], ks=[100], deltas=[0.4])[0]["combinations"][0]
    b = r2.build_jobs(plan, CONFIGS, only=["cora"], ks=[100])[0]["combinations"][0]
    assert a["raw"] == b["raw"]
