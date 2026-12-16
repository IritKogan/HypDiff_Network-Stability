"""scripts/hepth_conditional_memory.py: the memory measurement (the GPU itself is faked or absent here)."""

from __future__ import annotations

import importlib.util
import json
import time

import numpy as np
import pytest
import torch

from hypstab.collection import hepth_encoder as HE

from tests.hypstab_tests.test_hepth_conditional import COMBINED, COND, CSCRIPT, RANK, T
from tests.hypstab_tests.test_hepth_diffusion import SCRIPT, _run, setup  # noqa: F401
from tests.hypstab_tests.test_hepth_encoder import CONFIG, _write_synthetic

MSCRIPT = SCRIPT.with_name("hepth_conditional_memory.py")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("memory_script", MSCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_gpu(monkeypatch):
    state = {"used": 1000, "error": None, "reading": None}

    def info():
        if state["error"]:
            raise state["error"]
        return state["reading"] or ((6000 - state["used"]) * 2**20, 6000 * 2**20)

    monkeypatch.setattr(torch.cuda, "mem_get_info", info)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 100 * 2**20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 200 * 2**20)
    return state


def test_polling_sees_a_peak_inside_a_phase_and_keeps_phases_apart(script, fake_gpu):
    state = fake_gpu
    peaks = script.PhasePeaks(True, 0.002)

    def spike():
        time.sleep(0.03)
        state["used"] = 5500                                        # gone again before the phase ends
        time.sleep(0.05)
        state["used"] = 1200
        time.sleep(0.03)
        return "value"

    assert peaks.run("a", spike) == "value"
    peaks.run("b", lambda: time.sleep(0.02))
    assert peaks.phases["a"]["device_used_mb_polled"] == 5500 and peaks.phases["b"]["device_used_mb_polled"] == 1200
    assert peaks.phases["a"]["allocated_mb"] == 100 and peaks.phases["a"]["polls"] > 5
    with pytest.raises(RuntimeError):
        peaks.run("c", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert "c" in peaks.phases                                      # a failing phase keeps its peaks and its own error
    assert script.judge({k: peaks.phases[k] for k in "ab"}, 5.0)[0] == "outside the limit"
    assert script.judge({"b": peaks.phases["b"]}, 5.0) == ("within the limit", 1200)


def test_a_failed_or_empty_measurement_is_never_within_the_limit(script, fake_gpu):
    peaks = script.PhasePeaks(True, 0.002)
    peaks.run("good", lambda: time.sleep(0.02))
    fake_gpu["error"] = RuntimeError("driver")
    assert peaks.run("failed at once", lambda: time.sleep(0.02) or 7) == 7                 # the work itself goes on
    fake_gpu["error"] = None

    def fails_later():
        time.sleep(0.02)
        fake_gpu["error"] = RuntimeError("driver")
        time.sleep(0.02)
        fake_gpu["error"] = None

    peaks.run("failed later", fails_later)
    for free, total in ((6000 * 2**20, 6000 * 2**20), (0, 0), (7, 5)):                     # nothing used / impossible values
        fake_gpu["reading"] = (free, total)
        peaks.run(f"reading {free} {total}", lambda: time.sleep(0.01))
    fake_gpu["reading"] = None
    peaks.run("good again", lambda: time.sleep(0.02))
    for name, p in peaks.phases.items():
        assert (p["device_used_mb_polled"] is None) == (not name.startswith("good")) == bool(p["poll_error"]), name
    assert "driver" in peaks.phases["failed later"]["poll_error"]
    assert peaks.phases["reading 6291456000 6291456000"]["poll_error"] == "no valid reading"
    assert script.judge(peaks.phases, 5.0) == ("not measured", 1000)
    assert script.judge(peaks.phases, 0.5)[0] == "outside the limit"                       # one valid excess is enough
    assert script.judge({}, 5.0) == ("not measured", None)


def test_spans_are_the_runs_own_batches(script, setup):  # noqa: F811
    _, train, _, _ = setup
    groups = [list(map(int, g)) for g in HE.batches(train, np.arange(len(train)), 400)]
    assert len(groups) > 2
    spans, sizes = script.representative_examples(train, 400)
    nodes = [sum(len(train[i].ex.nodes) for i in g) for g in groups]
    edges = [sum(len(train[i].ex.edges) for i in g) for g in groups]
    assert max(s["nodes"] for s in sizes) == max(nodes) and max(s["visible_edges"] for s in sizes) == max(edges)
    assert [i for s in sizes for i in groups[s["batch"]]] == [i for span in spans for i in span]
    for span in spans:
        again = [[span[j] for j in g] for g in HE.batches([train[i] for i in span], np.arange(len(span)), 400)]
        assert all(g in groups for g in again) and len(again) in (1, 2)


def test_script_measures_a_finished_run_without_touching_it(tmp_path):
    path, papers, rows = _write_synthetic(tmp_path)
    enc = _run(SCRIPT.with_name("hepth_encoder.py"), [
        "--config", str(CONFIG), "--edges", str(path), "--run-dir", str(tmp_path / "enc"),
        *[a for s in (f"data.expected_papers={papers}", f"data.expected_rows={rows}", "encoder.max_epochs=1", "encoder.dim=16",
                      "split.train_share=0.6", "split.validation_share=0.2", "encoder_training.train_first_year=1995",
                      "encoder_training.max_centres_per_damage=5", "encoder_training.val_max_centres_per_damage=5",
                      "encoder_training.val_series=1", "encoder_training.holdout_val_series=1", "features.pe_dim=2", "run.device='cpu'")
          for a in ("--set", s)]])
    assert enc.returncode == 0, enc.stderr[-2000:]
    run = tmp_path / "cond"
    sets = ("denoiser.width=16", "denoiser.layers=2", "examples.train_max_centres_per_damage=5", "examples.val_max_centres_per_damage=5",
            f"diffusion.timesteps={T}", "diagnostics.steps=[39, 20, 0]", "diagnostics.t_ranges=[0, 10, 40]", "epoch_choice.chain_steps=5")
    for conf, name in ((COMBINED, "combined"), (RANK, "rank")):
        ref = _run(SCRIPT, ["--config", str(conf), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir",
                            str(tmp_path / name), *[a for s in sets[:4] for a in ("--set", s)]])
        assert ref.returncode == 0, ref.stderr[-2000:]
    done = _run(CSCRIPT, ["--config", str(COND), "--encoder-run", str(tmp_path / "enc"), "--edges", str(path), "--smoke", "--run-dir",
                          str(run), "--reference-run", str(tmp_path / "combined"), "--reference-run", str(tmp_path / "rank"), *[a for s in sets for a in ("--set", s)]])
    assert done.returncode == 0, done.stderr[-3000:]
    state = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()}
    args = ["--run", str(run), "--encoder-run", str(tmp_path / "enc"), "--output", str(tmp_path / "mem")]
    assert "smoke run" in _run(MSCRIPT, args).stderr
    out = _run(MSCRIPT, [*args, "--allow-smoke"])
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-3000:]
    report = json.loads((tmp_path / "mem" / "memory.json").read_text())
    assert report["verdict"] == "not measured" and report["capacity_mb_reported"] is None        # no GPU: never "within"
    assert list(report["phases"]) == ["start: context and encoder", "communities", "training: 2 epochs", "reference models",
                                      "sampling: validation", "sampling: holdout"]
    assert set(report["sampling_batches"]) == {"validation", "holdout"} and report["chain_steps"] == T
    assert set(report["reference_models"]) == {"direct_combined", "direct_rank"}
    assert "0 computed" in out.stdout                                                             # the run's own partitions
    assert state == {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()}
    assert "exists" in _run(MSCRIPT, [*args, "--allow-smoke"]).stderr

    again = [*args[:-1], str(tmp_path / "mem2"), "--allow-smoke"]
    cache = run / "communities_fixed.pt"
    entries = torch.load(cache, weights_only=False)
    torch.save(dict(list(entries.items())[1:]), cache)                          # one partition missing: nothing is recomputed
    refused = _run(MSCRIPT, again)
    assert refused.returncode != 0 and "partitions missing" in refused.stderr and not (tmp_path / "mem2").exists()
    torch.save(entries, cache)
    weights = tmp_path / "rank" / "denoiser_fixed.pt"
    torch.save({k: v + 1 for k, v in torch.load(weights, weights_only=True).items()}, weights)
    assert "SHA-256 differs" in _run(MSCRIPT, again).stderr
    weights.unlink()
    assert "reference model direct_rank is not at" in _run(MSCRIPT, again).stderr
