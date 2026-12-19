"""Focused unit tests for the standalone EXP081 analytical runner.

Run with `uv run pytest experiments/archive/exp081/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.archive.exp081.code import analyse, compute
from experiments.archive.exp081.code import recipe as exp081
from experiments.archive.exp081.code.custom import plots as present
from experiments.fixtures import (
    fixture_path,
    payload_digest,
    read_details,
    write_fixture_json,
)
from experiments.recordings import metadata_hashes
from libraries.atomic import load_json, write_json_atomic


def test_zero_drive_has_zero_operating_point_and_variance() -> None:
    _, voltage = exp081.linear_operating_point(0.0, 1.2)
    variance = exp081.predicted_variance(np.asarray([0.0]), np.asarray([1.2]))
    assert float(voltage) == exp081.PARAMETERS["E_L_mV"]
    assert variance[0] == 0.0


def test_finite_window_has_first_zero_at_five_hz() -> None:
    transfer = exp081.complete_transfer(np.asarray([5.0]), 3.0, 1.2)
    assert abs(transfer[0]) < 1e-10


def test_empirical_simulator_replays_and_zero_drive_rests() -> None:
    rates_hz = np.asarray([0.0, 2.5])
    probes = np.asarray([1.2, 1.2])
    first = compute.simulate_features(rates_hz, probes, 8, 123)
    replay = compute.simulate_features(rates_hz, probes, 8, 123)
    assert np.array_equal(first, replay)
    assert np.all(first[0] == 0.0)
    assert np.all(first[1] >= 0.0)


@pytest.fixture
def stage_repo(tmp_path, monkeypatch):
    for module in (compute, analyse, present):
        monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setenv("EXP081_DEVICE", "cpu")
    cfg = exp081.configuration(smoke=True)
    cfg.update(
        input_rate_grid_hz=[0.0, 3.0, 25.0],
        moment_draws=8,
        distribution_draws=16,
        frequency_plot_points=40,
    )
    monkeypatch.setattr(exp081, "configuration", lambda **kwargs: cfg)

    def fixture_samples(rates, probes, draws, seed, **kwargs):
        rates, probes = np.broadcast_arrays(rates, probes)
        return (rates[..., None] * probes[..., None] * np.linspace(0, 1, draws)).astype(
            np.float32
        )

    monkeypatch.setattr(compute, "simulate_features", fixture_samples)
    return tmp_path, cfg


def run_directory(repo, identity):
    if Path(identity).is_absolute():
        return Path(identity)
    if "-r" in identity:
        return fixture_path(repo / "experiments", identity)
    return repo / "experiments/archive/exp081/data/live" / identity.split("-")[-1]


def test_independent_stages_pin_v3_and_preserve_measurements(stage_repo, monkeypatch):
    repo, cfg = stage_repo
    compute_id = compute.compute()
    upstream = run_directory(repo, compute_id)
    compute_record = read_details(upstream)

    assert compute_record["inputs"] == {}
    before = payload_digest(upstream)
    artifact_units = {
        p.name for p in upstream.iterdir() if p.is_dir() or p.suffix == ".svg"
    }
    assert sorted(
        p.name
        for p in upstream.iterdir()
        if p.name not in artifact_units | {"run.json", "details.json"}
    ) == [
        "distribution_samples.npz",
        "feature_samples.npz",
    ]
    monkeypatch.setattr(
        compute, "simulate_features", lambda *a, **k: pytest.fail("upstream simulation")
    )
    analysis_id = analyse.analyse(compute_id)
    analysis_root = run_directory(repo, analysis_id)
    with (
        np.load(upstream / "feature_samples.npz") as raw,
        np.load(analysis_root / "moments.npz") as moments,
    ):
        np.testing.assert_array_equal(
            moments["empirical_mean_mV"], raw["samples_mV"].mean(axis=-1)
        )
        np.testing.assert_array_equal(
            moments["empirical_sd_mV"], raw["samples_mV"].std(axis=-1, ddof=1)
        )
    with np.load(analysis_root / "histograms.npz") as histogram:
        np.testing.assert_allclose(histogram["probability"].sum(axis=1), 1)
    assert not list((repo / "experiments").glob("archive/exp*/data/run[0-9]*"))
    monkeypatch.setattr(
        analyse, "analyse", lambda *a, **k: pytest.fail("upstream analysis")
    )
    monkeypatch.setattr(
        exp081,
        "complete_transfer",
        lambda *a, **k: pytest.fail("new analytical calculation"),
    )
    present_id = present.present(analysis_id)
    output = run_directory(repo, present_id)
    record = read_details(output)

    assert record["stage"] == "present"
    assert record["inputs"]["analysis"]["run_id"] == analysis_id
    assert record["inputs"]["compute"]["run_id"] == compute_id
    assert all(p.is_file() for p in output.iterdir())
    assert len(list(output.glob("*.svg"))) == 4
    assert load_json(output / "numbers.json") == load_json(
        analysis_root / "results.json"
    )
    assert record["execution"]["configuration"] == cfg
    assert payload_digest(upstream) == before
    assert not (repo / ".artifacts").exists()
    assert not list((repo / "experiments").glob("archive/exp*/data/run[0-9]*"))


@pytest.mark.parametrize("stage", ["compute", "analyse"])
def test_downstream_rejects_non_v4_even_when_typed(stage_repo, stage):
    repo, cfg = stage_repo
    identity = f"exp081-r001-{stage}"
    directory = run_directory(repo, identity)
    directory.mkdir(parents=True)
    write_fixture_json(
        directory / "details.json",
        {
            "schema": "pinglab.run/v3",
            "run_id": identity,
            "experiment": "exp081",
            "collection": "demo",
            "origin": "local",
            "stage": stage,
            "inputs": {},
            "created_at": "2026-08-27T12:00:00+00:00",
            "provenance": {},
            "execution": {"configuration": cfg},
            "payload_digest": payload_digest(directory),
        },
    )
    with pytest.raises(ValueError, match="migrate old records"):
        (analyse.analyse if stage == "compute" else present.present)(identity)
    assert len(list((repo / "experiments/archive/exp081/data").iterdir())) == 1


def test_wrong_stage_and_tampered_evidence_are_rejected(stage_repo):
    repo, _ = stage_repo
    identity = compute.compute()
    with pytest.raises(ValueError, match="Input does not match"):
        present.present(identity)
    analysis_id = analyse.analyse(identity)
    root = run_directory(repo, identity)
    manifest = load_json(root / "details.json")
    manifest["execution"]["configuration"]["seed"] = 999
    write_json_atomic(root / "details.json", manifest)
    with pytest.raises(ValueError, match="recipe|configuration|changed"):
        present.present(analysis_id)
    (root / "feature_samples.npz").write_bytes(b"invalid archive")
    with pytest.raises(ValueError):
        analyse.analyse(identity)


def test_failed_analysis_remains_hidden(stage_repo):
    repo, _ = stage_repo
    identity = compute.compute()
    root = run_directory(repo, identity)
    path = root / "feature_samples.npz"
    with np.load(path) as data:
        arrays = dict(data)
    arrays["samples_mV"][0, 0, 0] = np.nan
    np.savez_compressed(path, **arrays)
    record = load_json(root / "details.json")
    record["payload_digest"] = payload_digest(root)
    write_json_atomic(root / "details.json", record)
    write_json_atomic(root.parent / "fingerprints.json", metadata_hashes(root.parent))
    with pytest.raises(ValueError, match="sample shape"):
        analyse.analyse(identity)
    assert not list((repo / "experiments/archive/exp081/data").glob("exp081-*-analyse"))
    assert not (repo / "experiments/archive/exp081/data/live/analyse").exists()


def test_zero_sample_summary_has_no_nonfinite_json():
    summary = analyse.summarize(np.zeros(3), np.zeros(3))
    assert summary == {
        "pearson_r": None,
        "mean_absolute_error_mV": 0.0,
        "median_predicted_empirical_ratio": None,
    }


@pytest.mark.parametrize("name", ["compute", "analyse", "present"])
def test_stage_cli_help_and_explicit_sources(tmp_path, name):
    script = Path(__file__).parent / (
        "custom/plots.py" if name == "present" else f"{name}.py"
    )
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--run-id" not in result.stdout
    if name == "present":
        result = subprocess.run(
            [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode != 0 and "--source" in result.stderr
    assert not (tmp_path / "experiments").exists()
