"""Exp054 stage contracts with synthetic recordings, never production simulation.

Run with `uv run pytest experiments/exp054/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

import numpy as np
import pytest
from pingstore import live as core
from pingstore.library import (
    PingstoreError,
)
from pingstore.live import read_stage, verify, workspace

from experiments.exp054.code import analyse, compute, recipe
from experiments.exp054.code import analyse as measurements
from experiments.exp054.code.custom import evidence


def recording(cfg):
    result = {
        "dt": np.float32(cfg["dt_ms"]),
        "T": np.int32(cfg["sim_ms"] / cfg["dt_ms"]),
        "n_trials": np.int32(1),
        "n_e": np.int32(cfg["n_e"]),
        "n_i": np.int32(cfg["n_i"]),
    }
    rng = np.random.default_rng(42)
    for prefix, width in (("e", cfg["n_e"]), ("i", cfg["n_i"]), ("out", 10)):
        slots = np.sort(rng.choice(int(result["T"]) * width, size=1500, replace=False))
        result.update(
            {
                f"{prefix}_trial": np.zeros(len(slots), np.int32),
                f"{prefix}_t": (slots // width).astype(np.int32),
                f"{prefix}_cell": (slots % width).astype(np.int32),
            }
        )
    return result


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for module in (compute, analyse):
        monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(
        core, "capture_code", lambda *a: {"git_commit": "fixture", "dirty": False}
    )
    monkeypatch.setenv("PINGLAB_SMOKE", "1")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    calls = []
    cfg = recipe.configuration(smoke=True)
    data = recording(cfg)

    def simulate(cfg, item, output, device):
        calls.append(item)
        compact = {k: v for k, v in data.items() if not k.startswith("out_")}
        burn = int(cfg["burn_ms"] / cfg["dt_ms"])
        for population in ("e", "i"):
            keep = compact[f"{population}_t"] >= burn
            for field in ("trial", "t", "cell"):
                compact[f"{population}_{field}"] = compact[f"{population}_{field}"][
                    keep
                ]
        compact["recording_start_step"] = np.int32(burn)
        np.savez_compressed(output, **compact)
        return {"job": item, "graph_digest": "fixture"}

    monkeypatch.setattr(compute, "simulate_probe", simulate)
    return tmp_path, calls


@pytest.mark.parametrize("smoke", [False, True])
def test_population_recipe_and_input_channels(smoke):
    current = recipe.configuration(smoke=smoke)
    assert current["n_e"] == 1024 and current["n_i"] == 256
    assert current["dt_ms"] == 0.1
    assert current["tau_gaba_ms"] == 6.0
    assert recipe.validate(current) == current
    assert "mean_field" not in current
    for cfg in (current,):
        assert recipe.validate(cfg) == cfg
        assert cfg["encoder_seed"] == 43
        assert cfg["biophysics"]["tau_ampa_ms"] == 2.0
        assert recipe.recording(cfg).window.start_step == round(
            cfg["burn_ms"] / cfg["dt_ms"]
        )
        assert len(recipe.jobs(cfg)) == (51 if smoke else 136)
    for invalid in (
        {**current, "n_e": 256},
        {**current, "n_i": 1024},
        {**current, "schema": "exp054.recipe/v999"},
        {**current, "tau_gaba_ms": 9.0},
        {**current, "dt_ms": 0.25},
    ):
        with pytest.raises(PingstoreError, match="recipe"):
            recipe.validate(invalid)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_raster_timestep_matches_recording_precision(tmp_path, dtype):
    cfg = recipe.configuration()
    data = recording(cfg)
    data["dt"] = dtype(0.1)
    path = tmp_path / "rasters.npz"
    np.savez_compressed(path, **data)
    evidence.raster(path, cfg)
    data["dt"] = np.nextafter(dtype(0.1), dtype(1.0))
    np.savez_compressed(path, **data)
    with pytest.raises(PingstoreError, match="dimensions"):
        evidence.raster(path, cfg)


@pytest.mark.parametrize("smoke,count,points", [(False, 136, 11), (True, 51, 6)])
def test_preserved_recipe_and_shared_origin(smoke, count, points):
    cfg = recipe.configuration(smoke=smoke)
    assert len(recipe.jobs(cfg)) == count
    assert len(cfg["wei_mean"]) == len(cfg["wie_mean"]) == points
    assert recipe.turnon_points(cfg)[-1] == ("C", points - 1, points - 1)
    assert "mean_field" not in cfg
    assert len({j["id"] for j in recipe.jobs(cfg)}) == count


def test_nan_codec(tmp_path):
    document = {
        "ac": np.array([np.nan, 1.0, 2.0]),
        "missing": np.nan,
        "spikes": np.array([0, 1], np.int8),
    }
    evidence.write(tmp_path, document)
    restored = evidence.read(tmp_path)
    np.testing.assert_array_equal(restored["ac"], document["ac"])
    assert np.isnan(restored["missing"]) and restored["spikes"].dtype == np.int8


@pytest.mark.parametrize(
    "damage", ["dt", "trial", "range", "duplicate", "fields", "object"]
)
def test_bad_recordings_are_rejected(tmp_path, damage):
    cfg = recipe.configuration(smoke=True)
    data = recording(cfg)
    if damage == "dt":
        data["dt"] = np.float32(0.5)
    elif damage == "trial":
        data["e_trial"][0] = 1
    elif damage == "range":
        data["e_cell"][0] = cfg["n_e"]
    elif damage == "duplicate":
        for field in ("trial", "t", "cell"):
            data[f"e_{field}"][1] = data[f"e_{field}"][0]
    elif damage == "fields":
        del data["out_cell"]
    else:
        data["e_t"] = data["e_t"].astype(object)
    np.savez(tmp_path / "rasters.npz", **data)
    with pytest.raises((PingstoreError, ValueError)):
        evidence.raster(tmp_path / "rasters.npz", cfg)


def test_measured_rates_use_post_burn_full_populations(tmp_path):
    cfg = recipe.configuration(smoke=True)
    data = recording(cfg)
    e, i = measurements.dense(data, cfg)
    assert e.shape == (3000, 1024) and i.shape == (3000, 256)
    count = np.count_nonzero(data["e_t"] >= 1000)
    assert measurements.score(e, cfg)["rate"] == count / (1024 * 0.3)


def test_contrast_can_reach_one_and_silent_data_remain_undefined():
    from snnlab.analysis import rhythmicity_scalars

    lags = np.arange(8, dtype=float)
    result = rhythmicity_scalars(lags, [np.nan, 4, 4, 0, 0, 0, 1, 1], [0.5], [1])
    assert result["contrast"] == 1.0
    cfg = recipe.configuration()
    steps = round((cfg["sim_ms"] - cfg["burn_ms"]) / cfg["dt_ms"])
    result = measurements.score(np.zeros((steps, cfg["n_e"]), np.int8), cfg)
    assert np.isnan(result["contrast"])


def test_postburn_sparse_evidence_preserves_all_analysis_inputs(tmp_path):
    cfg = recipe.configuration(smoke=True)
    full = recording(cfg)
    burn = int(cfg["burn_ms"] / cfg["dt_ms"])
    lean = {k: v for k, v in full.items() if not k.startswith("out_")}
    for population in ("e", "i"):
        keep = lean[f"{population}_t"] >= burn
        for field in ("trial", "t", "cell"):
            key = f"{population}_{field}"
            lean[key] = lean[key][keep]
    lean["recording_start_step"] = np.int32(burn)
    path = tmp_path / "rasters.npz"
    np.savez_compressed(path, **lean)
    validated = evidence.raster(path, cfg)
    for original, selected in zip(
        measurements.dense(full, cfg), measurements.dense(validated, cfg), strict=True
    ):
        np.testing.assert_array_equal(original, selected)
    lean["recording_start_step"] = np.int32(burn + 1)
    np.savez_compressed(path, **lean)
    with pytest.raises(PingstoreError, match="dimensions differ"):
        evidence.raster(path, cfg)


def test_live_pipeline_and_failed_replacement(lab, monkeypatch):
    root, calls = lab
    slot = workspace(root / "experiments", recipe.SLUG)
    compute.compute()
    assert len(calls) == 51
    analyse.analyse()
    before = verify(slot)
    assert read_stage(slot, "analyse").file("results.json").is_file()

    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(compute, "simulate_probe", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        compute.compute()
    assert verify(slot) == before
    read_stage(slot, "compute").file("recordings.json").write_text("{}")
    with pytest.raises(PingstoreError):
        analyse.analyse()
