"""Regression checks against the saved evidence for Figures 2–8."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from experiments.exp183.code import analyse, recipe

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data/live"
DATA = LIVE / "analyse"


def test_binding():
    evidence = json.loads((ROOT / "report/assets/evidence.json").read_text())
    assert evidence["fingerprints"] == json.loads(
        (LIVE / "fingerprints.json").read_text()
    )
    assert evidence["analysis_run"] == "exp183/live/analyse"
    assert evidence["compute_runs"] == {"compute": "exp183/live/compute"}


def test_inputs():
    network = json.loads((DATA / "deck_network.json").read_text())
    assert np.load(DATA / "pixels.npy").size == network["sizes"]["drive_A"] == 784
    with np.load(DATA / "deck_inputs.npz") as inputs:
        assert inputs["w"].shape == (2, 28, 28)
        assert inputs["heat"].shape == (3, 20, 60)
        np.testing.assert_array_equal(inputs["traces"], inputs["heat"][0, :2].T)
        assert inputs["means"].shape == (3, 60)
        assert np.std(inputs["means"][2]) < np.std(inputs["means"][0])


@pytest.mark.parametrize("key", ["weak", "private"])
def test_example(key):
    case = json.loads((DATA / f"deck_{key}.json").read_text())
    settings = dict(
        recipe.phase_configuration(trained=True), independent_pre_onset_peaks=True
    )
    with np.load(DATA / f"deck_{key}.npz") as raw:
        spikes = {
            k.removeprefix("spikes_"): raw[k] for k in raw if k.startswith("spikes_")
        }
        phase = analyse.relative_phase(spikes, case["cfg"], settings)
        for name, values in phase.items():
            np.testing.assert_allclose(values, raw["phase_" + name])
    cycles = phase["unwrapped_cycles"][phase["time_ms"] >= 800]
    assert abs(np.nanmean(np.exp(2j * np.pi * cycles))) == pytest.approx(case["plv"])
    for window, bounds in case["windows"].items():
        assert analyse.window_gamma(phase, *bounds) == pytest.approx(
            case["gamma_hz"][window]
        )


def rows(name):
    folder = LIVE / "compute" if name == "uniform_trials" else DATA
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_sweep():
    groups = defaultdict(dict)
    weights = {float(row["k"]): float(row["e"]) for row in rows("coupling")}
    assert len(weights) == 12
    for trial in rows("uniform_trials"):
        assert weights[float(trial["k"])] == float(trial["e"])
        key = tuple(float(trial[k]) for k in ("rho", "k", "gap"))
        seed = int(float(trial["seed"]))
        assert seed not in groups[key]
        groups[key][seed] = trial
    assert len(groups) == 7 * 12 * 13
    selected = rows("moderate")
    assert len({float(row["rho"]) for row in selected}) == 7
    for row in selected:
        trials = groups[float(row["rho"]), 10, 0.6]
        for field in ("plv", "control_plv"):
            for seed, trial in trials.items():
                assert float(row[f"{field}{seed}"]) == float(trial[field])
            assert float(row[field]) == pytest.approx(
                np.mean([float(t[field]) for t in trials.values()])
            )
    for cell in rows("uniform_cells"):
        trials = groups.pop(tuple(float(cell[k]) for k in ("rho", "k", "gap")))
        assert set(trials) == {8801, 8803, 8805, 8807}
        assert float(cell["plv"]) == pytest.approx(
            np.mean([float(t["plv"]) for t in trials.values()])
        )
    assert not groups
