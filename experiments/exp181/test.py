"""Non-simulating checks of cycle capture and intervention logic."""

import numpy as np
import pytest
from experiments.exp181 import recipe
from experiments.exp181.analyse import (
    causal_responses,
    circular_difference,
    clock,
    locking,
    score,
)


def periodic(cfg, hz=40, offset_ms=0):
    x = np.zeros((round(cfg["duration_ms"] / cfg["dt_ms"]), 4), dtype=np.uint8)
    peaks = np.arange(100 + offset_ms, cfg["duration_ms"] - 100, 1000 / hz)
    x[np.round(peaks / cfg["dt_ms"]).astype(int)] = 1
    return x


def test_locked_lag_and_frequency_mismatch():
    cfg = recipe.configuration()
    a = clock(periodic(cfg), cfg)
    b = clock(periodic(cfg, offset_ms=5), cfg)
    same = locking(a, b, cfg, cfg["response_window_ms"])
    assert same["locked"]
    assert same["mean_phase_cycles"] == pytest.approx(-0.2, abs=1e-8)
    mismatch = locking(
        a, clock(periodic(cfg, hz=43), cfg), cfg, cfg["response_window_ms"]
    )
    assert not mismatch["locked"]
    assert mismatch["drift_range_cycles"] > 2


def test_missing_cycles_cannot_pass_as_locking():
    cfg = recipe.configuration()
    a = clock(periodic(cfg), cfg)
    half = clock(periodic(cfg, hz=20), cfg)
    assert not locking(a, half, cfg, cfg["response_window_ms"])["locked"]
    silent = clock(np.zeros_like(periodic(cfg)), cfg)
    assert not locking(a, silent, cfg, cfg["response_window_ms"])["valid"]


def test_sender_intervention_preserves_pre_events_and_post_counts():
    cfg = recipe.configuration()
    source = periodic(cfg)
    lo = round(cfg["intervention_ms"] / cfg["dt_ms"])
    for shift in cfg["timing_shifts_ms"]:
        changed = recipe.shifted_sender(source, cfg, shift)
        np.testing.assert_array_equal(changed[:lo], source[:lo])
        np.testing.assert_array_equal(changed[lo:].sum(0), source[lo:].sum(0))
    assert circular_difference(0.49, -0.49) == pytest.approx(-0.02)


def test_invalid_time_grid_rejected():
    with pytest.raises(ValueError, match="timestep grid"):
        recipe.configuration(timing_shifts_ms=[0, 0.123])


def test_causal_readout_distinguishes_tracking_from_unchanged_receiver():
    cfg = recipe.configuration()
    sender = periodic(cfg)
    rows = []
    for coupling in (0.0, 1.0):
        for shift in cfg["timing_shifts_ms"]:
            delivered = recipe.shifted_sender(sender, cfg, shift)
            receiver = delivered if coupling else sender
            measured, _ = score(
                {"A_E": sender, "A_I": sender, "B_I": receiver}, cfg, delivered
            )
            rows.append(
                dict(
                    name=f"{coupling}-{shift}",
                    kind="replay",
                    seed=188,
                    coupling_us=coupling,
                    shift_ms=shift,
                    **measured,
                )
            )
    responses = causal_responses(rows, cfg)
    connected = [r for r in responses if r["coupling_us"] > 0]
    disconnected = [r for r in responses if r["coupling_us"] == 0]
    assert all(r["follows"] for r in connected)
    assert all(abs(r["recapture_error_cycles"]) < 1e-10 for r in connected)
    assert all(abs(r["b_response_cycles"]) < 1e-10 for r in disconnected)
    assert not any(r["follows"] for r in disconnected)
    for row in rows:
        if row["coupling_us"] > 0 and row["shift_ms"] != 0:
            row["after"] = {**row["after"], "locked": False, "drift_range_cycles": 1.1}
    slipping = [r for r in causal_responses(rows, cfg) if r["coupling_us"] > 0]
    assert all(r["phase_tracks_intervention"] for r in slipping)
    assert not any(r["follows"] for r in slipping)


def test_peak_calibration_does_not_depend_on_post_intervention_amplitude():
    cfg = recipe.configuration()
    original = np.zeros((round(cfg["duration_ms"] / cfg["dt_ms"]), 16), dtype=np.uint8)
    original[:, 0] = periodic(cfg)[:, 0]
    changed = original.copy()
    onset = round(cfg["intervention_ms"] / cfg["dt_ms"])
    changed[onset:] = original[onset:, :1]
    a, b = clock(original, cfg), clock(changed, cfg)
    lo, hi = [round(v / cfg["dt_ms"]) for v in cfg["baseline_window_ms"]]
    np.testing.assert_array_equal(a["phase_cycles"][lo:hi], b["phase_cycles"][lo:hi])
