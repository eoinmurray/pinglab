"""Cycle-based phase locking and paired causal timing response; no simulation."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import numpy as np
from experiments.exp181 import recipe
from pingstore.library import source_run, stage_run
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def clock(spikes, cfg):
    """Unwrapped cycle phase interpolated between native I-population peaks.

    No forced frequency/bandpass. Outside successive detected peaks phase is NaN.
    Retain raw rates and peaks so missing cycles cannot be hidden by PLV alone.
    """
    dt = cfg["dt_ms"]
    rate = gaussian_filter1d(
        spikes.mean(1).astype(float) * 1000 / dt, cfg["smoothing_ms"] / dt
    )
    lo, hi = (
        round(cfg["baseline_window_ms"][0] / dt),
        round(cfg["baseline_window_ms"][1] / dt),
    )
    prominence = max(
        cfg["peak_prominence_floor_hz"],
        cfg["peak_prominence_fraction"] * np.ptp(rate[lo:hi]),
    )
    peaks = find_peaks(
        rate, distance=round(cfg["peak_spacing_ms"] / dt), prominence=prominence
    )[0]
    phase = np.full(len(rate), np.nan)
    if len(peaks) >= 2:
        phase[peaks[0] : peaks[-1] + 1] = np.interp(
            np.arange(peaks[0], peaks[-1] + 1), peaks, np.arange(len(peaks))
        )
    return dict(rate=rate, peaks_ms=peaks * dt, phase_cycles=phase)


def locking(a, b, cfg, window):
    lo, hi = [round(v / cfg["dt_ms"]) for v in window]
    pa, pb = a["phase_cycles"][lo:hi], b["phase_cycles"][lo:hi]
    valid = np.isfinite(pa) & np.isfinite(pb)
    if valid.mean() < 0.99:
        return dict(valid=False, coverage_fraction=float(valid.mean()), locked=False)
    delta = pb[valid] - pa[valid]
    vector = np.mean(np.exp(2j * np.pi * delta))
    time = np.arange(lo, hi)[valid] * cfg["dt_ms"] / 1000
    frequencies = [
        (p[valid][-1] - p[valid][0]) / (time[-1] - time[0]) for p in (pa, pb)
    ]
    drift = float(np.ptp(delta))
    gamma = all(
        cfg["minimum_frequency_hz"] <= f <= cfg["maximum_frequency_hz"]
        for f in frequencies
    )
    locked = (
        gamma
        and abs(frequencies[1] - frequencies[0])
        <= cfg["maximum_frequency_difference_hz"]
        and abs(vector) >= cfg["minimum_plv"]
        and drift <= cfg["maximum_drift_cycles"]
    )
    return dict(
        valid=True,
        coverage_fraction=float(valid.mean()),
        plv=float(abs(vector)),
        mean_phase_cycles=float(np.angle(vector) / (2 * np.pi)),
        drift_range_cycles=drift,
        a_frequency_hz=float(frequencies[0]),
        b_frequency_hz=float(frequencies[1]),
        a_peak_count=int(
            np.sum((a["peaks_ms"] >= window[0]) & (a["peaks_ms"] < window[1]))
        ),
        b_peak_count=int(
            np.sum((b["peaks_ms"] >= window[0]) & (b["peaks_ms"] < window[1]))
        ),
        locked=bool(locked),
    )


def circular_difference(x, y):
    return float(np.angle(np.exp(2j * np.pi * (x - y))) / (2 * np.pi))


def score(spikes, cfg, delivered=None):
    clocks = {c: clock(spikes[c + "_I"], cfg) for c in "AB"}
    delivered_clock = (
        clock(delivered, cfg) if delivered is not None else clock(spikes["A_E"], cfg)
    )
    result = {
        name: locking(clocks["A"], clocks["B"], cfg, cfg[window])
        for name, window in (
            ("before", "baseline_window_ms"),
            ("after", "response_window_ms"),
        )
    }
    result["delivered_after"] = locking(
        delivered_clock, clocks["B"], cfg, cfg["response_window_ms"]
    )
    return result, clocks


def causal_responses(rows, cfg):
    """Paired circular phase displacement and recovery relative to delivered spikes."""
    responses = []
    for row in rows:
        if row["kind"] != "replay" or row["shift_ms"] == 0:
            continue
        base = next(
            r
            for r in rows
            if r["kind"] == "replay"
            and r["seed"] == row["seed"]
            and r["coupling_us"] == row["coupling_us"]
            and r["shift_ms"] == 0
        )
        if not all(
            r[w]["valid"] for r in (row, base) for w in ("after", "delivered_after")
        ):
            responses.append(dict(name=row["name"], valid=False))
            continue
        response = circular_difference(
            row["after"]["mean_phase_cycles"], base["after"]["mean_phase_cycles"]
        )
        expected = -row["shift_ms"] * base["after"]["a_frequency_hz"] / 1000
        error = circular_difference(
            row["delivered_after"]["mean_phase_cycles"],
            base["delivered_after"]["mean_phase_cycles"],
        )
        tracks = (
            base["after"].get("plv", 0) >= cfg["minimum_plv"]
            and row["after"].get("plv", 0) >= cfg["minimum_plv"]
            and abs(error) <= cfg["maximum_recapture_error_cycles"]
            and response * expected > 0
            and abs(response) >= cfg["minimum_response_fraction"] * abs(expected)
        )
        follows = (
            base["before"]["locked"]
            and base["after"]["locked"]
            and row["before"]["locked"]
            and row["after"]["locked"]
            and row["delivered_after"]["locked"]
            and abs(error) <= cfg["maximum_recapture_error_cycles"]
            and response * expected > 0
            and abs(response) >= cfg["minimum_response_fraction"] * abs(expected)
        )
        responses.append(
            dict(
                name=row["name"],
                seed=row["seed"],
                coupling_us=row["coupling_us"],
                shift_ms=row["shift_ms"],
                valid=True,
                b_response_cycles=response,
                b_response_ms=-1000 * response / base["after"]["a_frequency_hz"],
                expected_response_cycles=expected,
                recapture_error_cycles=error,
                phase_tracks_intervention=bool(tracks),
                follows=bool(follows),
            )
        )
    return responses


def figure_inputs(identity):
    """Require every fixed Figure 1 counterfactual, with no tuning-run inputs."""
    source = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="compute"
    )
    cfg = json.loads(source.file("configuration.json").read_text())
    suite = json.loads(source.file("suite.json").read_text())
    reference = recipe.configuration()
    # The archived v1 configuration contains retired exploratory settings. Only
    # its scientific settings used by this figure are accepted here.
    for key, value in reference.items():
        if key in {"schema", "coupling_us"}:
            continue
        if cfg.get(key) != value:
            raise ValueError(f"Figure 1 configuration mismatch: {key}")
    if suite["selected_coupling_us"] != reference["coupling_us"]:
        raise ValueError("Figure 1 requires its fixed connected coupling")
    expected = {
        (seed, coupling, kind, shift)
        for seed in reference["seeds"]
        for coupling in (0.0, reference["coupling_us"])
        for kind, shifts in (("live", [0.0]), ("replay", reference["timing_shifts_ms"]))
        for shift in shifts
    }
    found = [
        (c["seed"], c["coupling_us"], c["kind"], c["shift_ms"]) for c in suite["cases"]
    ]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("Missing, duplicate or unrelated Figure 1 cases")
    return source, cfg, suite


def analyse(identity):
    start = perf_counter()
    source, cfg, suite = figure_inputs(identity)
    rows, traces = [], {}
    for case in suite["cases"]:
        with np.load(source.file(case["name"], "spikes.npz")) as data:
            spikes = dict(data)
        delivered = None
        if case["kind"] == "replay":
            with np.load(source.file(case["sender_case"], "spikes.npz")) as data:
                delivered = recipe.shifted_sender(data["A_E"], cfg, case["shift_ms"])
                onset = round(cfg["intervention_ms"] / cfg["dt_ms"])
                for key in ("A_E", "A_I"):
                    np.testing.assert_array_equal(spikes[key], data[key])
                for key in ("B_E", "B_I"):
                    np.testing.assert_array_equal(
                        spikes[key][:onset], data[key][:onset]
                    )
                    if case["shift_ms"] == 0 or case["coupling_us"] == 0:
                        np.testing.assert_array_equal(spikes[key], data[key])
        metrics, clocks = score(spikes, cfg, delivered)
        rows.append(dict(**case, **metrics, compute_run=source.record["id"]))
        for c in "AB":
            for key, value in clocks[c].items():
                traces[case["name"] + "__" + c + "__" + key] = value
    responses = causal_responses(rows, cfg)
    connected = [r for r in responses if r.get("valid") and r["coupling_us"] > 0]
    disconnected = [r for r in responses if r.get("valid") and r["coupling_us"] == 0]
    supporting_seeds = []
    for seed in cfg["seeds"]:
        on = [r for r in connected if r["seed"] == seed]
        off = [r for r in disconnected if r["seed"] == seed]
        if (
            len(on) == len(off) == 2
            and all(r["follows"] for r in on)
            and all(abs(r["b_response_cycles"]) < 1e-10 for r in off)
        ):
            supporting_seeds.append(seed)
    summary = dict(
        selected_coupling_us=suite["selected_coupling_us"],
        selection=suite["selection"],
        connected_following=sum(r["follows"] for r in connected),
        connected_phase_tracking=sum(r["phase_tracks_intervention"] for r in connected),
        connected_comparisons=len(connected),
        disconnected_max_response_cycles=max(
            (abs(r["b_response_cycles"]) for r in disconnected), default=None
        ),
        causal_entrainment_supported=bool(supporting_seeds),
        supporting_input_seeds=supporting_seeds,
        all_input_seeds_support=sorted(supporting_seeds) == sorted(cfg["seeds"]),
        input_seeds_measured=sorted({r["seed"] for r in rows}),
        replay_invariants_verified=True,
        scope="Exploratory coupling selection, one retained matrix set; native sender timing only. Criteria are operational, not universal significance thresholds.",
    )
    with stage_run(
        REPO, recipe.SLUG, "analyse", inputs={"compute": source}, configuration=cfg
    ) as run:
        (run.export / "analyse.py").write_bytes(Path(__file__).read_bytes())
        (run.export / "metrics.json").write_text(
            json.dumps(
                dict(summary=summary, cases=rows, responses=responses),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        (run.export / "configuration.json").write_text(json.dumps(cfg, indent=2) + "\n")
        np.savez_compressed(run.export / "traces.npz", **traces)
        (run.export / "timing.json").write_text(
            json.dumps(dict(seconds=perf_counter() - start))
        )
    print(json.dumps(summary, indent=2), flush=True)
    print(run.run_id, flush=True)
    return run.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    analyse(parser.parse_args().source)
