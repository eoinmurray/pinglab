"""Measure only the C firing rates, spatial preferences and raster counts shown in exp179."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import numpy as np
from experiments.exp179 import recipe
from pingstore.library import source_run, stage_run
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.signal import find_peaks


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def neuron_count_profiles(spikes, cfg):
    """Raw E counts per neuron and direct, unfitted A+B comparison."""
    epochs = []
    for label, lo, hi in (
        ("before", 0, cfg["switch_ms"]),
        ("after", cfg["switch_ms"], cfg["duration_ms"]),
    ):
        start, stop = round(lo / cfg["dt_ms"]), round(hi / cfg["dt_ms"])
        counts = {
            c: spikes.get("effective_" + c, spikes[c + "_E"])[start:stop].sum(
                0, dtype=np.int64
            )
            for c in "ABC"
        }
        if len({value.shape for value in counts.values()}) != 1:
            raise ValueError(
                "Direct neuron-wise comparisons require aligned equal-size populations"
            )
        summed = counts["A"] + counts["B"]
        rmse = float(np.sqrt(np.mean((counts["C"] - summed) ** 2)))
        epochs.append(
            dict(
                period=label,
                window_ms=[lo, hi],
                counts={
                    name: value.tolist()
                    for name, value in {**counts, "sum": summed}.items()
                },
                comparisons=dict(sum=dict(rmse_counts=rmse)),
            )
        )
    return dict(epochs=epochs)


def arrival_spikes(spikes, cfg):
    """Native transmission delay, zero padded without circular wrapping."""
    effective = dict(spikes)
    for c in "AB":
        shift = round(
            (
                cfg.get("a_delay_ms", cfg["network"]["cross"]["delay_ms"])
                if c == "A"
                else cfg["network"]["cross"]["delay_ms"] + cfg["b_extra_delay_ms"]
            )
            / cfg["dt_ms"]
        )
        values = np.zeros_like(spikes[c + "_E"])
        if shift:
            values[shift:] = spikes[c + "_E"][:-shift]
        else:
            values[:] = spikes[c + "_E"]
        effective["effective_" + c] = values
    return effective


def spatial_response(spikes, cfg, window):
    start, stop = [round(v / cfg["dt_ms"]) for v in window]
    x = np.arange(spikes["C_E"].shape[1]) / spikes["C_E"].shape[1]
    sigma = np.sqrt(
        cfg["spatial_sigma"] ** 2
        + cfg["sensory_kernel_sigma"] ** 2
        + cfg["cross_kernel_sigma"] ** 2
    )
    design = np.column_stack(
        [
            np.ones(len(x)),
            *[recipe.gaussian(x, centre, sigma) for centre in cfg["centres"]],
        ]
    )
    coefficients, _ = nnls(
        design, spikes["C_E"][start:stop].mean(0) * 1000 / cfg["dt_ms"]
    )
    return dict(
        background=float(coefficients[0]),
        A=float(coefficients[1]),
        B=float(coefficients[2]),
    )


def cycle_dominance(spikes, cfg, window, settings):
    """Fit each complete C E volley; unresolved cycles stay in the denominator."""
    dt = cfg["dt_ms"]
    events = spikes["C_E"]
    time = np.arange(len(events)) * dt
    rate = gaussian_filter1d(
        events.mean(1) * 1000 / dt, settings["rate_smoothing_ms"] / dt
    )
    reference = rate[time > settings["prominence_reference_start_ms"]]
    prominence = max(
        settings["prominence_floor_hz"],
        settings["prominence_range_fraction"] * np.ptp(reference),
    )
    peaks, _ = find_peaks(
        rate,
        distance=round(settings["minimum_peak_spacing_ms"] / dt),
        prominence=prominence,
    )
    boundaries = []
    for left, right in zip(peaks[:-1], peaks[1:], strict=True):
        valley = rate[left + 1 : right]
        minima = np.flatnonzero(valley == valley.min()) + left + 1
        boundaries.append(int(minima[np.argmin(abs(minima - (left + right) / 2))]))
    cycles = []
    for start, end, peak in zip(
        boundaries[:-1], boundaries[1:], peaks[1:-1], strict=True
    ):
        if start * dt < window[0] or end * dt > window[1]:
            continue
        fitted = spatial_response(spikes, cfg, [start * dt, end * dt])
        a, b = fitted["A"], fitted["B"]
        dominant = (
            None
            if a + b < settings["minimum_total_amplitude_hz"] or a == b
            else ("B" if b > a else "A")
        )
        cycles.append(
            dict(
                start_ms=float(start * dt),
                end_ms=float(end * dt),
                peak_ms=float(peak * dt),
                A_amplitude_hz=a,
                B_amplitude_hz=b,
                dominant=dominant,
            )
        )
    count = len(cycles)
    counts = {
        label: sum(c["dominant"] == label for c in cycles) for label in ("A", "B", None)
    }
    intervals = np.diff([c["peak_ms"] for c in cycles])
    return dict(
        settings=settings,
        window_ms=window,
        peak_prominence_hz=float(prominence),
        cycles=cycles,
        cycle_count=count,
        A_count=counts["A"],
        B_count=counts["B"],
        unresolved_count=counts[None],
        B_fraction=counts["B"] / count if count else None,
        unresolved_fraction=counts[None] / count if count else None,
        median_peak_interval_ms=float(np.median(intervals)) if len(intervals) else None,
        peak_interval_cv=float(intervals.std() / intervals.mean())
        if len(intervals)
        else None,
        method="exp172 complete C E trough-to-trough cycle classifier, adapted to fixed B identity; no attended target or switching score",
    )


def binned_dominance(spikes, cfg, window, settings):
    """Fixed-duration bins compare conditions without assuming an oscillator."""
    width = settings["dominance_bin_ms"]
    rows = []
    for lo in np.arange(window[0], window[1] - width + 1e-8, width):
        fit = spatial_response(spikes, cfg, [lo, lo + width])
        a, b = fit["A"], fit["B"]
        state = (
            None
            if a + b < settings["minimum_total_amplitude_hz"] or a == b
            else ("B" if b > a else "A")
        )
        rows.append(
            dict(start_ms=float(lo), end_ms=float(lo + width), A=a, B=b, dominant=state)
        )
    count = len(rows)
    b = sum(r["dominant"] == "B" for r in rows)
    unresolved = sum(r["dominant"] is None for r in rows)
    return dict(
        bin_ms=width,
        window_ms=window,
        bin_count=count,
        B_count=b,
        unresolved_count=unresolved,
        B_fraction=b / count if count else None,
        bins=rows,
    )


def clock_capture(events, dt, protocol):
    """Unwrapped receiver peak-count phase relative to the known input clock."""
    rate = gaussian_filter1d(
        events.mean(1) * 1000 / dt, protocol["rate_smoothing_ms"] / dt
    )
    lo, hi = [round(v / dt) for v in protocol["clock_window_ms"]]
    peaks, _ = find_peaks(
        rate,
        distance=round(protocol["minimum_peak_spacing_ms"] / dt),
        prominence=max(
            protocol["prominence_floor_hz"],
            protocol["prominence_fraction"] * np.ptp(rate[lo:hi]),
        ),
    )
    times = peaks[(peaks >= lo) & (peaks < hi)] * dt
    if len(times) < 3:
        return None
    phase = protocol["frequency_hz"] * times / 1000 - np.arange(len(times))
    phase -= phase[0]
    return dict(
        peak_times_ms=times.tolist(),
        phase_drift_cycles=phase.tolist(),
        peak_count=len(times),
        net_drift_cycles=float(phase[-1]),
        phase_range_cycles=float(np.ptp(phase)),
        median_interval_ms=float(np.median(np.diff(times))),
    )


def causal_measurements(source):
    suite = json.loads(source.file("causal-suite.json").read_text())
    protocol = suite["protocol"]
    cases = []
    for entry in suite["cases"]:
        cfg = json.loads(source.file(entry["configuration"]).read_text())[
            "configuration"
        ]
        with np.load(source.file(entry["trial"], "spikes.npz")) as saved:
            spikes = dict(saved)
        expected_steps = round(cfg["duration_ms"] / cfg["dt_ms"])
        native = json.loads(
            source.file(entry["trial"], "start/snapshot.json").read_text()
        )["network"]
        for population in native["populations"]:
            name = population["id"]
            value = spikes[name]
            if (
                value.shape != (expected_steps, population["size"])
                or not np.isfinite(value).all()
                or np.any((value < 0) | (value > 1))
            ):
                raise ValueError(
                    f"Invalid retained spike recording: {entry['id']}/{name}"
                )
        window = protocol["phase_window_ms"]
        fit = spatial_response(spikes, cfg, window)
        a, b = fit["A"], fit["B"]
        lo, hi = [round(v / cfg["dt_ms"]) for v in window]
        graph = json.loads(source.file(entry["context"], "graph.json").read_text())
        endogenous = any(
            p["id"] == "C_I_to_E"
            and p.get("enabled", True)
            and p["source"] == "C_I.spikes"
            for p in graph["projections"]
        )
        cases.append(
            dict(
                **entry,
                spatial_fit_hz=fit,
                preference=(b - a) / (a + b)
                if a + b >= protocol["minimum_total_amplitude_hz"]
                else None,
                C_rate_hz=float(spikes["C_E"][lo:hi].mean() * 1000 / cfg["dt_ms"]),
                binned_dominance=binned_dominance(spikes, cfg, window, protocol),
                inhibitory_clock=clock_capture(spikes["C_I"], cfg["dt_ms"], protocol)
                if endogenous
                else None,
                endogenous_inhibitory_feedback=endogenous,
            )
        )
    models = []
    for group, label in [
        ("delays", "Original PING ABC"),
        ("scrambled_delays", "Original artificial C inhibition"),
        ("sender_delays", "Original sender replay"),
    ]:
        source_run(REPO / ".pingstore", suite["original_sources"][group])
        previous = source_run(REPO / ".pingstore", suite["original_analysis"])
        row = json.loads(previous.file("results.json").read_text())[group]["cases"][0]
        models.append(
            dict(
                label=label,
                compute_input=group,
                snapshot=f"{row['name']}/start/snapshot.json",
                configuration=f"{row['name']}/configuration.json",
                configuration_key=None,
                bundle=f"{row['name']}/network.bundle",
            )
        )
    for label, group, family, kind in [
        ("C-only endogenous PING", "delays", "coherence", "free"),
        ("C-only inhibitory replay", "delays", "phase", "phase"),
        ("C-only artificial inhibition", "scrambled_delays", "coherence", "free"),
    ]:
        item = next(
            c
            for c in cases
            if c["group"] == group
            and c["input_seed"] == 188
            and c["family"] == family
            and c["kind"] == kind
            and c["kappa"] == 64
            and c["B_lag_ms"] == 5.5
            and c["inhibitory_shift_ms"] == 0
        )
        models.append(
            dict(
                label=label,
                compute_input="causal_compute",
                snapshot=item["trial"] + "/start/snapshot.json",
                configuration=item["configuration"],
                configuration_key="configuration",
                bundle=item["context"] + "/network.bundle",
            )
        )
    return dict(
        schema="exp179.causal-analysis/v1",
        compute_run=source.run_id,
        protocol=protocol,
        cases=cases,
        parameter_models=models,
    )


def analyse(identity, causal_source=None):
    """Reanalyse the three explicitly referenced saved sweeps, without simulation."""
    started = perf_counter()
    reference = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    saved = json.loads(reference.file("results.json").read_text())
    data, inputs = {}, {"reference_analysis": reference}
    for key in ("delays", "scrambled_delays", "sender_delays"):
        previous = saved[key]
        source = source_run(
            REPO / ".pingstore",
            previous["source_run"],
            experiment=recipe.SLUG,
            stage="compute",
        )
        inputs[key] = source
        settings = previous["settings"]
        cases = []
        for item in previous["cases"]:
            name = item["name"]
            cfg = json.loads(source.file(name, "configuration.json").read_text())
            if cfg["contrast_ratio"] != 1 or cfg["cue_hz"] != 0:
                raise ValueError("Expected equal contrast and no uniform cue")
            with np.load(source.file(name, "spikes.npz")) as recording:
                spikes = dict(recording)
            for c in "AB":
                spikes[c + "_E"] = spikes.get("effective_" + c, spikes[c + "_E"])
            start, stop = [round(v / cfg["dt_ms"]) for v in settings["window_ms"]]
            cases.append(
                dict(
                    name=name,
                    extra_delay_ms=item["extra_delay_ms"],
                    configuration=cfg,
                    count_profiles=neuron_count_profiles(
                        arrival_spikes(spikes, cfg), cfg
                    ),
                    rates_hz=dict(
                        C=float(spikes["C_E"][start:stop].mean() * 1000 / cfg["dt_ms"])
                    ),
                    spatial_fit_hz=spatial_response(spikes, cfg, settings["window_ms"]),
                    binned_dominance=binned_dominance(
                        spikes,
                        cfg,
                        settings["window_ms"],
                        recipe.causal_configuration(),
                    ),
                    cycle_dominance=cycle_dominance(
                        spikes,
                        cfg,
                        settings["window_ms"],
                        recipe.dominance_configuration(),
                    ),
                )
            )
        data[key] = dict(source_run=source.run_id, settings=settings, cases=cases)
    if causal_source is not None:
        data["causal"] = causal_measurements(causal_source)
        inputs["causal_compute"] = causal_source
    with stage_run(
        REPO,
        recipe.SLUG,
        "analyse",
        phase="causal-report" if causal_source else "report-figures",
        inputs=inputs,
    ) as run:
        dump(run.export / "results.json", data)
        dump(run.export / "timing.json", dict(total_seconds=perf_counter() - started))
    print(run.run_id)
    return run.run_id


def inhibition_phase_analysis(identity, previous_id):
    started = perf_counter()
    source = source_run(
        REPO / ".pingstore",
        identity,
        experiment=recipe.SLUG,
        stage="compute",
        phase="inhibition-phase",
    )
    previous = source_run(
        REPO / ".pingstore", previous_id, experiment=recipe.SLUG, stage="analyse"
    )
    data = json.loads(previous.file("results.json").read_text())
    suite = json.loads(source.file("suite.json").read_text())
    cases = []
    for item in [
        dict(name="native", gate_shift_ms=None, extra_delay_ms=0.0),
        *suite["cases"],
    ]:
        cfg = json.loads(source.file(item["name"], "configuration.json").read_text())
        with np.load(source.file(item["name"], "spikes.npz")) as saved:
            spikes = dict(saved)
        start, stop = [round(v / cfg["dt_ms"]) for v in suite["settings"]["window_ms"]]
        cases.append(
            dict(
                **item,
                configuration=cfg,
                spatial_fit_hz=spatial_response(
                    spikes, cfg, suite["settings"]["window_ms"]
                ),
                rate_hz=float(spikes["C_E"][start:stop].mean() * 1000 / cfg["dt_ms"]),
                count_profiles=neuron_count_profiles(arrival_spikes(spikes, cfg), cfg),
            )
        )
    data["inhibition_phase"] = dict(
        source_run=source.run_id,
        settings=suite["settings"],
        cases=cases[1:],
        native=cases[0],
        unshifted_replay_exact=suite["unshifted_replay_exact"],
    )
    inputs = {
        key: source_run(REPO / ".pingstore", value["source_run"])
        for key, value in data.items()
    }
    inputs["previous_analysis"] = previous
    with stage_run(
        REPO, recipe.SLUG, "analyse", phase="inhibition-phase", inputs=inputs
    ) as run:
        dump(run.export / "results.json", data)
        dump(run.export / "timing.json", dict(total_seconds=perf_counter() - started))
    print(run.run_id, flush=True)
    return run.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        help="Saved analysis referencing the three displayed sweeps",
    )
    parser.add_argument("--inhibition-phase", action="store_true")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--previous-analysis")
    args = parser.parse_args()
    if args.causal:
        source = source_run(
            REPO / ".pingstore", args.source, experiment=recipe.SLUG, stage="compute"
        )
        suite = json.loads(source.file("causal-suite.json").read_text())
        analyse(suite["original_analysis"], causal_source=source)
    elif args.inhibition_phase:
        if not args.previous_analysis:
            parser.error("--inhibition-phase requires --previous-analysis")
        inhibition_phase_analysis(args.source, args.previous_analysis)
    else:
        analyse(args.source)
