"""Phase, locking and paired-trial checks for the input-sharing slides."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from experiments.exp183.code import recipe


def smooth_frequency(peaks_ms, onset_ms):
    """Average up to five consecutive inverse intervals on each side of onset."""
    rates = 1000 / np.diff(peaks_ms)
    values = np.full_like(rates, np.nan)
    for mask in (peaks_ms[1:] <= onset_ms, peaks_ms[:-1] >= onset_ms):
        segment = rates[mask]
        if segment.size:
            padded = np.pad(segment, 2, constant_values=np.nan)
            values[mask] = np.nanmean(
                np.lib.stride_tricks.sliding_window_view(padded, 5), axis=1
            )
    return values


def relative_phase(spikes, cfg, settings):
    """Assign successive E-rate peaks integer cycles, without extrapolation.

    Each circuit starts at cycle zero at its first detected peak. The unwrapped
    difference therefore has an arbitrary integer offset, as in exp133.
    """
    dt = cfg["dt_ms"]
    time = np.arange(len(spikes["A_E"])) * dt
    phases, peaks_ms = {}, {}
    distance = round(settings["min_peak_distance_ms"] / dt)

    def detect(values):
        rate = gaussian_filter1d(values, settings["smoothing_ms"] / dt)
        return find_peaks(
            rate,
            distance=distance,
            prominence=settings["prominence_fraction"] * rate.max(),
        )[0]

    for name in ("A", "B"):
        raw = spikes[f"{name}_E"][:, 0].mean(axis=1) * 1000 / dt
        peaks = detect(raw)
        if settings.get("independent_pre_onset_peaks"):
            # Post-onset volleys must not set the prominence threshold for
            # identical pre-onset spikes in the coupled and control traces.
            onset = round(cfg["onset_ms"] / dt)
            before = detect(raw[:onset])
            first = max(onset, before[-1] + distance) if before.size else onset
            peaks = np.concatenate((before, peaks[peaks >= first]))
        if len(peaks) < 2:
            raise ValueError(f"Circuit {name} has fewer than two detected volleys")
        peaks_ms[name] = time[peaks]
        phases[name] = np.interp(
            time, time[peaks], np.arange(len(peaks)), left=np.nan, right=np.nan
        )
    unwrapped = phases["A"] - phases["B"]
    wrapped = (unwrapped + 0.5) % 1.0 - 0.5
    return dict(
        time_ms=time,
        unwrapped_cycles=unwrapped,
        wrapped_cycles=wrapped,
        **{
            f"{name}_moving_average_hz": smooth_frequency(t, cfg["onset_ms"])
            for name, t in peaks_ms.items()
        },
        A_peak_ms=peaks_ms["A"],
        B_peak_ms=peaks_ms["B"],
        **{
            f"{name}_interval_midpoint_ms": (t[:-1] + t[1:]) / 2
            for name, t in peaks_ms.items()
        },
        **{
            f"{name}_inverse_interval_hz": 1000 / np.diff(t)
            for name, t in peaks_ms.items()
        },
    )


def window_gamma(phase, start_ms, end_ms):
    """Reciprocal mean interval between E volleys wholly within the selected window."""
    frequencies = {}
    for name in "AB":
        peaks = phase[f"{name}_peak_ms"]
        peaks = peaks[(peaks >= start_ms) & (peaks < end_ms)]
        frequencies[name] = (
            float(1000 / np.diff(peaks).mean()) if len(peaks) >= 2 else None
        )
    return frequencies


def incoming_weights(source, snapshot, sizes):
    """Mean over targets of the summed incoming weights in each active pathway."""
    graph = snapshot["network"]
    units = {p["id"]: p["unit"] for p in graph["parameters"]}
    weights = {}
    with np.load(
        source.file("simulation/start/parameters.npz"), allow_pickle=False
    ) as archive:
        for projection in graph["projections"]:
            src = projection["source"].split(".")[0]
            dst = projection["target"]
            key = src, dst
            (parameter,) = projection["parameters"]
            matrix = archive[snapshot["parameters"][parameter]["key"]]
            expected = (sizes[src], sizes[dst.split(".")[0]])
            if key in weights or units[parameter] != "uS" or matrix.shape != expected:
                raise ValueError(f"Unexpected weight matrix for {parameter}")
            # The snapshot includes execution scales. Step gain is applied at runtime.
            gain = (
                projection["modulation"]["after"] if "modulation" in projection else 1.0
            )
            weights[key] = matrix.sum(axis=0, dtype=np.float64).mean() * gain
    return weights


def validate_row(source, control, cfg, spikes, control_spikes, reference):
    """Check graph, weights and all batch columns against the common baseline."""
    snapshot_path = "simulation/start/snapshot.json"
    native = json.loads(source.file(snapshot_path).read_text())
    matched_native = json.loads(control.file(snapshot_path).read_text())
    graph = native["network"]
    for sender, receiver in (("A", "B"), ("B", "A")):
        for pathway, pop in zip(recipe.cross_ids(sender), "EI", strict=True):
            (projection,) = [p for p in graph["projections"] if p["id"] == pathway]
            if (projection["source"], projection["target"]) != (
                f"PING_{sender}_E.spikes",
                f"PING_{receiver}_{pop}.excitatory",
            ) or projection["modulation"] != {
                "kind": "step_gain",
                "at_ms": cfg["onset_ms"],
                "before": 0.0,
                "after": 1.0,
            }:
                raise ValueError(f"incorrect direction or onset for {pathway}")
    if graph != matched_native["network"]:
        raise ValueError("uncoupled comparison has a different native network")
    # Native snapshots store weights after execution scaling, so the control's
    # cross-circuit weights must be zero; all other weights must match exactly.
    with (
        np.load(source.file("simulation/start/parameters.npz")) as original,
        np.load(control.file("simulation/start/parameters.npz")) as matched,
    ):
        if set(native["parameters"]) != set(matched_native["parameters"]):
            raise ValueError("uncoupled comparison has different parameter identities")
        cross = {
            f"{name}.weight": cfg["projection_scales"][name]
            for sender in "AB"
            for name in recipe.cross_ids(sender)
        }
        for name, descriptor in native["parameters"].items():
            left = original[descriptor["key"]]
            right = matched[matched_native["parameters"][name]["key"]]
            if name in cross and bool(np.any(left)) != (cross[name] > 0):
                raise ValueError(f"incorrect active pathway: {name}")
            expected_weight = np.zeros_like(left) if name in cross else left
            if not np.array_equal(expected_weight, right):
                raise ValueError(f"incorrect paired parameter: {name}")
            if name in cross and cross[name] > 0:
                base = left / cross[name]
                if not np.allclose(
                    reference.setdefault(name, base), base, rtol=1e-6, atol=0
                ):
                    raise ValueError(
                        f"cross matrix changed beyond the requested scale: {name}"
                    )
    onset = round(cfg["onset_ms"] / cfg["dt_ms"])
    if any(
        not np.array_equal(spikes[key][:onset], control_spikes[key][:onset])
        for key in spikes
    ):
        raise ValueError("paired spikes differ before coupling onset")
    if not cfg["reciprocal"] and any(
        not np.array_equal(spikes[key], control_spikes[key]) for key in ("A_E", "A_I")
    ):
        raise ValueError("Sender must be identical throughout a one-way comparison")


def locking_metrics(phase, settings):
    """Apply the exp133 finite-window criteria to phase in cycles."""
    start = settings["start_ms"]
    valid = True
    rates = []
    cvs = []
    for circuit in "AB":
        peaks = phase[f"{circuit}_peak_ms"]
        peaks = peaks[peaks >= start]
        intervals = np.diff(peaks)
        rate = 1000 / intervals.mean() if len(intervals) else np.nan
        cv = intervals.std() / intervals.mean() if len(intervals) else np.nan
        rates.append(rate)
        cvs.append(cv)
        valid &= (
            len(peaks) >= settings["min_volleys"]
            and settings["min_hz"] <= rate <= settings["max_hz"]
            and cv <= settings["max_cv"]
        )
    time = phase["time_ms"]
    diff = phase["unwrapped_cycles"]
    keep = (time >= start) & np.isfinite(diff)
    if keep.sum() < settings["min_samples"]:
        valid = False
        drift = plv = span = np.nan
    else:
        drift = np.polyfit(time[keep] / 1000, diff[keep], 1)[0]
        plv = abs(np.mean(np.exp(2j * np.pi * diff[keep])))
        span = np.ptp(diff[keep])
    locked = (
        valid
        and abs(drift) < settings["max_drift_hz"]
        and plv > settings["min_plv"]
        and span < settings["max_span_cycles"]
    )
    return dict(
        valid=valid,
        locked=locked,
        plv=plv,
        drift_hz=drift,
        span_cycles=span,
        A_hz=rates[0],
        B_hz=rates[1],
        A_cv=cvs[0],
        B_cv=cvs[1],
    )
