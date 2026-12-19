"""Decay scientific adapter, based on exp123."""

from itertools import pairwise
from pathlib import Path

from experiments.exp180.code.custom.context import component, resolve

REPO = Path(__file__).resolve().parents[5]

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from snnlab import analysis

from experiments.exp180.code.custom.decay import recipe


def dynamics(e, i, cfg):
    dt = cfg["dt_ms"]
    population = e.sum(axis=1)
    e_spectrum = analysis.power_spectrum(
        population,
        dt,
        method="welch",
        center=True,
        nperseg=len(e),
        window="hann",
        scaling="density",
        detrend=False,
    )
    freq, psd = e_spectrum["frequencies_hz"], e_spectrum["power"]
    inhibitory_counts = i.sum(axis=1).astype(float)
    inhibitory_smooth = gaussian_filter1d(
        inhibitory_counts, sigma=cfg["volley_smoothing_ms"] / dt
    )
    volleys, _ = find_peaks(
        inhibitory_smooth,
        distance=round(cfg["volley_minimum_spacing_ms"] / dt),
        prominence=max(
            cfg["volley_minimum_prominence_spikes"],
            cfg["volley_relative_prominence"] * inhibitory_smooth.max(),
        ),
    )
    # Midpoints bracket each interior inhibitory volley and exclude partial edge cycles.
    boundary = analysis.cycle_boundaries(volleys, len(e), policy="midpoints")["edges"][
        1:-1
    ]
    if len(boundary) < 2:
        boundary = np.empty(0, dtype=np.int64)
    # Only participation depends on cell identity. A spike in a cycle
    # contributes once, irrespective of how often the cell fires.
    i_cycle_counts = [i[a:b].any(axis=0) for a, b in pairwise(boundary)]
    cycles = list(pairwise(boundary))
    participation_i = [100 * x.mean() for x in i_cycle_counts]
    valid = bool(
        len(cycles) >= cfg["minimum_cycles"]
        and participation_i
        and np.mean(participation_i) >= cfg["minimum_mean_i_participation_pct"]
    )
    pe = [100 * e[a:b].any(axis=0).mean() for a, b in cycles] if valid else []
    # The autocorrelogram first sums over cells. Collapsing the population
    # here produces exactly the same bin counts without retaining IEIs.
    lags, ac = analysis.spike_autocorrelogram(
        population[:, None], dt, max_lag_ms=100.0, bin_ms=1.0
    )
    contrast = analysis.rhythmicity_scalars(
        lags, ac, np.array([]), np.array([]), bin_ms=1.0
    )["contrast"]
    result = dict(
        valid_cycles=valid,
        participation_e_pct=float(np.mean(pe)) if pe else None,
        rhythmicity_contrast=float(contrast)
        if contrast is not None and np.isfinite(contrast)
        else None,
    )
    return result, dict(frequency_hz=freq, psd=psd)


def condition_dynamics(condition, cfg, settings, units):
    """Measure one decay setting without changing image or draw aggregation."""
    tau = condition["tau_gaba_ms"]
    values = {
        key: []
        for key in (
            "participation_e_pct",
            "e_spikes_per_second",
            "rhythmicity_contrast",
        )
    }
    deadlines = np.arange(201)
    indices = np.rint(deadlines / cfg["dt_ms"]).astype(int)
    costs = np.zeros(len(indices))
    correct = []
    frequencies = []
    measurement = recipe.measurement()
    power_sum = None
    accepted = 0
    # Equal draw counts make this pooled mean equal to mean-within-image,
    # followed by an equal mean over images. Undefined participation is
    # handled separately by first averaging accepted draws within image.
    for image_index in cfg["image_indices"]:
        unit = Path(units[image_index])
        participation = []
        with np.load(unit / f"tau{tau:g}--spikes.npz", allow_pickle=False) as data:
            excitatory, inhibitory = (
                np.ascontiguousarray(data[key].transpose(1, 0, 2))
                for key in ("spk_e", "spk_i")
            )
            with np.load(unit / "input.npz", allow_pickle=False) as image:
                label = int(image["label"])
            output = data["spk_out"]
            scores = np.pad(output.cumsum(axis=0), ((1, 0), (0, 0), (0, 0)))
            correct.append((scores[indices].argmax(axis=-1) == label).mean(axis=1))
            spikes = excitatory.sum(2).T + inhibitory.sum(2).T + output.sum(2)
            costs += np.pad(spikes.cumsum(axis=0), ((1, 0), (0, 0)))[indices].mean(
                axis=1
            )
            for b in range(len(cfg["seeds"])):
                e, i = excitatory[b], inhibitory[b]
                peaks, valid, _ = volley_times(i, cfg["dt_ms"], measurement)
                frequencies.append(
                    1000 / np.diff(peaks).mean() if valid and len(peaks) > 1 else np.nan
                )
                metrics, diagnostic = dynamics(e, i, settings)
                accepted += int(metrics["valid_cycles"])
                if metrics["participation_e_pct"] is not None:
                    participation.append(metrics["participation_e_pct"])
                values["e_spikes_per_second"].append(
                    float(e.sum() / (cfg["duration_ms"] / 1000))
                )
                contrast = metrics["rhythmicity_contrast"]
                if contrast is not None:
                    values["rhythmicity_contrast"].append(contrast)
                power = diagnostic["psd"]
                if power_sum is None:
                    power_sum = np.zeros_like(power)
                power_sum += power
                frequency = diagnostic["frequency_hz"]
        if participation:
            values["participation_e_pct"].append(float(np.mean(participation)))
    peak = analysis.spectral_peak(
        frequency,
        power_sum,
        settings["frequency_search_hz"],
        interpolation="parabolic",
        interpolation_boundary="spectrum",
        clamp_band=False,
    )["frequency_hz"]
    summary = dict(
        condition,
        psd_frequency_hz=peak,
        accepted_draws=accepted,
        total_draws=len(cfg["image_indices"]) * len(cfg["seeds"]),
        participation_images=len(values["participation_e_pct"]),
    )
    for key, samples in values.items():
        summary[key] = float(np.mean(samples)) if samples else None
        summary[f"{key}_n"] = len(samples)
    rows = [
        dict(
            input_rate_hz=cfg["input_rate_hz"],
            tau_gaba_ms=tau,
            deadline_ms=float(t),
            accuracy=float(a),
            mean_network_spikes=float(c),
        )
        for t, a, c in zip(
            deadlines, np.mean(correct, axis=0), costs / len(correct), strict=True
        )
    ]
    return summary, rows, frequencies


def measure_dynamics(source, run, cfg, workers=1):
    settings = recipe.dynamics_configuration(cfg)
    conditions = [
        dict(
            condition_id=f"tau{j:02d}",
            sweep="tau",
            condition_index=j,
            axis_value=tau,
            tau_gaba_ms=tau,
        )
        for j, tau in enumerate(cfg["tau_gaba_ms"])
    ]
    units = {
        index: str(
            source.unit(recipe.recording_unit(index, recipe.RATE_HZ, "benchmark"))
        )
        for index in cfg["image_indices"]
    }
    measured = {}

    def retain(result):
        summary = result[0]
        measured[summary["condition_index"]] = result
        (run.export / f"dynamics-{summary['condition_id']}.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        print(
            f"Dynamics measured at GABA {summary['tau_gaba_ms']:g} ms "
            f"({len(measured)}/{len(conditions)} settings)",
            flush=True,
        )

    if workers == 1:
        for condition in conditions:
            retain(condition_dynamics(condition, cfg, settings, units))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            futures = [
                executor.submit(condition_dynamics, condition, cfg, settings, units)
                for condition in conditions
            ]
            for future in as_completed(futures):
                retain(future.result())
    ordered = [measured[j] for j in range(len(conditions))]
    summaries = [result[0] for result in ordered]
    trials = dict(
        frequency_hz=np.concatenate([result[2] for result in ordered]),
        tau_gaba_ms=np.repeat(cfg["tau_gaba_ms"], len(ordered[0][2])),
    )
    target = measure_target_accuracy(
        dict(design=cfg, rows=[r for result in ordered for r in result[1]]),
        trials,
        recipe.TARGET_ACCURACY_PCT,
    )
    (run.export / "target_accuracy.json").write_text(
        json.dumps(target, allow_nan=False)
    )
    report = dict(
        schema="exp123.overview.analysis/v1",
        design=dict(
            cfg,
            conditions=conditions,
            aggregation="peak of pooled PSD; E spike rate averages all equally sampled draws/images; participation averages accepted draws within image then eligible images; contrast averages finite draws",
            frequency_search_hz=settings["frequency_search_hz"],
        ),
        summaries=summaries,
        rows=summaries,
    )
    (run.export / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def measure_target_accuracy(tradeoffs, trials, target_pct):
    """Select empirical first crossings, then filter the cost/time frontier."""
    settings = []
    for tau in tradeoffs["design"]["tau_gaba_ms"]:
        frequencies = trials["frequency_hz"][trials["tau_gaba_ms"] == tau]
        accepted = frequencies[np.isfinite(frequencies)]
        if not len(accepted):
            raise ValueError(f"No accepted I-volley frequency at decay {tau:g}")
        settings.append(
            dict(
                tau_gaba_ms=tau,
                mean_frequency_hz=float(accepted.mean()),
                accepted_frequency_trials=len(accepted),
                total_trials=len(frequencies),
            )
        )
    points = []
    for setting in settings:
        reached = [
            r
            for r in tradeoffs["rows"]
            if r["tau_gaba_ms"] == setting["tau_gaba_ms"]
            and r["accuracy"] * 100 >= target_pct
        ]
        if reached:
            points.append(
                dict(
                    min(reached, key=lambda r: r["deadline_ms"]),
                    **{
                        key: value
                        for key, value in setting.items()
                        if key != "tau_gaba_ms"
                    },
                )
            )
    for a in points:
        a["on_frontier"] = not any(
            b["mean_network_spikes"] <= a["mean_network_spikes"]
            and b["deadline_ms"] <= a["deadline_ms"]
            and (
                b["mean_network_spikes"] < a["mean_network_spikes"]
                or b["deadline_ms"] < a["deadline_ms"]
            )
            for b in points
        )
    return dict(
        schema="exp123.target.accuracy/v1",
        target_accuracy_pct=target_pct,
        frequency_by_setting=settings,
        points=points,
        frontier=sorted(
            [p for p in points if p["on_frontier"]],
            key=lambda p: p["mean_network_spikes"],
        ),
        unreachable_tau_gaba_ms=[
            s["tau_gaba_ms"]
            for s in settings
            if not any(p["tau_gaba_ms"] == s["tau_gaba_ms"] for p in points)
        ],
        measurement=dict(
            crossing="first measured 1 ms deadline with population accuracy >= target; no interpolation; accuracy need not stay above target",
            cost="mean cumulative E+I+output spikes excluding input at the common crossing deadline; all equally sampled images and draws, including incorrect trials",
            frontier="no other first-crossing setting has both no greater mean spikes and no greater elapsed time, with at least one strict improvement; only frontier settings displayed",
            frequency="mean accepted per-trial I-volley interval frequency over full 200 ms; missing frequencies excluded from colour summary only",
            limitations="one frozen network; target and frontier evaluated on the same test sample; no individual stopping rule, physical energy estimate or uncertainty intervals",
        ),
    )


def volley_times(spikes, dt, cfg):
    smoothed = gaussian_filter1d(
        spikes.sum(axis=1).astype(float), cfg["volley_smoothing_ms"] / dt
    )
    peaks, _ = find_peaks(
        smoothed,
        distance=round(cfg["volley_spacing_ms"] / dt),
        prominence=max(
            cfg["volley_minimum_prominence"],
            cfg["volley_relative_prominence"] * smoothed.max(),
        ),
    )
    edges = analysis.cycle_boundaries(peaks, len(spikes), policy="midpoints")["edges"][
        1:-1
    ]
    if len(edges) < 2:
        edges = np.empty(0, dtype=np.int64)
    counts = np.asarray([spikes[a:b].any(axis=0) for a, b in pairwise(edges)])
    participation = float(100 * (counts > 0).mean()) if counts.size else None
    valid = bool(
        len(counts) >= 1 and participation >= cfg["minimum_i_participation_pct"]
    )
    return (peaks + 1) * dt, valid, participation


def analyse(identity, workers=6):
    source = resolve(REPO, identity, stage="compute", experiment=recipe.SLUG)
    cfg = dict(source.details["execution"]["configuration"]["sweep"], shared_sweep=True)
    with component(
        REPO,
        recipe.SLUG,
        "analyse",
        inputs={"compute": source},
        configuration=dict(
            schema="exp123.shared.measurement/v1",
            sweep=cfg,
            target_accuracy_pct=recipe.TARGET_ACCURACY_PCT,
        ),
    ) as run:
        measure_dynamics(source, run, cfg, workers)
    return run.run_id
