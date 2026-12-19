"""Measure explicit compute evidence; never simulate or render.

The CLI requires an explicit completed compute run. It validates the retained
recordings and writes measurements to a new analysis run, without simulating
or launching presentation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]
import os
import shutil

import numpy as np
from scipy.signal import welch
from snnlab.analysis import rhythmicity_metrics  # noqa: TID251

from experiments.archive.exp099.code import dataset, recipe
from experiments.archive.exp099.code.custom import inputs
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    trial_summary,
)
from libraries.atomic import replacement, write_json_atomic


def activity_diagnostics(spikes, dt):
    """Irregularity, sampled pair correlation, and population spectrum."""
    cvs = []
    for cell in range(spikes.shape[1]):
        isi = np.diff(np.flatnonzero(spikes[:, cell]))
        if len(isi) >= 4:
            cvs.append(float(isi.std() / isi.mean()))
    width = round(10 / dt)
    sample = spikes[: len(spikes) // width * width, :: max(1, spikes.shape[1] // 100)]
    binned = sample.reshape(-1, width, sample.shape[1]).sum(1)
    valid = binned.std(0) > 0
    corr = np.corrcoef(binned[:, valid].T) if valid.sum() > 1 else None
    width1 = round(1 / dt)
    population = (
        spikes[: len(spikes) // width1 * width1]
        .reshape(-1, width1, spikes.shape[1])
        .sum((1, 2))
    )
    freq, power = welch(
        population.astype(float), fs=1000, nperseg=min(500, len(population))
    )
    band = (freq >= 20) & (freq <= 100)
    total = power[(freq >= 1) & (freq <= 200)].sum()
    rhythm = rhythmicity_metrics(spikes, dt, max_lag_ms=100.0, bin_ms=1.0)
    return {
        "autocorrelation_contrast": rhythm["contrast"],
        "active_fraction": float(spikes.any(0).mean()),
        "median_isi_cv": float(np.median(cvs)) if cvs else None,
        "cells_with_cv": len(cvs),
        "mean_pair_correlation_10ms": float(corr[np.triu_indices(len(corr), 1)].mean())
        if corr is not None
        else None,
        "population_peak_20_100_hz": float(freq[band][np.argmax(power[band])])
        if total > 0
        else None,
        "population_power_fraction_20_100_hz": float(power[band].sum() / total)
        if total > 0
        else None,
    }


def measure(data, cfg):
    dt = cfg["dt_ms"]
    times = np.arange(len(data["spk_e"])) * dt
    arrays = {
        "time_ms": times,
        "mean_g_e": data["mean_E_to_E"] + data["mean_private_e_to_E"],
        "mean_g_i": data["mean_I_to_E"],
        "mean_v_e": data["mean_v_e"],
        "mean_v_i": data["mean_v_i"],
    }
    arrays["rate_private_e"], arrays["rate_private_i"] = dataset.source_rates(
        times, cfg
    )
    width = round(20 / dt)
    for pop in ("e", "i"):
        raw = data[f"spk_{pop}"].mean(1) * 1000 / dt
        # Causal display smoothing never leaks a later spike into an earlier frame.
        arrays[f"rate_{pop}"] = np.convolve(raw, np.ones(width) / width, mode="full")[
            : len(raw)
        ]
    epochs = {
        "visible_baseline": (cfg["view_start_ms"], cfg["onset_ms"]),
        "plateau": (cfg["peak_ms"], cfg["plateau_end_ms"]),
        "recovery": (cfg["offset_ms"], cfg["t_ms"]),
    }
    summary = {
        "total_e_spikes": int(data["spk_e"].sum()),
        "total_i_spikes": int(data["spk_i"].sum()),
        "epochs": {},
    }
    for name, (start, stop) in epochs.items():
        stop = min(stop, cfg["t_ms"])
        if stop <= start:
            continue
        sl = slice(round(start / dt), round(stop / dt))
        summary["epochs"][name] = {
            f"{p}_hz": float(
                data[f"spk_{p}"][sl].sum() / (cfg[f"n_{p}"] * (stop - start) / 1000)
            )
            for p in ("e", "i")
        }
        for p in ("e", "i"):
            summary["epochs"][name][p + "_diagnostics"] = activity_diagnostics(
                data[f"spk_{p}"][sl], dt
            )
    summary["interpretation"] = (
        "No E or I spikes: neither AI nor PING was established at the specified parameters."
        if summary["total_e_spikes"] == summary["total_i_spikes"] == 0
        else "Spiking occurred; a PING claim requires further E/I timing and rhythmicity analysis."
    )
    return arrays, summary


def analyse(identity, *, run_id=None):
    compute = inputs.source(REPO, identity, "compute")
    cfg = inputs.configuration(compute)
    target_dir = REPO / "experiments/archive" / recipe.SLUG / "data/live"
    stage_inputs = {"compute": compute}
    with replacement(target_dir) as candidate:
        recording_input = stage_inputs["compute"]
        recording_input.check_unchanged()
        shutil.copytree(
            recording_input.directory,
            candidate / "compute",
            copy_function=os.link
            if recording_input.directory == target_dir / "compute"
            else shutil.copy2,
        )
        result_dir = candidate / "analyse"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(recipe.SLUG, "analyse", cfg, stage_inputs)
        arrays, summary = measure(inputs.recording(compute), cfg)
        np.savez_compressed(result_dir / "measurements.npz", **arrays)
        write_json_atomic(
            result_dir / "results.json",
            {
                "schema": "exp099.analysis/v2",
                "parameters": cfg,
                "measurements": {
                    "population_rate_window_ms": 20.0,
                    "population_rate_alignment": "causal trailing",
                    "isi_cv": "median across neurons with at least five spikes in epoch",
                    "rhythmicity": "SNNSIM rhythmicity_metrics contrast, 1 ms bins, maximum lag 100 ms",
                    "pair_correlation": "mean Pearson correlation of 10 ms counts across at most 100 evenly sampled neurons with nonzero variance",
                    "spectrum": "Welch population counts, 1 ms bins, 500 ms segments, default Hann window and 50 percent overlap; peak 20-100 Hz and band fraction relative to 1-200 Hz; not a PING classifier",
                },
                "results": summary,
            },
        )
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", trial_metadata)
        write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    return trial_metadata["run_id"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        default="exp099/live/compute",
    )
    p.set_defaults(run_id=None)
    a = p.parse_args()
    analyse(a.source, run_id=a.run_id)


if __name__ == "__main__":
    main()
