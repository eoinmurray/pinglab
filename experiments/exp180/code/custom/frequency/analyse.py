"""Frequency scientific adapter, based on exp041."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[5]


import numpy as np
from pingstore.library import PingstoreError, load_json, write_json_atomic
from scipy import signal as sp_signal

from experiments.exp180.code.custom.frequency import evidence, inputs, recipe
from experiments.exp180.code.custom.frequency.recipe import F_GAMMA_BAND_HZ

MEASUREMENT = {
    "schema": "exp041.measurement/v1",
    "spectrum": "Welch per trial; demean; full-trial segment; density scaling; average PSD across trials",
    "gamma_peak": "5-150 Hz argmax of mean PSD with parabolic offset clamped to +/- half a bin",
    "fit_points": "six tau_GABA means across seeds; equal weight per condition",
    "fit_models": ["affine", "through_origin"],
    "r_squared": "centred total sum of squares for both fits",
    "uncertainty": "seed SEM (ddof=1)",
    "history_partition": "validation",
    "trial_peak_histogram": "diagnostic only; pooled across seeds; 1 Hz bins",
}


def analyse(identity, *, run_id=None):
    compute = inputs.source(REPO, identity, "compute")
    cfg = inputs.configuration(compute)
    ref = compute.details["inputs"]["bank"]
    bank = inputs.source(
        REPO, ref["run_id"], "compute", experiment="exp022", reference=ref
    )
    contract = evidence.training_contract(bank.export)
    checkpoints = evidence.checkpoints(bank.export, contract)
    retained = load_json(compute.export / "evidence.json")
    if retained != {
        "schema": "exp041.compute/v1",
        "config": cfg,
        "training_contract": evidence.retained_contract(
            retained.get("training_contract"), contract, bank.export
        ),
        "checkpoint_provenance": checkpoints,
    }:
        raise PingstoreError(
            "compute evidence disagrees with its pinned bank or recipe"
        )
    with inputs.execution(
        REPO,
        "analyse",
        sources={"compute": compute, "bank": bank},
        run_id=run_id,
        configuration=MEASUREMENT,
    ) as run:
        rows = []
        common = contract["common"]
        for cell in contract["cells"]:
            directory = compute.unit("infer", cell["cell_name"])
            row = evidence.measurement(
                directory / "metrics.json", cell, common, cfg["evaluation_samples"]
            )
            traces = evidence.population_traces(
                directory / "pop_traces.npz", common, cfg["evaluation_samples"]
            )
            row.update(spectrum(traces, common["dt"]))
            evidence.finite(row["f_gamma_hz"], "mean-PSD gamma peak")
            rows.append(row)
        write_json_atomic(
            run.export / "results.json",
            {
                "schema": "exp041.analysis/v1",
                "recipe": cfg,
                "measurement": MEASUREMENT,
                "config": {
                    "dataset": "mnist",
                    "tau_gaba_sweep_ms": cfg["tau_gaba_sweep_ms"],
                    "seeds": cfg["seeds"],
                    "f_gamma_band_hz": cfg["f_gamma_band_hz"],
                    "max_samples": common["max_samples"],
                    "evaluation_samples": cfg["evaluation_samples"],
                    "epochs": common["epochs"],
                    "t_ms": common["t_ms"],
                    "dt": common["dt"],
                    "training_contract": contract,
                },
                "checkpoint_policy": recipe.CHECKPOINT_POLICY,
                "checkpoint_provenance": checkpoints,
                "git_sha_train": load_json(
                    bank.file(contract["cells"][0]["cell_name"], "config.json")
                ).get("git_sha"),
                "results": [
                    {
                        k: v
                        for k, v in r.items()
                        if k not in ("freqs_hz", "psd", "per_trial_peaks_hz")
                    }
                    for r in rows
                ],
            },
        )
    return run.run_id


def _peak_with_parabolic(psd: np.ndarray, freqs: np.ndarray) -> float:
    """Locate the gamma-band peak with parabolic sub-bin interpolation.

    Returns NaN if the PSD is flat in the gamma band. Welch with
    nperseg = T_steps gives Δf = fs/nperseg (5 Hz at fs=10000, T=200ms)
    — too coarse on its own across six τ_GABA values. Parabolic
    interpolation through (k-1, k, k+1) recovers the analytic peak
    location with error O((Δf)^3) when the peak is well-isolated.
    """
    band_mask = (freqs >= F_GAMMA_BAND_HZ[0]) & (freqs <= F_GAMMA_BAND_HZ[1])
    if not band_mask.any() or psd[band_mask].max() <= 0:
        return float("nan")
    in_band = np.where(band_mask)[0]
    peak_local = int(psd[in_band].argmax())
    peak_idx = int(in_band[peak_local])
    if not (0 < peak_idx < len(psd) - 1):
        return float(freqs[peak_idx])
    y0 = float(psd[peak_idx - 1])
    y1 = float(psd[peak_idx])
    y2 = float(psd[peak_idx + 1])
    denom = y0 - 2.0 * y1 + y2
    offset = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    offset = max(-0.5, min(0.5, offset))
    df = float(freqs[1] - freqs[0])
    return float(freqs[peak_idx]) + offset * df


def spectrum(traces, dt_ms):
    """Per-trial Welch density, then peak of the mean PSD; not median peaks."""
    psds = []
    for tr in traces:
        freqs, power = sp_signal.welch(
            tr - tr.mean(),
            fs=1000.0 / dt_ms,
            nperseg=traces[0].size,
            scaling="density",
            detrend=False,
        )
        psds.append(power)
    mean = np.mean(np.stack(psds, axis=0), axis=0)
    per_trial = [_peak_with_parabolic(p, freqs) for p in psds]
    return {
        "f_gamma_hz": _peak_with_parabolic(mean, freqs),
        "freqs_hz": freqs.tolist(),
        "psd": mean.tolist(),
        "per_trial_peaks_hz": [float(x) for x in per_trial if np.isfinite(x)],
    }
