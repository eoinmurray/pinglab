"""Baseline scientific adapter, based on exp025."""

from __future__ import annotations

from pathlib import Path

from experiments.exp180.code.custom.context import component, resolve

REPO = Path(__file__).resolve().parents[5]

import time

import numpy as np

from experiments.exp180.code.custom.baseline import evidence, inputs, recipe
from libraries.atomic import write_json_atomic

MEASUREMENT_V1 = {
    "schema": "exp025.measurement/v1",
    "frontier": "final-epoch official-test accuracy and mean E rate; three independent seeds, mean and SEM",
    "pfg": "representative seed 42; Welch E-population frequency; per-trial frequency anchors inhibitory peak cycles; active cell-cycle fraction",
    "penalty": "0.041 times mean squared positive overshoot of per-sample E rate above 1 Hz",
    "low_w_in": "retained validation histories; original fallback rules and seed aggregation",
    "crossing": "midpoint of first adjacent scale pair crossing I rate 0.05 Hz",
}
MEASUREMENT = {
    **MEASUREMENT_V1,
    "schema": "exp025.measurement/v2",
    "low_w_in": "retained validation histories; prefer explicit test-rate fields, including zero; original seed aggregation",
}


def controls(identity):
    """TR-02 held-out controls for the six artificial-inhibition endpoints."""
    source = inputs.source(REPO, identity, "compute")
    cfg, bank, contract = inputs.compute_evidence(REPO, source)
    rows = []
    for job in recipe.control_jobs(cfg):
        name = job["cell_name"]
        metrics = evidence.metric(
            source.file(job["path"], "metrics.json"), contract["configs"][name], job
        )
        rows.append(
            dict(
                cell_name=name,
                seed=42,
                final_acc=float(metrics["best_acc"]),
                rate_e=float(metrics["rates_hz"]["hid"]),
                evaluation_partition="official_mnist_test",
                evaluation_samples=job["samples"],
                checkpoint_role=recipe.CHECKPOINT_ROLE,
            )
        )
    return rows


def analyse_dynamics(identity, *, run_id=None):
    """Retain authenticated TR01 rasters, spectra and frozen input-rate responses."""
    import copy
    import hashlib
    import shutil

    from scipy.signal import welch

    from libraries.atomic import load_json

    started = time.monotonic()
    computed = resolve(
        REPO / "experiments", identity, experiment="exp025", stage="compute"
    )
    result = load_json(computed.file("results.json"))
    cfg = computed.details["execution"]["configuration"]
    if result["configuration"] != cfg or cfg != {
        **recipe.dynamics_configuration(cfg["baseline_analysis"], cfg["bank_run"]),
        "image_index": cfg["image_index"],
    }:
        raise ValueError("TR01 dynamics configuration differs")
    baseline = resolve(
        REPO / "experiments",
        cfg["baseline_analysis"],
        experiment="exp025",
        stage="analyse",
    )
    bank = resolve(
        REPO / "experiments", cfg["bank_run"], experiment="exp022", stage="compute"
    )
    if baseline.details["inputs"]["baseline_bank"] != bank.reference:
        raise ValueError("Mismatched dynamics bank")
    document = copy.deepcopy(load_json(baseline.file("results.json")))
    frontier = resolve(REPO, baseline.details["inputs"]["frontier_compute"]["run_id"])
    spectra = {}
    normalization = recipe.spectrum_configuration()
    band_powers = {}
    with np.load(computed.file("stimulus.npz")) as stimulus:
        anchor = cfg["input_rates_hz"].index(25)
        sensory_hash = hashlib.sha256(
            stimulus["drive"][:, anchor].astype(bool).tobytes()
        ).hexdigest()
        if sensory_hash != result["anchor_input_sha256"]:
            raise ValueError("Anchor stimulus hash differs")
    for kind in ("coba", "ping"):
        with (
            np.load(baseline.file(f"raster__{kind}.npz")) as raster,
            np.load(computed.file(kind, "counts.npz")) as counts,
        ):
            pin = next(
                pin
                for pin in document["baseline"]["checkpoint_provenance"]
                if pin["training_cell"] == kind + "__canonical__seed42"
            )
            if pin != result["source_checkpoints"][kind]:
                raise ValueError("Raster and response checkpoints differ")
            for pop in ("e", "i"):
                expected = np.bincount(
                    raster[pop + "_cell"], minlength=int(raster["n_" + pop])
                )
                np.testing.assert_array_equal(counts[pop][anchor], expected)
                np.testing.assert_allclose(
                    counts[pop].mean(1) / 0.2, result["rates"][kind][pop]
                )
            fraction = np.bincount(raster["e_t"], minlength=int(raster["T"])) / int(
                raster["n_e"]
            )
            frequency, density = welch(
                fraction - fraction.mean(),
                fs=1000 / float(raster["dt"]),
                nperseg=len(fraction),
                window="hann",
                detrend=False,
                scaling="density",
            )
            spectra[kind + "__frequency_hz"], spectra[kind + "__density"] = (
                frequency,
                density,
            )
            band = (frequency >= normalization["band_hz"][0]) & (
                frequency <= normalization["band_hz"][1]
            )
            power = float(np.trapezoid(density[band], frequency[band]))
            if not np.isfinite(power) or power <= 0:
                raise ValueError("Cannot normalize a zero-power spectrum")
            normalized = density / power
            np.testing.assert_allclose(
                np.trapezoid(normalized[band], frequency[band]), 1.0, rtol=1e-12
            )
            spectra[kind + "__band_normalized_density"] = normalized
            band_powers[kind] = power
    document["results"] = controls(frontier.run_id)
    document["schema"] = "exp025.analysis/v4"
    document["dynamics"] = {
        **result,
        "anchor_validation": "exact per-neuron E/I spike-count agreement with retained rasters",
    }
    document["dynamics"].update(
        spectrum_normalization=normalization, band_power=band_powers
    )
    with component(
        REPO,
        "exp025",
        "analyse",
        inputs=dict(
            dynamics_compute=computed,
            baseline_analysis=baseline,
            baseline_bank=bank,
            frontier_compute=frontier,
        ),
        configuration=cfg,
        run_id=run_id,
    ) as run:
        for kind in ("coba", "ping"):
            shutil.copyfile(
                baseline.file(f"raster__{kind}.npz"), run.export / f"raster__{kind}.npz"
            )
        shutil.copyfile(computed.file("stimulus.npz"), run.export / "stimulus.npz")
        np.savez_compressed(run.export / "dynamics_spectra.npz", **spectra)
        write_json_atomic(run.export / "results.json", document)
        run.details["measurement"] = normalization
        run.details["execution"]["elapsed_seconds"] = time.monotonic() - started
    return run.run_id
