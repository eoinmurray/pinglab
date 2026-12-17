"""Artificial scientific adapter, based on exp171."""

import json
import time
from pathlib import Path

from experiments.exp180.code.custom.context import component, resolve

ROOT = Path(__file__).resolve().parents[5]
import numpy as np
from snnlab.sim import NetworkSnapshot

from experiments.exp180.code.custom.artificial import recipe
from experiments.exp180.code.custom.artificial.compute import (
    digest,
    poisson_expected_moments,
    write_json,
)


def native_history(metrics, *, penalised=False):
    """Use the trainer's fixed-weight split measurements, without re-evaluation."""
    history = []
    for row in metrics["epochs"]:
        components = row.get("validation_cross_entropies", {})
        if penalised and "objective[0]" not in components:
            raise ValueError(
                "Penalised validation requires separate cross-entropy evidence"
            )
        history.append(
            dict(
                epoch=row["epoch"],
                training_loss=row.get("train_loss"),
                cross_entropy=components.get("objective[0]", row["validation_loss"]),
                accuracy_pct=100 * row["validation_accuracy"],
                e_rate_hz=row["observations"]["validation"]["population_rates_hz"]["E"],
            )
        )
    if not all(
        np.isfinite(row[key])
        for row in history
        for key in ("cross_entropy", "accuracy_pct", "e_rate_hz")
    ):
        raise ValueError("Nonfinite native validation metrics")
    return history


def prepare_test_inputs(identities, baseline_id, run_id=None):
    """Retain compact native endpoints and existing matched TR02 test metrics."""
    started = time.perf_counter()
    sources = [
        resolve(ROOT / "experiments", i, experiment="exp022", stage="compute")
        for i in identities
    ]
    configs = [s.details["execution"]["configuration"] for s in sources]

    baseline = resolve(
        ROOT / "experiments", baseline_id, experiment="exp025", stage="analyse"
    )
    original = baseline.details["inputs"]["baseline_bank"]
    controls = json.loads(baseline.file("results.json").read_text())["results"]
    inputs = {
        "baseline": baseline,
        **{
            "training_" + recipe.target_label(c["rate_target_hz"]): s
            for s, c in zip(sources, configs, strict=True)
        },
    }
    cases = []
    with component(
        ROOT,
        recipe.SLUG,
        "analyse",
        inputs=inputs,
        run_id=run_id,
        operation="prepare-test-inputs",
        configuration=recipe.test_configuration(),
    ) as run:
        snapshots = {}
        for training, cfg in zip(sources, configs, strict=True):
            label = recipe.target_label(cfg["rate_target_hz"])
            selected = {}
            for kind in ("coba", "ping"):
                rows = [
                    r
                    for r in controls
                    if r["cell_name"] == cfg[kind + "_cell"]
                    and r["seed"] == cfg["seed"]
                ]
                if len(rows) != 1:
                    raise ValueError("Missing unique matched TR02 test control")
                row = rows[0]
                if (
                    row["evaluation_partition"] != "official_mnist_test"
                    or row["evaluation_samples"] != 1000
                    or row["checkpoint_role"] != "final_epoch"
                ):
                    raise ValueError(
                        "Baseline is not the final-checkpoint 1000-image test evaluation"
                    )
                selected[kind] = dict(
                    accuracy_pct=row["final_acc"],
                    e_rate_hz=row["rate_e"],
                    seed=row["seed"],
                    samples=row["evaluation_samples"],
                    cell_name=row["cell_name"],
                )
            for prefix in (
                "final.checkpoint",
                "teacher/start",
                "teacher.bundle",
                "network.bundle",
            ):
                training.restore_bundle(prefix, run.export / label / prefix)
            snapshots[label + "/teacher"] = ["start"]
            cases.append(
                dict(
                    label=label,
                    training=training.reference,
                    configuration=cfg,
                    controls=selected,
                )
            )
        write_json(
            run.export / "test-inputs.json",
            dict(
                protocol=recipe.test_configuration(),
                cases=cases,
                baseline=baseline.reference,
                original_bank=original,
            ),
        )
        run.details["scientific_artifacts"] = {"snapshot_stages": snapshots}
        run.details["execution"].update(
            no_simulation=True, elapsed_seconds=time.perf_counter() - started
        )
    return run.run_id


def analyse_matched_input(identity, baseline, result, run_id=None):
    """Publish the matched raster/spectrum/response while retaining earlier task results."""

    from scipy.signal import welch

    started = time.perf_counter()
    computed = resolve(
        ROOT / "experiments", identity, experiment="exp171", stage="compute"
    )
    cfg = computed.details["execution"]["configuration"]
    measured = json.loads(computed.file("matched-dynamics.json").read_text())
    match = measured["configuration"]
    expected = recipe.matched_input_configuration(
        match["training_run"], match["baseline_analysis"]
    )
    if (
        any(match.get(key) != value for key, value in expected.items())
        or cfg["matched_input"] != match
    ):
        raise ValueError("Matched-input recipe differs")
    baseline_document = json.loads(baseline.file("results.json").read_text())
    if (
        match["anchor_input_sha256"]
        != baseline_document["dynamics"]["anchor_input_sha256"]
    ):
        raise ValueError("Artificial-I sensory anchor differs from TR01")
    with np.load(computed.file("matched-input.npz")) as inputs:
        anchor = match["input_rates_hz"].index(25)
        if digest(inputs["drive"][anchor].astype(bool)) != match["anchor_input_sha256"]:
            raise ValueError("Sensory hash differs from retained input")
    with (
        np.load(computed.file("raster.npz")) as raster,
        np.load(computed.file("matched-counts.npz")) as counts,
    ):
        np.testing.assert_array_equal(raster["E_spikes"].sum(0), counts["e"][anchor])
        duration_s = cfg["duration_ms"] / 1000
        np.testing.assert_allclose(
            counts["e"].mean(1) / duration_s, measured["e_rate_hz"]
        )
        np.testing.assert_array_equal(counts["input_rates_hz"], match["input_rates_hz"])
        np.testing.assert_array_equal(
            raster["artificial_events"].sum(0), counts["artificial"][anchor]
        )
        if counts["artificial"].shape != counts["e"].shape:
            raise ValueError(
                "Per-rate artificial event counts differ from E dimensions"
            )
        np.testing.assert_allclose(
            counts["artificial"].mean(1) / duration_s,
            measured["artificial_event_rate_hz"],
        )
        if raster["I_spikes"].any() or raster["E_spikes"].shape != (2000, 1024):
            raise ValueError("Invalid matched raster")
        fraction = raster["E_spikes"].mean(1)
        frequency, density = welch(
            fraction - fraction.mean(),
            fs=10000,
            nperseg=2000,
            window="hann",
            detrend=False,
            scaling="density",
        )
        normalization = recipe.spectrum_configuration()
        band = (frequency >= normalization["band_hz"][0]) & (
            frequency <= normalization["band_hz"][1]
        )
        band_power = float(np.trapezoid(density[band], frequency[band]))
        if not np.isfinite(band_power) or band_power <= 0:
            raise ValueError("Cannot normalize a zero-power spectrum")
        normalized = density / band_power
        np.testing.assert_allclose(
            np.trapezoid(normalized[band], frequency[band]), 1.0, rtol=1e-12
        )
    with np.load(computed.file("matched-calibration.npz")) as fit:
        mean, sd = poisson_expected_moments(
            fit["poisson_rate_hz"], fit["amplitude"], cfg
        )
        target = fit["teacher_conductance"].astype(np.float64)
        if target.shape != (2000, len(match["input_rates_hz"]), 1024):
            raise ValueError("Incomplete per-rate teacher conductance targets")
        if mean.shape != target.shape[1:]:
            raise ValueError("Per-rate fitted parameter dimensions differ")
        np.testing.assert_allclose(mean, target.mean(0), rtol=2e-6, atol=1e-8)
        np.testing.assert_allclose(sd, target.std(0), rtol=2e-6, atol=1e-8)

    parameters = NetworkSnapshot.read(
        computed.file("student", "start", "snapshot.json").parent, parameters=True
    ).load_parameters()
    if np.any(np.asarray(parameters["E_to_I.weight"]) != 0):
        raise ValueError(
            "Biological I response cannot be declared silent with active E→I weights"
        )
    measured["i_rate_hz"] = [0.0] * len(measured["e_rate_hz"])
    measured["biological_i_policy"] = (
        "No direct I drive and zero E_to_I weights; biological I is silent at every sensory rate"
    )
    result["raster"] = measured["raster"]
    result["matched_dynamics"] = measured
    result["matched_dynamics"]["spectrum"] = dict(
        policy="same E raster as displayed; mean-subtracted population fraction; full-window Hann Welch density",
        frequency_band_hz=[5, 150],
    )
    result["matched_dynamics"].update(
        spectrum_normalization=normalization, band_power=band_power
    )
    with component(
        ROOT,
        "exp171",
        "analyse",
        inputs=dict(compute=computed, baseline_analysis=baseline),
        configuration=cfg,
        operation="matched-image-dynamics",
        run_id=run_id,
    ) as run:
        np.savez_compressed(
            run.export / "raster_spectrum.npz",
            frequency_hz=frequency,
            density=density,
            band_normalized_density=normalized,
        )
        write_json(run.export / "results.json", result)
        run.details["measurement"] = normalization
        run.details["execution"]["elapsed_seconds"] = time.perf_counter() - started

    return run.run_id
