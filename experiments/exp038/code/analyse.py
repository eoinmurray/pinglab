"""Analyse retained exp038 probes and histories; never simulate or publish.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed Pingstore run.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import argparse
import shutil
from collections import defaultdict
from copy import deepcopy
from importlib.metadata import version
from math import sqrt
from time import monotonic

import numpy as np
from experiments.exp038.code import recipe
from experiments.exp038.code.custom import evidence, inputs
from pingstore.library import (
    PingstoreError,
    load_json,
    source_run,
    stage_run,
    write_json_atomic,
)
from snnlab.analysis import rhythmicity_metrics

MEASUREMENT = {
    "schema": "exp038.measurement/v2",
    "baseline": "retained best validation accuracy, final epoch validation accuracy and final epoch rate_e; mean and SEM across three seeds",
    "ei": "official-test accuracy and E/I mean rates; mean and sample SD across seeds 42-44",
    "uniform": "saved population mean rates across uniform-input trials, seed 42; unweighted E+I sum for the retained overlay",
    "raster": "full-trial rate from all cells; independent RNG(0) sample of 200 E and 64 I cells for display",
    "rhythmicity": recipe.rhythmicity_configuration(),
}


def rhythmicity_recording(path, train, job):
    """Measure the full saved E population before any raster subsampling."""
    with np.load(path, allow_pickle=False) as archive:
        spikes = np.asarray(archive["spk_e"])
        if spikes.ndim == 3 and spikes.shape[1] == 1:
            spikes = spikes[:, 0, :]
        dt = float(train["dt"])
        steps = round(float(train["t_ms"]) / dt)
        if (
            spikes.shape != (steps, train["n_hidden"])
            or not np.isfinite(spikes).all()
            or not np.all((spikes == 0) | (spikes == 1))
        ):
            raise PingstoreError("Rhythmicity requires the complete binary E recording")
        if (
            not np.isclose(float(archive["dt"]), dt)
            or int(archive["n_e"]) != spikes.shape[1]
        ):
            raise PingstoreError("Rhythmicity recording timing or population differs")
        label = int(archive["label"])
    cfg = recipe.rhythmicity_configuration()
    result = rhythmicity_metrics(
        spikes, dt, max_lag_ms=cfg["max_lag_ms"], bin_ms=cfg["bin_ms"]
    )
    row = dict(
        ei_strength=job["ei_strength"],
        seed=job["seed"],
        sample_index=job["sample_index"],
        label=label,
        n_e=spikes.shape[1],
        dt_ms=dt,
        duration_ms=steps * dt,
        contrast=result["contrast"],
        lobe_lag_ms=result["lobe_lag"],
        trough_lag_ms=result["trough_lag"],
        n_events=result["n_events"],
        source_path=job["path"] + "/recording.npz",
    )
    curves = {key: result[key] for key in ("ac_lags", "ac", "iei_lags", "iei_counts")}
    return row, curves


def add_rhythmicity(computed, result, export):
    envelope = load_json(computed.file("evidence.json"))
    if (
        envelope.get("schema") != "exp038.compute/v1"
        or envelope["recipe"] != result["recipe"]
        or envelope["training_contract"]["checkpoints"]
        != result["checkpoint_provenance"]
    ):
        raise PingstoreError("Retained exp038 scientific provenance differs")
    jobs = [job for job in envelope["jobs"] if job["kind"] == "ei_raster"]
    if [job["ei_strength"] for job in jobs] != result["recipe"]["ei_rasters"]:
        raise PingstoreError("Retained rhythmicity strength grid differs")
    rows, curves = [], {}
    for index, job in enumerate(jobs):
        row, values = rhythmicity_recording(
            computed.file(job["path"], "recording.npz"),
            envelope["training_contract"]["configs"][job["cell_name"]],
            job,
        )
        rows.append(row)
        curves.update(
            {f"probe_{index:02d}__{key}": value for key, value in values.items()}
        )
    np.savez_compressed(export / "rhythmicity_curves.npz", **curves)
    result.update(
        schema="exp038.analysis/v2",
        measurement=deepcopy(MEASUREMENT),
        rhythmicity=dict(configuration=recipe.rhythmicity_configuration(), rows=rows),
    )
    return result


def extend_analysis(identity, *, run_id=None, rhythmicity_source=None):
    """Add measurements to retained analysis without rerunning its simulations."""
    started = monotonic()
    previous = source_run(
        REPO / "experiments", identity, experiment=recipe.SLUG, stage="analyse"
    )
    result = load_json(previous.file("results.json"))
    expected_schema = (
        "exp038.analysis/v2" if rhythmicity_source else "exp038.analysis/v1"
    )
    if result.get("schema") != expected_schema:
        raise PingstoreError(f"Expected {expected_schema} to extend")
    pin = previous.details["inputs"]["compute"]
    if pin["run_id"] not in previous.record["depends_on"]:
        raise PingstoreError("Retained analysis lacks its recorded compute dependency")
    computed = source_run(
        REPO / "experiments",
        pin["run_id"],
        experiment=recipe.SLUG,
        stage="compute",
        reference=pin,
    )
    sources = {"previous_analysis": previous, "compute": computed}
    if rhythmicity_source:
        diagnostic = source_run(
            REPO / "experiments",
            rhythmicity_source,
            experiment=recipe.SLUG,
            stage="compute",
        )
        envelope = load_json(diagnostic.file("evidence.json"))
        cfg = recipe.rhythmicity_sweep_configuration(result["recipe"])
        if (
            envelope.get("schema") != "exp038.rhythmicity-compute/v1"
            or envelope["configuration"] != cfg
            or diagnostic.details["execution"]["configuration"] != cfg
            or envelope["previous_analysis"] != previous.run_id
            or envelope["original_compute"] != computed.run_id
            or envelope["training_contract"]["checkpoints"]
            != result["checkpoint_provenance"]
            or [job["ei_strength"] for job in envelope["jobs"]] != cfg["strengths"]
        ):
            raise PingstoreError("Rhythmicity sweep provenance or grid differs")
        sources["rhythmicity_compute"] = diagnostic
    with stage_run(
        REPO,
        recipe.SLUG,
        "analyse",
        inputs=sources,
        configuration=MEASUREMENT,
        run_id=run_id,
    ) as run:
        if rhythmicity_source:
            rows, curves = [], {}
            for index, job in enumerate(envelope["jobs"]):
                row, values = rhythmicity_recording(
                    diagnostic.file(job["path"], "recording.npz"),
                    envelope["training_contract"]["configs"][job["cell_name"]],
                    job,
                )
                row["source_run_id"] = diagnostic.run_id
                rows.append(row)
                curves.update(
                    {
                        f"probe_{index:02d}__{key}": value
                        for key, value in values.items()
                    }
                )
            np.savez_compressed(run.export / "rhythmicity_curves.npz", **curves)
            result["rhythmicity"] = dict(
                configuration=recipe.rhythmicity_configuration(),
                rows=rows,
                strengths=cfg["strengths"],
                execution=cfg,
                source_run_id=diagnostic.run_id,
            )
        else:
            add_rhythmicity(computed, result, run.export)
        for entry in result["rasters"]:
            shutil.copyfile(previous.file(entry["file"]), run.export / entry["file"])
        write_json_atomic(run.export / "results.json", result)
        run.details["analysis_backend"] = dict(
            function="snnlab.analysis.rhythmicity_metrics", version=version("snnlab")
        )
        run.details["execution"].update(
            no_simulation=True, elapsed_seconds=monotonic() - started
        )
    return run.run_id


def analyse(identity, *, run_id=None):
    source = inputs.source(REPO, identity, "compute")
    cfg, bank, contract = inputs.compute_evidence(REPO, source)
    histories = evidence.histories(bank.export, contract)
    with inputs.execution(
        REPO,
        "analyse",
        sources={"compute": source, "bank": bank},
        run_id=run_id,
        configuration=MEASUREMENT,
    ) as run:
        baseline, ei, uniform, rasters = [], [], [], []
        for cell in contract["cells"]:
            name = cell["cell_name"]
            m = histories[name]
            last = m["epochs"][-1]
            baseline.append(
                {
                    "cell_name": name,
                    "model": cell["model"],
                    "seed": cell["seed"],
                    "rate_target_hz": cell["rate_target_hz"],
                    "rate_target_display": recipe.rate_target_display(
                        cell["rate_target_hz"]
                    ),
                    "best_acc": float(m["best_acc"]),
                    "best_epoch": int(m["best_epoch"]),
                    "final_acc": float(last["acc"]),
                    "rate_e": float(last.get("rate_e") or 0.0),
                }
            )
        for job in recipe.jobs(cfg):
            train = contract["configs"][job["cell_name"]]
            role = (
                "recording.npz"
                if job["kind"] in ("rate_raster", "ei_raster")
                else "metrics.json"
            )
            artifact = source.file(job["path"], role)
            m = evidence.recordings(artifact, train, job)
            if "sample_index" in job:
                data = raster(artifact, train, job)
                filename = f"raster-{len(rasters):03d}.npz"
                np.savez_compressed(run.export / filename, **data)
                rasters.append({"job": job, "file": filename})
            elif job["kind"] == "fi_uniform":
                uniform.append(
                    {
                        "model": job["model"],
                        "input_rate_hz": job["input_rate"],
                        "e_rate_hz": float(m["rate_e_hz"]),
                        "i_rate_hz": float(m["rate_i_hz"]),
                    }
                )
            else:
                ei.append(
                    {
                        "seed": job["seed"],
                        "ei_strength": job["ei_strength"],
                        "acc": float(m["best_acc"]),
                        "n_total": m["n_total"],
                        "hid_rate_hz": evidence.population_rate(m, "hid"),
                        "inh_rate_hz": evidence.population_rate(m, "inh"),
                    }
                )
        result = {
            "schema": "exp038.analysis/v2",
            "recipe": cfg,
            "measurement": MEASUREMENT,
            "checkpoint_policy": recipe.CHECKPOINT_POLICY,
            "checkpoint_provenance": contract["checkpoints"],
            "git_sha_train": contract["configs"][
                recipe.cell_name("coba", None, 42)
            ].get("git_sha"),
            "config": {
                "dataset": "mnist",
                "models": recipe.MODELS,
                "rate_target_grid_hz": [
                    t for t in recipe.RATE_TARGET_GRID_HZ if t is not None
                ],
                "max_samples": 7000,
                "evaluation_pool_samples": 10000,
                "epochs": 50,
                "t_ms": 200.0,
                "dt": 0.1,
                "frontier_seeds": recipe.SEEDS_BASELINE,
                "quantitative_inference_seeds": recipe.SEEDS_BASELINE,
                "illustrative_raster_seed": 42,
                "evaluation_samples_per_seed": sorted({p["n_total"] for p in ei}),
                "fr_strength_upper": recipe.FR_STRENGTH_UPPER,
            },
            "baseline_results": baseline,
            "frontier_summary": summarize_frontier(baseline),
            "ei_sweep": ei,
            "ei_sweep_summary": summarize_ei_points(ei),
            "fi_sweep_uniform": uniform,
            "plot_data": {
                "uniform": [
                    {**row, "e_plus_i_rate_hz": row["e_rate_hz"] + row["i_rate_hz"]}
                    for row in uniform
                ],
            },
            "rasters": rasters,
        }
        add_rhythmicity(source, result, run.export)
        write_json_atomic(run.export / "results.json", result)
    return run.run_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source")
    sources.add_argument("--extend-analysis")
    p.add_argument("--rhythmicity-source", help="Complete single-image compute sweep")
    p.add_argument("--run-id")
    a = p.parse_args()
    try:
        if a.rhythmicity_source and not a.extend_analysis:
            raise ValueError("--rhythmicity-source requires --extend-analysis")
        if a.extend_analysis:
            print(
                extend_analysis(
                    a.extend_analysis,
                    run_id=a.run_id,
                    rhythmicity_source=a.rhythmicity_source,
                )
            )
        else:
            print(analyse(a.source, run_id=a.run_id))
    except (PingstoreError, OSError, KeyError, ValueError) as exc:
        p.exit(1, f"exp038 analyse: {exc}\n")


def summarize_frontier(rows: list[dict]) -> list[dict]:
    """Aggregate retained training histories at each model x rate target."""
    grouped: dict[tuple[str, float | None], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["rate_target_hz"])].append(row)

    summary = []
    for (model, rate_target_hz), points in grouped.items():
        points = sorted(points, key=lambda point: point["seed"])
        item = {
            "model": model,
            "rate_target_hz": rate_target_hz,
            "rate_target_display": points[0]["rate_target_display"],
            "seeds": [point["seed"] for point in points],
            "n_seeds": len(points),
            "cell_names": [point["cell_name"] for point in points],
            "statistic": "mean_across_independent_seeds",
            "uncertainty": "sem_across_independent_seeds",
        }
        for field in ("best_acc", "final_acc", "rate_e"):
            values = np.asarray([point[field] for point in points], dtype=float)
            item[field] = float(values.mean())
            item[f"{field}_sem"] = (
                float(values.std(ddof=1) / sqrt(len(values)))
                if len(values) > 1
                else 0.0
            )
        summary.append(item)
    return summary


def summarize_ei_points(points: list[dict]) -> list[dict]:
    """Aggregate the E→I sweep across independently trained seeds."""
    summary = []
    for ei in sorted({float(point["ei_strength"]) for point in points}):
        rows = [point for point in points if float(point["ei_strength"]) == ei]
        row = {"ei_strength": ei}
        for field in ("acc", "hid_rate_hz", "inh_rate_hz"):
            values = np.asarray(
                [float(point.get(field) or 0.0) for point in rows], dtype=float
            )
            row[field] = float(values.mean())
            row[f"{field}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    return summary


def raster(directory, train, job):
    path = directory if directory.is_file() else directory / "recording.npz"
    with np.load(path, allow_pickle=False) as d:
        e, i = d["spk_e"], d["spk_i"]
        if e.ndim == 3:
            e = e[:, 0, :]
        if i.ndim == 3:
            i = i[:, 0, :]
        label = int(d["label"])
    rng = np.random.default_rng(0)
    ei = np.sort(rng.choice(e.shape[1], recipe.EI_RASTER_N_E_PLOT, replace=False))
    ii = np.sort(rng.choice(i.shape[1], recipe.EI_RASTER_N_I_PLOT, replace=False))
    result = {
        "label": label,
        "dt": float(train["dt"]),
        "t_ms": float(train["t_ms"]),
        "e": e[:, ei].astype(bool),
        "i": i[:, ii].astype(bool),
    }
    if job["kind"] == "rate_raster":
        seconds = float(train["t_ms"]) / 1000.0
        result.update(
            spike_rate=job["input_rate"],
            e_rate_hz=float(e.sum() / (e.shape[1] * seconds)),
            i_rate_hz=float(i.sum() / (i.shape[1] * seconds)) if i.shape[1] else 0.0,
        )
    else:
        result.update(seed=job["seed"], ei_strength=job["ei_strength"])
    return result


if __name__ == "__main__":
    main()
