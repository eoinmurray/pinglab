"""Replay jitter scientific adapter, based on exp042."""

import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]

import numpy as np
from pingstore.library import PingstoreError, load_json, write_json_atomic

from experiments.exp180.code.custom.replay_jitter import inputs, recipe

MEASUREMENT = {
    "schema": "exp042.measurement/v2",
    "aggregation": "mean_across_training_seeds",
    "uncertainty": "sample_standard_deviation_divided_by_sqrt_n",
    "rate_population": "last_hidden_and_inhibitory_layers",
    "raster_rate_population": "all_cells_before_display_subsampling",
    "override_invariant": "exact_per_trial_per_cell_spike_count",
}


def finite(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise PingstoreError(f"missing or nonfinite {label}")
    return float(value)


def measurement(metrics, job, cfg):
    rates = metrics.get("rates_hz", {})
    hid = max((k for k in rates if k.startswith("hid")), default=None)
    inh = max((k for k in rates if k.startswith("inh")), default=None)
    if (
        hid is None
        or inh is None
        or metrics.get("n_total") != cfg["evaluation_samples"]
    ):
        raise PingstoreError(
            "missing population rates or wrong evaluation sample count"
        )
    result = {
        "condition": job["condition"],
        "seed": job["seed"],
        "acc": finite(metrics.get("best_acc"), "accuracy"),
        "e_rate_hz": finite(rates[hid], "E rate"),
        "i_rate_hz": finite(rates[inh], "I rate"),
        "n_total": metrics["n_total"],
    }
    transform = metrics.get("override_transform")
    if (
        not isinstance(transform, dict)
        or transform.get("schema") != "exp042.override/v2"
        or transform.get("boundary_policy") != cfg["jitter_policy"]["boundary"]
        or transform.get("collision_policy") != cfg["jitter_policy"]["collision"]
        or transform.get("per_trial_cell_count_invariant") is not True
        or transform.get("input_spikes") != transform.get("output_spikes")
        or transform.get("trials_checked") != cfg["evaluation_samples"]
        or not isinstance(transform.get("cells_checked_per_trial"), int)
        or transform["cells_checked_per_trial"] <= 0
    ):
        raise PingstoreError("missing or invalid override spike-count invariant")
    for key in (
        "input_spikes",
        "output_spikes",
        "boundary_reflected_spikes",
        "collision_resolved_spikes",
        "max_collision_resolution_steps",
    ):
        if (
            isinstance(transform.get(key), bool)
            or not isinstance(transform.get(key), int)
            or transform[key] < 0
        ):
            raise PingstoreError("invalid override transform diagnostics")
    result["override_transform"] = transform
    if (
        not 0 <= result["acc"] <= 100
        or min(result["e_rate_hz"], result["i_rate_hz"]) < 0
    ):
        raise PingstoreError("invalid accuracy or firing rate")
    if job["sigma_ms"] is not None:
        result["sigma_ms"] = job["sigma_ms"]
    return result


def summarize(rows):
    result = []
    for sigma in sorted({row["sigma_ms"] for row in rows}):
        group = [row for row in rows if row["sigma_ms"] == sigma]
        record = {"sigma_ms": sigma, "n": len(group)}
        for key in ("e_rate_hz", "i_rate_hz", "acc"):
            values = [row[key] for row in group]
            record[key] = {
                "mean": float(np.mean(values)),
                "sem": float(np.std(values, ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else 0.0,
            }
        result.append(record)
    return result


def analyse(identity, *, run_id=None):
    compute = inputs.source(REPO, identity, "compute")
    cfg = inputs.configuration(compute)
    ref = compute.details["inputs"]["bank"]
    bank = inputs.source(
        REPO, ref["run_id"], "compute", experiment="exp022", reference=ref
    )
    retained = load_json(compute.file("evidence.json"))
    if retained["recipe"] != cfg or retained["jobs"] != recipe.jobs(cfg):
        raise PingstoreError("Replay grid disagrees with recipe")
    with inputs.execution(
        REPO,
        "analyse",
        sources={"compute": compute, "bank": bank},
        run_id=run_id,
        configuration=MEASUREMENT,
    ) as run:
        groups = {key: [] for key in ("jitter_sweep", "cell_jitter_sweep")}
        for job in recipe.jobs(cfg):
            data = load_json(
                compute.file("jobs", job["id"] + ".json")
                if cfg["schema"] == "exp042.recipe/v4"
                else compute.file(job["id"] + "--metrics.json")
            )
            if data.get("job") != job:
                raise PingstoreError("retained condition does not match recipe")
            groups[job["group"]].append(measurement(data["metrics"], job, cfg))
        write_json_atomic(
            run.export / "results.json",
            {
                "schema": "exp042.analysis/v4",
                "recipe": cfg,
                "measurement": MEASUREMENT,
                "aggregate": {
                    key: summarize(groups[key])
                    for key in ("jitter_sweep", "cell_jitter_sweep")
                },
            },
        )
    return run.run_id
