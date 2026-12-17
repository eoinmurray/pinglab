"""Recurrent learning scientific adapter, based on exp049."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[5]


import numpy as np
from pingstore.library import write_json_atomic

from experiments.exp180.code.custom.recurrent_learning import evidence, inputs, recipe

MEASUREMENT = {
    "schema": "exp049.measurement/v1",
    "final_outcomes": "endpoint means and sample-SD/sqrt(n) SEM across seeds; unsmoothed final reference-image contrast",
    "endpoint": "final-epoch checkpoint; official MNIST test accuracy and exact hid/inh rate keys",
    "psd": "per-trial full-length Welch density; demean; detrend=False; skip constant trials; average PSD; maximum raw bin in inclusive 5-150 Hz band",
    "weights": "native-dtype means; <=0 zero fraction; positive-only mean; retain per-network summaries and pool equal-sized matrices before 49-bin histograms",
    "cards": "raw training rate_e/rate_i; per-seed trajectories and nanmean; mean endpoint PSD and scalars",
    "trajectories": "prefer test_rate_e/test_rate_i keys even if null; exclude incomplete curves; mean and min/max then five-epoch edge-padded moving average",
    "phase": "unsmoothed seed means; segment contrast averages adjacent endpoints",
    "rhythmicity": "frozen final mean; trainable first available contrast mean and final minimum/maximum",
    "raster": "seed 42, image index 0; RNG(42) samples up to 200 E then 50 I cells without replacement",
}


def analyse(identity):
    source = inputs.source(REPO, identity, "compute")
    cfg, bank, contract = inputs.compute_evidence(REPO, source)
    histories = evidence.histories(bank.export, contract)
    jobs = {job["cell_name"]: job for job in recipe.jobs(cfg) if job["kind"] == "infer"}
    outcomes = {}
    for condition in recipe.COND_ORDER:
        rows, metrics = [], []
        for seed in recipe.SEEDS:
            name = recipe.cell_name(condition, seed)
            job = jobs[name]
            m = evidence.metric(
                source.file(job["path"], "metrics.json"), contract["configs"][name], job
            )
            rows.append(
                dict(
                    acc=float(m["best_acc"]),
                    e_rate_hz=float(m["rates_hz"]["hid"]),
                    i_rate_hz=float(m["rates_hz"]["inh"]),
                )
            )
            metrics.append(histories[name])
        outcomes[condition] = final_outcomes(rows, metrics)
    with inputs.execution(
        REPO,
        "analyse",
        sources={"compute": source, "bank": bank},
        configuration=MEASUREMENT,
    ) as run:
        write_json_atomic(
            run.export / "results.json",
            dict(
                schema="exp049.analysis/v1",
                recipe=cfg,
                measurement=MEASUREMENT,
                plot_data=dict(outcomes=outcomes),
            ),
        )
    return run.run_id


def final_outcomes(endpoints, metrics):
    """Across-replicate SEM; contrast uses the unsmoothed final diagnostic."""
    values = {
        key: [row[key] for row in endpoints]
        for key in ("acc", "e_rate_hz", "i_rate_hz")
    }
    values["contrast"] = [m["epochs"][-1]["contrast"] for m in metrics]
    result = {}
    for key, rows in values.items():
        a = np.asarray(rows, dtype=float)
        if a.size < 2 or not np.isfinite(a).all():
            raise ValueError("final outcomes require at least two finite replicates")
        result[key] = {
            "values": a.tolist(),
            "n": int(a.size),
            "mean": float(a.mean()),
            "sem": float(a.std(ddof=1) / np.sqrt(a.size)),
        }
    return result
