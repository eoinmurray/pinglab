"""Timestep scientific adapter, based on exp044."""

from pathlib import Path
from statistics import fmean, stdev

REPO = Path(__file__).resolve().parents[5]

from pingstore.library import PingstoreError, load_json, write_json_atomic

from experiments.exp180.code.custom.timestep import evidence, inputs

MEASUREMENT = {
    "schema": "exp044.measurement/v2",
    "aggregation": "mean_across_training_seeds",
    "uncertainty": "sample_standard_deviation_divided_by_sqrt_n",
    "history_partition": "validation",
    "gamma_period_estimator": None,
    "raster_rate_duration": "recorded_step_count_times_dt_ms",
}


def summarize(rows: list[dict], dts: list[float]) -> list[dict]:
    summaries = []
    for dt in dts:
        group = [row for row in rows if row["dt_ms"] == dt]
        summary = {"dt_ms": dt, "n": len(group)}
        for key in ("acc", "e_rate_hz", "i_rate_hz"):
            values = [row[key] for row in group]
            summary[key] = {
                "mean": fmean(values),
                "sem": stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0,
            }
        summaries.append(summary)
    return summaries


def analyse(identity: str, *, run_id: str | None = None) -> str:
    compute = inputs.source(REPO, identity, "compute")
    cfg = inputs.configuration(compute)
    ref = compute.details["inputs"]["bank"]
    bank = inputs.source(
        REPO, ref["run_id"], "compute", experiment="exp022", reference=ref
    )
    retained = load_json(compute.export / "evidence.json")
    contract = evidence.training_contract(bank.export, cfg)
    checkpoints = evidence.checkpoints(bank.export, contract)
    if (
        retained.get("schema") not in {"exp044.compute/v1", "exp044.compute/v2"}
        or retained.get("config") != cfg
        or (
            retained["schema"] == "exp044.compute/v2"
            and retained.get("training_contract") != contract
        )
        or [
            (c["cell_name"], c["dt_ms"]) for c in retained["training_contract"]["cells"]
        ]
        != [(c["cell_name"], c["dt_ms"]) for c in contract["cells"]]
        or retained.get("checkpoint_provenance") != checkpoints
    ):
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
        rows = [
            evidence.measurement(
                compute.file("infer", cell["cell_name"], "metrics.json"),
                cell,
                contract["common"],
                cfg["evaluation_samples"],
            )
            for cell in contract["cells"]
        ]
        aggregate = summarize(rows, cfg["dt_sweep_ms"])
        e_means = [row["e_rate_hz"]["mean"] for row in aggregate]
        a_means = [row["acc"]["mean"] for row in aggregate]
        write_json_atomic(
            run.export / "results.json",
            {
                "schema": "exp044.analysis/v1",
                "git_sha_train": load_json(
                    bank.file(contract["cells"][0]["cell_name"], "config.json")
                ).get("git_sha"),
                "recipe": cfg,
                "measurement": MEASUREMENT,
                "config": {
                    "dataset": "mnist",
                    "dt_sweep_ms": cfg["dt_sweep_ms"],
                    "seeds": cfg["seeds"],
                    "max_samples": contract["common"]["max_samples"],
                    "epochs": contract["common"]["epochs"],
                    "t_ms": contract["common"]["t_ms"],
                    "evaluation_samples": cfg["evaluation_samples"],
                    "training_contract": contract,
                },
                "checkpoint_policy": cfg["checkpoint_policy"],
                "checkpoint_provenance": checkpoints,
                "results": rows,
                "aggregate": aggregate,
                "summary": {
                    "e_rate_min_hz": min(e_means),
                    "e_rate_max_hz": max(e_means),
                    "acc_min_pct": min(a_means),
                    "acc_max_pct": max(a_means),
                    "acc_span_pp": max(a_means) - min(a_means),
                },
            },
        )
    return run.run_id
