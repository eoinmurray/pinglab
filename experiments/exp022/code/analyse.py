"""Summarise the current exp022 training bank without running a network."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.exp022.code import evidence, recipe
from libraries.hpc.provenance import (
    EXP022_RUN_SCHEMA,
    operation_lock,
    write_json_atomic,
)

METRICS = ("val_loss", "val_accuracy_pct", "val_e_hz", "val_i_hz")


def diagnostics(histories, controls):
    """Report one row per fit and group seeds within each scientific condition."""
    results, groups = {}, {}
    for name, (config, history) in histories.items():
        identity = config["identity"]
        condition = "/".join(
            identity[k] for k in ("training_run_id", "condition", "model")
        )
        epochs = {row["epoch"]: row for row in history}
        row = dict(identity)
        for role in ("best_validation", "final_epoch"):
            selected = epochs[config["checkpoints"][role]["epoch"]]
            row[role] = {k: selected[k] for k in ("epoch", *METRICS)}
        results[name] = row
        groups.setdefault(condition, []).append(row)
    means = {}
    for condition, rows in groups.items():
        if sorted(row["seed"] for row in rows) != list(recipe.TRAINING_SEEDS):
            raise ValueError(f"Incomplete or repeated seeds for {condition}")
        means[condition] = {
            role: {
                metric: fmean(row[role][metric] for row in rows)
                if rows[0][role][metric] is not None
                else None
                for metric in METRICS
            }
            for role in ("best_validation", "final_epoch")
        }
    return {"models": results, "shared_controls": controls, "means": means}


def measure(compute):
    definition = compute.details.get("execution", {}).get("configuration", {})
    if (
        compute.record.get("schema") != EXP022_RUN_SCHEMA
        or "metadata_sha256" not in compute.record
        or definition.get("schema") != recipe.COMPACT_SCHEMA
    ):
        raise ValueError(
            f"exp022 analysis requires a current {recipe.COMPACT_SCHEMA} bank"
        )
    histories = {}
    evidence.verify_training_stage(compute, histories=histories)
    summary = diagnostics(histories, definition["shared_controls"])
    summary["compute_run_id"] = compute.run_id
    configuration = {
        "measurement": "validation by checkpoint",
        "schema": "exp022.measurement/v6",
    }
    with evidence.analysis_stage(compute, configuration) as run:
        write_json_atomic(run.export / "results.json", summary)
    return run.run_id


def analyse():
    slot = evidence.live_slot()
    with operation_lock(slot.parent):
        return measure(evidence.TrainingBank.read(slot / "compute"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(analyse())
