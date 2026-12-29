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
    load_json,
    operation_lock,
    write_json_atomic,
)


def model_summary(compute, cell):
    """Use selected accuracy and final validation rates for both training protocols."""
    student = cell["model"] == "coba_artificial"
    key = ("students/" if student else "") + cell["name"]
    directory = compute.unit(key)
    config = load_json(directory / "config.json")
    history = evidence.read_model_history(directory, config)
    best = config["checkpoints"]["best_validation"]["epoch"]
    selected = next(row for row in history if row["epoch"] == best)
    identity = {
        key: cell[key]
        for key in ("name", "family", "training_run_id", "model", "tag", "seed")
    }
    result = dict(
        identity,
        best_epoch=best,
        acc=selected["val_accuracy_pct"],
        rate_e=history[-1]["val_e_hz"],
        rate_i=history[-1]["val_i_hz"],
    )
    if student:
        result["protocol"] = cell["protocol"]
    curve = dict(
        identity,
        epochs=[r["epoch"] for r in history],
        accuracy_pct=[r["val_accuracy_pct"] for r in history],
    )
    return result, curve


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
    evidence.verify_training_stage(compute)
    configuration = {
        "measurement": "training and validation histories",
        "schema": "exp022.measurement/v5",
    }
    with evidence.analysis_stage(compute, configuration) as run:
        results, curves, accuracies = [], [], {}
        for cell in recipe.TRAINING_CELLS:
            row, curve = model_summary(compute, cell)
            results.append(row)
            curves.append(curve)
            condition = "/".join([row["training_run_id"], row["model"], row["tag"]])
            accuracies.setdefault(condition, []).append(row["acc"])
        summary = {
            "compute_run_id": compute.run_id,
            "n_cells": len(results),
            "cells": results,
            "mean_selected_accuracy_pct": {
                key: fmean(values) for key, values in accuracies.items()
            },
            "measurement_notes": {
                "accuracy": "Validation accuracy (%) at the minimum cross-entropy epoch. Ties favour higher accuracy, then earlier epochs.",
                "rates": "Mean E and I rates (Hz) at final validation. Artificial inhibition has no biological I rate.",
            },
        }
        write_json_atomic(run.export / "results.json", summary)
        write_json_atomic(run.export / "curves.json", {"cells": curves})
    return run.run_id


def analyse():
    slot = evidence.live_slot()
    with operation_lock(slot.parent):
        return measure(evidence.TrainingBank.read(slot / "compute"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(analyse())
