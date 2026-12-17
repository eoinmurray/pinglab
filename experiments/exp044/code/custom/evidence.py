"""Validate retained cells and measurements without running a simulator.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

import math
from pathlib import Path

import numpy as np
from experiments.exp044.code import recipe
from experiments.exp044.code.custom.source_exp022_custom_checkpoints import (
    public_provenance,
    resolve_checkpoint,
)
from experiments.exp044.code.recipe import (
    duration_configuration,
    duration_steps,
    refractory_configuration,
    refractory_execution_configuration,
)
from pingstore.library import PingstoreError, load_json


def finite(value, label: str, *, minimum=0.0, maximum=None) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise PingstoreError(f"invalid or missing {label}")
    return float(value)


def _same(actual, expected) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return bool(np.isclose(actual, expected))
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same(actual[k], expected[k]) for k in actual
        )
    return actual == expected


def bank_science(config: dict, name: str) -> dict:
    """Read only science needed from the immutable training bank's data schema.

    The bank is an explicit input, not an executable simulator configuration.
    These source spellings also form the article's saved numerical interface.
    Initializers, optimizer replay settings and unused parameter bounds are not
    part of exp044 inference. Checkpoint tensors supply the realized weights.
    """
    try:
        if config["hidden_sizes"] != [config["n_hidden"]]:
            raise PingstoreError(f"{name}: the audit requires one hidden E population")
        if config["readout_mode"] != "mem-mean":
            raise PingstoreError(f"{name}: the audit requires mean pre-reset voltage")
        if config["input_rate_sampling"] != "fixed":
            raise PingstoreError(f"{name}: the audit requires a fixed peak input rate")
        if config["dales_law"] is not True:
            raise PingstoreError(f"{name}: the audit requires nonnegative E/I pathways")
        # These source features would change forward dynamics, so they cannot
        # silently be discarded when binding this bank to the authored graph.
        for feature in (
            "signed_readout",
            "readout_bias",
            "train_leak",
            "adaptive_threshold",
            "state_clamp",
        ):
            if config[feature] is not False:
                raise PingstoreError(f"{name}: unsupported bank dynamics: {feature}")
        return {
            "model": config["model"],
            "dataset": config["dataset"],
            "max_samples": config["max_samples"],
            "epochs": config["epochs"],
            "t_ms": config["t_ms"],
            "tau_ampa_ms": config["tau_ampa_ms"],
            "tau_gaba_ms": config["tau_gaba_ms"],
            "input_rate": config["input_rate"],
            "n_in": config["n_in"],
            "n_hidden": config["n_hidden"],
            "n_inh": config["n_inh"],
            "n_out": config["n_out"],
            "surrogate_slope": config["surrogate_slope"],
            "v_grad_dampen": config["v_grad_dampen"],
            "lr": config["lr"],
            "batch_size": config["batch_size"],
            "dataset_split": config["dataset_split"],
            "validation_encoder_draws": config["validation_encoder_draws"],
        }
    except KeyError as exc:
        raise PingstoreError(
            f"{name}: missing scientific bank field {exc.args[0]}"
        ) from exc


def _validate_common_training(*, common):
    """Check common scientific settings and the retained validation split."""
    for key, value in {
        "model": "ping",
        "dataset": "mnist",
        "t_ms": recipe.T_MS,
        "epochs": recipe.EPOCHS,
        "max_samples": recipe.MAX_SAMPLES,
    }.items():
        if common[key] != value:
            raise PingstoreError(f"training recipe requires {key}={value}")
    for key in ("n_in", "n_hidden", "n_inh", "n_out", "batch_size"):
        if type(common[key]) is not int or common[key] <= 0:
            raise PingstoreError(f"invalid training {key}")
    if (
        common["n_hidden"] < recipe.RASTER_N_E_PLOT
        or common["n_inh"] < recipe.RASTER_N_I_PLOT
    ):
        raise PingstoreError("training populations are smaller than the raster sample")
    recipe.validate_network_settings(common)
    split = common["dataset_split"]
    expected_split = {
        "optimizer_train_samples": 6300,
        "validation_samples": 700,
        "official_test_samples": 10000,
        "checkpoint_selection_partition": "validation",
        "official_test_used_during_training": False,
        "source_train_partition": "official_mnist_train",
        "source_test_partition": "official_mnist_test",
    }
    if not isinstance(split, dict) or any(
        split.get(k) != v for k, v in expected_split.items()
    ):
        raise PingstoreError(
            "training requires the retained MNIST train/validation/test split"
        )
    draws = common["validation_encoder_draws"]
    if (
        not isinstance(draws, dict)
        or type(draws.get("count")) is not int
        or draws["count"] < 1
        or len(draws.get("encoder_seeds", [])) != draws["count"]
        or len(draws.get("input_rate_seeds", [])) != draws["count"]
    ):
        raise PingstoreError("missing validation encoder-draw contract")


def training_contract(bank: Path, cfg: dict | None = None) -> dict:
    cfg = recipe.configuration() if cfg is None else cfg
    dts = cfg["dt_sweep_ms"]
    common = None
    cells = []
    for dt in dts:
        for seed in recipe.SEEDS:
            name = recipe.cell_name(dt, seed)
            training_cfg = load_json(bank / name / "config.json")
            if not _same(training_cfg.get("dt"), dt):
                raise PingstoreError(
                    f"{name}: config dt does not match registered {dt}"
                )
            if (
                type(training_cfg.get("seed")) is not int
                or training_cfg["seed"] != seed
            ):
                raise PingstoreError(
                    f"{name}: config seed does not match registered {seed}"
                )
            selected = bank_science(training_cfg, name)
            if common is None:
                common = selected
            else:
                for key, expected in common.items():
                    if not _same(selected[key], expected):
                        raise PingstoreError(
                            f"{name}: config {key}={selected[key]!r} disagrees with common value {expected!r}"
                        )
            for key, value in refractory_configuration().items():
                actual_value = training_cfg.get(key)
                # Reused 0.1-ms checkpoints predate explicit refractory metadata.
                if actual_value is None and dt == 0.1:
                    continue
                if actual_value != value:
                    raise PingstoreError(
                        f"{name}: missing or inconsistent explicit {key}"
                    )
            row = {
                "cell_name": name,
                "dt_ms": dt,
                "seed": seed,
                "execution_dynamics": {
                    **duration_configuration(training_cfg["t_ms"], dt),
                    **refractory_execution_configuration(dt),
                },
            }
            cells.append(row)
    _validate_common_training(common=common)
    return {
        "common": common,
        "cells": cells,
        "registered_differences": {
            "dt_ms": list(dts),
            "seeds": list(recipe.SEEDS),
        },
    }


def checkpoints(bank: Path, contract: dict) -> list[dict]:
    rows = []
    for cell in contract["cells"]:
        row = resolve_checkpoint(bank / cell["cell_name"], recipe.CHECKPOINT_ROLE)
        if (
            row["epoch"] != contract["common"]["epochs"]
            or row["training_cell"] != cell["cell_name"]
        ):
            raise PingstoreError(
                "checkpoint identity or final epoch disagrees with training contract"
            )
        rows.append(public_provenance(row))
    return rows


def histories(bank: Path, contract: dict) -> list[dict]:
    curves = []
    for cell in contract["cells"]:
        metrics = load_json(bank / cell["cell_name"] / "metrics.json")
        epochs = metrics.get("epochs")
        if not isinstance(epochs, list) or len(epochs) != contract["common"]["epochs"]:
            raise PingstoreError(f"{cell['cell_name']}: incomplete training history")
        retained = []
        for index, row in enumerate(epochs, 1):
            if not isinstance(row, dict) or row.get("ep") != index:
                raise PingstoreError("training epochs must be contiguous from 1")
            retained.append(
                {
                    "ep": index,
                    "acc": finite(row.get("acc"), "validation accuracy", maximum=100),
                    "test_rate_e": finite(row.get("test_rate_e"), "validation E rate"),
                }
            )
        curves.append({**cell, "epochs": retained})
    return curves


def measurement(path: Path, cell: dict, common: dict, samples: int) -> dict:
    m = load_json(path)
    cfg = m.get("config", {})
    for key, expected in {
        "dt": cell["dt_ms"],
        "t_ms": common["t_ms"],
        "evaluation_partition": "official_mnist_test",
        "evaluation_samples": samples,
        "dataset": "mnist",
        "n_hidden": common["n_hidden"],
        "n_inh": common["n_inh"],
        **cell.get("execution_dynamics", {}),
    }.items():
        if not _same(cfg.get(key), expected):
            raise PingstoreError(f"inference {key} disagrees with retained recipe")
    if type(m.get("n_total")) is not int or m["n_total"] != samples:
        raise PingstoreError("incomplete inference sample count")
    acc = finite(m.get("accuracy_pct"), "test accuracy", maximum=100)
    correct = m.get("n_correct")
    if (
        type(correct) is not int
        or not 0 <= correct <= samples
        or not np.isclose(acc, 100 * correct / samples)
    ):
        raise PingstoreError("test accuracy disagrees with retained counts")
    rates = m.get("rates_hz", {})

    return {
        "dt_ms": cell["dt_ms"],
        "seed": cell["seed"],
        "t_ms": common["t_ms"],
        "acc": acc,
        "e_rate_hz": finite(rates.get("e"), "E rate"),
        "i_rate_hz": finite(rates.get("i"), "I rate"),
        "n_total": samples,
    }


def snapshot(path: Path, dt: float, common: dict) -> dict:
    with np.load(path, allow_pickle=False) as data:
        if not np.isclose(float(data["dt"]), dt):
            raise PingstoreError("snapshot timestep mismatch")
        result = {key: np.array(data[key]) for key in ("spk_e", "spk_i")}
    steps = duration_steps(common["t_ms"], dt)
    for key, population in (("spk_e", "n_hidden"), ("spk_i", "n_inh")):
        array = result[key]
        if array.shape != (steps, common[population]) or not np.all(
            (array == 0) | (array == 1)
        ):
            raise PingstoreError(f"invalid snapshot shape or spikes for {key}")
    return result
