"""Define the seven MNIST training families and compiled SNNLab specifications.

configuration() resolves fresh scientific settings before execution. Network
authoring and analysis definitions do not load data or launch a stage on import.
"""

from __future__ import annotations

import copy
import math as _artificial_math
import os

from snnlab import lang as _artificial_lang
from snnlab.lang import duration_steps, refractory_metadata

from libraries.rerun_evidence import (
    TR02_TARGETS,
    TRAINING_SEEDS,
    VALIDATION_DRAW_SEEDS,
    paired_name,
    tr02_name,
    validation_protocol,
)

SLUG = "exp022"
RESULT_CHECKPOINT_ROLE = "final_epoch"


# Scientific bank identities and production defaults.
EPOCHS_STANDARD = 50
# SNNLab specialises kernels by batch shape, gradient tracking and input state.
# The final validation batch can require a ninth variant of a full-graph kernel.
COMPILER_RECOMPILE_LIMIT = 64
DT_MS = 0.1
T_MS = 200.0
SEEDS_BASELINE = list(TRAINING_SEEDS)
VARIABLE_RATE_TRAINING_RATES_HZ = (
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
    15.0,
    25.0,
)
VARIABLE_RATE_CONSUMER = "exp082"
RATE_TARGET_GRID_HZ: list[float | None] = list(TR02_TARGETS)
# Calibrated for the sample-wise, population-normalized Hz contract. The prior
# 1e-3 value was carried over from the neuron-summed spike-count objective and
# became 40.96x weaker at N_E=1024 and T=0.2 s. The one-seed calibration at
# {0.004, 0.016, 0.041, 0.1} selected this measured elbow (PR #159).
FR_STRENGTH_UPPER = 0.041
LOW_W_IN_VALUES = (0.05, 0.1, 0.3, 0.9)
TAU_AMPA_MS = 2.0  # AMPA decay — fixed across the collection (no CLI knob)
INPUT_RATE_HZ = 25.0
N_INPUT = 784
N_EXCITATORY = 1024
N_INHIBITORY = 256
N_OUTPUT = 10
WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 1.0
DALES_LAW = True
# Exp022's adopted hidden-neuron dynamics. These are experiment parameters,
# not generic snnsim defaults.
REFRACTORY_E_MS = 1.2
REFRACTORY_I_MS = 0.6
REFRACTORY_POLICY = "exact"
TAU_GABA_GAMMA = 6.0
SHARED_W_IN_SUMMED_PARENT_MEAN = "0.9"
# Stored-weight parameters exactly corresponding to the accepted legacy
# Normal(5.1, 3.8) / 1024 × 225 recipe, now expressed directly.
SHARED_READOUT_W_INIT_MEAN = "1.12060546875"
SHARED_READOUT_W_INIT_STD = "0.8349609375"
TR06_READOUT_W_INIT_MEAN = "0.05"
TR06_READOUT_W_INIT_STD = "0.04"


def refractory_configuration() -> dict:
    return {
        "refractory_e_ms": REFRACTORY_E_MS,
        "refractory_i_ms": REFRACTORY_I_MS,
        "refractory_policy": REFRACTORY_POLICY,
    }


def refractory_execution_configuration(dt_ms: float) -> dict:
    return refractory_metadata(
        REFRACTORY_E_MS,
        REFRACTORY_I_MS,
        dt_ms,
    )


# Production recipe for the next exp022 bank. COBA and PING share the input,
# readout initialization distributions and backward voltage-gradient damping
# selected for exp110. They differ in forward loop engagement: COBA disables the
# E→I→E loop, while PING enables it. Keeping --v-grad-dampen fixed at 1000 removes
# an optimizer mismatch from the architectural comparison.
MODELS = ["coba", "ping"]
DEEP_RED = "#c8102e"
INK_BLACK = "#1a1a1a"
GREY_DARK = "#3a3a3a"
ELECTRIC_CYAN = "#00b4d8"
AMBER = "#e89400"
MUTED = "#666"
MODEL_COLORS = {"coba": DEEP_RED, "ping": INK_BLACK}
MODEL_MARKERS = {"coba": "s", "ping": "D"}

TRAINING_RUN_IDS = {
    "canonical": "TR-01",
    "canonical_artificial_inhibition": "TR-01",
    "activity_frontier": "TR-02",
    "artificial_inhibition": "TR-02",
    "tau_gaba": "TR-03",
    "dt": "TR-04",
    "init": "TR-05",
    "variable_rate": "TR-06",
    "low_w_in": "TR-07",
}

INIT_CONDITIONS: dict[str, tuple] = {
    "frozen_ping": (1.0, False, False),
    "trainable_ping_init": (1.0, True, True),
    "trainable_zero_init": (0.0, True, True),
    "trainable_small_init": (0.1, True, True),
}


TAU_GABA_SWEEP = (4.5, 6.0, 9.0, 12.0, 18.0, 27.0)  # exp041
LEGACY_DT_SWEEP_MS = (0.05, 0.1, 0.25, 0.5, 1.0)
DT_SWEEP_MS = (0.05, 0.1, 0.2, 0.3, 0.6)  # exp044 (the dt exception)
MNIST_TRAIN_SAMPLES = 60000  # official training partition
MNIST_TEST_SAMPLES = 10000  # untouched official test partition
CANONICAL_MAX_SAMPLES = MNIST_TRAIN_SAMPLES  # all official training data
SUBSET_MAX_SAMPLES = 7000  # reduced sweep training pool
MAX_SAMPLES = 100  # plumbing cap on every cell
EPOCHS = 2  # plumbing depth on every cell
BATCH_SIZE = 256  # fixed across every recipe


def rate_target_label(target_hz: float | None) -> str:
    if target_hz is None:
        return "off"
    return "rt" + f"{target_hz:g}".replace(".", "p") + "hz"


def rate_target_display(target_hz: float | None) -> str:
    return "off" if target_hz is None else f"{target_hz:g} Hz"


def seeds_for(target_hz: float | None) -> list[int]:
    """Every target — baseline and interior — runs all three seeds, so the
    accuracy–rate frontier carries across-seed error bars. The interior used to
    be single-seed (a limitation exp109 §2.3 disclosed); this removes it."""
    return list(SEEDS_BASELINE)


def cell_name(model: str, target_hz: float | None, seed: int) -> str:
    """Activity-frontier cell name, including its rate target and seed."""
    return tr02_name(model, target_hz, seed)


def _label(x: float) -> str:
    return f"{x:g}".replace(".", "p")


# ── Cell registry: one spec per trained cell, tagged by family ───────
# Each cell carries its scientific overrides; identities retain the recorded bank names.


def _activity_frontier_cells() -> list[dict]:
    cells = []
    for m in MODELS:
        for target_hz in RATE_TARGET_GRID_HZ:
            for s in seeds_for(target_hz):
                cells.append(
                    {
                        "name": cell_name(m, target_hz, s),
                        "model": m,
                        "family": "activity_frontier",
                        "tag": rate_target_display(target_hz),
                        "seed": s,
                        "dt_ms": DT_MS,
                        "tau_gaba": TAU_GABA_GAMMA,
                        "rate_target_hz": target_hz,
                    }
                )
    return cells


def _tau_gaba_cells() -> list[dict]:
    return [
        {
            "name": f"ping__tg{_label(tau)}__seed{s}",
            "model": "ping",
            "family": "tau_gaba",
            "tag": f"τ={tau:g}",
            "seed": s,
            "dt_ms": DT_MS,
            "tau_gaba": tau,
        }
        for tau in TAU_GABA_SWEEP
        for s in SEEDS_BASELINE
    ]


def _dt_cells(grid=DT_SWEEP_MS) -> list[dict]:
    # The dt sweep is the documented exception that varies dt by design.
    return [
        {
            "name": f"ping__dt{_label(dt)}__seed{s}",
            "model": "ping",
            "family": "dt",
            "tag": f"dt={dt:g}",
            "seed": s,
            "dt_ms": dt,
            "tau_gaba": TAU_GABA_GAMMA,
        }
        for dt in grid
        for s in SEEDS_BASELINE
    ]


def _canonical_cells() -> list[dict]:
    # The canonical reference: rate target = off, trained on ALL of MNIST (not the
    # subset the other families use) once the full standard is restored.
    return [
        {
            "name": f"{m}__canonical__seed{s}",
            "model": m,
            "family": "canonical",
            "tag": "off · all MNIST",
            "seed": s,
            "dt_ms": DT_MS,
            "tau_gaba": TAU_GABA_GAMMA,
            "max_samples": CANONICAL_MAX_SAMPLES,
        }
        for m in MODELS
        for s in SEEDS_BASELINE
    ]


def _init_cells() -> list[dict]:
    cells = []
    for cond, (ei, t_ei, t_ie) in INIT_CONDITIONS.items():
        for s in SEEDS_BASELINE:
            cells.append(
                {
                    "name": f"{cond}__seed{s}",
                    "model": "ping_init",
                    "family": "init",
                    "tag": cond,
                    "seed": s,
                    "dt_ms": DT_MS,
                    "tau_gaba": TAU_GABA_GAMMA,
                    "ei_strength": ei,
                    "trainable_w_ei": t_ei,
                    "trainable_w_ie": t_ie,
                }
            )
    return cells


def _planned_variable_rate_cells() -> list[dict]:
    """Variable-rate, output-LIF spike-count PING bank consumed by exp082."""
    return [
        {
            "name": f"ping__variable_rate__seed{s}",
            "model": "ping",
            "family": "variable_rate",
            "tag": "categorical 0.5–25 Hz · output spike count",
            "seed": s,
            "dt_ms": DT_MS,
            "tau_gaba": TAU_GABA_GAMMA,
            "max_samples": SUBSET_MAX_SAMPLES,
            "readout": "spike-count",
            "input_rates_hz": list(VARIABLE_RATE_TRAINING_RATES_HZ),
            "rate_sampling": "uniform categorical per presentation",
            "consumer": VARIABLE_RATE_CONSUMER,
            "readout_w_init_mean": float(TR06_READOUT_W_INIT_MEAN),
            "readout_w_init_std": float(TR06_READOUT_W_INIT_STD),
            "status": "ready_to_train",
        }
        for s in SEEDS_BASELINE
    ]


def low_w_in_cell_name(w_in: float, seed: int) -> str:
    label = f"{w_in:g}".replace(".", "p")
    return f"ping__low_w_in__win{label}__seed{seed}"


def _low_w_in_cells() -> list[dict]:
    """PING recruitment controls consumed by exp025."""
    return [
        {
            "name": low_w_in_cell_name(w_in, seed),
            "model": "ping",
            "family": "low_w_in",
            "tag": f"W_in={w_in:g}",
            "seed": seed,
            "dt_ms": DT_MS,
            "tau_gaba": TAU_GABA_GAMMA,
            "w_in": w_in,
            "rate_target_hz": 1.0,
        }
        for w_in in LOW_W_IN_VALUES
        for seed in SEEDS_BASELINE
    ]


PLANNED_VARIABLE_RATE_CELLS = _planned_variable_rate_cells()
BASE_CELLS = (
    _canonical_cells()
    + _activity_frontier_cells()
    + _tau_gaba_cells()
    + _dt_cells()
    + _init_cells()
    + _low_w_in_cells()
)
CANONICAL_CELLS = BASE_CELLS + PLANNED_VARIABLE_RATE_CELLS
for _cell in CANONICAL_CELLS:
    _cell["training_run_id"] = TRAINING_RUN_IDS[_cell["family"]]


# Historical scientific identities remain valid v4 inputs; they are never renamed.
LEGACY_CANONICAL_CELLS = [
    copy.deepcopy(cell) for cell in CANONICAL_CELLS if cell["family"] != "dt"
] + _dt_cells(LEGACY_DT_SWEEP_MS)
for _cell in LEGACY_CANONICAL_CELLS:
    _cell["training_run_id"] = TRAINING_RUN_IDS[_cell["family"]]


def cells_for_names(names) -> list[dict]:
    """Resolve one complete registered bank without inferring new training history."""
    actual = set(names)
    artificial = [cell for cell in STUDENT_CELLS if cell["name"] in actual]
    standard = actual - {cell["name"] for cell in artificial}
    for cells in (CANONICAL_CELLS, LEGACY_CANONICAL_CELLS):
        if standard == {cell["name"] for cell in cells}:
            return copy.deepcopy(cells + artificial)
    raise ValueError(
        "bank must contain the historical or current 102-cell registry, optionally with registered students"
    )


def training_run_cells(training_run_id: str) -> tuple[dict, ...]:
    """Return the production cells in training order, including fine-tuning."""
    if training_run_id not in set(TRAINING_RUN_IDS.values()):
        raise ValueError(f"unknown exp022 training-run ID {training_run_id!r}")
    return tuple(
        copy.deepcopy(cell)
        for cell in TRAINING_CELLS
        if cell["training_run_id"] == training_run_id
    )


def training_run_values(training_run_id: str, field: str) -> tuple:
    """Return unique registered values for ``field`` in registry order."""
    values = []
    for cell in training_run_cells(training_run_id):
        if field not in cell:
            raise ValueError(f"{training_run_id} cell {cell['name']} has no {field!r}")
        value = cell[field]
        if not any(value == existing for existing in values):
            values.append(value)
    return tuple(values)


def training_run_cell(training_run_id: str, **identity: object) -> dict:
    """Resolve exactly one registered cell by a small set of identity fields."""
    matches = [
        cell
        for cell in training_run_cells(training_run_id)
        if all(cell.get(field) == value for field, value in identity.items())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one {training_run_id} cell matching {identity}, "
            f"found {len(matches)}"
        )
    return matches[0]


def require_training_run_cells(
    training_run_id: str, expected_names: list[str] | tuple[str, ...] | set[str]
) -> None:
    """Fail clearly when a consumer's expected cell bank drifts from exp022."""
    registered = {cell["name"] for cell in training_run_cells(training_run_id)}
    expected = set(expected_names)
    if expected != registered:
        missing = sorted(registered - expected)
        extra = sorted(expected - registered)
        raise ValueError(
            f"{training_run_id} cell contract mismatch; missing={missing}, extra={extra}"
        )


def scientific_contract(cell: dict, max_samples: int, epochs: int) -> dict:
    """Cold-readable scientific fields that must not hide behind CLI defaults."""
    if cell.get("model") == "coba_artificial":
        raise ValueError(
            "Student settings come from the recorded artificial_configuration"
        )
    input_rates = cell.get("input_rates_hz")
    return {
        "dataset": {
            "name": "mnist",
            "source_train_partition": "official_mnist_train",
            "source_test_partition": "official_mnist_test",
            "training_pool_size": int(max_samples),
            "split": "stratified_90_10_within_official_train",
            "split_seed": 42,
            "optimizer_train_samples": round(max_samples * 0.9),
            "validation_samples": max_samples - round(max_samples * 0.9),
            "official_test_samples": MNIST_TEST_SAMPLES,
            "checkpoint_selection_partition": "validation",
            "official_test_used_during_training": False,
        },
        "input": {
            "encoding": "poisson_max_pixel_rate",
            "rng_policy": "batch_v1",
            "training_root_seed": cell["seed"],
            "epoch_order": "shuffle_seed_plus_zero_based_epoch_keep_remainder",
            "validation": validation_protocol(),
            "reference_encoder_seed": REFERENCE_ENCODER_SEED,
            "channels": N_INPUT,
            "rate_hz": None if input_rates else INPUT_RATE_HZ,
            "rate_distribution_hz": list(input_rates) if input_rates else None,
            "rate_sampling": (
                "uniform_categorical_per_presentation" if input_rates else "fixed"
            ),
        },
        "topology": {
            "excitatory_neurons": N_EXCITATORY,
            "inhibitory_neurons": N_INHIBITORY,
            "output_neurons": N_OUTPUT,
            "output_population": "spiking_lif",
            "ei_loop_enabled": cell["model"] != "coba",
        },
        "dynamics": {
            "presentation_duration_ms": T_MS,
            "presentation_steps": duration_steps(T_MS, float(cell["dt_ms"])),
            "realized_presentation_duration_ms": duration_steps(
                T_MS, float(cell["dt_ms"])
            )
            * float(cell["dt_ms"]),
            **refractory_execution_configuration(float(cell["dt_ms"])),
            "dt_ms": float(cell["dt_ms"]),
            "tau_ampa_ms": TAU_AMPA_MS,
            "tau_gaba_ms": float(cell["tau_gaba"]),
        },
        "constraints": {"dales_law": DALES_LAW},
        "optimizer": {
            "name": "adamw",
            "learning_rate": 0.0004,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip_norm": GRAD_CLIP_NORM,
            "voltage_gradient_damping_divisor": 1000.0,
            "batch_size": BATCH_SIZE,
            "microbatch_size": None,
            "epochs": int(epochs),
        },
        "readout": {
            "mode": cell.get("readout", "mem-mean"),
            "shape": [N_EXCITATORY, N_OUTPUT],
        },
        "seed": int(cell["seed"]),
    }


RESOURCE_TIERS = (
    "standard",
    "fine_dt",
    "canonical_coba",
    "canonical_ping",
    "variable_rate",
    "all",
)


def cell_resource_tier(cell: dict) -> str:
    """Wilkes3 scheduling tier for one scientific registry cell."""
    if cell["family"] == "canonical":
        return f"canonical_{cell['model']}"
    if cell["family"] == "variable_rate":
        return "variable_rate"
    if cell["family"] == "dt" and cell["dt_ms"] == min(DT_SWEEP_MS):
        return "fine_dt"
    return "standard"


def cells_in_resource_tier(tier: str) -> list[dict]:
    """Registry-backed cell list consumed by scheduler wrappers."""
    if tier not in RESOURCE_TIERS:
        raise ValueError(
            f"unknown resource tier {tier!r}; choose from {RESOURCE_TIERS}"
        )
    if tier == "all":
        return list(CANONICAL_CELLS)
    return [cell for cell in CANONICAL_CELLS if cell_resource_tier(cell) == tier]


# Run scale — stamped into the manifest by run_dirs.prepare and rendered as
# the Methods table via RunScale; the mdx never restates these numbers.
SCALE = {
    "schema": "exp022.recipe/v4",
    **refractory_configuration(),
    "dt_sweep_ms": list(DT_SWEEP_MS),
    "presentation_duration_policy": "whole_steps_floor_with_integer_tolerance",
    "dataset": "mnist",
    # Reduced-pool scale; the six canonical cells override to all of MNIST.
    "max_samples": SUBSET_MAX_SAMPLES,
    "epochs": EPOCHS_STANDARD,
    "t_ms": T_MS,
    "dt_ms": DT_MS,
    "batch_size": BATCH_SIZE,
    "seeds": len(SEEDS_BASELINE),
    "cells": len(CANONICAL_CELLS),
    "grid": "7 training-run families",
}


# ── Runner ───────────────────────────────────────────────────────────

# This runner trains at the full per-family standard: the canonical reference
# sees all of MNIST, every sweep family sees the 10% subset, and depth is
# EPOCHS_STANDARD throughout. Set PINGLAB_NB022_PLUMBING=1 to fall back to the
# tiny wiring-check scale (MAX_SAMPLES / EPOCHS) — that trains the whole
# registry in minutes to smoke-test the fan-out without spending the real
# ~94 GPU-hours; it is the only reason the plumbing constants still exist.


def cell_samples_epochs(spec: dict) -> tuple[int, int]:
    """Per-cell (max_samples, epochs) at the full per-family standard.

    Canonical cells carry their own max_samples (all of MNIST); every other
    family falls back to the 10% subset. Depth is EPOCHS_STANDARD for all
    families — the dt sweep is the exception in *dt*, not in epochs.

    PINGLAB_NB022_PLUMBING=1 overrides both to the minutes-long wiring scale."""
    if spec.get("model") == "coba_artificial":
        return spec["max_samples"], spec["epochs"]
    if os.environ.get("PINGLAB_NB022_PLUMBING") == "1":
        return MAX_SAMPLES, EPOCHS
    return spec.get("max_samples") or SUBSET_MAX_SAMPLES, EPOCHS_STANDARD


def _json_safe(o):
    """Replace non-finite floats (NaN/inf from untrained cells) with None so
    the manifest is valid JSON the docs loader can parse."""
    if isinstance(o, float):
        return o if (o == o and abs(o) != float("inf")) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_json_safe(v) for v in o]
    return o


FAMILY_COLORS = {
    "canonical": GREY_DARK,
    "activity_frontier": INK_BLACK,
    "activity_frontier_3seed": INK_BLACK,
    "tau_gaba": DEEP_RED,
    "dt": ELECTRIC_CYAN,
    "init": AMBER,
    "variable_rate": ELECTRIC_CYAN,
    "low_w_in": MUTED,
    "artificial_inhibition": DEEP_RED,
    "canonical_artificial_inhibition": DEEP_RED,
}


FAMILY_ORDER = list(TRAINING_RUN_IDS)
FAMILY_LABELS = {
    "canonical": "Canonical reference",
    "activity_frontier": "Hidden-E activity-ceiling sweep",
    "activity_frontier_3seed": "Hidden-E activity-ceiling sweep (3-seed)",
    "tau_gaba": "τ_GABA ladder",
    "dt": "Δt sweep",
    "init": "Init variants",
    "variable_rate": "Variable-rate streaming bank",
    "low_w_in": "Low-input recruitment sweep",
    "artificial_inhibition": "COBA artificial-inhibition fine-tuning",
    "canonical_artificial_inhibition": "Full-MNIST COBA artificial-inhibition fine-tuning",
}
FAMILY_ARTIFACT_SLUGS = {
    "activity_frontier": "theta_u",
    "low_w_in": "low_w_in",
}


BIOPHYSICS = {
    "capacitance_e_nf": 1.0,
    "capacitance_i_nf": 0.5,
    "leak_e_us": 0.05,
    "leak_i_us": 0.10,
    "resting_mv": -65.0,
    "threshold_mv": -50.0,
    "reset_mv": -65.0,
    "readout_tau_ms": 2.0,
    "readout_threshold": 1.0,
}
REFERENCE_ENCODER_SEED = 0
# Historical public constants for readers of pre-native banks.
TRAINING_RATE_SEED_OFFSET = 82001
VALIDATION_ENCODER_SEEDS = VALIDATION_DRAW_SEEDS
VALIDATION_RATE_SEEDS = (20270415, 20270416, 20270417)


def training_settings(cell, max_samples, epochs):
    """Complete supported scientific settings, independent of a CLI parser."""
    if cell.get("model") == "coba_artificial":
        raise ValueError(
            "Students require artificial_configuration and the source-pinned fine-tuning adapter"
        )
    target = cell.get("rate_target_hz")
    w_in = cell.get("w_in", float(SHARED_W_IN_SUMMED_PARENT_MEAN))
    return {
        "model": "ping",
        "dataset": "mnist",
        "max_samples": max_samples,
        "epochs": epochs,
        "dt": float(cell["dt_ms"]),
        "t_ms": T_MS,
        "tau_ampa_ms": TAU_AMPA_MS,
        "tau_gaba_ms": float(cell["tau_gaba"]),
        "seed": cell["seed"],
        "n_in": N_INPUT,
        "n_hidden": N_EXCITATORY,
        "n_inh": N_INHIBITORY,
        "n_out": N_OUTPUT,
        "hidden_sizes": [N_EXCITATORY],
        "input_rate": INPUT_RATE_HZ,
        "input_rates": cell.get("input_rates_hz"),
        "input_rate_sampling": "uniform_categorical_per_presentation"
        if cell.get("input_rates_hz")
        else "fixed",
        "w_in": [w_in, w_in * 0.1],
        "w_in_initial_zero_fraction": 0.95,
        "recurrent_initial_zero_fraction": 0.0,
        "readout_w_init_mean": cell.get(
            "readout_w_init_mean", float(SHARED_READOUT_W_INIT_MEAN)
        ),
        "readout_w_init_std": cell.get(
            "readout_w_init_std", float(SHARED_READOUT_W_INIT_STD)
        ),
        "readout_w_out_scale": None,
        "readout_mode": cell.get("readout", "mem-mean"),
        "ei_strength": cell.get("ei_strength", 0.0 if cell["model"] == "coba" else 1.0),
        "ei_ratio": 2.0,
        "trainable_w_ei": cell.get("trainable_w_ei", False),
        "trainable_w_ie": cell.get("trainable_w_ie", False),
        "trainable_w_ee": False,
        "trainable_w_ii": False,
        "dales_law": True,
        "signed_readout": False,
        "readout_bias": False,
        "adaptive_threshold": False,
        "train_leak": False,
        "state_clamp": False,
        "v_grad_dampen": 1000.0,
        "surrogate_slope": 1.0,
        "lr": 0.0004,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP_NORM,
        "fr_reg_upper_strength": 0.0 if target is None else FR_STRENGTH_UPPER,
        "fr_reg_upper_target_hz": target or 0.0,
        **refractory_configuration(),
    }


def author_network(training, *, observables=()):
    """Compile this experiment's E/I classifier and requested observables."""
    from types import SimpleNamespace

    from snnlab import lang

    biophysics = BIOPHYSICS
    refractory = refractory_configuration()
    dt = training["dt"]
    net = lang.Network(SLUG, dt=dt * lang.ms)
    drive = net.input(
        "drive",
        shape=("time", "batch", training["n_in"]),
        signal_type="spikes",
        unit="spike",
    )
    neurons = {}
    for label in ("e", "i"):
        capacitance, leak = (
            biophysics[f"capacitance_{label}_nf"],
            biophysics[f"leak_{label}_us"],
        )
        neurons[label] = lang.COBA_LIF(
            tau_mem=capacitance / leak * lang.ms,
            capacitance_nf=capacitance,
            leak_us=leak,
            resting_mv=biophysics["resting_mv"],
            threshold_mv=biophysics["threshold_mv"],
            reset_mv=biophysics["reset_mv"],
            initial_voltage_mv=biophysics["resting_mv"],
            refractory=refractory[f"refractory_{label}_ms"] * lang.ms,
            voltage_grad_dampen=training["v_grad_dampen"],
        )
    # Reciprocal E/I loop with excitatory drive to E only.
    ping_ampa = lang.AMPA(tau=training["tau_ampa_ms"] * lang.ms)
    ping_gaba = lang.GABA(tau=training["tau_gaba_ms"] * lang.ms)
    ping_recurrent_delay = dt * lang.ms
    ping_e = net.population("E", size=training["n_hidden"], neuron=neurons["e"])
    ping_i = net.population("I", size=training["n_inh"], neuron=neurons["i"])
    ping_input_to_e = net.connect(
        drive,
        ping_e.excitatory,
        name="input_to_E",
        synapse=ping_ampa,
        weight=lang.LowerClampedNormal(
            training["w_in"][0],
            training["w_in"][1],
            initial_zero_fraction=training["w_in_initial_zero_fraction"],
            zeroing="bernoulli",
        ),
        constraint=lang.NonNegative(),
        initialization_scaling="fan_in_normalized",
    )
    ping_e_to_i = net.connect(
        ping_e.spikes,
        ping_i.excitatory,
        name="E_to_I",
        synapse=ping_ampa,
        weight=lang.LowerClampedNormal(
            training["ei_strength"], training["ei_strength"] * 0.1
        ),
        constraint=lang.NonNegative(),
        connection="recurrent",
        delay=ping_recurrent_delay,
        initialization_scaling="fan_in_normalized",
    )
    ping_i_to_e = net.connect(
        ping_i.spikes,
        ping_e.inhibitory,
        name="I_to_E",
        synapse=ping_gaba,
        weight=lang.LowerClampedNormal(
            training["ei_strength"] * training["ei_ratio"],
            training["ei_strength"] * training["ei_ratio"] * 0.1,
        ),
        constraint=lang.NonNegative(),
        connection="recurrent",
        delay=ping_recurrent_delay,
        initialization_scaling="fan_in_normalized",
    )
    circuit = SimpleNamespace(
        e=ping_e,
        i=ping_i,
        input_to_e=ping_input_to_e,
        e_to_i=ping_e_to_i,
        i_to_e=ping_i_to_e,
    )
    output = net.population(
        "readout",
        size=training["n_out"],
        spiking=True,
        neuron=lang.LeakyIntegrator(
            tau=biophysics["readout_tau_ms"] * lang.ms,
            soft_reset_threshold=biophysics["readout_threshold"],
            initial_voltage=0,
            surrogate_slope=training["surrogate_slope"],
        ),
    )
    net.connect(
        circuit.e.spikes,
        output.excitatory,
        name="readout_projection",
        synapse=lang.LeakyIntegrator(tau=biophysics["readout_tau_ms"] * lang.ms),
        weight=lang.LowerClampedNormal(
            training["readout_w_init_mean"], training["readout_w_init_std"]
        ),
        constraint=lang.NonNegative(),
        initialization_scaling="direct",
    )
    scores = lang.reduce(
        output.pre_reset_voltage
        if training.get("readout_mode", "mem-mean") == "mem-mean"
        else output.spikes,
        operation="mean"
        if training.get("readout_mode", "mem-mean") == "mem-mean"
        else "sum",
        over="time",
        name="readout_reduction",
    )
    net.output("class_scores", scores)
    for label, pop in (("e", circuit.e), ("i", circuit.i)):
        net.output(
            f"spk_{label}_count",
            lang.reduce(
                pop.spikes, operation="sum", over="time", name=f"{label}_counts"
            ),
        )
        if "spikes" in observables:
            net.expose(pop.spikes, name=f"spk_{label}")
    if "traces" in observables:
        for key, value in {
            "v_e": circuit.e.voltage,
            "v_i": circuit.i.voltage,
            "ge_e": circuit.input_to_e.conductance,
            "ge_i": circuit.e_to_i.conductance,
            "gi_e": circuit.i_to_e.conductance,
        }.items():
            net.expose(value, name=key)
    learned = ["input_to_E.weight", "readout_projection.weight"]
    frozen = []
    for name, enabled in [
        ("E_to_I.weight", training["trainable_w_ei"]),
        ("I_to_E.weight", training["trainable_w_ie"]),
    ]:
        (learned if enabled else frozen).append(name)
    groups = [lang.ParameterGroup(learned, name="learned", lr=training["lr"])]
    if frozen:
        groups.append(lang.ParameterGroup(frozen, name="feedback", lr=0.0, frozen=True))
    regularizers = ()
    if training["fr_reg_upper_strength"]:
        regularizers = (
            lang.SpikeBudgetPenalty(
                signals=(circuit.e.spikes,),
                ceiling_hz=training["fr_reg_upper_target_hz"],
                strength=training["fr_reg_upper_strength"],
            ),
        )
    specification = lang.TrainSpec(
        objectives=(lang.CrossEntropy(prediction=scores, target="digit"),),
        parameter_groups=groups,
        optimizer=lang.AdamW(lr=training["lr"], weight_decay=training["weight_decay"]),
        regularizers=regularizers,
        gradient_clip=training["grad_clip"],
        surrogate=lang.FastSigmoid(slope=training["surrogate_slope"]),
        epochs=training["epochs"],
        presentation_duration=duration_steps(training["t_ms"], training["dt"])
        * training["dt"]
        * lang.ms,
    )
    return lang.compile(
        net,
        training=specification,
        target="tools/snnsim",
        refractory_timing="legacy_coba",
    )


def diagnostic_request(training, cell):
    return {
        "checkpoint_role": RESULT_CHECKPOINT_ROLE,
        "input": "snapshot",
        "digit": 0,
        "sample": 0,
        "t_ms": training["t_ms"],
        "input_rate_hz": 5.0
        if cell["family"] == "variable_rate"
        else training["input_rate"],
        "batch_size": 1,
        "subset_seed": 42,
        "encoder_seed": training["seed"],
        "observables": ["spikes", "traces"],
        "products": [],
    }


def configuration(*, plumbing=False, tr01_students=False):
    """Resolve every bank cell's scientific settings before execution.

    Keep the frozen v9 campaign valid. The v10 extension adds three TR-01
    students. The shortened plumbing profile cannot supply their checkpoints.
    """
    if type(plumbing) is not bool or type(tr01_students) is not bool:
        raise ValueError("plumbing and tr01_students must be boolean")
    if plumbing and tr01_students:
        raise ValueError("TR-01 students require production checkpoints")
    cfg = dict(
        schema="exp022.recipe/v10" if tr01_students else "exp022.recipe/v9",
        validation_encoder_draws=validation_protocol(),
        precision="highest",
        profile="plumbing" if plumbing else "production",
        cells=[],
        students=[]
        if plumbing
        else (STUDENT_CELLS if tr01_students else ARTIFICIAL_CELLS),
    )
    for cell in CANONICAL_CELLS:
        samples = (
            MAX_SAMPLES if plumbing else cell.get("max_samples") or SUBSET_MAX_SAMPLES
        )
        epochs = EPOCHS if plumbing else EPOCHS_STANDARD
        cfg["cells"].append(
            dict(
                name=cell["name"],
                training_run_id=cell["training_run_id"],
                settings=training_settings(cell, samples, epochs),
            )
        )
    return copy.deepcopy(cfg)


# TR-01 and TR-02 fine-tune COBA from matched epoch-50 checkpoints.

ARTIFICIAL_TRAINABLE = ("input_to_E.weight", "readout_projection.weight")
ARTIFICIAL_RATE_TARGETS_HZ = tuple(RATE_TARGET_GRID_HZ)
ARTIFICIAL_RATE_PENALTY_STRENGTH = FR_STRENGTH_UPPER
ARTIFICIAL_SOURCE_SEEDS = tuple(SEEDS_BASELINE)
ARTIFICIAL_POISSON_METHOD = "poisson_moment_matched_v1"
ARTIFICIAL_TEACHER_COUNT_METHOD = "teacher_rate_count_timing_v3"
ARTIFICIAL_COUNT_METHODS = (
    "count_matched_timing_v1",
    "count_matched_timing_v2",
    ARTIFICIAL_TEACHER_COUNT_METHOD,
)
ARTIFICIAL_EXTENDED_METHODS = (
    "count_matched_timing_v2",
    ARTIFICIAL_TEACHER_COUNT_METHOD,
)
ARTIFICIAL_MAPPING = {
    "input_to_E.weight": "W_ff.0",
    "readout_projection.weight": "W_ff.1",
    "E_to_I.weight": "W_ei.1",
    "I_to_E.weight": "W_ie.1",
}


def artificial_target_label(target):
    return "off" if target is None else "rt" + f"{target:g}".replace(".", "p") + "hz"


def artificial_sweep_configurations(*, seed=None, **overrides):
    """Return all matched TR-02 pairs or restrict the sweep to one parent seed."""
    seeds = ARTIFICIAL_SOURCE_SEEDS if seed is None else (seed,)
    return [
        artificial_configuration(seed=s, rate_target_hz=t, **overrides)
        for t in ARTIFICIAL_RATE_TARGETS_HZ
        for s in seeds
    ]


def artificial_resolve_condition(cfg, overrides):
    if type(cfg["seed"]) is not int or cfg["seed"] not in ARTIFICIAL_SOURCE_SEEDS:
        raise ValueError("Source seed must be 42, 43 or 44")
    target = cfg["rate_target_hz"]
    if isinstance(target, bool) or target not in ARTIFICIAL_RATE_TARGETS_HZ:
        raise ValueError("Unsupported TR02 activity ceiling")
    strength = 0.0 if target is None else ARTIFICIAL_RATE_PENALTY_STRENGTH
    if "rate_penalty" in overrides and cfg["rate_penalty"] != strength:
        raise ValueError("Rate penalty must match the TR02 ceiling protocol")
    cfg["rate_penalty"] = strength
    for kind in ("coba", "ping"):
        cell = paired_name(cfg["training_run_id"], kind, target, cfg["seed"])
        if kind + "_cell" in overrides and cfg[kind + "_cell"] != cell:
            raise ValueError("Source cell must match the ceiling and seed")
        cfg[kind + "_cell"] = cell


def mnist_indices(labels, pool_size):
    """Use one stratified, ordered split for parents and both student cohorts."""
    import numpy as np
    from sklearn.model_selection import train_test_split

    ids = np.arange(len(labels))
    if pool_size < len(ids):
        ids = np.random.RandomState(42).choice(len(ids), pool_size, replace=False)
    return train_test_split(
        ids,
        test_size=max(int(np.ceil(len(ids) * 0.1)), len(np.unique(labels[ids]))),
        random_state=42,
        stratify=labels[ids],
    )


def student_split(run_id):
    if run_id == "TR-01":
        return 54000, 6000
    if run_id == "TR-02":
        return 6300, 700
    raise ValueError("Artificial inhibition is the final part of TR-02 or TR-01")


def artificial_configuration(*, training_run_id="TR-02", **overrides):
    train_images, validation_images = student_split(training_run_id)
    cfg = dict(
        training_family="canonical_artificial_inhibition"
        if training_run_id == "TR-01"
        else "artificial_inhibition",
        training_run_id=training_run_id,
        source_run=None,
        source_digest=None,
        coba_cell=None,
        ping_cell=None,
        seed=42,
        execution_backend="snnlab.sim.train",
        train_images=train_images,
        validation_images=validation_images,
        microbatch_size=None,
        sensory_seed=171001,
        encoding_method="torch_device_v1",
        calibration_seed=171002,
        teacher_statistics="per_image_conductance_and_i_rate_v1",
        shuffle_seed=171003,
        training_seed=171004,
        validation_seed=171005,
        epochs=10,
        batch_size=256,
        validation_draws=3,
        dt_ms=0.1,
        duration_ms=200.0,
        inhibition_method=ARTIFICIAL_POISSON_METHOD,
        target_events_per_source=None,
        timing_bisections=24,
        bracket_attempts=1000,
        inhibition_prehistory_ms=60.0,
        input_rate_hz=25.0,
        tau_gaba_ms=6.0,
        tau_ampa_ms=2.0,
        n_input=784,
        n_e=1024,
        n_i=256,
        n_output=10,
        lr=0.0004,
        weight_decay=0.0,
        grad_clip=1.0,
        surrogate_slope=1.0,
        voltage_grad_dampen=1000.0,
        calibration_std_tolerance=0.01,
        rate_penalty=0.0,
        rate_target_hz=None,
        device="cpu",
        threads=8,
        profile_encoding=False,
        compile_mode="auto",
        precision="highest",
        evaluation_schedule="validation_each_epoch_train_final_only",
        final_training_draw=0,
        replay_batch_size=16,
        calibration_batch_size=1,
        calibration_inflight_batches=2,
        checkpoint_role="final_epoch",
        refractory_timing="legacy_coba",
        inhibition="Independent Poisson counts per timestep and private E channel; per-image rates and constant amplitudes analytically fitted to frozen PING conductance mean and variance using the exact discrete exponential filter; fitted parameters frozen, fresh training draws and three fixed validation draws; 60-ms inhibition-only prehistory; fresh neurons at t=0; one-step delay; finite-trial moments fluctuate",
        primary_comparison="final_epoch versus epoch_zero; paired validation inputs",
        retention_estimate="<350 MB; compact dataset/calibration arrays, native snapshots and final/selected checkpoints; one illustrative trial",
        validation_limitation="Original validation partition already used for source checkpoint selection; no independent test-set claim",
    )
    if set(overrides) - set(cfg):
        raise ValueError("Unknown configuration override")
    if (
        overrides.get("training_family", cfg["training_family"])
        != cfg["training_family"]
    ):
        raise ValueError("Unexpected student training family")
    cfg.update(overrides)
    artificial_resolve_condition(cfg, overrides)
    for key in (
        "train_images",
        "validation_images",
        "replay_batch_size",
        "epochs",
        "batch_size",
        "validation_draws",
        "calibration_batch_size",
        "calibration_inflight_batches",
    ):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Invalid {key}")
    if cfg["device"] not in {"cpu", "cuda"}:
        raise ValueError("Device must be cpu or cuda")
    if "calibration_batch_size" not in overrides:
        cfg["calibration_batch_size"] = 64 if cfg["device"] == "cuda" else 1
    artificial_resolve_execution(cfg)
    if training_run_id == "TR-01" and (
        (cfg["train_images"], cfg["validation_images"])
        != (train_images, validation_images)
        or cfg["epochs"] != 10
        or cfg["inhibition_method"] != ARTIFICIAL_POISSON_METHOD
    ):
        raise ValueError(
            "TR-01 requires ten epochs on the full MNIST split with Poisson inhibition"
        )
    if (
        cfg["train_images"] > train_images
        or cfg["validation_images"] > validation_images
    ):
        raise ValueError("Requested images exceed the pinned source partitions")
    history = cfg["inhibition_prehistory_ms"] / cfg["dt_ms"]
    if (
        not _artificial_math.isfinite(history)
        or history < 0
        or (not _artificial_math.isclose(history, round(history), abs_tol=1e-09))
    ):
        raise ValueError(
            "Inhibitory prehistory must be a nonnegative integer number of timesteps"
        )
    if cfg["inhibition_method"] not in (
        *ARTIFICIAL_COUNT_METHODS,
        ARTIFICIAL_POISSON_METHOD,
    ):
        raise ValueError("Unsupported inhibition method")
    artificial_resolve_event_count(cfg, overrides)
    for key in ("timing_bisections", "bracket_attempts"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Invalid {key}")
    if history > round(cfg["duration_ms"] / cfg["dt_ms"]):
        raise ValueError("Inhibitory prehistory exceeds its preceding timing window")
    cfg["inhibition_prehistory_steps"] = round(history)
    cfg["steps"] = round(cfg["duration_ms"] / cfg["dt_ms"])
    return cfg


def artificial_resolve_event_count(cfg, overrides):
    if cfg["inhibition_method"] == ARTIFICIAL_POISSON_METHOD:
        if cfg["target_events_per_source"] is not None:
            raise ValueError(
                "Poisson event counts fluctuate; a fixed count is incompatible"
            )
        return
    if cfg["inhibition_method"] == ARTIFICIAL_TEACHER_COUNT_METHOD:
        if cfg["target_events_per_source"] is not None:
            raise ValueError(
                "Teacher-rate counts must come from each image, not a fixed override"
            )
        return
    if "target_events_per_source" not in overrides:
        cfg["target_events_per_source"] = 24
    count = cfg["target_events_per_source"]
    if type(count) is not int or not 1 <= count < round(
        cfg["duration_ms"] / cfg["dt_ms"]
    ):
        raise ValueError("Invalid target_events_per_source")


def artificial_resolve_execution(cfg):
    if cfg["encoding_method"] not in {"numpy_v1", "torch_device_v1"}:
        raise ValueError("Invalid encoding_method")
    if cfg["microbatch_size"] is not None and (
        type(cfg["microbatch_size"]) is not int
        or not 1 <= cfg["microbatch_size"] <= cfg["batch_size"]
    ):
        raise ValueError("Invalid microbatch_size")
    if cfg["compile_mode"] == "auto":
        cfg["compile_mode"] = "default" if cfg["device"] == "cuda" else None
    if cfg["compile_mode"] not in (None, "default"):
        raise ValueError("Invalid compile_mode")
    if cfg["precision"] != "highest":
        raise ValueError("New executions require highest precision")


def artificial_author_network(cfg, *, teacher=False, record_spikes=False):
    net = _artificial_lang.Network(
        "PING_teacher" if teacher else "COBA_adaptation",
        dt=cfg["dt_ms"] * _artificial_lang.ms,
    )
    drive = net.input(
        "drive",
        shape=("time", "batch", cfg["n_input"]),
        signal_type="spikes",
        unit="spike",
    )
    pops = {}
    for name, size, c, leak, ref in [
        ("E", cfg["n_e"], 1.0, 0.05, 1.2),
        ("I", cfg["n_i"], 0.5, 0.1, 0.6),
    ]:
        pops[name] = net.population(
            name,
            size=size,
            neuron=_artificial_lang.COBA_LIF(
                tau_mem=c / leak * _artificial_lang.ms,
                capacitance_nf=c,
                leak_us=leak,
                resting_mv=-65.0,
                threshold_mv=-50.0,
                reset_mv=-65.0,
                initial_voltage_mv=-65.0,
                refractory=ref * _artificial_lang.ms,
                voltage_grad_dampen=cfg["voltage_grad_dampen"],
            ),
        )
    if record_spikes:
        for name, population in pops.items():
            net.output(name + "_spikes", population.spikes)

    def projection(
        src,
        dst,
        name,
        tau,
        inhibitory=False,
        recurrent=False,
        delay=0.0,
        *,
        private=False,
    ):
        return net.connect(
            src,
            dst,
            name=name,
            synapse=(_artificial_lang.GABA if inhibitory else _artificial_lang.AMPA)(
                tau=tau * _artificial_lang.ms
            ),
            weight=_artificial_lang.Constant(1.0 if private else 0.0),
            connectivity=_artificial_lang.OneToOne() if private else None,
            initialization_scaling="direct",
            constraint=_artificial_lang.NonNegative(),
            delay=delay * _artificial_lang.ms,
            **{"connection": "recurrent"} if recurrent else {},
        )

    projection(drive, pops["E"].excitatory, "input_to_E", cfg["tau_ampa_ms"])
    projection(
        pops["E"].spikes,
        pops["I"].excitatory,
        "E_to_I",
        cfg["tau_ampa_ms"],
        recurrent=True,
        delay=cfg["dt_ms"],
    )
    gaba = projection(
        pops["I"].spikes,
        pops["E"].inhibitory,
        "I_to_E",
        cfg["tau_gaba_ms"],
        True,
        True,
        cfg["dt_ms"],
    )
    if teacher:
        net.output("g_ping", gaba.conductance)
        net.output(
            "i_count",
            _artificial_lang.reduce(
                pops["I"].spikes, operation="sum", over="time", name="I_counts"
            ),
        )
    else:
        private = net.input(
            "artificial",
            shape=("time", "batch", cfg["n_e"]),
            signal_type="continuous",
            unit="1",
        )
        gaba = projection(
            private,
            pops["E"].inhibitory,
            "artificial_to_E",
            cfg["tau_gaba_ms"],
            True,
            delay=cfg["dt_ms"],
            private=True,
        )
        if record_spikes:
            net.output("g_artificial", gaba.conductance)
    out = net.population(
        "readout",
        size=cfg["n_output"],
        spiking=True,
        neuron=_artificial_lang.LeakyIntegrator(
            tau=2.0 * _artificial_lang.ms,
            soft_reset_threshold=1.0,
            initial_voltage=0.0,
            surrogate_slope=cfg["surrogate_slope"],
        ),
    )
    net.connect(
        pops["E"].spikes,
        out.excitatory,
        name="readout_projection",
        synapse=_artificial_lang.LeakyIntegrator(tau=2.0 * _artificial_lang.ms),
        weight=_artificial_lang.Constant(0.0),
        initialization_scaling="direct",
        constraint=_artificial_lang.NonNegative(),
    )
    scores = _artificial_lang.reduce(
        out.pre_reset_voltage, operation="mean", over="time", name="mean_scores"
    )
    net.output("scores", scores)
    net.output(
        "e_count",
        _artificial_lang.reduce(
            pops["E"].spikes, operation="sum", over="time", name="E_counts"
        ),
    )
    training = (
        None
        if teacher
        else _artificial_lang.TrainSpec(
            objectives=(
                _artificial_lang.CrossEntropy(prediction=scores, target="digit"),
            ),
            regularizers=(
                _artificial_lang.SpikeBudgetPenalty(
                    signals=(pops["E"].spikes,),
                    ceiling_hz=cfg["rate_target_hz"],
                    strength=cfg["rate_penalty"],
                ),
            )
            if cfg["rate_penalty"]
            else (),
            parameter_groups=(
                _artificial_lang.ParameterGroup(
                    list(ARTIFICIAL_TRAINABLE), name="learned", lr=cfg["lr"]
                ),
                _artificial_lang.ParameterGroup(
                    ["E_to_I.weight", "I_to_E.weight", "artificial_to_E.weight"],
                    name="frozen",
                    lr=0.0,
                    frozen=True,
                ),
            ),
            optimizer=_artificial_lang.AdamW(
                lr=cfg["lr"], weight_decay=cfg["weight_decay"]
            ),
            gradient_clip=cfg["grad_clip"],
            surrogate=_artificial_lang.FastSigmoid(slope=cfg["surrogate_slope"]),
            epochs=cfg["epochs"],
            presentation_duration=cfg["duration_ms"] * _artificial_lang.ms,
        )
    )
    return _artificial_lang.compile(
        net, training=training, target=None, refractory_timing=cfg["refractory_timing"]
    )


def artificial_test_configuration():
    """The manuscript TR02 endpoint protocol; independent inhibition draw."""
    return dict(
        schema="exp171.test/v1",
        partition="official_mnist_test",
        samples=1000,
        subset_seed=42,
        encoder_seed=20260415,
        batch_size=64,
        encoding_draws=1,
        inhibition_seed=171006,
        checkpoint_role="final_epoch",
        precision="highest",
    )


def artificial_matched_input_configuration(training_run, baseline_analysis):
    """Frozen selected student on the exact retained TR01 digit-zero input."""
    return dict(
        schema="exp171.matched-input/v2",
        training_run=training_run,
        baseline_analysis=baseline_analysis,
        baseline_rate_hz=25.0,
        device="cpu",
        threads=2,
        seed=42,
        teacher_policy="TR02 teacher calibrated separately on each exact recorded digit-zero sensory-rate draw",
        inhibition_policy="per-rate private Poisson parameters fit teacher conductance mean and variance in stationary expectation; per-rate 60-ms GABA prehistory; common image/draw RNG seed across rates",
        checkpoint_policy="retain original best-validation student; no retraining",
        scope="one digit-zero image, one trained student, one input/noise draw; descriptive diagnostic",
    )


def artificial_spectrum_configuration():
    """Display spectral shape independently of absolute population power."""
    return dict(
        schema="band-normalized-psd/v1",
        band_hz=[5.0, 150.0],
        normalization="unit_area",
        quadrature="trapezoidal",
        interpretation="fraction of 5–150 Hz power per Hz; absolute density retained separately",
    )


# One adaptation per target and parent seed. Historical imports use seed 42.
ARTIFICIAL_CELLS = [
    dict(
        name=tr02_name("coba_artificial", target, seed),
        model="coba_artificial",
        family="artificial_inhibition",
        training_run_id=TRAINING_RUN_IDS["artificial_inhibition"],
        tag=rate_target_display(target),
        seed=seed,
        rate_target_hz=target,
        dt_ms=0.1,
        tau_gaba=6.0,
        epochs=10,
        max_samples=7000,
        protocol="fine_tuning",
        refractory_timing="legacy_coba",
    )
    for target in ARTIFICIAL_RATE_TARGETS_HZ
    for seed in ARTIFICIAL_SOURCE_SEEDS
]
TR01_ARTIFICIAL_CELLS = [
    dict(
        cell,
        name=paired_name("TR-01", "coba_artificial", None, cell["seed"]),
        family="canonical_artificial_inhibition",
        training_run_id="TR-01",
        max_samples=CANONICAL_MAX_SAMPLES,
        tag="off · all MNIST",
    )
    for cell in ARTIFICIAL_CELLS
    if cell["rate_target_hz"] is None
]
# ARTIFICIAL_CELLS retains the original 18-entry v9 Slurm array ordering.
STUDENT_CELLS = TR01_ARTIFICIAL_CELLS + ARTIFICIAL_CELLS
TRAINING_CELLS = sorted(
    CANONICAL_CELLS + STUDENT_CELLS, key=lambda cell: cell["training_run_id"]
)
