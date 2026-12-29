"""Exp022 MNIST training recipe.

configuration() resolves the full bank without reading data or running a model.
training_grid() indexes its tasks for both direct and Slurm execution.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

from snnlab import lang
from snnlab.lang import duration_steps

TRAINING_ONLY_SCHEMA = "exp022.recipe/v11"
COMPACT_SCHEMA = "exp022.recipe/v12"
PROBE_FREE_SCHEMAS = {TRAINING_ONLY_SCHEMA, COMPACT_SCHEMA}
TRAINING_FOLDERS = {f"TR-{i:02}": f"tr{i:02}" for i in range(1, 8)}
TRAINING_SEEDS = (42, 43, 44)
TR02_TARGETS = (None, 25.0, 10.0, 5.0, 2.5, 1.0)
VALIDATION_DRAW_SEEDS = (20260415, 20260416, 20260417)


SLUG = "exp022"
RESULT_CHECKPOINT_ROLE = "final_epoch"


# MNIST split and optimisation shared by the seven runs.
MNIST_TRAIN_SAMPLES = 60000  # official training partition
MNIST_TEST_SAMPLES = 10000  # untouched official test partition
CANONICAL_MAX_SAMPLES = MNIST_TRAIN_SAMPLES  # all official training data
SUBSET_MAX_SAMPLES = 7000  # reduced sweep training pool
BATCH_SIZE = 256  # fixed across every recipe

WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 1.0
EPOCHS_STANDARD = 50
STUDENT_EPOCHS = 10
STUDENT_EVALUATION_SCHEDULE = "validation_initial_and_each_epoch"
LEARNING_RATE = 0.0004
VOLTAGE_GRAD_DAMPEN = 1000.0
SURROGATE_SLOPE = 1.0
SPLIT_SEED = 42
VALIDATION_FRACTION = 0.1
# SNNLab specialises kernels by batch shape, gradient tracking and input state.
# The final validation batch can require a ninth variant of a full-graph kernel.
COMPILER_RECOMPILE_LIMIT = 64
# Calibrated for the sample-wise, population-normalized Hz contract. The prior
# 1e-3 value was carried over from the neuron-summed spike-count objective and
# became 40.96x weaker at N_E=1024 and T=0.2 s. The one-seed calibration at
# {0.004, 0.016, 0.041, 0.1} selected this measured elbow (PR #159).
FR_STRENGTH_UPPER = 0.041

# Shared E/I dynamics and initialisation.
DT_MS = 0.1
T_MS = 200.0
REFRACTORY_TIMING = "legacy_coba"
TAU_AMPA_MS = 2.0
INPUT_RATE_HZ = 25.0
N_INPUT = 784
N_EXCITATORY = 1024
N_INHIBITORY = 256
N_OUTPUT = 10
DALES_LAW = True
REFRACTORY_E_MS = 1.2
REFRACTORY_I_MS = 0.6
REFRACTORY_POLICY = "exact"
TAU_GABA_GAMMA = 6.0
SHARED_W_IN_SUMMED_PARENT_MEAN = "0.9"

# Stored readout weights use Normal(5.1, 3.8) / 1024 × 225.
SHARED_READOUT_W_INIT_MEAN = "1.12060546875"
SHARED_READOUT_W_INIT_STD = "0.8349609375"
TR06_READOUT_W_INIT_MEAN = "0.05"
TR06_READOUT_W_INIT_STD = "0.04"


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

# Sweep definitions. COBA disables the E→I→E loop.
MODELS = ["coba", "ping"]
SEEDS_BASELINE = list(TRAINING_SEEDS)
RATE_TARGET_GRID_HZ: list[float | None] = list(TR02_TARGETS)
# TR-05 values give initial E→I strength, trainable E→I and trainable I→E.
INIT_CONDITIONS: dict[str, tuple] = {
    "frozen_ping": (1.0, False, False),
    "trainable_ping_init": (1.0, True, True),
    "trainable_zero_init": (0.0, True, True),
    "trainable_small_init": (0.1, True, True),
}

TAU_GABA_SWEEP = (4.5, 6.0, 9.0, 12.0, 18.0, 27.0)  # exp041
DT_SWEEP_MS = (0.05, 0.1, 0.2, 0.3, 0.6)  # exp044 (the dt exception)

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

LOW_W_IN_VALUES = (0.05, 0.1, 0.3, 0.9)

ARTIFICIAL_TRAINABLE = ("input_to_E.weight", "readout_projection.weight")
ARTIFICIAL_RATE_TARGETS_HZ = TR02_TARGETS
ARTIFICIAL_RATE_PENALTY_STRENGTH = FR_STRENGTH_UPPER
ARTIFICIAL_SOURCE_SEEDS = TRAINING_SEEDS
ARTIFICIAL_POISSON_METHOD = "poisson_moment_matched_v1"
ARTIFICIAL_MAPPING = {
    "input_to_E.weight": "W_ff.0",
    "readout_projection.weight": "W_ff.1",
    "E_to_I.weight": "W_ei.1",
    "I_to_E.weight": "W_ie.1",
}

# Training runs. The order here is also the sequential execution order.
TRAINING_RUNS = {
    "TR-01": "Full MNIST, including matched artificial inhibition",
    "TR-02": "Activity penalties, including matched artificial inhibition",
    "TR-03": "GABA decay time",
    "TR-04": "Simulation timestep",
    "TR-05": "Inhibitory weight initialisation",
    "TR-06": "Variable input rate",
    "TR-07": "Low input weight",
}
STUDENT_FAMILIES = {
    "TR-01": "canonical_artificial_inhibition",
    "TR-02": "artificial_inhibition",
}


def configuration():
    """Resolve all 102 base models and 21 students in Slurm order."""
    cells, students = _bank_cells()
    return dict(
        schema=COMPACT_SCHEMA,
        validation_encoder_draws=validation_protocol(),
        precision="highest",
        profile="production",
        cells=[
            dict(
                name=cell["name"],
                training_run_id=cell["training_run_id"],
                settings=training_settings(cell, *cell_samples_epochs(cell)),
            )
            for cell in cells
        ],
        students=students,
    )


def training_grid(definition):
    """Map (TR folder, set, model, seed) to (scientific name, relative path)."""
    if definition.get("schema") != COMPACT_SCHEMA:
        raise ValueError(f"Expected {COMPACT_SCHEMA} training settings")
    paths = training_paths(definition)
    grid = {}
    rows = definition["cells"] + definition["students"]
    for row in sorted(rows, key=lambda row: row["training_run_id"]):
        name = row["name"]
        relative = paths[name] if name in paths else paths["students/" + name]
        tr, condition, model, _, seed = relative.split("/")
        key = (tr, condition, model, int(seed))
        if key in grid:
            raise ValueError(f"Duplicate training task {relative}")
        grid[key] = (name, relative)
    return grid


# Cell identities and the training grid


def validation_protocol():
    """Fixed draw IDs. SNNLab derives two streams for each validation batch."""
    return dict(
        schema="exp022.validation/v2",
        count=len(VALIDATION_DRAW_SEEDS),
        draw_seeds=list(VALIDATION_DRAW_SEEDS),
        encoder="rate_poisson",
        rng_policy="batch_v1",
        root_seed=0,
        epoch=0,
        aggregation_unit="validation_sample_then_encoder_draw",
        checkpoint_selection="minimum_mean_cross_entropy; tie maximum_mean_accuracy; tie earliest_epoch",
    )


def paired_name(run_id, model, target, seed):
    """TR-01 and the unpenalised TR-02 condition have distinct parents."""
    if run_id == "TR-01" and target is None:
        return f"{model}__canonical__seed{seed}"
    if run_id == "TR-02" and target in TR02_TARGETS:
        return cell_name(model, target, seed)
    raise ValueError(f"Unknown student condition for {run_id}: {target}")


def _seed_directory(folder, condition, model, seed):
    return f"{folder}/{condition}/{model}/seeds/{seed}"


def tr02_directory(model, target, seed):
    label = "no-penalty" if target is None else f"{target:g}hz"
    return _seed_directory("tr02", label, model, seed)


def student_conditions(*, include_tr01=False):
    conditions = {
        cell_name("coba_artificial", target, seed): (target, seed)
        for target in TR02_TARGETS
        for seed in TRAINING_SEEDS
    }
    if include_tr01:
        for seed in TRAINING_SEEDS:
            conditions[paired_name("TR-01", "coba_artificial", None, seed)] = (
                None,
                seed,
            )
    return conditions


def _base_directory(cell):
    """Derive a readable condition from the same settings used for training."""
    name = cell["name"]
    folder = TRAINING_FOLDERS.get(cell["training_run_id"])
    settings = cell["settings"]
    seed = settings["seed"]
    if type(seed) is not int or seed not in TRAINING_SEEDS:
        raise ValueError(f"Invalid exp022 training seed: {seed}")

    # COBA and PING share an executor. The scientific ID distinguishes the models.
    model = "coba" if name.startswith("coba__") else "ping"
    if folder == "tr01":
        condition = "full-mnist"
        stem = f"{model}__canonical"
    elif folder == "tr02":
        target = settings["fr_reg_upper_target_hz"] or None
        if target not in TR02_TARGETS or name != cell_name(model, target, seed):
            raise ValueError(f"Invalid TR-02 parent: {name}")
        return tr02_directory(model, target, seed)
    elif folder == "tr03":
        value = f"{settings['tau_gaba_ms']:g}"
        condition = f"tau-gaba-{value}ms"
        stem = "ping__tg" + value.replace(".", "p")
    elif folder == "tr04":
        value = f"{settings['dt']:g}"
        condition = f"dt-{value}ms"
        stem = "ping__dt" + value.replace(".", "p")
    elif folder == "tr05":
        stem = name.removesuffix(f"__seed{seed}")
        if stem not in (
            "frozen_ping",
            "trainable_ping_init",
            "trainable_zero_init",
            "trainable_small_init",
        ):
            raise ValueError(f"Invalid TR-05 condition: {name}")
        condition = stem.replace("_", "-")
    elif folder == "tr06":
        condition = "variable-rate"
        stem = "ping__variable_rate"
    elif folder == "tr07":
        value = f"{settings['w_in'][0]:g}"
        condition = f"w-in-{value}"
        stem = "ping__low_w_in__win" + value.replace(".", "p")
    else:
        raise ValueError(f"Unknown training run for {name}")
    if name != f"{stem}__seed{seed}":
        raise ValueError(f"Training cell and settings disagree: {name}")
    return _seed_directory(folder, condition, model, seed)


def training_paths(definition):
    """Only v9 and v10 include a separate inference recording per condition."""
    schema = definition.get("schema")
    if schema not in {"exp022.recipe/v9", "exp022.recipe/v10", *PROBE_FREE_SCHEMAS}:
        raise ValueError("Unsupported exp022 training bank schema")
    paths = {}
    seeds = {}
    for cell in definition["cells"]:
        name = cell["name"]
        if name in paths:
            raise ValueError(f"Duplicate exp022 training cell: {name}")
        seed = cell["settings"]["seed"]
        paths[name] = _base_directory(cell)
        seeds.setdefault(Path(paths[name]).parent, set()).add(seed)
        if seed == 42 and schema not in PROBE_FREE_SCHEMAS:
            paths[f"snapshots/{name}"] = f"{paths[name]}/probe"
    if len(seeds) != 34 or any(s != set(TRAINING_SEEDS) for s in seeds.values()):
        raise ValueError("Incomplete exp022 condition and seed grid")
    expected = student_conditions(include_tr01=schema != "exp022.recipe/v9")
    students = definition["students"]
    registered = {c["name"]: (c["rate_target_hz"], c["seed"]) for c in students}
    if len(students) != len(expected) or registered != expected:
        raise ValueError("Incomplete TR-02 target and seed grid or TR-01 student set")
    for cell in students:
        name = cell["name"]
        target, seed = expected[name]
        run_id = cell["training_run_id"]
        if name != paired_name(run_id, "coba_artificial", target, seed) or any(
            paired_name(run_id, kind, target, seed) not in paths
            for kind in ("ping", "coba")
        ):
            raise ValueError(f"Missing or mismatched parent for {name}")
        paths[f"students/{name}"] = (
            _seed_directory("tr01", "full-mnist", "artificial-i", seed)
            if run_id == "TR-01"
            else tr02_directory("artificial-i", target, seed)
        )
    return paths


def rate_target_display(target_hz: float | None) -> str:
    return "off" if target_hz is None else f"{target_hz:g} Hz"


def seeds_for(target_hz: float | None) -> list[int]:
    """All activity targets use the same three seeds."""
    return list(TRAINING_SEEDS)


def cell_name(model: str, target_hz: float | None, seed: int) -> str:
    """Activity-frontier cell name, including its rate target and seed."""
    label = "off" if target_hz is None else f"rt{_label(target_hz)}hz"
    return f"{model}__{label}__seed{seed}"


def _label(x: float) -> str:
    return f"{x:g}".replace(".", "p")


def _low_w_in_stem(w_in: float) -> str:
    return f"ping__low_w_in__win{_label(w_in)}"


def low_w_in_cell_name(w_in: float, seed: int) -> str:
    return f"{_low_w_in_stem(w_in)}__seed{seed}"


def _split_sizes(pool_size):
    validation = math.ceil(pool_size * VALIDATION_FRACTION)
    return pool_size - validation, validation


def mnist_indices(labels, pool_size):
    """Use one stratified, ordered split for parents and both student cohorts."""
    import numpy as np
    from sklearn.model_selection import train_test_split

    ids = np.arange(len(labels))
    if pool_size < len(ids):
        ids = np.random.RandomState(SPLIT_SEED).choice(
            len(ids), pool_size, replace=False
        )
    return train_test_split(
        ids,
        test_size=max(_split_sizes(len(ids))[1], len(np.unique(labels[ids]))),
        random_state=SPLIT_SEED,
        stratify=labels[ids],
    )


def cell_samples_epochs(spec: dict) -> tuple[int, int]:
    """TR-01 uses full MNIST. Students follow their matched parents' split."""
    if spec.get("model") == "coba_artificial":
        return spec["max_samples"], spec["epochs"]
    return spec.get("max_samples") or SUBSET_MAX_SAMPLES, EPOCHS_STANDARD


def _base_cells():
    """Expand each condition into seeded models in TR order."""

    def seeded(
        run_id,
        family,
        tag,
        *,
        model="ping",
        stem=None,
        dt_ms=DT_MS,
        tau_gaba=TAU_GABA_GAMMA,
        **settings,
    ):
        for seed in TRAINING_SEEDS:
            name = (
                paired_name(run_id, model, settings.get("rate_target_hz"), seed)
                if stem is None
                else f"{stem}__seed{seed}"
            )
            yield dict(
                name=name,
                model=model,
                family=family,
                tag=tag,
                seed=seed,
                training_run_id=run_id,
                dt_ms=dt_ms,
                tau_gaba=tau_gaba,
                **copy.deepcopy(settings),
            )

    for model in MODELS:
        yield from seeded(
            "TR-01",
            "canonical",
            "off · all MNIST",
            model=model,
            max_samples=CANONICAL_MAX_SAMPLES,
        )
    for model in MODELS:
        for target in TR02_TARGETS:
            yield from seeded(
                "TR-02",
                "activity_frontier",
                rate_target_display(target),
                model=model,
                rate_target_hz=target,
            )

    for tau in TAU_GABA_SWEEP:
        yield from seeded(
            "TR-03",
            "tau_gaba",
            f"τ={tau:g}",
            stem=f"ping__tg{_label(tau)}",
            tau_gaba=tau,
        )
    for dt in DT_SWEEP_MS:
        yield from seeded(
            "TR-04",
            "dt",
            f"dt={dt:g}",
            stem=f"ping__dt{_label(dt)}",
            dt_ms=dt,
        )
    for condition, (strength, train_ei, train_ie) in INIT_CONDITIONS.items():
        yield from seeded(
            "TR-05",
            "init",
            condition,
            model="ping_init",
            stem=condition,
            ei_strength=strength,
            trainable_w_ei=train_ei,
            trainable_w_ie=train_ie,
        )
    yield from seeded(
        "TR-06",
        "variable_rate",
        "categorical 0.5–25 Hz · output spike count",
        stem="ping__variable_rate",
        max_samples=SUBSET_MAX_SAMPLES,
        readout="spike-count",
        input_rates_hz=list(VARIABLE_RATE_TRAINING_RATES_HZ),
        rate_sampling="uniform categorical per presentation",
        readout_w_init_mean=float(TR06_READOUT_W_INIT_MEAN),
        readout_w_init_std=float(TR06_READOUT_W_INIT_STD),
    )
    for w_in in LOW_W_IN_VALUES:
        yield from seeded(
            "TR-07",
            "low_w_in",
            f"W_in={w_in:g}",
            stem=_low_w_in_stem(w_in),
            w_in=w_in,
            rate_target_hz=1.0,
        )


def _student(parent):
    """One adaptation for each COBA parent, paired with PING at the same seed."""
    run_id = parent["training_run_id"]
    target = parent.get("rate_target_hz")
    seed = parent["seed"]
    return dict(
        name=paired_name(run_id, "coba_artificial", target, seed),
        model="coba_artificial",
        family=STUDENT_FAMILIES[run_id],
        training_run_id=run_id,
        tag=parent["tag"],
        seed=seed,
        rate_target_hz=target,
        dt_ms=parent["dt_ms"],
        tau_gaba=parent["tau_gaba"],
        epochs=STUDENT_EPOCHS,
        max_samples=cell_samples_epochs(parent)[0],
        protocol="fine_tuning",
        refractory_timing=REFRACTORY_TIMING,
    )


def _bank_cells():
    # Preserve Slurm indices 99–101 for TR-06, which follows TR-07 in the bank.
    cells = sorted(_base_cells(), key=lambda c: c["training_run_id"] == "TR-06")
    students = [_student(cell) for cell in cells if cell["model"] == "coba"]
    return cells, students


# Resolved base training settings


def refractory_configuration() -> dict:
    return {
        "refractory_e_ms": REFRACTORY_E_MS,
        "refractory_i_ms": REFRACTORY_I_MS,
        "refractory_policy": REFRACTORY_POLICY,
    }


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
        "input_rates": copy.deepcopy(cell.get("input_rates_hz")),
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
        "dales_law": DALES_LAW,
        "signed_readout": False,
        "readout_bias": False,
        "adaptive_threshold": False,
        "train_leak": False,
        "state_clamp": False,
        "v_grad_dampen": VOLTAGE_GRAD_DAMPEN,
        "surrogate_slope": SURROGATE_SLOPE,
        "lr": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP_NORM,
        "fr_reg_upper_strength": 0.0 if target is None else FR_STRENGTH_UPPER,
        "fr_reg_upper_target_hz": target or 0.0,
        **refractory_configuration(),
    }


# Working bank resource tiers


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
    cells, _ = _bank_cells()
    return [cell for cell in cells if tier == "all" or cell_resource_tier(cell) == tier]


# TR-01 and TR-02 fine-tune COBA from matched epoch-50 checkpoints.


def artificial_sweep_configurations(*, seed=None, **overrides):
    """Return all matched TR-02 pairs or restrict the sweep to one parent seed."""
    if seed is not None and (type(seed) is not int or seed not in TRAINING_SEEDS):
        raise ValueError("Source seed must be 42, 43 or 44")
    return [
        artificial_configuration(
            seed=row["seed"], rate_target_hz=row["rate_target_hz"], **overrides
        )
        for row in configuration()["students"]
        if row["training_run_id"] == "TR-02" and (seed is None or row["seed"] == seed)
    ]


def artificial_resolve_condition(cfg, overrides):
    if type(cfg["seed"]) is not int or cfg["seed"] not in TRAINING_SEEDS:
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


def student_split(run_id):
    if run_id == "TR-01":
        return _split_sizes(CANONICAL_MAX_SAMPLES)
    if run_id == "TR-02":
        return _split_sizes(SUBSET_MAX_SAMPLES)
    raise ValueError("Artificial inhibition is the final part of TR-02 or TR-01")


def artificial_configuration(*, training_run_id="TR-02", **overrides):
    train_images, validation_images = student_split(training_run_id)
    cfg = dict(
        training_family=STUDENT_FAMILIES[training_run_id],
        training_run_id=training_run_id,
        source_run=None,
        coba_cell=None,
        ping_cell=None,
        seed=TRAINING_SEEDS[0],
        execution_backend="snnlab.sim.train",
        train_images=train_images,
        validation_images=validation_images,
        microbatch_size=None,
        sensory_seed=171001,
        encoding_method="torch_device_v1",
        shuffle_seed=171003,
        training_seed=171004,
        validation_seed=171005,
        epochs=STUDENT_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_draws=len(VALIDATION_DRAW_SEEDS),
        dt_ms=DT_MS,
        duration_ms=T_MS,
        inhibition_method=ARTIFICIAL_POISSON_METHOD,
        inhibition_prehistory_ms=60.0,
        input_rate_hz=INPUT_RATE_HZ,
        tau_gaba_ms=TAU_GABA_GAMMA,
        tau_ampa_ms=TAU_AMPA_MS,
        n_input=N_INPUT,
        n_e=N_EXCITATORY,
        n_i=N_INHIBITORY,
        n_output=N_OUTPUT,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP_NORM,
        surrogate_slope=SURROGATE_SLOPE,
        voltage_grad_dampen=VOLTAGE_GRAD_DAMPEN,
        rate_penalty=0.0,
        rate_target_hz=None,
        device="cpu",
        threads=8,
        compile_mode="auto",
        precision="highest",
        calibration_batch_size=1,
        calibration_inflight_batches=2,
        checkpoint_role=RESULT_CHECKPOINT_ROLE,
        refractory_timing=REFRACTORY_TIMING,
        inhibition="Independent Poisson counts per timestep and private E channel; per-image rates and constant amplitudes analytically fitted to frozen PING conductance mean and variance using the exact discrete exponential filter; fitted parameters frozen, fresh training draws and three fixed validation draws; 60-ms inhibition-only prehistory; fresh neurons at t=0; one-step delay; finite-trial moments fluctuate",
        primary_comparison="final_epoch versus epoch_zero; paired validation inputs",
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
    cfg["evaluation_schedule"] = STUDENT_EVALUATION_SCHEDULE
    artificial_resolve_condition(cfg, overrides)
    for key in (
        "train_images",
        "validation_images",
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
        or cfg["epochs"] != STUDENT_EPOCHS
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
        not math.isfinite(history)
        or history < 0
        or (not math.isclose(history, round(history), abs_tol=1e-09))
    ):
        raise ValueError(
            "Inhibitory prehistory must be a nonnegative integer number of timesteps"
        )
    require_poisson(cfg)
    if history > round(cfg["duration_ms"] / cfg["dt_ms"]):
        raise ValueError("Inhibitory prehistory exceeds its preceding timing window")
    cfg["inhibition_prehistory_steps"] = round(history)
    cfg["steps"] = round(cfg["duration_ms"] / cfg["dt_ms"])
    return cfg


def require_poisson(cfg):
    """Only the moment-matched Poisson generator is supported."""
    if cfg.get("inhibition_method") != ARTIFICIAL_POISSON_METHOD:
        raise ValueError("Unsupported inhibition method")


def artificial_resolve_execution(cfg):
    if cfg["encoding_method"] != "torch_device_v1":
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


# SNNLab network definitions for base models, teachers and students


def _hidden_neuron(label, damping):
    capacitance = BIOPHYSICS[f"capacitance_{label}_nf"]
    leak = BIOPHYSICS[f"leak_{label}_us"]
    return lang.COBA_LIF(
        tau_mem=capacitance / leak * lang.ms,
        capacitance_nf=capacitance,
        leak_us=leak,
        resting_mv=BIOPHYSICS["resting_mv"],
        threshold_mv=BIOPHYSICS["threshold_mv"],
        reset_mv=BIOPHYSICS["reset_mv"],
        initial_voltage_mv=BIOPHYSICS["resting_mv"],
        refractory=refractory_configuration()[f"refractory_{label}_ms"] * lang.ms,
        voltage_grad_dampen=damping,
    )


def author_network(training):
    """Compile this experiment's E/I classifier."""
    biophysics = BIOPHYSICS
    dt = training["dt"]
    net = lang.Network(SLUG, dt=dt * lang.ms)
    drive = net.input(
        "drive",
        shape=("time", "batch", training["n_in"]),
        signal_type="spikes",
        unit="spike",
    )
    neurons = {
        label: _hidden_neuron(label, training["v_grad_dampen"]) for label in ("e", "i")
    }
    # Reciprocal E/I loop with excitatory drive to E only.
    ping_ampa = lang.AMPA(tau=training["tau_ampa_ms"] * lang.ms)
    ping_gaba = lang.GABA(tau=training["tau_gaba_ms"] * lang.ms)
    ping_recurrent_delay = dt * lang.ms
    ping_e = net.population("E", size=training["n_hidden"], neuron=neurons["e"])
    ping_i = net.population("I", size=training["n_inh"], neuron=neurons["i"])
    net.connect(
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
    net.connect(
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
    net.connect(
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
        ping_e.spikes,
        output.excitatory,
        name="readout_projection",
        synapse=lang.LeakyIntegrator(tau=biophysics["readout_tau_ms"] * lang.ms),
        weight=lang.LowerClampedNormal(
            training["readout_w_init_mean"], training["readout_w_init_std"]
        ),
        constraint=lang.NonNegative(),
        initialization_scaling="direct",
    )
    mean_voltage = training.get("readout_mode", "mem-mean") == "mem-mean"
    scores = lang.reduce(
        output.pre_reset_voltage if mean_voltage else output.spikes,
        operation="mean" if mean_voltage else "sum",
        over="time",
        name="readout_reduction",
    )
    net.output("class_scores", scores)
    for label, pop in (("e", ping_e), ("i", ping_i)):
        net.output(
            f"spk_{label}_count",
            lang.reduce(
                pop.spikes, operation="sum", over="time", name=f"{label}_counts"
            ),
        )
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
                signals=(ping_e.spikes,),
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
        refractory_timing=REFRACTORY_TIMING,
    )


def artificial_author_network(cfg, *, teacher=False):
    net = lang.Network(
        "PING_teacher" if teacher else "COBA_adaptation",
        dt=cfg["dt_ms"] * lang.ms,
    )
    drive = net.input(
        "drive",
        shape=("time", "batch", cfg["n_input"]),
        signal_type="spikes",
        unit="spike",
    )
    pops = {
        label: net.population(
            label,
            size=cfg[f"n_{label.lower()}"],
            neuron=_hidden_neuron(label.lower(), cfg["voltage_grad_dampen"]),
        )
        for label in ("E", "I")
    }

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
            synapse=(lang.GABA if inhibitory else lang.AMPA)(tau=tau * lang.ms),
            weight=lang.Constant(1.0 if private else 0.0),
            connectivity=lang.OneToOne() if private else None,
            initialization_scaling="direct",
            constraint=lang.NonNegative(),
            delay=delay * lang.ms,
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
            lang.reduce(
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
        projection(
            private,
            pops["E"].inhibitory,
            "artificial_to_E",
            cfg["tau_gaba_ms"],
            True,
            delay=cfg["dt_ms"],
            private=True,
        )
    out = net.population(
        "readout",
        size=cfg["n_output"],
        spiking=True,
        neuron=lang.LeakyIntegrator(
            tau=BIOPHYSICS["readout_tau_ms"] * lang.ms,
            soft_reset_threshold=BIOPHYSICS["readout_threshold"],
            initial_voltage=0.0,
            surrogate_slope=cfg["surrogate_slope"],
        ),
    )
    net.connect(
        pops["E"].spikes,
        out.excitatory,
        name="readout_projection",
        synapse=lang.LeakyIntegrator(tau=BIOPHYSICS["readout_tau_ms"] * lang.ms),
        weight=lang.Constant(0.0),
        initialization_scaling="direct",
        constraint=lang.NonNegative(),
    )
    scores = lang.reduce(
        out.pre_reset_voltage, operation="mean", over="time", name="mean_scores"
    )
    net.output("scores", scores)
    net.output(
        "e_count",
        lang.reduce(pops["E"].spikes, operation="sum", over="time", name="E_counts"),
    )
    training = (
        None
        if teacher
        else lang.TrainSpec(
            objectives=(lang.CrossEntropy(prediction=scores, target="digit"),),
            regularizers=(
                lang.SpikeBudgetPenalty(
                    signals=(pops["E"].spikes,),
                    ceiling_hz=cfg["rate_target_hz"],
                    strength=cfg["rate_penalty"],
                ),
            )
            if cfg["rate_penalty"]
            else (),
            parameter_groups=(
                lang.ParameterGroup(
                    list(ARTIFICIAL_TRAINABLE), name="learned", lr=cfg["lr"]
                ),
                lang.ParameterGroup(
                    ["E_to_I.weight", "I_to_E.weight", "artificial_to_E.weight"],
                    name="frozen",
                    lr=0.0,
                    frozen=True,
                ),
            ),
            optimizer=lang.AdamW(lr=cfg["lr"], weight_decay=cfg["weight_decay"]),
            gradient_clip=cfg["grad_clip"],
            surrogate=lang.FastSigmoid(slope=cfg["surrogate_slope"]),
            epochs=cfg["epochs"],
            presentation_duration=cfg["duration_ms"] * lang.ms,
        )
    )
    return lang.compile(
        net, training=training, target=None, refractory_timing=cfg["refractory_timing"]
    )


# Training metadata in bank order and in TR order.
CANONICAL_CELLS, STUDENT_CELLS = _bank_cells()
VARIABLE_RATE_CELLS = [c for c in CANONICAL_CELLS if c["family"] == "variable_rate"]
TR01_ARTIFICIAL_CELLS = [c for c in STUDENT_CELLS if c["training_run_id"] == "TR-01"]
ARTIFICIAL_CELLS = [c for c in STUDENT_CELLS if c["training_run_id"] == "TR-02"]
TRAINING_CELLS = sorted(
    CANONICAL_CELLS + STUDENT_CELLS, key=lambda c: c["training_run_id"]
)
TRAINING_RUN_IDS = {c["family"]: c["training_run_id"] for c in TRAINING_CELLS}


def training_run_cells(training_run_id: str) -> tuple[dict, ...]:
    """Return the production cells in training order, including fine-tuning."""
    if training_run_id not in TRAINING_RUNS:
        raise ValueError(f"unknown exp022 training-run ID {training_run_id!r}")
    cells, students = _bank_cells()
    return tuple(
        cell for cell in cells + students if cell["training_run_id"] == training_run_id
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
