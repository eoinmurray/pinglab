"""Frozen streaming-inference recipe; no execution or storage on import.

configuration() resolves fresh scientific settings before execution. Network
authoring and analysis definitions do not load data or launch a stage on import.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

from experiments.exp082.code.custom.source_exp022_custom_checkpoints import (
    checkpoint_policy,
)
from snnlab.lang import refractory_metadata

FR_STRENGTH_UPPER = 0.041
CELLS = [
    {
        "name": "ping__variable_rate__seed42",
        "model": "ping",
        "family": "variable_rate",
        "tag": "categorical 0.5–25 Hz · output spike count",
        "seed": 42,
        "dt_ms": 0.1,
        "tau_gaba": 6.0,
        "max_samples": 7000,
        "readout": "spike-count",
        "input_rates_hz": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 25.0],
        "rate_sampling": "uniform categorical per presentation",
        "consumer": "exp082",
        "readout_w_init_mean": 0.05,
        "readout_w_init_std": 0.04,
        "status": "ready_to_train",
        "training_run_id": "TR-06",
    },
    {
        "name": "ping__variable_rate__seed43",
        "model": "ping",
        "family": "variable_rate",
        "tag": "categorical 0.5–25 Hz · output spike count",
        "seed": 43,
        "dt_ms": 0.1,
        "tau_gaba": 6.0,
        "max_samples": 7000,
        "readout": "spike-count",
        "input_rates_hz": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 25.0],
        "rate_sampling": "uniform categorical per presentation",
        "consumer": "exp082",
        "readout_w_init_mean": 0.05,
        "readout_w_init_std": 0.04,
        "status": "ready_to_train",
        "training_run_id": "TR-06",
    },
    {
        "name": "ping__variable_rate__seed44",
        "model": "ping",
        "family": "variable_rate",
        "tag": "categorical 0.5–25 Hz · output spike count",
        "seed": 44,
        "dt_ms": 0.1,
        "tau_gaba": 6.0,
        "max_samples": 7000,
        "readout": "spike-count",
        "input_rates_hz": [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 25.0],
        "rate_sampling": "uniform categorical per presentation",
        "consumer": "exp082",
        "readout_w_init_mean": 0.05,
        "readout_w_init_std": 0.04,
        "status": "ready_to_train",
        "training_run_id": "TR-06",
    },
]


def training_run_cells(training_run_id):
    cells = [
        deepcopy(cell) for cell in CELLS if cell["training_run_id"] == training_run_id
    ]
    if not cells:
        raise ValueError(f"unsupported training family: {training_run_id}")
    return tuple(cells)


def training_run_values(training_run_id, field):
    values = []
    for cell in training_run_cells(training_run_id):
        value = cell[field]
        if value not in values:
            values.append(value)
    return tuple(values)


def training_run_cell(training_run_id, **identity):
    cells = [
        cell
        for cell in training_run_cells(training_run_id)
        if all(cell.get(key) == value for key, value in identity.items())
    ]
    if len(cells) != 1:
        raise ValueError(f"expected one {training_run_id} cell matching {identity}")
    return cells[0]


SLUG = "exp082"
REFRACTORY_E_MS = 1.2
REFRACTORY_I_MS = 0.6
REFRACTORY_POLICY = "exact"
SHARDS = 6
ANALYSIS_PURPOSE = "deployment_performance"
CHECKPOINT_POLICY = checkpoint_policy(ANALYSIS_PURPOSE)
CHECKPOINT_ROLE = CHECKPOINT_POLICY["role"]
SEEDS = tuple(training_run_values("TR-06", "seed"))
TRAINING_RATES_HZ = tuple(training_run_values("TR-06", "input_rates_hz")[0])
PSYCHOMETRIC_RATES_HZ = TRAINING_RATES_HZ
DURATIONS_MS = (25.0, 50.0, 100.0, 200.0)
MATCHED_DURATION_MS, MATCHED_RATE_HZ = 200.0, 5.0
N_CLASSES, N_INPUT = 10, 784
DT_MS = 0.1
STREAMS_PER_CELL, DIGITS_PER_STREAM, STREAM_BATCH_SIZE = 40, 5, 5
EVALUATION_PROFILE = "production"
IMAGE_SAMPLING_SEED = 82_000
ENCODING_SEED_BASE = 830_000
IMAGE_STREAM_POLICY = "shared-across-training-seeds-durations-rates/v1"
ENCODING_SEED_POLICY = "cantor-paired-training-duration-rate-stream-indices/v1"
VARIABLE_STREAM = ((200.0, 0.5), (50.0, 25.0), (100.0, 2.0), (25.0, 10.0), (200.0, 5.0))
# Both duration and rate vary within each candidate. The protocol and candidate
# order are fixed before inference; retain the first 5/5 and first 3/5 streams.
SHOWCASE_CONDITIONS = (
    (100.0, 5.0),
    (200.0, 7.5),
    (50.0, 25.0),
    (100.0, 15.0),
    (200.0, 10.0),
)
FIXED_DURATION_SHOWCASE_CONDITIONS = tuple(
    (200.0, rate) for rate in (5.0, 7.5, 10.0, 15.0, 25.0)
)
SHOWCASE_DIGIT_SEED_BASE = 820_000
SHOWCASE_ENCODING_SEED_BASE = 830_000
SHOWCASE_CANDIDATE_LIMIT = 100
SHOWCASE_TARGETS = {"hero": 5, "alternative": 3}
SINGLE_TRIAL_TRANSITION_WINDOW_MS = (91.5, 94.5)
CLASS_PROBABILITY_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
FIGURES = (
    "hero_stream.svg",
    "alternative_stream.svg",
    "single_trial.svg",
    "single_trial_transition.svg",
    "matched_stream.svg",
    "variable_stream.svg",
    "psychometric_200ms.svg",
    "duration_rate_summary.svg",
    "continuous_stream_compound.svg",
    "continuous_stream_compound.pdf",
)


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


def training_cell_name(seed):
    return training_run_cell("TR-06", seed=seed)["name"]


def training_dir(seed):
    """Name-only compatibility for registry callers, never an operational input."""
    return Path(training_cell_name(seed))


def configuration(*, smoke=False, streams=None, digits=None, batch=None, version=3):
    if type(smoke) is not bool:
        raise ValueError("smoke must be boolean")
    if version not in (1, 2, 3):
        raise ValueError("unsupported exp082 recipe version")
    pilot = any(v is not None for v in (streams, digits))
    cfg: dict[str, Any] = dict(
        schema=f"exp082.recipe/v{version}",
        **(refractory_configuration() if version >= 2 else dict()),
        profile="smoke" if smoke else "pilot" if pilot else "production",
        checkpoint_policy=CHECKPOINT_POLICY,
        seeds=list(SEEDS),
        training_rates_hz=list(TRAINING_RATES_HZ),
        psychometric_rates_hz=[0.5, 5.0, 25.0] if smoke else list(TRAINING_RATES_HZ),
        durations_ms=[50.0, 200.0] if smoke else list(DURATIONS_MS),
        matched_duration_ms=MATCHED_DURATION_MS,
        matched_rate_hz=MATCHED_RATE_HZ,
        streams_per_cell=streams if streams is not None else 1 if smoke else 40,
        digits_per_stream=digits if digits is not None else 3 if smoke else 5,
        stream_batch_size=batch if batch is not None else 1 if smoke else 5,
        dt_ms=DT_MS,
        **(
            dict(
                image_stream_policy=IMAGE_STREAM_POLICY,
                image_sampling_seed=IMAGE_SAMPLING_SEED,
                encoding_seed_policy=ENCODING_SEED_POLICY,
                encoding_seed_base=ENCODING_SEED_BASE,
            )
            if version >= 3
            else dict()
        ),
    )
    for k in ("streams_per_cell", "digits_per_stream", "stream_batch_size"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    cfg["digits_per_seed_cell"] = cfg["streams_per_cell"] * cfg["digits_per_stream"]
    return deepcopy(cfg)


def environment_configuration():
    import os

    def value(name):
        raw = os.environ.get("PINGLAB_EXP082_" + name)
        return int(raw) if raw is not None else None

    return configuration(
        smoke=os.environ.get("PINGLAB_SMOKE") == "1",
        streams=value("STREAMS_PER_CELL"),
        digits=value("DIGITS_PER_STREAM"),
        batch=value("STREAM_BATCH_SIZE"),
    )


def validate_configuration(cfg):
    if not isinstance(cfg, dict) or cfg.get("profile") not in (
        "smoke",
        "pilot",
        "production",
    ):
        raise ValueError("invalid exp082 recipe profile")
    if cfg.get("schema") not in (
        "exp082.recipe/v1",
        "exp082.recipe/v2",
        "exp082.recipe/v3",
    ):
        raise ValueError("invalid exp082 recipe schema")
    expected = configuration(
        version=int(cfg["schema"].rsplit("v", 1)[1]),
        smoke=cfg["profile"] == "smoke",
        streams=cfg["streams_per_cell"] if cfg["profile"] != "production" else None,
        digits=cfg["digits_per_stream"] if cfg["profile"] != "production" else None,
        batch=cfg["stream_batch_size"],
    )
    if cfg != expected:
        raise ValueError("exp082 recipe differs from frozen contract")
    return cfg


def _number_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _number_from_tag(value: str) -> float:
    return float(value.replace("p", "."))


def condition_job_id(seed: int, duration_ms: float, rate_hz: float) -> str:
    return f"seed{seed}__d{_number_tag(duration_ms)}__r{_number_tag(rate_hz)}"


def parse_condition_job_id(job_id: str) -> tuple[int, float, float]:
    parts = job_id.split("__")
    if (
        len(parts) != 3
        or not parts[0].startswith("seed")
        or not parts[1].startswith("d")
        or not parts[2].startswith("r")
    ):
        raise ValueError(f"invalid exp082 condition job: {job_id}")
    return (
        int(parts[0].removeprefix("seed")),
        _number_from_tag(parts[1].removeprefix("d")),
        _number_from_tag(parts[2].removeprefix("r")),
    )


def _cantor_pair(left: int, right: int) -> int:
    total = left + right
    return total * (total + 1) // 2 + right


def encoding_seed(job: dict[str, Any], stream_index: int) -> int:
    """Injectively map one condition and stream to its encoding RNG seed."""
    if type(stream_index) is not int or stream_index < 0:
        raise ValueError("stream index must be a non-negative integer")
    try:
        indices = (
            SEEDS.index(job["seed"]),
            DURATIONS_MS.index(job["duration_ms"]),
            PSYCHOMETRIC_RATES_HZ.index(job["rate_hz"]),
            stream_index,
        )
    except (KeyError, ValueError) as exc:
        raise ValueError("encoding seed requires a frozen exp082 condition") from exc
    value = indices[0]
    for index in indices[1:]:
        value = _cantor_pair(value, index)
    return ENCODING_SEED_BASE + value


def jobs(cfg):
    return [
        {
            "id": condition_job_id(s, d, r),
            "path": "jobs/" + condition_job_id(s, d, r),
            "seed": s,
            "duration_ms": d,
            "rate_hz": r,
            "cell_name": training_cell_name(s),
        }
        for d in cfg["durations_ms"]
        for r in cfg["psychometric_rates_hz"]
        for s in cfg["seeds"]
    ]


def infer_jobs():
    return [j["id"] for j in jobs(environment_configuration())]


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
        weight=lang.Constant(0),
        constraint=lang.NonNegative(),
        initialization_scaling="direct",
    )
    ping_e_to_i = net.connect(
        ping_e.spikes,
        ping_i.excitatory,
        name="E_to_I",
        synapse=ping_ampa,
        weight=lang.Constant(0),
        constraint=lang.NonNegative(),
        connection="recurrent",
        delay=ping_recurrent_delay,
        initialization_scaling="direct",
    )
    ping_i_to_e = net.connect(
        ping_i.spikes,
        ping_e.inhibitory,
        name="I_to_E",
        synapse=ping_gaba,
        weight=lang.Constant(0),
        constraint=lang.NonNegative(),
        connection="recurrent",
        delay=ping_recurrent_delay,
        initialization_scaling="direct",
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
        weight=lang.Constant(0),
        constraint=lang.NonNegative(),
        initialization_scaling="direct",
    )
    net.output(
        "class_scores",
        lang.reduce(
            output.pre_reset_voltage
            if training.get("readout_mode", "mem-mean") == "mem-mean"
            else output.spikes,
            operation="mean"
            if training.get("readout_mode", "mem-mean") == "mem-mean"
            else "sum",
            over="time",
            name="readout_reduction",
        ),
    )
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
    return lang.compile(
        net,
        target="tools/snnsim",
        refractory_timing="legacy_coba",
    )
