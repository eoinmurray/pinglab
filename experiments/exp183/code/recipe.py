"""Trained TR-02 networks for the input-sharing experiment. Times in ms, weights in µS."""

from dataclasses import dataclass

import numpy as np
from snnlab import lang as snn

DT_MS = 0.1
BASE_K_US = 0.12
DIGIT_I_REFRACTORY_MS = 2.0
TR02_I_REFRACTORY_MS = 0.6
COUPLING_ONSET_MS = 500.0


@dataclass(frozen=True)
class Circuit:
    E: snn.Population
    I: snn.Population


def cross_ids(sender):
    # Keep run010's forward IDs and use distinct IDs for the return paths.
    prefix = {"A": "PING_A_Feedback_pair", "B": "return_B_to_A"}[sender]
    return tuple(f"{prefix}_{pop}_K_E{pop}" for pop in ("E", "I"))


def author_network(
    *, trained=True, sparse_cross=False, refractory_i_ms=DIGIT_I_REFRACTORY_MS
):
    """One shared graph, with each direction scaled independently."""
    if not trained or sparse_cross:
        raise ValueError("The slide trials use dense trained circuits")
    net = snn.Network("exp183_raster", dt=DT_MS * snn.ms)
    drives = {
        name: net.input(
            f"drive_{name}",
            shape=("time", "batch", 784),
            signal_type="spikes",
            unit="spike",
        )
        for name in ("A", "B")
    }
    circuits = {
        name: _digit_circuit(
            net, f"PING_{name}", drives[name], refractory_i_ms=refractory_i_ms
        )
        for name in ("A", "B")
    }
    for sender, receiver in (("A", "B"), ("B", "A")):
        for pop, pathway in zip(("E", "I"), cross_ids(sender), strict=True):
            net.connect(
                circuits[sender].E.spikes,
                getattr(circuits[receiver], pop).excitatory,
                name=pathway,
                synapse=snn.AMPA(tau=2 * snn.ms),
                weight=snn.LowerClampedNormal(
                    BASE_K_US,
                    0.0,
                    initial_zero_fraction=0.0,
                    zeroing="exact_k",
                ),
                constraint=snn.NonNegative(),
                connection="feedback",
                delay=2 * snn.ms,
                modulation=snn.StepGain(
                    at=COUPLING_ONSET_MS * snn.ms, before=0.0, after=1.0
                ),
            )
    for name in ("A", "B"):
        for pop in ("E", "I"):
            net.expose(getattr(circuits[name], pop).spikes, name=f"{name}_{pop}")
    return snn.compile(net, target=None, refractory_timing="legacy_coba")


def sweep_configuration(*, trained, examples_only):
    """Baseline used by the recorded batches before setting rates and coupling."""
    if not (trained and examples_only):
        raise ValueError("Only trained input-sharing batches are supported")
    cfg = dict(
        schema="exp183.tr02/v1",
        reciprocal=False,
        dt_ms=DT_MS,
        duration_ms=5800.0,
        coupling_us=0.0,
        onset_ms=COUPLING_ONSET_MS,
        network_seed=85,
        input_seeds=[8501, 8502],
        mean_input_hz=10.0,
        input_channels=784,
        input_projection_gain=1.0,
        base_coupling_us=BASE_K_US,
        performance=dict(compile_mode=None),
        parameter_source=TR02_PATH,
        projection_scales={key: 0.0 for sender in "AB" for key in cross_ids(sender)},
        checkpoint_sha256=TR02_SHA,
        refractory_i_ms=DIGIT_I_REFRACTORY_MS,
        digit=0,
        test_index=3,
        cross_connectivity="all_to_all",
        # Original placeholder, overwritten for each simulated coupling.
        cross_ei_to_ee_ratio=0.65 / 2.2,
    )
    return {"batches": {"forward_00": cfg}}


def make_inputs(cfg, pixels=1.0):
    """Match exp133's input uniform streams at the selected detuning."""
    steps = round(cfg["duration_ms"] / cfg["dt_ms"])
    return {
        name: (
            np.random.default_rng(seed).random(
                (steps, 1, cfg["input_channels"]), dtype=np.float32
            )
            < pixels * rate * cfg["dt_ms"] / 1000
        ).astype(np.uint8)
        for (name, rate), seed in zip(
            cfg["input_rates_hz"].items(), cfg["input_seeds"], strict=True
        )
    }


def phase_configuration(*, trained=True):
    """Use exp133's E-volley phase estimator and a centred wrap interval."""
    return dict(
        smoothing_ms=1.0,
        min_peak_distance_ms=4.0 if trained else 15.0,
        prominence_fraction=0.1,
        relative_phase="A minus B, in cycles",
        method="linear interpolation between E-rate peaks; no extrapolation",
        unwrapped_origin="first detected E peak in each circuit is cycle zero",
        wrapped_interval_cycles=[-0.5, 0.5],
    )


TR02_PATH = (
    "exp022/data/archive/consolidated/compute/ping__off__seed42/weights_final.pth"
)
TR02_SHA = "de553afe678c7a92ae04f98e1b903bc00ddfb3819ee421541f85411df94f3291"


def load_tr02_ping():
    """Return one frozen TR-02 PING classifier, penalty off, seed 42, epoch 50."""
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path

    import torch
    from snnlab.sim import GraphExecutor, plan_graph

    path = Path(__file__).resolve().parents[2] / TR02_PATH
    data = path.read_bytes()
    if sha256(data).hexdigest() != TR02_SHA:
        raise ValueError("Unexpected TR-02 checkpoint")
    state = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    bundle = _tr02_bundle()
    model = GraphExecutor(plan_graph(bundle.graph), seed=42, surrogate_slope=1.0)
    params = model.parameter_map()
    keys = {
        "input_to_E.weight": "W_ff.0",
        "readout_projection.weight": "W_ff.1",
        "E_to_I.weight": "W_ei.1",
        "I_to_E.weight": "W_ie.1",
    }
    if params.keys() != keys.keys():
        raise ValueError("Unexpected TR-02 projection set")
    with torch.no_grad():
        for name, key in keys.items():
            params[name].copy_(state[key])
    return model.requires_grad_(False).eval()


def _tr02_bundle():
    """Inference graph copied from exp022, including its original refractory timing."""
    from snnlab import lang

    dt = DT_MS
    net = lang.Network("exp022", dt=dt * lang.ms)
    drive = net.input(
        "drive",
        shape=("time", "batch", 784),
        signal_type="spikes",
        unit="spike",
    )
    circuit = _digit_circuit(net, "", drive)
    ping_e, ping_i = circuit.E, circuit.I
    output = net.population(
        "readout",
        size=10,
        spiking=True,
        neuron=lang.LeakyIntegrator(
            tau=2.0 * lang.ms,
            soft_reset_threshold=1.0,
            initial_voltage=0,
            surrogate_slope=1.0,
        ),
    )
    net.connect(
        ping_e.spikes,
        output.excitatory,
        name="readout_projection",
        synapse=lang.LeakyIntegrator(tau=2.0 * lang.ms),
        weight=lang.LowerClampedNormal(1.12060546875, 0.8349609375),
        constraint=lang.NonNegative(),
        initialization_scaling="direct",
    )
    scores = lang.reduce(
        output.pre_reset_voltage,
        operation="mean",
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
        net.expose(pop.spikes, name=f"spk_{label}")
    return lang.compile(net, target="tools/snnsim", refractory_timing="legacy_coba")


def _digit_circuit(net, name, drive, *, refractory_i_ms=TR02_I_REFRACTORY_MS):
    """TR-02 encoder and loop. The downstream classifier has no feedback."""
    from snnlab import lang

    biophysics = dict(
        capacitance_e_nf=1.0,
        capacitance_i_nf=0.5,
        leak_e_us=0.05,
        leak_i_us=0.1,
        resting_mv=-65.0,
        threshold_mv=-50.0,
        reset_mv=-65.0,
    )
    refractory = dict(refractory_e_ms=1.2, refractory_i_ms=refractory_i_ms)
    dt = DT_MS
    prefix = f"{name}_" if name else ""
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
            voltage_grad_dampen=1000.0,
        )
    # Reciprocal E/I loop with excitatory drive to E only.
    ping_ampa = lang.AMPA(tau=2.0 * lang.ms)
    ping_gaba = lang.GABA(tau=6.0 * lang.ms)
    ping_recurrent_delay = dt * lang.ms
    ping_e = net.population(f"{prefix}E", size=1024, neuron=neurons["e"])
    ping_i = net.population(f"{prefix}I", size=256, neuron=neurons["i"])
    net.connect(
        drive,
        ping_e.excitatory,
        name=f"{prefix}input_to_E",
        synapse=ping_ampa,
        weight=lang.LowerClampedNormal(
            0.9,
            0.9 * 0.1,
            initial_zero_fraction=0.95,
            zeroing="bernoulli",
        ),
        constraint=lang.NonNegative(),
        initialization_scaling="fan_in_normalized",
    )
    net.connect(
        ping_e.spikes,
        ping_i.excitatory,
        name=f"{prefix}E_to_I",
        synapse=ping_ampa,
        weight=lang.LowerClampedNormal(1.0, 0.1),
        constraint=lang.NonNegative(),
        connection="recurrent",
        delay=ping_recurrent_delay,
        initialization_scaling="fan_in_normalized",
    )
    net.connect(
        ping_i.spikes,
        ping_e.inhibitory,
        name=f"{prefix}I_to_E",
        synapse=ping_gaba,
        weight=lang.LowerClampedNormal(
            2.0,
            0.2,
        ),
        constraint=lang.NonNegative(),
        connection="recurrent",
        delay=ping_recurrent_delay,
        initialization_scaling="fan_in_normalized",
    )
    return Circuit(ping_e, ping_i)


def digit_model(bundle):
    import torch
    from snnlab.sim import GraphExecutor, plan_graph

    model = GraphExecutor(plan_graph(bundle.graph), seed=85, surrogate_slope=1.0)
    source = load_tr02_ping().parameter_map()
    with torch.no_grad():
        for c in "AB":
            for key in ("input_to_E.weight", "E_to_I.weight", "I_to_E.weight"):
                model.parameter_map()[f"PING_{c}_{key}"].copy_(source[key])
    return model
