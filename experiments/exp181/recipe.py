"""Native sender A and receiver B: exp179's A/C circuit, without competition."""

import copy

import numpy as np
from snnlab import lang

SLUG = "exp181"


def configuration(**overrides):
    """Conductances in µS, times in ms; no imposed periodic input or spike sharpening."""
    cfg = dict(
        experiment=SLUG,
        schema="exp181.recipe/v2",
        initialization_source="exp179-r20261203114518889037659997-compute-phase-exact-baseline",
        initialization_trial="contrast-seed188-ratio3",
        dt_ms=0.1,
        duration_ms=3000.0,
        intervention_ms=1500.0,
        baseline_window_ms=[300.0, 1300.0],
        response_window_ms=[1900.0, 2800.0],
        input_channels=1024,
        seeds=[188, 189, 190],
        coupling_us=1.28,
        timing_shifts_ms=[-5.0, 0.0, 5.0],
        a_mean_hz=26.0,
        a_baseline_hz=22.0,
        a_centre=0.25,
        a_spatial_sigma=0.08,
        b_background_hz=24.0,
        resting_mv=-65.0,
        reset_mv=-65.0,
        threshold_mv=-50.0,
        populations={
            "E": dict(size=400, capacitance_nf=1.0, leak_us=0.05, refractory_ms=3.0),
            "I": dict(size=100, capacitance_nf=0.5, leak_us=0.1, refractory_ms=1.5),
        },
        local_tau_ms={"E_to_E": 2.0, "E_to_I": 1.0, "I_to_E": 9.0, "I_to_I": 6.0},
        sensory_tau_ms=2.0,
        sensory_delay_ms=0.1,
        cross_tau_ms=0.75,
        cross_delay_ms=2.0,
        smoothing_ms=1.0,
        peak_spacing_ms=5.0,
        peak_prominence_fraction=0.2,
        peak_prominence_floor_hz=0.05,
        minimum_frequency_hz=20.0,
        maximum_frequency_hz=100.0,
        minimum_plv=0.9,
        maximum_drift_cycles=0.25,
        maximum_frequency_difference_hz=1.0,
        maximum_recapture_error_cycles=0.1,
        minimum_response_fraction=0.5,
        backend="native SNNLab CPU, one thread, no compilation",
    )
    unknown = set(overrides) - cfg.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    cfg.update(copy.deepcopy(overrides))
    if cfg["experiment"] != SLUG:
        raise ValueError("Wrong experiment")
    for key in ("dt_ms", "duration_ms", "smoothing_ms", "peak_spacing_ms"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    dt, duration, intervention = (
        cfg[k] for k in ("dt_ms", "duration_ms", "intervention_ms")
    )
    times = [
        duration,
        intervention,
        cfg["cross_delay_ms"],
        cfg["sensory_delay_ms"],
        *cfg["timing_shifts_ms"],
    ]
    for window in (cfg["baseline_window_ms"], cfg["response_window_ms"]):
        times.extend(window)
    if any(not np.isfinite(t) or not np.isclose(t / dt, round(t / dt)) for t in times):
        raise ValueError("Times must lie on the timestep grid")
    if not (
        0
        < cfg["baseline_window_ms"][0]
        < cfg["baseline_window_ms"][1]
        < intervention
        < cfg["response_window_ms"][0]
        < cfg["response_window_ms"][1]
        < duration
    ):
        raise ValueError("Windows must exclude start, intervention and end boundaries")
    if any(
        abs(s) >= cfg["response_window_ms"][0] - intervention
        for s in cfg["timing_shifts_ms"]
    ):
        raise ValueError("Shift exceeds the post-intervention guard")
    if not cfg["seeds"] or 0.0 not in cfg["timing_shifts_ms"]:
        raise ValueError("Seeds and a zero-shift control are required")
    if not np.isfinite(cfg["coupling_us"]) or cfg["coupling_us"] <= 0:
        raise ValueError("Connected coupling must be finite and positive")
    return cfg


def inputs(cfg, seed):
    """Independent stationary Bernoulli channels, as in exp179; fixed within pairs."""
    steps = round(cfg["duration_ms"] / cfg["dt_ms"])
    x = np.arange(cfg["input_channels"]) / cfg["input_channels"]
    distance = (x - cfg["a_centre"] + 0.5) % 1.0 - 0.5
    bump = np.exp(-0.5 * (distance / cfg["a_spatial_sigma"]) ** 2)
    rates = {
        "X_A": cfg["a_baseline_hz"]
        + (cfg["a_mean_hz"] - cfg["a_baseline_hz"]) * bump / bump.mean(),
        "X_B": np.full(cfg["input_channels"], cfg["b_background_hz"]),
    }
    result = {}
    for name, offset in (("X_A", 700), ("X_B", 702)):
        probability = rates[name] * cfg["dt_ms"] / 1000
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("Invalid Bernoulli input probability")
        rng = np.random.default_rng([seed, offset])
        result[name] = (
            rng.random((steps, 1, len(x)), dtype=np.float32) < probability
        ).astype(np.uint8)
    return result


def shifted_sender(events, cfg, shift_ms):
    """Shift recorded native A spikes after onset; preserve each neuron's block count.

    A's intrinsic activity is untouched: this intervention changes only delivered
    projection events. Circular joins are excluded from measurement windows.
    """
    lo = round(cfg["intervention_ms"] / cfg["dt_ms"])
    shift = round(shift_ms / cfg["dt_ms"])
    result = events.copy()
    result[lo:] = np.roll(events[lo:], shift, axis=0)
    np.testing.assert_array_equal(result[:lo], events[:lo])
    np.testing.assert_array_equal(result[lo:].sum(0), events[lo:].sum(0))
    return result


def author_network(cfg, *, replay=False):
    """A→B only. B is exp179's C, renamed; all local matrices come from its snapshot."""
    net = lang.Network("two_native_ping_oscillators", dt=cfg["dt_ms"] * lang.ms)
    cells = {}
    for c in "AB":
        cells[c] = {}
        drive = net.input(
            "X_" + c,
            shape=("time", "batch", cfg["input_channels"]),
            signal_type="spikes",
            unit="spike",
        )
        for p, phys in cfg["populations"].items():
            cells[c][p] = net.population(
                c + "_" + p,
                size=phys["size"],
                neuron=lang.COBA_LIF(
                    tau_mem=phys["capacitance_nf"] / phys["leak_us"] * lang.ms,
                    capacitance_nf=phys["capacitance_nf"],
                    leak_us=phys["leak_us"],
                    resting_mv=cfg["resting_mv"],
                    threshold_mv=cfg["threshold_mv"],
                    reset_mv=cfg["reset_mv"],
                    initial_voltage_mv=cfg["resting_mv"],
                    refractory=phys["refractory_ms"] * lang.ms,
                    voltage_grad_dampen=80.0,
                ),
            )
            net.expose(cells[c][p].spikes, name=c + "_" + p + "_spikes")
        net.connect(
            drive,
            cells[c]["E"].excitatory,
            name="sensory_" + c,
            synapse=lang.AMPA(tau=cfg["sensory_tau_ms"] * lang.ms),
            weight=lang.Constant(0.0),
            initialization_scaling="direct",
            constraint=lang.NonNegative(),
            delay=cfg["sensory_delay_ms"] * lang.ms,
        )
        for path, tau in cfg["local_tau_ms"].items():
            s, t = path.split("_to_")
            net.connect(
                cells[c][s].spikes,
                getattr(cells[c][t], "inhibitory" if s == "I" else "excitatory"),
                name=c + "_" + path,
                synapse=(lang.GABA if s == "I" else lang.AMPA)(tau=tau * lang.ms),
                weight=lang.Constant(0.0),
                initialization_scaling="direct",
                constraint=lang.NonNegative(),
                delay=cfg["dt_ms"] * lang.ms,
            )
    sender = (
        net.input(
            "replay_A",
            shape=("time", "batch", cfg["populations"]["E"]["size"]),
            signal_type="spikes",
            unit="spike",
        )
        if replay
        else cells["A"]["E"].spikes
    )
    for p in "EI":
        net.connect(
            sender,
            cells["B"][p].excitatory,
            name="A_E_to_B_" + p,
            synapse=lang.AMPA(tau=cfg["cross_tau_ms"] * lang.ms),
            weight=lang.Constant(0.0),
            initialization_scaling="direct",
            constraint=lang.NonNegative(),
            delay=cfg["cross_delay_ms"] * lang.ms,
        )
    return lang.compile(net, target=None)


def parameters(native, original, coupling_us):
    """Exact local/sensory parameters, scaled original cross pattern (E→I stays zero)."""
    import torch

    cross = original["A_E_to_C_E.weight"]
    reference = float(cross.sum(0).mean())
    if reference <= 0:
        raise ValueError("Source lacks an excitatory cross projection")
    result = {}
    for name, target in native.items():
        if name.startswith("A_E_to_B_"):
            value = original[name.replace("_to_B_", "_to_C_")] * (
                coupling_us / reference
            )
        else:
            source = name.replace("sensory_B", "sensory_C")
            if source.startswith("B_"):
                source = "C_" + source[2:]
            value = original[source]
        if (
            value.shape != target.shape
            or value.dtype != target.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid source parameter: {name}")
        result[name] = value.detach().clone()
    return result
