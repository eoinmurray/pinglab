"""Equal-contrast native PING, artificial C inhibition, and scrambled sender replay."""

import copy

import numpy as np
from scipy.special import i0e
from snnlab import lang

SLUG = "exp179"


def count_profile_display_configuration():
    """Spatial display smoothing; raw count measurements remain unchanged."""
    return dict(sigma_neurons=4.0, mode="wrap", curves=["C", "A", "B", "sum"])


def configuration(**overrides):
    """Resolved settings for the three equal-contrast delay sweeps."""
    cfg = dict(
        backend="native SNNLab CPU, one thread, no compilation",
        background_hz=32.0,
        centres=[0.25, 0.75],
        cross_kernel_sigma=0.005,
        dt_ms=0.1,
        duration_ms=2400.0,
        experiment="exp179",
        incoming_weights_us={
            "PING_B_E_to_E": 0.394999991171062,
            "PING_B_E_to_I": 0.7493030397221446,
            "PING_B_I_to_E": 1.5004359916318208,
            "PING_B_I_to_I": 0.7599999830126762,
            "PING_B_input_to_E": 0.19995858191441584,
        },
        input_encoding="Independent per-channel Bernoulli(rate*dt/1000); equal spatial contrast; silent uniform cue",
        input_seed_rule="numpy.default_rng([trial_seed, offset]); offsets X_A=700, X_B=701, X_C=702, U=703",
        network={
            "cross": {"delay_ms": 2.0, "tau_ms": 0.75},
            "dt_ms": 0.1,
            "input_channels": 1024,
            "local": {
                "E_to_E": {"tau_ms": 2.0},
                "E_to_I": {"tau_ms": 1.0},
                "I_to_E": {"tau_ms": 9.0},
                "I_to_I": {"tau_ms": 6.0},
            },
            "populations": {
                "E": {
                    "capacitance_nf": 1.0,
                    "leak_us": 0.05,
                    "refractory_ms": 3.0,
                    "size": 400,
                },
                "I": {
                    "capacitance_nf": 0.5,
                    "leak_us": 0.1,
                    "refractory_ms": 1.5,
                    "size": 100,
                },
            },
            "reset_mv": -65.0,
            "resting_mv": -65.0,
            "sensory": {"delay_ms": 0.1, "gain": 9.2, "tau_ms": 2.0},
            "threshold_mv": -50.0,
        },
        protocol="Equal 1x contrast throughout; no attention switch",
        reference_coupling_us=0.04,
        schema="exp179.recipe/v3",
        seeds=[188],
        sensory_kernel_sigma=0.025,
        spatial_baseline_hz=22.0,
        spatial_mean_hz=26.0,
        spatial_sigma=0.08,
        switch_ms=1200.0,
        windows_ms=[[250.0, 2300.0]],
        cue_hz=0.0,
        contrast_ratio=1.0,
        b_extra_delay_ms=0.0,
        a_delay_ms=2.0,
        initialization="Exact original native matrices from an explicit initialization input; no rescaling or reconstruction",
    )
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    cfg.update(copy.deepcopy(overrides))
    if cfg["dt_ms"] <= 0:
        raise ValueError("Timestep must be positive")
    for delay in (cfg["a_delay_ms"], cfg["b_extra_delay_ms"]):
        if (
            not np.isfinite(delay)
            or delay < 0
            or not np.isclose(delay / cfg["dt_ms"], round(delay / cfg["dt_ms"]))
        ):
            raise ValueError("Delays must be nonnegative and on the timestep grid")
    if cfg["experiment"] != SLUG or cfg["cue_hz"] != 0:
        raise ValueError("exp179 uses stimulus contrast with uniform cue disabled")
    if (
        not cfg["seeds"]
        or cfg["dt_ms"] <= 0
        or (not 0 < cfg["switch_ms"] < cfg["duration_ms"])
    ):
        raise ValueError("Invalid seeds or timebase")
    if cfg["network"]["dt_ms"] != cfg["dt_ms"]:
        raise ValueError("Network and input timesteps must agree")
    if cfg["contrast_ratio"] != 1:
        raise ValueError("Only equal 1x contrast is supported")
    return cfg


def distance(x, centre):
    return (x - centre + 0.5) % 1.0 - 0.5


def initial_parameters(native, original):
    """Use exact recorded matrices; never reconstruct, renormalize or rescale them."""
    import torch

    if set(original) != set(native):
        raise ValueError(
            "Exact initialization parameter membership differs from native graph"
        )
    for name, value in original.items():
        if value.shape != native[name].shape or value.dtype != native[name].dtype:
            raise ValueError(f"Exact initialization shape/dtype mismatch: {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Invalid exact initialization: {name}")
    return {name: value.detach().clone() for name, value in original.items()}


def gaussian(x, centre, sigma):
    return np.exp(-0.5 * (distance(x, centre) / sigma) ** 2)


def inputs(cfg, seed):
    steps = round(cfg["duration_ms"] / cfg["dt_ms"])
    n = cfg["network"]["input_channels"]
    x = np.arange(n) / n
    rates = {}
    for name, centre in zip("AB", cfg["centres"], strict=True):
        g = gaussian(x, centre, cfg["spatial_sigma"])
        bump = (cfg["spatial_mean_hz"] - cfg["spatial_baseline_hz"]) * g / g.mean()
        rates["X_" + name] = cfg["spatial_baseline_hz"] + bump
    rates["X_C"] = np.full(n, cfg["background_hz"])
    rates["U"] = np.zeros(n)
    arrays = {}
    for i, (key, hz) in enumerate(rates.items()):
        rng = np.random.default_rng([seed, 700 + i])
        uniform = rng.random((steps, 1, n), dtype=np.float32)
        arrays[key] = (uniform < hz[None, None, :] * cfg["dt_ms"] / 1000).astype(
            np.uint8
        )
    return arrays, rates


def author_network(
    cfg,
    *,
    replay_both=False,
    artificial_c=False,
    replay_c_inhibition=False,
):
    n = cfg["network"]
    net = lang.Network("spatial_gaussian_relay", dt=n["dt_ms"] * lang.ms)
    source_weights = cfg["incoming_weights_us"]
    cells = {}
    inputs = {}

    def connect(src, target, name, total, tau, delay=0.1, modulation=None):
        # Native direct matrices have the requested incoming sum at every cell.
        source_size = (
            n["input_channels"]
            if name.startswith(("sensory_", "cue_"))
            else n["populations"]["E" if "_E_to_" in name else "I"]["size"]
        )
        if name.endswith(("_E_to_E", "_I_to_I")):
            source_size -= 1
        net.connect(
            src,
            target,
            name=name,
            synapse=(lang.GABA if "_I_to_" in name else lang.AMPA)(tau=tau * lang.ms),
            weight=lang.Constant(total / source_size),
            initialization_scaling="direct",
            constraint=lang.NonNegative(),
            delay=delay * lang.ms,
            enabled=not (name == "C_I_to_E" and artificial_c),
            **(dict(modulation=modulation) if modulation is not None else {}),
        )

    for c in "ABC":
        inputs[c] = net.input(
            "X_" + c,
            shape=("time", "batch", n["input_channels"]),
            signal_type="spikes",
            unit="spike",
        )
        cells[c] = {}
        for p, phys in n["populations"].items():
            cells[c][p] = net.population(
                c + "_" + p,
                size=phys["size"],
                neuron=lang.COBA_LIF(
                    tau_mem=phys["capacitance_nf"] / phys["leak_us"] * lang.ms,
                    capacitance_nf=phys["capacitance_nf"],
                    leak_us=phys["leak_us"],
                    resting_mv=n["resting_mv"],
                    threshold_mv=n["threshold_mv"],
                    reset_mv=n["reset_mv"],
                    initial_voltage_mv=n["resting_mv"],
                    refractory=phys["refractory_ms"] * lang.ms,
                    voltage_grad_dampen=80.0,
                ),
            )
        connect(
            inputs[c],
            cells[c]["E"].excitatory,
            "sensory_" + c,
            source_weights["PING_B_input_to_E"] * n["sensory"]["gain"],
            n["sensory"]["tau_ms"],
        )
        for path, phys in n["local"].items():
            s, t = path.split("_to_")
            source = cells[c][s].spikes
            if replay_c_inhibition and c == "C" and path == "I_to_E":
                source = net.input(
                    "replay_C_I",
                    shape=("time", "batch", n["populations"]["I"]["size"]),
                    signal_type="spikes",
                    unit="spike",
                )
            connect(
                source,
                getattr(cells[c][t], "inhibitory" if s == "I" else "excitatory"),
                c + "_" + path,
                source_weights["PING_B_" + path],
                phys["tau_ms"],
            )
        for p in "EI":
            net.expose(cells[c][p].spikes, name=c + "_" + p + "_spikes")
        if c == "C" and artificial_c:
            name = "private_C_0"
            private = net.input(
                name,
                shape=("time", "batch", n["populations"]["E"]["size"]),
                signal_type="counts",
                unit="1",
            )
            net.connect(
                private,
                cells[c]["E"].inhibitory,
                name=name + "_to_E",
                synapse=lang.GABA(tau=n["local"]["I_to_E"]["tau_ms"] * lang.ms),
                weight=lang.Constant(0.0),
                constraint=lang.NonNegative(),
                initialization_scaling="direct",
                delay=cfg["dt_ms"] * lang.ms,
            )
    replay_sources = (
        {
            c: net.input(
                "replay_" + c,
                shape=("time", "batch", n["populations"]["E"]["size"]),
                signal_type="spikes",
                unit="spike",
            )
            for c in "AB"
        }
        if replay_both
        else {}
    )
    for c in "AB":
        cue = net.input(
            "U_" + c,
            shape=("time", "batch", n["input_channels"]),
            signal_type="spikes",
            unit="spike",
        )
        connect(
            cue,
            cells[c]["E"].excitatory,
            "cue_" + c,
            source_weights["PING_B_input_to_E"] * n["sensory"]["gain"],
            n["sensory"]["tau_ms"],
            modulation=lang.StepGain(
                at=cfg["switch_ms"] * lang.ms,
                before=1 if c == "A" else 0,
                after=0 if c == "A" else 1,
            ),
        )
        for p in "EI":
            connect(
                replay_sources[c] if p == "E" and replay_both else cells[c]["E"].spikes,
                cells["C"][p].excitatory,
                c + "_E_to_C_" + p,
                cfg["reference_coupling_us"],
                n["cross"]["tau_ms"],
                delay=cfg.get("a_delay_ms", n["cross"]["delay_ms"])
                if c == "A"
                else n["cross"]["delay_ms"] + cfg.get("b_extra_delay_ms", 0.0),
            )
    return lang.compile(net, target=None)


def delay_configuration():
    """Equal unattended-strength modulation; scan approximately one gamma cycle."""
    return dict(
        extra_delays_ms=[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        contrast_ratio=1.0,
        seed=188,
        window_ms=[250.0, 2300.0],
        raster_windows_ms=[[0.0, 1200.0], [1200.0, 2400.0]],
    )


def dominance_configuration():
    """Analysis settings adapted from exp172's complete-cycle classifier."""
    return dict(
        rate_smoothing_ms=1.0,
        minimum_peak_spacing_ms=15.0,
        prominence_floor_hz=0.05,
        prominence_range_fraction=0.1,
        prominence_reference_start_ms=500.0,
        minimum_total_amplitude_hz=1.0,
    )


def scrambled_delay_configuration():
    """Stationary private inhibition, calibrated once then frozen across delays."""
    return dict(
        **delay_configuration(),
        private_seed=179905,
        scramble_seed=179906,
        prehistory_ms=90.0,
        calibration_window_ms=[250.0, 2300.0],
        method="Independent per-neuron Poisson counts, independently permuted over prehistory plus the full recording; one frozen realization across all delays",
    )


def sender_scramble_configuration():
    """Destroy sender temporal structure while preserving interval spike counts."""
    return dict(
        **delay_configuration(),
        scramble_seed=179907,
        boundaries_ms=[0.0, 250.0, 1200.0, 2300.0, 2400.0],
        method="Independent time-bin permutation for each sender neuron within fixed boundary blocks; frozen across delays",
    )


def inhibition_phase_configuration():
    return dict(
        **delay_configuration(),
        gate_shifts_ms=[0.0, 5.0, 10.0, 15.0, 20.0],
        a_delay_ms=0.0,
        b_base_delay_ms=2.0,
        raster_extra_delay_ms=10.0,
        raster_gate_shift_ms=10.0,
        gate_source_extra_delay_ms=0.0,
        gate_method="One fixed C I spike recording from the A-delay-zero, B-delay-2ms baseline; circular time shifts preserve each inhibitory neuron's full-recording count. No prehistory; all trials begin from the same resting state. Score 250–2300ms, away from shifted boundary joins.",
    )


def causal_configuration():
    """Recorded count-matched clock protocol; input draws share one native matrix set."""
    return dict(
        schema="exp179.causal/v1",
        frequency_hz=45.0,
        periodic_fraction=0.8,
        count_blocks_ms=[0, 250, 1200, 2300, 2400],
        sender_refractory_ms=3.0,
        input_seeds=[188, 189, 190],
        sampling_seeds=[1791209, 1791210, 1791211],
        kappa_values=[0, 4, 16, 64],
        selected_kappa=64,
        selected_B_lag_ms=5.5,
        reversed_B_lag_ms=16.7,
        inhibitory_shift_ms=7.5,
        phase_scan_ms=[-10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10],
        phase_window_ms=[300, 1900],
        clock_window_ms=[250, 2300],
        rate_smoothing_ms=1.0,
        minimum_peak_spacing_ms=5.0,
        prominence_fraction=0.2,
        prominence_floor_hz=0.05,
        dominance_bin_ms=50.0,
        minimum_total_amplitude_hz=1.0,
    )


def shifted_events(events, dt, window, shift_ms):
    """Circular shift within a declared block, retaining each channel's count."""
    lo, hi = [round(v / dt) for v in window]
    result = events.copy()
    result[lo:hi] = np.roll(events[lo:hi], round(shift_ms / dt), axis=0)
    np.testing.assert_array_equal(result[lo:hi].sum(0), events[lo:hi].sum(0))
    return result


def graph_bundle(graph):
    """Authenticate a derived replay graph with native SNNLab validation."""
    from snnlab.lang._version import __version__
    from snnlab.lang.compilation.capabilities import capability_requirements
    from snnlab.lang.compilation.graph_validation import validate_graph
    from snnlab.lang.compilation.serialization import digest

    validation = validate_graph(graph)
    validation.raise_for_errors()
    identity = digest(graph)
    manifest = dict(
        schema="snnlang.bundle/v1",
        compiler=dict(name="snnlang", version=__version__),
        graph_digest=identity,
        target=None,
        required_capabilities=capability_requirements(graph),
        files=[dict(path="graph.json", digest=identity)],
        assets=[],
    )
    return lang.Bundle(copy.deepcopy(graph), None, manifest, validation.diagnostics)


def packet_events(source, dt, kappa, lag, identity, sampling_seed, settings):
    ntime, nneurons = source.shape
    time = np.arange(ntime) * dt / 1000
    weights = (1 - settings["periodic_fraction"]) + settings[
        "periodic_fraction"
    ] * np.exp(
        kappa * (np.cos(2 * np.pi * settings["frequency_hz"] * (time - lag / 1000)) - 1)
    ) / i0e(kappa)
    bounds = [round(v / dt) for v in settings["count_blocks_ms"]]
    refractory = round(settings["sender_refractory_ms"] / dt)
    result = np.zeros_like(source)
    for neuron in range(nneurons):
        rng = np.random.default_rng([sampling_seed, ord(identity), neuron])
        races = -np.log(rng.uniform(1e-12, 1, ntime)) / weights
        blocked = np.zeros(ntime, dtype=bool)
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            count = int(source[lo:hi, neuron].sum())
            chosen = 0
            if not count:
                continue
            for idx in lo + np.argsort(races[lo:hi]):
                if blocked[idx]:
                    continue
                result[idx, neuron] = 1
                chosen += 1
                blocked[max(0, idx - refractory + 1) : min(ntime, idx + refractory)] = (
                    True
                )
                if chosen == count:
                    break
            if chosen != count:
                raise ValueError("Refractory packing failed")
        times = np.flatnonzero(result[:, neuron])
        if len(times) > 1:
            assert np.diff(times).min() >= refractory
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        np.testing.assert_array_equal(result[lo:hi].sum(0), source[lo:hi].sum(0))
    return result
