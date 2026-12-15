"""Reproduce the three equal-contrast delay sweeps displayed in exp179."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import numpy as np
import torch
from experiments.exp179 import recipe
from pingstore.library import source_run, stage_run
from snnlab.sim import (
    DenseArrayBinding,
    NetworkSnapshot,
    Performance,
    RecordingSpec,
    SignalRecording,
    SnapshotSpec,
    build,
    save_runtime_state,
    simulate,
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def scrambled_inhibition_events(target, cfg, settings):
    """Moment-matched private shot noise; independently permute every channel."""
    dt = cfg["dt_ms"]
    start, stop = [round(v / dt) for v in settings["calibration_window_ms"]]
    samples = target[start:stop].astype(np.float64)
    mean, variance = samples.mean(0), samples.var(0)
    decay = np.exp(-dt / cfg["network"]["local"]["I_to_E"]["tau_ms"])
    active = mean > 0
    if np.any(active & (variance <= 0)):
        raise ValueError(
            "Cannot match constant positive conductance with finite Poisson input"
        )
    q, rate = np.zeros_like(mean), np.zeros_like(mean)
    q[active] = (1 + decay) * variance[active] / mean[active]
    rate[active] = (
        mean[active] ** 2 * (1 - decay) / ((dt / 1000) * (1 + decay) * variance[active])
    )
    steps = round(cfg["duration_ms"] / dt)
    history_steps = round(settings["prehistory_ms"] / dt)
    raw = (
        np.random.default_rng(settings["private_seed"])
        .poisson(rate * dt / 1000, size=(steps + history_steps, len(q)))
        .astype(np.int16)
    )
    shuffled = np.empty_like(raw)
    for neuron in range(len(q)):
        rng = np.random.default_rng([settings["scramble_seed"], neuron])
        shuffled[:, neuron] = raw[rng.permutation(len(raw)), neuron]
    np.testing.assert_array_equal(raw.sum(0), shuffled.sum(0))
    if np.array_equal(raw, shuffled):
        raise ValueError("Artificial inhibition was not scrambled")
    return (
        shuffled[history_steps:],
        shuffled[:history_steps],
        q.astype(np.float32),
        dict(
            target_mean=mean,
            target_sd=np.sqrt(variance),
            amplitude_us=q,
            event_rate_hz=rate,
            pre_scramble_counts=raw.sum(0),
            post_scramble_counts=shuffled.sum(0),
        ),
    )


def scrambled_delays(identity):
    """Calibrate to equal-contrast C once, then freeze scrambled private inhibition."""
    from experiments.exp179.custom.private_history import initial_private_state

    started = perf_counter()
    torch.set_num_threads(1)
    source = source_run(
        REPO / ".pingstore",
        identity,
        experiment=recipe.SLUG,
        stage="compute",
        phase="equal-contrast-delays",
    )
    settings = recipe.scrambled_delay_configuration()
    cfg = json.loads(source.file("delay-0ms", "configuration.json").read_text())
    original = NetworkSnapshot.read(
        source.file("delay-0ms", "start/snapshot.json")
    ).load_parameters()
    drives, rates = recipe.inputs(cfg, settings["seed"])
    bindings = tuple(
        DenseArrayBinding(
            key, torch.from_numpy(drives["U" if key.startswith("U_") else key]).float()
        )
        for key in ["X_A", "X_B", "X_C", "U_A", "U_B"]
    )
    del drives
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        phase="scrambled-inhibition-delays",
        inputs={"intact_delays": source},
        configuration=dict(settings=settings, configuration=cfg),
    ) as run:
        cases = []
        events = history = q = reference_conductance = None
        np.savez_compressed(run.export / "input_rates.npz", **rates)
        for delay in [None, *settings["extra_delays_ms"]]:
            local_started = perf_counter()
            calibration = delay is None
            local = {**cfg, "b_extra_delay_ms": 0.0 if calibration else delay}
            name = "calibration" if calibration else f"delay-{delay:g}ms"
            target = run.export / name
            target.mkdir()
            bundle = recipe.author_network(
                local,
                artificial_c=not calibration,
            )
            built = build(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                performance=Performance(compile_mode=None),
            )
            parameters = dict(original)
            if not calibration:
                parameters["private_C_0_to_E.weight"] = torch.diag(torch.from_numpy(q))
            if set(parameters) != set(built.model.parameter_map()):
                raise ValueError("Scrambled inhibition parameter membership mismatch")
            with torch.no_grad():
                for key, value in built.model.parameter_map().items():
                    value.copy_(parameters[key])
            runtime = (
                None
                if calibration
                else initial_private_state(
                    built.model,
                    {"private_C_0": history},
                    {"private_C_0": q},
                    local["dt_ms"],
                    local["network"]["local"]["I_to_E"]["tau_ms"],
                    local["network"]["resting_mv"],
                )
            )
            checkpoint = run.scratch / "weights.pt"
            torch.save(built.model.state_dict(), checkpoint)
            bundle.write(target / "network.bundle", visualise=False)
            dump(target / "configuration.json", local)
            if not calibration:
                save_runtime_state(target / "initial-state", runtime)
            recording_name = (
                "C_I_to_E.conductance"
                if calibration
                else "private_C_0_to_E.conductance"
            )
            print(f"Starting scrambled-inhibition sweep: {name}", flush=True)
            result = simulate(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                checkpoint=checkpoint,
                runtime_state=runtime,
                input_bindings=bindings
                if calibration
                else (
                    *bindings,
                    DenseArrayBinding(
                        "private_C_0", torch.from_numpy(events[:, None]).float()
                    ),
                ),
                snapshot=SnapshotSpec(target / "start", stage="start", parameters=True),
                recording=RecordingSpec((SignalRecording(recording_name),)),
                performance=Performance(compile_mode=None),
                retain_parameters=False,
                retain_runtime_state=False,
                retain_final_state=False,
            )
            spikes = {
                key.removesuffix("_spikes"): value.detach()
                .cpu()
                .numpy()[:, 0]
                .astype(np.uint8)
                for key, value in result.diagnostics.items()
            }
            conductance = (
                result.recorded_signals[recording_name].detach().cpu().numpy()[:, 0]
            )
            with np.load(source.file("delay-0ms", "spikes.npz")) as expected:
                for key, value in spikes.items():
                    if calibration or key[0] in "AB":
                        np.testing.assert_array_equal(
                            value,
                            expected[key],
                            err_msg=f"Paired control changed: {name}/{key}",
                        )
            recorded = NetworkSnapshot.read(
                target / "start/snapshot.json"
            ).load_parameters()
            for key, value in parameters.items():
                np.testing.assert_array_equal(recorded[key], value)
            np.savez_compressed(target / "spikes.npz", **spikes)
            if calibration:
                events, history, q, fit = scrambled_inhibition_events(
                    conductance, cfg, settings
                )
                np.savez_compressed(
                    run.export / "private-events.npz", events=events, history=history
                )
                np.savez_compressed(
                    run.export / "calibration-conductance.npz", C=conductance
                )
                np.savez_compressed(run.export / "calibration.npz", **fit)
            else:
                if reference_conductance is None:
                    reference_conductance = conductance.copy()
                    np.savez_compressed(
                        run.export / "private-conductance.npz", C=conductance
                    )
                    lo, hi = [round(v / local["dt_ms"]) for v in settings["window_ms"]]
                    achieved = conductance[lo:hi].astype(np.float64)
                    np.savez_compressed(
                        run.export / "inhibition-moments.npz",
                        target_mean=fit["target_mean"],
                        target_sd=fit["target_sd"],
                        achieved_mean=achieved.mean(0),
                        achieved_sd=achieved.std(0),
                    )
                else:
                    np.testing.assert_array_equal(
                        conductance,
                        reference_conductance,
                        err_msg="Artificial inhibition changed with delay",
                    )
                cases.append(
                    dict(
                        name=name,
                        extra_delay_ms=delay,
                        total_b_delay_ms=local["network"]["cross"]["delay_ms"] + delay,
                        seconds=perf_counter() - local_started,
                        exact_original_weights=True,
                        identical_sender_spikes=True,
                        identical_artificial_conductance=True,
                    )
                )
            print(
                f"Completed {name}: {perf_counter() - local_started:.2f} s", flush=True
            )
            del result, built, spikes
        dump(
            run.export / "suite.json",
            dict(settings=settings, cases=cases, calibration_exact_intact_spikes=True),
        )
        dump(run.export / "timing.json", dict(total_seconds=perf_counter() - started))
    print(run.run_id, flush=True)
    return run.run_id


def delays(identity):
    """Vary native B transmission delay, keeping exact Figure 2 weights and draws."""
    started = perf_counter()
    torch.set_num_threads(1)
    source = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="compute"
    )
    trial = json.loads(source.file("manifest.json").read_text())["raster_trial"]
    original = NetworkSnapshot.read(
        source.file(trial, "start/snapshot.json")
    ).load_parameters()
    settings = recipe.delay_configuration()
    cfg = recipe.configuration(
        contrast_ratio=settings["contrast_ratio"],
        protocol="Equal 1x contrast throughout; no attention switch",
    )
    drives, rates = recipe.inputs(cfg, settings["seed"])
    bindings = tuple(
        DenseArrayBinding(
            key, torch.from_numpy(drives["U" if key.startswith("U_") else key]).float()
        )
        for key in ["X_A", "X_B", "X_C", "U_A", "U_B"]
    )
    del drives
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        phase="equal-contrast-delays",
        inputs={"figure2": source},
        configuration=dict(settings=settings, configuration=cfg),
    ) as run:
        cases = []
        reference_senders = None
        np.savez_compressed(run.export / "input_rates.npz", **rates)
        for delay in settings["extra_delays_ms"]:
            local_started = perf_counter()
            local = {**cfg, "b_extra_delay_ms": delay}
            name = f"delay-{delay:g}ms"
            target = run.export / name
            target.mkdir()
            bundle = recipe.author_network(local)
            built = build(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                performance=Performance(compile_mode=None),
            )
            parameters = recipe.initial_parameters(
                built.model.parameter_map(), original
            )
            with torch.no_grad():
                for key, value in built.model.parameter_map().items():
                    value.copy_(parameters[key])
            checkpoint = run.scratch / "weights.pt"
            torch.save(built.model.state_dict(), checkpoint)
            bundle.write(target / "network.bundle", visualise=False)
            dump(target / "configuration.json", local)
            print(f"Starting equal contrast: B extra delay {delay:g} ms", flush=True)
            result = simulate(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                checkpoint=checkpoint,
                input_bindings=bindings,
                snapshot=SnapshotSpec(target / "start", stage="start", parameters=True),
                performance=Performance(compile_mode=None),
                retain_parameters=False,
                retain_runtime_state=False,
                retain_final_state=False,
            )
            spikes = {
                key.removesuffix("_spikes"): value.detach()
                .cpu()
                .numpy()[:, 0]
                .astype(np.uint8)
                for key, value in result.diagnostics.items()
            }
            senders = {key: value for key, value in spikes.items() if key[0] in "AB"}
            if reference_senders is None:
                reference_senders = senders
            else:
                for key, value in senders.items():
                    np.testing.assert_array_equal(
                        value,
                        reference_senders[key],
                        err_msg=f"Sender changed: {name}/{key}",
                    )
            recorded = NetworkSnapshot.read(
                target / "start/snapshot.json"
            ).load_parameters()
            for key, value in original.items():
                np.testing.assert_array_equal(recorded[key], value)
            np.savez_compressed(target / "spikes.npz", **spikes)
            seconds = perf_counter() - local_started
            cases.append(
                dict(
                    name=name,
                    extra_delay_ms=delay,
                    total_b_delay_ms=local["network"]["cross"]["delay_ms"] + delay,
                    seconds=seconds,
                    exact_original_weights=True,
                    identical_sender_spikes=True,
                )
            )
            print(f"Completed {name}: {seconds:.2f} s", flush=True)
            del result, built, spikes
        dump(run.export / "suite.json", dict(settings=settings, cases=cases))
        dump(run.export / "timing.json", dict(total_seconds=perf_counter() - started))
    print(run.run_id, flush=True)
    return run.run_id


def scramble_sender_events(spikes, cfg, settings):
    streams = {}
    bounds = [round(v / cfg["dt_ms"]) for v in settings["boundaries_ms"]]
    for c in "AB":
        raw = spikes[c + "_E"]
        shuffled = np.empty_like(raw)
        for neuron in range(raw.shape[1]):
            rng = np.random.default_rng([settings["scramble_seed"], ord(c), neuron])
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
                shuffled[lo:hi, neuron] = raw[lo:hi, neuron][rng.permutation(hi - lo)]
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            np.testing.assert_array_equal(shuffled[lo:hi].sum(0), raw[lo:hi].sum(0))
        streams[c] = shuffled
    return streams


def sender_delays(identity):
    """Repeat the intact-C sweep with independently scrambled sender replay."""
    started = perf_counter()
    torch.set_num_threads(1)
    analysis = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    data = json.loads(analysis.file("results.json").read_text())
    intact = source_run(REPO / ".pingstore", data["delays"]["source_run"])
    cfg = json.loads(intact.file("delay-0ms", "configuration.json").read_text())
    original = NetworkSnapshot.read(
        intact.file("delay-0ms", "start/snapshot.json")
    ).load_parameters()
    with np.load(intact.file("delay-0ms", "spikes.npz")) as saved:
        reference = dict(saved)
    settings = recipe.sender_scramble_configuration()
    streams = scramble_sender_events(reference, cfg, settings)
    drives, rates = recipe.inputs(cfg, settings["seed"])
    base_bindings = tuple(
        DenseArrayBinding(
            key, torch.from_numpy(drives["U" if key.startswith("U_") else key]).float()
        )
        for key in ["X_A", "X_B", "X_C", "U_A", "U_B"]
    )
    del drives
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        phase="scrambled-sender-delays",
        inputs={
            "analysis": analysis,
            "intact_delays": intact,
        },
        configuration=dict(settings=settings, configuration=cfg),
    ) as run:
        np.savez_compressed(run.export / "sender-events.npz", **streams)
        np.savez_compressed(run.export / "input_rates.npz", **rates)
        groups = {"sender_delays": []}
        for condition, delay in [("control", 0.0)] + [
            (name, delay) for name in groups for delay in settings["extra_delays_ms"]
        ]:
            tick = perf_counter()
            local = {**cfg, "b_extra_delay_ms": delay}
            name = (
                "replay-control"
                if condition == "control"
                else f"{condition}/delay-{delay:g}ms"
            )
            target = run.export / name
            target.mkdir(parents=True)
            bundle = recipe.author_network(
                local,
                replay_both=True,
            )
            built = build(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                performance=Performance(compile_mode=None),
            )
            parameters = original
            if set(parameters) != set(built.model.parameter_map()):
                raise ValueError("Sender replay parameter mismatch")
            with torch.no_grad():
                for key, value in built.model.parameter_map().items():
                    value.copy_(parameters[key])
            checkpoint = run.scratch / "weights.pt"
            torch.save(built.model.state_dict(), checkpoint)
            bundle.write(target / "network.bundle", visualise=False)
            dump(target / "configuration.json", local)
            bindings = [
                *base_bindings,
                *[
                    DenseArrayBinding(
                        "replay_" + c,
                        torch.from_numpy(
                            (
                                reference[c + "_E"]
                                if condition == "control"
                                else streams[c]
                            )[:, None]
                        ).float(),
                    )
                    for c in "AB"
                ],
            ]
            print(f"Starting {name}", flush=True)
            result = simulate(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                checkpoint=checkpoint,
                input_bindings=tuple(bindings),
                snapshot=SnapshotSpec(target / "start", stage="start", parameters=True),
                performance=Performance(compile_mode=None),
                retain_parameters=False,
                retain_runtime_state=False,
                retain_final_state=False,
            )
            spikes = {
                key.removesuffix("_spikes"): value.detach()
                .cpu()
                .numpy()[:, 0]
                .astype(np.uint8)
                for key, value in result.diagnostics.items()
            }
            for key, value in reference.items():
                if condition == "control" or key[0] in "AB":
                    np.testing.assert_array_equal(
                        spikes[key],
                        value,
                        err_msg=f"Replay control changed {name}/{key}",
                    )
            recorded = NetworkSnapshot.read(
                target / "start/snapshot.json"
            ).load_parameters()
            for key, value in parameters.items():
                np.testing.assert_array_equal(recorded[key], value)
            if condition != "control":
                spikes.update({"effective_" + c: streams[c] for c in "AB"})
                groups[condition].append(
                    dict(
                        name=name,
                        extra_delay_ms=delay,
                        total_b_delay_ms=2 + delay,
                        seconds=perf_counter() - tick,
                        exact_original_weights=True,
                        identical_sender_spikes=True,
                        identical_effective_senders=True,
                    )
                )
            np.savez_compressed(target / "spikes.npz", **spikes)
            print(f"Completed {name}: {perf_counter() - tick:.2f} s", flush=True)
            del result, built, spikes
        dump(
            run.export / "suite.json",
            dict(
                settings=settings,
                groups=groups,
                replay_control_exact=True,
            ),
        )
        dump(run.export / "timing.json", dict(total_seconds=perf_counter() - started))
    print(run.run_id, flush=True)
    return run.run_id


def inhibition_phase_sweep(identity):
    """Replay one fixed inhibitory gate across B delays and controlled gate shifts."""
    started = perf_counter()
    torch.set_num_threads(1)
    source = source_run(
        REPO / ".pingstore",
        identity,
        experiment=recipe.SLUG,
        stage="compute",
        phase="equal-contrast-delays",
    )
    cfg = json.loads(source.file("delay-0ms", "configuration.json").read_text())
    settings = recipe.inhibition_phase_configuration()
    cfg.update(a_delay_ms=settings["a_delay_ms"], b_extra_delay_ms=0.0)
    parameters = NetworkSnapshot.read(
        source.file("delay-0ms", "start/snapshot.json")
    ).load_parameters()
    drives, rates = recipe.inputs(cfg, settings["seed"])
    bindings = tuple(
        DenseArrayBinding(
            key, torch.from_numpy(drives["U" if key.startswith("U_") else key]).float()
        )
        for key in ["X_A", "X_B", "X_C", "U_A", "U_B"]
    )
    del drives
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        phase="inhibition-phase",
        inputs={"initial_model": source},
        configuration=dict(configuration=cfg, settings=settings),
    ) as run:
        np.savez_compressed(run.export / "input_rates.npz", **rates)
        cases = []
        reference = reference_g = gate = None
        sequence = [(None, 0.0)] + [
            (shift, delay)
            for shift in settings["gate_shifts_ms"]
            for delay in settings["extra_delays_ms"]
        ]
        for shift, delay in sequence:
            tick = perf_counter()
            native = shift is None
            name = "native" if native else f"gate-{shift:g}ms-delay-{delay:g}ms"
            local = {**cfg, "b_extra_delay_ms": delay}
            target = run.export / name
            target.mkdir()
            bundle = recipe.author_network(local, replay_c_inhibition=not native)
            built = build(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                performance=Performance(compile_mode=None),
            )
            exact = recipe.initial_parameters(built.model.parameter_map(), parameters)
            with torch.no_grad():
                for key, value in built.model.parameter_map().items():
                    value.copy_(exact[key])
            checkpoint = run.scratch / "weights.pt"
            torch.save(built.model.state_dict(), checkpoint)
            bundle.write(target / "network.bundle", visualise=False)
            if native or (shift == 0 and delay == 0):
                bundle.visualise(target / "circuit.svg", view="circuit")
            dump(target / "configuration.json", local)
            replay_bindings = bindings
            if not native:
                gate = np.roll(reference["C_I"], round(shift / local["dt_ms"]), axis=0)
                np.testing.assert_array_equal(gate.sum(0), reference["C_I"].sum(0))
                replay_bindings = (
                    *bindings,
                    DenseArrayBinding(
                        "replay_C_I", torch.from_numpy(gate[:, None]).float()
                    ),
                )
            print(f"Starting inhibitory phase test: {name}", flush=True)
            result = simulate(
                graph=bundle.graph,
                seed=settings["seed"],
                device="cpu",
                checkpoint=checkpoint,
                input_bindings=replay_bindings,
                snapshot=SnapshotSpec(target / "start", stage="start", parameters=True),
                recording=RecordingSpec((SignalRecording("C_I_to_E.conductance"),)),
                performance=Performance(compile_mode=None),
                retain_parameters=False,
                retain_runtime_state=False,
                retain_final_state=False,
            )
            spikes = {
                key.removesuffix("_spikes"): value.detach()
                .cpu()
                .numpy()[:, 0]
                .astype(np.uint8)
                for key, value in result.diagnostics.items()
            }
            g = (
                result.recorded_signals["C_I_to_E.conductance"]
                .detach()
                .cpu()
                .numpy()[:, 0]
            )
            if native:
                reference = spikes
                reference_g = g.copy()
                np.savez_compressed(
                    run.export / "gate-source.npz",
                    C_I=spikes["C_I"],
                )
            else:
                for key in ["A_E", "A_I", "B_E", "B_I"]:
                    np.testing.assert_array_equal(spikes[key], reference[key])
                if shift == 0 and delay == 0:
                    for key in reference:
                        np.testing.assert_array_equal(
                            spikes[key],
                            reference[key],
                            err_msg="Unshifted gate replay does not reproduce native spikes",
                        )
                    np.testing.assert_array_equal(g, reference_g)
                    print(
                        "Exact unshifted replay: all six E/I spike arrays and inhibitory conductance match.",
                        flush=True,
                    )
                if delay == 0:
                    fixed_g = g.copy()
                else:
                    np.testing.assert_array_equal(
                        g, fixed_g, err_msg="Replayed gate changes with B delay"
                    )
                cases.append(
                    dict(
                        name=name,
                        gate_shift_ms=shift,
                        extra_delay_ms=delay,
                        total_b_delay_ms=2 + delay,
                        seconds=perf_counter() - tick,
                    )
                )
            recorded = NetworkSnapshot.read(
                target / "start/snapshot.json"
            ).load_parameters()
            for key, value in parameters.items():
                np.testing.assert_array_equal(recorded[key], value)
            np.savez_compressed(target / "spikes.npz", **spikes)
            print(f"Completed {name}: {perf_counter() - tick:.2f} s", flush=True)
            del result, built
        dump(
            run.export / "suite.json",
            dict(
                settings=settings,
                cases=cases,
                unshifted_replay_exact=True,
                original_weights_exact=True,
                senders_exact=True,
                fixed_gate_across_b_delays=True,
            ),
        )
        dump(run.export / "timing.json", dict(total_seconds=perf_counter() - started))
    print(run.run_id, flush=True)
    return run.run_id


def import_causal_archive(identity, archive):
    """Retain an investigated archive without pretending its simulations are new."""
    import shutil

    started = perf_counter()
    root = Path(archive).resolve()
    reference = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    previous = json.loads(reference.file("results.json").read_text())
    protocol = recipe.causal_configuration()
    cases = []

    def add(
        path,
        family,
        group,
        seed,
        kappa,
        lag,
        kind="free",
        shift=0.0,
        probe=None,
        gain=1.0,
    ):
        relative = path.parent.relative_to(root).as_posix()
        context = path.parent.parent.relative_to(root).as_posix()
        provenance = root / context / "provenance.json"
        cfg_file = (
            f"{context}/fresh-provenance.json"
            if (root / context / "fresh-provenance.json").exists()
            else f"{context}/provenance.json"
        )
        sender_file = (
            f"{probe}/sender-events.npz" if probe else f"{relative}/sender-events.npz"
        )
        record = dict(
            id=f"case-{len(cases):03d}",
            family=family,
            group=group,
            input_seed=seed,
            kappa=kappa,
            B_lag_ms=lag,
            kind=kind,
            inhibitory_shift_ms=shift,
            sampling_seed=protocol["sampling_seeds"][
                protocol["input_seeds"].index(seed)
            ],
            trial=f"archive/{relative}",
            context=f"archive/{context}",
            configuration=f"archive/{cfg_file}",
            sender_events=f"archive/{sender_file}",
            gate_source=f"archive/{probe}/spikes.npz" if probe else None,
            gain_scale=gain,
            source_run=json.loads(provenance.read_text())["source_run"],
        )
        _check_causal_files(root, relative, sender_file, context)
        cases.append(record)

    for path in sorted(root.glob("*-conly-coherence/*/coherence.json")):
        row = json.loads(path.read_text())
        add(path, "coherence", row["group"], 188, row["kappa"], row["B_lag_ms"])
    for path in sorted(root.glob("*-coherence-leading-B/B-leading/coherence.json")):
        row = json.loads(path.read_text())
        add(path, "leading", row["group"], 188, 64, row["B_lag_ms"])
    validated = {}
    for path in sorted(root.glob("*-validate-lock-*/probe/lock-validation.json")):
        row = json.loads(path.read_text())
        validated[(row["group"], row["seed"], row["B_lag_ms"])] = (
            path.parent.relative_to(root).as_posix()
        )
        add(path, "validation", row["group"], row["seed"], 64, row["B_lag_ms"])
    for path in sorted(root.glob("*-clock-phase-*/*/clock-phase.json")):
        row = json.loads(path.read_text())
        asynchronous = row["condition"] == "asynchronous"
        add(
            path,
            "phase",
            row["group"],
            188,
            0 if asynchronous else 64,
            0 if asynchronous else 5.5,
            "phase",
            row["gate_shift_ms"],
            row["source_probe"],
        )
    for path in sorted(root.glob("*-validate-clock-*/*/lock-validation.json")):
        row = json.loads(path.read_text())
        probe = validated[(row["group"], row["seed"], 5.5)]
        add(
            path,
            "validation-phase",
            row["group"],
            row["seed"],
            64,
            5.5,
            "phase",
            row["gate_shift_ms"],
            probe,
        )
    for path in sorted(root.glob("*-gain-control-*/*/gain-control.json")):
        row = json.loads(path.read_text())
        add(
            path,
            "gain",
            "delays",
            188,
            64,
            5.5,
            "phase",
            row["gate_shift_ms"],
            "delays-d0-free-conly-coherence/kappa64-Blag5.5",
            row["inhibitory_weight_scale"],
        )
    families = {
        name: sum(c["family"] == name for c in cases)
        for name in {c["family"] for c in cases}
    }
    expected_families = {
        "coherence": 20,
        "leading": 2,
        "validation": 8,
        "phase": 27,
        "validation-phase": 4,
        "gain": 2,
    }
    if families != expected_families:
        raise ValueError(f"Incomplete central causal protocol: {families}")
    inputs = {"original_analysis": reference}
    for key in ("delays", "scrambled_delays", "sender_delays"):
        inputs[key] = source_run(REPO / ".pingstore", previous[key]["source_run"])
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        phase="causal-import",
        inputs=inputs,
        operation="import",
        configuration=protocol,
    ) as run:
        shutil.copytree(root, run.export / "archive")
        refs = run.export / "references"
        refs.mkdir()
        for seed in protocol["input_seeds"]:
            path = (
                inputs["delays"].file("delay-0ms", "spikes.npz")
                if seed == 188
                else root / f"fresh-native-{seed}" / "spikes.npz"
            )
            with np.load(path) as saved:
                np.savez_compressed(
                    refs / f"senders-{seed}.npz", A=saved["A_E"], B=saved["B_E"]
                )
        # Regenerate every distinct published sender train before accepting it.
        cache = {}
        for case in cases:
            key = (case["input_seed"], case["kappa"], case["B_lag_ms"])
            if key not in cache:
                with np.load(refs / f"senders-{key[0]}.npz") as saved:
                    cache[key] = {
                        c: recipe.packet_events(
                            saved[c],
                            0.1,
                            key[1],
                            0 if c == "A" else key[2],
                            c,
                            case["sampling_seed"],
                            protocol,
                        )
                        for c in "AB"
                    }
            with np.load(run.export / case["sender_events"]) as saved:
                for c in "AB":
                    np.testing.assert_array_equal(saved[c], cache[key][c])
        manifest = dict(
            schema="exp179.causal-compute/v1",
            protocol=protocol,
            cases=cases,
            original_analysis=reference.run_id,
            original_sources={
                k: v.run_id for k, v in inputs.items() if k != "original_analysis"
            },
            imported_completion=json.loads((root / "completion.json").read_text()),
            imported_validation=json.loads(
                (root / "evidence-validation.json").read_text()
            ),
        )
        dump(run.export / "causal-suite.json", manifest)
        dump(
            run.export / "timing.json",
            dict(
                total_seconds=perf_counter() - started,
                operation="import; no simulation",
            ),
        )
    print(run.run_id, flush=True)
    return run.run_id


def reproduce_causal(identity, selected=None):
    """Reproduce retained central interventions using native graphs and snapshots."""
    from experiments.exp179.custom.private_history import initial_private_state

    started = perf_counter()
    torch.set_num_threads(1)
    source = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="compute"
    )
    suite = json.loads(source.file("causal-suite.json").read_text())
    protocol = suite["protocol"]
    cases = [c for c in suite["cases"] if selected is None or c["id"] in selected]
    if selected and set(selected) != {c["id"] for c in cases}:
        raise ValueError("Unknown causal case")
    with stage_run(
        REPO,
        recipe.SLUG,
        "compute",
        phase="causal-replay",
        inputs={"causal_evidence": source},
        configuration=protocol,
    ) as run:
        records = []
        for case in cases:
            tick = perf_counter()
            target = run.export / case["id"]
            target.mkdir()
            cfg = json.loads(source.file(case["configuration"]).read_text())[
                "configuration"
            ]
            graph = json.loads(source.file(case["context"], "graph.json").read_text())
            snapshot = NetworkSnapshot.read(
                source.file(case["trial"], "start/snapshot.json")
            )
            parameters = snapshot.load_parameters()
            built = build(
                graph=graph,
                seed=188,
                device="cpu",
                performance=Performance(compile_mode=None),
            )
            with torch.no_grad():
                for key, value in built.model.parameter_map().items():
                    value.copy_(parameters[key])
            checkpoint = target / "weights.pt"
            torch.save(built.model.state_dict(), checkpoint)
            drives, _ = recipe.inputs(cfg, case["input_seed"])
            with np.load(
                source.file("references", f"senders-{case['input_seed']}.npz")
            ) as saved:
                streams = {
                    c: recipe.packet_events(
                        saved[c],
                        cfg["dt_ms"],
                        case["kappa"],
                        0 if c == "A" else case["B_lag_ms"],
                        c,
                        case["sampling_seed"],
                        protocol,
                    )
                    for c in "AB"
                }
            bindings = [
                DenseArrayBinding("X_C", torch.from_numpy(drives["X_C"]).float())
            ]
            for c in "AB":
                bindings.append(
                    DenseArrayBinding(
                        "replay_" + c, torch.from_numpy(streams[c][:, None]).float()
                    )
                )
            runtime = None
            if any(row["id"] == "private_C_0" for row in graph["inputs"]):
                private = source_run(REPO / ".pingstore", case["source_run"])
                with np.load(private.file("private-events.npz")) as saved:
                    events, history = saved["events"], saved["history"]
                q = parameters["private_C_0_to_E.weight"].diag().numpy()
                runtime = initial_private_state(
                    built.model,
                    {"private_C_0": history},
                    {"private_C_0": q},
                    cfg["dt_ms"],
                    cfg["network"]["local"]["I_to_E"]["tau_ms"],
                    cfg["network"]["resting_mv"],
                )
                if case["kind"] == "phase":
                    events = recipe.shifted_events(
                        events,
                        cfg["dt_ms"],
                        protocol["phase_window_ms"],
                        case["inhibitory_shift_ms"],
                    )
                bindings.append(
                    DenseArrayBinding(
                        "private_C_0", torch.from_numpy(events[:, None]).float()
                    )
                )
            if any(row["id"] == "fixed_C_I" for row in graph["inputs"]):
                with np.load(source.file(case["gate_source"])) as saved:
                    gate = saved["C_I"]
                gate = recipe.shifted_events(
                    gate,
                    cfg["dt_ms"],
                    protocol["phase_window_ms"],
                    case["inhibitory_shift_ms"],
                )
                bindings.append(
                    DenseArrayBinding(
                        "fixed_C_I", torch.from_numpy(gate[:, None]).float()
                    )
                )
            recipe.graph_bundle(graph).write(target / "network.bundle", visualise=False)
            result = simulate(
                graph=graph,
                seed=188,
                device="cpu",
                checkpoint=checkpoint,
                runtime_state=runtime,
                input_bindings=tuple(bindings),
                snapshot=SnapshotSpec(target / "start", stage="start", parameters=True),
                performance=Performance(compile_mode=None),
                retain_parameters=False,
                retain_runtime_state=False,
                retain_final_state=False,
            )
            spikes = {
                key.removesuffix("_spikes"): value.detach()
                .cpu()
                .numpy()[:, 0]
                .astype(np.uint8)
                for key, value in result.diagnostics.items()
            }
            with np.load(source.file(case["trial"], "spikes.npz")) as expected:
                for key, value in spikes.items():
                    np.testing.assert_array_equal(
                        value,
                        expected[key],
                        err_msg=f"Causal replay differs: {case['id']}/{key}",
                    )
            np.savez_compressed(target / "spikes.npz", **spikes)
            record = dict(case=case["id"], exact=True, seconds=perf_counter() - tick)
            records.append(record)
            print(record, flush=True)
        dump(
            run.export / "reproduction.json",
            dict(
                source=source.run_id,
                cases=records,
                total_seconds=perf_counter() - started,
            ),
        )
    print(run.run_id, flush=True)
    return run.run_id


def _check_causal_files(root, relative, sender_file, context):
    for file in [
        f"{relative}/spikes.npz",
        f"{relative}/start/snapshot.json",
        sender_file,
        f"{context}/graph.json",
    ]:
        if not (root / file).is_file():
            raise ValueError(f"Missing causal evidence: {file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "delays",
            "scrambled-delays",
            "sender-delays",
            "inhibition-phase",
            "import-causal",
            "causal",
        ],
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.command == "import-causal":
        if not args.archive:
            parser.error("--archive is required")
        import_causal_archive(args.source, args.archive)
        raise SystemExit(0)
    if args.command == "causal":
        reproduce_causal(args.source, args.cases)
        raise SystemExit(0)
    {
        "delays": delays,
        "scrambled-delays": scrambled_delays,
        "sender-delays": sender_delays,
        "inhibition-phase": inhibition_phase_sweep,
    }[args.command](args.source)
