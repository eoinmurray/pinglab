"""Load unpenalised TR02 PING weights and fine-tune the encoder/decoder."""

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = Path(os.environ.get("PINGLAB_DATASET_CACHE", ROOT / ".pingstore/datasets"))
sys.path[:0] = [str(ROOT), str(ROOT / "libraries")]

import numpy as np
import torch
from experiments.exp175 import dataset, recipe
from experiments.exp175.custom.snapshots import capture_selected
from experiments.exp175.custom.streaming import native_spike_counts
from experiments.exp175.custom.transfer import inference_checkpoint
from pingstore.library import Store, source_run, stage_run, utc_now, write_json_atomic
from snnlab import lang, sim


def load_tr02(cfg):
    source = source_run(
        ROOT / ".pingstore", cfg["source_run"], experiment=recipe.SLUG, stage="import"
    )
    original = json.loads(source.file("config.json").read_text())
    if (
        original["training_run_id"],
        original["model"],
        original["fr_reg_upper_strength"],
    ) != ("TR-02", "ping", 0.0):
        raise ValueError("Expected unpenalised TR02 PING")
    cfg.update(
        tau_ampa_ms=original["tau_ampa_ms"],
        tau_gaba_ms=original["tau_gaba_ms"],
        surrogate_slope=original["surrogate_slope"],
        voltage_grad_dampen=original["v_grad_dampen"],
        target_image_file=str(DATASETS / "MNIST/raw/train-images-idx3-ubyte"),
    )
    raw = torch.load(
        source.file("weights.pth"),
        map_location="cpu",
        weights_only=True,
    )
    return source, recipe.initialise(raw, cfg)


def prepare_tr02_input(cfg):
    """Export only the three used TR02 matrices and required source settings."""
    store = Store(ROOT / ".pingstore")
    if (store.runs / cfg["source_run"]).exists():
        source_run(
            store.root, cfg["source_run"], experiment=recipe.SLUG, stage="import"
        )
        print(cfg["source_run"])
        return
    source = source_run(
        store.root, cfg["tr02_run"], experiment="exp022", stage="compute"
    )
    original = json.loads(source.file(cfg["source_cell"], "config.json").read_text())
    raw = torch.load(
        source.file(cfg["source_cell"], "weights.pth"),
        map_location="cpu",
        weights_only=True,
    )
    if (
        original["training_run_id"],
        original["model"],
        original["fr_reg_upper_strength"],
    ) != ("TR-02", "ping", 0.0):
        raise ValueError("Expected unpenalised TR02 PING")
    if any(raw[key].count_nonzero() for key in ("W_ee.1", "W_ii.1")):
        raise ValueError("The omitted frozen recurrent matrices must be zero")
    required = {key: raw[key] for key in ("W_ff.0", "W_ei.1", "W_ie.1")}
    settings = {
        key: original[key]
        for key in (
            "training_run_id",
            "model",
            "fr_reg_upper_strength",
            "tau_ampa_ms",
            "tau_gaba_ms",
            "surrogate_slope",
            "v_grad_dampen",
        )
    }
    settings.update(source_run=source.run_id, source_cell=cfg["source_cell"])
    with tempfile.TemporaryDirectory(prefix="exp175-tr02-") as temporary:
        export = Path(temporary) / "export"
        export.mkdir()
        torch.save(required, export / "weights.pth")
        write_json_atomic(export / "config.json", settings)
        store.insert(
            temporary,
            record=dict(
                id=cfg["source_run"],
                experiment=recipe.SLUG,
                stage="import",
                created_at=utc_now(),
                description="Only the unpenalised TR02 encoder, E/I feedback weights and required settings",
                depends_on=[source.run_id],
            ),
        )
    print(cfg["source_run"])


def verify_parameters(final, initial, *, require_change):
    if set(final) != set(initial):
        raise ValueError("Final parameter membership changed")
    changes = {}
    for key, value in final.items():
        current = torch.as_tensor(value).detach().cpu()
        if not torch.isfinite(current).all() or (current < 0).any():
            raise ValueError(f"Invalid trained parameter: {key}")
        equal = torch.equal(current, initial[key])
        if key in recipe.FROZEN and not equal:
            raise ValueError(f"Frozen attention weight changed: {key}")
        if require_change and key in recipe.TRAINABLE and equal:
            raise ValueError(f"Trainable weight did not change: {key}")
        changes[key] = float((current - initial[key]).square().mean().sqrt())
    return changes


def record_examples(run, bundle, path, arrays, cfg, *, rows=None, checkpoint=None):
    """Retain predetermined validation presentations without quality selection."""
    rows = (
        list(range(cfg["train_images"], cfg["train_images"] + 8))
        if rows is None
        else list(rows)
    )
    binding = replace(
        dataset.binding(path, cfg, "validation"), sample_indices=tuple(rows)
    )
    with native_spike_counts():
        result = sim.simulate(
            bundle=bundle,
            checkpoint=checkpoint
            if checkpoint is not None
            else run.export / "best.checkpoint",
            input_bindings=[binding],
            device=cfg["device"],
            batch_size=1,
            seed=cfg["seed"],
            diagnostics=False,
            performance=sim.Performance(
                compile_mode=cfg["compile_mode"], precision=cfg["precision"]
            ),
            snapshot=sim.SnapshotSpec(
                run.export / "examples-start", stage="start", parameters=True
            ),
            retain_parameters=False,
            retain_final_state=False,
            retain_runtime_state=False,
        )
    a, b, target, cue, phase = [], [], [], [], []
    for row in rows:
        pair, sender, window = dataset.presentation(arrays, row, cfg)
        a.append(arrays["features"][pair[0]])
        b.append(arrays["features"][pair[1]])
        target.append(arrays["features"][row])
        cue.append(sender)
        phase.append(window)
    np.savez_compressed(
        run.export / "reconstructions.npz",
        images_A=np.asarray(a) / 255.0,
        images_B=np.asarray(b) / 255.0,
        targets=np.asarray(target) / 255.0,
        cue=np.asarray(cue),
        phase=np.asarray(phase),
        reconstructed=result.outputs["pixels"].detach().cpu().numpy(),
        counts=result.outputs["counts"].detach().cpu().numpy(),
        digits=arrays["digits"][rows],
        original_ids=arrays["original_ids"][rows],
        source_rows=np.asarray(rows),
    )


def varied_example_rows(arrays):
    """First validation target per digit, cycling A/B and scoring phase."""
    rows = []
    for digit in range(10):
        candidates = arrays["validation_rows"][
            arrays["digits"][arrays["validation_rows"]] == digit
        ]
        if not len(candidates):
            raise ValueError(f"Validation split has no digit {digit}")
        base = int(candidates[0])
        row = base + digit % 4
        if arrays["original_ids"][row] != arrays["original_ids"][base]:
            raise ValueError("Cue variants must share a target identity")
        rows.append(row)
    return rows


def reconstruct_examples(identity, device):
    """Evaluate ten class-balanced examples from the saved Full Relay checkpoint."""
    started = time.perf_counter()
    source = source_run(
        ROOT / ".pingstore", identity, experiment=recipe.SLUG, stage="compute"
    )
    cfg = dict(source.details["execution"]["configuration"])
    if cfg.get("architecture", "relay") != "relay":
        raise ValueError("Varied examples require Full Relay training")
    cfg.update(device=device, threads=1, architecture="relay")
    torch.set_num_threads(cfg["threads"])
    with np.load(source.file("dataset.npz")) as saved:
        arrays = dict(saved)
    rows = varied_example_rows(arrays)
    bundle = lang.load_bundle(source.file("network.bundle"))
    with stage_run(
        ROOT,
        recipe.SLUG,
        "compute",
        inputs={"trained": source},
        configuration=cfg,
        phase="varied-examples",
    ) as run:
        record_examples(
            run,
            bundle,
            source.file("dataset.npz"),
            arrays,
            cfg,
            rows=rows,
            checkpoint=source.file("best.checkpoint"),
        )
        write_json_atomic(
            run.export / "selection.json",
            dict(
                rule="First validation target per digit 0–9; variant digit modulo four; no selection by output quality",
                source_rows=rows,
                digits=list(range(10)),
                checkpoint="best.checkpoint",
                training_updates=0,
            ),
        )
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


def compute(cfg, *, run_id=None):
    started = time.perf_counter()
    if torch.device(cfg["device"]).type == "mps":
        torch.mps.set_per_process_memory_fraction(cfg["mps_memory_fraction"])
    torch.set_num_threads(cfg["threads"])
    source, parameters = load_tr02(cfg)
    pixels, labels, pins = dataset.read_training(DATASETS / "MNIST/raw")
    arrays = dataset.snapshot_arrays(pixels, labels, cfg)
    cfg["dataset_sha256"] = pins
    with stage_run(
        ROOT,
        recipe.SLUG,
        "compute",
        inputs={"tr02": source},
        configuration=cfg,
        run_id=run_id,
    ) as run:
        print(f"Run: {run.directory}", flush=True)
        bundle = recipe.author_network(cfg)
        bundle.write(run.export / "network.bundle", visualise=False)
        bundle.visualise(run.export / "circuit.svg", view="circuit")
        path = run.export / "dataset.npz"
        np.savez_compressed(path, **arrays)
        with native_spike_counts():
            result = sim.train(
                bundle=bundle,
                weights=sim.WeightInitialization(parameters),
                input_bindings=[dataset.binding(path, cfg, "train")],
                validation=sim.ValidationSpec(
                    input_bindings=[dataset.binding(path, cfg, "validation")],
                    encoding_seeds=tuple(range(cfg["validation_draws"])),
                ),
                epochs=cfg["epochs"],
                batch_size=cfg["batch_size"],
                batching=sim.Batching(
                    order="shuffle", microbatch_size=cfg["microbatch_size"]
                ),
                seed=cfg["seed"],
                device=cfg["device"],
                performance=sim.Performance(
                    compile_mode=cfg["compile_mode"], precision=cfg["precision"]
                ),
                training_timing=True,
                diagnostics=False,
                metrics=sim.TrainingMetrics(train="online"),
                checkpoint_selection=sim.CheckpointSelection(
                    metric=sim.SelectionMetric("loss", direction="min"),
                    include_initial=True,
                ),
                save_final_checkpoint=run.export / "final.checkpoint",
                save_selected_checkpoint=run.export / "best.checkpoint",
                snapshot=sim.SnapshotSpec(
                    run.export / "final-training", stage="end", parameters=True
                ),
                retain_final_state=False,
                retain_runtime_state=False,
                on_epoch_end=lambda row: print(
                    f"epoch {row.epoch}, updates {row.updates}", flush=True
                ),
            )
        final = sim.load_training_checkpoint(run.export / "final.checkpoint")
        selected = sim.load_training_checkpoint(run.export / "best.checkpoint")
        changes = verify_parameters(final.parameters, parameters, require_change=True)
        verify_parameters(selected.parameters, parameters, require_change=False)
        counts = result.metrics["batch_counts"]
        if counts["optimizer_updates"] != cfg["epochs"] * math.ceil(
            cfg["train_images"] / cfg["batch_size"]
        ):
            raise ValueError("Incomplete optimiser schedule")
        if counts["examples"] != cfg["epochs"] * cfg["train_images"]:
            raise ValueError("Incomplete unique-target presentation schedule")
        capture_selected(bundle, selected, cfg, run.export / "best-validation")
        record_examples(run, bundle, path, arrays, cfg)
        if cfg["architecture"] == "single":
            evaluate_transfer(run, bundle, selected, path, arrays, cfg)
        write_json_atomic(
            run.export / "metrics.json",
            {
                key: result.metrics[key]
                for key in (
                    "epochs",
                    "batch_counts",
                    "training_timing",
                    "performance",
                    "selection_record",
                )
            },
        )
        write_json_atomic(
            run.export / "checks.json",
            dict(
                final_weight_rms_changes=changes,
                all_frozen_weights_identical=True,
                shared_encoder=True,
                official_test_used=False,
                selected_epoch=int(selected.data_state["epoch"]),
                limitation="TR02 already used this validation split for source selection; not an independent test",
            ),
        )
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


def transfer_parameters(base, selected):
    """Preserve the relay body and copy only the standalone encoder/decoder."""
    result = {name: value.clone() for name, value in base.items()}
    for name in recipe.TRAINABLE:
        value = selected[name].detach().cpu()
        if value.shape != result[name].shape:
            raise ValueError(f"Transfer shape mismatch: {name}")
        result[name] = value.clone()
    for sender in "ABC":
        for role in recipe.LOCAL_ROLES:
            if not torch.equal(
                result[f"{sender}_{role}.weight"], selected[f"A_{role}.weight"].cpu()
            ):
                raise ValueError("Standalone and relay PING bodies differ")
    return result


def windowed_spike_distances(traces, cues, phases, cfg, *, tau_ms=10.0, lag_ms=2.0):
    """Windowed van Rossum distances, preserving the common neuron ordering."""
    dt = cfg["dt_ms"]
    lag = round(lag_ms / dt)
    if tau_ms <= 0 or lag < 0 or not math.isclose(lag * dt, lag_ms):
        raise ValueError(
            "Require a positive timescale and nonnegative timestep-aligned lag"
        )
    steps, batch, cells = traces["C"].shape
    if any(x.shape != (steps, batch, cells) for x in traces.values()):
        raise ValueError("Sender and receiver spike arrays must have matching axes")
    states = np.zeros((3, batch, cells), dtype=np.float64)
    totals = np.zeros((7, batch), dtype=np.float64)
    windows = np.asarray(cfg["window_steps"])[phases]
    decay = np.exp(-dt / tau_ms)
    for step in range(steps):
        states *= decay
        states[0] += traces["C"][step]
        if step >= lag:
            a, b = traces["A"][step - lag], traces["B"][step - lag]
            states[1] += np.where(cues[:, None] == 0, a, b)
            states[2] += np.where(cues[:, None] == 0, b, a)
        mask = (windows[:, 0] <= step) & (step < windows[:, 1])
        c, t, d = states
        values = ((c - t) ** 2, (c - d) ** 2, c * c, t * t, d * d, c * t, c * d)
        for total, value in zip(totals, values, strict=True):
            total += value.sum(1) * mask
    distances = np.sqrt(totals[:2] * dt / tau_ms / cells)
    norms = np.sqrt(totals[2] * totals[3:5])
    cosines = np.divide(totals[5:7], norms, out=np.zeros_like(norms), where=norms > 0)
    return distances, cosines


def record_spike_distances(full_identity, transfer_identity, device):
    """Record both relay cases across the common 400-presentation validation set."""
    started = time.perf_counter()
    store = Store(ROOT / ".pingstore")
    full = source_run(
        store.root, full_identity, experiment=recipe.SLUG, stage="compute"
    )
    transfer = source_run(
        store.root,
        transfer_identity,
        experiment=recipe.SLUG,
        stage="compute",
        phase="retuned-transfer",
    )
    trained = store.get(transfer.details["inputs"]["trained"]["run_id"])
    with np.load(full.file("dataset.npz")) as z:
        arrays = dict(z)
    with np.load(trained.file("dataset.npz")) as z:
        for key in (
            "features",
            "original_ids",
            "digits",
            "variants",
            "validation_rows",
        ):
            np.testing.assert_array_equal(arrays[key], z[key])
    cfgs = [
        dict(r.details["execution"]["configuration"], device=device)
        for r in (full, transfer)
    ]
    for key in (
        "seed",
        "dt_ms",
        "steps",
        "window_steps",
        "contrast_ratio",
        "mean_input_hz",
    ):
        if cfgs[0][key] != cfgs[1][key]:
            raise ValueError(f"Relay cases differ in input or scoring protocol: {key}")
    torch.set_num_threads(1)
    rows = np.arange(cfgs[0]["train_images"], len(arrays["ids"]))
    if len(rows) != 400 or len(np.unique(arrays["original_ids"][rows])) != 100:
        raise ValueError(
            "Expected the existing 100-image, 400-presentation validation set"
        )
    configuration = dict(
        tau_ms=10.0,
        lag_ms=2.0,
        device=device,
        batch_size=40,
        validation_images=100,
        presentations=400,
        encoding_draws=1,
        distance="sqrt(dt/tau * sum_time,sum_neurons((filtered_C-filtered_sender_delayed)^2) / 1024)",
        window="Saved 40-ms attended scoring window; causal filters start at trial time zero",
        scope="Neuron-preserving hidden relay comparison; four dependent cue presentations per validation target, not an independent test set",
    )
    records = []
    with stage_run(
        ROOT,
        recipe.SLUG,
        "compute",
        inputs={"full": full, "transfer": transfer},
        configuration=configuration,
        phase="spike-distances",
    ) as run:
        for (
            case,
            source,
            cfg,
            bundle_name,
            checkpoint_name,
            dataset_source,
            diagram,
        ) in (
            (
                "Full Relay",
                full,
                cfgs[0],
                "network.bundle",
                "best.checkpoint",
                full,
                "circuit.svg",
            ),
            (
                "Single Transfer",
                transfer,
                cfgs[1],
                "relay.bundle",
                "relay-transfer.checkpoint",
                trained,
                "relay-circuit.svg",
            ),
        ):
            local = run.export / case.lower().replace(" ", "-")
            local.mkdir()
            bundle = lang.load_bundle(source.file(bundle_name))
            bundle.write(local / "network.bundle", visualise=False)
            shutil.copyfile(source.file(diagram), local / "circuit.svg")
            for start in range(0, len(rows), 40):
                selected_rows = rows[start : start + 40]
                binding = replace(
                    dataset.binding(
                        dataset_source.file("dataset.npz"), cfg, "validation"
                    ),
                    sample_indices=tuple(int(r) for r in selected_rows),
                )
                with native_spike_counts():
                    result = sim.simulate(
                        bundle=bundle,
                        checkpoint=source.file(checkpoint_name),
                        input_bindings=[binding],
                        seed=cfg["seed"],
                        device=device,
                        batch_size=40,
                        diagnostics=False,
                        retain_outputs=False,
                        recording=sim.RecordingSpec(
                            signals=[
                                sim.SignalRecording(f"{s}_E.spikes") for s in "ABC"
                            ]
                        ),
                        snapshot=sim.SnapshotSpec(
                            local / "simulation-start", stage="start", parameters=True
                        )
                        if start == 0
                        else None,
                        performance=sim.Performance(
                            compile_mode=cfg["compile_mode"], precision=cfg["precision"]
                        ),
                        retain_parameters=False,
                        retain_final_state=False,
                        retain_runtime_state=False,
                    )
                traces = {
                    s: result.recorded_signals[f"{s}_E.spikes"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(bool)
                    for s in "ABC"
                }
                del result
                np.savez_compressed(
                    local / f"spikes-{start:03d}.npz", rows=selected_rows, **traces
                )
                presentations = [
                    dataset.presentation(arrays, int(r), cfg) for r in selected_rows
                ]
                cues = np.array([p[1] for p in presentations])
                phases = np.array([p[2] for p in presentations])
                distances, cosines = windowed_spike_distances(traces, cues, phases, cfg)
                for i, row in enumerate(selected_rows):
                    records.append(
                        dict(
                            case=case,
                            source_row=int(row),
                            original_id=int(arrays["original_ids"][row]),
                            digit=int(arrays["digits"][row]),
                            cue="AB"[cues[i]],
                            phase=int(phases[i]) + 1,
                            target_distance=float(distances[0, i]),
                            distractor_distance=float(distances[1, i]),
                            target_cosine=float(cosines[0, i]),
                            distractor_cosine=float(cosines[1, i]),
                        )
                    )
                del traces
                write_json_atomic(
                    run.export / "distances.json",
                    dict(protocol=configuration, rows=records),
                )
                print(
                    f"{case}: {start + len(selected_rows)}/400 ({time.perf_counter() - started:.1f} s)",
                    flush=True,
                )
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


def record_dynamics(identity, device, duration_ms):
    """Replay the first validation presentation in both displayed relay cases."""
    started = time.perf_counter()
    analysis = source_run(
        ROOT / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    store = Store(ROOT / ".pingstore")
    full = store.get(analysis.details["inputs"]["direct"]["run_id"])
    transfer = store.get(analysis.details["inputs"]["transfer"]["run_id"])
    trained = store.get(transfer.details["inputs"]["trained"]["run_id"])
    with np.load(full.file("dataset.npz")) as saved:
        arrays = dict(saved)
    with np.load(trained.file("dataset.npz")) as saved:
        for key in (
            "features",
            "original_ids",
            "digits",
            "variants",
            "validation_rows",
        ):
            np.testing.assert_array_equal(arrays[key], saved[key])
    row = int(arrays["validation_rows"][0])
    cfg = recipe.dynamics_replay_configuration(
        full.details["execution"]["configuration"], duration_ms, device
    )
    pair, cue, phase = dataset.presentation(arrays, row, cfg)
    selection = dict(
        source_row=row,
        pair_rows=pair,
        digits=arrays["digits"][pair].tolist(),
        original_ids=arrays["original_ids"][pair].tolist(),
        first_high_sender="AB"[cue if phase == 0 else 1 - cue],
        selection="First validation presentation in saved dataset order; no performance selection",
    )
    torch.set_num_threads(1)
    with stage_run(
        ROOT,
        recipe.SLUG,
        "compute",
        inputs={"full": full, "transfer": transfer},
        configuration=dict(
            device=device,
            source_row=row,
            duration_ms=duration_ms,
            switch_ms=cfg["switch_ms"],
            windows_ms=cfg["windows_ms"],
        ),
        phase="dynamics",
    ) as run:
        evidence = dict(selection=selection, cases={})
        for case, source, data_source, bundle_name, checkpoint_name in (
            ("full-relay", full, full, "network.bundle", "best.checkpoint"),
            (
                "single-transfer",
                transfer,
                trained,
                "relay.bundle",
                "relay-transfer.checkpoint",
            ),
        ):
            cfg_case = recipe.dynamics_replay_configuration(
                source.details["execution"]["configuration"], duration_ms, device
            )
            for key in (
                "seed",
                "dt_ms",
                "steps",
                "switch_ms",
                "windows_ms",
                "contrast_ratio",
                "mean_input_hz",
            ):
                if cfg_case[key] != cfg[key]:
                    raise ValueError(f"Unmatched relay input protocol: {key}")
            if dataset.presentation(arrays, row, cfg_case) != (pair, cue, phase):
                raise ValueError("Relay examples use different image presentations")
            local = run.export / case
            local.mkdir()
            bundle = lang.load_bundle(source.file(bundle_name))
            bundle.write(local / "network.bundle", visualise=False)
            shutil.copyfile(
                source.file(
                    "circuit.svg" if case == "full-relay" else "relay-circuit.svg"
                ),
                local / "circuit.svg",
            )
            binding = replace(
                dataset.binding(
                    data_source.file("dataset.npz"), cfg_case, "validation"
                ),
                sample_indices=(row,),
            )
            case_started = time.perf_counter()
            with native_spike_counts():
                result = sim.simulate(
                    bundle=bundle,
                    checkpoint=source.file(checkpoint_name),
                    input_bindings=[binding],
                    seed=cfg_case["seed"],
                    device=device,
                    batch_size=1,
                    diagnostics=False,
                    retain_outputs=False,
                    recording=sim.RecordingSpec(
                        signals=[
                            sim.SignalRecording(f"{s}_{p}.spikes")
                            for s in "ABC"
                            for p in "EI"
                        ]
                    ),
                    snapshot=sim.SnapshotSpec(
                        local / "simulation-start", stage="start", parameters=True
                    ),
                    performance=sim.Performance(
                        compile_mode=cfg_case["compile_mode"],
                        precision=cfg_case["precision"],
                    ),
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
            traces = {
                f"{s}_{p}": result.recorded_signals[f"{s}_{p}.spikes"]
                .detach()
                .cpu()
                .numpy()[:, 0]
                .astype(bool)
                for s in "ABC"
                for p in "EI"
            }
            np.savez_compressed(
                local / "spikes.npz",
                **traces,
                images=arrays["features"][pair].reshape(2, 28, 28) / 255.0,
            )
            evidence["cases"][case] = dict(
                configuration=cfg_case, seconds=time.perf_counter() - case_started
            )
            del result
        write_json_atomic(run.export / "dynamics.json", evidence)
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


def retune_transfer(identity, excitation_gain, device):
    """Paired fixed-weight evaluation after scaling only A/B→C excitation."""
    if not math.isfinite(excitation_gain) or excitation_gain <= 0:
        raise ValueError("Relay excitation gain must be finite and positive")
    started = time.perf_counter()
    source = source_run(
        ROOT / ".pingstore", identity, experiment=recipe.SLUG, stage="compute"
    )
    original = dict(source.details["execution"]["configuration"])
    if original.get("architecture") != "single":
        raise ValueError("Retuning requires a single-PING training source")
    cfg = dict(original, architecture="relay", device=device, threads=1)
    cfg["relay_e_total_us"] *= excitation_gain
    torch.set_num_threads(cfg["threads"])
    selected = sim.load_training_checkpoint(source.file("best.checkpoint"))
    baseline = sim.load_training_checkpoint(source.file("relay-transfer.checkpoint"))
    tuned = {name: value.clone() for name, value in baseline.parameters.items()}
    for sender in "AB":
        tuned[f"{sender}_E_to_C_E.weight"] *= excitation_gain
    changed = {
        name
        for name in tuned
        if not torch.equal(tuned[name], baseline.parameters[name])
    }
    if changed != {"A_E_to_C_E.weight", "B_E_to_C_E.weight"}:
        raise ValueError("Retuning must change only the two excitatory relay matrices")
    for name in recipe.TRAINABLE:
        if not torch.equal(tuned[name], selected.parameters[name]):
            raise ValueError(f"Learned parameter changed: {name}")
    with np.load(source.file("dataset.npz")) as saved:
        arrays = dict(saved)
    rows = np.arange(cfg["train_images"], len(arrays["ids"]))
    pilot_rows = varied_example_rows(arrays)
    pilot_ids = set(arrays["original_ids"][pilot_rows].tolist())
    remaining = np.array(
        [int(arrays["original_ids"][row]) not in pilot_ids for row in rows]
    )
    expected = arrays["features"][rows] / 255.0
    pairs = [dataset.presentation(arrays, int(row), cfg) for row in rows]
    distractors = np.array(
        [arrays["features"][pair[1 - sender]] / 255.0 for pair, sender, _ in pairs]
    )
    with stage_run(
        ROOT,
        recipe.SLUG,
        "compute",
        inputs={"trained": source},
        configuration=cfg,
        phase="retuned-transfer",
    ) as run:
        bundle = recipe.author_network(cfg)
        bundle.write(run.export / "relay.bundle", visualise=False)
        bundle.visualise(run.export / "relay-circuit.svg", view="circuit")
        inference_checkpoint(
            bundle,
            tuned,
            run.export / "relay-transfer.checkpoint",
            seed=cfg["seed"],
            source_epoch=int(selected.data_state["epoch"]),
        )
        outputs, comparison = {}, {}
        for name, network, local, checkpoint in (
            (
                "single",
                lang.load_bundle(source.file("network.bundle")),
                dict(original, device=device),
                source.file("best.checkpoint"),
            ),
            (
                "baseline",
                lang.load_bundle(source.file("relay.bundle")),
                dict(original, architecture="relay", device=device),
                source.file("relay-transfer.checkpoint"),
            ),
            ("relay", bundle, cfg, run.export / "relay-transfer.checkpoint"),
        ):
            tick = time.perf_counter()
            with native_spike_counts():
                result = sim.simulate(
                    bundle=network,
                    checkpoint=checkpoint,
                    input_bindings=[
                        dataset.binding(source.file("dataset.npz"), local, "validation")
                    ],
                    seed=cfg["seed"],
                    device=device,
                    batch_size=10,
                    diagnostics=False,
                    performance=sim.Performance(
                        compile_mode=cfg["compile_mode"], precision=cfg["precision"]
                    ),
                    snapshot=sim.SnapshotSpec(
                        run.export / f"{name}-evaluation-start",
                        stage="start",
                        parameters=True,
                    ),
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
            prediction = result.outputs["pixels"].detach().cpu().numpy()
            if prediction.shape != expected.shape or not np.isfinite(prediction).all():
                raise ValueError("Invalid retuned reconstruction output")
            losses = ((prediction - expected) ** 2).mean(1)
            distractor_losses = ((prediction - distractors) ** 2).mean(1)
            outputs[name] = prediction
            comparison[name] = dict(
                pixel_mse=float(losses.mean()),
                remaining_90_images_mse=float(losses[remaining].mean()),
                pilot_10_images_mse=float(losses[~remaining].mean()),
                target_closer_fraction=float((losses < distractor_losses).mean()),
                mean_output=float(prediction.mean()),
                blank_presentations=int(np.all(prediction == 0, axis=1).sum()),
                seconds=time.perf_counter() - tick,
            )
            print(name, json.dumps(comparison[name]), flush=True)
        np.savez_compressed(
            run.export / "transfer-reconstructions.npz",
            rows=rows,
            original_ids=arrays["original_ids"][rows],
            digits=arrays["digits"][rows],
            images_A=np.array([arrays["features"][p[0][0]] / 255.0 for p in pairs]),
            images_B=np.array([arrays["features"][p[0][1]] / 255.0 for p in pairs]),
            targets=expected,
            cue=np.array([p[1] for p in pairs]),
            phase=np.array([p[2] for p in pairs]),
            **outputs,
        )
        write_json_atomic(
            run.export / "transfer-metrics.json",
            dict(
                comparison=comparison,
                excitation_gain=excitation_gain,
                relay_finetuning_updates=0,
                encoder_decoder_bit_identical=True,
                changed_parameters=sorted(changed),
                protocol="Paired MPS simulate-phase draw; all three conditions use batch 10 and the same inputs",
                validation_images=100,
                presentations=len(rows),
                encoding_draws=1,
                pilot_original_ids=sorted(pilot_ids),
                selection="Gain chosen using ten validation target identities; remaining 90 were not used as tuning targets, but pilot distractors came from the same validation pool. Existing validation split, not an independent test.",
            ),
        )
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


def evaluate_transfer(run, single_bundle, selected, path, arrays, cfg):
    """Paired single-draw validation, without any relay training or selection."""
    started = time.perf_counter()
    relay_cfg = dict(cfg, architecture="relay")
    _, base = load_tr02(relay_cfg)
    transferred = transfer_parameters(base, selected.parameters)
    relay_bundle = recipe.author_network(relay_cfg)
    relay_bundle.write(run.export / "relay.bundle", visualise=False)
    relay_bundle.visualise(run.export / "relay-circuit.svg", view="circuit")
    inference_checkpoint(
        relay_bundle,
        transferred,
        run.export / "relay-transfer.checkpoint",
        seed=cfg["seed"],
        source_epoch=int(selected.data_state["epoch"]),
    )
    rows = np.arange(cfg["train_images"], len(arrays["ids"]))
    expected = arrays["features"][rows] / 255.0
    comparison = {}
    outputs = {}
    for name, bundle, configuration, checkpoint in (
        ("single", single_bundle, cfg, run.export / "best.checkpoint"),
        ("relay", relay_bundle, relay_cfg, run.export / "relay-transfer.checkpoint"),
    ):
        with native_spike_counts():
            result = sim.simulate(
                bundle=bundle,
                checkpoint=checkpoint,
                input_bindings=[dataset.binding(path, configuration, "validation")],
                device=cfg["device"],
                batch_size=cfg["batch_size"],
                seed=cfg["seed"],
                diagnostics=False,
                performance=sim.Performance(
                    compile_mode=cfg["compile_mode"], precision=cfg["precision"]
                ),
                snapshot=sim.SnapshotSpec(
                    run.export / f"{name}-evaluation-start",
                    stage="start",
                    parameters=True,
                ),
                retain_parameters=False,
                retain_final_state=False,
                retain_runtime_state=False,
            )
        prediction = result.outputs["pixels"].detach().cpu().numpy()
        losses = np.mean((prediction - expected) ** 2, axis=1)
        outputs[name] = prediction
        comparison[name] = dict(
            pixel_mse=float(losses.mean()),
            per_digit_mse={
                str(digit): float(losses[arrays["digits"][rows] == digit].mean())
                for digit in range(10)
            },
        )
        print(f"{name} paired validation MSE: {losses.mean():.6f}", flush=True)
    images_a, images_b, cues, phases = [], [], [], []
    for row in rows:
        pair, sender, phase = dataset.presentation(arrays, int(row), relay_cfg)
        images_a.append(arrays["features"][pair[0]] / 255.0)
        images_b.append(arrays["features"][pair[1]] / 255.0)
        cues.append(sender)
        phases.append(phase)
    np.savez_compressed(
        run.export / "transfer-reconstructions.npz",
        rows=rows,
        original_ids=arrays["original_ids"][rows],
        digits=arrays["digits"][rows],
        images_A=np.asarray(images_a),
        images_B=np.asarray(images_b),
        targets=expected,
        cue=np.asarray(cues),
        phase=np.asarray(phases),
        single=outputs["single"],
        relay=outputs["relay"],
    )
    write_json_atomic(
        run.export / "transfer-metrics.json",
        dict(
            comparison=comparison,
            validation_images=cfg["validation_images"],
            presentations=len(rows),
            encoding_draws=1,
            protocol="Paired simulate-phase draw, distinct from three-draw training validation",
            checkpoint_epoch=int(selected.data_state["epoch"]),
            relay_finetuning_updates=0,
            transferred_parameters=list(recipe.TRAINABLE),
            all_relay_frozen_weights_identical=all(
                torch.equal(transferred[k], base[k]) for k in recipe.FROZEN
            ),
            total_seconds=time.perf_counter() - started,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Reserved Pingstore compute identity")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "plan", help="Print the resolved protocol; no files or simulation"
    )
    commands.add_parser(
        "prepare-input", help="Create the small TR02 input export; no simulation"
    )
    reconstructor = commands.add_parser(
        "reconstruct", help="Evaluate ten varied Full Relay examples"
    )
    reconstructor.add_argument("--source", required=True)
    reconstructor.add_argument("--device", default="mps")
    retuner = commands.add_parser(
        "retune-transfer",
        help="Evaluate fixed learned weights with adjusted relay excitation",
    )
    retuner.add_argument("--source", required=True)
    retuner.add_argument("--excitation-gain", type=float, required=True)
    retuner.add_argument("--device", default="mps")
    distances = commands.add_parser(
        "spike-distances", help="Record full validation-set van Rossum distributions"
    )
    distances.add_argument("--full", required=True)
    distances.add_argument("--transfer", required=True)
    distances.add_argument("--device", default="mps")
    dynamics = commands.add_parser(
        "dynamics",
        help="Replay one matched E/I raster and phase example per relay case",
    )
    dynamics.add_argument(
        "--source", required=True, help="Analysis binding both displayed checkpoints"
    )
    dynamics.add_argument("--device", default="mps")
    dynamics.add_argument(
        "--duration-ms",
        type=float,
        default=recipe.dynamics_configuration()["duration_ms"],
    )
    trainer = commands.add_parser(
        "train", help="Explicitly execute training; requires separate authorisation"
    )
    defaults = recipe.configuration()
    trainer.add_argument(
        "--device", default=os.environ.get("SNNLAB_DEVICE", defaults["device"])
    )
    trainer.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("PINGLAB_CPU_THREADS", defaults["threads"])),
    )
    trainer.add_argument("--architecture", choices=("relay", "single"), default="relay")
    trainer.add_argument("--epochs", type=int, default=defaults["epochs"])
    trainer.add_argument("--train-images", type=int, default=defaults["train_images"])
    trainer.add_argument(
        "--validation-images", type=int, default=defaults["validation_images"]
    )
    trainer.add_argument(
        "--duration-ms",
        type=float,
        help="Short pilot: switch halfway; score at 25–45%% and 75–95%%",
    )
    trainer.add_argument(
        "--microbatch-size", type=int, default=defaults["microbatch_size"]
    )
    trainer.add_argument(
        "--compile-mode", choices=("none", "default"), default=defaults["compile_mode"]
    )
    args = parser.parse_args()
    if args.command == "plan":
        print(
            json.dumps(
                dict(
                    configuration=recipe.configuration(),
                    trainable=recipe.TRAINABLE,
                    frozen=recipe.FROZEN,
                    status="Scaffold; not executed",
                ),
                indent=2,
            )
        )
    elif args.command == "prepare-input":
        prepare_tr02_input(recipe.configuration())
    elif args.command == "reconstruct":
        reconstruct_examples(args.source, args.device)
    elif args.command == "retune-transfer":
        retune_transfer(args.source, args.excitation_gain, args.device)
    elif args.command == "spike-distances":
        record_spike_distances(args.full, args.transfer, args.device)
    elif args.command == "dynamics":
        record_dynamics(args.source, args.device, args.duration_ms)
    else:
        timing = (
            {}
            if args.duration_ms is None
            else dict(
                duration_ms=args.duration_ms,
                switch_ms=args.duration_ms / 2,
                windows_ms=(
                    (args.duration_ms * 0.25, args.duration_ms * 0.45),
                    (args.duration_ms * 0.75, args.duration_ms * 0.95),
                ),
            )
        )
        compute(
            recipe.configuration(
                architecture=args.architecture,
                device=args.device,
                threads=args.threads,
                epochs=args.epochs,
                train_images=args.train_images,
                validation_images=args.validation_images,
                microbatch_size=args.microbatch_size,
                compile_mode=None if args.compile_mode == "none" else args.compile_mode,
                **timing,
            ),
            run_id=args.run_id,
        )


if __name__ == "__main__":
    main()
