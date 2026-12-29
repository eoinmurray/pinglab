"""Validate exp022 scientific and execution contracts.

Run with `uv run pytest experiments/exp022/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from snnlab import sim
from snnlab.sim.artifacts.snapshots import SNAPSHOT_SCHEMA

from experiments.exp022.code import compute as exp022
from experiments.exp022.code import evidence, recipe
from experiments.exp022.code.custom import preflight
from experiments.exp022.code.evidence import (
    TrainingBank,
    read_model_history,
    read_model_weights,
)
from libraries.hpc.provenance import (
    Stage,
    file_sha256,
    load_json,
    tree_digest,
    write_json_atomic,
)

BASE_CELLS = recipe.cells_in_resource_tier("all")
STUDENTS = recipe.configuration()["students"]
FITS = sorted(BASE_CELLS + STUDENTS, key=lambda row: row["training_run_id"])

CONCRETE_TIERS = (
    "standard",
    "fine_dt",
    "canonical_coba",
    "canonical_ping",
    "variable_rate",
)


def test_portable_bank_and_transfer_read_the_same_metadata(tmp_path):
    slot = tmp_path / "exp022/data/live"
    slot.mkdir(parents=True)
    run = evidence._new_stage(slot, "compute", {}, {})
    relative = "tr02/off/artificial-i/seeds/42"
    run.details["models"] = {"students/example": {"path": relative}}
    write_json_atomic(run.directory / relative / "config.json", {"seed": 42})
    evidence._write_metadata(run)

    bank = TrainingBank.select(tmp_path, "exp022/live/compute")
    assert bank.unit("students", "example") == run.directory / relative
    assert load_json(bank.file("students/example/config.json")) == {"seed": 42}
    transfer = Stage.select(tmp_path, run.run_id, reference=bank.reference)
    assert transfer.details == bank.details
    analysis = evidence._new_stage(slot, "analyse", {}, {"compute": bank})
    write_json_atomic(analysis.directory / "results.json", {})
    evidence._write_metadata(analysis)
    assert Stage.read(analysis.directory).details["inputs"] == {
        "compute": bank.reference
    }

    changed = load_json(run.directory / "run.json")
    changed["models"]["students/example"]["path"] = "tr02/other"
    write_json_atomic(run.directory / "run.json", changed)
    with pytest.raises(ValueError, match="metadata checksum"):
        transfer.check_unchanged()
    with pytest.raises(ValueError, match="metadata checksum"):
        TrainingBank.read(run.directory)


def test_compiler_limit_covers_short_batches_and_is_scoped(tmp_path, monkeypatch):
    before = torch.compiler.config.recompile_limit

    def inspect(*args, **kwargs):
        assert torch.compiler.config.recompile_limit == recipe.COMPILER_RECOMPILE_LIMIT
        assert torch.compiler.config.recompile_limit > 8
        assert torch.get_float32_matmul_precision() == "highest"
        raise RuntimeError("checked compiler policy")

    monkeypatch.setattr(evidence, "execution_identity", inspect)
    monkeypatch.setattr(recipe, "artificial_configuration", inspect)
    with pytest.raises(RuntimeError, match="checked compiler policy"):
        exp022.train_cell({"settings": {}}, tmp_path / "cell")
    assert torch.compiler.config.recompile_limit == before
    with pytest.raises(RuntimeError, match="checked compiler policy"):
        exp022.train_student(
            None,
            SimpleNamespace(run_id="fixture"),
            {},
            rate_target_hz=None,
            seed=42,
            training_run_id="TR-01",
        )
    assert torch.compiler.config.recompile_limit == before


def test_configuration_is_fresh_and_independent_of_registry_lists(monkeypatch):
    expected = recipe.configuration()
    changed = recipe.configuration()
    rates = [
        row["settings"]["input_rates"]
        for row in changed["cells"]
        if row["training_run_id"] == "TR-06"
    ]
    rates[0].append(-1)
    assert -1 not in rates[1]
    changed["cells"][0]["settings"]["w_in"][0] = -1
    changed["students"][0]["seed"] = -1
    changed["validation_encoder_draws"]["draw_seeds"].clear()
    monkeypatch.setitem(BASE_CELLS[0], "name", "edited")
    monkeypatch.setitem(STUDENTS[0], "epochs", 1)
    assert recipe.configuration() == expected
    assert (
        recipe.cells_in_resource_tier("all")[0]["name"] == expected["cells"][0]["name"]
    )
    assert recipe.training_run_cells("TR-01")[6]["epochs"] == 10


def test_training_grid_preserves_bank_and_training_order():
    definition = recipe.configuration()
    grid = recipe.training_grid(definition)
    assert len(grid) == 111
    assert list(dict.fromkeys(name for name, _ in grid.values())) == [
        row["name"] for row in FITS
    ]
    assert [cell["training_run_id"] for cell in definition["cells"]] == [
        f"TR-{tr:02}"
        for tr, size in ((1, 6), (2, 36), (3, 15), (4, 12), (5, 9), (6, 3))
        for _ in range(size)
    ]
    assert grid["tr02", "1hz", "ping", 42] == (
        "ping__rt1hz__seed42",
        "tr02/1hz/ping/seeds/42",
    )
    for tr, condition, model, seed in grid:
        if model == "artificial-i":
            for parent in ("coba", "ping"):
                assert (tr, condition, parent, seed) in grid
    assert ("tr01", "full-mnist", "artificial-i", 44) in grid


def test_student_defaults_follow_the_base_recipe(monkeypatch):
    monkeypatch.setattr(recipe, "LEARNING_RATE", 0.0007)
    definition = recipe.configuration()
    row = definition["cells"][0]
    assert row["settings"]["lr"] == 0.0007
    for student in definition["students"]:
        cfg = recipe.artificial_configuration(
            training_run_id=student["training_run_id"],
            rate_target_hz=student["rate_target_hz"],
            seed=student["seed"],
        )
        assert cfg["lr"] == row["settings"]["lr"]
        assert cfg["train_images"] + cfg["validation_images"] == student["max_samples"]
        assert cfg["epochs"] == student["epochs"] == 10
        assert cfg["evaluation_schedule"] == "validation_initial_and_each_epoch"
        assert "final_training_draw" not in cfg


def test_registry_has_81_unique_cells_partitioned_once() -> None:
    names = [cell["name"] for cell in BASE_CELLS]
    assert len(names) == len(set(names)) == 81
    tiered = [
        cell["name"]
        for tier in CONCRETE_TIERS
        for cell in recipe.cells_in_resource_tier(tier)
    ]
    assert sorted(tiered) == sorted(names)


def test_tr02_registry_uses_explicit_hz_targets() -> None:
    cells = [cell for cell in BASE_CELLS if cell["training_run_id"] == "TR-02"]
    assert {cell["rate_target_hz"] for cell in cells} == {
        None,
        25.0,
        10.0,
        5.0,
        2.5,
        1.0,
    }
    for cell in cells:
        cfg = recipe.training_settings(cell, 7000, 50)
        assert cfg["fr_reg_upper_target_hz"] == (cell["rate_target_hz"] or 0)
        assert cfg["fr_reg_upper_strength"] == (
            0 if cell["rate_target_hz"] is None else 0.041
        )


def test_coba_damping_covers_all_21_parent_models() -> None:
    parents = [cell for cell in BASE_CELLS if cell["model"] == "coba"]
    expected = {f"coba__canonical__seed{seed}" for seed in recipe.TRAINING_SEEDS} | {
        recipe.cell_name("coba", target, seed)
        for target in recipe.TR02_TARGETS
        for seed in recipe.TRAINING_SEEDS
    }
    assert len(parents) == 21
    assert {cell["name"] for cell in parents} == expected
    assert {(cell["training_run_id"], cell["family"]) for cell in parents} == {
        ("TR-01", "canonical"),
        ("TR-02", "activity_frontier"),
    }
    assert {
        cell["rate_target_hz"] for cell in parents if cell["training_run_id"] == "TR-02"
    } == {
        None,
        25.0,
        10.0,
        5.0,
        2.5,
        1.0,
    }
    for cell in parents:
        cfg = recipe.training_settings(cell, *recipe.cell_samples_epochs(cell))
        assert cfg["v_grad_dampen"] == 1000 and cfg["ei_strength"] == 0


def test_downstream_contract_interface_is_isolated_and_fail_closed() -> None:
    cells = recipe.training_run_cells("TR-06")
    assert len(cells) == 3
    cells[0]["input_rates_hz"].append(999.0)
    assert 999.0 not in recipe.training_run_cell("TR-06", seed=42)["input_rates_hz"]
    with pytest.raises(ValueError, match="unknown exp022 training-run ID"):
        recipe.training_run_cells("TR-99")
    with pytest.raises(ValueError, match="expected one TR-02 cell"):
        recipe.training_run_cell("TR-02", seed=42)


def test_bank_python_identity_stays_inside_environment(
    monkeypatch, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python"
    python.write_text("")
    monkeypatch.setattr(sys, "executable", str(bin_dir / "python3"))
    assert evidence.python_executable() == str(python)


def test_bank_python_identity_normalizes_parent_alias(
    monkeypatch, tmp_path: Path
) -> None:
    real_bin = tmp_path / "real" / "venv" / "bin"
    real_bin.mkdir(parents=True)
    python = real_bin / "python"
    python.write_text("")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "real", target_is_directory=True)
    monkeypatch.setattr(sys, "executable", str(alias / "venv" / "bin" / "python3"))
    assert evidence.python_executable() == str(python)


def test_retained_settings_match_pre_cleanup_recipe():
    # Fingerprints of the 90 retained labels and 21 students in 7eed91c4.
    definition = recipe.configuration()
    settings = {c["name"]: c["settings"] for c in definition["cells"]}
    for label, source in definition["shared_controls"].items():
        settings[label] = settings[source]
    assert (
        evidence.manifest_hash(settings)
        == "259d8f5d8ca6200968a4ea7c85de5bf257055d9109920796026e6f1df36855c7"
    )
    assert (
        evidence.manifest_hash(definition["students"])
        == "acae6aa65bc2e796c808555b4cfc64458fdc58a17b850d7dec53723382b291ce"
    )


def test_shared_sweep_selection():
    assert len(exp022.selected_tasks(SimpleNamespace())) == 102
    for seed in recipe.TRAINING_SEEDS:
        baseline = {f"ping__off__seed{seed}": f"tr02/no-penalty/ping/seeds/{seed}"}
        for tr, condition in (
            ("tr03", "tau-gaba-6ms"),
            ("tr04", "dt-0.1ms"),
            ("tr05", "frozen-ping"),
        ):
            args = SimpleNamespace(tr=tr, condition=condition, seed=seed)
            assert exp022.selected_tasks(args) == baseline
    with pytest.raises(ValueError, match="No matching"):
        exp022.selected_tasks(SimpleNamespace(tr="tr07"))


def test_reject_invalid_controls():
    definition = recipe.configuration()
    label = "ping__tg6__seed42"
    for wrong in (label, "missing", "ping__off__seed43"):
        definition["shared_controls"][label] = wrong
        with pytest.raises(ValueError, match="shared controls"):
            recipe.training_paths(definition)
    definition = recipe.configuration()
    source = next(c for c in definition["cells"] if c["name"] == "ping__off__seed42")
    source["settings"]["lr"] *= 2
    with pytest.raises(ValueError, match="shared control settings"):
        recipe.training_paths(definition)


def test_all_resolved_settings_keep_family_contract():
    for cell in BASE_CELLS:
        cfg = recipe.training_settings(cell, *recipe.cell_samples_epochs(cell))
        assert cfg["epochs"] == 50 and cfg["seed"] == cell["seed"]
        assert cfg["dt"] == cell["dt_ms"] and cfg["tau_gaba_ms"] == cell["tau_gaba"]
        assert (
            cfg["n_hidden"] == 1024 and cfg["n_inh"] == 256 and cfg["input_rate"] == 25
        )
        assert cfg["weight_decay"] == 0 and cfg["dales_law"] is True
        assert cfg["v_grad_dampen"] == 1000
        if cell["model"] == "coba":
            assert cfg["ei_strength"] == 0
        if cell["family"] == "variable_rate":
            assert cfg["readout_mode"] == "spike-count"
            assert tuple(cfg["input_rates"]) == recipe.VARIABLE_RATE_TRAINING_RATES_HZ


def test_frozen_manifest_keeps_every_production_setting(tmp_path):
    cells, _ = evidence._manifest_registry("all")
    for cell in cells:
        row = evidence._manifest_row(tmp_path, cell, "runtime")
        assert dict(row["parameters"]["settings"]) == dict(
            cell["settings"], execution_digest="runtime"
        )


def test_cuda_policy_for_base_models_and_students():
    cfg = recipe.artificial_configuration(device="cuda")
    for policy in (
        exp022.base_performance("cuda:0", dt_ms=0.1),
        exp022.base_performance("cuda:0", dt_ms=0.05),
        exp022.student_performance(cfg),
    ):
        assert policy.compile_mode == "default"
        assert policy.cuda_graphs == "auto"
        assert policy.precision == "highest"
    assert exp022.base_performance("cuda", dt_ms=0.1).fused_optimizer == "off"
    assert cfg["microbatch_size"] is None
    for cell in BASE_CELLS:
        settings = recipe.training_settings(cell, *recipe.cell_samples_epochs(cell))
        assert settings["batch_size"] == 256
        policy = exp022.base_performance("cuda", dt_ms=settings["dt"])
        assert policy.dataset_prefetch == (
            0 if recipe.cell_resource_tier(cell) == "fine_dt" else 1
        )


def test_fine_timestep_keeps_the_partial_batch_and_one_update_per_batch():
    cell = recipe.cells_in_resource_tier("fine_dt")[0]
    cfg = recipe.training_settings(cell, *recipe.cell_samples_epochs(cell))
    cfg["dataset_split"] = {"optimizer_train_samples": 6300}
    # Each epoch ends with a single 156-image batch.
    counts = {
        "effective_batch_size": 256,
        "microbatch_size": 256,
        "examples": 50 * 6300,
        "optimizer_updates": 50 * 25,
        "microbatches": 50 * 25,
    }
    exp022.require_batch_schedule(cfg, counts)
    for key, value in counts.items():
        with pytest.raises(ValueError, match="batch schedule"):
            exp022.require_batch_schedule(cfg, {**counts, key: value - 1})


def test_validator_rejects_each_resolved_scientific_config_mismatch(
    tmp_path: Path,
) -> None:
    cell = recipe.training_run_cells("TR-06")[0]
    samples, epochs = 100, 2
    args = recipe.training_settings(cell, samples, epochs)
    row = {
        "name": cell["name"],
        "training_run_id": cell["training_run_id"],
        "resource_tier": "variable_rate",
        "output_directory": str(tmp_path / "cells" / cell["name"]),
        "parameters": evidence.resolved_parameters(cell, args),
    }
    directory = _write_valid_cell(row)
    expected = dict(row["parameters"]["settings"])
    original = json.loads((directory / "config.json").read_text())
    for key, value in expected.items():
        mutated = dict(original)
        if isinstance(value, bool):
            mutated[key] = not value
        elif isinstance(value, (int, float)):
            mutated[key] = value + 1
        elif isinstance(value, list):
            mutated[key] = [*value, "mismatch"]
        else:
            mutated[key] = f"{value}-mismatch"
        (directory / "config.json").write_text(json.dumps(mutated))
        result = evidence.validate_cell(row, load_checkpoint=False)
        assert not result["valid"], key
        assert any(f"config {key} mismatch" in reason for reason in result["reasons"])
        (directory / "config.json").write_text(json.dumps(original))


def _manifest_cell(tmp_path, *, epochs=2, samples=100):
    cell = recipe.training_run_cells("TR-06")[0]
    return {
        "name": cell["name"],
        "training_run_id": "TR-06",
        "resource_tier": "variable_rate",
        "output_directory": str(tmp_path / "cells" / cell["name"]),
        "parameters": evidence.resolved_parameters(
            cell, recipe.training_settings(cell, samples, epochs)
        ),
    }


def _write_valid_cell(row: dict) -> Path:
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True, exist_ok=True)
    expected = dict(row["parameters"]["settings"])
    identity = {
        "training_cell_name": row["name"],
        "training_run_id": row["training_run_id"],
        "bank_resolved_parameters": row["parameters"],
    }
    config = dict(expected, **identity, microbatch_size=None)
    write_json_atomic(directory / "config.json", config)
    epochs = expected["epochs"]
    samples = round(expected["max_samples"] * (1 - recipe.VALIDATION_FRACTION))
    state = {
        "W_ff.0": torch.ones(784, 1024),
        "W_ff.1": torch.ones(1024, 10),
        "W_ei.1": torch.ones(1024, 256),
        "W_ie.1": torch.ones(256, 1024),
        "W_ee.1": torch.zeros(1024, 1024),
        "W_ii.1": torch.zeros(256, 256),
    }
    torch.save(state, directory / "weights.pth")
    torch.save(
        {**state, "W_ff.1": torch.full((1024, 10), 2.0)},
        directory / "weights_final.pth",
    )
    checkpoints = {
        "best_validation": {
            "filename": "weights.pth",
            "epoch": 1,
            "sha256": file_sha256(directory / "weights.pth"),
        },
        "final_epoch": {
            "filename": "weights_final.pth",
            "epoch": epochs,
            "sha256": file_sha256(directory / "weights_final.pth"),
        },
    }
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                **identity,
                "config": config,
                "best_epoch": 1,
                "checkpoints": checkpoints,
                "epochs": [
                    {"epoch": i, "samples": samples} for i in range(1, epochs + 1)
                ],
            }
        )
    )
    return directory


def test_checkpoint_writer_preserves_roles_and_tensor_bits(tmp_path):
    selected = {"W_ff.0": torch.tensor([[0.0, -0.0]]), "W_ee.1": torch.zeros(12, 12)}
    final = {"W_ff.0": torch.tensor([[0.0, 1e-38]]), "W_ee.1": torch.zeros(12, 12)}
    records = evidence.save_checkpoints(
        tmp_path, best_epoch=7, selected=selected, epochs=50, final=final
    )
    write_json_atomic(
        tmp_path / "metrics.json",
        {
            "training_cell_name": "example",
            "best_epoch": 7,
            "config": {"epochs": 50},
            "checkpoints": records,
        },
    )
    for role, filename, epoch, state in (
        ("best_validation", "weights.pth", 7, selected),
        ("final_epoch", "weights_final.pth", 50, final),
    ):
        pin = evidence.resolve_checkpoint(tmp_path, role)
        assert pin["path"] == tmp_path / filename and pin["epoch"] == epoch
        restored = torch.load(pin["path"], map_location="cpu", weights_only=True)
        _assert_same_bits(restored, state)
        assert restored["W_ee.1"].untyped_storage().nbytes() == 4
        assert restored["W_ff.0"].is_contiguous()
    with pytest.raises(ValueError, match="FP32"):
        evidence.save_checkpoints(
            tmp_path,
            best_epoch=1,
            selected={"W_ff.0": torch.ones(1, 1).bfloat16()},
            epochs=2,
            final=final,
        )


def _assert_same_bits(restored, original):
    assert restored.keys() == original.keys()
    for name, value in original.items():
        assert restored[name].dtype == value.dtype == torch.float32
        assert torch.equal(
            restored[name].contiguous().view(torch.int32),
            value.contiguous().view(torch.int32),
        )


def _save_snapshot(directory, bundle, parameters, *, stage="end"):
    snapshot = sim.RunSnapshot(
        {
            "schema": SNAPSHOT_SCHEMA,
            "kind": "train",
            "stage": stage,
            "network": bundle.graph,
            "graph_digest": bundle.manifest["graph_digest"],
            "execution": {},
        },
        parameters,
    )
    sim.write_run_snapshot(directory / stage, snapshot)
    return snapshot


def _check_export(directory, identity, payload, expected):
    evidence._write_model(directory, identity, *payload)
    assert {p.name for p in directory.iterdir()} == {
        "config.json",
        "weights.pt",
        "history.csv",
    }
    config = load_json(directory / "config.json")
    states = read_model_weights(directory, config)
    for role, original in expected.items():
        _assert_same_bits(states[role], original)
    return read_model_history(directory, config)


def _export_parent(root, cell, kind, execution):
    """Build distinct selected and final checkpoints without running the network."""
    source = root / "native" / kind
    source.mkdir(parents=True)
    settings = cell["settings"]
    bundle = recipe.author_network(settings)
    final = exp022.initial_draws(settings)
    final["input_to_E.weight"][0, 0] = 0.125
    selected = {**final, "input_to_E.weight": final["input_to_E.weight"] + 1}
    states = {
        "best_validation": evidence.export_tensors(selected, settings),
        "final_epoch": evidence.export_tensors(final, settings),
    }
    epochs = settings["epochs"]
    evidence.save_checkpoints(
        source,
        best_epoch=1,
        selected=states["best_validation"],
        epochs=epochs,
        final=states["final_epoch"],
    )
    for stage, params in (("training", final), ("best-validation", selected)):
        evidence.save_bundle(bundle, source / stage / "network.bundle")
        _save_snapshot(source / stage, bundle, params)
    with pytest.raises(FileExistsError):
        evidence.save_bundle(bundle, source / "training/network.bundle")
    config = dict(
        settings,
        dataset_split={"official_test_used_during_training": False},
        validation_encoder_draws=recipe.validation_protocol(),
        graph_digest=bundle.manifest["graph_digest"],
        realized_presentation_duration_ms=settings["t_ms"],
    )
    write_json_atomic(source / "config.json", config)
    rows = [
        {
            "epoch": i,
            "train_loss": 1,
            "val_loss": i / 100,
            "val_accuracy_pct": 81.0,
            "val_e_hz": 2.0,
            "val_i_hz": 1.0,
            "grad_norm": 0.25,
        }
        for i in range(1, epochs + 1)
    ]
    write_json_atomic(
        source / "metrics.json",
        dict(
            execution,
            config=config,
            best_epoch=1,
            total_elapsed_s=1,
            epochs=rows,
        ),
    )
    directory = root / "portable" / kind
    history = _check_export(
        directory,
        {"name": cell["name"], "model": kind},
        evidence._base_payload(source, cell),
        states,
    )
    assert history == rows
    return directory, config, final


def _student_checkpoints(source, student, initial, cfg):
    """Write two genuine SNNLab checkpoints with distinct synthetic trainable weights."""
    updates = (cfg["train_images"] + cfg["batch_size"] - 1) // cfg["batch_size"]
    checkpoints = {}
    for name, epoch in (("best", 4), ("final", cfg["epochs"])):
        params = {
            k: v + epoch if k in recipe.ARTIFICIAL_TRAINABLE else v
            for k, v in initial.items()
        }
        checkpoints[name] = sim.TrainingCheckpoint(
            graph_digest=student.manifest["graph_digest"],
            training_digest="fixture",
            completed_updates=epoch * updates,
            data_state={"epoch": epoch, "batch": 0},
            execution_protocol={},
            initialization={},
            parameters=params,
            optimizer_state={},
            rng_state=torch.get_rng_state(),
        )
        sim.save_training_checkpoint(source / f"{name}.checkpoint", checkpoints[name])
    end = _save_snapshot(source / "training", student, checkpoints["final"].parameters)
    evidence.save_selected_snapshot(
        SimpleNamespace(
            selected_checkpoint=checkpoints["best"], snapshots={"end": end}
        ),
        source / "best-validation",
    )
    assert not end.metadata["execution"]
    selected = load_json(source / "best-validation/end/snapshot.json")
    assert selected["execution"] == {
        "role": "best_validation",
        "completed_updates": 4 * updates,
        "selected_epoch": 4,
    }
    return {
        "best_validation": checkpoints["best"].parameters,
        "final_epoch": checkpoints["final"].parameters,
    }


def _student_metrics(cfg, execution):
    count = cfg["train_images"] + cfg["validation_images"]
    return dict(
        execution,
        training_seconds=1,
        selection_record={"epoch": 4},
        calibration={
            "images": count,
            "max_mean_error": 0,
            "max_sd_error": 0,
            "poisson_rate_hz": evidence.rate_summary(np.ones((count, 1)), cfg),
        },
        epochs=[
            {
                "epoch": i,
                "validation_accuracy": 0.81,
                "validation_cross_entropies": {"objective[0]": abs(i - 4)},
                "observations": {"validation": {"population_rates_hz": {"E": 2}}},
            }
            for i in range(cfg["epochs"] + 1)
        ],
    )


@pytest.mark.parametrize("run_id", ["TR-01", "TR-02"])
def test_portable_parent_and_student_weights(tmp_path, monkeypatch, run_id):
    """Round-trip tiny native artifacts for a matched trio, with synthetic metrics."""

    def forbidden(*args, **kwargs):
        pytest.fail("Storage tests must not run a network")

    monkeypatch.setattr(sim, "train", forbidden)
    monkeypatch.setattr(sim, "simulate", forbidden)
    monkeypatch.setattr(sim.GraphExecutor, "forward", forbidden)
    for name, size in (
        ("N_INPUT", 8),
        ("N_EXCITATORY", 4),
        ("N_INHIBITORY", 2),
        ("N_OUTPUT", 3),
    ):
        monkeypatch.setattr(recipe, name, size)
    execution = {
        "precision": {
            "requested": "highest",
            "observed": [
                {
                    "device": "cuda",
                    "policy": "highest",
                    "matmul": "highest",
                    "autocast": "off",
                }
            ],
        },
        "performance": {
            "resolved": {
                "device": "cuda",
                "compile_mode": "default",
                "cuda_graphs": "auto",
            }
        },
    }
    cfg = recipe.artificial_configuration(training_run_id=run_id, device="cuda")
    cells = {c["name"]: c for c in recipe.configuration()["cells"]}
    parents, configs, final = {}, {}, {}
    for kind in ("ping", "coba"):
        parents[kind], configs[kind], final[kind] = _export_parent(
            tmp_path, cells[cfg[kind + "_cell"]], kind, execution
        )
    cfg.update(
        source_configurations=configs,
        dataset_sha256={"pixels": "fixture", "labels": "fixture"},
    )
    source = tmp_path / "native/student"
    source.mkdir()
    student = recipe.artificial_author_network(cfg)
    teacher = recipe.artificial_author_network(cfg, teacher=True)
    evidence.save_bundle(student, source / "network.bundle")
    evidence.save_bundle(teacher, source / "teacher.bundle")
    _save_snapshot(source / "teacher", teacher, final["ping"], stage="start")
    initial = {**final["coba"], "artificial_to_E.weight": torch.ones(1, cfg["n_e"])}
    _save_snapshot(source / "training", student, initial, stage="start")

    expected = _student_checkpoints(source, student, initial, cfg)
    metrics = _student_metrics(cfg, execution)
    write_json_atomic(source / "native-metrics.json", metrics)
    directory = tmp_path / "portable/artificial-i"
    history = _check_export(
        directory,
        {"model": "artificial-i"},
        evidence._student_payload(source, cfg, execution, parents),
        expected,
    )
    assert [row["epoch"] for row in history] == list(range(11))
    assert all(
        r["val_i_hz"] is r["train_loss"] is r["grad_norm"] is None for r in history
    )
    config = load_json(directory / "config.json")
    assert config["calibration"] == metrics["calibration"]
    for kind, parent in parents.items():
        pin = load_json(parent / "config.json")["checkpoints"]["final_epoch"]
        assert config["parents"][kind] == dict(
            pin, name=cfg[kind + "_cell"], role="final_epoch"
        )
    with pytest.raises(ValueError, match="Cannot reconstruct"):
        evidence._check_graph(source / "teacher.bundle", student)
    with pytest.raises(ValueError, match="Unexpected ping parent"):
        evidence._student_payload(
            source, cfg, execution, dict(parents, ping=parents["coba"])
        )
    states = read_model_weights(directory, config)
    states["final_epoch"]["input_to_E.weight"][0, 0] += 1
    torch.save(states, directory / "weights.pt")
    with pytest.raises(ValueError, match="Changed weights file"):
        read_model_weights(directory, config)
    config["weights_sha256"] = file_sha256(directory / "weights.pt")
    with pytest.raises(ValueError, match="Changed final_epoch"):
        read_model_weights(directory, config)


def test_compact_history_keeps_an_epoch_zero_winner(tmp_path):
    directory = tmp_path / "student"
    states = {
        name: {"weight": torch.ones(1, 1)}
        for name in ("best_validation", "final_epoch")
    }
    rows = [(epoch, None, 1.0, 85.0, 0.0, None, None) for epoch in range(11)]
    evidence._write_model(
        directory,
        {"model": "artificial-i"},
        {"settings": {"epochs": 10}},
        rows,
        states,
        0,
    )
    config = load_json(directory / "config.json")
    path = directory / "history.csv"
    history = path.read_text()
    assert history.splitlines()[1] == "0,,1.0,85.0,0.0,,"
    for changed in (
        history.replace("0,,1.0", "0,0,1.0", 1),
        history.replace("85.0", "nan", 1),
        history.replace("85.0", "84.0", 1),
        history.replace("0.0,,", "0.0,", 1),
        history.replace("0,,1.0", "1,,1.0", 1),
    ):
        path.write_text(changed)
        with pytest.raises(ValueError):
            read_model_history(directory, config)


def test_validator_states_and_valid_checkpoint(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    assert evidence.validate_cell(row)["state"] == "missing"
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    assert evidence.validate_cell(row)["state"] == "partial"
    directory.rename(tmp_path / "discarded")
    _write_valid_cell(row)
    assert evidence.validate_cell(row) == {
        "valid": True,
        "state": "complete",
        "reasons": [],
    }


def test_validator_recognizes_w_ff_readout_without_named_output_key(
    tmp_path: Path,
) -> None:
    row = _manifest_cell(tmp_path)
    directory = _write_valid_cell(row)
    checkpoint = torch.load(
        directory / "weights.pth", map_location="cpu", weights_only=True
    )
    assert "b_out" not in checkpoint
    torch.save(checkpoint, directory / "weights.pth")
    metrics = json.loads((directory / "metrics.json").read_text())
    metrics["checkpoints"]["best_validation"]["sha256"] = file_sha256(
        directory / "weights.pth"
    )
    (directory / "metrics.json").write_text(json.dumps(metrics))
    assert evidence.validate_cell(row) == {
        "valid": True,
        "state": "complete",
        "reasons": [],
    }


def test_validator_rejects_corrupt_mismatched_and_short_history(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    directory = _write_valid_cell(row)
    (directory / "weights.pth").write_bytes(b"not a checkpoint")
    assert any(
        "checkpoint load failed" in reason
        for reason in evidence.validate_cell(row)["reasons"]
    )
    _write_valid_cell(row)
    config = json.loads((directory / "config.json").read_text())
    config["seed"] = 44
    (directory / "config.json").write_text(json.dumps(config))
    assert any(
        "seed mismatch" in reason for reason in evidence.validate_cell(row)["reasons"]
    )
    config["seed"] = 42
    (directory / "config.json").write_text(json.dumps(config))
    metrics = load_json(directory / "metrics.json")
    metrics["epochs"].pop()
    write_json_atomic(directory / "metrics.json", metrics)
    assert any("epoch 2" in reason for reason in evidence.validate_cell(row)["reasons"])


def test_preserve_partial_never_overwrites(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    (directory / "broken.txt").write_text("evidence")
    preserved = evidence.preserve_partial(directory)
    assert (
        preserved is not None and (preserved / "broken.txt").read_text() == "evidence"
    )
    assert not directory.exists()


def _fake_native_attempt(tmp_path, monkeypatch):
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    monkeypatch.setattr(evidence, "checked_bank_manifest", lambda _: manifest)
    monkeypatch.setattr(evidence, "_gpu_metadata", dict)
    monkeypatch.setattr(exp022.sim.NetworkSnapshot, "read", lambda *a, **k: None)

    def fake_train(spec, directory):
        assert spec["settings"] == row["parameters"]["settings"]
        _write_valid_cell(dict(row, output_directory=str(directory)))
        cfg = load_json(directory / "config.json")
        cfg.update(
            executor="snnlab.sim.train",
            graph_digest="fixture",
            precision="highest",
            validation_encoder_draws=recipe.validation_protocol(),
        )
        write_json_atomic(directory / "config.json", cfg)
        metrics = load_json(directory / "metrics.json")
        metrics["precision"] = {
            "requested": "highest",
            "observed": [
                {
                    "device": "cuda",
                    "policy": "highest",
                    "matmul": "highest",
                    "autocast": "off",
                }
            ],
        }
        write_json_atomic(directory / "metrics.json", metrics)
        for stage in ("training", "best-validation"):
            for f in ("network.bundle/manifest.json", "end/snapshot.json"):
                write_json_atomic(directory / stage / f, {"graph_digest": "fixture"})

    monkeypatch.setattr(exp022, "train_cell", fake_train)
    assert exp022._train_bank_cell(tmp_path / "bank.json", row["name"]) == 0
    return manifest, row


def test_status_identifies_retry_cells(tmp_path, monkeypatch):
    manifest, row = _fake_native_attempt(tmp_path, monkeypatch)
    manifest["cells"].append(
        dict(row, name="missing", output_directory=str(tmp_path / "cells/missing"))
    )
    status = evidence.summarize_status(manifest)
    assert status["counts"] == {"complete": 1, "missing": 1}
    assert status["retry_cells"] == ["missing"]


def test_bank_worker_does_not_touch_valid_cell(tmp_path, monkeypatch):
    manifest, row = _fake_native_attempt(tmp_path, monkeypatch)
    directory = Path(row["output_directory"])
    before = tree_digest(directory)
    monkeypatch.setattr(
        exp022, "train_cell", lambda *a: pytest.fail("duplicate training")
    )
    assert exp022._train_bank_cell(tmp_path / "bank.json", row["name"]) == 0
    assert tree_digest(directory) == before
    # Crash after directory rename but before the success status was recorded.
    status = evidence.status_path(manifest, row["name"])
    status.unlink()
    assert evidence.summarize_status(manifest)["retry_cells"] == [row["name"]]
    assert exp022._train_bank_cell(tmp_path / "bank.json", row["name"]) == 0
    assert tree_digest(directory) == before
    assert evidence.completed_result(manifest, row) == load_json(status)
    # Crash after sealing the attempt but before promotion.
    attempt_id = load_json(status)["attempt_id"]
    directory.rename(tmp_path / "attempts" / row["name"] / attempt_id / row["name"])
    status.unlink()
    assert exp022._train_bank_cell(tmp_path / "bank.json", row["name"]) == 0
    assert tree_digest(directory) == before
    (directory / "weights_final.pth").write_bytes(b"corrupt")
    assert not evidence.result_status(manifest, row)["valid"]
    with pytest.raises(ValueError, match="payload"):
        evidence.completed_result(manifest, row)


def _attempt_manifest(tmp_path: Path, row: dict) -> dict:
    return {
        "compute_run_id": "exp022-test-compute",
        "bank_id": "test",
        "manifest_sha256": "abc",
        "repository": {"commit": "deadbeef", "dirty": False},
        "bank_root": str(tmp_path),
        "cells": [row],
    }


def test_running_cell_is_reported_and_excluded_from_retry(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    record, lock = evidence.acquire_attempt(manifest, row)
    status = evidence.summarize_status(manifest, load_checkpoint=False)
    assert status["cells"][0]["state"] == "running"
    assert status["retry_cells"] == []
    evidence.status_path(manifest, row["name"]).unlink()
    lock_only_status = evidence.summarize_status(manifest, load_checkpoint=False)
    assert lock_only_status["cells"][0]["state"] == "running"
    assert lock_only_status["retry_cells"] == []
    evidence.release_attempt(lock, record["attempt_id"])


def test_slurm_attempt_waits_for_explicit_recovery(tmp_path, monkeypatch):
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    record, lock = evidence.acquire_attempt(manifest, row)
    record["pid"] = 999_999_999
    write_json_atomic(evidence.status_path(manifest, row["name"]), record)

    def unexpected_query(*args, **kwargs):
        pytest.fail("Bank status must not query Slurm for individual jobs")

    monkeypatch.setattr(evidence.subprocess, "run", unexpected_query)
    status = evidence.summarize_status(manifest, load_checkpoint=False)
    assert status["cells"][0]["state"] == "running"
    assert status["retry_cells"] == status["recoverable_cells"] == []
    with pytest.raises(RuntimeError, match="unresolved Slurm attempt lock"):
        evidence.acquire_attempt(manifest, row)
    assert lock.exists()


def test_duplicate_attempt_cannot_move_live_output(tmp_path: Path, monkeypatch) -> None:
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    record, lock = evidence.acquire_attempt(manifest, row)
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    live_file = directory / "live.txt"
    live_file.write_text("still writing")
    monkeypatch.setattr(evidence, "checked_bank_manifest", lambda _path: manifest)
    with pytest.raises(RuntimeError, match="active attempt"):
        exp022._train_bank_cell(tmp_path / "bank.json", row["name"])
    assert live_file.read_text() == "still writing"
    assert not (tmp_path / "failed").exists()
    evidence.release_attempt(lock, record["attempt_id"])


def test_stale_attempt_requires_explicit_recovery(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    record, lock = evidence.acquire_attempt(manifest, row)
    status_file = evidence.status_path(manifest, row["name"])
    stale = json.loads(status_file.read_text())
    stale["pid"] = 999_999_999
    write_json_atomic(status_file, stale)
    status = evidence.summarize_status(manifest, load_checkpoint=False)
    assert status["cells"][0]["state"] == "stale"
    assert status["retry_cells"] == []
    assert status["recoverable_cells"] == [row["name"]]
    with pytest.raises(RuntimeError, match="stale attempt lock"):
        evidence.acquire_attempt(manifest, row)
    evidence.release_attempt(lock, "different owner")
    assert lock.exists()
    evidence.release_attempt(lock, record["attempt_id"])
    recovered, recovered_lock = evidence.acquire_attempt(manifest, row)
    assert recovered["previous_attempt"] == stale
    assert recovered["attempt_id"] != record["attempt_id"]
    evidence.release_attempt(recovered_lock, recovered["attempt_id"])


def test_failed_native_training_without_metrics_records_failure(tmp_path, monkeypatch):
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    monkeypatch.setattr(evidence, "checked_bank_manifest", lambda _: manifest)
    monkeypatch.setattr(evidence, "_gpu_metadata", lambda: {"available": False})

    def fail(*args):
        raise RuntimeError("native training failed")

    monkeypatch.setattr(exp022, "train_cell", fail)
    with pytest.raises(RuntimeError, match="native training failed"):
        exp022._train_bank_cell(tmp_path / "bank.json", row["name"])
    assert (
        json.loads(evidence.status_path(manifest, row["name"]).read_text())["state"]
        == "failed"
    )


def test_preserve_partial_avoids_timestamp_collision(
    tmp_path: Path, monkeypatch
) -> None:
    row = _manifest_cell(tmp_path)
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    (directory / "evidence").write_text("new")
    monkeypatch.setattr(evidence, "utc_now", lambda: "2026-08-11T00:00:00+00:00")
    occupied = tmp_path / "failed" / row["name"] / "2026-08-11T00-00-00+00-00"
    occupied.mkdir(parents=True)
    preserved = evidence.preserve_partial(directory)
    assert preserved is not None
    assert preserved.name.endswith("-1")
    assert (preserved / "evidence").read_text() == "new"


def _write_checked_manifest(
    tmp_path: Path, monkeypatch, tier: str = "variable_rate"
) -> Path:
    monkeypatch.setattr(evidence, "git_identity", lambda _repo: ("deadbeef", False))
    monkeypatch.setattr(
        evidence,
        "lock_identity",
        lambda _repo: {"path": "uv.lock", "sha256": "lock"},
    )
    monkeypatch.setattr(evidence, "execution_identity", lambda: {"fixture": True})
    payload = evidence.create_manifest(
        repo=evidence.REPO,
        bank_root=tmp_path,
        bank_id="checked",
        selection_tier=tier,
    )
    path = tmp_path / "bank.json"
    evidence.write_manifest(path, payload)
    return path


def test_execution_identity_pins_training_and_evidence_sources(tmp_path, monkeypatch):
    raw = tmp_path / "MNIST/raw"
    raw.mkdir(parents=True)
    for split in ("train", "t10k"):
        for field in ("images-idx3", "labels-idx1"):
            (raw / f"{split}-{field}-ubyte").write_bytes(b"fixture")
    monkeypatch.setenv("PINGLAB_DATASET_CACHE", str(tmp_path))
    identity = evidence.execution_identity()
    assert identity["training_source"] == file_sha256(Path(exp022.__file__))
    for module in (evidence, recipe, exp022.concurrent_compute, evidence.provenance):
        assert identity["helper_source"][module.__name__] == file_sha256(
            Path(module.__file__)
        )


def test_compute_help_shows_selection_and_hides_internal_workers(capsys):
    with pytest.raises(SystemExit) as exc:
        exp022.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--bank MANIFEST" in help_text and "--seed" in help_text
    assert "--bank-train-" not in help_text


def test_bank_commands_match_worker_and_attempt_record(tmp_path, monkeypatch):
    path = _write_checked_manifest(tmp_path, monkeypatch, tier="all")
    manifest = evidence.checked_bank_manifest(path)
    assert manifest == evidence.load_manifest(path)
    calls = []

    def record(bank, name, *, student):
        calls.append((bank, name, student))
        return 0

    monkeypatch.setattr(exp022, "production_runtime", lambda cache: None)
    monkeypatch.setattr(exp022.checks, "require_report", lambda **kwargs: None)
    monkeypatch.setattr(exp022, "_train_bank_cell", record)
    for row in [*manifest["cells"], *evidence.student_rows(manifest)]:
        command = evidence.run_record_base(manifest, row)["command"]
        assert command[1:3] == ["-m", exp022.__name__]
        student = row["resource_tier"] == "student"
        if not student:
            assert command == row["command"]
        assert exp022.main(command[3:]) == 0
        assert calls[-1] == (path, row["name"], student)
    assert len(calls) == 102


@pytest.mark.parametrize(
    "args",
    [
        ["--bank-train-cell", "base"],
        ["--list", "--bank-train-student", "student"],
        ["--bank", "bank.json", "--bank-train-cell", "base", "--seed", "42"],
        ["--bank", "bank.json", "--bank-train-student", "student", "--retry-only"],
        [
            "--bank",
            "bank.json",
            "--bank-train-cell",
            "base",
            "--bank-train-student",
            "student",
        ],
    ],
)
def test_bank_worker_rejects_mixed_modes(args):
    with pytest.raises(SystemExit) as exc:
        exp022.main(args)
    assert exc.value.code == 2


def test_retired_shortcut_cannot_start_production(tmp_path, monkeypatch):
    path = _write_checked_manifest(tmp_path, monkeypatch)
    monkeypatch.setenv("PINGLAB_NB022_PLUMBING", "1")
    with pytest.raises(ValueError, match="epoch-50"):
        evidence.checked_bank_manifest(path)
    with pytest.raises(ValueError, match="epoch-50"):
        exp022.main()


def test_bank_rejects_symlinked_output(tmp_path, monkeypatch):
    path = _write_checked_manifest(tmp_path, monkeypatch)
    row = evidence.load_manifest(path)["cells"][0]
    output = Path(row["output_directory"])
    output.parent.mkdir()
    output.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SystemExit, match="escapes"):
        evidence.checked_bank_manifest(path)


@pytest.mark.parametrize(
    "mutation",
    [
        "command",
        "command_shell",
        "profile",
        "settings",
        "output_directory",
        "required_outputs",
        "duplicate",
        "missing",
    ],
)
def test_checked_manifest_rejects_rehashed_executable_mutations(
    tmp_path: Path,
    monkeypatch,
    mutation: str,
) -> None:
    path = _write_checked_manifest(tmp_path, monkeypatch)
    evidence.checked_bank_manifest(path)
    payload = evidence.load_manifest(path)
    payload.pop("manifest_sha256")
    if mutation == "command":
        payload["cells"][0]["command"][-1] = "tampered"
    elif mutation == "command_shell":
        payload["cells"][0]["command_shell"] += " --tampered"
    elif mutation == "profile":
        payload["profile"] = "partial"
    elif mutation == "settings":
        payload["cells"][0]["parameters"]["settings"]["epochs"] = 2
    elif mutation == "output_directory":
        payload["cells"][0]["output_directory"] = str(tmp_path.parent / "escape")
    elif mutation == "required_outputs":
        payload["cells"][0]["required_outputs"] = ["weights.pth"]
    elif mutation == "duplicate":
        payload["cells"].append(dict(payload["cells"][0]))
    else:
        payload["cells"].pop()
    evidence.write_manifest(path, payload)
    with pytest.raises(SystemExit):
        evidence.checked_bank_manifest(path)


def test_bank_creation_refuses_existing_destination(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "bank"
    root.mkdir()
    live_file = root / "keep.txt"
    live_file.write_text("existing work")
    monkeypatch.setattr(exp022, "production_runtime", lambda cache: None)
    with pytest.raises(SystemExit, match="already exists"):
        exp022.main(["--bank-create", str(root)])
    assert live_file.read_text() == "existing work"


def test_selected_model_cannot_read_a_different_mnist_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PINGLAB_DATASET_CACHE", str(tmp_path))
    monkeypatch.setattr(
        exp022, "load_dataset", lambda *a, **k: pytest.fail("unexpected MNIST read")
    )
    with pytest.raises(ValueError, match="/tmp/mnist"):
        exp022.load_mnist()


def test_hpc_array_uses_frozen_cells_and_shared_wrapper(tmp_path: Path) -> None:
    from experiments.exp022.code.custom import hpc

    manifest = {
        "bank_root": str(tmp_path),
        "cells": BASE_CELLS,
        "students": STUDENTS,
        "campaign_id": "bank",
        "compute_run_id": "run",
        "manifest_sha256": "hash",
    }
    plan = hpc.build_plan(tmp_path / "bank.json", manifest, {}, tmp_path, None)
    args = SimpleNamespace(tr="tr04", condition="dt-0.1ms", seed=42, model=None)
    indices = hpc.requested_indices(args, plan, manifest)
    assert list(indices) == ["parents"]
    assert [BASE_CELLS[i]["name"] for i in indices["parents"]] == ["ping__off__seed42"]
    assert sorted(i for group in plan["indices"].values() for i in group) == list(
        range(102)
    )
    with pytest.raises(ValueError, match="registry"):
        hpc.schedule(dict(manifest, cells=BASE_CELLS[::-1]))
    for stage, spec in [
        ("tr01", "0-5%6"),
        ("parents", "6-41%8"),
        ("sweeps", "42-80%10"),
        ("students", "84-101%8"),
        ("tr01_students", "81-83%3"),
    ]:
        command = hpc.command(plan, tmp_path / "plan.json", stage)
        assert f"--array={spec}" in command
        assert {
            "--qos=gpu1",
            "--partition=ampere",
            "--gres=gpu:1",
            "--cpus-per-task=8",
            "--mem=32G",
            "--no-requeue",
        } <= set(command)
    assert str(evidence.REPO / "libraries/hpc/slurm-stage.sbatch") in command
    assert command[-1] == "exp022"


def test_mnist_link_helper_accepts_existing_concurrent_and_stale_links(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    (cache / "MNIST").mkdir(parents=True)
    link = tmp_path / "mnist"
    helper = evidence.REPO / "libraries" / "hpc" / "ensure-mnist-link.sh"
    command = [str(helper), str(cache), str(link)]

    def start_workers():
        processes = [subprocess.Popen(command) for _ in range(8)]
        assert [process.wait() for process in processes] == [0] * len(processes)
        assert link.is_symlink() and link.resolve() == cache.resolve()
        assert list(cache.iterdir()) == [cache / "MNIST"]
        assert not list(tmp_path.glob("mnist.*"))

    start_workers()
    subprocess.run(command, check=True)
    stale_target = tmp_path / "stale-cache"
    stale_target.mkdir()
    for target in (stale_target, tmp_path / "dangling"):
        link.unlink()
        link.symlink_to(target, target_is_directory=True)
        start_workers()
    assert not list(stale_target.iterdir())
    link.unlink()
    link.write_text("existing data")
    assert subprocess.run(command, check=False, capture_output=True).returncode == 2
    assert link.read_text() == "existing data"
    link.unlink()
    link.mkdir()
    refused = subprocess.run(command, check=False, capture_output=True, text=True)
    assert refused.returncode == 2
    assert "is not a symlink" in refused.stderr
    assert link.is_dir()


def test_wilkes_modules_load_in_sanitized_environment(tmp_path: Path) -> None:
    calls = tmp_path / "module-calls.txt"
    initializer = tmp_path / "modules.sh"
    initializer.write_text(
        'module() { printf "%s\\n" "$*" >> "$EXP022_MODULE_CALLS"; }\n'
    )
    helper = evidence.REPO / "libraries" / "hpc" / "load-wilkes-modules.sh"
    subprocess.run(
        [
            "env",
            "-i",
            f"PATH={Path('/usr/bin')}:/bin",
            f"PINGLAB_MODULES_INIT={initializer}",
            f"EXP022_MODULE_CALLS={calls}",
            "/bin/bash",
            "-c",
            f"source {helper}",
        ],
        check=True,
    )
    assert calls.read_text().splitlines() == ["purge", "load rhel8/default-amp"]


REPO = Path(__file__).resolve().parents[3]
EXPERIMENT = REPO / "experiments" / "exp022" / "code"


@pytest.mark.parametrize(
    "entrypoint",
    [
        "compute.py",
        "analyse.py",
    ],
)
def test_file_entrypoints_resolve_from_an_external_directory(entrypoint, tmp_path):
    completed = subprocess.run(
        [sys.executable, str(EXPERIMENT / entrypoint), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "usage:" in completed.stdout


def test_variable_rate_registry() -> None:
    cells = recipe.training_run_cells("TR-06")
    assert [cell["name"] for cell in cells] == [
        "ping__variable_rate__seed42",
        "ping__variable_rate__seed43",
        "ping__variable_rate__seed44",
    ]
    assert all(cell["readout"] == "spike-count" for cell in cells)
    assert all(cell["training_run_id"] == "TR-06" for cell in cells)
    assert all(
        tuple(cell["input_rates_hz"]) == recipe.VARIABLE_RATE_TRAINING_RATES_HZ
        for cell in cells
    )
    assert all(cell in BASE_CELLS for cell in cells)


def test_exp022_variable_rate_settings():
    cell = recipe.training_run_cells("TR-06")[0]
    cfg = recipe.training_settings(cell, 7000, 50)
    assert (
        cfg["readout_mode"] == "spike-count"
        and tuple(cfg["input_rates"]) == recipe.VARIABLE_RATE_TRAINING_RATES_HZ
    )


def test_exp022_wilkes_resource_tiers_partition_registry() -> None:
    expected = {
        "standard": 69,
        "fine_dt": 3,
        "canonical_coba": 3,
        "canonical_ping": 3,
        "variable_rate": 3,
    }
    tiered_names = []
    for tier, count in expected.items():
        cells = recipe.cells_in_resource_tier(tier)
        assert len(cells) == count
        assert all(recipe.cell_resource_tier(cell) == tier for cell in cells)
        tiered_names.extend(cell["name"] for cell in cells)

    assert sorted(tiered_names) == sorted(cell["name"] for cell in BASE_CELLS)


def test_training_run_ids_match_documented_families():
    expected = {
        "canonical": "TR-01",
        "canonical_artificial_inhibition": "TR-01",
        "activity_frontier": "TR-02",
        "artificial_inhibition": "TR-02",
        "tau_gaba": "TR-03",
        "dt": "TR-04",
        "init": "TR-05",
        "variable_rate": "TR-06",
    }
    assert {row["family"] for row in FITS} == set(expected)
    assert all(row["training_run_id"] == expected[row["family"]] for row in FITS)


@pytest.fixture
def toy_mnist(monkeypatch):
    """Fabricated inputs, dimensions and weights. Never open the MNIST cache."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setenv("PINGLAB_DEVICE", "cpu")
    monkeypatch.setattr(recipe, "MNIST_TRAIN_SAMPLES", 30)
    monkeypatch.setattr(recipe, "MNIST_TEST_SAMPLES", 3)
    settings = recipe.training_settings

    def small(cell, samples, epochs):
        cfg = settings(cell, samples, epochs)
        cfg.update(
            n_in=16,
            n_hidden=12,
            n_inh=4,
            hidden_sizes=[12],
            n_out=3,
            dt=0.6,
            t_ms=60.0,
            batch_size=4,
            w_in=[6.0, 0.6],
            w_in_initial_zero_fraction=0.25,
            readout_w_init_mean=0.7,
        )
        if cell["family"] == "dt":
            # Exercise both fine steps and a nominal duration with a fractional tail.
            cfg.update(dt=cell["dt_ms"], t_ms=10.0)
        return cfg

    monkeypatch.setattr(recipe, "training_settings", small)
    monkeypatch.setattr(
        evidence,
        "execution_identity",
        lambda: {"versions": {}, "runtime": {}, "dataset_files": {}},
    )
    pixels = np.random.default_rng(42).uniform(0.45, 1, (30, 16)).astype(np.float32)
    labels = np.arange(30, dtype=np.int64) % 3

    def load(name):
        assert name == "mnist"
        return pixels, labels

    monkeypatch.setattr(exp022, "load_dataset", load)
    try:
        yield pixels, labels
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize(
    "name",
    [
        "coba__canonical__seed42",
        "ping__rt1hz__seed42",
        "ping__tg27__seed42",
        "ping__dt0p05__seed42",
        "ping__dt0p3__seed42",
        "ping__dt0p6__seed42",
        "trainable_ping_init__seed42",
        "ping__variable_rate__seed42",
    ],
)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.accelerator),
        pytest.param("mps", marks=pytest.mark.accelerator),
    ],
)
def test_native_training_snapshots_capture_final_and_selected_weights(
    tmp_path, toy_mnist, name, device, monkeypatch
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    monkeypatch.setenv("PINGLAB_DEVICE", device)
    cell = next(c for c in BASE_CELLS if c["name"] == name)
    directory = tmp_path / "native-training"
    exp022.train_cell(
        dict(cell, settings=recipe.training_settings(cell, 30, 2)), directory
    )
    config = load_json(directory / "config.json")
    metrics = load_json(directory / "metrics.json")
    for record in (config, metrics, metrics["config"]):
        assert record["training_run_id"] == cell["training_run_id"]
        assert record["training_cell_name"] == name
    settings = recipe.training_settings(cell, 30, 2)
    settings["execution_digest"] = evidence.manifest_hash(evidence.execution_identity())
    row = {
        "name": name,
        "training_run_id": cell["training_run_id"],
        "resource_tier": recipe.cell_resource_tier(cell),
        "output_directory": str(directory),
        "parameters": evidence.resolved_parameters(cell, settings),
    }
    manifest = {
        "bank_id": "fixture",
        "manifest_sha256": "hash",
        "repository": {"commit": "test"},
    }
    evidence._stamp_bank_identity(directory, manifest, row)
    assert evidence.validate_cell(row)["valid"]
    if device == "cuda":
        evidence._validate_output(manifest, row, directory, full=True)
    metrics = json.loads((directory / "metrics.json").read_text())
    cfg = metrics["config"]
    rows = metrics["epochs"]
    assert [row["epoch"] for row in rows] == [1, 2]
    counts = metrics["protocol"]["batch_counts"]
    assert counts["optimizer_updates"] == 14 and counts["examples"] == 54
    assert counts["effective_batch_size"] == 4
    assert counts["microbatches"] == 14 and counts["microbatch_size"] == 4
    assert (
        metrics["best_epoch"]
        == min(rows, key=lambda r: (r["val_loss"], -r["val_accuracy_pct"], r["epoch"]))[
            "epoch"
        ]
    )
    assert metrics["precision"]["observed"][0]["autocast"] == "off"
    assert torch.device(cfg["device"]).type == device
    perf = metrics["performance"]
    assert perf["requested"]["precision"] == "highest"
    if device == "cuda":
        evidence.require_cuda_report(metrics["precision"])
        assert perf["resolved"]["compile_mode"] == "default"
        replay = perf["resolved"]["cuda_graphs"]
        assert replay["selected"] == "cuda_graphs", replay
        assert replay["replayed_updates"] == counts["optimizer_updates"], replay
    else:
        assert perf["resolved"]["compile_mode"] is None
    assert metrics["protocol"]["training"]["streams"]["spike_encoding"] == 42
    assert metrics["protocol"]["validation"]["draw_seeds"] == list(
        recipe.VALIDATION_DRAW_SEEDS
    )
    assert "reference_probe" not in cfg
    assert not {"init", "end"} & metrics.keys()
    for row in rows:
        assert row["samples"] == 27 and row["grad_norm"] >= 0
        assert min(row["val_e_hz"], row["val_i_hz"], row["val_loss"]) >= 0
        assert 0 <= row["val_accuracy_pct"] <= 100
    for prefix, filename in [
        ("training", "weights_final.pth"),
        ("best-validation", "weights.pth"),
    ]:
        expected = evidence.checkpoint_tensors(directory / filename, cfg)
        snapshot = directory / prefix / "end"
        metadata = json.loads((snapshot / "snapshot.json").read_text())
        assert metadata["stage"] == "end"
        assert not (directory / prefix / "start").exists()
        with np.load(snapshot / "parameters.npz") as arrays:
            for param, spec in metadata["parameters"].items():
                np.testing.assert_array_equal(
                    arrays[spec["key"]], expected[evidence.PARAMETERS[param]].numpy()
                )
    assert not (directory / "probe").exists()
    assert not list(directory.rglob("train.npz")) and not list(
        directory.rglob("validation.npz")
    )


def test_base_history_checks_draws_and_preserves_unpenalised_loss():
    cfg = {
        "seed": 42,
        "epochs": 1,
        "dataset_split": {"optimizer_train_samples": 3, "validation_samples": 2},
    }
    seeds = recipe.VALIDATION_DRAW_SEEDS

    def protocol(root, draws):
        return {
            "batch_encoding": {
                "schema": "snnlab.batch-encoding/v1",
                "streams": {
                    "spike_encoding": root,
                    "rate_selection": root,
                    "epoch_order": 42,
                },
                "draw_seeds": list(draws),
            }
        }

    row = {
        "epoch": 1,
        "train_examples": 3,
        "dropped_examples": 0,
        "validation_loss": 2.1,
        "validation_cross_entropies": {"objective[0]": 0.6},
        "validation_accuracy": 0.5,
        "validation_draws": [
            {"draw_index": i, "seed": seed, "sample_count": 2}
            for i, seed in enumerate(seeds)
        ],
        "observations": {
            "validation": {"sample_count": 6, "population_rates_hz": {"E": 1, "I": 3}},
            "gradients": {
                "global_pre_clip_l2_norm": {"status": "ok", "updates": 2, "mean": 0.75}
            },
        },
    }
    result = SimpleNamespace(
        selected_checkpoint=SimpleNamespace(data_state={"epoch": 1}),
        metrics={
            "execution_protocol": protocol(42, [42]),
            "validation_protocol": protocol(0, seeds),
            "history_coverage": {"complete": True},
            "epochs": [{"epoch": 0}, row],
            "updates": [{"epoch": 1, "loss": loss} for loss in (1, 2)],
        },
    )
    assert exp022.observations.history(result, cfg) == [
        {
            "epoch": 1,
            "samples": 3,
            "train_loss": 1.5,
            "val_loss": 0.6,
            "val_accuracy_pct": 50,
            "val_e_hz": 1,
            "val_i_hz": 3,
            "grad_norm": 0.75,
        }
    ]
    row["validation_draws"].pop()
    with pytest.raises(ValueError, match="draw set"):
        exp022.observations.history(result, cfg)


def test_calibration_keeps_only_inputs_and_summary(tmp_path, monkeypatch):
    """Feed fabricated teacher outputs through the fitter, including a short batch."""

    cfg = recipe.artificial_configuration(
        train_images=2,
        validation_images=1,
        calibration_batch_size=2,
        n_e=2,
        n_i=1,
        duration_ms=0.3,
        inhibition_prehistory_ms=0,
    )
    traces = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            [[2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
        ]
    )

    def teacher(*args, batch_offset=0, **kwargs):
        trace = traces[:, batch_offset : batch_offset + 2]
        return SimpleNamespace(
            model=object(),
            outputs={"g_ping": trace, "i_count": torch.ones(trace.shape[1], 1)},
        )

    monkeypatch.setattr(exp022.concurrent_compute, "native", teacher)
    monkeypatch.setattr(exp022.concurrent_compute, "forward", teacher)
    monkeypatch.setattr(
        exp022, "sensory_device", lambda pixels, *args: torch.zeros(3, len(pixels), 784)
    )
    rates, amplitude, summary = exp022.calibrate_dataset(
        None, None, np.zeros((3, 784)), np.arange(3), cfg, tmp_path / "teacher"
    )
    assert not list(tmp_path.iterdir())
    assert rates.shape == amplitude.shape == (3, 2)
    assert np.all(rates[:, 1] == 0) and np.all(amplitude[:, 1] == 0)
    assert set(summary) == {
        "images",
        "max_mean_error",
        "max_sd_error",
        "poisson_rate_hz",
    }
    assert evidence.student_calibration({"calibration": summary}, cfg) == summary
    assert (
        summary["poisson_rate_hz"]["train"]["max"]
        < summary["poisson_rate_hz"]["validation"]["max"]
    )


@pytest.mark.parametrize(
    "run_id,nt,n", [("TR-01", 54000, 60000), ("TR-02", 6300, 7000)]
)
def test_calibration_summary_and_parent_split(run_id, nt, n):
    cfg = recipe.artificial_configuration(training_run_id=run_id)
    ids = np.arange(n)[::-1]
    split = {
        "optimizer_train_samples": nt,
        "validation_samples": n - nt,
        "train_ids_sha256": evidence.array_digest(ids[:nt].astype("<i8")),
        "validation_ids_sha256": evidence.array_digest(ids[nt:].astype("<i8")),
        "official_test_used_during_training": False,
    }
    cfg["source_configurations"] = {
        k: {"dataset_split": dict(split)} for k in ("coba", "ping")
    }
    evidence.check_parent_split(cfg, ids[:nt], ids[nt:])
    with pytest.raises(ValueError, match="Different MNIST split"):
        evidence.check_parent_split(cfg, ids[:nt][::-1], ids[nt:])
    rates = np.ones((n, 2), dtype=np.float64)
    rates[nt:] *= 2
    summary = {
        "images": n,
        "max_mean_error": 0,
        "max_sd_error": 1e-8,
        "poisson_rate_hz": evidence.rate_summary(rates, cfg),
    }
    assert evidence.student_calibration({"calibration": summary}, cfg) == summary
    assert summary["poisson_rate_hz"]["train"]["mean"] == 1
    assert summary["poisson_rate_hz"]["validation"]["mean"] == 2
    for change in (
        {"images": n - 1},
        {"max_mean_error": 0.1},
        {"max_sd_error": float("nan")},
    ):
        with pytest.raises(ValueError, match="calibration"):
            evidence.student_calibration({"calibration": dict(summary, **change)}, cfg)


def test_student_calibration_preserves_moments_and_silence():
    cfg = recipe.artificial_configuration(n_e=2)
    target = np.array([[0.1, 0.0], [0.2, 0.0], [0.6, 0.0]])
    rates, amplitudes, mean_error, sd_error = exp022.calibrate(target, cfg, 42)
    assert rates[1] == amplitudes[1] == 0
    mean, sd = evidence.poisson_expected_moments(rates, amplitudes, cfg)
    np.testing.assert_allclose(mean, target.mean(0), rtol=1e-6)
    np.testing.assert_allclose(sd, target.std(0), rtol=1e-6)
    assert max(mean_error, sd_error) <= 1e-6
    with pytest.raises(ValueError, match="Unsupported inhibition"):
        recipe.artificial_configuration(inhibition_method="count_matched_timing_v2")
    with pytest.raises(ValueError, match="encoding_method"):
        recipe.artificial_configuration(encoding_method="unknown")


@pytest.mark.parametrize(
    "phase,coordinate",
    [("train", {"epoch": 3}), ("validation", {"draw": 1})],
)
def test_student_encoder_preserves_draw_and_synaptic_state(
    monkeypatch, phase, coordinate
):
    cfg = recipe.artificial_configuration(n_e=2)
    arrays = {
        "features": np.zeros((3, 784), dtype=np.uint8),
        "poisson_rate_hz": np.arange(6).reshape(3, 2),
        "amplitude": np.ones((3, 2)),
    }
    selected = [2, 0]
    context = SimpleNamespace(phase=phase, epoch=2, draw_seed=1, sample_ids=[99, 14])
    events, conductance, pending = (
        torch.zeros(1, 2, 2),
        torch.ones(2, 2),
        torch.ones(1, 2, 2),
    )

    def private_input(rates, amplitudes, indices, settings, device, **kwargs):
        assert kwargs == coordinate
        np.testing.assert_array_equal(indices, context.sample_ids)
        np.testing.assert_array_equal(rates, arrays["poisson_rate_hz"][selected])
        np.testing.assert_array_equal(amplitudes, arrays["amplitude"][selected])
        return events, conductance, pending

    monkeypatch.setattr(exp022, "artificial_device", private_input)
    monkeypatch.setattr(exp022, "sensory_device", lambda *args: torch.zeros(1, 2, 784))
    batch = exp022.encode_native(
        arrays,
        selected,
        dt_ms=cfg["dt_ms"],
        channels=784,
        seed=42,
        config={"recipe": cfg, "signature": "fixture"},
        context=context,
    )
    assert batch.inputs["artificial"] is events
    assert batch.initial_state.conductances["artificial_to_E"] is conductance
    assert batch.initial_state.input_histories["artificial"] is pending


def test_full_mnist_students_share_the_canonical_split_and_no_penalty_protocol():
    from sklearn.model_selection import train_test_split

    from experiments.exp022.code.recipe import training_paths

    labels = np.arange(60000) % 10
    for run_id, size in (("TR-01", 60000), ("TR-02", 7000)):
        pool = (
            np.arange(60000)
            if size == 60000
            else np.random.RandomState(42).choice(60000, 7000, replace=False)
        )
        expected = train_test_split(
            pool, test_size=size // 10, random_state=42, stratify=labels[pool]
        )
        actual = exp022.source_indices(labels, run_id)
        for saved, generated in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(saved, generated)
    cells = recipe.training_run_cells("TR-01")
    assert len(cells) == 9
    assert list(cells[6:]) == STUDENTS[:3]
    definition = recipe.configuration()
    assert definition["schema"] == "exp022.recipe/v13"
    paths = training_paths(definition)
    assert len(paths) == 102 and not any(p.endswith("/probe") for p in paths.values())
    for seed, row in zip((42, 43, 44), cells[6:], strict=True):
        cfg = recipe.artificial_configuration(
            training_run_id="TR-01", seed=seed, device="cuda"
        )
        assert recipe.cell_samples_epochs(row) == (60000, 10)
        assert (
            paths["students/" + row["name"]]
            == f"tr01/full-mnist/artificial-i/seeds/{seed}"
        )
        assert cfg["coba_cell"] == f"coba__canonical__seed{seed}"
        assert cfg["ping_cell"] == f"ping__canonical__seed{seed}"
        assert (cfg["train_images"], cfg["validation_images"]) == (54000, 6000)
        assert cfg["rate_target_hz"] is None and cfg["rate_penalty"] == 0
        assert cfg["epochs"] == 10 and cfg["validation_draws"] == 3
        assert (
            cfg["precision"] == "highest"
            and exp022.student_performance(cfg).cuda_graphs == "auto"
        )
        assert cfg["compile_mode"] == "default" and cfg["microbatch_size"] is None
        for model in ("ping", "coba"):
            parent = recipe.training_run_cell("TR-01", model=model, seed=seed)
            settings = recipe.training_settings(parent, 60000, 50)
            evidence.validate_source_configuration(settings, cfg)
            with pytest.raises(ValueError):
                evidence.validate_source_configuration(
                    dict(settings, max_samples=7000), cfg
                )
    for bad in (
        {"rate_target_hz": 1},
        {"train_images": 6300},
        {"epochs": 9},
        {"ping_cell": "ping__off__seed42"},
        {"precision": "auto"},
    ):
        with pytest.raises(ValueError):
            recipe.artificial_configuration(training_run_id="TR-01", **bad)
    definition["students"].pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        training_paths(definition)


def test_tr02_ends_with_eighteen_matched_students():
    assert set(recipe.TRAINING_RUNS) == {f"TR-{i:02}" for i in range(1, 7)}
    with pytest.raises(ValueError, match="unknown exp022 training-run ID"):
        recipe.training_run_cells("TR-08")
    runs = recipe.training_run_cells("TR-02")
    assert len(runs) == 54
    assert {c["family"] for c in runs[:36]} == {"activity_frontier"}
    cells = runs[36:]
    assert list(cells) == STUDENTS[3:]
    assert [(c["rate_target_hz"], c["seed"]) for c in cells] == [
        (target, seed) for target in (None, 25, 10, 5, 2.5, 1) for seed in (42, 43, 44)
    ]
    assert {c["family"] for c in cells} == {"artificial_inhibition"}
    assert {c["epochs"] for c in cells} == {10}
    assert {c["seed"] for c in cells} == {42, 43, 44}
    assert {c["refractory_timing"] for c in cells} == {"legacy_coba"}
    assert len(BASE_CELLS) == 81
    assert recipe.cell_samples_epochs(cells[0]) == (7000, 10)
    with pytest.raises(ValueError, match="source-pinned"):
        recipe.training_settings(cells[0], 7000, 50)
    assert len({c["name"] for c in FITS}) == 102


def test_tr02_fine_tuning_settings():
    for cell in STUDENTS[3:]:
        cfg = recipe.artificial_configuration(
            seed=cell["seed"], rate_target_hz=cell["rate_target_hz"]
        )
        assert cfg["seed"] == cell["seed"]
        assert cfg["rate_target_hz"] == cell["rate_target_hz"]
        assert cfg["training_family"] == "artificial_inhibition"
        assert cfg["training_run_id"] == "TR-02"
        assert cfg["source_run"] is None
        assert (
            cfg["epochs"] == 10
            and cfg["inhibition_method"] == "poisson_moment_matched_v1"
        )
        assert cfg["rate_penalty"] == (0 if cfg["rate_target_hz"] is None else 0.041)

    with pytest.raises(ValueError, match="final part of TR-02"):
        recipe.artificial_configuration(training_run_id="TR-08")


def test_sequential_tr02_finishes_before_tr03(tmp_path, monkeypatch):
    order = []

    definition = recipe.configuration()
    expected = {cell["name"]: cell for cell in definition["cells"]}

    def base(cell, directory):
        assert directory == tmp_path / "cells" / cell["name"]
        assert cell == expected[cell["name"]]
        order.append(cell["name"])

    def students(run, root, run_id):
        assert root == tmp_path / "cells"
        order.extend(
            cell["name"] for cell in STUDENTS if cell["training_run_id"] == run_id
        )

    monkeypatch.setattr(exp022, "train_cell", base)
    monkeypatch.setattr(exp022, "train_students", students)
    exp022.train_sequential(
        SimpleNamespace(
            export=tmp_path, details={"execution": {"configuration": definition}}
        )
    )
    assert order == [c["name"] for c in FITS]


def test_publication_requires_a_complete_current_bank(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "REPO", tmp_path)
    slot = evidence.live_slot()
    for destination in (slot / "compute", slot.parent / "archive/test/compute"):
        with pytest.raises(ValueError):
            evidence.require_writable_root(destination)
    definition = recipe.configuration()
    for invalid in (
        dict(definition, schema="unsupported"),
        dict(definition, students=[]),
    ):
        with pytest.raises(ValueError), evidence.bank_stage(invalid):
            pytest.fail("Invalid bank opened for writing")
    assert not slot.exists()


def test_native_observers_and_resume(tmp_path, toy_mnist, monkeypatch):
    """Use a tiny graph to compare full, unobserved and interrupted training."""

    # This small population generates smaller gradients than a full network.
    monkeypatch.setattr(recipe, "GRAD_CLIP_NORM", 0.25)
    cell = next(c for c in BASE_CELLS if c["name"] == "ping__variable_rate__seed42")
    train = sim.train
    clip = torch.nn.utils.clip_grad_norm_
    norms = []
    calls = []

    def capture_norm(params, *args, **kwargs):
        params = list(params)
        assert kwargs["error_if_nonfinite"]
        gradients = torch.cat(
            [p.grad.flatten().double() for p in params if p.grad is not None]
        )
        norms.append(float(gradients.norm()))
        total = clip(params, *args, **kwargs)
        after = torch.cat(
            [p.grad.flatten().double() for p in params if p.grad is not None]
        )
        assert float(after.norm()) <= recipe.GRAD_CLIP_NORM + 1e-6
        return total

    def verify(**kwargs):
        calls.append(kwargs["epochs"])
        with monkeypatch.context() as patch:
            patch.setattr(torch.nn.utils, "clip_grad_norm_", capture_norm)
            result = train(**kwargs)
        assert len(norms) == 8
        for i, row in enumerate(result.metrics["epochs"][1:]):
            norm = row["observations"]["gradients"]["global_pre_clip_l2_norm"]
            expected = norms[i * 4 : (i + 1) * 4]
            np.testing.assert_allclose(
                [norm["mean"], norm["max"]],
                [np.mean(expected), max(expected)],
                rtol=2e-6,
            )
        options = dict(kwargs, snapshot=None, on_epoch_end=None)
        plain = train(**dict(options, observations=None))
        assert result.metrics["selection_record"] == plain.metrics["selection_record"]
        assert result.selected_checkpoint.data_state["epoch"] == 1
        assert any(
            not torch.equal(result.selected_checkpoint.parameters[k], v)
            for k, v in result.parameters.items()
        )
        assert torch.equal(
            result.training_checkpoint.rng_state, plain.training_checkpoint.rng_state
        )
        checkpoint = tmp_path / "interrupted"
        train(**options, updates=1, save_final_checkpoint=checkpoint)
        resumed = train(**options, checkpoint=checkpoint)
        assert resumed.metrics["epochs"] == result.metrics["epochs"]
        for key, tensor in result.parameters.items():
            assert torch.equal(tensor, plain.parameters[key])
            assert torch.equal(tensor, resumed.parameters[key])
        return result

    monkeypatch.setattr(sim, "train", verify)
    exp022.train_cell(
        dict(cell, settings=recipe.training_settings(cell, 18, 2)), tmp_path / "toy"
    )
    assert calls == [2]
    assert max(norms) > recipe.GRAD_CLIP_NORM


def test_native_paired_inputs_and_draws(tmp_path, toy_mnist):
    from snnlab.sim.inputs.provider import DatasetProvider

    observed = []
    for model in ("ping", "coba"):
        cell = next(c for c in BASE_CELLS if c["name"] == f"{model}__canonical__seed42")
        cfg = recipe.training_settings(cell, 18, 2)
        cfg.update(
            realized_presentation_duration_ms=60,
            validation_encoder_draws=recipe.validation_protocol(),
        )
        graph = recipe.author_network(cfg).graph
        scratch = tmp_path / model
        scratch.mkdir()
        a, b = exp022.dataset_bindings(scratch, cfg)
        train = DatasetProvider(graph, a, execution_seed=42)
        val = DatasetProvider(
            graph, b, execution_seed=42, encoding_seeds=recipe.VALIDATION_DRAW_SEEDS
        )
        assert not set(train.sample_ids) & set(val.sample_ids)
        order = sim.Batching(order="shuffle", remainder="keep").indices(15, 4, seed=42)
        first = train.batch(order[0], phase="train", epoch=0).tensors["drive"]
        assert not torch.equal(
            first, train.batch(order[0], phase="train", epoch=1).tensors["drive"]
        )
        draws = []
        for seed in recipe.VALIDATION_DRAW_SEEDS:

            def sample(epoch, val=val, seed=seed):
                return val.batch(
                    [0, 1, 2], phase="validation", epoch=epoch, draw_seed=seed
                ).tensors["drive"]

            draws.append(sample(1))
            assert torch.equal(draws[-1], sample(2))
        assert not torch.equal(draws[0], draws[1])
        observed.append((first, *draws))
    for ping, coba in zip(*observed, strict=True):
        assert torch.equal(ping, coba)


def test_base_training_requests_validation_without_probes(
    tmp_path, toy_mnist, monkeypatch
):
    """Inspect the native request before any network can run."""
    cell = next(c for c in BASE_CELLS if c["name"] == "ping__dt0p3__seed42")
    directory = tmp_path / "cell"

    def inspect(operation, **request):
        assert operation is exp022.sim.train
        assert request["metrics"].initial == ()
        assert request["metrics"].test == "none"
        assert request["validation"].encoding_seeds == recipe.VALIDATION_DRAW_SEEDS
        assert not request["observations"].probes
        assert request["observations"].population_rates == ("E", "I")
        assert request["observations"].per_draw_validation
        assert request["observations"].global_gradient_norm
        raise RuntimeError("checked training request")

    monkeypatch.setattr(exp022.concurrent_compute, "native", inspect)
    with pytest.raises(RuntimeError, match="checked training request"):
        exp022.train_cell(
            dict(cell, settings=recipe.training_settings(cell, 30, 2)), directory
        )
    cfg = load_json(directory / "config.json")
    assert "reference_probe" not in cfg
    assert cfg["realized_presentation_duration_ms"] == pytest.approx(9.9)


def test_complete_bank_round_trip_and_diagnostics(tmp_path, monkeypatch):
    """Use synthetic native payloads, real portable weights and atomic publication."""
    from experiments.exp022.code import analyse

    monkeypatch.setattr(evidence, "REPO", tmp_path)
    definition = recipe.configuration()
    precision = {
        "requested": "highest",
        "observed": [
            {
                "device": "cuda",
                "policy": "highest",
                "matmul": "highest",
                "autocast": "off",
            }
        ],
    }
    states = {
        role: {"w": torch.tensor([[i]], dtype=torch.float32)}
        for i, role in enumerate(evidence.CHECKPOINT_FILES)
    }

    def pin(path, role):
        assert path.parent.name == "cells" and path.is_dir()
        return {
            "training_cell": path.name,
            "role": role,
            "filename": "weights_final.pth",
            "epoch": 50,
            "sha256": "synthetic",
        }

    def base(path, cell):
        assert path.name == cell["name"] and path.is_dir()
        settings = cell["settings"]
        rows = [(i, 1, abs(i - 2), 80, settings["seed"], 4, 1) for i in range(1, 51)]
        return (
            {
                "settings": settings,
                "execution": {"precision": precision},
                "validation": recipe.validation_protocol(),
            },
            rows,
            states,
            2,
        )

    def student(path, cfg, execution, parents):
        assert path.is_dir()
        pins = {}
        for kind, directory in parents.items():
            parent = load_json(directory / "config.json")
            pins[kind] = dict(
                name=parent["identity"]["name"],
                role="final_epoch",
                **parent["checkpoints"]["final_epoch"],
            )
        rows = [(i, None, i, 85 - i, 2, None, None) for i in range(11)]
        return (
            {"settings": cfg, "execution": {"precision": precision}, "parents": pins},
            rows,
            states,
            0,
        )

    monkeypatch.setattr(evidence, "resolve_checkpoint", pin)
    monkeypatch.setattr(evidence, "_base_payload", base)
    monkeypatch.setattr(evidence, "_student_payload", student)
    monkeypatch.setattr(evidence, "require_base_results", lambda root, cells: None)
    with evidence.bank_stage(definition) as run:
        run.details["execution"]["environment"] = {}
        run.details.update(students={}, student_executions={})
        for row in definition["cells"]:
            (run.export / "cells" / row["name"]).mkdir(parents=True)
        for row in definition["students"]:
            name = row["name"]
            (run.export / "students" / name).mkdir(parents=True)
            cfg = recipe.artificial_configuration(
                training_run_id=row["training_run_id"],
                seed=row["seed"],
                rate_target_hz=row["rate_target_hz"],
                source_run=run.run_id,
            )
            cfg["source_checkpoints"] = {
                kind: pin(run.export / "cells" / parent, "final_epoch")
                for kind, parent in evidence.student_parents(row).items()
            }
            run.details["students"][name] = cfg
            run.details["student_executions"][name] = {"execution": {}}
    live = evidence.live_slot()
    bank = TrainingBank.read(live / "compute")
    assert len(bank.details["unit_paths"]) == 102
    controls = bank.details["execution"]["configuration"]["shared_controls"]
    assert controls == recipe.SHARED_CONTROLS
    folder = bank.unit(controls["ping__dt0p1__seed42"])
    assert folder == live / "compute/tr02/no-penalty/ping/seeds/42"
    analyse.analyse()
    result = load_json(live / "analyse/results.json")
    assert len(result["models"]) == 102 and len(result["means"]) == 34
    assert result["shared_controls"] == controls
    assert result["means"]["TR-02/no-penalty/ping"]["best_validation"]["val_e_hz"] == 43
    row = result["models"][definition["students"][0]["name"]]
    assert row["best_validation"]["epoch"] == 0
    assert row["final_epoch"]["val_accuracy_pct"] == 75
    assert row["final_epoch"]["val_i_hz"] is None
    with (
        pytest.raises(ValueError, match="Incomplete student"),
        evidence.bank_stage(definition),
    ):
        pass
    assert TrainingBank.read(live / "compute").run_id == bank.run_id
    (folder / "weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed or incomplete"):
        analyse.analyse()
    assert load_json(live / "analyse/results.json") == result

    # Collect the same synthetic payloads from separate worker directories.
    manifest = {
        "bank_root": str(tmp_path / "work"),
        "compute_run_id": run.run_id + "-parallel",
        "manifest_sha256": "fixture",
        "students": definition["students"],
        "cells": [
            evidence._manifest_row(tmp_path / "work", c, "fixture")
            for c in evidence._manifest_registry("all")[0]
        ],
    }
    for task in evidence.bank_tasks(manifest):
        path = Path(task["output_directory"])
        path.mkdir(parents=True)
        if task["resource_tier"] == "student":
            write_json_atomic(path / "student.json", {})
        else:
            write_json_atomic(path / "metrics.json", {"environment": {}})

    def completed(manifest, task, *, full=True):
        return {
            "attempt_id": task["name"],
            "slurm_job_id": "123",
            "payload_sha256": tree_digest(Path(task["output_directory"])),
        }

    def checked_student(directory, row, parent_root, run_id, *, full):
        assert full and directory.is_dir()
        cfg = recipe.artificial_configuration(
            training_run_id=row["training_run_id"],
            seed=row["seed"],
            rate_target_hz=row["rate_target_hz"],
            source_run=run_id,
        )
        cfg["source_checkpoints"] = {
            kind: pin(parent_root / parent, "final_epoch")
            for kind, parent in evidence.student_parents(row).items()
        }
        return cfg, {"execution": {}}

    monkeypatch.setattr(evidence, "verify_backup", lambda *args: None)
    monkeypatch.setattr(evidence, "completed_result", completed)
    monkeypatch.setattr(evidence, "_check_student", checked_student)
    assert evidence.finalize_parallel(manifest) == manifest["compute_run_id"]
    parallel = TrainingBank.read(live / "compute")
    assert parallel.details["unit_paths"] == bank.details["unit_paths"]
    evidence.publication_path(manifest).unlink()
    assert evidence.finalize_parallel(manifest) == parallel.run_id
    assert evidence.published_run(manifest) == parallel.run_id


@pytest.mark.parametrize("version", [9, 10, 11, 12])
def test_historical_paths_keep_separate_controls(version):
    old = recipe.configuration()
    old.pop("shared_controls")
    old["schema"] = f"exp022.recipe/v{version}"
    old["cells"].extend(recipe._controls())
    if version == 9:
        old["students"] = old["students"][3:]
    for value in (0.05, 0.1, 0.3, 0.9):
        for seed in recipe.TRAINING_SEEDS:
            label = str(value).replace(".", "p")
            old["cells"].append(
                {
                    "name": f"ping__low_w_in__win{label}__seed{seed}",
                    "training_run_id": "TR-07",
                    "settings": {"w_in": [value], "seed": seed},
                }
            )
    paths = recipe.training_paths(old)
    assert paths["ping__dt0p1__seed42"] == "tr04/dt-0.1ms/ping/seeds/42"
    assert paths["ping__low_w_in__win0p9__seed42"] == "tr07/w-in-0.9/ping/seeds/42"
    assert sum(key.startswith("snapshots/") for key in paths) == (
        34 if version < 11 else 0
    )


def test_preflight_observes_native_short_batches(tmp_path, toy_mnist, monkeypatch):
    cell = next(c for c in BASE_CELLS if c["name"] == "trainable_ping_init__seed42")
    row = dict(cell, settings=recipe.training_settings(cell, 30, 2))
    audit = preflight.Audit(row)

    def inspect(metrics, cfg):
        for epoch in metrics["epochs"][1:]:
            obs = epoch["observations"]
            assert obs["gradients"]["missing_updates"] == {
                "E_to_I.weight": 0,
                "I_to_E.weight": 0,
            }
            draws = obs["validation"]["observer_draws"]
            assert [d["observers"]["batches"]["values"]["sizes"] for d in draws] == [
                [3]
            ] * 3
        assert [len(u["encoding"]["sample_indices"]) for u in metrics["updates"]] == (
            [4] * 6 + [3]
        ) * 2
        assert [e["epoch"] for e in metrics["training_timing"]["epochs"]] == [0, 1, 2]

    monkeypatch.setattr(audit, "record", inspect)
    exp022.train_cell(row, tmp_path / "toy", audit=audit)


def test_fine_prefetch_preserves_native_training(tmp_path, toy_mnist, monkeypatch):
    """Keep actual production batch shapes on a small CPU network."""
    pixels, labels = toy_mnist
    monkeypatch.setattr(recipe, "MNIST_TRAIN_SAMPLES", 7000)
    monkeypatch.setattr(
        exp022,
        "load_dataset",
        lambda name: (np.resize(pixels, (7000, 16)), np.resize(labels, 7000)),
    )
    cell = next(c for c in BASE_CELLS if c["name"] == "ping__dt0p05__seed42")
    settings = recipe.training_settings(cell, 7000, 2)
    settings.update(batch_size=256, t_ms=2.0)
    row = dict(cell, settings=settings)
    audit = preflight.Audit(row)

    def inspect(metrics, cfg):
        assert len(metrics["updates"]) == 50
        for epoch in metrics["epochs"][1:]:
            draws = epoch["observations"]["validation"]["observer_draws"]
            assert [d["observers"]["batches"]["values"]["sizes"] for d in draws] == [
                [256, 256, 188]
            ] * 3

    monkeypatch.setattr(audit, "record", inspect)
    current = tmp_path / "on-demand"
    previous = tmp_path / "prefetched"
    exp022.train_cell(row, current, audit=audit)
    policy = exp022.base_performance
    monkeypatch.setattr(
        exp022,
        "base_performance",
        lambda *a, **kw: replace(policy(*a, **kw), dataset_prefetch=1),
    )
    exp022.train_cell(row, previous)
    new = load_json(current / "metrics.json")
    old = load_json(previous / "metrics.json")
    assert new["performance"]["resolved"]["dataset_prefetch"] == 0
    assert old["performance"]["resolved"]["dataset_prefetch"] == 1
    assert new["epochs"] == old["epochs"]
    for filename in ("weights.pth", "weights_final.pth"):
        assert evidence.parameter_digest(
            evidence.checkpoint_tensors(current / filename, settings)
        ) == evidence.parameter_digest(
            evidence.checkpoint_tensors(previous / filename, settings)
        )


def fake_measurements(row):
    audit = preflight.Audit(row)
    train, val = audit.split
    draws = list(range(3)) if audit.student else list(recipe.VALIDATION_DRAW_SEEDS)
    count = len(preflight.batches(train))
    execution = {
        "precision": {
            "requested": "highest",
            "observed": [
                {
                    "device": "cuda",
                    "policy": "highest",
                    "matmul": "highest",
                    "autocast": "off",
                }
            ],
        },
        "dataset_prefetch": 0 if audit.fine else 1,
        "compiler_wrapper": {"selected": "python"},
        "execution_paths": [{"selected": "compiled_blocks"}],
        "compile_mode": "default",
        "cuda_graphs": {"selected": "cuda_graphs", "replayed_updates": count},
    }
    gradients = {
        "global_pre_clip_l2_norm": {
            "updates": count,
            "status": "ok",
            "mean": 1,
            "max": 2,
        },
        "missing_updates": dict.fromkeys(("E_to_I.weight", "I_to_E.weight"), 0),
        "pre_clip_l2_norm": dict.fromkeys(("E_to_I.weight", "I_to_E.weight"), 1),
    }
    validation = {
        "population_rates_hz": {"E": 1, "I": 2},
        "observer_draws": [
            {
                "seed": seed,
                "observers": {"batches": {"values": {"sizes": preflight.batches(val)}}},
            }
            for seed in draws
        ],
    }
    metrics = {
        "precision": {"policy": "highest", "autocast": "off"},
        "performance": {"resolved": execution},
        "batch_counts": {
            "examples": 2 * train,
            "optimizer_updates": 2 * count,
            "microbatches": 2 * count,
            "effective_batch_size": 256,
            "microbatch_size": 256,
        },
        "epochs": [
            {
                "epoch": epoch,
                "observations": {
                    "probes": {},
                    "validation": validation,
                    "gradients": gradients,
                },
                "validation_draws": [{"sample_count": val, "loss": 1}] * 3,
            }
            for epoch in range(3)
        ],
        "updates": [
            {"epoch": epoch, "loss": 1, "encoding": {"sample_indices": range(size)}}
            for epoch in (1, 2)
            for size in preflight.batches(train)
        ],
        "training_timing": {
            "epochs": [{"epoch": 1, "training_s": 5}, {"epoch": 2, "training_s": 2}]
        },
    }
    cfg = {"compiler_recompile_limit": 64, "epochs": 2}
    with preflight.concurrent_compute.highest_precision():
        audit.record(metrics, cfg)
        if audit.recurrent:
            execution["cuda_graphs"]["replayed_updates"] = 0
            with pytest.raises(ValueError, match="replayed updates"):
                audit.record(metrics, cfg)
            execution["cuda_graphs"]["replayed_updates"] = count
    return {
        **audit.data,
        "peak_gpu_allocated_bytes": 80,
        "peak_gpu_reserved_bytes": 100,
        "peak_host_bytes": 200,
        "export_seconds": 1,
        "execution": execution,
        "checkpoints": {"best_validation": {"epoch": 1}, "final_epoch": {"epoch": 2}},
        "settings": {"epochs": 2, "train_images": train, "validation_images": val},
        "calibration_seconds": 1,
        "calibration": {
            "images": train + val,
            "max_mean_error": 0,
            "max_sd_error": 0,
            "poisson_rate_hz": {
                k: {"min": 1, "mean": 2, "max": 3} for k in ("train", "validation")
            },
        },
    }


def test_preflight_report_and_live_gate(tmp_path, monkeypatch):
    from experiments.exp022.code.custom import hpc

    monkeypatch.delenv(preflight.REPORT_ENV, raising=False)
    monkeypatch.setattr(exp022, "production_runtime", lambda cache: None)
    with pytest.raises(ValueError, match=preflight.REPORT_ENV):
        hpc.submit(SimpleNamespace(live=True), {"preflight": None}, {}, None)
    for args in (["--full"], ["--bank", "test", "--tr", "tr01"]):
        with pytest.raises(ValueError, match=preflight.REPORT_ENV):
            exp022.main(args)
    with pytest.raises(ValueError, match="outside"):
        preflight.check_root(evidence.REPO / "experiments/exp022/data/live")
    monkeypatch.setattr(preflight, "identity", lambda: {"commit": "fixed"})
    monkeypatch.setattr(preflight, "gpu_name", lambda: "A100")
    rows = preflight.cases(recipe.configuration())
    assert [preflight.stage(r) for r in rows] == [
        "tr01",
        "tr01",
        "tr01_students",
        "parents",
        "parents",
        "students",
        "sweeps",
        "sweeps",
        "sweeps",
    ]
    assert preflight.estimate(rows[0], 10, [5, 2]) == 106
    assert preflight.estimate(rows[2], 10, [5, 2]) == 26
    with pytest.raises(ValueError, match="positive"):
        preflight.estimate(rows[2], 10, [5, 0])
    ticks = iter(range(0, 400, 10))
    monkeypatch.setattr(preflight, "perf_counter", lambda: next(ticks))
    calls = []

    def launch(cmd, **kwargs):
        assert cmd[1:4] == ["-B", "-m", preflight.MODULE]
        root, name = cmd[-2:]
        row = rows[len(calls) % 9]
        assert name == row["name"]
        calls.append(name)
        write_json_atomic(Path(root) / (name + ".json"), fake_measurements(row))
        return SimpleNamespace(returncode=int(len(calls) == 10))

    monkeypatch.setattr(preflight.subprocess, "run", launch)
    cache = Path("/tmp/mnist")
    root = tmp_path / "fresh"
    path = preflight.run(root, cache)
    assert len(set(calls)) == 9
    monkeypatch.setenv(preflight.REPORT_ENV, str(path))
    ref = preflight.report_reference()
    preflight.require_report(gpu=True)
    with pytest.raises(FileExistsError):
        preflight.run(root, cache)
    case = root / (calls[0] + ".json")
    metrics = load_json(case)
    metrics["validation_batches"].pop()
    with pytest.raises(ValueError, match="validation batches"):
        preflight.validate_measurements(rows[0], metrics)
    write_json_atomic(case, metrics)
    with pytest.raises(ValueError, match="measurements"):
        preflight.require_report()
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        preflight.require_report(reference=ref)
    with pytest.raises(RuntimeError, match="Preflight failed"):
        preflight.run(tmp_path / "failed", cache)
    assert not (tmp_path / "failed/passed.json").exists()
    assert (
        "observed 1"
        in load_json(tmp_path / "failed/report.json")["cases"][calls[0]]["error"]
    )


def test_preflight_parent_epoch_exception(tmp_path):
    rows = preflight.cases(recipe.configuration())
    bank = TrainingBank(tmp_path, {"id": "preflight-test"}, {})
    cfg = recipe.artificial_configuration(
        training_run_id="TR-01", seed=42, source_run=bank.run_id
    )
    cfg["epochs"] = 2
    pins = {}
    for row in rows[:2]:
        name = row["name"]
        directory = tmp_path / name
        directory.mkdir()
        write_json_atomic(directory / "config.json", dict(row["settings"], epochs=2))
        path = directory / "weights_final.pth"
        torch.save(
            dict.fromkeys(recipe.ARTIFICIAL_MAPPING.values(), torch.zeros(1)), path
        )
        pins[name] = {
            "checkpoint": {
                "filename": path.name,
                "training_cell": name,
                "role": "final_epoch",
                "epoch": 2,
                "sha256": file_sha256(path),
            }
        }
    with pytest.raises(ValueError, match="Invalid final-epoch"):
        evidence.checked_parameters(cfg, bank, pins)
    assert set(evidence.checked_parameters(cfg, bank, pins, preflight=True)) == {
        "ping",
        "coba",
    }
    cfg["seed"] = 43
    with pytest.raises(ValueError, match="seed"):
        evidence.checked_parameters(cfg, bank, pins, preflight=True)


def test_quick_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(exp022, "production_runtime", lambda cache: None)
    monkeypatch.setattr(preflight, "identity", lambda: {"commit": "fixed"})
    monkeypatch.setattr(preflight, "gpu_name", lambda: "A100")

    def measure(root, row, definition):
        metrics = fake_measurements(row)
        metrics["settings"] = dict(row["settings"], epochs=2)
        write_json_atomic(root / (row["name"] + ".json"), metrics)

    monkeypatch.setattr(preflight, "measure", measure)
    root = tmp_path / "short"
    exp022.main(["--preflight", str(root), "--mnist-cache", "/tmp/mnist", "--quick"])
    path = root / "report.json"
    monkeypatch.setenv(preflight.REPORT_ENV, str(path))
    preflight.require_report(gpu=True)
    results = load_json(path)["cases"]
    assert sorted(r["metrics"]["validation_batches"] for r in results.values()) == [
        [256, 112],
        [256, 188],
        [256, 256, 188],
    ]
    fine = results["ping__dt0p05__seed42"]["metrics"]
    settings = fine["settings"]
    assert settings["dt"] == 0.05 and settings["t_ms"] == 200
    assert settings["batch_size"] == 256
    assert fine["updates_per_epoch"] == 25 and fine["last_training_batch"] == 156
    row = preflight.cases(recipe.configuration(), quick=True)[0]
    assert row == next(
        r for r in preflight.cases(recipe.configuration()) if r["name"] == row["name"]
    )
    with pytest.raises(ValueError, match="production split"):
        preflight.Audit(dict(row, settings=dict(settings, max_samples=1880)))
    with pytest.raises(ValueError, match="dataset prefetch"):
        preflight.validate_measurements(row, dict(fine, dataset_prefetch=1))
    with pytest.raises(ValueError, match="validation batches"):
        preflight.validate_measurements(row, dict(fine, validation_batches=[188]))
    assert all("estimate_seconds" not in r for r in results.values())
    assert len(preflight.cases(recipe.configuration())) == 9
