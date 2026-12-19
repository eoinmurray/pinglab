"""Validate exp022 scientific and execution contracts.

Run with `uv run pytest experiments/exp022/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from pingstore.library import PingstoreError
from snnlab import analysis as figure_metrics

from experiments.exp022.code import compute as exp022
from experiments.exp022.code import recipe
from experiments.exp022.code.analyse import (
    _gamma_psd,
    bank_composition,
    measure_snapshot,
)
from experiments.exp022.code.custom import bank as bank_io
from experiments.exp022.code.custom import reuse, reuse_contract

CONCRETE_TIERS = (
    "standard",
    "fine_dt",
    "canonical_coba",
    "canonical_ping",
    "variable_rate",
)


def test_registry_has_102_unique_cells_partitioned_once() -> None:
    names = [cell["name"] for cell in recipe.CANONICAL_CELLS]
    assert len(names) == len(set(names)) == 102
    tiered = [
        cell["name"]
        for tier in CONCRETE_TIERS
        for cell in recipe.cells_in_resource_tier(tier)
    ]
    assert sorted(tiered) == sorted(names)


def test_compact_epoch_records_feed_training_summaries(tmp_path):
    rows = [
        {"ep": 1, "acc": 80, "rate_e": 5, "rate_i": 20, "contrast": 0.4},
        {
            "ep": 2,
            "acc": 90,
            "test_rate_e": 6,
            "test_rate_i": 21,
            "contrast": 0.6,
        },
    ]
    (tmp_path / "metrics.json").write_text(json.dumps({"epochs": rows}))
    assert bank_io.training_curve(tmp_path) == ([1, 2], [80.0, 90.0])
    assert bank_io.final_rates(tmp_path) == (6.0, 21.0)


def test_tr02_registry_uses_explicit_hz_targets() -> None:
    cells = [
        cell for cell in recipe.CANONICAL_CELLS if cell["training_run_id"] == "TR-02"
    ]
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


def test_exp110_coba_damping_scope_includes_every_coba_cell() -> None:
    replacements = reuse_contract.replacement_cells()
    assert len(replacements) == 21
    assert {cell["model"] for cell in replacements} == {"coba"}
    assert {(cell["training_run_id"], cell["family"]) for cell in replacements} == {
        ("TR-01", "canonical"),
        ("TR-02", "activity_frontier"),
    }
    assert {
        cell["rate_target_hz"]
        for cell in replacements
        if cell["training_run_id"] == "TR-02"
    } == {
        None,
        25.0,
        10.0,
        5.0,
        2.5,
        1.0,
    }
    for cell in replacements:
        cfg = recipe.training_settings(cell, *recipe.cell_samples_epochs(cell))
        assert cfg["v_grad_dampen"] == 1000 and cfg["ei_strength"] == 0
        contract = recipe.scientific_contract(cell, *recipe.cell_samples_epochs(cell))
        assert contract["optimizer"]["voltage_gradient_damping_divisor"] == 1000


def test_replacement_projection_retains_science_and_moves_execution_metadata(
    tmp_path: Path,
) -> None:
    trained = tmp_path / "trained"
    target = tmp_path / "target"
    trained.mkdir()
    target.mkdir()
    history = [{"ep": 1, "samples": 10}]
    (trained / "metrics.jsonl").write_text(json.dumps(history[0]) + "\n")
    for directory in (trained, target):
        (directory / "weights.pth").write_bytes(b"best")
        (directory / "weights_final.pth").write_bytes(b"final")
    (target / "config.json").write_text(
        json.dumps(
            {
                "v_grad_dampen": 1000,
                "ei_strength": 0,
                "bank_id": "working",
                "device": "cuda",
            }
        )
    )
    (target / "metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "v_grad_dampen": 1000,
                    "ei_strength": 0,
                    "bank_manifest_sha256": "digest",
                },
                "checkpoints": {},
                "total_elapsed_s": 1.0,
            }
        )
    )
    metadata = reuse._project_new_cell(trained, target)
    config = json.loads((target / "config.json").read_text())
    metrics = json.loads((target / "metrics.json").read_text())
    assert config == {"v_grad_dampen": 1000, "ei_strength": 0}
    assert metrics["config"] == {"v_grad_dampen": 1000, "ei_strength": 0}
    assert metrics["epochs"] == history
    assert metadata["config.json"]["root"]["bank_id"] == "working"
    assert metadata["metrics.json"]["config"]["bank_manifest_sha256"] == "digest"


def test_downstream_contract_interface_is_isolated_and_fail_closed() -> None:
    cells = recipe.training_run_cells("TR-06")
    assert len(cells) == 3
    cells[0]["input_rates_hz"].append(999.0)
    assert 999.0 not in recipe.training_run_cell("TR-06", seed=42)["input_rates_hz"]
    assert recipe.training_run_values("TR-06", "seed") == (42, 43, 44)
    with pytest.raises(ValueError, match="unknown exp022 training-run ID"):
        recipe.training_run_cells("TR-99")
    with pytest.raises(ValueError, match="expected one TR-02 cell"):
        recipe.training_run_cell("TR-02", seed=42)
    with pytest.raises(ValueError, match="cell contract mismatch"):
        recipe.require_training_run_cells("TR-06", {"invented-cell"})


def test_bank_python_identity_stays_inside_environment(
    monkeypatch, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python"
    python.write_text("")
    monkeypatch.setattr(exp022.sys, "executable", str(bin_dir / "python3"))
    assert exp022.python_executable() == str(python)


def test_bank_python_identity_normalizes_parent_alias(
    monkeypatch, tmp_path: Path
) -> None:
    real_bin = tmp_path / "real" / "venv" / "bin"
    real_bin.mkdir(parents=True)
    python = real_bin / "python"
    python.write_text("")
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "real", target_is_directory=True)
    monkeypatch.setattr(
        exp022.sys, "executable", str(alias / "venv" / "bin" / "python3")
    )
    assert exp022.python_executable() == str(python)


def test_exp022_display_path_accepts_external_bank_root(tmp_path: Path) -> None:
    external = tmp_path / "bank" / "derived"
    assert bank_io._display_path(external) == external


def test_training_root_must_be_explicit(monkeypatch) -> None:
    monkeypatch.setattr(bank_io, "TRAINING_ROOT", None)
    with pytest.raises(RuntimeError, match="training root is not configured"):
        bank_io.training_root()


@pytest.mark.parametrize("family,run_id", recipe.TRAINING_RUN_IDS.items())
def test_registry_training_run_identity(family: str, run_id: str) -> None:
    cells = [cell for cell in recipe.TRAINING_CELLS if cell["family"] == family]
    assert cells
    assert {cell["training_run_id"] for cell in cells} == {run_id}


def test_tr07_low_input_controls_use_production_contract():
    cells = [c for c in recipe.CANONICAL_CELLS if c["training_run_id"] == "TR-07"]
    assert len(cells) == 12
    for cell in cells:
        cfg = recipe.training_settings(cell, 7000, 50)
        assert cfg["w_in"] == [cell["w_in"], cell["w_in"] * 0.1]
        assert (
            cfg["fr_reg_upper_target_hz"] == 1 and cfg["fr_reg_upper_strength"] == 0.041
        )


def test_all_resolved_settings_keep_family_contract():
    for cell in recipe.CANONICAL_CELLS:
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


def test_all_resolved_cells_have_complete_scientific_contract(tmp_path: Path) -> None:
    contracts = []
    for cell in recipe.CANONICAL_CELLS:
        samples, epochs = recipe.cell_samples_epochs(cell)
        args = recipe.training_settings(cell, samples, epochs)
        resolved = exp022.resolved_parameters(
            cell,
            args,
            samples,
            epochs,
            scientific_contract=recipe.scientific_contract(cell, samples, epochs),
        )
        contract = resolved["scientific_contract"]
        contracts.append(contract)
        assert contract["input"]["channels"] == 784
        assert contract["topology"] == {
            "excitatory_neurons": 1024,
            "inhibitory_neurons": 256,
            "output_neurons": 10,
            "output_population": "spiking_lif",
            "ei_loop_enabled": cell["model"] != "coba",
        }
        assert contract["dynamics"]["tau_ampa_ms"] == 2.0
        assert contract["constraints"]["dales_law"] is True
        assert contract["optimizer"]["weight_decay"] == 0.0
        assert contract["optimizer"]["gradient_clip_norm"] == 1.0
        assert contract["dataset"]["optimizer_train_samples"] == round(samples * 0.9)
        assert contract["dataset"]["validation_samples"] == samples - round(
            samples * 0.9
        )
        assert contract["dataset"]["official_test_samples"] == 10000
        assert contract["dataset"]["official_test_used_during_training"] is False
        if cell["family"] == "variable_rate":
            assert contract["input"]["rate_hz"] is None
            assert contract["input"]["rate_distribution_hz"] == list(
                recipe.VARIABLE_RATE_TRAINING_RATES_HZ
            )
        else:
            assert contract["input"]["rate_hz"] == 25.0
            assert contract["input"]["rate_distribution_hz"] is None

    assert len(contracts) == 102


def test_every_production_setting_has_a_saved_scientific_projection(
    tmp_path: Path,
) -> None:
    for cell in recipe.CANONICAL_CELLS:
        samples, epochs = recipe.cell_samples_epochs(cell)
        args = recipe.training_settings(cell, samples, epochs)
        parameters = exp022.resolved_parameters(
            cell,
            args,
            samples,
            epochs,
            scientific_contract=recipe.scientific_contract(cell, samples, epochs),
        )
        row = {"parameters": parameters}
        expected = exp022._expected_config(row)
        assert expected


def test_validator_rejects_each_resolved_scientific_config_mismatch(
    tmp_path: Path,
) -> None:
    cell = recipe.PLANNED_VARIABLE_RATE_CELLS[0]
    samples, epochs = 100, 2
    args = recipe.training_settings(cell, samples, epochs)
    row = {
        "name": cell["name"],
        "training_run_id": cell["training_run_id"],
        "resource_tier": "variable_rate",
        "output_directory": str(tmp_path / "cells" / cell["name"]),
        "parameters": exp022.resolved_parameters(
            cell,
            args,
            samples,
            epochs,
            scientific_contract=recipe.scientific_contract(cell, samples, epochs),
        ),
    }
    directory = _write_valid_cell(row)
    expected = exp022._expected_config(row)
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
        result = exp022.validate_cell(row, load_checkpoint=False)
        assert not result["valid"], key
        assert any(f"config {key} mismatch" in reason for reason in result["reasons"])
        (directory / "config.json").write_text(json.dumps(original))


def _manifest_cell(tmp_path, *, epochs=2, samples=100):
    cell = recipe.PLANNED_VARIABLE_RATE_CELLS[0]
    return {
        "name": cell["name"],
        "training_run_id": "TR-06",
        "resource_tier": "variable_rate",
        "output_directory": str(tmp_path / "cells" / cell["name"]),
        "parameters": exp022.resolved_parameters(
            cell, recipe.training_settings(cell, samples, epochs), samples, epochs
        ),
    }


def _write_valid_cell(row: dict) -> Path:
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True, exist_ok=True)
    expected = exp022._expected_config(row)
    identity = {
        "training_cell_name": row["name"],
        "training_run_id": row["training_run_id"],
        "bank_resolved_parameters": row["parameters"],
    }
    roles = ("W_in", "W_out", "W_EE_1", "W_EI_1", "W_IE_1", "W_II_1")
    initialization = {
        role: {
            "distribution": "lower_clamped_normal",
            "zeros_remain_trainable": True,
            "requested_initial_zero_fraction": (
                expected.get("w_in_initial_zero_fraction", 0.0)
                if role == "W_in"
                else 0.0
            ),
            "statistics": {"n_parameters": 1},
        }
        for role in roles
    }
    config = {**expected, **identity, "weight_initialization": initialization}
    (directory / "config.json").write_text(json.dumps(config))
    epochs = row["parameters"]["epochs"]
    samples = round(row["parameters"]["max_samples"] * 0.9)
    (directory / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps({"ep": epoch, "samples": samples, "acc": 10.0})
            for epoch in range(1, epochs + 1)
        )
        + "\n"
    )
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
            "sha256": exp022.sha256_file(directory / "weights.pth"),
        },
        "final_epoch": {
            "filename": "weights_final.pth",
            "epoch": epochs,
            "sha256": exp022.sha256_file(directory / "weights_final.pth"),
        },
    }
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                **identity,
                "config": {**expected, "weight_initialization": initialization},
                "best_epoch": 1,
                "checkpoints": checkpoints,
                "weight_final": {role: {"zero_fraction": 0.0} for role in roles},
            }
        )
    )
    return directory


def test_validator_states_and_valid_checkpoint(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    assert exp022.validate_cell(row)["state"] == "missing"
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    assert exp022.validate_cell(row)["state"] == "partial"
    directory.rename(tmp_path / "discarded")
    _write_valid_cell(row)
    assert exp022.validate_cell(row) == {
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
    metrics["checkpoints"]["best_validation"]["sha256"] = exp022.sha256_file(
        directory / "weights.pth"
    )
    (directory / "metrics.json").write_text(json.dumps(metrics))
    assert exp022.validate_cell(row) == {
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
        for reason in exp022.validate_cell(row)["reasons"]
    )
    _write_valid_cell(row)
    config = json.loads((directory / "config.json").read_text())
    config["seed"] = 44
    (directory / "config.json").write_text(json.dumps(config))
    assert any(
        "seed mismatch" in reason for reason in exp022.validate_cell(row)["reasons"]
    )
    config["seed"] = 42
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "metrics.jsonl").write_text(
        json.dumps({"ep": 1, "samples": 100}) + "\n"
    )
    assert any("epoch 2" in reason for reason in exp022.validate_cell(row)["reasons"])


def test_preserve_partial_never_overwrites(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    (directory / "broken.txt").write_text("evidence")
    preserved = exp022.preserve_partial(directory)
    assert (
        preserved is not None and (preserved / "broken.txt").read_text() == "evidence"
    )
    assert not directory.exists()


def test_status_identifies_retry_cells(tmp_path: Path) -> None:
    complete = _manifest_cell(tmp_path)
    missing = {
        **_manifest_cell(tmp_path),
        "name": "missing",
        "output_directory": str(tmp_path / "cells" / "missing"),
    }
    _write_valid_cell(complete)
    status = exp022.summarize_status(
        {
            "bank_id": "test",
            "bank_root": str(tmp_path),
            "cells": [complete, missing],
        }
    )
    assert status["counts"] == {"complete": 1, "missing": 1}
    assert status["retry_cells"] == ["missing"]


def test_bank_worker_does_not_touch_valid_cell(tmp_path: Path, monkeypatch) -> None:
    row = _manifest_cell(tmp_path)
    directory = _write_valid_cell(row)
    before = exp022.sha256_file(directory / "weights.pth")
    manifest = {
        "bank_id": "test",
        "manifest_sha256": "abc",
        "repository": {"commit": "deadbeef", "dirty": False},
        "bank_root": str(tmp_path),
        "cells": [row],
    }
    monkeypatch.setattr(exp022, "_checked_bank_manifest", lambda _path: manifest)
    monkeypatch.setattr(
        exp022.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("valid cell must not launch training"),
    )
    assert exp022._train_bank_cell(tmp_path / "bank.json", row["name"]) == 0
    assert exp022.sha256_file(directory / "weights.pth") == before


def _attempt_manifest(tmp_path: Path, row: dict) -> dict:
    return {
        "bank_id": "test",
        "manifest_sha256": "abc",
        "repository": {"commit": "deadbeef", "dirty": False},
        "bank_root": str(tmp_path),
        "cells": [row],
        "_runtime_commands": {row["name"]: ["tool", "train"]},
    }


def test_running_cell_is_reported_and_excluded_from_retry(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    record, lock = exp022.acquire_attempt(manifest, row)
    status = exp022.summarize_status(manifest, load_checkpoint=False)
    assert status["cells"][0]["state"] == "running"
    assert status["retry_cells"] == []
    exp022.status_path(manifest, row["name"]).unlink()
    lock_only_status = exp022.summarize_status(manifest, load_checkpoint=False)
    assert lock_only_status["cells"][0]["state"] == "running"
    assert lock_only_status["retry_cells"] == []
    exp022.release_attempt(lock, record["attempt_id"])


def test_duplicate_attempt_cannot_move_live_output(tmp_path: Path, monkeypatch) -> None:
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    record, lock = exp022.acquire_attempt(manifest, row)
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    evidence = directory / "live.txt"
    evidence.write_text("still writing")
    monkeypatch.setattr(exp022, "_checked_bank_manifest", lambda _path: manifest)
    with pytest.raises(RuntimeError, match="active attempt"):
        exp022._train_bank_cell(tmp_path / "bank.json", row["name"])
    assert evidence.read_text() == "still writing"
    assert not (tmp_path / "failed").exists()
    exp022.release_attempt(lock, record["attempt_id"])


def test_stale_attempt_requires_explicit_recovery(tmp_path: Path) -> None:
    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    record, lock = exp022.acquire_attempt(manifest, row)
    status_file = exp022.status_path(manifest, row["name"])
    stale = json.loads(status_file.read_text())
    stale["pid"] = 999_999_999
    exp022.atomic_json(status_file, stale)
    status = exp022.summarize_status(manifest, load_checkpoint=False)
    assert status["cells"][0]["state"] == "stale"
    assert status["retry_cells"] == []
    assert status["recoverable_cells"] == [row["name"]]
    with pytest.raises(RuntimeError, match="use --recover-stale"):
        exp022.acquire_attempt(manifest, row)
    recovered, recovered_lock = exp022.acquire_attempt(
        manifest, row, recover_stale=True
    )
    assert recovered["attempt_id"] != record["attempt_id"]
    exp022.release_attempt(recovered_lock, recovered["attempt_id"])
    lock.unlink(missing_ok=True)


def test_failed_native_training_without_metrics_records_failure(tmp_path, monkeypatch):
    from experiments.exp022.code import compute as training

    row = _manifest_cell(tmp_path)
    manifest = _attempt_manifest(tmp_path, row)
    monkeypatch.setattr(exp022, "_checked_bank_manifest", lambda _: manifest)
    monkeypatch.setattr(exp022, "_gpu_metadata", lambda: {"available": False})

    def fail(*args):
        raise RuntimeError("native training failed")

    monkeypatch.setattr(training, "train_cell", fail)
    with pytest.raises(RuntimeError, match="native training failed"):
        exp022._train_bank_cell(tmp_path / "bank.json", row["name"])
    assert (
        json.loads((Path(row["output_directory"]) / "attempt.json").read_text())[
            "state"
        ]
        == "failed"
    )


def test_preserve_partial_avoids_timestamp_collision(
    tmp_path: Path, monkeypatch
) -> None:
    row = _manifest_cell(tmp_path)
    directory = Path(row["output_directory"])
    directory.mkdir(parents=True)
    (directory / "evidence").write_text("new")
    monkeypatch.setattr(exp022, "utc_now", lambda: "2026-08-11T00:00:00+00:00")
    occupied = tmp_path / "failed" / row["name"] / "2026-08-11T00-00-00+00-00"
    occupied.mkdir(parents=True)
    preserved = exp022.preserve_partial(directory)
    assert preserved is not None
    assert preserved.name.endswith("-1")
    assert (preserved / "evidence").read_text() == "new"


def _write_checked_manifest(
    tmp_path: Path, monkeypatch, tier: str = "variable_rate"
) -> Path:
    monkeypatch.setattr(exp022, "git_identity", lambda _repo: ("deadbeef", False))
    monkeypatch.setattr(
        exp022,
        "lock_identity",
        lambda _repo: {"path": "uv.lock", "sha256": "lock"},
    )
    from experiments.exp022.code import compute as training

    monkeypatch.setattr(training, "execution_identity", lambda: {"fixture": True})
    cells = recipe.cells_in_resource_tier(tier)
    payload = exp022.create_manifest(
        repo=exp022.REPO,
        bank_root=tmp_path,
        bank_id="checked",
        cells=cells,
        tier_for=recipe.cell_resource_tier,
        samples_epochs=recipe.cell_samples_epochs,
        build_settings=recipe.training_settings,
        scientific_contract_for=recipe.scientific_contract,
        selection_tier=tier,
    )
    path = tmp_path / "bank.json"
    exp022.write_manifest(path, payload)
    return path


@pytest.mark.parametrize(
    "mutation",
    [
        "command",
        "command_shell",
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
    payload = exp022.load_manifest(path)
    payload.pop("manifest_sha256")
    if mutation == "command":
        payload["cells"][0]["command"][-1] = "tampered"
    elif mutation == "command_shell":
        payload["cells"][0]["command_shell"] += " --tampered"
    elif mutation == "output_directory":
        payload["cells"][0]["output_directory"] = str(tmp_path.parent / "escape")
    elif mutation == "required_outputs":
        payload["cells"][0]["required_outputs"] = ["weights.pth"]
    elif mutation == "duplicate":
        payload["cells"].append(dict(payload["cells"][0]))
    else:
        payload["cells"].pop()
    exp022.write_manifest(path, payload)
    with pytest.raises(SystemExit):
        exp022._checked_bank_manifest(path)


def test_bank_creation_refuses_existing_destination(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "bank"
    root.mkdir()
    evidence = root / "keep.txt"
    evidence.write_text("existing work")
    with pytest.raises(SystemExit, match="already exists"):
        exp022._handle_bank_cli(["--bank-create", str(root)])
    assert evidence.read_text() == "existing work"


def test_hpc_array_uses_frozen_cells_and_shared_wrapper(tmp_path: Path) -> None:
    from experiments.exp022.code.custom import hpc

    plan = {
        "account": "gpu-account",
        "partition": "ampere",
        "walltime": "01:00:00",
        "collector_walltime": "00:30:00",
        "cpus": 4,
        "memory_gb": 32,
        "partitions": [["a"], ["b"], ["c"]],
        "concurrency": 2,
    }
    command = hpc.command(plan, tmp_path / "plan.json", "compute")
    assert "--array=0-2%2" in command
    assert str(exp022.REPO / "libraries/hpc/slurm-stage.sbatch") in command
    assert command[-1] == "exp022"


def test_mnist_link_helper_accepts_existing_concurrent_and_stale_links(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    (cache / "MNIST").mkdir(parents=True)
    link = tmp_path / "mnist"
    helper = exp022.REPO / "libraries" / "hpc" / "ensure-mnist-link.sh"
    commands = [[str(helper), str(cache), str(link)] for _ in range(2)]
    processes = [subprocess.Popen(command) for command in commands]
    assert [process.wait() for process in processes] == [0, 0]
    subprocess.run(commands[0], check=True)
    assert link.resolve() == cache.resolve()
    stale_target = tmp_path / "stale-cache"
    stale_target.mkdir()
    link.unlink()
    link.symlink_to(stale_target, target_is_directory=True)
    subprocess.run(commands[0], check=True)
    assert link.is_symlink()
    assert link.resolve() == cache.resolve()
    link.unlink()
    link.mkdir()
    refused = subprocess.run(commands[0], capture_output=True, text=True)
    assert refused.returncode == 2
    assert "is not a symlink" in refused.stderr
    assert link.is_dir()


def test_wilkes_modules_load_in_sanitized_environment(tmp_path: Path) -> None:
    calls = tmp_path / "module-calls.txt"
    initializer = tmp_path / "modules.sh"
    initializer.write_text(
        'module() { printf "%s\\n" "$*" >> "$EXP022_MODULE_CALLS"; }\n'
    )
    helper = exp022.REPO / "libraries" / "hpc" / "load-wilkes-modules.sh"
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


"""Physical-time checks for the collection's nonintegral analysis bins."""


def periodic_raster(dt, period_ms=30.0, duration_ms=1800.0):
    raster = np.zeros((round(duration_ms / dt), 10), dtype=bool)
    events = np.rint(np.arange(0, duration_ms, period_ms) / dt).astype(int)
    raster[events] = True
    return raster


@pytest.mark.parametrize("dt", [0.05, 0.1, 0.2, 0.3, 0.6])
def test_spectrum_reports_physical_frequency_across_timestep_grid(dt):
    frequencies, power, peak = _gamma_psd(periodic_raster(dt), dt)
    assert frequencies.shape == power.shape
    assert peak == pytest.approx(1000 / 30, abs=0.7)


@pytest.mark.parametrize("dt", [0.1, 0.3, 0.6])
def test_autocorrelation_lags_and_scalar_lookup_use_physical_time(dt):
    raster = periodic_raster(dt)
    lags, ac = figure_metrics.spike_autocorrelogram(raster, dt, max_lag_ms=60)
    window = (lags >= 20) & (lags <= 40)
    peak_lag = lags[window][np.argmax(ac[window])]
    assert peak_lag == pytest.approx(30, abs=1.2)
    # IEI bins remain physical milliseconds and can differ from the AC bins.
    result = figure_metrics.rhythmicity_scalars(
        lags, ac, np.array([30.0]), np.array([1]), bio_lag_ms=30.0
    )
    expected = ac[round(30 / (lags[1] - lags[0]))]
    assert result["biophysical"] == expected
    assert result["iei_anchored"] == expected


@pytest.mark.parametrize("dt,steps", [(0.1, 2000), (0.3, 666), (0.6, 333)])
def test_snapshot_rate_integral_preserves_spike_counts_in_partial_bin(
    tmp_path, dt, steps
):
    spikes = np.zeros((steps, 2), dtype=bool)
    spikes[-1] = True
    source, destination = tmp_path / "recording.npz", tmp_path / "rasters.npz"
    np.savez(source, spk_e=spikes, spk_i=spikes, dt=np.float32(dt))
    measure_snapshot(source, destination)
    with np.load(destination) as measured:
        assert measured["bin_widths_ms"].sum() == pytest.approx(steps * dt)
        assert len(measured["bin_widths_ms"]) == 200
        assert measured["bin_widths_ms"][-1] == pytest.approx(1.0 if dt == 0.1 else 0.8)
        for population in ("e", "i"):
            integrated = (
                np.sum(measured[f"{population}_rate"] * measured["bin_widths_ms"])
                / 1000
            )
            assert integrated == pytest.approx(1.0)
            assert measured[f"{population}_hz"] == pytest.approx(1000 / (steps * dt))


def test_bank_composition_rejects_overlap_or_missing_cells():
    record = {
        "inputs": {"retained_bank": {"run_id": "source", "payload_digest": "digest"}},
        "bank_reuse": {
            "plan": {
                "reused_cells": ["old"],
                "new_cells": ["new"],
                "diagnostic_policy": "regenerate_all",
            }
        },
    }
    result = bank_composition(record, {"old", "new"})
    assert result["reused_cells"] == result["new_cells"] == 1
    with pytest.raises(PingstoreError, match="partition"):
        bank_composition(record, {"old", "new", "missing"})
    record["bank_reuse"]["plan"]["new_cells"].append("old")
    with pytest.raises(PingstoreError, match="partition"):
        bank_composition(record, {"old", "new"})


from experiments.exp022 import code as bank_recipe
from experiments.exp022.code import compute as exp022_compute


def test_exp022_planned_bank_targets_exp082() -> None:
    cells = bank_recipe.PLANNED_VARIABLE_RATE_CELLS
    assert [cell["name"] for cell in cells] == [
        "ping__variable_rate__seed42",
        "ping__variable_rate__seed43",
        "ping__variable_rate__seed44",
    ]
    assert all(cell["consumer"] == "exp082" for cell in cells)
    assert all(cell["readout"] == "spike-count" for cell in cells)
    assert all(cell["status"] == "ready_to_train" for cell in cells)
    assert all(cell["training_run_id"] == "TR-06" for cell in cells)
    assert all(
        tuple(cell["input_rates_hz"]) == bank_recipe.VARIABLE_RATE_TRAINING_RATES_HZ
        for cell in cells
    )
    assert all(cell in bank_recipe.CANONICAL_CELLS for cell in cells)


def test_exp022_variable_rate_settings():
    cell = bank_recipe.PLANNED_VARIABLE_RATE_CELLS[0]
    cfg = bank_recipe.training_settings(cell, 7000, 50)
    assert (
        cfg["readout_mode"] == "spike-count"
        and tuple(cfg["input_rates"]) == recipe.VARIABLE_RATE_TRAINING_RATES_HZ
    )


def test_exp022_wilkes_resource_tiers_partition_registry() -> None:
    expected = {
        "standard": 90,
        "fine_dt": 3,
        "canonical_coba": 3,
        "canonical_ping": 3,
        "variable_rate": 3,
    }
    tiered_names = []
    for tier, count in expected.items():
        cells = bank_recipe.cells_in_resource_tier(tier)
        assert len(cells) == count
        assert all(bank_recipe.cell_resource_tier(cell) == tier for cell in cells)
        tiered_names.extend(cell["name"] for cell in cells)

    assert sorted(tiered_names) == sorted(
        cell["name"] for cell in bank_recipe.CANONICAL_CELLS
    )


def test_training_run_ids_match_documented_families() -> None:
    by_family = {
        family: {
            cell["training_run_id"]
            for cell in bank_recipe.TRAINING_CELLS
            if cell["family"] == family
        }
        for family in bank_recipe.TRAINING_RUN_IDS
    }
    assert by_family == {
        family: {run_id} for family, run_id in bank_recipe.TRAINING_RUN_IDS.items()
    }


def test_completed_cell_artifacts_are_stamped_with_training_run_id(
    tmp_path,
    monkeypatch,
) -> None:
    cell = bank_recipe.PLANNED_VARIABLE_RATE_CELLS[0]
    directory = tmp_path / cell["name"]
    directory.mkdir()
    (directory / "config.json").write_text('{"mode": "train"}\n')
    (directory / "metrics.json").write_text('{"config": {"epochs": 50}}\n')
    monkeypatch.setitem(
        exp022_compute._stamp_training_run_identity.__globals__,
        "cell_dir",
        lambda _name: directory,
    )

    exp022_compute._stamp_training_run_identity(cell)

    config = exp022_compute.json.loads((directory / "config.json").read_text())
    metrics = exp022_compute.json.loads((directory / "metrics.json").read_text())
    assert config["training_run_id"] == "TR-06"
    assert config["training_cell_name"] == cell["name"]
    assert metrics["training_run_id"] == "TR-06"
    assert metrics["config"]["training_run_id"] == "TR-06"


def test_native_training_snapshots_capture_final_and_selected_weights(
    tmp_path, monkeypatch
):
    from experiments.exp022.code import compute as training

    cell = recipe.CANONICAL_CELLS[0]
    cfg = recipe.training_settings(cell, 4, 2)
    cfg.update(n_in=2, n_hidden=4, n_inh=2, hidden_sizes=[4], t_ms=2.0, batch_size=2)
    monkeypatch.setattr(recipe, "training_settings", lambda *args: dict(cfg))
    monkeypatch.setattr(training, "execution_identity", lambda: {"fixture": True})
    pixels = np.zeros((4, 2), dtype=np.float32)
    labels = np.zeros(4, dtype=np.int64)
    monkeypatch.setattr(
        training,
        "load_dataset",
        lambda *args, **kwargs: (pixels, pixels, labels, labels),
    )
    monkeypatch.setattr(training, "reference_measurements", lambda *args: {})
    epochs = []

    def train_epoch(model, *args):
        epochs.append(len(epochs) + 1)
        with torch.no_grad():
            for value in model.parameter_map().values():
                value.fill_(epochs[-1])
        return {"loss": 1.0}

    monkeypatch.setattr(training, "train_epoch", train_epoch)
    monkeypatch.setattr(
        training,
        "validate_epoch",
        lambda *args: {"test_loss": float(len(epochs)), "acc": 90.0},
    )
    directory = tmp_path / "native-training"
    training.train_cell(cell, directory, 4, 2)
    for prefix, expected in [("training", 2), ("best-validation", 1)]:
        snapshot = directory / prefix / "end"
        metadata = json.loads((snapshot / "snapshot.json").read_text())
        assert metadata["stage"] == "end"
        assert not (directory / prefix / "start").exists()
        with np.load(snapshot / "parameters.npz") as arrays:
            for spec in metadata["parameters"].values():
                np.testing.assert_array_equal(arrays[spec["key"]], expected)


def test_tr08_registry_preserves_fine_tuning_protocol():
    cells = recipe.training_run_cells("TR-08")
    assert len(cells) == 18
    assert {c["family"] for c in cells} == {"artificial_inhibition"}
    assert {c["epochs"] for c in cells} == {10}
    assert {c["seed"] for c in cells} == {42, 43, 44}
    assert {c["refractory_timing"] for c in cells} == {"legacy_coba"}
    assert len(recipe.CANONICAL_CELLS) == 102
    assert recipe.cell_samples_epochs(cells[0]) == (7000, 10)
    with pytest.raises(ValueError, match="source-pinned"):
        recipe.training_settings(cells[0], 7000, 50)
    with pytest.raises(ValueError, match="recorded artificial_configuration"):
        recipe.scientific_contract(cells[0], 7000, 50)
    actual = [
        c["name"]
        for c in recipe.CANONICAL_CELLS + list(cells)
        if c["family"] != "artificial_inhibition" or c["seed"] == 42
    ]
    assert len(recipe.cells_for_names(actual)) == 108
    with pytest.raises(ValueError):
        recipe.cells_for_names(actual + ["invented_model"])


def test_tr08_configuration_has_no_deleted_implicit_source():
    for cfg in recipe.artificial_sweep_configurations():
        assert cfg["training_family"] == "artificial_inhibition"
        assert cfg["training_run_id"] == "TR-08"
        assert cfg["source_run"] is None and cfg["source_digest"] is None
        assert (
            cfg["epochs"] == 10
            and cfg["inhibition_method"] == "poisson_moment_matched_v1"
        )
        assert cfg["rate_penalty"] == (0 if cfg["rate_target_hz"] is None else 0.041)
    from experiments.exp022.code.custom.artificial_compute import load_source

    with pytest.raises(ValueError, match="explicit --source"):
        load_source(recipe.artificial_configuration())


def test_complete_candidate_includes_all_students_before_publication(
    tmp_path, monkeypatch
):
    from pingstore import live

    from experiments.exp022.code import analyse
    from experiments.exp022.code.custom import artificial_compute

    monkeypatch.setattr(exp022, "REPO", tmp_path)
    monkeypatch.setattr(live, "capture_code", lambda root: {"git_commit": "fixture"})
    slot = live.workspace(tmp_path / "experiments", "exp022")
    for destination in (
        slot / "compute/export",
        slot.parent / "archive/test/compute/export",
    ):
        with pytest.raises(PingstoreError):
            exp022._writable_compute_root(destination)

    def student(task, bank, pins, *, rate_target_hz):
        assert len(pins) == 12
        cfg = recipe.artificial_configuration(
            rate_target_hz=rate_target_hz, source_run=bank.run_id
        )
        for key in ["coba_cell", "ping_cell"]:
            assert cfg[key] in pins
            artificial_compute.validate_source_configuration(
                json.loads(bank.file(cfg[key], "config.json").read_text()), cfg
            )
        history = [
            dict(
                epoch=j,
                validation_cross_entropies={"objective[0]": abs(3 - j)},
                validation_accuracy=0.8,
                observations={"validation": {"population_rates_hz": {"E": 4}}},
            )
            for j in range(11)
        ]
        (task.export / "native-metrics.json").write_text(
            json.dumps({"epochs": history})
        )
        return cfg

    def fake_bank(run):
        import hashlib

        exp022._writable_compute_root(run.export / "cells")
        for cell in recipe.CANONICAL_CELLS:
            if cell["training_run_id"] == "TR-02" and cell["seed"] == 42:
                directory = run.export / cell["name"]
                directory.mkdir()
                settings = recipe.training_settings(cell, 7000, 50)
                (directory / "config.json").write_text(json.dumps(settings))
                (directory / "weights_final.pth").write_bytes(b"fixture")
                pin = dict(
                    filename="weights_final.pth",
                    epoch=50,
                    sha256=hashlib.sha256(b"fixture").hexdigest(),
                )
                (directory / "metrics.json").write_text(
                    json.dumps(
                        dict(config={"epochs": 50}, checkpoints={"final_epoch": pin})
                    )
                )

    monkeypatch.setattr(artificial_compute, "train_student", student)
    with exp022.bank_stage(recipe.configuration()) as run:
        fake_bank(run)
    hashes = live.verify(slot)
    rows = list(analyse.students(live.read_stage(slot, "compute")))
    assert len(rows) == 6 and all(row["best_epoch"] == 3 for row, _, _ in rows)

    def fail(*args, **kwargs):
        raise ValueError("adaptation failed")

    monkeypatch.setattr(artificial_compute, "train_student", fail)
    with (
        pytest.raises(ValueError, match="adaptation failed"),
        exp022.bank_stage(recipe.configuration()) as run,
    ):
        fake_bank(run)
    assert live.verify(slot) == hashes
