"""Run the independent compute stage for exp022.

Invoke this CLI from the repository root. The experiment-local implementation
owns argument validation, explicit source pins and experiment stage completion.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from snnlab import sim
from snnlab.lang import duration_steps
from snnlab.sim import encode_images_poisson, load_dataset, resolve_device

from experiments.exp022.code import recipe
from experiments.exp022.code.custom import bank as bank_io
from experiments.exp022.code.custom import network_artifacts, observations, portable
from experiments.exp022.code.custom.checkpoints import (
    public_provenance,
    checkpoint_tensors,
    resolve_checkpoint,
)
from experiments.exp022.code.custom.network_artifacts import (
    parameter_file,
    record_snapshot_policy,
    save_bundle,
    save_selected_snapshot,
)
from experiments.recordings import (
    Recording,
    describe_trial,
    file_sha256,
    metadata_hashes,
    read_recording,
    trial_summary,
)
from libraries import portable_snapshots
from libraries import scientific_precision as precision
from libraries.atomic import load_json, operation_lock, replacement, write_json_atomic
from libraries.rerun_evidence import (
    paired_name,
    require_student_results,
    selected_checkpoint,
    training_digest,
    training_paths,
    tree_digest,
    verify_backup,
    verify_training_stage,
)

REPO = Path(__file__).resolve().parents[3]

SCHEMA = "pinglab.exp022.bank"
SCHEMA_VERSION = 4
REQUIRED_CELL_FILES = (
    "config.json",
    "metrics.json",
    "metrics.jsonl",
    "weights.pth",
    "weights_final.pth",
)


def python_executable() -> str:
    """Return a stable venv shim across aliases such as /tmp and /private/tmp."""
    executable = Path(sys.executable)
    canonical = executable.parent.resolve() / "python"
    return str(canonical if canonical.is_file() else executable)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_identity(repo: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return commit, dirty


def lock_identity(repo: Path) -> dict[str, Any]:
    path = repo / "uv.lock"
    return {
        "path": "uv.lock",
        "sha256": sha256_file(path) if path.exists() else None,
    }


def resolved_parameters(cell, settings, max_samples, epochs, scientific_contract=None):
    result = {
        "training_run_id": cell["training_run_id"],
        "family": cell["family"],
        "model_recipe": cell["model"],
        "seed": cell["seed"],
        "max_samples": max_samples,
        "epochs": epochs,
        "settings": settings,
    }
    if scientific_contract is not None:
        result["scientific_contract"] = scientific_contract
    return result


def create_manifest(
    *,
    repo: Path,
    bank_root: Path,
    bank_id: str,
    cells: list[dict[str, Any]],
    tier_for: Callable[[dict[str, Any]], str],
    samples_epochs: Callable[[dict[str, Any]], tuple[int, int]],
    build_settings: Callable[[dict[str, Any], int, int], dict],
    scientific_contract_for: Callable[[dict[str, Any], int, int], dict[str, Any]]
    | None = None,
    plumbing: bool = False,
    selection_tier: str = "all",
) -> dict[str, Any]:
    root = bank_root.resolve()
    if root == repo.resolve():
        raise ValueError("bank working root may not be the repository root")
    commit, dirty = git_identity(repo)
    if dirty:
        raise ValueError("refusing to create a bank manifest from a dirty worktree")

    native_identity = execution_identity()
    native_digest = execution_digest(native_identity)
    rows = []
    for cell in cells:
        max_samples, epochs = samples_epochs(cell)
        spec = (
            {k: v for k, v in cell.items() if k != "max_samples"} if plumbing else cell
        )
        out = root / "cells" / cell["name"]
        settings = build_settings(spec, max_samples, epochs)
        settings["execution_digest"] = native_digest
        command = [
            python_executable(),
            "-m",
            "experiments.exp022.code.custom.compute_parts.native_worker",
            "--native-cell",
            cell["name"],
            "--native-output",
            str(out),
            "--native-samples",
            str(max_samples),
            "--native-epochs",
            str(epochs),
        ]
        rows.append(
            {
                "name": cell["name"],
                "training_run_id": cell["training_run_id"],
                "family": cell["family"],
                "resource_tier": tier_for(cell),
                "parameters": resolved_parameters(
                    cell,
                    settings,
                    max_samples,
                    epochs,
                    scientific_contract=(
                        scientific_contract_for(cell, max_samples, epochs)
                        if scientific_contract_for
                        else None
                    ),
                ),
                "command": command,
                "command_shell": shlex.join(command),
                "output_directory": str(out),
                "required_outputs": list(REQUIRED_CELL_FILES),
            }
        )
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "bank_id": bank_id,
        "campaign_id": bank_id,
        "compute_run_id": f"exp022-{uuid.uuid4().hex}-compute",
        "students": recipe.ARTIFICIAL_CELLS if selection_tier == "all" else [],
        "created_at_utc": utc_now(),
        "repository": {"commit": commit, "dirty": dirty},
        "environment": {
            "lockfile": lock_identity(repo),
            "python": platform.python_version(),
            "native_identity": native_identity,
        },
        "bank_root": str(root),
        "plumbing": plumbing,
        "selection": {"tier": selection_tier},
        "cells": rows,
    }


def manifest_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    material = dict(payload)
    material["manifest_sha256"] = manifest_hash(payload)
    atomic_json(path, material)


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    supplied = payload.pop("manifest_sha256", None)
    actual = manifest_hash(payload)
    if supplied != actual:
        raise ValueError(
            f"bank manifest hash mismatch: expected {supplied}, got {actual}"
        )
    payload["manifest_sha256"] = supplied
    if (
        payload.get("schema") != SCHEMA
        or payload.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError("unsupported exp022 bank manifest schema")
    return payload


def manifest_cell(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [cell for cell in manifest["cells"] if cell["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"manifest contains {len(matches)} cells named {name!r}")
    return matches[0]


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return payload


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) <= 1e-9
    if isinstance(actual, tuple):
        actual = list(actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same(observed, wanted)
            for observed, wanted in zip(actual, expected, strict=True)
        )
    return actual == expected


def _expected_config(cell):
    return dict(cell["parameters"]["settings"])


def _check_cell_checkpoints(
    *, directory, metrics, epochs, config, reasons, load_checkpoint
):
    """Authenticate both checkpoint roles without changing their selection."""
    if load_checkpoint:
        checkpoint_specs = {
            "best_validation": ("weights.pth", metrics.get("best_epoch")),
            "final_epoch": ("weights_final.pth", epochs),
        }
        recorded_checkpoints = metrics.get("checkpoints", {})
        for role, (filename, expected_epoch) in checkpoint_specs.items():
            record = recorded_checkpoints.get(role)
            if not isinstance(record, dict):
                reasons.append(f"missing {role} checkpoint metadata")
                continue
            if record.get("filename") != filename:
                reasons.append(f"{role} checkpoint filename mismatch")
            if record.get("epoch") != expected_epoch:
                reasons.append(f"{role} checkpoint epoch mismatch")
            path = directory / filename
            if record.get("sha256") != sha256_file(path):
                reasons.append(f"{role} checkpoint hash mismatch")
            try:
                from experiments.exp022.code.custom.checkpoints import (
                    checkpoint_tensors,
                )

                checkpoint_tensors(path, config)
            except Exception as exc:  # noqa: BLE001
                reasons.append(
                    f"{role} checkpoint load failed: {type(exc).__name__}: {exc}"
                )


def _check_cell_weight_provenance(*, config, nested, metrics, expected, reasons):
    """Validate initial and final weight provenance for every registered role."""
    initialization = config.get("weight_initialization")
    metrics_initialization = nested.get("weight_initialization")
    required_roles = {"W_in", "W_out", "W_EE_1", "W_EI_1", "W_IE_1", "W_II_1"}
    if not isinstance(initialization, dict) or not required_roles <= set(
        initialization
    ):
        reasons.append("config missing complete weight initialization provenance")
    elif initialization != metrics_initialization:
        reasons.append("config/metrics weight initialization provenance mismatch")
    else:
        for role, record in initialization.items():
            if record.get("zeros_remain_trainable") is not True:
                reasons.append(
                    f"{role} does not declare trainable initialization zeros"
                )
            if record.get("distribution") not in {
                "lower_clamped_normal",
                "signed_normal",
                "kaiming_uniform_signed",
                "uniform",
                "constant",
                "zeros",
            }:
                reasons.append(f"{role} has unknown initialization distribution")
            if not isinstance(record.get("statistics"), dict):
                reasons.append(f"{role} missing initialization statistics")
        if not _same(
            initialization["W_in"].get("requested_initial_zero_fraction"),
            expected.get("w_in_initial_zero_fraction", 0.0),
        ):
            reasons.append("W_in initial-zero fraction mismatch")
    final_weights = metrics.get("weight_final")
    if not isinstance(final_weights, dict) or not required_roles <= set(final_weights):
        reasons.append("metrics missing final weight/regrowth provenance")


def validate_cell(
    cell: dict[str, Any], *, load_checkpoint: bool = True
) -> dict[str, Any]:
    directory = Path(cell["output_directory"])
    missing = [name for name in REQUIRED_CELL_FILES if not (directory / name).is_file()]
    if missing:
        state = "missing" if len(missing) == len(REQUIRED_CELL_FILES) else "partial"
        return {
            "valid": False,
            "state": state,
            "reasons": [f"missing {name}" for name in missing],
        }
    reasons: list[str] = []
    try:
        config = _json(directory / "config.json")
        metrics = _json(directory / "metrics.json")
        history = [
            json.loads(line)
            for line in (directory / "metrics.jsonl").read_text().splitlines()
            if line
        ]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"valid": False, "state": "invalid", "reasons": [str(exc)]}
    for payload, label in ((config, "config"), (metrics, "metrics")):
        if payload.get("training_cell_name") != cell["name"]:
            reasons.append(f"{label} cell name mismatch")
        if payload.get("training_run_id") != cell["training_run_id"]:
            reasons.append(f"{label} TR ID mismatch")
        if payload.get("bank_resolved_parameters") != cell["parameters"]:
            reasons.append(f"{label} resolved scientific parameters mismatch")
    nested = metrics.get("config", {})
    try:
        expected = _expected_config(cell)
        contract = cell["parameters"].get("scientific_contract")
        if contract and "microbatch_size" in contract["optimizer"]:
            expected["microbatch_size"] = contract["optimizer"]["microbatch_size"]
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "valid": False,
            "state": "invalid",
            "reasons": [f"unresolved manifest contract: {exc}"],
        }
    for key, wanted in expected.items():
        actual = config.get(key, nested.get(key))
        if not _same(actual, wanted):
            reasons.append(f"config {key} mismatch: {actual!r} != {wanted!r}")
    _check_cell_weight_provenance(
        config=config,
        nested=nested,
        metrics=metrics,
        expected=expected,
        reasons=reasons,
    )
    epochs = int(cell["parameters"]["epochs"])
    samples = int(cell["parameters"]["max_samples"])
    if len(history) < epochs or int(history[-1].get("ep", -1)) < epochs:
        reasons.append(f"history did not reach epoch {epochs}")
    observed_samples = [
        row.get("samples") for row in history if row.get("samples") is not None
    ]
    expected_train_samples = round(samples * 0.9)  # fixed MNIST validation split
    if len(observed_samples) < epochs or any(
        int(value) != expected_train_samples for value in observed_samples[:epochs]
    ):
        reasons.append(
            f"history does not record {expected_train_samples} training samples "
            f"for each of {epochs} epochs"
        )
    _check_cell_checkpoints(
        directory=directory,
        metrics=metrics,
        epochs=epochs,
        config=config,
        reasons=reasons,
        load_checkpoint=load_checkpoint,
    )
    return {
        "valid": not reasons,
        "state": "complete" if not reasons else "invalid",
        "reasons": reasons,
    }


def preserve_partial(directory: Path) -> Path | None:
    if not directory.exists():
        return None
    failed_root = directory.parents[1] / "failed" / directory.name
    destination = failed_root / utc_now().replace(":", "-")
    suffix = 0
    while destination.exists():
        suffix += 1
        destination = failed_root / f"{utc_now().replace(':', '-')}-{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory.replace(destination)
    return destination


def run_record_base(manifest: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    return {
        "schema": "pinglab.exp022.cell-attempt",
        "bank_id": manifest["bank_id"],
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "repository_commit": manifest["repository"]["commit"],
        "repository_dirty": manifest["repository"]["dirty"],
        "cell_name": cell["name"],
        "training_run_id": cell["training_run_id"],
        "resource_tier": cell["resource_tier"],
        "command": [
            python_executable(),
            str(REPO / "experiments/exp022/code/compute.py"),
            "--bank-train-student"
            if cell["resource_tier"] == "student"
            else "--bank-train-cell",
            cell["name"],
            "--bank",
            str(Path(manifest["bank_root"]) / "bank.json"),
        ],
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "pid": os.getpid(),
        "gpu": {"cuda_visible_devices": gpu} if gpu is not None else {},
        "started_at_utc": utc_now(),
        "state": "running",
    }


def status_path(manifest: dict[str, Any], cell_name: str) -> Path:
    return Path(manifest["bank_root"]) / "status" / f"{cell_name}.json"


def lock_path(manifest: dict[str, Any], cell_name: str) -> Path:
    return Path(manifest["bank_root"]) / "status" / f"{cell_name}.lock"


def attempt_is_active(record: dict[str, Any]) -> bool | None:
    """Return True/False when activity is provable, otherwise None."""
    if record.get("state") != "running":
        return False
    job_id = record.get("slurm_job_id")
    if job_id:
        try:
            query = subprocess.run(
                [
                    "squeue",
                    "--noheader",
                    "--states=all",
                    "--jobs",
                    str(job_id),
                    "--format",
                    "%A",
                ],
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            return None
        if query.returncode != 0:
            return None
        return str(job_id) in query.stdout.split()
    if record.get("hostname") != socket.gethostname():
        return None
    pid = record.get("pid")
    if not isinstance(pid, int):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_attempt(
    manifest: dict[str, Any],
    cell: dict[str, Any],
    *,
    recover_stale: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Atomically claim a cell, refusing active or unconfirmed stale owners."""
    lock = lock_path(manifest, cell["name"])
    lock.parent.mkdir(parents=True, exist_ok=True)
    record_file = status_path(manifest, cell["name"])
    for _ in range(2):
        attempt_id = str(uuid.uuid4())
        record = run_record_base(manifest, cell)
        record["attempt_id"] = attempt_id
        try:
            descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            prior = _json(record_file) if record_file.exists() else {}
            if prior.get("slurm_job_id"):
                raise RuntimeError(
                    f"unresolved Slurm attempt lock for {cell['name']}"
                ) from exc
            active = attempt_is_active(prior)
            if active is True:
                raise RuntimeError(
                    f"cell {cell['name']} is owned by an active attempt"
                ) from exc
            if not recover_stale:
                state = "stale" if active is False else "unconfirmed"
                raise RuntimeError(
                    f"cell {cell['name']} has a {state} attempt lock; "
                    "use --recover-stale only after confirming its job is inactive"
                ) from exc
            if active is not False:
                raise RuntimeError(
                    f"cannot confirm that the prior attempt for {cell['name']} is inactive"
                ) from exc
            recovery = lock.with_suffix(".recovery")
            try:
                recovery_fd = os.open(
                    recovery,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
            except FileExistsError as exc:
                raise RuntimeError(
                    f"stale recovery is already in progress for {cell['name']}"
                ) from exc
            os.close(recovery_fd)
            try:
                current = _json(record_file) if record_file.exists() else {}
                if attempt_is_active(current) is not False:
                    raise RuntimeError(
                        f"prior attempt for {cell['name']} changed during stale recovery"
                    )
                if current:
                    record["previous_attempt"] = current
                lock.unlink()
                descriptor = os.open(
                    lock,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                with os.fdopen(descriptor, "w") as handle:
                    json.dump(
                        {"attempt_id": attempt_id, "cell_name": cell["name"]}, handle
                    )
                    handle.write("\n")
                atomic_json(record_file, record)
                return record, lock
            finally:
                recovery.unlink(missing_ok=True)
        with os.fdopen(descriptor, "w") as handle:
            json.dump({"attempt_id": attempt_id, "cell_name": cell["name"]}, handle)
            handle.write("\n")
        if record_file.exists():
            record["previous_attempt"] = _json(record_file)
        atomic_json(record_file, record)
        return record, lock
    raise RuntimeError(f"could not acquire attempt lock for {cell['name']}")


def release_attempt(lock: Path, attempt_id: str) -> None:
    try:
        owner = _json(lock)
    except (OSError, ValueError, json.JSONDecodeError):
        return
    if owner.get("attempt_id") == attempt_id:
        lock.unlink(missing_ok=True)


def summarize_status(
    manifest: dict[str, Any], *, load_checkpoint: bool = True
) -> dict[str, Any]:
    rows = []
    for cell in [*manifest["cells"], *student_rows(manifest)]:
        result = result_status(manifest, cell, full=load_checkpoint)
        record_paths = (
            status_path(manifest, cell["name"]),
            Path(cell["output_directory"]) / "attempt.json",
        )
        record_path = next((path for path in record_paths if path.exists()), None)
        active = False
        stale = False
        owned = lock_path(manifest, cell["name"]).exists()
        if not result["valid"] and owned and record_path is None:
            result["state"] = "running"
            active = True
        elif not result["valid"] and record_path is not None:
            try:
                attempt = _json(record_path)
                if attempt.get("state") == "running":
                    activity = (
                        None
                        if attempt.get("slurm_job_id")
                        else attempt_is_active(attempt)
                    )
                    if activity is not False:
                        result["state"] = "running"
                        active = True
                    else:
                        result["state"] = "stale"
                        stale = True
                elif attempt.get("state") == "failed" and result["state"] != "invalid":
                    result["state"] = "failed"
            except Exception:  # noqa: BLE001
                pass
        rows.append(
            {
                "name": cell["name"],
                "training_run_id": cell["training_run_id"],
                "resource_tier": cell["resource_tier"],
                "active": active,
                "stale": stale,
                **result,
            }
        )
    counts: dict[str, int] = {}
    by_tier: dict[str, dict[str, int]] = {}
    by_tr: dict[str, dict[str, int]] = {}
    for row in rows:
        state = str(row["state"])
        counts[state] = counts.get(state, 0) + 1
        tier = str(row["resource_tier"])
        training_run_id = str(row["training_run_id"])
        for grouping, key in ((by_tier, tier), (by_tr, training_run_id)):
            bucket = grouping.setdefault(key, {})
            bucket[state] = bucket.get(state, 0) + 1
    return {
        "bank_id": manifest["bank_id"],
        "counts": counts,
        "by_tier": by_tier,
        "by_training_run_id": by_tr,
        "retry_cells": [
            row["name"]
            for row in rows
            if not row["valid"] and not row["active"] and not row["stale"]
        ],
        "recoverable_cells": [row["name"] for row in rows if row["stale"]],
        "cells": rows,
    }


def cell_dir(name: str) -> Path:
    """Shared per-cell artifact directory."""
    return bank_io.training_root() / name


def load_cell(name: str) -> Path:
    """Return a trained cell's directory, or fail loudly if this notebook has
    not been run. Analysis notebooks call this instead of training."""
    d = cell_dir(name)
    if not (d / "weights.pth").exists() or not (d / "weights_final.pth").exists():
        raise SystemExit(
            f"missing trained cell '{name}' at {bank_io._display_path(d)}; "
            "run exp022 (Training) first to produce the shared cells."
        )
    return d


def _train_one_cell(cell: dict, plumbing: bool) -> None:
    """Train one registered cell under the configured working root."""
    _writable_compute_root(bank_io.training_root())
    ms, ep = recipe.cell_samples_epochs(cell)  # honours PINGLAB_NB022_PLUMBING
    spec = cell
    if plumbing:
        # The plumbing profile explicitly caps every family, including canonical cells.
        spec = {k: v for k, v in cell.items() if k != "max_samples"}

    train_cell(spec, cell_dir(cell["name"]), ms, ep)
    _stamp_training_run_identity(cell)


def _stamp_training_run_identity(cell: dict) -> None:
    """Attach the public training-run ID to one completed cell's artifacts."""
    directory = cell_dir(cell["name"])
    _writable_compute_root(directory)
    for filename in ("config.json", "metrics.json"):
        path = directory / filename
        if not path.exists():
            raise RuntimeError(f"completed cell is missing {path}")
        payload = json.loads(path.read_text())
        payload["training_run_id"] = cell["training_run_id"]
        payload["training_cell_name"] = cell["name"]
        nested_config = payload.get("config")
        if isinstance(nested_config, dict):
            nested_config["training_run_id"] = cell["training_run_id"]
            nested_config["training_cell_name"] = cell["name"]
        path.write_text(json.dumps(payload, indent=2) + "\n")


def _cell_by_name(name: str) -> dict | None:
    return next((c for c in recipe.CANONICAL_CELLS if c["name"] == name), None)


def _bank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bank-create", type=Path, metavar="ROOT")
    action.add_argument("--bank-status", type=Path, metavar="MANIFEST")
    action.add_argument("--bank-list", type=Path, metavar="MANIFEST")
    action.add_argument("--bank-train-cell", metavar="NAME")
    action.add_argument("--bank-train-student", metavar="NAME")
    action.add_argument("--bank-validate", type=Path, metavar="MANIFEST")
    action.add_argument("--bank-finalize", type=Path, metavar="MANIFEST")
    parser.add_argument("--bank", type=Path, metavar="MANIFEST")
    parser.add_argument(
        "--execution-origin",
        default="slurm-wilkes",
        choices=("local", "slurm-wilkes"),
    )
    parser.add_argument("--tier", default="all")
    parser.add_argument("--retry-only", action="store_true")
    parser.add_argument("--recover-stale", action="store_true")
    return parser


def _bank_runtime_commands(*, manifest, root, native_identity):
    """Rebuild frozen commands under the requested plumbing environment."""
    previous_plumbing = os.environ.get("PINGLAB_NB022_PLUMBING")
    runtime_commands = {}
    try:
        if manifest.get("plumbing"):
            os.environ["PINGLAB_NB022_PLUMBING"] = "1"
        else:
            os.environ.pop("PINGLAB_NB022_PLUMBING", None)
        for row in manifest["cells"]:
            spec = _cell_by_name(row["name"])
            assert spec is not None
            samples, epochs = recipe.cell_samples_epochs(spec)
            command_spec = (
                {k: v for k, v in spec.items() if k != "max_samples"}
                if manifest.get("plumbing")
                else spec
            )
            settings = recipe.training_settings(command_spec, samples, epochs)
            settings["execution_digest"] = execution_digest(native_identity)
            resolved = resolved_parameters(
                spec,
                settings,
                samples,
                epochs,
                scientific_contract=recipe.scientific_contract(spec, samples, epochs),
            )
            command = [
                python_executable(),
                "-m",
                "experiments.exp022.code.custom.compute_parts.native_worker",
                "--native-cell",
                spec["name"],
                "--native-output",
                str(root / "cells" / spec["name"]),
                "--native-samples",
                str(samples),
                "--native-epochs",
                str(epochs),
            ]
            output_directory = (root / "cells" / spec["name"]).resolve()
            expected = {
                "name": spec["name"],
                "training_run_id": spec["training_run_id"],
                "family": spec["family"],
                "resource_tier": recipe.cell_resource_tier(spec),
                "parameters": resolved,
                "command": command,
                "command_shell": shlex.join(command),
                "output_directory": str(output_directory),
                "required_outputs": list(REQUIRED_CELL_FILES),
            }
            if row != expected:
                raise SystemExit(f"bank manifest registry drift for {row['name']}")
            if output_directory.parent != (root / "cells").resolve():
                raise SystemExit(
                    f"bank output path escapes the cells root: {row['name']}"
                )
            runtime_commands[row["name"]] = command
    finally:
        if previous_plumbing is None:
            os.environ.pop("PINGLAB_NB022_PLUMBING", None)
        else:
            os.environ["PINGLAB_NB022_PLUMBING"] = previous_plumbing
    manifest["_runtime_commands"] = runtime_commands
    return runtime_commands


def _checked_bank_manifest(path: Path) -> dict:
    manifest_path = path.resolve()
    manifest = load_manifest(manifest_path)
    root = Path(manifest["bank_root"])
    if not root.is_absolute() or root.resolve() != root:
        raise SystemExit("bank working root must be an absolute resolved path")
    if manifest_path != root / "bank.json":
        raise SystemExit("bank manifest must be <working-root>/bank.json")
    commit, dirty = git_identity(REPO)
    if dirty:
        raise SystemExit("bank execution requires a clean source worktree")
    if manifest["repository"] != {"commit": commit, "dirty": False}:
        raise SystemExit(
            "bank manifest does not match the clean checked-out commit: "
            f"manifest={manifest['repository']['commit']} checkout={commit}"
        )
    if manifest.get("environment", {}).get("lockfile") != lock_identity(REPO):
        raise SystemExit("bank lockfile identity does not match the checkout")

    native_identity = execution_identity()
    if manifest["environment"].get("native_identity") != native_identity:
        raise SystemExit("training data, execution request or runtime source changed")
    tier = manifest.get("selection", {}).get("tier")
    if (
        manifest.get("campaign_id") != manifest["bank_id"]
        or not manifest.get("compute_run_id")
        or manifest.get("students")
        != (recipe.ARTIFICIAL_CELLS if tier == "all" else [])
    ):
        raise SystemExit("missing campaign identity or changed TR-02 student registry")
    try:
        if tier == "exp110-coba-damping-replacement":
            from experiments.exp022.code.custom.reuse_contract import replacement_cells

            selected_cells = replacement_cells()
        else:
            selected_cells = recipe.cells_in_resource_tier(tier)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    manifest_names_list = [row.get("name") for row in manifest.get("cells", [])]
    if len(manifest_names_list) != len(set(manifest_names_list)):
        raise SystemExit("bank manifest contains duplicate cell names")
    expected_names_list = [cell["name"] for cell in selected_cells]
    if manifest_names_list != expected_names_list:
        raise SystemExit("bank cell list does not exactly match its declared selection")
    _bank_runtime_commands(
        manifest=manifest, root=root, native_identity=native_identity
    )
    return manifest


def _stamp_bank_identity(directory: Path, manifest: dict, row: dict) -> None:
    _writable_compute_root(directory)
    for filename in ("config.json", "metrics.json"):
        path = directory / filename
        payload = json.loads(path.read_text())
        payload.update(
            {
                "bank_id": manifest["bank_id"],
                "bank_manifest_sha256": manifest["manifest_sha256"],
                "resource_tier": row["resource_tier"],
                "bank_repository_commit": manifest["repository"]["commit"],
                "bank_resolved_parameters": row["parameters"],
            }
        )
        nested = payload.get("config")
        if isinstance(nested, dict):
            nested.update(
                {
                    "bank_id": manifest["bank_id"],
                    "bank_manifest_sha256": manifest["manifest_sha256"],
                    "resource_tier": row["resource_tier"],
                    "bank_repository_commit": manifest["repository"]["commit"],
                    "bank_resolved_parameters": row["parameters"],
                }
            )
        atomic_json(path, payload)


def _gpu_metadata() -> dict:
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return {"available": False}
    if query.returncode != 0:
        return {"available": False}
    return {
        "available": True,
        "devices": [line.strip() for line in query.stdout.splitlines()],
    }


def student_rows(manifest):
    root = Path(manifest["bank_root"]) / "students"
    return [
        dict(
            student,
            output_directory=str(root / student["name"]),
            resource_tier="student",
        )
        for student in manifest.get("students", ())
    ]


def _student_parents(row):
    return {
        kind: paired_name(
            row["training_run_id"], kind, row["rate_target_hz"], row["seed"]
        )
        for kind in ("coba", "ping")
    }


def _check_student(directory, row, parent_root, run_id, *, full):
    """Match the same inputs that exp180 will check after portable export."""
    data = load_json(directory / "student.json")
    cfg, details = data["configuration"], data["details"]
    require_student_results(
        directory,
        details["execution"],
        cfg,
        row["rate_target_hz"],
        row["seed"],
        row["training_run_id"],
    )
    if cfg["source_run"] != run_id or cfg["checkpoint_role"] != "final_epoch":
        raise ValueError(f"Different source run or epoch role for {row['name']}")
    for kind, name in _student_parents(row).items():
        parent = (
            parent_root.unit(name)
            if isinstance(parent_root, Recording)
            else parent_root / name
        )
        pin = cfg["source_checkpoints"][kind]
        if full:
            expected = public_provenance(resolve_checkpoint(parent, "final_epoch"))
        else:
            metrics = load_json(parent / "metrics.json")
            expected = dict(
                metrics["checkpoints"]["final_epoch"],
                role="final_epoch",
                training_cell=metrics["training_cell_name"],
            )
        if (
            pin["epoch"] != 50
            or pin["training_cell"] != name
            or pin != expected
            or cfg["source_configurations"][kind] != load_json(parent / "config.json")
        ):
            raise ValueError(f"Changed {kind} parent of {row['name']}")
    if full:
        portable.validate_audit(directory, cfg)
    return cfg, details


def _validate_output(manifest, row, directory, *, full):
    if row["resource_tier"] == "student":
        _check_student(
            directory,
            row,
            Path(manifest["bank_root"]) / "cells",
            manifest["compute_run_id"],
            full=full,
        )
        return
    result = validate_cell(
        dict(row, output_directory=str(directory)), load_checkpoint=full
    )
    if not result["valid"]:
        raise ValueError(", ".join(result["reasons"]))
    cfg = load_json(directory / "config.json")
    if (
        cfg["bank_manifest_sha256"] != manifest["manifest_sha256"]
        or cfg["bank_id"] != manifest["bank_id"]
        or cfg["executor"] != "snnlab.sim.train"
        or cfg["precision"] != precision.POLICY
        or cfg["validation_encoder_draws"] != recipe.validation_protocol()
    ):
        raise ValueError("Different execution protocol or bank identity")
    precision.require_cuda_report(load_json(directory / "metrics.json")["precision"])
    for stage in ("training", "best-validation"):
        bundle = load_json(directory / stage / "network.bundle/manifest.json")
        snapshot = directory / stage / "end"
        if (
            bundle["graph_digest"] != cfg["graph_digest"]
            or load_json(snapshot / "snapshot.json")["graph_digest"]
            != cfg["graph_digest"]
        ):
            raise ValueError(f"Different {stage} graph")
        if full:
            sim.NetworkSnapshot.read(snapshot, parameters=True)


def _file_signature(directory):
    """Metadata-only change detection for login-node recovery previews."""
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in training results: {path}")
        if path.is_file() and path != directory / "attempt.json":
            stat = path.stat()
            entries.append(
                (str(path.relative_to(directory)), stat.st_size, stat.st_mtime_ns)
            )
    return manifest_hash(entries)


def _check_result(manifest, row, directory, *, full):
    attempt = load_json(directory / "attempt.json")
    if (
        directory.is_symlink()
        or not attempt.get("attempt_id")
        or attempt.get("state") != "complete"
        or attempt.get("exit_code") != 0
        or attempt.get("cell_name") != row["name"]
        or attempt.get("bank_manifest_sha256") != manifest["manifest_sha256"]
        or attempt.get("compute_run_id") != manifest["compute_run_id"]
        or not attempt.get("payload_sha256")
    ):
        raise ValueError("Missing or mismatched completion record")
    if full:
        if (
            tree_digest(directory, exclude=("attempt.json",))
            != attempt["payload_sha256"]
        ):
            raise ValueError("Changed task payload")
        _validate_output(manifest, row, directory, full=True)
    return attempt


def completed_result(manifest, row, *, full=True):
    """Only reuse a published, authenticated attempt with no outstanding writer."""
    name = row["name"]
    if lock_path(manifest, name).exists():
        raise ValueError(f"Unresolved attempt lock for {name}")
    attempt = _check_result(manifest, row, Path(row["output_directory"]), full=full)
    if attempt["file_signature"] != _file_signature(Path(row["output_directory"])):
        raise ValueError(f"Task metadata changed for {name}")
    if attempt != load_json(status_path(manifest, name)):
        raise ValueError(f"Incomplete attempt status for {name}")
    return attempt


_RESULT_ERRORS = (
    KeyError,
    TypeError,
    ValueError,
    OSError,
    RuntimeError,
    AssertionError,
)


def result_status(manifest, row, *, full=False):
    """Use metadata for scheduling decisions. Workers always verify all bytes."""
    directory = Path(row["output_directory"])
    if not directory.exists():
        return dict(valid=False, state="missing", reasons=["missing result"])
    try:
        completed_result(manifest, row, full=full)
        if not full and row["resource_tier"] == "student":
            _check_student(
                directory,
                row,
                Path(manifest["bank_root"]) / "cells",
                manifest["compute_run_id"],
                full=False,
            )
    except _RESULT_ERRORS as exc:
        return dict(valid=False, state="invalid", reasons=[str(exc)])
    return dict(valid=True, state="complete", reasons=[])


def _run_attempt(manifest, row, directory):
    name = row["name"]
    if row["resource_tier"] == "student":
        parents = Path(manifest["bank_root"]) / "cells"
        bank = Recording(parents, {"id": manifest["compute_run_id"]}, {})
        with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
            cfg, details = _train_student(row, bank, directory, Path(scratch) / "work")
        write_json_atomic(
            directory / "student.json", dict(configuration=cfg, details=details)
        )
    else:
        params = row["parameters"]
        train_cell(
            _cell_by_name(name), directory, params["max_samples"], params["epochs"]
        )
        _stamp_bank_identity(directory, manifest, row)
    _validate_output(manifest, row, directory, full=True)


def _train_bank_cell(
    manifest_path: Path,
    name: str,
    *,
    recover_stale: bool = False,
    student: bool = False,
) -> int:
    manifest = _checked_bank_manifest(manifest_path)
    if student:
        rows = {r["name"]: r for r in student_rows(manifest)}
        row = rows[name]
        for parent in _student_parents(row).values():
            completed_result(manifest, manifest_cell(manifest, parent))
    else:
        row = manifest_cell(manifest, name)
    directory = Path(row["output_directory"])
    _writable_compute_root(directory)
    if result_status(manifest, row, full=True)["valid"]:
        print(f"[skip-valid] {name} is complete and will not be touched")
        return 0
    record, lock = acquire_attempt(manifest, row, recover_stale=recover_stale)
    status = status_path(manifest, name)
    started = time.monotonic()
    work = Path(manifest["bank_root"]) / "attempts" / name
    staged = work / record["attempt_id"] / name
    try:
        # A previous job may have died between writing the verified marker,
        # renaming the directory and acknowledging it in status/.
        directory.parent.mkdir(parents=True, exist_ok=True)
        for candidate in (directory, *sorted(work.glob(f"*/{name}"))):
            if not (candidate / "attempt.json").is_file():
                continue
            try:
                prior = _check_result(manifest, row, candidate, full=True)
            except _RESULT_ERRORS:
                continue
            if candidate != directory:
                preserve_partial(directory)
                candidate.rename(directory)
            prior["file_signature"] = _file_signature(directory)
            write_json_atomic(directory / "attempt.json", prior)
            write_json_atomic(status, prior)
            print(f"[recovered] {name} from {prior['attempt_id']}")
            return 0

        staged.parent.mkdir(parents=True)
        record["compute_run_id"] = manifest["compute_run_id"]
        record["gpu"] = _gpu_metadata()
        write_json_atomic(status, record)
        _run_attempt(manifest, row, staged)
        record.update(
            state="complete",
            exit_code=0,
            ended_at_utc=utc_now(),
            elapsed_seconds=round(time.monotonic() - started, 3),
            gpu_after=_gpu_metadata(),
            peak_gpu_bytes=torch.cuda.max_memory_allocated()
            if torch.cuda.is_initialized()
            else None,
            file_signature=_file_signature(staged),
            payload_sha256=tree_digest(staged),
            output_bytes=sum(
                f.stat().st_size for f in staged.rglob("*") if f.is_file()
            ),
        )
        write_json_atomic(staged / "attempt.json", record)
        preserve_partial(directory)
        staged.rename(directory)
        write_json_atomic(status, record)
        return 0
    except BaseException as exc:
        record.update(
            state="failed",
            exit_code=1,
            ended_at_utc=utc_now(),
            elapsed_seconds=round(time.monotonic() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
        )
        write_json_atomic(status, record)
        if not (staged / "attempt.json").exists():
            write_json_atomic(staged.parent / "failure.json", record)
        raise
    finally:
        release_attempt(lock, record["attempt_id"])


def _handle_bank_cli(argv: list[str]) -> bool:
    actions = {
        "--bank-create",
        "--bank-status",
        "--bank-list",
        "--bank-train-cell",
        "--bank-train-student",
        "--bank-validate",
        "--bank-finalize",
    }
    if not actions.intersection(argv):
        return False
    args = _bank_parser().parse_args(argv)
    if args.bank_create:
        root = args.bank_create.resolve()
        _writable_compute_root(root)
        if root.exists():
            raise SystemExit(
                f"bank destination already exists and will not be modified: {root}"
            )
        # Reject predictable setup failures before allocating a run identity.
        _commit, dirty = git_identity(REPO)
        if dirty:
            raise SystemExit("bank creation requires a clean source worktree")
        reserved = f"bank-{uuid.uuid4().hex}"
        manifest = create_manifest(
            repo=REPO,
            bank_root=root,
            bank_id=reserved,
            cells=recipe.CANONICAL_CELLS,
            tier_for=recipe.cell_resource_tier,
            samples_epochs=recipe.cell_samples_epochs,
            build_settings=recipe.training_settings,
            scientific_contract_for=recipe.scientific_contract,
            plumbing=False,
            selection_tier="all",
        )
        root.mkdir(parents=True)
        for child in ("cells", "logs", "status", "submissions"):
            (root / child).mkdir()
        write_manifest(root / "bank.json", manifest)
        print(root / "bank.json")
        return True
    manifest_path = (
        args.bank
        or args.bank_status
        or args.bank_list
        or args.bank_validate
        or args.bank_finalize
    )
    if manifest_path is None:
        raise SystemExit("--bank MANIFEST is required")
    manifest = _checked_bank_manifest(manifest_path)
    if args.recover_stale:
        raise SystemExit(
            "use the explicit Slurm recover command for stale bank attempts"
        )
    if args.bank_train_student:
        raise SystemExit(
            _train_bank_cell(manifest_path, args.bank_train_student, student=True)
        )
    if args.bank_train_cell:
        raise SystemExit(
            _train_bank_cell(
                manifest_path,
                args.bank_train_cell,
                recover_stale=args.recover_stale,
            )
        )
    if args.bank_validate:
        print(f"valid bank {manifest['bank_id']} {manifest['manifest_sha256']}")
        return True
    if args.bank_finalize:
        print(finalize_parallel(manifest_path, manifest))
        return True
    # Full validation belongs inside a Slurm allocation.
    status = summarize_status(manifest, load_checkpoint=False)
    if args.bank_list:
        cells = [
            cell
            for cell in [*manifest["cells"], *student_rows(manifest)]
            if args.tier == "all" or cell["resource_tier"] == args.tier
        ]
        if args.retry_only:
            retry = set(status["retry_cells"])
            cells = [cell for cell in cells if cell["name"] in retry]
        print("\n".join(cell["name"] for cell in cells))
    else:
        print(json.dumps(status, indent=2, sort_keys=True))
    return True


_candidate_cells = ContextVar("exp022_candidate_cells", default=None)


def _writable_compute_root(directory: Path) -> None:
    resolved = directory.resolve()
    runs = (REPO / "experiments").resolve()
    if resolved in {runs, REPO.resolve()} or (
        runs in resolved.parents and len(resolved.relative_to(runs).parts) < 3
    ):
        raise ValueError("compute output must be a dedicated working directory")
    active = _candidate_cells.get()
    if active is not None and not resolved.is_relative_to(active):
        raise ValueError("compute output escaped the active candidate")
    if runs in resolved.parents:
        parts = resolved.relative_to(runs).parts
        if parts[1] != "data":
            raise ValueError("compute output cannot modify experiment source")
        if active is None:
            raise ValueError("compute cannot modify a completed stage")


def check_probe_pair(output):
    """The live bank must supply the actual shared digit-zero drive to exp180."""
    pair = []
    for kind in ("coba", "ping"):
        root = output / f"{kind}__canonical__seed42"
        cfg = load_json(root / "config.json")
        with np.load(root / "recording.npz", allow_pickle=False) as raw:
            spikes = raw["input_spikes"]
            if (
                spikes.shape != (2000, 784)
                or not np.isin(spikes, (0, 1)).all()
                or int(raw["label"]) != 0
                or int(raw["image_index"]) != cfg["image_index"]
                or cfg["input_rate_hz"] != 25
                or cfg["sample"] != 0
            ):
                raise ValueError("Invalid canonical digit-zero recording")
            pair.append((cfg["image_index"], spikes))
    if pair[0][0] != pair[1][0] or not np.array_equal(pair[0][1], pair[1][1]):
        raise ValueError("Different COBA and PING probe inputs")


def generate_snapshots(bank: Path, output: Path) -> None:
    """Retain fixed digit-0/sample-0 probes; no plotting or discarded recordings."""
    expected = {cell["name"] for cell in recipe.CANONICAL_CELLS}
    actual = {
        path.name
        for path in bank.iterdir()
        if path.is_dir() and (path / "config.json").is_file()
    }
    if actual != expected:
        raise ValueError(
            "diagnostics require the current 102-cell bank with the exact-refractory timestep grid; "
            "preserve historical diagnostics until the replacement bank is available"
        )
    for cell in recipe.CANONICAL_CELLS:
        if cell["seed"] != 42:
            continue
        trained = bank / cell["name"]
        checkpoint = resolve_checkpoint(trained, recipe.RESULT_CHECKPOINT_ROLE)
        destination = output / cell["name"]
        if destination.exists():
            raise ValueError(f"probe output already exists: {destination}")

        training = json.loads((trained / "config.json").read_text())
        request = recipe.diagnostic_request(training, cell)
        run_inference(
            train=trained,
            output=destination,
            attachments=output.parent / ".scratch/diagnostic-requests" / cell["name"],
            training=training,
            request=request,
        )
        write_json_atomic(
            destination / "probe-command.json",
            {
                "command": request,
                "checkpoint": {
                    key: value for key, value in checkpoint.items() if key != "path"
                },
            },
        )

    check_probe_pair(output)


def promote_cells(export: Path) -> None:
    """Promote a tool-native cells/ bank to canonical unit directories."""
    cells = export / "cells"
    for source in sorted(cells.iterdir()):
        target = export / source.name
        if target.exists():
            raise ValueError(f"cell export already exists: {target}")
        source.rename(target)
    cells.rmdir()


def _copy_native_bank_units(*, bank, destination, expected, inventory):
    """Retain the native training units associated with selected cells."""
    from experiments.recordings import file_sha256

    for unit in sorted(bank.iterdir()):
        if not unit.is_dir() or unit.name in expected:
            continue
        if not any(unit.name.startswith(name + "--training--") for name in expected):
            continue
        for path in sorted(unit.iterdir()):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"invalid native bank artifact: {path}")
            relative = path.relative_to(bank)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            inventory.append(
                {
                    "path": relative.as_posix(),
                    "sha256": file_sha256(path),
                    "size_bytes": path.stat().st_size,
                }
            )


def copy_bank(bank: Path, destination: Path) -> list[dict]:
    """Copy scientific evidence without restamping configs or checkpoint roles."""
    from experiments.recordings import file_sha256

    actual = {
        path.name
        for path in bank.iterdir()
        if path.is_dir() and (path / "config.json").is_file()
    }
    try:
        cells = recipe.cells_for_names(actual)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    expected = {cell["name"] for cell in cells}
    inventory = []
    for name in sorted(expected):
        cell = bank / name
        for required in (
            "config.json",
            "metrics.json",
            "weights.pth",
            "weights_final.pth",
        ):
            if not (cell / required).is_file():
                raise ValueError(f"missing scientific payload: {cell / required}")
        for role in ("best_validation", "final_epoch"):
            resolve_checkpoint(cell, role)
        for path in sorted(cell.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"unsupported bank entry: {path}")
            if not path.is_file():
                continue
            if path.name == "attempt.json":
                continue
            relative = path.relative_to(bank)
            digest = file_sha256(path)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if file_sha256(target) != digest:
                raise ValueError(f"import checksum mismatch: {relative}")
            inventory.append(
                {
                    "path": relative.as_posix(),
                    "sha256": digest,
                    "size_bytes": target.stat().st_size,
                }
            )
    _copy_native_bank_units(
        bank=bank, destination=destination, expected=expected, inventory=inventory
    )
    return inventory


def finalize_parallel(manifest_path, manifest):
    """Retry publication without ever running a trainer or replacing the same bank twice."""
    live = REPO / "experiments" / recipe.SLUG / "data/live"
    marker = Path(manifest["bank_root"]) / "published.json"
    run_id = manifest["compute_run_id"]
    with operation_lock(live.parent):
        summary = live / "compute/run.json"
        if not summary.exists() or load_json(summary).get("id") != run_id:
            if marker.exists():
                raise ValueError("This bank was already published and live has changed")
            _finalize_bank(manifest_path, manifest)
        bank = read_recording(live / "compute")
        if (
            bank.run_id != run_id
            or bank.details["execution"]["bank"]["manifest_sha256"]
            != manifest["manifest_sha256"]
        ):
            raise ValueError("Published bank identity changed")
        digest = verify_training_stage(bank)
        if load_json(live / "fingerprints.json") != metadata_hashes(live):
            raise ValueError("Published bank fingerprints changed")
        write_json_atomic(
            marker,
            dict(
                run_id=run_id,
                payload_sha256=digest,
                details_sha256=sha256_file(bank.directory / "details.json"),
            ),
        )
    return run_id


def _finalize_bank(manifest_path, manifest):
    if (
        len(manifest["cells"]) != len(recipe.CANONICAL_CELLS)
        or manifest["students"] != recipe.ARTIFICIAL_CELLS
    ):
        raise ValueError("bank finalization requires all 102 cells and 18 students")
    students = student_rows(manifest)
    tasks = [*manifest["cells"], *students]
    attempts = {row["name"]: completed_result(manifest, row) for row in tasks}
    source = Path(manifest["bank_root"]) / "cells"
    verify_backup(REPO, recipe.SLUG)
    with bank_stage(recipe.configuration(), identity=manifest["compute_run_id"]) as run:
        inventory = copy_bank(source, run.export / "cells")
        shutil.copy2(manifest_path, run.scratch / "bank.json")
        run.details["execution"]["bank"] = {
            "manifest_sha256": manifest["manifest_sha256"],
            "trained_cells": len(manifest["cells"]),
            "trained_students": len(students),
            "scientific_files": len(inventory),
            "attempts": attempts,
        }
        for row in manifest["cells"]:
            name = row["name"]
            if (
                tree_digest(run.export / "cells" / name)
                != attempts[name]["payload_sha256"]
            ):
                raise ValueError(f"Changed base model during copy: {name}")
        generate_snapshots(run.export / "cells", run.export / "snapshots")
        promote_cells(run.export)
        record_snapshot_policy(run)
        run.details.update(students={}, student_executions={})
        for row in students:
            name = row["name"]
            dest = run.export / "students" / name
            shutil.copytree(
                row["output_directory"],
                dest,
                symlinks=True,
                ignore=shutil.ignore_patterns("attempt.json"),
            )
            if tree_digest(dest) != attempts[name]["payload_sha256"]:
                raise ValueError(f"Changed student during copy: {name}")
            cfg, details = _check_student(dest, row, run.export, run.run_id, full=True)
            run.details["students"][name] = cfg
            run.details["student_executions"][name] = details
            (dest / "student.json").unlink()
        for row in tasks:
            if completed_result(manifest, row, full=False) != attempts[row["name"]]:
                raise ValueError(f"Task changed during collection: {row['name']}")
        (run.directory / "README.md").write_text(
            "# Exp022 compute — parallel model bank\n\n"
            f"Completed `{manifest['campaign_id']}` from bank manifest "
            f"`{manifest['manifest_sha256']}`. The collector verified all base models "
            "and TR-02 students before publication.\n"
        )


def require_base_results(root):
    split_by_size = {}
    for cell in recipe.CANONICAL_CELLS:
        directory = root / cell["name"]
        cfg = load_json(directory / "config.json")
        if (
            cfg.get("executor") != "snnlab.sim.train"
            or cfg.get("validation_encoder_draws") != recipe.validation_protocol()
        ):
            raise ValueError(f"Different training protocol in {directory}")
        split = cfg["dataset_split"]
        if split != split_by_size.setdefault(cfg["max_samples"], split):
            raise ValueError(f"Different MNIST sample order in {directory}")
        for role in ("best_validation", "final_epoch"):
            checkpoint = resolve_checkpoint(directory, role)
            if checkpoint["training_cell"] != cell["name"] or (
                role == "final_epoch" and checkpoint["epoch"] != 50
            ):
                raise ValueError(f"Unexpected checkpoint in {directory}")
        precision.require_cuda_report(
            load_json(directory / "metrics.json")["precision"]
        )
        if cell["seed"] == 42:
            probe = root / "snapshots" / cell["name"]
            for filename in ("recording.npz", "probe-command.json", "config.json"):
                if not (probe / filename).is_file():
                    raise ValueError(f"Incomplete probe for {cell['name']}")
            precision.require_cuda_report(
                load_json(probe / "metrics.json")["precision"]
            )


def _train_student(student, bank, directory, scratch):
    """Run the same two-parent adaptation in serial and Slurm execution."""
    from experiments.exp022.code.custom import artificial_compute

    target, seed = student["rate_target_hz"], student["seed"]
    pins = {}
    for name in _student_parents(student).values():
        pins[name] = {
            "checkpoint": public_provenance(
                resolve_checkpoint(bank.unit(name), "final_epoch")
            )
        }
    directory.mkdir(parents=True)
    scratch.mkdir(parents=True)
    task = SimpleNamespace(export=directory, scratch=scratch, details={"execution": {}})
    cfg = artificial_compute.train_student(
        task,
        bank,
        pins,
        rate_target_hz=target,
        seed=seed,
        training_run_id=student["training_run_id"],
    )
    require_student_results(
        directory,
        task.details["execution"],
        cfg,
        target,
        seed,
        student["training_run_id"],
    )
    return cfg, task.details


def train_students(run, parent_root, run_id):
    """Finish the adaptations registered for a sequential training run."""
    bank = Recording(parent_root, {"id": run.run_id}, run.details)
    run.details.setdefault("students", {})
    run.details.setdefault("student_executions", {})
    students = run.details["execution"]["configuration"]["students"]
    for student in students:
        if student["training_run_id"] != run_id:
            continue
        key = student["name"]
        cfg, details = _train_student(
            student, bank, run.export / "students" / key, run.scratch / key
        )
        run.details["students"][key] = cfg
        run.details["student_executions"][key] = details


def group_training_outputs(run):
    """Move validated model and probe directories once, inside the candidate slot."""
    paths = training_paths(run.details["execution"]["configuration"])
    for unit, relative in paths.items():
        source = run.export / unit
        destination = run.export / relative
        if not source.is_dir() or source.is_symlink() or destination.exists():
            raise ValueError(f"Missing or duplicate training output: {unit}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
    (run.export / "snapshots").rmdir()
    (run.export / "students").rmdir()
    run.details["unit_paths"] = paths


@contextmanager
def bank_stage(configuration, *, identity=None):
    """Publish the complete bank only after all adaptations succeed."""
    target_dir = REPO / "experiments" / recipe.SLUG / "data/live"
    stage_inputs = {}
    with replacement(target_dir) as candidate:
        result_dir = candidate / "compute"
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            recipe.SLUG, "compute", configuration, stage_inputs, identity=identity
        )
        run = SimpleNamespace(
            directory=result_dir,
            export=result_dir,
            scratch=result_dir / ".scratch",
            details=trial_metadata,
            run_id=trial_metadata["run_id"],
        )
        run.scratch.mkdir()
        token = _candidate_cells.set(result_dir.resolve() / "cells")
        try:
            yield run
        finally:
            _candidate_cells.reset(token)
        require_base_results(run.export)
        expected = {cell["name"] for cell in configuration["students"]}
        if any(
            set(run.details.get(field, {})) != expected
            for field in ("students", "student_executions")
        ):
            raise ValueError("Incomplete student fine-tuning")
        shutil.rmtree(run.scratch)
        group_training_outputs(run)
        portable.compact_bank(run)
        portable.inventory(result_dir, run.details)
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        run.details["payload_sha256"] = training_digest(result_dir)
        write_json_atomic(result_dir / "details.json", run.details)
        write_json_atomic(result_dir / "run.json", trial_summary(run.details))
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
        if identity is not None:
            verify_training_stage(read_recording(result_dir))


@precision.highest()
def probe_student():
    """Add one TR-02 student digit-zero diagnostic while retaining all existing training."""

    from experiments.exp022.code.custom import artificial_compute as ac

    slot = REPO / "experiments" / recipe.SLUG / "data/live"
    with operation_lock(slot.parent):
        fingerprints = metadata_hashes(slot)
        source = read_recording(slot / "compute")
        if "unit_paths" in source.details:
            verify_training_stage(source)
        if "digit_zero_off" in source.details:
            print(source.details["digit_zero_off"])
            return
        (key,) = [
            k
            for k, c in source.details["students"].items()
            if c.get("training_run_id") != "TR-01"
            and c["rate_target_hz"] is None
            and c["seed"] == 42
        ]
        cfg = dict(
            source.details["students"][key],
            device="cpu",
            compile_mode=None,
            precision=precision.POLICY,
        )
        directory = source.unit("students", key)
        dataset, index, sample, position = portable.first_validation_zero(
            directory, cfg
        )
        selected = ac.sim.load_training_checkpoint(selected_checkpoint(directory))
        probe = dict(
            student=key,
            label=0,
            original_index=sample,
            validation_position=position,
            selection="first validation zero",
            draw=0,
            device="cpu",
            epoch=int(selected.data_state["epoch"]),
            parent_run=source.run_id,
            parent_sha256=fingerprints["compute"],
        )
        target_dir = REPO / "experiments" / recipe.SLUG / "data/live"
        stage_inputs = {}
        with replacement(target_dir) as candidate:
            result_dir = candidate / "compute"
            result_dir.mkdir(exist_ok=True)
            trial_metadata = describe_trial(
                recipe.SLUG, "compute", {"digit_zero_off": probe}, stage_inputs
            )
            (result_dir / ".scratch").mkdir()
            for field in (
                "inputs",
                "students",
                "tr01_extension",
                "bank_reuse",
                "student_executions",
                "digit_zero",
                "imported_from",
                "retention",
            ):
                if field in source.details:
                    trial_metadata[field] = source.details[field]
            bundle = recipe.artificial_author_network(cfg, record_spikes=True)
            checkpoint = (result_dir / ".scratch") / "selected.pt"
            ac.parameter_file(bundle, selected.parameters, cfg, checkpoint)
            encoder = ac.dataset_encoder(bundle, {**cfg, "final_training_draw": 0})
            binding = ac.dataset_binding(dataset, encoder, "validation", [index])
            result = precision.native(
                ac.sim.simulate,
                bundle=bundle,
                checkpoint=checkpoint,
                input_bindings=[binding],
                batch_size=1,
                seed=cfg["seed"],
                device="cpu",
                performance=ac.performance(cfg),
                diagnostics=False,
                retain_parameters=False,
                retain_final_state=False,
                retain_runtime_state=False,
            )
            e = result.outputs["E_spikes"][:, 0].cpu().numpy().astype(bool)
            i = result.outputs["I_spikes"][:, 0].cpu().numpy().astype(bool)
            if i.any() or e.shape != (cfg["steps"], cfg["n_e"]):
                raise ValueError("Unexpected student spike recording")
            probe.update(
                predicted=int(result.outputs["scores"][0].argmax()),
                precision=precision.report(),
                recorded_at=trial_metadata["execution"]["started_at"],
                provenance=trial_metadata["provenance"],
            )
            shutil.copytree(
                source.directory, result_dir, copy_function=os.link, dirs_exist_ok=True
            )
            probe_dir = result_dir
            if "unit_paths" in source.details:
                relative = directory.relative_to(source.directory)
                probe_dir = result_dir / relative
                trial_metadata["unit_paths"] = {
                    **source.details["unit_paths"],
                    "student-zero-off.npz": (
                        relative / "student-zero-off.npz"
                    ).as_posix(),
                }
                trial_metadata["execution"] = source.details["execution"]
                trial_metadata["provenance"] = source.details["provenance"]
                trial_metadata["scientific_artifacts"] = source.details.get(
                    "scientific_artifacts", {}
                )
            with (probe_dir / "student-zero-off.npz").open("xb") as output:
                np.savez_compressed(output, spk_e=e, spk_i=i, dt=cfg["dt_ms"], label=0)
            trial_metadata["digit_zero_off"] = probe
            shutil.rmtree(result_dir / ".scratch")
            if "retention" in trial_metadata:
                portable.inventory(result_dir, trial_metadata)
            if "unit_paths" in trial_metadata:
                trial_metadata["payload_sha256"] = training_digest(result_dir)
            if not any(result_dir.iterdir()):
                raise ValueError("No results produced")
            write_json_atomic(result_dir / "details.json", trial_metadata)
            write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
            write_json_atomic(
                candidate / "fingerprints.json", metadata_hashes(candidate)
            )
        print(probe)


def train_sequential(run):
    """Run each base sweep and its dependent training before the next TR."""
    bank = run.export / "cells"
    previous = bank_io.TRAINING_ROOT
    try:
        bank_io.TRAINING_ROOT = bank
        for run_id in dict.fromkeys(recipe.TRAINING_RUN_IDS.values()):
            for cell in recipe.CANONICAL_CELLS:
                if cell["training_run_id"] == run_id:
                    _train_one_cell(cell, False)
            if run_id in ("TR-01", "TR-02"):
                train_students(run, bank, run_id)
    finally:
        bank_io.TRAINING_ROOT = previous


def main():
    if sys.argv[1:] == ["--probe-student-zero"]:
        probe_student()
        return
    if os.environ.get("PINGLAB_NB022_PLUMBING") == "1":
        raise ValueError(
            "A shortened bank cannot supply the epoch-50 TR-02 parent checkpoints"
        )
    if _handle_bank_cli(sys.argv[1:]):
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-tr01-students",
        action="store_true",
        help="Add three full-MNIST artificial-inhibition students to a fresh sequential run",
    )
    args = parser.parse_args()
    verify_backup(REPO, recipe.SLUG)
    if not torch.cuda.is_available():
        raise RuntimeError("The full exp022 rerun requires CUDA")
    os.environ.update(PINGLAB_DEVICE="cuda", SNNLAB_DEVICE="cuda")
    torch.set_num_threads(8)
    with bank_stage(
        recipe.configuration(tr01_students=args.include_tr01_students)
    ) as run:
        bank = run.export / "cells"
        train_sequential(run)
        generate_snapshots(bank, run.export / "snapshots")
        promote_cells(run.export)
        record_snapshot_policy(run)
    print(run.run_id)


PARAMETERS = {
    "input_to_E.weight": "W_ff.0",
    "readout_projection.weight": "W_ff.1",
    "E_to_I.weight": "W_ei.1",
    "I_to_E.weight": "W_ie.1",
}


def execution_device():
    requested = os.environ.get("PINGLAB_DEVICE", "auto")
    device = torch.device(resolve_device(requested))
    if requested.startswith("cuda") and device.type != "cuda":
        raise RuntimeError("exp022 requires the requested CUDA device")
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError("exp022 requires FP32")
    return device


def base_performance(device):
    """Compile on CUDA and let SNNLab capture eligible repeated shapes."""
    cuda = torch.device(device).type == "cuda"
    return sim.Performance(
        compile_mode="default" if cuda else None,
        cuda_graphs="auto" if cuda else "off",
        precision=precision.POLICY,
        fused_optimizer="off",
    )


def digit_zero(training, device, seed, rate):
    """Use a private stream for the same official image in matched conditions."""
    _, pixels, _, labels = load_dataset(
        "mnist", split=True, evaluation_only=True, evaluation_split="test"
    )
    if (
        pixels.shape != (recipe.MNIST_TEST_SAMPLES, training["n_in"])
        or labels.shape != (recipe.MNIST_TEST_SAMPLES,)
        or not np.isfinite(pixels).all()
        or (pixels < 0).any()
        or (pixels > 1).any()
    ):
        raise ValueError("Invalid official MNIST test partition")
    index = int(np.flatnonzero(labels == 0)[0])
    drive = encode_images_poisson(
        torch.from_numpy(pixels[index : index + 1]).to(device),
        duration_steps(training["t_ms"], training["dt"]),
        training["dt"],
        rate,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    return drive, index, hashlib.sha256(pixels.tobytes() + labels.tobytes()).hexdigest()


def retain_diagnostic(output, result, training, drive, index):
    raw = {k: v.detach().cpu().numpy()[:, 0] for k, v in result.diagnostics.items()}
    scores = result.outputs["class_scores"]
    if scores.shape != (1, training["n_out"]) or not torch.isfinite(scores).all():
        raise ValueError("Invalid diagnostic class scores")
    rates = {}
    seconds = len(drive) * training["dt"] / 1000
    for label, key, width in (("e", "hid", "n_hidden"), ("i", "inh", "n_inh")):
        spikes = raw[f"spk_{label}"]
        counts = result.outputs[f"spk_{label}_count"][0].detach().cpu().numpy()
        if spikes.shape != (len(drive), training[width]) or not np.array_equal(
            spikes.sum(axis=0), counts
        ):
            raise ValueError("Diagnostic spikes differ from native counts")
        rates[key] = float(counts.sum()) / (training[width] * seconds)
    portable.retain_probe(
        output,
        raw,
        scores=scores[0].detach().cpu().numpy(),
        dt=np.float32(training["dt"]),
        n_e=np.int32(training["n_hidden"]),
        n_i=np.int32(training["n_inh"]),
        label=np.int64(0),
        input_spikes=drive[:, 0].detach().cpu().numpy().astype(bool),
        image_index=np.int64(index),
    )
    return rates


@precision.highest()
@torch.compiler.config.patch(recompile_limit=recipe.COMPILER_RECOMPILE_LIMIT)
def run_inference(*, train, output, attachments, training, request):
    """Run the one fixed diagnostic for a seed-42 final checkpoint."""
    if (
        request["input"] != "snapshot"
        or request["checkpoint_role"] != "final_epoch"
        or request["digit"] != 0
        or request["sample"] != 0
        or request["encoder_seed"] != training["seed"]
        or training["seed"] != 42
        or request["t_ms"] != training["t_ms"]
        or request["batch_size"] != 1
    ):
        raise ValueError("Unexpected exp022 diagnostic protocol")
    checkpoint = resolve_checkpoint(train, request["checkpoint_role"])
    state = checkpoint_tensors(checkpoint["path"], training)
    device = execution_device()
    bundle = recipe.author_network(training, observables=request["observables"])
    output.mkdir(parents=True, exist_ok=False)
    attachments.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, output / "inference/network.bundle")
    drive, index, digest = digit_zero(
        training, device, request["encoder_seed"], request["input_rate_hz"]
    )
    performance = base_performance(device)
    # The diagnostic graph exposes additional traces and has its own digest.
    params = {
        name: state[key].clamp_min(0) if key.startswith("W_ff") else state[key]
        for name, key in PARAMETERS.items()
    }
    with tempfile.TemporaryDirectory(dir=attachments) as scratch:
        path = Path(scratch) / "probe.pt"
        parameter_file(
            bundle,
            params,
            path,
            seed=training["seed"],
            device=str(device),
            performance=performance,
        )
        result = precision.native(
            sim.simulate,
            bundle=bundle,
            checkpoint=path,
            input_bindings=(sim.DenseArrayBinding("drive", drive),),
            seed=training["seed"],
            device=str(device),
            batch_size=1,
            performance=performance,
            diagnostics=True,
            snapshot=sim.SnapshotSpec(output / "inference/start", stage="start"),
            retain_parameters=False,
            retain_final_state=False,
            retain_runtime_state=False,
        )
    rates = retain_diagnostic(output, result, training, drive, index)
    config = {
        k: training[k]
        for k in (
            "dt",
            "t_ms",
            "seed",
            "tau_gaba_ms",
            "n_in",
            "n_hidden",
            "n_inh",
            "ei_strength",
            "ei_ratio",
            "refractory_policy",
        )
    }
    config.update(
        executor="snnlab.sim.simulate",
        dataset="mnist",
        graph_digest=bundle.manifest["graph_digest"],
        input_content_sha256=digest,
        evaluation_partition="official_mnist_test",
        evaluation_samples=1,
        digit=0,
        sample=0,
        encoder_seed=request["encoder_seed"],
        load_weights=checkpoint["filename"],
        infer=True,
        input_rate_hz=request["input_rate_hz"],
        image_index=index,
        realized_presentation_duration_ms=len(drive) * training["dt"],
    )
    metrics = dict(
        config=config,
        rates_hz=rates,
        rate_e_hz=rates["hid"],
        rate_i_hz=rates["inh"],
        precision=precision.report(),
        compiler_recompile_limit=torch.compiler.config.recompile_limit,
        performance=result.metrics["performance"],
    )
    if file_sha256(checkpoint["path"]) != checkpoint["sha256"]:
        raise ValueError("Checkpoint changed during inference")
    write_json_atomic(output / "config.json", config)
    write_json_atomic(output / "metrics.json", metrics)
    write_json_atomic(
        attachments / "request.json",
        dict(
            request=request,
            training=training,
            checkpoint={k: v for k, v in checkpoint.items() if k != "path"},
            graph_digest=bundle.manifest["graph_digest"],
            selected_indices=[index],
            input_content_sha256=digest,
            device=str(device),
        ),
    )
    return metrics


def initial_draws(training, *, ei_strength=None):
    """Ordered CPU weight draws, including unused zero recurrence.

    Keep the historical generator position for the two feedback matrices.
    """
    generator = torch.Generator().manual_seed(training["seed"])
    n_in, n_e, n_i, n_out = (
        training[k] for k in ("n_in", "n_hidden", "n_inh", "n_out")
    )

    def normal(shape, mean, sd, zero=0, scale=True):
        value = (
            torch.randn(*shape, generator=generator).mul_(sd).add_(mean).clamp_(min=0)
        )
        if zero:
            value *= (torch.rand(*shape, generator=generator) > zero).float()
            value /= 1 - zero
        return value / shape[0] if scale else value

    mean, sd = training["w_in"]
    external = normal((n_in, n_e), mean, sd, training["w_in_initial_zero_fraction"])
    if training.get("readout_w_init_mean") is not None:
        readout = normal(
            (n_e, n_out),
            training["readout_w_init_mean"],
            training["readout_w_init_std"],
            scale=False,
        )
    else:
        readout = normal((n_e, n_out), 5.1, 3.8) * training.get(
            "readout_w_out_scale", 225.0
        )
    normal((n_e, n_e), 0, 0)
    strength = training["ei_strength"] if ei_strength is None else ei_strength
    ei = normal((n_e, n_i), strength, strength * 0.1)
    ie_strength = strength * training["ei_ratio"]
    ie = normal((n_i, n_e), ie_strength, ie_strength * 0.1)
    normal((n_i, n_i), 0, 0)
    return generator, {
        "input_to_E.weight": external,
        "readout_projection.weight": readout,
        "E_to_I.weight": ei,
        "I_to_E.weight": ie,
    }


def weight_statistics(value):
    array = value.detach().cpu().numpy()
    return {
        "shape": list(array.shape),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
        "zero_count": int((array == 0).sum()),
        "zero_fraction": float((array == 0).mean()),
    }


def export_tensors(parameters, cfg):
    if set(parameters) != set(PARAMETERS):
        raise ValueError("Unexpected native parameter names")
    if any(
        v.dtype != torch.float32 or not torch.isfinite(v).all()
        for v in parameters.values()
    ):
        raise ValueError("Expected finite FP32 weights")
    return {
        **{key: parameters[name].detach().cpu() for name, key in PARAMETERS.items()},
        "W_ee.1": torch.zeros(cfg["n_hidden"], cfg["n_hidden"]),
        "W_ii.1": torch.zeros(cfg["n_inh"], cfg["n_inh"]),
    }


WEIGHT_ROLES = {
    "W_in": "W_ff.0",
    "W_out": "W_ff.1",
    "W_EE_1": "W_ee.1",
    "W_EI_1": "W_ei.1",
    "W_IE_1": "W_ie.1",
    "W_II_1": "W_ii.1",
}


def dataset_bindings(scratch, cfg):
    """Match load_dataset(split=True) while preserving the original MNIST row IDs."""
    pixels, labels = load_dataset("mnist")
    if pixels.shape != (recipe.MNIST_TRAIN_SAMPLES, cfg["n_in"]) or labels.shape != (
        len(pixels),
    ):
        raise ValueError("Invalid official MNIST training partition")
    train, validation = recipe.mnist_indices(labels, cfg["max_samples"])
    cfg["dataset_split"] = dict(
        source_train_partition="official_mnist_train",
        source_test_partition="official_mnist_test",
        validation_fraction=0.1,
        split_seed=42,
        optimizer_train_samples=len(train),
        validation_samples=len(validation),
        official_test_samples=recipe.MNIST_TEST_SAMPLES,
        checkpoint_selection_partition="validation",
        official_test_used_during_training=False,
        train_ids_sha256=hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
        validation_ids_sha256=hashlib.sha256(
            validation.astype("<i8").tobytes()
        ).hexdigest(),
    )

    def binding(split, indices, root):
        path = scratch / f"{split}.npz"
        np.savez(path, features=pixels[indices], labels=labels[indices], ids=indices)
        rates = (
            dict(rates_hz=cfg["input_rates"])
            if cfg["input_rates"]
            else dict(max_rate_hz=cfg["input_rate"])
        )
        encoder = sim.DatasetEncoder(
            "rate_poisson",
            duration_ms=cfg["realized_presentation_duration_ms"],
            seed=root,
            rng_policy="batch_v1",
            **rates,
        )
        return sim.DatasetSnapshotBinding(
            path,
            "drive",
            "mnist",
            split,
            encoder,
            target_id="digit",
            sample_ids_key="ids",
        )

    return (
        binding("train", train, cfg["seed"]),
        binding("validation", validation, cfg["validation_encoder_draws"]["root_seed"]),
    )


def train_native(bundle, initial, bindings, reference, cfg, directory):
    def report(epoch):
        precision.check_caller()
        ce = epoch.validation.cross_entropies[observations.OBJECTIVE]
        print(
            f"{cfg['training_cell_name']} epoch {epoch.epoch}/{epoch.total_epochs}: "
            f"CE={ce:g}, accuracy={100 * epoch.validation.accuracy:g}",
            flush=True,
        )

    training, validation = bindings
    return precision.native(
        sim.train,
        bundle=bundle,
        weights=sim.WeightInitialization(initial),
        seed=cfg["seed"],
        device=cfg["device"],
        diagnostics=False,
        performance=base_performance(cfg["device"]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        # SNNLab 0.36 disables training graph replay for gradient accumulation.
        batching=sim.Batching(order="shuffle", remainder="keep"),
        input_bindings=(training,),
        validation=sim.ValidationSpec(
            input_bindings=(validation,),
            encoding_seeds=recipe.VALIDATION_DRAW_SEEDS,
        ),
        metrics=sim.TrainingMetrics(initial=(), test="none", update_history=True),
        checkpoint_selection=sim.CheckpointSelection(
            metric=sim.SelectionMetric("cross_entropy", direction="min"),
            tie_break=(sim.SelectionMetric("accuracy", direction="max"),),
            include_initial=False,
        ),
        observations=observations.epoch_observations(bundle, reference, cfg),
        on_epoch_end=report,
        snapshot=sim.SnapshotSpec(directory / "training/end", stage="end"),
        retain_final_state=False,
        retain_runtime_state=False,
    )


def require_batch_schedule(cfg, counts):
    """Check SNNLab's completed updates, including a short final batch."""
    batch = cfg["batch_size"]
    examples = cfg["dataset_split"]["optimizer_train_samples"]
    updates = cfg["epochs"] * math.ceil(examples / batch)
    if (
        counts["effective_batch_size"] != batch
        or counts["microbatch_size"] != batch
        or counts["examples"] != cfg["epochs"] * examples
        or counts["optimizer_updates"] != updates
        or counts["microbatches"] != updates
    ):
        raise ValueError("Native training changed the requested batch schedule")


@precision.highest()
@torch.compiler.config.patch(recompile_limit=recipe.COMPILER_RECOMPILE_LIMIT)
def train_cell(cell, directory, samples, epochs):
    """Train one base network and retain two separately authenticated weight roles."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    cfg = recipe.training_settings(cell, samples, epochs)
    environment = execution_identity()
    device = execution_device()
    bundle = recipe.author_network(cfg, observables=("spikes",))
    save_bundle(bundle, directory / "training/network.bundle")
    _, initial = initial_draws(cfg)
    weights = export_tensors(initial, cfg)
    cfg["weight_initialization"] = {
        role: dict(
            distribution="lower_clamped_normal",
            zeros_remain_trainable=True,
            requested_initial_zero_fraction=cfg["w_in_initial_zero_fraction"]
            if role == "W_in"
            else 0.0,
            statistics=weight_statistics(weights[key]),
        )
        for role, key in WEIGHT_ROLES.items()
    }
    reference, image, digest = digit_zero(
        cfg, device, recipe.REFERENCE_ENCODER_SEED, cfg["input_rate"]
    )
    cfg.update(
        training_run_id=cell["training_run_id"],
        training_cell_name=cell["name"],
        execution_digest=execution_digest(environment),
        compiler_recompile_limit=torch.compiler.config.recompile_limit,
        mode="train",
        executor="snnlab.sim.train",
        graph_digest=bundle.manifest["graph_digest"],
        precision=precision.POLICY,
        microbatch_size=None,
        realized_presentation_duration_ms=len(reference) * cfg["dt"],
        device=str(device),
        validation_encoder_draws=recipe.validation_protocol(),
        reference_probe=dict(
            partition="official_mnist_test",
            image_index=image,
            digit=0,
            encoder_seed=recipe.REFERENCE_ENCODER_SEED,
            rate_hz=cfg["input_rate"],
            input_content_sha256=digest,
            use="observation_only",
        ),
    )
    with tempfile.TemporaryDirectory(prefix="exp022-mnist-") as scratch:
        bindings = dataset_bindings(Path(scratch), cfg)
        write_json_atomic(directory / "config.json", cfg)
        started = perf_counter()
        result = train_native(bundle, initial, bindings, reference, cfg, directory)
    counts = result.metrics["batch_counts"]
    require_batch_schedule(cfg, counts)
    init, history, end = observations.history(result, cfg, PARAMETERS)
    with (directory / "metrics.jsonl").open("x") as handle:
        for record in history:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
    best_epoch = result.selected_checkpoint.data_state["epoch"]
    best = history[best_epoch - 1]
    selected = export_tensors(result.selected_checkpoint.parameters, cfg)
    final = export_tensors(result.parameters, cfg)
    save_selected_snapshot(bundle, result, directory / "best-validation")
    tensors, checkpoints = {}, {}
    for role, filename, epoch, state in (
        ("best_validation", "weights.pth", best_epoch, selected),
        ("final_epoch", "weights_final.pth", epochs, final),
    ):
        path = directory / filename
        tensors[role] = portable_snapshots.save_weights(path, state)
        checkpoints[role] = dict(
            filename=filename, epoch=epoch, sha256=file_sha256(path)
        )
    write_json_atomic(
        directory / "metrics.json",
        dict(
            config=cfg,
            epochs=history,
            init=init,
            end=end,
            precision=precision.report(),
            performance=result.metrics["performance"],
            checkpoint_tensors=tensors,
            checkpoints=checkpoints,
            protocol=dict(
                training=result.metrics["execution_protocol"]["batch_encoding"],
                validation=result.metrics["validation_protocol"]["batch_encoding"],
                batching=dict(
                    order="shuffle", remainder="keep", batch_size=cfg["batch_size"]
                ),
                batch_counts=counts,
                rng_policy="batch_v1",
                epoch_index_origin=0,
                fused_optimizer="off",
                nonfinite_gradient="error",
                trainable=result.metrics["trainable_parameters"],
                selection_policy=result.metrics["checkpoint_selection"]["policy"],
                selection_values=result.metrics["selection_record"]["values"],
            ),
            environment=dict(
                versions=environment["versions"],
                dataset_files=environment["dataset_files"],
                runtime=environment["runtime"],
                hardware=torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else platform.machine(),
            ),
            best_acc=best["acc"],
            best_epoch=best_epoch,
            best_validation_loss=best["test_loss"],
            total_elapsed_s=perf_counter() - started,
            weight_final={
                role: weight_statistics(final[key])
                for role, key in WEIGHT_ROLES.items()
            },
            training_run_id=cell["training_run_id"],
            training_cell_name=cell["name"],
        ),
    )


@precision.highest()
def execution_identity():
    """Read-only source, backend and raw dataset identity for training retries."""
    import os
    from importlib.metadata import version

    import snnlab

    source = Path(snnlab.__file__).parent
    raw = Path(os.environ.get("PINGLAB_DATASET_CACHE", "/tmp/mnist")) / "MNIST/raw"
    names = (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    )
    if any(not (raw / name).is_file() for name in names):
        raise ValueError(
            "prepopulate the explicit MNIST cache before freezing a training bank"
        )
    return {
        "dataset_files": {name: file_sha256(raw / name) for name in names},
        "versions": {
            name: version(name)
            for name in ("snnlab", "torch", "numpy", "torchvision", "scikit-learn")
        },
        "source": {
            str(p.relative_to(source)): file_sha256(p)
            for p in sorted(source.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json")
        },
        "helper_source": {
            module.__name__: file_sha256(Path(module.__file__))
            for module in (
                recipe,
                precision,
                portable_snapshots,
                portable,
                observations,
                network_artifacts,
            )
        },
        "training_source": file_sha256(Path(__file__)),
        "compiler_recompile_limit": recipe.COMPILER_RECOMPILE_LIMIT,
        "runtime": {
            "requested_device": os.environ.get("PINGLAB_DEVICE", "auto"),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "default_dtype": str(torch.get_default_dtype()),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        },
    }


def execution_digest(identity):
    import hashlib

    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


if __name__ == "__main__":
    main()
