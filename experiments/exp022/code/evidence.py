"""Storage, validation and publication of the exp022 training bank.

Each worker writes a private attempt under one model lock. Only the collector
or a complete sequential run may replace live training data. Both paths use
the same checkpoint, calibration and portable bundle checks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from snnlab import lang, sim

from experiments.exp022.code import recipe
from experiments.exp022.code.custom import observations
from experiments.exp022.code.recipe import (
    COMPACT_SCHEMA,
    PROBE_FREE_SCHEMAS,
    TRAINING_FOLDERS,
    VALIDATION_DRAW_SEEDS,
    paired_name,
    tr02_directory,
    training_paths,
    validation_protocol,
)
from experiments.exp022.code.recipe import (
    student_conditions as student_conditions,
)
from libraries.hpc import concurrent_compute, provenance
from libraries.hpc.provenance import (
    EXP022_RUN_SCHEMA,
    SNNLabExport,
    describe_trial,
    file_sha256,
    load_json,
    manifest_hash,
    operation_lock,
    replacement,
    safe_file,
    tree_digest,
    trial_summary,
    write_json_atomic,
)

REPO = Path(__file__).resolve().parents[3]

SCHEMA = "pinglab.exp022.bank"
SCHEMA_VERSION = 6
CHECKPOINT_FILES = {
    "best_validation": "weights.pth",
    "final_epoch": "weights_final.pth",
}
REQUIRED_CELL_FILES = (
    "config.json",
    "metrics.json",
    *CHECKPOINT_FILES.values(),
)


# Portable model records and validation of live and historical banks

MODEL_SCHEMA = "exp022.model/v1"
MODEL_FILES = {"config.json", "history.csv", "weights.pt"}
HISTORY_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_accuracy_pct",
    "val_e_hz",
    "val_i_hz",
    "grad_norm",
)


class TrainingBank(SNNLabExport):
    """Resolve exp022 model names in indexed banks and earlier flat exports."""

    def _indexed_path(self, parts):
        """Resolve the longest matching unit prefix, keeping its remaining path."""
        paths = self.details.get("unit_paths")
        if not paths:
            return None
        path = Path(*parts)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Outside recording: {path}")
        for prefix in (path, *path.parents):
            mapped = paths.get(prefix.as_posix())
            if mapped is not None:
                root = Path(mapped)
                if (
                    not root.parts
                    or not re.fullmatch(r"tr[0-9]{2}", root.parts[0])
                    or ".." in root.parts
                ):
                    raise ValueError(f"Invalid unit path: {mapped}")
                return safe_file(self.export, root / path.relative_to(prefix))
        return None

    def file(self, *parts):
        return self._indexed_path(parts) or super().file(*parts)

    def unit(self, *parts):
        return self._indexed_path(parts) or super().unit(*parts)


def validate_draws(draws, *, native=False):
    """Archived banks used two explicit seed lists. Native banks use draw IDs."""
    if isinstance(draws, dict):
        if draws == validation_protocol():
            return
        if not native and "schema" not in draws and "draw_seeds" not in draws:
            if (
                draws.get("count") == 3
                and draws.get("encoder_seeds") == list(VALIDATION_DRAW_SEEDS)
                and draws.get("input_rate_seeds") == [20270415, 20270416, 20270417]
            ):
                return
    raise ValueError("Invalid validation encoder-draw contract")


def require_cuda_report(report):
    observations = report.get("observed")
    if (
        report.get("requested") != concurrent_compute.PRECISION
        or not observations
        or any(
            row.get("device", "").split(":")[0] != "cuda"
            or row.get("policy") != concurrent_compute.PRECISION
            or row.get("matmul") != concurrent_compute.PRECISION
            or row.get("autocast") != "off"
            for row in observations
        )
    ):
        raise ValueError("Missing or reduced-precision CUDA execution evidence")


def model_identity(cell, relative):
    """Keep the scientific identity separate from the shared PING/COBA executor."""
    _, condition, model, _, seed = relative.split("/")
    return dict(
        name=cell["name"],
        training_run_id=cell["training_run_id"],
        condition=condition,
        model=model,
        seed=int(seed),
    )


def parameter_digest(parameters):
    """Bind the sorted matrix names, shapes, FP32 dtype and exact stored values."""

    records = {}
    for name, value in parameters.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.ndim != 2
        ):
            raise ValueError(f"Expected an FP32 matrix for {name}")
        values = value.detach().cpu().contiguous().numpy()
        records[name] = [
            list(values.shape),
            "float32",
            hashlib.sha256(values).hexdigest(),
        ]
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def read_model_weights(directory, config):
    """Verify the complete v12 file and the two individual parameter sets."""

    path = directory / "weights.pt"
    if file_sha256(path) != config["weights_sha256"]:
        raise ValueError(f"Changed weights file in {directory}")
    states = torch.load(path, map_location="cpu", weights_only=True)
    if set(states) != {"best_validation", "final_epoch"}:
        raise ValueError("Expected best-validation and final weights")
    for role, state in states.items():
        if parameter_digest(state) != config["checkpoints"][role]["sha256"]:
            raise ValueError(f"Changed {role} parameters in {directory}")
    return states


def read_model_history(directory, config):
    """Read the portable validation curve and independently confirm selection."""
    student = config["identity"]["model"] == "artificial-i"
    rows = []
    with (directory / "history.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(HISTORY_COLUMNS):
            raise ValueError(f"Unexpected history columns in {directory}")
        for raw in reader:
            if None in raw or None in raw.values():
                raise ValueError(f"Incomplete or extra columns in {directory}")
            row = {"epoch": int(raw["epoch"])}
            for name in HISTORY_COLUMNS[1:]:
                if student and name in {"train_loss", "val_i_hz", "grad_norm"}:
                    if raw[name] != "":
                        raise ValueError(f"Unexpected student {name}")
                    row[name] = None
                else:
                    value = float(raw[name])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid {name} in {directory}")
                    row[name] = value
            if row["val_accuracy_pct"] > 100:
                raise ValueError(f"Invalid epoch row in {directory}")
            rows.append(row)
    epochs = config["settings"]["epochs"]
    if [r["epoch"] for r in rows] != list(range(0 if student else 1, epochs + 1)):
        raise ValueError(f"Incomplete training history in {directory}")
    best = min(rows, key=lambda r: (r["val_loss"], -r["val_accuracy_pct"], r["epoch"]))
    pins = config["checkpoints"]
    if (
        pins["best_validation"]["epoch"] != best["epoch"]
        or pins["final_epoch"]["epoch"] != epochs
    ):
        raise ValueError(f"Checkpoint epochs disagree with history in {directory}")
    return rows


def _indexed_grid(bank, definition):
    """Derive the expected grid from model settings without importing the live recipe."""
    cells, students = [], []
    configs = {}
    for key in bank.details["unit_paths"]:
        config = load_json(bank.file(key, "config.json"))
        name = config["identity"]["name"]
        row = dict(name=name, training_run_id=config["identity"]["training_run_id"])
        settings = config["settings"]
        if key.startswith("students/"):
            students.append(
                dict(
                    row,
                    seed=settings["seed"],
                    rate_target_hz=settings["rate_target_hz"],
                )
            )
        else:
            cells.append(dict(row, settings=settings))
        configs[name] = config
    return dict(definition, cells=cells, students=students), configs


def _verify_model_configs(bank, definition, paths, files, configs):
    """Bind the portable model records to the grid and the exact parent weights."""

    parents = {}
    for cell in definition["cells"] + definition["students"]:
        name = cell["name"]
        path = paths[name if name in paths else "students/" + name]
        directory = bank.directory / path
        config = configs[name] if configs else load_json(directory / "config.json")
        settings = config["settings"]
        if (
            config.get("schema") != MODEL_SCHEMA
            or config["identity"] != model_identity(cell, path)
            or config["weights_sha256"] != files[path + "/weights.pt"]["sha256"]
        ):
            raise ValueError(f"Different model identity or weights for {name}")
        require_cuda_report(config["execution"]["precision"])
        read_model_history(directory, config)
        if name in paths:
            if settings != cell["settings"] or settings["epochs"] != 50:
                raise ValueError(f"Different training settings for {name}")
            validate_draws(config["validation"], native=True)
            parents[name] = config["checkpoints"]["final_epoch"]
            continue
        if (
            settings["source_run"] != bank.run_id
            or settings["training_run_id"] != cell["training_run_id"]
            or settings["seed"] != cell["seed"]
            or settings["rate_target_hz"] != cell["rate_target_hz"]
            or settings["epochs"] != 10
        ):
            raise ValueError(f"Different student settings for {name}")
        for kind in ("coba", "ping"):
            parent = paired_name(
                cell["training_run_id"], kind, cell["rate_target_hz"], cell["seed"]
            )
            pin = dict(name=parent, role="final_epoch", **parents[parent])
            if settings[kind + "_cell"] != parent or config["parents"][kind] != pin:
                raise ValueError(f"Different {kind} parent for {name}")


def training_digest(compute, *, files=None):
    """Hash the complete compute payload before writing its own metadata."""
    if {p.name for p in compute.glob("tr[0-9]*")} != set(TRAINING_FOLDERS.values()):
        raise ValueError("Expected exp022 folders tr01 through tr07")
    if not all((compute / name).is_dir() for name in TRAINING_FOLDERS.values()):
        raise ValueError("Invalid exp022 training folder")
    return tree_digest(compute, exclude=("run.json", "details.json"), files=files)


def verify_training_stage(bank):
    """Check the recorded layout and bytes before consuming or extending a bank."""
    definition = bank.details["execution"]["configuration"]
    configs = {}
    if bank.record.get("schema") == EXP022_RUN_SCHEMA:
        if definition.get("schema") != COMPACT_SCHEMA:
            raise ValueError("Unexpected indexed exp022 recipe")
        definition, configs = _indexed_grid(bank, definition)
    paths = training_paths(definition)
    training_only = definition["schema"] in PROBE_FREE_SCHEMAS
    compact = definition["schema"] == COMPACT_SCHEMA
    if training_only and (
        "digit_zero_off" in bank.details or "digit_zero" in bank.details
    ):
        raise ValueError("Unexpected student probe in exp022 training bank")
    if "digit_zero_off" in bank.details:
        paths["student-zero-off.npz"] = (
            tr02_directory("artificial-i", None, 42) + "/student-zero-off.npz"
        )
    if bank.details.get("unit_paths") != paths:
        raise ValueError("Unexpected exp022 training folders")
    actual = set(bank.directory.glob("tr??/*/*/seeds/*"))
    expected = {
        bank.directory / p for p in paths.values() if Path(p).parent.name == "seeds"
    }
    if actual != expected or not all(p.is_dir() for p in expected):
        raise ValueError("Missing or unexpected exp022 seed directory")
    probes = {
        bank.directory / p for k, p in paths.items() if k.startswith("snapshots/")
    }
    if set(bank.directory.glob("tr??/*/*/seeds/*/probe")) != probes or not all(
        p.is_dir() for p in probes
    ):
        raise ValueError("Missing or unexpected exp022 diagnostic probe")
    retention = bank.details.get("retention")
    if training_only and (not retention or retention.get("student_replays") != "none"):
        raise ValueError("Expected exp022 training evidence without student replays")
    files = {} if retention is not None else None
    digest = training_digest(bank.directory, files=files)
    if bank.details.get("payload_sha256") != digest:
        raise ValueError("Changed or incomplete exp022 bank")
    if retention is not None:
        files.pop("integrity.json", None)
        if compact:
            required = {
                f"{path}/{name}" for path in paths.values() for name in MODEL_FILES
            }
            if set(files) != required or any(
                {p.name for p in directory.iterdir()} != MODEL_FILES
                for directory in expected
            ):
                raise ValueError("Expected exactly three files per exp022 model")
            _verify_model_configs(bank, definition, paths, files, configs)
        if training_only and any(
            Path(name).name
            in {
                "recording.npz",
                "raster.npz",
                "raster.json",
                "student-zero.npz",
                "student-zero-off.npz",
            }
            for name in files
        ):
            raise ValueError("Unexpected diagnostic recording in exp022 training bank")
        if (
            retention.get("schema")
            != ("exp022.portable/v2" if compact else "exp022.portable/v1")
            or retention.get("payload_bytes")
            != sum(row["bytes"] for row in files.values())
            or load_json(bank.file("integrity.json"))
            != dict(schema="exp022.integrity/v1", files=files)
        ):
            raise ValueError("Portable exp022 inventory mismatch")
    return digest


def selected_checkpoint(root):
    """Resolve the selected role only when an explicit, verified alias exists."""
    best = root / "best.checkpoint"
    marker = root / "selected-checkpoint.json"
    if not marker.is_file():
        return best
    final = root / "final.checkpoint"
    selected = final / "selected"
    pin = load_json(marker)
    if (
        best.exists()
        or pin.get("source") != "final.checkpoint/selected"
        or pin.get("sha256") != tree_digest(selected)
        or load_json(final / "manifest.json")["selection_metadata"][
            "best_manifest_digest"
        ]
        != "sha256:" + file_sha256(selected / "manifest.json")
    ):
        raise ValueError("Invalid selected student checkpoint reference")
    return selected


def require_student_results(root, execution, cfg, target, seed, run_id="TR-02"):
    if (
        cfg.get("training_run_id") != run_id
        or cfg.get("training_family")
        != (
            "canonical_artificial_inhibition"
            if run_id == "TR-01"
            else "artificial_inhibition"
        )
        or cfg["rate_target_hz"] != target
        or cfg["precision"] != concurrent_compute.PRECISION
        or cfg["seed"] != seed
        or any(
            cfg[k + "_cell"] != paired_name(run_id, k, target, seed)
            for k in ("coba", "ping")
        )
        or cfg["epochs"] != 10
    ):
        raise ValueError(f"Unexpected {run_id} student configuration")
    require_cuda_report(execution["precision"])
    metrics = load_json(root / "native-metrics.json")
    selected = metrics["selection_record"]["epoch"]
    if run_id == "TR-01":
        counts = metrics["batch_counts"]
        requested = metrics["performance"]["requested"]
        if (
            (cfg["train_images"], cfg["validation_images"]) != (54000, 6000)
            or cfg["rate_penalty"] != 0
            or cfg["batch_size"] != 256
            or cfg["microbatch_size"] is not None
            or cfg["compile_mode"] != "default"
            or requested["compile_mode"] != "default"
            or requested["cuda_graphs"] != "auto"
            or requested["precision"] != concurrent_compute.PRECISION
            or cfg["validation_draws"] != 3
            or cfg["inhibition_method"] != "poisson_moment_matched_v1"
            or counts["effective_batch_size"] != 256
            or counts["microbatch_size"] != 256
            or counts["examples"] != 540000
            or counts["optimizer_updates"] != 2110
            or counts["microbatches"] != 2110
            or [e["epoch"] for e in metrics["epochs"]] != list(range(11))
        ):
            raise ValueError("Incomplete full-MNIST student protocol")
    graph = load_json(root / "network.bundle/manifest.json")["graph_digest"]
    teacher = load_json(root / "teacher.bundle/manifest.json")["graph_digest"]
    if (
        not 0 <= selected <= 10
        or load_json(root / "teacher/start/snapshot.json")["graph_digest"] != teacher
    ):
        raise ValueError("Invalid teacher or selected student epoch")
    for role, epoch in (("final", 10), ("best", selected)):
        folder = (
            selected_checkpoint(root) if role == "best" else root / "final.checkpoint"
        )
        manifest = load_json(folder / "manifest.json")
        if (
            manifest["data_state"]["epoch"] != epoch
            or manifest["graph_digest"] != graph
            or not (folder / "tensors.npz").is_file()
        ):
            raise ValueError(f"Invalid {role} student checkpoint")


def verify_backup(repo, experiment):
    """Check independent copies before a full rerun may replace existing results."""
    current = repo / "experiments" / experiment / "data/live"
    if not current.exists():
        return
    location = os.environ.get("PINGLAB_RERUN_BACKUP")
    if not location:
        raise ValueError(
            "Set PINGLAB_RERUN_BACKUP to a verified copy of the experiment directories"
        )
    backup = Path(location).resolve()
    originals = repo.resolve() / "experiments"
    if backup.is_relative_to(originals):
        raise ValueError("Keep the rerun backup outside the experiment directories")
    required = ["exp180/data/live", "exp180/article/assets", "exp180/slides/assets"]
    if experiment == "exp022":
        required.append("exp022/data/live")
    for rel in required:
        src, dst = originals / rel, backup / rel
        if not dst.resolve().is_relative_to(backup) or tree_digest(src) != tree_digest(
            dst
        ):
            raise ValueError(f"Missing or different backup for {rel}")
        for path in src.rglob("*"):
            if path.is_file() and path.samefile(dst / path.relative_to(src)):
                raise ValueError(f"Backup shares a file with {path}")
    for rel in (
        "compute/details.json",
        "analyse/coordinates.json",
        "analyse/arrays.npz",
    ):
        if not (backup / "exp180/data/live" / rel).is_file():
            raise ValueError(f"Missing original exp180 evidence: {rel}")
    for target in ("article", "slides"):
        for i in range(1, 6):
            if not (
                backup / f"exp180/{target}/assets/figures/figure_grid_{i}.svg"
            ).is_file():
                raise ValueError(f"Missing {target} figure {i}")


# Runtime identity shared by every training task


@concurrent_compute.highest_precision()
def execution_identity():
    """Read-only source, backend and raw dataset identity for training retries."""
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
                concurrent_compute,
                provenance,
                sys.modules[__name__],
                observations,
            )
        },
        "training_source": file_sha256(Path(__file__).with_name("compute.py")),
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


# Frozen working bank and task registry


def python_executable() -> str:
    """Return a stable venv shim across aliases such as /tmp and /private/tmp."""
    executable = Path(sys.executable)
    canonical = executable.parent.resolve() / "python"
    return str(canonical if canonical.is_file() else executable)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        "sha256": file_sha256(path) if path.exists() else None,
    }


def resolved_parameters(cell, settings):
    return {
        "model_recipe": cell["model"],
        "settings": settings,
    }


def bank_worker_command(manifest_path, name, *, student=False):
    """Use one invocation for the frozen plan, Slurm worker and attempt record."""
    return [
        python_executable(),
        "-m",
        "experiments.exp022.code.compute",
        "--bank-train-student" if student else "--bank-train-cell",
        name,
        "--bank",
        str(manifest_path),
    ]


def _manifest_registry(tier):
    definition = recipe.configuration()
    metadata = {cell["name"]: cell for cell in recipe.cells_in_resource_tier(tier)}
    cells = [
        dict(metadata[row["name"]], settings=row["settings"])
        for row in definition["cells"]
        if row["name"] in metadata
    ]
    if len(cells) != len(metadata):
        raise ValueError("Incomplete exp022 base registry")
    return cells, definition["students"] if tier == "all" else []


def _manifest_row(root, cell, native_digest):
    settings = dict(cell["settings"], execution_digest=native_digest)
    command = bank_worker_command(root / "bank.json", cell["name"])
    return {
        "name": cell["name"],
        "training_run_id": cell["training_run_id"],
        "family": cell["family"],
        "resource_tier": recipe.cell_resource_tier(cell),
        "parameters": resolved_parameters(cell, settings),
        "command": command,
        "command_shell": shlex.join(command),
        "output_directory": str(root / "cells" / cell["name"]),
        "required_outputs": list(REQUIRED_CELL_FILES),
    }


def create_manifest(
    *, repo: Path, bank_root: Path, bank_id: str, selection_tier: str = "all"
) -> dict[str, Any]:
    root = bank_root.resolve()
    if root == repo.resolve():
        raise ValueError("bank working root may not be the repository root")
    commit, dirty = git_identity(repo)
    if dirty:
        raise ValueError("refusing to create a bank manifest from a dirty worktree")

    native_identity = execution_identity()
    native_digest = manifest_hash(native_identity)
    cells, students = _manifest_registry(selection_tier)
    rows = [_manifest_row(root, cell, native_digest) for cell in cells]
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "bank_id": bank_id,
        "campaign_id": bank_id,
        "compute_run_id": f"exp022-{uuid.uuid4().hex}-compute",
        "students": students,
        "created_at_utc": utc_now(),
        "repository": {"commit": commit, "dirty": dirty},
        "environment": {
            "lockfile": lock_identity(repo),
            "python": platform.python_version(),
            "native_identity": native_identity,
        },
        "bank_root": str(root),
        "profile": "production",
        "selection": {"tier": selection_tier},
        "cells": rows,
    }


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    material = dict(payload)
    material["manifest_sha256"] = manifest_hash(payload)
    write_json_atomic(path, material)


def load_manifest(path: Path) -> dict[str, Any]:
    payload = load_json(path)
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


def require_production_mode():
    if os.environ.get("PINGLAB_NB022_PLUMBING") == "1":
        raise ValueError("A shortened bank cannot supply epoch-50 parent checkpoints")


def checked_bank_manifest(path: Path) -> dict:
    require_production_mode()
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
    try:
        cells, students = _manifest_registry(tier)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if (
        manifest.get("campaign_id") != manifest["bank_id"]
        or not manifest.get("compute_run_id")
        or manifest.get("students") != students
    ):
        raise SystemExit("missing campaign identity or changed student registry")
    if manifest.get("profile") != "production":
        raise SystemExit("bank execution requires production settings")
    rows = manifest.get("cells", [])
    if [row.get("name") for row in rows] != [cell["name"] for cell in cells]:
        raise SystemExit("bank cell list does not exactly match its declared selection")
    native_digest = manifest_hash(native_identity)
    for row, cell in zip(rows, cells, strict=True):
        if row != _manifest_row(root, cell, native_digest):
            raise SystemExit(f"bank manifest registry drift for {cell['name']}")
        output = Path(row["output_directory"])
        if output.resolve() != output:
            raise SystemExit(f"bank output path escapes the cells root: {cell['name']}")
    return manifest


def create_bank(root):
    """Reserve a new working bank without altering any existing campaign."""
    require_writable_root(root)
    if root.exists():
        raise SystemExit(
            f"bank destination already exists and will not be modified: {root}"
        )
    reserved = f"bank-{uuid.uuid4().hex}"
    manifest = create_manifest(repo=REPO, bank_root=root, bank_id=reserved)
    root.mkdir(parents=True)
    for child in ("cells", "logs", "status", "submissions"):
        (root / child).mkdir()
    write_manifest(root / "bank.json", manifest)
    return root / "bank.json"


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


def bank_tasks(manifest):
    """Stable Slurm array IDs cover every base model, then every student."""
    return [*manifest["cells"], *student_rows(manifest)]


def student_parents(row):
    return {
        kind: paired_name(
            row["training_run_id"], kind, row["rate_target_hz"], row["seed"]
        )
        for kind in ("coba", "ping")
    }


def require_parents(manifest, students, scheduled):
    """Allow a student only with two completed or explicitly requested parents."""
    for row in students:
        for name in student_parents(row).values():
            if (
                name not in scheduled
                and not result_status(manifest, manifest_cell(manifest, name))["valid"]
            ):
                raise ValueError(f"{row['name']} requires a completed parent {name}")


# Native network bundles, snapshots and circuit diagrams


def save_bundle(bundle, directory):
    """Write a new bundle and verify that SNNLab can reopen it."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"network bundle already exists: {directory}")
    bundle.write(directory, visualise=False)
    lang.load_bundle(directory)


def save_selected_snapshot(result, directory):
    """Export the selected epoch without rerunning or mutating the final model."""
    selected = result.selected_checkpoint
    metadata = result.snapshots["end"].metadata
    execution = dict(
        metadata["execution"],
        completed_updates=selected.completed_updates,
        selected_epoch=selected.data_state["epoch"],
        role="best_validation",
    )
    sim.write_run_snapshot(
        directory / "end",
        sim.RunSnapshot(dict(metadata, execution=execution), selected.parameters),
    )


def save_student_networks(run, student, teacher):
    """Keep both graphs, diagrams and snapshot roles with each adaptation."""
    for name, bundle in (("network", student), ("teacher", teacher)):
        save_bundle(bundle, run.export / f"{name}.bundle")
        bundle.visualise(run.export / f"{name}-circuit.svg", view="circuit")
    run.details["scientific_artifacts"] = {
        "snapshot_stages": {
            "training": ["start", "end"],
            "teacher": ["start"],
            "best-validation": ["end"],
        }
    }


# Base checkpoints and their scientific roles


# The native names map to the same four matrices in base models and students.
PARAMETERS = recipe.ARTIFICIAL_MAPPING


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


def save_weights(path, weights):
    """Expand a single positive zero only when all FP32 bits are zero."""
    compact = {}
    for key, tensor in weights.items():
        if tensor.dtype != torch.float32 or tensor.ndim != 2:
            raise ValueError(f"Expected an FP32 matrix for {key}")
        value = tensor.detach().cpu().contiguous()
        if not torch.count_nonzero(value.view(torch.int32)):
            value = value.new_zeros(()).expand(value.shape)
        compact[key] = value
    torch.save(compact, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    if restored.keys() != weights.keys():
        raise ValueError("Checkpoint matrix names changed")
    for name, original in weights.items():
        saved = restored[name]
        if saved.dtype != original.dtype or not torch.equal(
            saved.contiguous().view(torch.int32),
            original.detach().cpu().contiguous().view(torch.int32),
        ):
            raise ValueError(f"Checkpoint changed bits for {name}")


def save_checkpoints(directory, *, best_epoch, selected, epochs, final):
    """Verify both FP32 states on write and pin their file hashes."""
    checkpoints = {}
    for role, epoch, state in (
        ("best_validation", best_epoch, selected),
        ("final_epoch", epochs, final),
    ):
        filename = CHECKPOINT_FILES[role]
        path = directory / filename
        save_weights(path, state)
        checkpoints[role] = dict(
            filename=filename, epoch=epoch, sha256=file_sha256(path)
        )
    return checkpoints


def checkpoint_tensors(path, training):
    n_in, n_e, n_i, n_out = (
        training[k] for k in ("n_in", "n_hidden", "n_inh", "n_out")
    )
    for key in (
        "adaptive_threshold",
        "train_leak",
        "signed_readout",
        "readout_bias",
        "state_clamp",
        "trainable_w_ee",
        "trainable_w_ii",
    ):
        if training.get(key, False) is not False:
            raise ValueError(f"unsupported checkpoint dynamics: {key}")
    if training.get("dales_law") is not True:
        raise ValueError("requires Dale-constrained bank weights")
    if training.get("hidden_sizes", [n_e]) != [n_e] or training["readout_mode"] not in (
        "mem-mean",
        "spike-count",
    ):
        raise ValueError("requires one E/I layer with mean pre-reset voltage readout")
    shapes = {
        "W_ff.0": (n_in, n_e),
        "W_ff.1": (n_e, n_out),
        "W_ee.1": (n_e, n_e),
        "W_ei.1": (n_e, n_i),
        "W_ie.1": (n_i, n_e),
        "W_ii.1": (n_i, n_i),
    }
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or set(state) != set(shapes):
        raise ValueError("checkpoint must contain exactly six matrices")
    for key, shape in shapes.items():
        value = state[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or tuple(value.shape) != shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"invalid checkpoint tensor: {key}")
        if key in ("W_ee.1", "W_ii.1") and torch.count_nonzero(value):
            raise ValueError(f"unsupported same-population recurrence: {key}")
        if key in ("W_ei.1", "W_ie.1") and (value < 0).any():
            raise ValueError(f"negative recurrent weight: {key}")
    return state


def resolve_checkpoint(train_dir: Path, role: str) -> dict:
    """Return a verified checkpoint record for ``role`` or fail closed."""
    train_dir = Path(train_dir).resolve()
    if role not in CHECKPOINT_FILES:
        raise ValueError(
            f"unknown checkpoint role {role!r}; expected one of {sorted(CHECKPOINT_FILES)}"
        )
    metrics_path = train_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"cannot read checkpoint metadata from {metrics_path}"
        ) from exc
    recorded = metrics.get("checkpoints", {}).get(role)
    if not isinstance(recorded, dict):
        raise RuntimeError(f"{metrics_path} does not register checkpoint role {role!r}")
    filename = recorded.get("filename")
    if filename != CHECKPOINT_FILES[role]:
        raise RuntimeError(
            f"{metrics_path} maps {role!r} to {filename!r}, expected {CHECKPOINT_FILES[role]!r}"
        )
    path = train_dir / filename
    if not path.is_file():
        raise RuntimeError(f"missing {role} checkpoint: {path}")
    digest = file_sha256(path)
    if recorded.get("sha256") != digest:
        raise RuntimeError(f"checkpoint hash mismatch for {path}")
    expected_epoch = (
        metrics.get("best_epoch")
        if role == "best_validation"
        else metrics.get("config", {}).get("epochs")
    )
    if int(recorded.get("epoch", -1)) != int(expected_epoch):
        raise RuntimeError(
            f"checkpoint epoch mismatch for {path}: {recorded.get('epoch')} != {expected_epoch}"
        )
    return {
        "training_cell": metrics["training_cell_name"],
        "role": role,
        "filename": filename,
        "epoch": int(recorded["epoch"]),
        "sha256": digest,
        "path": path,
    }


def public_provenance(record: dict) -> dict:
    """Drop the host-specific path before publishing checkpoint provenance."""
    return {
        key: record[key]
        for key in ("training_cell", "role", "filename", "epoch", "sha256")
    }


def parent_checkpoints(bank, student):
    """Pin the matched COBA and PING parents before starting fine-tuning."""
    return {
        name: {
            "checkpoint": public_provenance(
                resolve_checkpoint(bank.unit(name), "final_epoch")
            )
        }
        for name in student_parents(student).values()
    }


# Fine-tuning inputs and parent provenance


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def check_parent_split(cfg, train, validation):
    """Reject missing, reordered or mismatched rows before teacher calibration."""
    if (len(train), len(validation)) != recipe.student_split(cfg["training_run_id"]):
        raise ValueError("Unexpected student MNIST split")
    ids = np.concatenate((train, validation))
    if (
        len(np.unique(ids)) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= recipe.MNIST_TRAIN_SAMPLES)
    ):
        raise ValueError("Invalid student MNIST image IDs")
    for kind in ("coba", "ping"):
        split = cfg["source_configurations"][kind]["dataset_split"]
        if (
            split["optimizer_train_samples"] != len(train)
            or split["validation_samples"] != len(validation)
            or split["train_ids_sha256"] != array_digest(train.astype("<i8"))
            or split["validation_ids_sha256"] != array_digest(validation.astype("<i8"))
            or split["official_test_used_during_training"] is not False
        ):
            raise ValueError(f"Different MNIST split for {kind} parent")


def validate_source_configuration(conf, cfg):
    expected = {
        "dt": recipe.DT_MS,
        "t_ms": recipe.T_MS,
        "max_samples": sum(recipe.student_split(cfg["training_run_id"])),
        "input_rate": recipe.INPUT_RATE_HZ,
        "fr_reg_upper_strength": cfg["rate_penalty"],
        "fr_reg_upper_target_hz": cfg.get("rate_target_hz") or 0.0,
        "readout_mode": "mem-mean",
        "seed": cfg["seed"],
        "n_in": recipe.N_INPUT,
        "n_hidden": recipe.N_EXCITATORY,
        "n_inh": recipe.N_INHIBITORY,
        "n_out": recipe.N_OUTPUT,
        "tau_gaba_ms": recipe.TAU_GABA_GAMMA,
        "tau_ampa_ms": recipe.TAU_AMPA_MS,
        "v_grad_dampen": recipe.VOLTAGE_GRAD_DAMPEN,
    }
    if any(conf[k] != v for k, v in expected.items()):
        raise ValueError("Source settings do not match the ceiling and seed")


def checked_parameters(cfg, bank, provenance):
    if cfg["source_run"] != bank.run_id:
        raise ValueError("Student requires parents from its own working bank")
    params, configurations, pins = {}, {}, {}
    for kind in ("coba", "ping"):
        cell = cfg[kind + "_cell"]
        conf = load_json(bank.file(cell, "config.json"))
        validate_source_configuration(conf, cfg)
        pin = provenance[cell]["checkpoint"]
        path = bank.file(cell, pin["filename"])
        if (
            pin["training_cell"] != cell
            or pin["role"] != cfg["checkpoint_role"]
            or pin["epoch"] != 50
            or file_sha256(path) != pin["sha256"]
        ):
            raise ValueError("Invalid final-epoch checkpoint")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        params[kind] = {
            name: weights[key].clamp(min=0).clone()
            for name, key in recipe.ARTIFICIAL_MAPPING.items()
        }
        configurations[kind], pins[kind] = conf, pin
    for name in ("E_to_I.weight", "I_to_E.weight"):
        if torch.count_nonzero(params["coba"][name]):
            raise ValueError("COBA feedback is not disabled")
    cfg["source_checkpoints"], cfg["source_configurations"] = pins, configurations
    return params


# Artificial inhibition calibration


def validate_poisson_parameters(rates, amplitudes):
    if (
        rates.shape != amplitudes.shape
        or not np.isfinite(rates).all()
        or not np.isfinite(amplitudes).all()
        or np.any(rates < 0)
        or np.any(amplitudes < 0)
        or np.any((rates == 0) != (amplitudes == 0))
    ):
        raise ValueError("Invalid Poisson rates or amplitudes")


def poisson_expected_moments(rates, amplitude, cfg):
    decay = np.exp(-cfg["dt_ms"] / cfg["tau_gaba_ms"])
    increments = rates * cfg["dt_ms"] / 1000
    return (
        increments * amplitude / (1 - decay),
        np.sqrt(increments * amplitude.astype(np.float64) ** 2 / (1 - decay**2)),
    )


def relative_moment_error(actual, target):
    """Exact silence is valid; nonzero output against a zero target is not."""
    actual, target = np.asarray(actual), np.asarray(target)
    relative = np.full_like(actual, np.inf, dtype=np.float64)
    np.divide(actual, target, out=relative, where=target != 0)
    relative = np.abs(relative - 1)
    return np.where((target == 0) & (actual == 0), 0.0, relative)


def rate_summary(rates, cfg):
    return {
        name: dict(
            mean=float(rates[part].mean()),
            min=float(rates[part].min()),
            max=float(rates[part].max()),
        )
        for name, part in {
            "train": slice(None, cfg["train_images"]),
            "validation": slice(cfg["train_images"], None),
        }.items()
    }


def student_calibration(metrics, cfg):
    """Check the summary produced while fitting the student's Poisson input."""
    summary = metrics["calibration"]
    count = cfg["train_images"] + cfg["validation_images"]
    if summary["images"] != count or any(
        not 0 <= summary[key] <= 1e-6 for key in ("max_mean_error", "max_sd_error")
    ):
        raise ValueError("Incomplete or inaccurate student calibration")
    for split in ("train", "validation"):
        rates = summary["poisson_rate_hz"][split]
        if not (
            0 <= rates["min"] <= rates["max"] < math.inf
            and 0 <= rates["mean"] < math.inf
            and rates["min"] * (1 - 1e-12)
            <= rates["mean"]
            <= rates["max"] * (1 + 1e-12)
        ):
            raise ValueError("Invalid student Poisson rate summary")
    return summary


# Compact model export. Native worker directories stay intact until verification.


def _check_graph(folder, rebuilt):
    original = lang.load_bundle(folder)
    if original.graph != rebuilt.graph or original.training != rebuilt.training:
        raise ValueError(f"Cannot reconstruct SNNLab definition in {folder}")
    return rebuilt.manifest["graph_digest"]


def _check_snapshot(folder, graph_digest, state):
    snapshot = sim.NetworkSnapshot.read(folder)
    if snapshot.graph_identity != graph_digest:
        raise ValueError(f"Wrong snapshot graph in {folder}")
    if parameter_digest(snapshot.load_parameters()) != parameter_digest(state):
        raise ValueError(f"Parameters differ from native snapshot in {folder}")


def _execution(metrics, report, seconds):
    require_cuda_report(report)
    performance = metrics["performance"]
    resolved = performance["resolved"]
    return dict(
        executor="snnlab.sim.train",
        optimizer="AdamW",
        objective="cross_entropy",
        precision=report,
        training_seconds=seconds,
        device=resolved["device"],
        compile_mode=resolved["compile_mode"],
        cuda_graphs=resolved["cuda_graphs"],
        fallbacks=performance.get("fallbacks", []),
    )


def _base_payload(source, cell):
    cfg = load_json(source / "config.json")
    metrics = load_json(source / "metrics.json")
    settings = cell["settings"]
    if any(cfg[k] != v for k, v in settings.items()) or metrics["config"] != cfg:
        raise ValueError(f"Inconsistent training settings in {source}")
    rebuilt = recipe.author_network(settings)
    states = {}
    for role, stage in (
        ("final_epoch", "training"),
        ("best_validation", "best-validation"),
    ):
        graph = _check_graph(source / stage / "network.bundle", rebuilt)
        if graph != cfg["graph_digest"]:
            raise ValueError(f"Unexpected base graph in {source}")
        state = checkpoint_tensors(source / CHECKPOINT_FILES[role], settings)
        native = {name: state[key] for name, key in PARAMETERS.items()}
        _check_snapshot(source / stage / "end", graph, native)
        states[role] = state
    config = dict(
        settings=settings,
        dataset=cfg["dataset_split"],
        validation=cfg["validation_encoder_draws"],
        network=dict(
            graph_digest=graph,
            biophysics=recipe.BIOPHYSICS,
            refractory_timing=recipe.REFRACTORY_TIMING,
            presentation_ms=cfg["realized_presentation_duration_ms"],
        ),
        execution=_execution(metrics, metrics["precision"], metrics["total_elapsed_s"]),
    )
    rows = [tuple(row[k] for k in HISTORY_COLUMNS) for row in metrics["epochs"]]
    return config, rows, states, metrics["best_epoch"]


def _student_payload(source, cfg, execution, parents):
    """Check that the portable parents reproduce teacher and student initialisation."""
    metrics = load_json(source / "native-metrics.json")
    excluded = {
        "source_configurations",
        "source_checkpoints",
        "dataset_sha256",
    }
    settings = {k: v for k, v in cfg.items() if k not in excluded}
    graph = _check_graph(
        source / "network.bundle", recipe.artificial_author_network(settings)
    )
    teacher = _check_graph(
        source / "teacher.bundle",
        recipe.artificial_author_network(settings, teacher=True),
    )
    pins = {}
    for kind, directory in parents.items():
        parent = load_json(directory / "config.json")
        identity = parent["identity"]
        if identity["name"] != cfg[kind + "_cell"] or identity["model"] != kind:
            raise ValueError(f"Unexpected {kind} parent in {source}")
        final = read_model_weights(directory, parent)["final_epoch"]
        pins[kind] = dict(
            name=identity["name"],
            role="final_epoch",
            **parent["checkpoints"]["final_epoch"],
        )
        params = {name: final[key].clamp(min=0) for name, key in PARAMETERS.items()}
        if kind == "ping":
            _check_snapshot(source / "teacher/start", teacher, params)
        else:
            params["artificial_to_E.weight"] = torch.ones(
                1, cfg["n_e"], dtype=torch.float32
            )
            _check_snapshot(source / "training/start", graph, params)
    best = metrics["selection_record"]["epoch"]
    updates_per_epoch = math.ceil(cfg["train_images"] / cfg["batch_size"])
    states = {}
    for role, checkpoint, stage, epoch in (
        ("best_validation", "best.checkpoint", "best-validation", best),
        ("final_epoch", "final.checkpoint", "training", cfg["epochs"]),
    ):
        native = sim.load_training_checkpoint(source / checkpoint)
        if (
            native.graph_digest != graph
            or native.data_state != {"epoch": epoch, "batch": 0}
            or native.completed_updates != epoch * updates_per_epoch
        ):
            raise ValueError(f"Invalid {role} student checkpoint in {source}")
        if set(native.parameters) != {*PARAMETERS, "artificial_to_E.weight"} or any(
            not torch.isfinite(value).all() for value in native.parameters.values()
        ):
            raise ValueError(f"Invalid {role} student parameters in {source}")
        _check_snapshot(source / stage / "end", graph, native.parameters)
        states[role] = native.parameters
    config = dict(
        settings=settings,
        dataset=dict(
            **cfg["source_configurations"]["coba"]["dataset_split"],
            sha256=cfg["dataset_sha256"],
        ),
        validation=dict(
            draw_seeds=list(range(cfg["validation_draws"])),
            seed=cfg["validation_seed"],
            include_initial=True,
        ),
        network=dict(
            graph_digest=graph,
            teacher_graph_digest=teacher,
            biophysics=recipe.BIOPHYSICS,
            **recipe.refractory_configuration(),
        ),
        parents=pins,
        calibration=student_calibration(metrics, cfg),
        execution=dict(
            _execution(
                metrics,
                execution["precision"],
                metrics["training_seconds"],
            ),
            updates_per_epoch=updates_per_epoch,
        ),
    )
    rows = [
        (
            r["epoch"],
            None,
            r["validation_cross_entropies"][observations.OBJECTIVE],
            100 * r["validation_accuracy"],
            r["observations"]["validation"]["population_rates_hz"]["E"],
            None,
            None,
        )
        for r in metrics["epochs"]
    ]
    return config, rows, states, best


def _write_model(destination, identity, config, rows, states, best):
    destination.mkdir(parents=True)
    config.update(
        schema=MODEL_SCHEMA,
        identity=identity,
        selection="minimum validation cross-entropy, then highest accuracy, then earliest epoch",
        checkpoints={
            role: dict(
                epoch=best
                if role == "best_validation"
                else config["settings"]["epochs"],
                sha256=parameter_digest(state),
            )
            for role, state in states.items()
        },
    )
    with (destination / "history.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HISTORY_COLUMNS)
        writer.writerows(rows)
    torch.save(states, destination / "weights.pt")
    config["weights_sha256"] = file_sha256(destination / "weights.pt")
    write_json_atomic(destination / "config.json", config)
    saved = load_json(destination / "config.json")
    if (
        saved != config
        or [tuple(r.values()) for r in read_model_history(destination, saved)] != rows
    ):
        raise ValueError(f"Changed configuration or epoch history in {destination}")
    read_model_weights(destination, saved)


def export_models(run):
    """Publish only the three portable files per model from an isolated working copy."""
    definition = run.details["execution"]["configuration"]
    paths = training_paths(definition)
    execution = run.details["execution"]
    attempts = execution.get("bank", {}).pop("attempts", {})
    models = {}
    for cell in definition["cells"] + definition["students"]:
        name = cell["name"]
        key = name if name in paths else "students/" + name
        models[key] = {"path": paths[key]}
        if "bank" in execution:
            models[key]["attempt"] = attempts[name]
        source = run.export / key
        identity = model_identity(cell, paths[key])
        if identity["model"] == "artificial-i":
            cfg = run.details["students"][name]
            parents = {}
            for kind, parent in student_parents(cell).items():
                directory = run.export / parent
                if cfg["source_checkpoints"][kind] != public_provenance(
                    resolve_checkpoint(directory, "final_epoch")
                ):
                    raise ValueError(f"Parent checkpoint changed for {name}")
                parents[kind] = run.directory / paths[parent]
            payload = _student_payload(
                source,
                cfg,
                run.details["student_executions"][name]["execution"],
                parents,
            )
        else:
            payload = _base_payload(source, cell)
            if "environment" not in execution:
                execution["environment"] = load_json(source / "metrics.json")[
                    "environment"
                ]
        _write_model(run.directory / paths[key], identity, *payload)
    del run.details["students"], run.details["student_executions"]
    # Each config.json owns its settings. Keep only the shared recipe and one index.
    execution["configuration"] = {
        key: definition[key] for key in ("schema", "profile", "precision")
    }
    run.details["models"] = models
    run.details["retention"] = dict(
        schema="exp022.portable/v2",
        student_replays="none",
        weights="FP32",
        calibration="aggregate",
    )


def write_inventory(root, details):
    """Record relative checksums and sizes, excluding self-referential metadata."""
    files = {}
    tree_digest(root, exclude=("run.json", "integrity.json"), files=files)
    write_json_atomic(
        root / "integrity.json", dict(schema="exp022.integrity/v1", files=files)
    )
    details["retention"]["payload_bytes"] = sum(
        item["bytes"] for item in files.values()
    )


# Result validation for scheduling, worker retries and collection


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
        recorded_checkpoints = metrics.get("checkpoints", {})
        for role, filename in CHECKPOINT_FILES.items():
            expected_epoch = (
                metrics.get("best_epoch") if role == "best_validation" else epochs
            )
            record = recorded_checkpoints.get(role)
            if not isinstance(record, dict):
                reasons.append(f"missing {role} checkpoint metadata")
                continue
            if record.get("filename") != filename:
                reasons.append(f"{role} checkpoint filename mismatch")
            if record.get("epoch") != expected_epoch:
                reasons.append(f"{role} checkpoint epoch mismatch")
            path = directory / filename
            if record.get("sha256") != file_sha256(path):
                reasons.append(f"{role} checkpoint hash mismatch")
            try:
                checkpoint_tensors(path, config)
            except Exception as exc:  # noqa: BLE001
                reasons.append(
                    f"{role} checkpoint load failed: {type(exc).__name__}: {exc}"
                )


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
        config = load_json(directory / "config.json")
        metrics = load_json(directory / "metrics.json")
        history = metrics.get("epochs", [])
    except (OSError, ValueError) as exc:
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
        expected["microbatch_size"] = None
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "valid": False,
            "state": "invalid",
            "reasons": [f"unresolved manifest contract: {exc}"],
        }
    for key, wanted in expected.items():
        actual = config.get(key)
        if not _same(actual, wanted) or not _same(nested.get(key), wanted):
            reasons.append(f"config {key} mismatch: {actual!r} != {wanted!r}")
    epochs = expected["epochs"]
    if [row.get("epoch") for row in history] != list(range(1, epochs + 1)):
        reasons.append(f"history did not reach epoch {epochs} in order")
    expected_train_samples = round(
        expected["max_samples"] * (1 - recipe.VALIDATION_FRACTION)
    )
    if any(row.get("samples") != expected_train_samples for row in history):
        reasons.append(f"expected {expected_train_samples} training samples per epoch")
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


def _stamp_bank_identity(directory: Path, manifest: dict, row: dict) -> None:
    require_writable_root(directory)
    identity = {
        "bank_id": manifest["bank_id"],
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "resource_tier": row["resource_tier"],
        "bank_repository_commit": manifest["repository"]["commit"],
        "bank_resolved_parameters": row["parameters"],
    }
    for filename in ("config.json", "metrics.json"):
        path = directory / filename
        payload = load_json(path)
        payload.update(identity)
        nested = payload.get("config")
        if isinstance(nested, dict):
            nested.update(identity)
        write_json_atomic(path, payload)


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
    for kind, name in student_parents(row).items():
        parent = parent_root / name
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
        student_calibration(load_json(directory / "native-metrics.json"), cfg)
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
        or cfg["precision"] != concurrent_compute.PRECISION
        or cfg["validation_encoder_draws"] != recipe.validation_protocol()
    ):
        raise ValueError("Different execution protocol or bank identity")
    require_cuda_report(load_json(directory / "metrics.json")["precision"])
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


# Per-model attempt ownership and recovery


_candidate_cells = ContextVar("exp022_candidate_cells", default=None)


def require_writable_root(directory: Path) -> None:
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
        "command": bank_worker_command(
            Path(manifest["bank_root"]) / "bank.json",
            cell["name"],
            student=cell["resource_tier"] == "student",
        ),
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
    """Check local processes only. The Slurm launcher checks jobs in batches."""
    if record.get("state") != "running":
        return False
    if record.get("slurm_job_id") or record.get("hostname") != socket.gethostname():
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
    manifest: dict[str, Any], cell: dict[str, Any]
) -> tuple[dict[str, Any], Path]:
    """Claim a cell exclusively. Only explicit recovery may release a stale lock."""
    name = cell["name"]
    lock = lock_path(manifest, name)
    lock.parent.mkdir(parents=True, exist_ok=True)
    record_file = status_path(manifest, name)
    attempt_id = str(uuid.uuid4())
    record = run_record_base(manifest, cell)
    record["attempt_id"] = attempt_id
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        prior = load_json(record_file) if record_file.exists() else {}
        if prior.get("slurm_job_id"):
            raise RuntimeError(f"unresolved Slurm attempt lock for {name}") from exc
        active = attempt_is_active(prior)
        if active is True:
            raise RuntimeError(f"cell {name} is owned by an active attempt") from exc
        state = "stale" if active is False else "unconfirmed"
        raise RuntimeError(f"cell {name} has a {state} attempt lock") from exc
    with os.fdopen(descriptor, "w") as handle:
        json.dump({"attempt_id": attempt_id, "cell_name": name}, handle)
        handle.write("\n")
    try:
        if record_file.exists():
            record["previous_attempt"] = load_json(record_file)
        write_json_atomic(record_file, record)
    except BaseException:
        release_attempt(lock, attempt_id)
        raise
    return record, lock


def release_attempt(lock: Path, attempt_id: str) -> None:
    try:
        owner = load_json(lock)
    except (OSError, ValueError):
        return
    if owner.get("attempt_id") == attempt_id:
        lock.unlink(missing_ok=True)


def summarize_status(
    manifest: dict[str, Any], *, load_checkpoint: bool = True
) -> dict[str, Any]:
    rows = []
    for cell in bank_tasks(manifest):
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
                attempt = load_json(record_path)
                if attempt.get("state") == "running":
                    activity = attempt_is_active(attempt)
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


@contextmanager
def model_attempt(manifest, row):
    """Yield a private output directory, or None for a verified prior result."""
    name = row["name"]
    directory = Path(row["output_directory"])
    require_writable_root(directory)
    if result_status(manifest, row, full=True)["valid"]:
        print(f"[skip-valid] {name} is complete and will not be touched")
        yield None
        return
    record, lock = acquire_attempt(manifest, row)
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
            yield None
            return

        staged.parent.mkdir(parents=True)
        record["compute_run_id"] = manifest["compute_run_id"]
        record["gpu"] = _gpu_metadata()
        write_json_atomic(status, record)
        yield staged
        if row["resource_tier"] != "student":
            _stamp_bank_identity(staged, manifest, row)
        _validate_output(manifest, row, staged, full=True)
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


# Atomic publication of compute and analysis stages


def live_slot():
    return REPO / "experiments" / recipe.SLUG / "data/live"


def _new_stage(candidate, stage, configuration, inputs, *, identity=None):
    directory = candidate / stage
    directory.mkdir()
    details = describe_trial(
        recipe.SLUG, stage, configuration, inputs, identity=identity
    )
    run = SimpleNamespace(
        directory=directory,
        export=directory,
        scratch=directory / ".scratch",
        details=details,
        run_id=details["run_id"],
    )
    run.scratch.mkdir()
    return run


def _write_metadata(run):
    if not any(run.directory.iterdir()):
        raise ValueError("No results produced")
    record = trial_summary(run.details)
    record["schema"] = EXP022_RUN_SCHEMA
    record.update(
        {
            k: v
            for k, v in run.details.items()
            if k not in ("run_id", "experiment", "stage", "inputs")
        }
    )
    record["metadata_sha256"] = manifest_hash(record)
    write_json_atomic(run.directory / "run.json", record)


@contextmanager
def analysis_stage(compute, configuration):
    """Carry the selected compute forward and replace only its analysis."""
    target_dir = live_slot()
    with replacement(target_dir) as candidate:
        compute.check_unchanged()
        shutil.copytree(
            compute.directory,
            candidate / "compute",
            copy_function=os.link
            if compute.directory == target_dir / "compute"
            else shutil.copy2,
        )
        run = _new_stage(candidate, "analyse", configuration, {"compute": compute})
        yield run
        shutil.rmtree(run.scratch)
        compute.check_unchanged()
        _write_metadata(run)


def promote_cells(export: Path) -> None:
    """Promote a tool-native cells/ bank to canonical unit directories."""
    cells = export / "cells"
    for source in sorted(cells.iterdir()):
        target = export / source.name
        if target.exists():
            raise ValueError(f"cell export already exists: {target}")
        source.rename(target)
    cells.rmdir()


def require_base_results(root):
    split_by_size = {}
    for cell in recipe.configuration()["cells"]:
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
        for role in CHECKPOINT_FILES:
            checkpoint = resolve_checkpoint(directory, role)
            if checkpoint["training_cell"] != cell["name"] or (
                role == "final_epoch" and checkpoint["epoch"] != 50
            ):
                raise ValueError(f"Unexpected checkpoint in {directory}")
        require_cuda_report(load_json(directory / "metrics.json")["precision"])


@contextmanager
def bank_stage(configuration, *, identity=None):
    """Publish the complete bank only after all adaptations succeed."""
    if configuration.get("schema") != COMPACT_SCHEMA:
        raise ValueError(f"Expected {COMPACT_SCHEMA} training settings")
    training_paths(configuration)
    with replacement(live_slot()) as candidate:
        run = _new_stage(candidate, "compute", configuration, {}, identity=identity)
        run.export = run.scratch / "native"
        run.export.mkdir()
        token = _candidate_cells.set(run.export.resolve() / "cells")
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
        export_models(run)
        shutil.rmtree(run.scratch)
        write_inventory(run.directory, run.details)
        run.details["payload_sha256"] = training_digest(run.directory)
        _write_metadata(run)
        verify_training_stage(TrainingBank.read(run.directory))


@contextmanager
def _collect_bank(manifest):
    """Stage verified base models, then authenticate and add students."""
    definition = recipe.configuration()
    if [row["name"] for row in manifest["cells"]] != [
        row["name"] for row in definition["cells"]
    ] or manifest["students"] != definition["students"]:
        raise ValueError("bank finalization requires all 102 cells and 21 students")
    students = student_rows(manifest)
    tasks = [*manifest["cells"], *students]
    attempts = {row["name"]: completed_result(manifest, row) for row in tasks}
    source = Path(manifest["bank_root"]) / "cells"
    verify_backup(REPO, recipe.SLUG)
    with bank_stage(definition, identity=manifest["compute_run_id"]) as run:
        run.details["execution"]["bank"] = {
            "manifest_sha256": manifest["manifest_sha256"],
            "attempts": {
                name: {
                    k: record[k]
                    for k in ("attempt_id", "slurm_job_id", "payload_sha256")
                }
                for name, record in attempts.items()
            },
        }
        for row in manifest["cells"]:
            name = row["name"]
            shutil.copytree(
                source / name,
                run.export / "cells" / name,
                symlinks=True,
                ignore=shutil.ignore_patterns("attempt.json"),
            )
            if (
                tree_digest(run.export / "cells" / name)
                != attempts[name]["payload_sha256"]
            ):
                raise ValueError(f"Changed base model during copy: {name}")
        yield run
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


def publication_path(manifest):
    return Path(manifest["bank_root"]) / "published.json"


def published_run(manifest):
    """Check a collector receipt against live metadata during recovery."""
    marker = publication_path(manifest)
    if not marker.exists():
        return None
    receipt = load_json(marker)
    directory = live_slot() / "compute"
    path = directory / "run.json"
    if (
        receipt["run_id"] != manifest["compute_run_id"]
        or not path.is_file()
        or receipt.get("run_sha256") != file_sha256(path)
    ):
        raise ValueError("Previously published bank was replaced or changed")
    return receipt["run_id"]


def live_matches(manifest):
    """A complete directory swap can precede the publication receipt."""
    summary = live_slot() / "compute/run.json"
    return (
        summary.exists() and load_json(summary).get("id") == manifest["compute_run_id"]
    )


@contextmanager
def parallel_bank(manifest):
    """Yield a candidate for collection, or None to repair a publication receipt."""
    live = live_slot()
    marker = publication_path(manifest)
    run_id = manifest["compute_run_id"]
    with operation_lock(live.parent):
        if not live_matches(manifest):
            if marker.exists():
                raise ValueError("This bank was already published and live has changed")
            with _collect_bank(manifest) as run:
                yield run
        else:
            if marker.exists():
                published_run(manifest)
            yield None
        bank = TrainingBank.read(live / "compute")
        if (
            bank.run_id != run_id
            or bank.details["execution"]["bank"]["manifest_sha256"]
            != manifest["manifest_sha256"]
        ):
            raise ValueError("Published bank identity changed")
        digest = verify_training_stage(bank)
        bank.check_unchanged()
        write_json_atomic(
            marker,
            dict(
                run_id=run_id,
                payload_sha256=digest,
                run_sha256=file_sha256(bank.directory / "run.json"),
            ),
        )
