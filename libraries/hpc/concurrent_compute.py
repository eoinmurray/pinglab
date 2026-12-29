"""Execution controls for local and remote SNNLab workers."""

from __future__ import annotations

import contextlib
import fcntl
import multiprocessing
import os
import socket
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextvars import ContextVar
from importlib.metadata import version
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

from libraries.hpc.provenance import load_json, utc_now, write_json_atomic

SHARD_SCHEMA = "pinglab.concurrent-shard/v1"
SCHEDULER_KEYS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")

WorkItem = Mapping[str, Any]
Inventory = Mapping[str, str]


def work_item_ids(items: Sequence[WorkItem]) -> list[str]:
    """Return stable work identities and reject ambiguous plans."""
    identities = [item.get("id") for item in items]
    if any(not isinstance(identity, str) or not identity for identity in identities):
        raise ValueError("concurrent work items require nonempty string ids")
    if len(set(identities)) != len(identities):
        raise ValueError("concurrent work item ids must be unique within a shard")
    return identities


@contextlib.contextmanager
def compute_lock(directory: Path, *, exclusive: bool) -> Iterator[None]:
    """Exclude collectors from workers without serialising sibling workers."""
    path = directory / ".scratch/compute.lock"
    if any(p.is_symlink() for p in (directory, *directory.parents, path.parent, path)):
        raise ValueError("compute working paths must not use symlinks")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as handle:
        try:
            fcntl.flock(
                handle,
                (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise ValueError("compute reservation is busy") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _worker_metadata() -> dict[str, Any]:
    import torch

    device = (
        {
            "type": "cuda",
            "name": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        if torch.cuda.is_available()
        else {"type": "cpu", "torch": torch.__version__}
    )
    return {
        "host": socket.gethostname(),
        "device": device,
        "command": [sys.executable, *sys.argv],
        "scheduler": {
            key: os.environ[key] for key in SCHEDULER_KEYS if key in os.environ
        },
    }


def _active_worker(directory, item, index, count, worker, arguments, inventory, frozen):
    """One non-resumable child of an already active, coordinator-owned stage."""
    with compute_lock(directory, exclusive=False):
        folder = directory / ".scratch/shards" / str(index)
        folder.mkdir(parents=True, exist_ok=True)
        lock = folder / "writer.lock"
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        try:
            started = utc_now()
            result = worker(directory, item, index, *arguments)
            record = {
                **frozen,
                "schema": SHARD_SCHEMA,
                "index": index,
                "count": count,
                "work_items": work_item_ids((item,)),
                "allocation": dict(item),
                "worker_pid": os.getpid(),
                "started_at": started,
                "completed_at": utc_now(),
                **_worker_metadata(),
                "files": dict(inventory(directory, item, index)),
                "result": result,
            }
            write_json_atomic(folder / "completed.json", record)
        finally:
            lock.unlink()


def run_active_workers(*, run, items, worker, arguments=(), inventory):
    """Spawn isolated same-host workers inside one active StageRun.

    The coordinator already owns the stage
    writer lock and its run.json. Children never reserve, complete or edit that
    manifest. They write disjoint outputs and scratch completion records. This
    path is not resumable: any failure cancels and joins siblings, leaving the
    coordinator's stage hidden. Spawn avoids inherited CUDA and RNG state.
    """
    identities = work_item_ids(items)
    if not identities:
        raise ValueError("concurrent execution requires work items")
    directory = run.directory
    active = load_json(directory / "details.json")
    if (
        active["run_id"] != run.run_id
        or active["stage"] != "compute"
        or not (directory / ".writer.lock").is_file()
        or (directory / ".scratch/shards").exists()
    ):
        raise ValueError(
            "workers require a fresh active coordinator-owned compute stage"
        )
    frozen = {
        "run_id": run.run_id,
        "experiment": active["experiment"],
        "inputs": active["inputs"],
        "configuration": active["execution"]["configuration"],
        "source": active["provenance"],
    }
    context = multiprocessing.get_context("spawn")
    processes = []
    try:
        for index, item in enumerate(items):
            process = context.Process(
                name=f"{run.run_id}-{item['id']}",
                target=_active_worker,
                args=(
                    directory,
                    item,
                    index,
                    len(items),
                    worker,
                    arguments,
                    inventory,
                    frozen,
                ),
            )
            process.start()
            processes.append(process)
        pending = {process.sentinel: process for process in processes}
        while pending:
            for sentinel in wait(list(pending)):
                process = pending.pop(sentinel)
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError(
                        f"concurrent worker {process.name} failed with exit code {process.exitcode}"
                    )
    finally:
        # This also handles spawn failures, KeyboardInterrupt and failed children.
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
    records, occupied = [], set()
    with compute_lock(directory, exclusive=True):
        for index, item in enumerate(items):
            folder = directory / ".scratch/shards" / str(index)
            if (folder / "writer.lock").exists():
                raise ValueError("worker exited without releasing its writer lock")
            record = load_json(folder / "completed.json")
            expected = {
                **frozen,
                "schema": SHARD_SCHEMA,
                "index": index,
                "count": len(items),
                "work_items": [item["id"]],
                "allocation": dict(item),
            }
            if any(record.get(key) != value for key, value in expected.items()):
                raise ValueError(
                    "worker completion does not match the active compute allocation"
                )
            files = dict(inventory(directory, item, index))
            if (
                not files
                or record.get("files") != files
                or occupied.intersection(files)
            ):
                raise ValueError(
                    "worker payload is missing, changed or overlaps another worker"
                )
            occupied.update(files)
            records.append(record)
    # Only the coordinator updates authoritative provenance; no finalization here.
    run.details["execution"]["workers"] = [
        {
            key: record[key]
            for key in (
                "index",
                "work_items",
                "started_at",
                "completed_at",
                "host",
                "device",
                "scheduler",
                "command",
                "allocation",
                "worker_pid",
            )
        }
        for record in records
    ]
    return records


# Capture the numerical policy actually observed by each worker.
PRECISION = "highest"
_observations = ContextVar("precision_observations", default=None)


def check_precision():
    import torch

    if (
        os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
        or os.getenv("NVIDIA_TF32_OVERRIDE") == "1"
        or torch.get_float32_matmul_precision() != PRECISION
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or any(torch.is_autocast_enabled(d) for d in ("cpu", "cuda", "mps"))
    ):
        raise RuntimeError("Reduced precision enabled outside the SNNLab executor")


@contextlib.contextmanager
def highest_precision():
    """Cover loss, backward and optimizer operations outside SNNLab's scope."""
    import torch

    previous = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    token = _observations.set([])
    try:
        torch.set_float32_matmul_precision(PRECISION)
        torch.backends.cudnn.allow_tf32 = False
        check_precision()
        yield
    finally:
        _observations.reset(token)
        torch.backends.cudnn.allow_tf32 = previous[1]
        torch.set_float32_matmul_precision(previous[0])


def precision_report():
    import torch

    return dict(
        requested=PRECISION,
        torch=str(torch.__version__),
        snnlab=version("snnlab"),
        observed=list(_observations.get() or ()),
    )


def _verify_precision(metrics, device, *, native=False):
    """Only accept executed observations, never a build-only performance report."""
    import torch

    check_precision()
    device = torch.device(device)
    if native:
        perf = metrics.get("performance", {})
        resolved = perf.get("resolved", {})
        policy = perf.get("requested", {}).get("precision")
        if resolved.get("device", "").split(":")[0] != device.type:
            raise RuntimeError(f"SNNLab did not execute on {device}")
        record = resolved.get("precision", {})
        training = metrics.get("precision", {})
        # simulate reports the policy name, train also reports actual autocast.
        if isinstance(training, str):
            training = {"policy": training}
        if (
            not isinstance(training, dict)
            or training.get("policy", policy) != PRECISION
            or training.get("autocast", "off") != "off"
        ):
            raise RuntimeError(f"Reduced native precision on {device}: {training}")
    else:
        record = metrics.get("precision", {})
        policy = record.get("policy")
    matmul = "highest" if device.type == "cuda" else "caller"
    if (policy, record.get("autocast"), record.get("matmul")) != (
        PRECISION,
        "off",
        matmul,
    ):
        raise RuntimeError(f"Unverified SNNLab precision on {device}: {record}")
    observed = _observations.get()
    row = dict(device=str(device), policy=policy, autocast="off", matmul=matmul)
    if observed is not None and row not in observed:
        observed.append(row)


def forward(model, *args, **kwargs):
    import torch

    check_precision()
    if model.precision != PRECISION:
        raise RuntimeError("GraphExecutor requires highest precision")
    parameters = tuple(model.parameters())
    if not parameters or any(
        p.dtype not in (torch.float32, torch.float64) for p in parameters
    ):
        raise RuntimeError("Reduced-precision model parameters")
    result = model(*args, **kwargs)
    _verify_precision(result.metrics, parameters[0].device)
    return result


def native(operation, **kwargs):
    check_precision()
    if kwargs["performance"].precision != PRECISION:
        raise RuntimeError("Native SNNLab execution requires highest precision")
    result = operation(**kwargs)
    _verify_precision(result.metrics, kwargs["device"], native=True)
    return result
