"""Durable Modal submission receipts and independent result collection.

This module does not import the training app or build/upload an image when polled.
"""

import fcntl
import json
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from experiments.recordings import (
    experiment_dir,
    metadata_hashes,
    read_recording,
    selected_input,
)
from libraries.atomic import load_json, operation_lock, replacement, write_json_atomic
from libraries.hpc.provenance import utc_now

VOLUME = "pinglab-compute-results"
RECEIPT = Path("receipt.json")


def job_folder(root, identity):
    if not re.fullmatch(r"exp[0-9]{3}-[a-f0-9]{32}-compute", identity):
        raise ValueError("Invalid Modal job identifier")
    return root / ".jobs" / identity


def current(root, experiment):
    slot = experiment_dir(root, experiment) / "data/live"
    return {
        stage: read_recording(slot / stage).run_id
        for stage in ("compute", "analyse")
        if (slot / stage).exists()
    }


def submit(
    root, experiment, worker, *, options, arguments, app_id, inputs=None, plan=None
):
    """Reserve once, spawn once, persist the call ID, and return without waiting."""
    dispatch = uuid.uuid4().hex
    inputs = inputs or {}
    with operation_lock(root, exclusive=False):
        for pin in inputs.values():
            selected_input(root, pin["run_id"], reference=pin)
        identity = f"{experiment}-{dispatch}-compute"
        temporary = job_folder(root, identity)
        temporary.mkdir(parents=True)
        reservation = dict(experiment=experiment, run_id=identity)
        receipt = {
            "schema": "pinglab.modal-dispatch/v1",
            "run_id": identity,
            "experiment": experiment,
            "dispatch": dispatch,
            "app_id": app_id,
            "function_call_id": None,
            "volume": VOLUME,
            "remote_path": f"{dispatch}/compute",
            "previous": current(root, experiment),
            "prepared_at": utc_now(),
            "resources": options,
            "inputs": inputs,
        }
        if plan is not None:
            receipt["plan"] = plan
        write_json_atomic(temporary / RECEIPT, receipt)
        # Keep the prepared receipt if submission raises: its outcome may be unknown.
        call = worker.with_options(**options).spawn(
            experiment, reservation, dispatch, **arguments, submission=receipt
        )
        receipt.update(function_call_id=call.object_id, submitted_at=utc_now())
        write_json_atomic(temporary / RECEIPT, receipt)
        return receipt


def pending(root, identity):
    directory = job_folder(root, identity)
    receipt = load_json(directory / RECEIPT)
    experiment, dispatch, _ = identity.split("-")
    if (
        receipt["run_id"] != identity
        or receipt["experiment"] != experiment
        or receipt["dispatch"] != dispatch
        or receipt["remote_path"] != f"{dispatch}/compute"
        or receipt["volume"] != VOLUME
    ):
        raise ValueError("Mismatched job receipt")
    return directory, receipt


def completed_files(receipt, volume, call_factory):
    """Prefer durable volume evidence; call results can expire after seven days."""
    try:
        marker = json.loads(
            b"".join(volume.read_file(f"{receipt['dispatch']}/completion.json"))
        )
    except FileNotFoundError:
        if not receipt["function_call_id"]:
            return None, "submission_unknown"
        try:
            files = call_factory(receipt["function_call_id"]).get(timeout=0)
        except TimeoutError:
            return None, "pending"
        return files, "completed"
    if (
        marker.get("run_id") != receipt["run_id"]
        or marker.get("dispatch") != receipt["dispatch"]
    ):
        raise ValueError("remote completion marker identifies a different job")
    return marker["files"], "completed"


def collect_files(root, identity, receipt, files, volume):
    """Retry interrupted transfers under the same reservation, then validate/rename."""
    if (
        not isinstance(files, dict)
        or not files
        or any(not isinstance(f, str) for f in files)
    ):
        raise ValueError("invalid remote file inventory")
    paths = [Path(f) for f in files]
    if len(set(paths)) != len(paths) or any(
        p.is_absolute() or ".." in p.parts or p == Path(".") for p in paths
    ):
        raise ValueError("unsafe remote result path")
    directory, saved = pending(root, identity)
    if saved != receipt:
        raise ValueError("Receipt changed")
    experiment = receipt["experiment"]
    live = experiment_dir(root, experiment) / "data/live"
    if not {Path("run.json"), Path("details.json")} < set(paths):
        raise ValueError("Missing remote payload or metadata")
    with replacement(live) as candidate:
        if current(root, experiment) != receipt["previous"]:
            raise ValueError("Local results changed since dispatch")
        download = candidate / "compute"
        for relative in paths:
            target = download / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                for chunk in volume.read_file(
                    f"{receipt['remote_path']}/{relative.as_posix()}"
                ):
                    handle.write(chunk)
                if handle.tell() != files[relative.as_posix()]:
                    raise ValueError("Incomplete result transfer")
        source = read_recording(download)
        record = source.details
        if (
            record["experiment"] != experiment
            or record["stage"] != "compute"
            or record["origin"] != f"modal-{receipt['dispatch']}"
            or record["inputs"] != receipt["inputs"]
        ):
            raise ValueError("Downloaded result does not match submitted compute")
        for role, pin in receipt["inputs"].items():
            selector = (
                receipt.get("plan", {}).get("selectors", {}).get(role, pin["run_id"])
            )
            selected_input(root, selector, reference=pin)
        record["execution"]["modal"] = receipt
        write_json_atomic(download / "details.json", record)
        write_json_atomic(candidate / "fingerprints.json", metadata_hashes(candidate))
    write_json_atomic(directory / "collected.json", {"id": source.run_id})


@contextmanager
def collection_lock(directory):
    path = directory / ".scratch/modal-collect.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another collector owns this run") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def check(root, identity, *, collect=False, volume=None, call_factory=None):
    directory, receipt = pending(root, identity)
    with collection_lock(directory):
        if (directory / "collected.json").exists():
            return {"run_id": identity, "status": "collected"}
        if volume is None or call_factory is None:
            import modal

            volume = volume if volume is not None else modal.Volume.from_name(VOLUME)
            call_factory = call_factory or modal.FunctionCall.from_id
        files, status = completed_files(receipt, volume, call_factory)
        if status == "completed" and collect:
            collect_files(root, identity, receipt, files, volume)
            status = "collected"
        return {
            "run_id": identity,
            "status": status,
            "app_id": receipt["app_id"],
            "function_call_id": receipt["function_call_id"],
        }
