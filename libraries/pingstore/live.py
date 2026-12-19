"""One replaceable workspace per experiment and explicit, named snapshots."""

import ctypes
import hashlib
import os
import re
import shutil
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from .core import (
    EXPERIMENT_RE,
    PingstoreError,
    SourceRun,
    StageRun,
    capture_code,
    execution_origin,
    file_sha256,
    inventory,
    load_json,
    operation_lock,
    safe_file,
    utc_now,
    write_json_atomic,
)


def workspace(root, experiment, archive=None):
    if not EXPERIMENT_RE.fullmatch(experiment):
        raise PingstoreError("invalid experiment")
    if archive is not None and (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", archive)
        or re.fullmatch(r"run[0-9]+", archive)
    ):
        raise PingstoreError("invalid archive name")
    slot = "live" if archive is None else f"archive/{archive}"
    return safe_file(Path(root).resolve(), f"{experiment}/data/{slot}")


def fingerprint(directory):
    digest = hashlib.sha256()
    for name in sorted(inventory(directory)):
        digest.update(os.fsencode(name) + b"\0")
        digest.update(bytes.fromhex(file_sha256(directory / name)))
    return digest.hexdigest()


def read_stage(slot, stage):
    if stage not in ("compute", "analyse"):
        raise PingstoreError("invalid scientific stage")
    path = safe_file(slot, stage)
    record = load_json(safe_file(path, "run.json"))
    source = SourceRun(path, record)
    if (
        record["stage"] != stage
        or source.details["run_id"] != source.run_id
        or not source.export.is_dir()
    ):
        raise PingstoreError(f"inconsistent stage: {path}")
    return source


def fingerprints(slot):
    compute = read_stage(slot, "compute")
    values = {"compute": fingerprint(compute.directory)}
    if (slot / "analyse").exists():
        analysis = read_stage(slot, "analyse")
        if analysis.details["inputs"]["compute"]["run_id"] != compute.run_id:
            raise PingstoreError("analysis belongs to a different compute execution")
        values["analyse"] = fingerprint(analysis.directory)
    return values


def verify(slot):
    values = fingerprints(slot)
    if values != load_json(safe_file(slot, "fingerprints.json")):
        raise PingstoreError(f"evidence changed outside Pingstore: {slot}")
    return values


def _publish(candidate, target):
    """Exchange populated directories atomically on macOS and Linux."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        candidate.rename(target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(candidate), os.fsencode(target)
    if sys.platform == "darwin":
        status = libc.renamex_np(a, b, 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, a, -100, b, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise PingstoreError("atomic directory exchange unavailable")
    if status:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


@contextmanager
def _candidate(data):
    with (
        operation_lock(data),
        tempfile.TemporaryDirectory(dir=data, prefix=".stage-") as tmp,
    ):
        yield Path(tmp) / "candidate"


@contextmanager
def live_stage(repo, experiment, stage, *, configuration, compute=None):
    """Publish only a successful stage. Analysis replaces only its own directory."""
    if stage not in ("compute", "analyse") or (stage == "analyse") != (
        compute is not None
    ):
        raise PingstoreError("analysis requires the current compute input")
    slot = workspace(Path(repo) / "experiments", experiment)
    with _candidate(slot.parent) as candidate:
        inputs = {}
        if compute is not None:
            current = read_stage(slot, "compute")
            if (
                compute.directory != current.directory
                or compute.run_id != current.run_id
            ):
                raise PingstoreError("stale compute input")
            if (
                fingerprint(current.directory)
                != load_json(slot / "fingerprints.json")["compute"]
            ):
                raise PingstoreError("compute changed outside Pingstore")
            inputs["compute"] = current.reference
            # The old workspace is removed after exchange. Unchanged files keep their inodes.
            shutil.copytree(
                current.directory, candidate / "compute", copy_function=os.link
            )
        path = candidate / stage
        (path / "export").mkdir(parents=True)
        started = perf_counter()
        execution = dict(started_at=utc_now(), configuration=configuration)
        details = dict(
            run_id=f"{experiment}-{uuid.uuid4().hex}-{stage}",
            experiment=experiment,
            stage=stage,
            inputs=inputs,
            origin=execution_origin(),
            execution=execution,
            provenance=capture_code(repo),
        )
        run = StageRun(path, details)
        yield run
        if not any(run.export.iterdir()):
            raise PingstoreError("empty stage export")
        if (path / ".scratch").exists():
            shutil.rmtree(path / ".scratch")
        execution.update(
            completed_at=utc_now(), elapsed_seconds=perf_counter() - started
        )
        write_json_atomic(path / "details.json", details)
        write_json_atomic(
            path / "run.json",
            dict(
                id=run.run_id,
                experiment=experiment,
                stage=stage,
                created_at=execution["completed_at"],
                depends_on=[v["run_id"] for v in inputs.values()],
                metadata=dict(
                    origin=details["origin"],
                    duration_seconds=execution["elapsed_seconds"],
                ),
            ),
        )
        write_json_atomic(candidate / "fingerprints.json", fingerprints(candidate))
        _publish(candidate, slot)


def migrate_live(root, experiment, group):
    """Import a self-contained numbered pair without modifying the source."""
    if not re.fullmatch(r"run[0-9]{3,}", group):
        raise PingstoreError("expected a numbered group")
    live = workspace(root, experiment)
    source = safe_file(live.parent, group)
    with _candidate(live.parent) as candidate:
        if live.exists():
            raise PingstoreError("live already exists")
        expected = fingerprints(source)
        if "analyse" not in expected:
            raise PingstoreError("expected a complete pair")
        for stage in expected:
            if read_stage(source, stage).run_id != f"{experiment}-{group}-{stage}":
                raise PingstoreError("unexpected source identity")
            shutil.copytree(source / stage, candidate / stage)
        write_json_atomic(candidate / "fingerprints.json", expected)
        verify(candidate)
        _publish(candidate, live)
        return expected


def snapshot(root, experiment, name, *, restore=False):
    live = workspace(root, experiment)
    archive = workspace(root, experiment, name)
    source, target = (archive, live) if restore else (live, archive)
    with _candidate(live.parent) as candidate:
        if not restore and archive.exists():
            raise PingstoreError("archive already exists")
        verify(source)
        shutil.copytree(source, candidate, symlinks=True)
        values = verify(candidate)
        _publish(candidate, target)
        return values


def backup_workspace(root, experiment, destination):
    """Mirror only the live prefix. Never remove or replace a named archive."""
    from .remote import Remote, rclone

    live = workspace(root, experiment)
    remote = Remote(destination)
    prefix = remote.path("workspaces", experiment)
    uploaded = []
    with operation_lock(live.parent):
        slots = [live]
        archive = safe_file(live.parent, "archive")
        if archive.exists():
            slots.extend(
                workspace(root, experiment, p.name)
                for p in sorted(archive.iterdir())
                if not p.name.startswith(".")
            )
        for slot in slots:
            verify(slot)
            relative = slot.relative_to(live.parent).as_posix()
            target = f"{prefix}/{relative}"
            marker = target + "/fingerprints.json"
            if slot == live:
                rclone("deletefile", marker)
                rclone(
                    "sync",
                    slot,
                    target,
                    "--exclude",
                    "/fingerprints.json",
                    "--checksum",
                )
            else:
                rclone(
                    "copy",
                    slot,
                    target,
                    "--exclude",
                    "/fingerprints.json",
                    "--checksum",
                    "--immutable",
                )
            rclone(
                "copyto",
                slot / "fingerprints.json",
                marker,
                "--checksum",
                *([] if slot == live else ["--immutable"]),
            )
            uploaded.append(relative)
    return uploaded


def recover_workspace(root, experiment, destination, archive=None):
    """Download and verify a single backup before making it visible."""
    from .remote import Remote, rclone

    live = workspace(root, experiment)
    target = workspace(root, experiment, archive)
    with _candidate(live.parent) as candidate:
        if archive is not None and target.exists():
            raise PingstoreError("archive already exists")
        remote = Remote(destination).path(
            "workspaces", experiment, target.relative_to(live.parent).as_posix()
        )
        rclone("copy", remote, candidate)
        values = verify(candidate)
        _publish(candidate, target)
        return values
