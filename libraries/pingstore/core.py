"""A directory of immutable runs. Local operations never contact remote storage."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT_RE = re.compile(r"^exp[0-9]{3}$")
STAGE_ID_RE = re.compile(
    r"^(exp[0-9]{3})-(?:r|run)([0-9]{3,})-([a-z]+)(?:-phase-([a-z][a-z0-9-]*))?$"
)
GROUP_ID_RE = re.compile(
    r"^(exp[0-9]{3})-run([0-9]{3,})-([a-z]+)(?:-phase-([a-z][a-z0-9-]*))?$"
)
REFERENCE_RE = re.compile(
    r"^(exp[0-9]{3})/(run[0-9]{3,})/([a-z]+(?:-phase-[a-z][a-z0-9-]*)?)$"
)
RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,159}$")
PHASE_RE = re.compile(r"^[a-z][a-z0-9-]*$")
RUN_FIELDS = {
    "id",
    "experiment",
    "stage",
    "created_at",
    "description",
    "depends_on",
    "metadata",
}
_LOCKS = threading.local()


class PingstoreError(ValueError):
    """An invalid run or unsafe storage operation."""


def utc_now():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def run_id(value):
    if isinstance(value, str) and REFERENCE_RE.fullmatch(value):
        value = value.replace("/", "-")
    if (
        not isinstance(value, str)
        or not RUN_ID_RE.fullmatch(value)
        or value in {".", ".."}
    ):
        raise PingstoreError(f"invalid run ID: {value!r}")
    return value


def load_json(path):
    try:
        value = json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise PingstoreError(f"missing or invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise PingstoreError(f"expected a JSON object: {path}")
    return value


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with temporary.open("x") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_run(value):
    if not isinstance(value, dict) or set(value) - RUN_FIELDS:
        raise PingstoreError(
            "run.json must contain only simple run metadata; migrate old records first"
        )
    identity = run_id(value.get("id"))
    if identity != value["id"]:
        raise PingstoreError(
            "run.json IDs use the storage spelling expXXX-runXXX-stage; path references are accepted by lookup"
        )
    for key in ("experiment", "created_at"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise PingstoreError(f"run requires {key}")
    try:
        created = datetime.fromisoformat(value["created_at"].replace("Z", "+00:00"))
    except ValueError as error:
        raise PingstoreError("invalid created_at timestamp") from error
    if created.utcoffset() is None:
        raise PingstoreError("created_at requires a timezone")
    for key in ("stage", "description"):
        if key in value and not isinstance(value[key], str):
            raise PingstoreError(f"{key} must be a string")
    deps = value.get("depends_on")
    if not isinstance(deps, list):
        raise PingstoreError("depends_on must be a list of run IDs")
    for dependency in deps:
        if run_id(dependency) != dependency:
            raise PingstoreError("depends_on must use storage IDs")
    if len(set(deps)) != len(deps) or identity in deps:
        raise PingstoreError("duplicate or self dependency")
    if not isinstance(value.get("metadata", {}), dict):
        raise PingstoreError("metadata must be an object")
    json.dumps(value, allow_nan=False)
    return value


def safe_file(directory, relative):
    directory, relative = Path(directory), Path(relative)
    if relative.is_absolute() or ".." in relative.parts or str(relative) == ".":
        raise PingstoreError("file path must stay inside the run")
    target = directory / relative
    for candidate in (directory, target, *target.parents):
        if candidate.is_symlink():
            raise PingstoreError(f"run files must not use symlinks: {candidate}")
    return target


def run_root(root, identity, *, experiment=None):
    """Resolve one globally unique ID under its experiment's data directory."""
    root, identity = Path(root), run_id(identity)
    match = GROUP_ID_RE.fullmatch(identity)
    if match:
        owner, number, stage, phase = match.groups()
        if experiment is not None and experiment != owner:
            raise PingstoreError("run ID prefix differs from its experiment")
        return safe_file(
            root,
            f"{owner}/data/run{number}/{stage}" + (f"-phase-{phase}" if phase else ""),
        )
    prefix = identity.split("-", 1)[0]
    if experiment is None and EXPERIMENT_RE.fullmatch(prefix):
        experiment = prefix
    if experiment is not None:
        if not EXPERIMENT_RE.fullmatch(experiment):
            raise PingstoreError("invalid experiment identifier")
        if EXPERIMENT_RE.fullmatch(prefix) and prefix != experiment:
            raise PingstoreError("run ID prefix differs from its experiment")
        aliases = data_aliases(root, experiment)
        if identity in aliases:
            return run_root(root, aliases[identity], experiment=experiment)
        return safe_file(root, f"{experiment}/data/{identity}")
    matches = list(root.glob(f"exp[0-9][0-9][0-9]/data/{identity}"))
    if len(matches) != 1:
        raise PingstoreError(f"run unavailable or ambiguous: {identity}")
    return safe_file(root, matches[0].relative_to(root))


def run_directories(root):
    """Enumerate completed runs without walking exports or source directories."""
    root = Path(root)
    for experiment in sorted(root.glob("exp[0-9][0-9][0-9]")):
        data = safe_file(root, f"{experiment.name}/data")
        if not data.exists():
            continue
        for path in sorted(data.iterdir()):
            if re.fullmatch(r"run[0-9]{3,}", path.name):
                safe_file(data, path.name)
                for stage in sorted(path.iterdir()):
                    if not stage.name.startswith(".") and stage.is_dir():
                        yield stage
                continue
            if (
                path.name not in {"live", "archive"}
                and not path.name.startswith(".")
                and (path.is_dir() or path.is_symlink())
            ):
                yield path


def validate_run_directory(directory):
    directory = Path(directory)
    record = validate_run(load_json(safe_file(directory, "run.json")))
    grouped = GROUP_ID_RE.fullmatch(record["id"])
    stage_name = (
        grouped.group(3)
        + (f"-phase-{grouped.group(4)}" if grouped and grouped.group(4) else "")
        if grouped
        else None
    )
    if directory.name not in {record["id"], f".{record['id']}.tmp"} and not (
        grouped
        and directory.name == stage_name
        and directory.parent.name == f"run{grouped.group(2)}"
    ):
        raise PingstoreError("run directory and record identity differ")
    if grouped and (
        record["experiment"] != grouped.group(1)
        or record.get("stage") != grouped.group(3)
    ):
        raise PingstoreError("grouped stage metadata differs from its identity")
    return record


def data_aliases(root, experiment):
    path = safe_file(root, f"{experiment}/data/.legacy-runs.json")
    return load_json(path) if path.exists() else {}


def run_reference(identity):
    """Readable experiment/run/stage reference; legacy IDs remain supported."""
    identity = run_id(identity)
    if GROUP_ID_RE.fullmatch(identity):
        owner, rest = identity.split("-run", 1)
        number, stage = rest.split("-", 1)
        return f"{owner}/run{number}/{stage}"
    return identity


def check_legacy_destination(root, experiment):
    """Allow historical writes only in detached stores, never in working experiments."""
    if not EXPERIMENT_RE.fullmatch(experiment):
        raise PingstoreError("invalid experiment identifier")
    folder = safe_file(root, experiment)
    data = folder / "data"
    if any(
        path.exists() for path in (folder / "code", data / "live", data / "archive")
    ):
        raise PingstoreError(
            f"{experiment} accepts only data/live and named archives. "
            "Use pingstore.live.live_stage or recover legacy data in a separate store."
        )


def ensure_group(root, identity):
    """Keep a durable group record even when all of its stages are deleted."""
    match = GROUP_ID_RE.fullmatch(identity)
    if not match:
        return
    check_legacy_destination(root, match.group(1))
    directory = run_root(root, identity).parent
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    expected = f"{match.group(1)}/run{match.group(2)}"
    if path.exists():
        record = load_json(path)
        if record.get("id") != expected or record.get("experiment") != match.group(1):
            raise PingstoreError("group identity differs from run.json")
    else:
        write_json_atomic(
            path, dict(id=expected, experiment=match.group(1), created_at=utc_now())
        )


def claim_stage(root, identity):
    match = GROUP_ID_RE.fullmatch(identity)
    if not match:
        return
    check_legacy_destination(root, match.group(1))
    ledger_path = Path(root) / ".allocations.json"
    ledger = load_json(ledger_path) if ledger_path.exists() else {}
    allocation = ledger.setdefault(match.group(1), {"last_run": 0, "stages": []})
    allocation["last_run"] = max(allocation["last_run"], int(match.group(2)))
    allocation["stages"] = sorted(set(allocation["stages"]) | {identity})
    write_json_atomic(ledger_path, ledger)
    ensure_group(root, identity)
    path = safe_file(run_root(root, identity).parent, "run.json")
    record = load_json(path)
    record["allocated_stages"] = sorted(
        set(record.get("allocated_stages", [])) | {identity}
    )
    write_json_atomic(path, record)


def allocate_group(root, experiment):
    """Allocate monotonically; a small ledger survives experiment data deletion."""
    check_legacy_destination(root, experiment)
    data = safe_file(root, f"{experiment}/data")
    data.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(p.name[3:]) for p in data.iterdir() if re.fullmatch(r"run[0-9]{3,}", p.name)
    ]
    ledger_path = Path(root) / ".allocations.json"
    ledger = load_json(ledger_path) if ledger_path.exists() else {}
    allocation = ledger.setdefault(experiment, {"last_run": 0, "stages": []})
    index_path = Path(root) / "index.json"
    index = load_json(index_path) if index_path.exists() else {}
    archived = [
        int(match.group(2))
        for identity in index
        if (match := GROUP_ID_RE.fullmatch(identity)) and match.group(1) == experiment
    ]
    number = max([allocation["last_run"], *numbers, *archived]) + 1
    allocation["last_run"] = number
    write_json_atomic(ledger_path, ledger)
    identity = f"{experiment}-run{number:03d}-compute"
    ensure_group(root, identity)
    return f"run{number:03d}"


validate_operational_run_directory = validate_run_directory


@contextlib.contextmanager
def operation_lock(root, *, exclusive=True):
    """Reentrant local writer lock; never used for ordinary reads or remote fencing."""
    root = Path(root).absolute()
    held = getattr(_LOCKS, "held", None)
    if held is None:
        held = _LOCKS.held = set()
    if root in held:
        yield
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".write.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        held.add(root)
        try:
            yield
        finally:
            held.remove(root)
            fcntl.flock(handle, fcntl.LOCK_UN)


def inventory(directory):
    """File names and sizes only; never hash scientific payloads."""
    directory = Path(directory)
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise PingstoreError(f"unsupported run entry: {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path.stat().st_size
    return files


@dataclass
class SourceRun:
    directory: Path
    record: dict
    _details: dict | None = field(default=None, repr=False)

    @property
    def run_id(self):
        return self.record["id"]

    @property
    def details(self):
        """Experiment-owned configuration, input roles and scientific provenance."""
        if self._details is None:
            path = safe_file(self.directory, "details.json")
            self._details = load_json(path) if path.exists() else {}
        return self._details

    @property
    def export(self):
        return self.directory / "export"

    @property
    def outputs(self):
        return self.export

    @property
    def presentation(self):
        return self.export

    @property
    def reference(self):
        return {"run_id": self.run_id}

    def file(self, *parts):
        from .artifacts import canonical_export_file

        return safe_file(
            self.export,
            canonical_export_file(self.export, *parts).relative_to(self.export),
        )

    def unit(self, *parts):
        from .artifacts import canonical_export_unit

        return safe_file(
            self.export,
            canonical_export_unit(self.export, *parts).relative_to(self.export),
        )

    def restore_bundle(self, prefix, destination):
        from .artifacts import restore_native

        mapping = self.details.get("scientific_artifacts", {}).get("native_paths")
        if mapping:
            return restore_native(self.export, mapping, prefix, destination)
        source = safe_file(self.export, prefix)
        inventory(source)
        shutil.copytree(source, destination)
        return Path(destination)

    def check_unchanged(self):
        """Check metadata only. Payloads are immutable by contract, not rehashed."""
        if validate_run_directory(self.directory) != self.record:
            raise PingstoreError(f"run metadata changed: {self.run_id}")


class Store:
    def __init__(self, root=Path("experiments")):
        self.root = Path(root).absolute()

    def _assert_unused(self, identity):
        if GROUP_ID_RE.fullmatch(identity):
            path = run_root(self.root, identity)
            group_record = path.parent / "run.json"
            allocated = (
                load_json(group_record).get("allocated_stages", [])
                if group_record.exists()
                else []
            )
            ledger_path = self.root / ".allocations.json"
            if ledger_path.exists():
                ledger = load_json(ledger_path)
                allocated += ledger.get(
                    GROUP_ID_RE.fullmatch(identity).group(1), {}
                ).get("stages", [])
            if (
                identity in allocated
                or path.exists()
                or path.with_name(f".{identity}.tmp").exists()
            ):
                raise FileExistsError(identity)
            return
        # IDs are global even when callers supply an ID without an expXXX prefix.
        for name in (identity, f".{identity}.tmp"):
            if any(self.root.glob(f"exp[0-9][0-9][0-9]/data/{name}")):
                raise FileExistsError(identity)

    def get(self, identity):
        directory = run_root(self.root, identity)
        record = validate_run_directory(directory)
        if directory != run_root(
            self.root, record["id"], experiment=record["experiment"]
        ):
            raise PingstoreError("run directory and experiment differ")
        return SourceRun(directory, record)

    def list(self, *, experiment=None, stage=None):
        paths = list(run_directories(self.root))
        records = [validate_run_directory(path) for path in paths]
        if len({r["id"] for r in records}) != len(records):
            raise PingstoreError("duplicate run ID across experiments")
        records = [self.get(record["id"]).record for record in records]
        return [
            r
            for r in records
            if (experiment is None or r["experiment"] == experiment)
            and (stage is None or r.get("stage") == stage)
        ]

    def latest(self, experiment, stage="present"):
        records = self.list(experiment=experiment, stage=stage)
        return (
            max(
                records,
                key=lambda r: (
                    datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")),
                    r["id"],
                ),
            )
            if records
            else None
        )

    def dependants(self, identities):
        def resolve(identity):
            identity = run_id(identity)
            experiment = identity.split("-", 1)[0]
            if EXPERIMENT_RE.fullmatch(experiment):
                return data_aliases(self.root, experiment).get(identity, identity)
            return identity

        selected = {resolve(i) for i in identities}
        result = {}
        for record in self.list():
            shared = {resolve(dep) for dep in record["depends_on"]} & selected
            if record["id"] not in selected and shared:
                result[record["id"]] = sorted(shared)
        return result

    def insert(self, source, *, record=None):
        source = Path(source).absolute()
        record = validate_run(record or load_json(source / "run.json"))
        identity = record["id"]
        with operation_lock(self.root):
            check_legacy_destination(self.root, record["experiment"])
            self._assert_unused(identity)
            destination = run_root(self.root, identity, experiment=record["experiment"])
            if destination.exists():
                raise FileExistsError(destination)
            if (
                source == destination
                or source.is_relative_to(destination)
                or destination.is_relative_to(source)
            ):
                raise PingstoreError("source must be outside the destination")
            inventory(source)
            temporary = destination.with_name(f".{identity}.tmp")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, temporary)
            write_json_atomic(temporary / "run.json", record)
            return self._commit(temporary, record)

    def _read_index(self):
        path = self.root / "index.json"
        return load_json(path) if path.exists() else {}

    def reindex(self):
        """Explicitly rebuild disposable statistics using file names and sizes only."""
        with operation_lock(self.root):
            index = {}
            for record in self.list():
                files = inventory(run_root(self.root, record["id"]))
                index[record["id"]] = {
                    "bytes": sum(files.values()),
                    "file_count": len(files),
                }
            write_json_atomic(self.root / "index.json", index)
            return index

    def _commit(self, temporary, record):
        validate_run(record)
        check_legacy_destination(self.root, record["experiment"])
        destination = run_root(self.root, record["id"], experiment=record["experiment"])
        if destination.exists():
            raise FileExistsError(destination)
        if any(self.root.glob(f"exp[0-9][0-9][0-9]/data/{record['id']}")):
            raise FileExistsError(record["id"])
        claim_stage(self.root, record["id"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(temporary / "run.json", record)
        files = inventory(temporary)
        index = self._read_index()
        index[record["id"]] = {"bytes": sum(files.values()), "file_count": len(files)}
        write_json_atomic(self.root / "index.json", index)
        os.rename(temporary, destination)
        legacy = record.get("metadata", {}).get("legacy_id")
        if legacy and GROUP_ID_RE.fullmatch(record["id"]):
            aliases = data_aliases(self.root, record["experiment"])
            aliases[run_id(legacy)] = record["id"]
            write_json_atomic(destination.parent.parent / ".legacy-runs.json", aliases)
        return self.get(record["id"])

    @contextlib.contextmanager
    def create(
        self,
        experiment,
        *,
        identity=None,
        stage=None,
        description="",
        depends_on=(),
        metadata=None,
    ):
        if identity is None and stage is not None:
            with operation_lock(self.root):
                identity = (
                    f"{experiment}-{allocate_group(self.root, experiment)}-{stage}"
                )
        identity = run_id(identity or f"{experiment}-{secrets.token_hex(12)}")
        record = validate_run(
            dict(
                id=identity,
                experiment=experiment,
                created_at=utc_now(),
                description=description,
                depends_on=[run_id(dep) for dep in depends_on],
                metadata=metadata or {},
                **({"stage": stage} if stage is not None else {}),
            )
        )
        with operation_lock(self.root):
            check_legacy_destination(self.root, record["experiment"])
            self._assert_unused(identity)
            claim_stage(self.root, identity)
            destination = run_root(self.root, identity, experiment=record["experiment"])
            if destination.exists():
                raise FileExistsError(destination)
            temporary = destination.with_name(f".{identity}.tmp")
            temporary.mkdir(parents=True)
        run = SourceRun(temporary, record)
        yield run
        with operation_lock(self.root):
            record["created_at"] = utc_now()
            self._commit(temporary, record)
            run.directory = destination

    def delete(self, identities, *, allow_dependants=False):
        identities = list(dict.fromkeys(self.get(i).run_id for i in identities))
        with operation_lock(self.root):
            for identity in identities:
                self.get(identity)
            dependants = self.dependants(identities)
            if dependants and not allow_dependants:
                raise PingstoreError(
                    f"dependent runs: {dependants}; pass allow_dependants=True to proceed"
                )
            index = self._read_index()
            for identity in identities:
                directory = run_root(self.root, identity)
                shutil.rmtree(directory)
                if GROUP_ID_RE.fullmatch(identity) and {
                    p.name for p in directory.parent.iterdir()
                } == {"run.json"}:
                    (directory.parent / "run.json").unlink()
                    directory.parent.rmdir()
                index.pop(identity, None)
            write_json_atomic(self.root / "index.json", index)
        return identities

    def backup(self, destination, identities=None):
        from .remote import Remote

        return Remote(destination).backup(self, identities)

    def restore(self, destination, identities):
        from .remote import Remote

        return Remote(destination).restore(self, identities)


def source_run(
    root, identity, *, stage=None, experiment=None, reference=None, phase=None
):
    source = Store(root).get(identity)
    if stage is not None and source.record.get("stage") != stage:
        raise PingstoreError(f"{identity} is not a {stage} run")
    if experiment is not None and source.record["experiment"] != experiment:
        raise PingstoreError(f"{identity} does not belong to {experiment}")
    if reference is not None and (
        set(reference) != {"run_id"}
        or Store(root).get(reference["run_id"]).run_id != source.run_id
    ):
        raise PingstoreError(
            f"input identity differs: {identity}; use a plain run ID reference"
        )
    if phase is not None and source.record.get("metadata", {}).get("phase") != phase:
        raise PingstoreError(f"{identity} is not phase {phase}")
    return source


def execution_origin(host=None):
    return (
        "hpc"
        if os.environ.get("SLURM_JOB_ID")
        else "modal"
        if os.environ.get("MODAL_TASK_ID")
        else "local"
    )


def initialize_layout(directory, experiment=None):
    (Path(directory) / "export").mkdir(parents=True, exist_ok=True)
    (Path(directory) / "README.md").touch(exist_ok=True)


def reserve_stage(root, experiment, stage, *, origin=None, phase=None, group=None):
    if not EXPERIMENT_RE.fullmatch(experiment) or not PHASE_RE.fullmatch(stage):
        raise PingstoreError("invalid experiment or stage label")
    if phase is not None and not PHASE_RE.fullmatch(phase):
        raise PingstoreError("invalid phase label")
    with operation_lock(root):
        if group is None:
            group = allocate_group(root, experiment)
        elif (
            not re.fullmatch(r"run[0-9]{3,}", group)
            or not safe_file(root, f"{experiment}/data/{group}/run.json").is_file()
        ):
            raise PingstoreError("group must name an already allocated runXXX")
        identity = f"{experiment}-{group}-{stage}" + (
            f"-phase-{phase}" if phase else ""
        )
        Store(root)._assert_unused(identity)
        claim_stage(root, identity)
        directory = run_root(root, identity).with_name(f".{identity}.tmp")
        directory.mkdir(parents=True)
        initialize_layout(directory)
        write_json_atomic(
            directory / ".reservation.json",
            dict(
                run_id=identity,
                experiment=experiment,
                stage=stage,
                origin=origin or execution_origin(),
                reserved_at=utc_now(),
                **({"phase": phase} if phase else {}),
            ),
        )
    return identity


def stage_reservation(directory):
    value = load_json(safe_file(directory, ".reservation.json"))
    run_id(value["run_id"])
    return value


def capture_code(repo, directory=None):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, timeout=30
        ).strip()

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "code_dirty": bool(
            git(
                "status",
                "--porcelain",
                "--",
                "experiments",
                "libraries",
                "pyproject.toml",
                "uv.lock",
            )
        ),
    }


@dataclass
class StageRun:
    directory: Path
    details: dict

    @property
    def run_id(self):
        return self.details["run_id"]

    @property
    def export(self):
        return self.directory / "export"

    @property
    def scratch(self):
        path = self.directory / ".scratch"
        path.mkdir(parents=True, exist_ok=True)
        return path


def complete_stage(directory, details):
    """Complete an experiment-owned execution without interpreting scientific files."""
    directory = Path(directory)
    store = Store(
        directory.parents[3]
        if GROUP_ID_RE.fullmatch(details["run_id"])
        else directory.parents[2]
    )
    execution = (
        details.get("scientific_execution")
        or details.get("completed_hpc_import", {}).get("source_execution")
        or details["execution"]
    )
    metadata = {"origin": details.get("origin", "local")}
    if "phase" in details:
        metadata["phase"] = details["phase"]
    if execution.get("elapsed_seconds") is not None:
        metadata["duration_seconds"] = execution["elapsed_seconds"]
    elif execution.get("started_at") and execution.get("completed_at"):
        metadata["duration_seconds"] = (
            datetime.fromisoformat(execution["completed_at"].replace("Z", "+00:00"))
            - datetime.fromisoformat(execution["started_at"].replace("Z", "+00:00"))
        ).total_seconds()
    record = dict(
        id=details["run_id"],
        experiment=details["experiment"],
        stage=details["stage"],
        created_at=details["execution"]["completed_at"],
        description=details["execution"].get("operation", ""),
        depends_on=list(
            dict.fromkeys(pin["run_id"] for pin in details.get("inputs", {}).values())
        ),
        metadata=metadata,
    )
    write_json_atomic(directory / "details.json", details)
    scratch = directory / ".scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    (directory / ".reservation.json").unlink(missing_ok=True)
    with operation_lock(store.root):
        return store._commit(directory, record)


@contextlib.contextmanager
def stage_run(
    repo,
    experiment,
    stage,
    *,
    inputs=None,
    run_id=None,
    configuration=None,
    operation="execute",
    phase=None,
):
    store = Store(Path(repo) / "experiments")
    check_legacy_destination(store.root, experiment)
    inputs = inputs or {}
    if run_id is None:
        with operation_lock(store.root):
            group = None
            if stage == "analyse":
                primary = next(
                    (
                        source
                        for source in inputs.values()
                        if source.record["experiment"] == experiment
                        and source.record.get("stage") == "compute"
                    ),
                    None,
                )
                match = GROUP_ID_RE.fullmatch(primary.run_id) if primary else None
                if match:
                    candidate = f"{experiment}-run{match.group(2)}-{stage}" + (
                        f"-phase-{phase}" if phase else ""
                    )
                    target = run_root(store.root, candidate)
                    allocated = load_json(target.parent / "run.json").get(
                        "allocated_stages", []
                    )
                    if (
                        candidate not in allocated
                        and not target.exists()
                        and not target.with_name(f".{candidate}.tmp").exists()
                    ):
                        group = f"run{match.group(2)}"
            identity = reserve_stage(
                store.root, experiment, stage, phase=phase, group=group
            )
    else:
        identity = run_id
        if isinstance(identity, str) and REFERENCE_RE.fullmatch(identity):
            identity = identity.replace("/", "-")
    directory = run_root(store.root, identity).with_name(f".{identity}.tmp")
    reservation = stage_reservation(directory)
    if any(
        reservation.get(k) != v
        for k, v in {
            "run_id": identity,
            "experiment": experiment,
            "stage": stage,
            "phase": phase,
        }.items()
    ):
        raise PingstoreError("reservation does not match execution")
    if (directory / "details.json").exists():
        raise PingstoreError(
            "interrupted execution; use a new run or explicit recovery"
        )
    descriptor = os.open(
        directory / ".writer.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
    )
    os.close(descriptor)
    started = time.perf_counter()
    details = dict(
        run_id=identity,
        experiment=experiment,
        stage=stage,
        origin=reservation["origin"],
        inputs={role: source.reference for role, source in inputs.items()},
        execution=dict(
            operation=operation, started_at=utc_now(), configuration=configuration or {}
        ),
        provenance=capture_code(repo),
    )
    if phase:
        details.update(scope="phase", phase=phase)
    write_json_atomic(directory / "details.json", details)
    run = StageRun(directory, details)
    yield run
    for source in inputs.values():
        source.check_unchanged()
    details["execution"].update(completed_at=utc_now())
    details["execution"].setdefault("elapsed_seconds", time.perf_counter() - started)
    (directory / ".writer.lock").unlink()
    completed = complete_stage(directory, details)
    run.directory = completed.directory
    print(identity)


def file_sha256(path):
    """Explicit scientific file check; ordinary storage operations never call this."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_runs(source):
    """Legacy presentation-only metadata contract, without ancestry validation."""
    store = Store(source)
    return [
        dict(
            id=r["id"],
            experiment=r["experiment"],
            label=r["id"],
            created_at=r["created_at"],
            presentation=(run_root(store.root, r["id"]) / "export")
            .relative_to(store.root)
            .as_posix(),
        )
        for r in store.list(stage="present")
        if (run_root(store.root, r["id"]) / "export").is_dir()
    ]
