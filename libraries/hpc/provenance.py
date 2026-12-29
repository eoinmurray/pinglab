"""Run identity, file integrity and publication for local, Slurm and Modal jobs."""

import ctypes
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

EXP022_RUN_SCHEMA = "exp022.run/v1"
_LOCKS = threading.local()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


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


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_file(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Outside recording: {relative}")
    return path


def load_json(path):
    try:
        value = json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(f"missing or invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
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


@contextmanager
def operation_lock(root, *, exclusive=True):
    """Serialise writers, including collection of remote results."""
    root = Path(root).resolve()
    held = getattr(_LOCKS, "held", None)
    if held is None:
        held = _LOCKS.held = set()
    if root in held:
        yield
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".write.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        held.add(root)
        try:
            yield
        finally:
            held.remove(root)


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
        raise OSError("atomic directory exchange unavailable")
    if status:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


@contextmanager
def replacement(target):
    """Build beside target, then swap only on normal exit. Never truncate target."""
    with operation_lock(target.parent):
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise ValueError(f"Unsafe target {target}")
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp) / "new"
            path.mkdir()
            yield path
            if not any(path.iterdir()):
                raise ValueError(f"Empty replacement for {target}")
            _publish(path, target)


def manifest_hash(payload):
    """Hash the JSON content independently of object ordering and indentation."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def bank_details(directory, record):
    """Expose the single-file stage through the same interface as older recordings."""
    dependencies = record.get("depends_on")
    stage = record.get("stage")
    if (
        not record.get("id")
        or record.get("experiment") != "exp022"
        or stage not in ("compute", "analyse")
        or not isinstance(dependencies, list)
        or len(dependencies) != (1 if stage == "analyse" else 0)
        or any(not isinstance(item, str) or not item for item in dependencies)
        or {"inputs", "run_id", "unit_paths"}.intersection(record)
        or (directory / "details.json").exists()
    ):
        raise ValueError(f"Inconsistent exp022 metadata in {directory}")
    if "metadata_sha256" in record:
        content = {k: v for k, v in record.items() if k != "metadata_sha256"}
        if record["metadata_sha256"] != manifest_hash(content):
            raise ValueError(f"Changed exp022 {stage} metadata checksum")
    else:
        # Earlier merged records kept the stage checksums beside the directories.
        fingerprints = directory.parent / "fingerprints.json"
        if not fingerprints.is_file() or load_json(fingerprints).get(
            stage
        ) != file_sha256(directory / "run.json"):
            raise ValueError(f"Missing or changed exp022 {stage} metadata checksum")
    details = {
        k: v for k, v in record.items() if k not in ("id", "depends_on", "models")
    }
    details["run_id"] = record["id"]
    details["inputs"] = {"compute": {"run_id": dependencies[0]}} if dependencies else {}
    if stage == "compute":
        models = record.get("models")
        if not isinstance(models, dict) or any(
            not isinstance(entry, dict) or not isinstance(entry.get("path"), str)
            for entry in models.values()
        ):
            raise ValueError(f"Invalid exp022 model index in {directory}")
        details["unit_paths"] = {name: entry["path"] for name, entry in models.items()}
    return details


def experiment_dir(root, experiment):
    """Resolve the experiment ID independently of its catalogue section."""
    root = Path(root)
    archived = root / "archive" / experiment
    if archived.is_dir():
        return archived
    return root / experiment


def _locate(root, key):
    """Find a live stage, a named archive, a figure preview or an exact run ID."""
    direct = re.fullmatch(
        r"(exp[0-9]{3})/(live|archive/[a-z0-9][a-z0-9_-]*)/(compute|analyse|figures)",
        key,
    )
    if direct:
        owner, slot, kind = direct.groups()
        folder = safe_file(root, experiment_dir(root, owner) / "data" / slot / kind)
        return folder, "present" if kind == "figures" else kind
    if (
        Path(key).is_absolute()
        and Path(key).parent == root.parent / ".build" / "figures"
        and re.fullmatch("exp[0-9]{3}", Path(key).name)
    ):
        return Path(key), None
    if re.fullmatch(r"exp[0-9]{3}-[a-zA-Z0-9_-]+", key):
        data = experiment_dir(root, key[:6]) / "data"
        name = key.rsplit("-", 1)[1]
        if name == "present":
            name = "figures"
        if name not in ("compute", "analyse", "figures"):
            raise ValueError(f"Unknown input {key}")
        for folder in [
            data / "live" / name,
            *sorted((data / "archive").glob(f"*/{name}")),
        ]:
            manifest = folder / "run.json"
            if manifest.is_file() and load_json(manifest)["id"] == key:
                return folder, None
        raise ValueError(f"Missing input {key}")
    raise ValueError(f"Invalid source {key}")


@dataclass
class Stage:
    """A selected stage and its metadata at the time of selection."""

    directory: Path
    record: dict
    details: dict

    @property
    def run_id(self):
        return self.record["id"]

    @property
    def export(self):
        return self.directory

    @property
    def reference(self):
        return {"run_id": self.run_id}

    def file(self, *parts):
        return safe_file(self.export, Path(*parts))

    @classmethod
    def read(cls, directory):
        directory = Path(directory)
        record = load_json(directory / "run.json")
        details = (
            bank_details(directory, record)
            if record.get("schema") == EXP022_RUN_SCHEMA
            else load_json(directory / "details.json")
        )
        if (
            details.get("schema", "").endswith(("/v2", "/v3"))
            and ".run/" in details["schema"]
        ):
            raise ValueError("Unsupported schema: migrate old records")
        if (
            not record.get("id")
            or details.get("run_id") != record["id"]
            or record.get("stage") != details.get("stage")
            or record.get("experiment") != details.get("experiment")
        ):
            raise ValueError(f"Inconsistent input {directory}")
        return cls(directory, record, details)

    @classmethod
    def select(cls, root, identity, *, stage=None, experiment=None, reference=None):
        """Check the selected stage against the requested owner and dependency pin."""
        key = str(identity)
        folder, expected_stage = _locate(Path(root).resolve(), key)
        if not (folder / "run.json").is_file():
            raise ValueError(f"Missing input {key}")
        source = cls.read(folder)
        if expected_stage and source.record["stage"] != expected_stage:
            raise ValueError("Unexpected stage")
        if (
            (stage and stage != source.record["stage"])
            or (experiment and experiment != source.record["experiment"])
            or (reference is not None and reference != source.reference)
        ):
            raise ValueError(f"Input does not match selection: {key}")
        return source

    def check_unchanged(self):
        if self.record.get("schema") == EXP022_RUN_SCHEMA:
            current = self.read(self.directory)
            if current.record != self.record or current.details != self.details:
                raise ValueError("Selected input was replaced")
        elif (
            load_json(self.directory / "run.json")["id"] != self.run_id
            or load_json(self.directory / "details.json") != self.details
        ):
            raise ValueError("Selected input was replaced")


def describe_trial(
    experiment,
    stage,
    configuration,
    sources,
    *,
    operation="execute",
    identity=None,
):
    """Describe the exact recipe and upstream measurements used by a script."""
    revision = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None
    )
    return dict(
        run_id=identity or f"{experiment}-{uuid4().hex}-{stage}",
        experiment=experiment,
        stage=stage,
        inputs={k: v.reference for k, v in sources.items()},
        execution=dict(
            configuration=configuration,
            operation=operation,
            started_at=utc_now(),
        ),
        provenance=dict(git_commit=revision),
    )


def trial_summary(details):
    return dict(
        id=details["run_id"],
        experiment=details["experiment"],
        stage=details["stage"],
        depends_on=[pin["run_id"] for pin in details["inputs"].values()],
    )


def metadata_hashes(folder):
    """Demolab fingerprints refer to stage metadata, not payload integrity."""
    return {
        stage: file_sha256(folder / stage / "run.json")
        for stage in ("compute", "analyse")
        if (folder / stage / "run.json").is_file()
    }


ROLE_ALIASES = {
    "snapshot.npz": "recording.npz",
    "recordings.npz": "recording.npz",
}


def canonical_role_name(name: str) -> str:
    """Return the standard scientific role filename, preserving extensions."""
    if name in ROLE_ALIASES:
        return ROLE_ALIASES[name]
    if name.endswith("--snapshot.npz"):
        return name.removesuffix("--snapshot.npz") + "--recording.npz"
    if name.endswith("-recordings.npz"):
        return name.removesuffix("-recordings.npz") + "-recording.npz"
    return name


def _flattened_path(relative):
    """Keep the bundle directory and fold nested names into its role filename."""
    parts = relative.parts
    if len(parts) <= 2:
        return relative.with_name(canonical_role_name(relative.name))
    directories, filename = parts[:-1], parts[-1]
    bundle = next(
        (index for index, name in enumerate(directories) if name.endswith(".bundle")),
        None,
    )
    if bundle is None:
        return Path("--".join(directories)) / canonical_role_name(filename)
    unit = "--".join(directories[: bundle + 1])
    role = "--".join(parts[bundle + 1 :])
    return Path(unit) / canonical_role_name(role)


def canonical_export_unit(root: Path, *parts: str | Path) -> Path:
    relative = Path(*parts)
    direct = root / relative
    return direct if direct.exists() else root / "--".join(relative.parts)


def canonical_export_file(root: Path, *parts: str | Path) -> Path:
    relative = Path(*parts)
    direct = root / relative
    if direct.exists():
        return direct
    bundled = _flattened_path(relative)
    candidate = root / bundled
    if candidate.exists() or bundled.parent == Path("."):
        return candidate
    return root / f"{bundled.parent.name}--{bundled.name}"


def _restore_native(export, mapping, prefix, destination):
    """Reconstruct original names without modifying retained scientific bytes."""
    prefix = Path(prefix)
    destination = Path(destination)
    selected = {
        source: target
        for source, target in mapping.items()
        if Path(source).is_relative_to(prefix)
    }
    if not selected:
        raise ValueError(f"no retained native artifact: {prefix}")
    destination.mkdir(parents=True, exist_ok=False)
    for source, target in selected.items():
        relative = Path(source).relative_to(prefix)
        if (
            ".." in relative.parts
            or Path(target).is_absolute()
            or ".." in Path(target).parts
        ):
            raise ValueError("invalid native artifact path")
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_file(export, target), output)
    return destination


class SNNLabExport(Stage):
    """Historical runs and task outputs may store a flattened native bundle."""

    def file(self, *parts):
        path = canonical_export_file(self.export, *parts)
        return safe_file(self.export, path.relative_to(self.export))

    def unit(self, *parts):
        path = canonical_export_unit(self.export, *parts)
        return safe_file(self.export, path.relative_to(self.export))

    def restore_bundle(self, prefix, destination):
        mapping = self.details.get("scientific_artifacts", {}).get("native_paths")
        if mapping:
            return _restore_native(self.export, mapping, prefix, destination)
        return Path(shutil.copytree(self.unit(prefix), destination))


def tree_digest(root, *, exclude=(), files=None):
    """Bind relative paths and file content, including native checkpoint bundles."""
    digest = hashlib.sha256()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Missing evidence directory: {root}")
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"Symlink in evidence: {path}")
        if path.is_file() and name not in exclude:
            sha = file_sha256(path)
            if files is not None:
                files[name] = dict(bytes=path.stat().st_size, sha256=sha)
            digest.update(name.encode() + b"\0" + bytes.fromhex(sha))
    return digest.hexdigest()
