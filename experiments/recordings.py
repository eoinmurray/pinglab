"""Read scientific recordings, including older flattened SNNLab bundles."""

import hashlib
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from libraries.atomic import load_json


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


def canonical_export_relative(relative: Path, *, export_root: str = "export") -> Path:
    """Map a scientific file to a root file or candidate unit/role path."""
    parts = relative.parts
    prefix = Path(export_root).parts
    if (
        prefix
        and prefix[0] == "export"
        and tuple(parts[: len(prefix) - 1]) == prefix[1:]
    ):
        parts = parts[len(prefix) - 1 :]
    if len(parts) <= 1:
        return Path(canonical_role_name(parts[0]))
    if len(parts) == 2:
        return Path(parts[0]) / canonical_role_name(parts[1])
    directories, filename = list(parts[:-1]), parts[-1]
    bundle = next(
        (index for index, name in enumerate(directories) if name.endswith(".bundle")),
        None,
    )
    if bundle is None:
        return Path("--".join(directories)) / canonical_role_name(filename)
    unit = "--".join(directories[: bundle + 1])
    remainder = directories[bundle + 1 :]
    role = "--".join([*remainder, filename]) if remainder else filename
    role = canonical_role_name(role)
    return Path(unit) / role


def canonical_export_unit(root: Path, *parts: str | Path) -> Path:
    values = []
    for part in parts:
        values.extend(Path(part).parts)
    direct = root.joinpath(*values)
    return direct if direct.exists() else root / "--".join(values)


def canonical_export_file(root: Path, *parts: str | Path) -> Path:
    relative = Path()
    for part in parts:
        relative /= Path(part)
    direct = root / relative
    if direct.exists():
        return direct
    bundled = canonical_export_relative(relative)
    candidate = root / bundled
    if candidate.exists() or bundled.parent == Path("."):
        return candidate
    return root / f"{bundled.parent.name}--{bundled.name}"


def restore_native(export, mapping, prefix, destination):
    """Reconstruct original names without modifying retained scientific bytes."""
    prefix = Path(prefix)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    selected = {
        source: target
        for source, target in mapping.items()
        if Path(source).is_relative_to(prefix)
    }
    if not selected:
        raise ValueError(f"no retained native artifact: {prefix}")
    import shutil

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


@dataclass
class Recording:
    directory: Path
    record: dict
    details: dict
    bank_root: Path | None = None

    @property
    def run_id(self):
        return self.record["id"]

    @property
    def export(self):
        return self.directory

    @property
    def reference(self):
        return {"run_id": self.run_id}

    @property
    def group_names(self):
        paths = self.details.get("unit_paths", {})
        names = sorted({path.partition("/")[0] for path in paths.values()})
        if any(not re.fullmatch(r"tr[0-9]{2}", name) for name in names):
            raise ValueError("Invalid training folder")
        return names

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
        return self._indexed_path(parts) or safe_file(
            self.export, canonical_export_file(self.export, *parts)
        )

    def unit(self, *parts):
        return self._indexed_path(parts) or safe_file(
            self.export, canonical_export_unit(self.export, *parts)
        )

    def restore_bundle(self, prefix, destination):
        mapping = self.details.get("scientific_artifacts", {}).get("native_paths")
        if mapping:
            return restore_native(self.export, mapping, prefix, destination)
        source = self._indexed_path((prefix,)) or safe_file(self.export, prefix)
        if (
            source.name == "best.checkpoint"
            and (source.parent / "selected-checkpoint.json").is_file()
        ):
            from libraries.rerun_evidence import selected_checkpoint

            source = selected_checkpoint(source.parent)
        if (source / "snapshot-reference.json").is_file():
            from libraries.portable_snapshots import restore_snapshot

            return restore_snapshot(self.bank_root or self.export, source, destination)
        return Path(shutil.copytree(source, destination))

    def check_unchanged(self):
        if (
            load_json(self.directory / "run.json")["id"] != self.run_id
            or load_json(self.directory / "details.json") != self.details
        ):
            raise ValueError("Selected input was replaced")


def read_recording(directory):
    record = load_json(directory / "run.json")
    details = load_json(directory / "details.json")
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
    return Recording(directory, record, details)


def experiment_dir(root, experiment):
    """Resolve the experiment ID independently of its catalogue section."""
    root = Path(root)
    archived = root / "archive" / experiment
    if archived.is_dir():
        return archived
    return root / experiment


def selected_input(
    root, identity, *, stage=None, experiment=None, reference=None, phase=None
):
    """Resolve a live path, named archive or exact provenance ID in retained data."""
    root = Path(root).resolve()
    key = str(identity)
    direct = re.fullmatch(
        r"(exp[0-9]{3})/(live|archive/[a-z0-9][a-z0-9_-]*)/(compute|analyse|figures)",
        key,
    )
    if direct:
        owner, slot, kind = direct.groups()
        folder = safe_file(root, experiment_dir(root, owner) / "data" / slot / kind)
    elif (
        Path(key).is_absolute()
        and Path(key).parent == root.parent / ".build" / "figures"
        and re.fullmatch("exp[0-9]{3}", Path(key).name)
    ):
        folder = Path(key)
    elif re.fullmatch(r"exp[0-9]{3}-[a-zA-Z0-9_-]+", key):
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
            if (folder / "run.json").is_file() and load_json(folder / "run.json")[
                "id"
            ] == key:
                break
        else:
            raise ValueError(f"Missing input {key}")
    else:
        raise ValueError(f"Invalid source {key}")
    if not (folder / "run.json").is_file():
        raise ValueError(f"Missing input {key}")
    source = read_recording(folder)
    if direct and source.record["stage"] != ("present" if kind == "figures" else kind):
        raise ValueError("Unexpected stage")
    if (
        (stage and stage != source.record["stage"])
        or (experiment and experiment != source.record["experiment"])
        or (phase and phase != source.details.get("phase"))
        or (reference is not None and reference != source.reference)
    ):
        raise ValueError(f"Input does not match selection: {key}")
    return source


def describe_trial(
    experiment,
    stage,
    configuration,
    sources,
    *,
    operation="execute",
    phase=None,
    identity=None,
):
    """Describe the exact recipe and upstream measurements used by a script."""
    import subprocess
    from datetime import datetime, timezone
    from uuid import uuid4

    revision = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None
    )
    details = dict(
        run_id=identity or f"{experiment}-{uuid4().hex}-{stage}",
        experiment=experiment,
        stage=stage,
        inputs={k: v.reference for k, v in sources.items()},
        execution=dict(
            configuration=configuration,
            operation=operation,
            started_at=datetime.now(timezone.utc).isoformat(),
        ),
        provenance=dict(git_commit=revision),
    )
    if phase:
        details.update(scope="phase", phase=phase)
    return details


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
