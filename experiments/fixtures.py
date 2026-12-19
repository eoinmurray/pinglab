"""Small test datasets. No real execution, imports of scientific code or network access."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from experiments.recordings import (
    describe_trial,
    experiment_dir,
    metadata_hashes,
    read_recording,
    trial_summary,
)
from libraries.atomic import load_json, write_json_atomic


def fixture_dir(root, experiment):
    relative = experiment_dir(Path(__file__).parent, experiment).relative_to(
        Path(__file__).parent
    )
    return Path(root) / relative


def fixture_path(root, identity):
    return fixture_dir(root, identity[:6]) / "data/live" / identity.split("-")[-1]


def payload_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name not in {"details.json", "run.json"}:
            digest.update(path.read_bytes())
    return digest.hexdigest()


def read_details(directory):
    return load_json(directory / "details.json")


def write_fixture_json(path, value):
    if (
        path.name in {"details.json", "run.json"}
        and isinstance(value, dict)
        and "run_id" in value
    ):
        write_json_atomic(path.with_name("run.json"), trial_summary(value))
        path = path.with_name("details.json")
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@contextmanager
def fixture_stage(
    repo, experiment, stage, *, inputs=None, configuration=None, operation="execute"
):
    folder = fixture_dir(repo / "experiments", experiment) / "data/live" / stage
    folder.mkdir(parents=True)
    details = describe_trial(
        experiment, stage, configuration or {}, inputs or {}, operation=operation
    )
    scratch = folder / ".scratch"
    scratch.mkdir()
    write_json_atomic(folder / "details.json", details)
    (folder / ".writer.lock").touch()
    try:
        yield SimpleNamespace(
            directory=folder,
            export=folder,
            scratch=scratch,
            run_id=details["run_id"],
            details=details,
        )
    finally:
        (folder / ".writer.lock").unlink()
    write_fixture_json(folder / "details.json", details)
    write_json_atomic(
        folder.parent / "fingerprints.json", metadata_hashes(folder.parent)
    )


def plot_result(path):
    return read_recording(Path(path))
