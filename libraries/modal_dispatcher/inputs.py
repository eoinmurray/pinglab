"""Explicit immutable run transfers for Modal jobs."""

import json
import re
import shutil
from pathlib import Path

from experiments.recordings import read_recording, selected_input
from libraries.atomic import replacement


def run_id(value):
    if not re.fullmatch(r"exp[0-9]{3}-[a-zA-Z0-9_-]+", value):
        raise ValueError("Invalid input identity")
    return value


def input_path(reference):
    return f"inputs-v2/{run_id(reference['run_id'])}"


def prepare_inputs(root, identities, *, include_ancestry=True):
    sources, active = {}, set()

    def visit(identity):
        if identity in active:
            raise ValueError("cycle in Modal source ancestry")
        if identity in sources:
            return sources[identity]
        active.add(identity)
        source = selected_input(root, identity)
        for upstream in source.record["depends_on"] if include_ancestry else ():
            visit(upstream)
        active.remove(identity)
        sources[source.run_id] = source
        return source

    return {
        role: visit(identity).reference for role, identity in identities.items()
    }, sources


def upload_inputs(volume, sources):
    for source in sources.values():
        path = input_path(source.reference)
        try:
            record = json.loads(b"".join(volume.read_file(f"{path}/run.json")))
        except FileNotFoundError:
            record = None
        if record is not None:
            if record != source.record:
                raise ValueError("cached Modal input metadata differs")
        else:
            with volume.batch_upload() as batch:
                # The completion record goes last so interrupted uploads aren't reused.
                for file in sorted(source.directory.rglob("*")):
                    if file.is_file() and file != source.directory / "run.json":
                        batch.put_file(
                            file,
                            "/"
                            + path
                            + "/"
                            + file.relative_to(source.directory).as_posix(),
                        )
            with volume.batch_upload() as batch:
                batch.put_file(source.directory / "run.json", "/" + path + "/run.json")
        source.check_unchanged()


def restore_inputs(root, volume_root, references):
    root, volume_root = Path(root), Path(volume_root)
    for reference in references:
        identity = run_id(reference["run_id"])
        path = reference["path"]
        if not re.fullmatch(
            r"(?:archive/)?exp[0-9]{3}/data/(live|archive/[a-z0-9][a-z0-9_-]*)/(compute|analyse|figures)",
            path,
        ):
            raise ValueError("Unsafe transfer destination")
        destination = root / path
        if destination.exists():
            raise FileExistsError(destination)
        with replacement(destination) as staging:
            shutil.copytree(
                volume_root / input_path(reference), staging, dirs_exist_ok=True
            )
            result = read_recording(staging)
            if result.run_id != identity:
                raise ValueError("Transferred input identity mismatch")
