"""Explicit, resumable in-place migration from flat stages to numbered runs.

Scientific payloads are moved byte-for-byte. The journal preserves original
metadata and hashes; aliases keep scientific references in archived files valid.
"""

import re
from copy import deepcopy
from pathlib import Path

from .core import (
    EXPERIMENT_RE,
    GROUP_ID_RE,
    PHASE_RE,
    PingstoreError,
    Store,
    check_legacy_destination,
    claim_stage,
    data_aliases,
    file_sha256,
    inventory,
    load_json,
    operation_lock,
    run_root,
    safe_file,
    validate_run_directory,
    write_json_atomic,
)


def _legacy_records(data, experiment):
    records = []
    for path in sorted(data.iterdir()):
        if (
            path.name in {"live", "archive"}
            or path.name.startswith(".")
            or re.fullmatch(r"run[0-9]{3,}", path.name)
            or not path.is_dir()
        ):
            continue
        record = validate_run_directory(path)
        if record["experiment"] != experiment:
            raise PingstoreError("misfiled experiment record")
        records.append(record)
    records.sort(key=lambda r: (r["created_at"], r["id"]))
    return records


def _plan_migration(root, data, experiment):
    records = _legacy_records(data, experiment)
    used = {
        p.name: {s.name for s in p.iterdir()}
        for p in data.iterdir()
        if re.fullmatch(r"run[0-9]{3,}", p.name)
    }
    number = max((int(name[3:]) for name in used), default=0)
    aliases = data_aliases(root, experiment)
    entries = {}
    for record in records:
        identity, stage = record["id"], record.get("stage")
        if not isinstance(stage, str) or not PHASE_RE.fullmatch(stage):
            raise PingstoreError(f"migration requires an explicit stage: {identity}")
        phase = record.get("metadata", {}).get("phase")
        if phase is not None and (
            not isinstance(phase, str) or not PHASE_RE.fullmatch(phase)
        ):
            raise PingstoreError("invalid phase")
        folder = stage + (f"-phase-{phase}" if phase else "")
        group = None
        if stage != "compute":
            for dependency in record["depends_on"]:
                mapped = aliases.get(dependency, dependency)
                match = GROUP_ID_RE.fullmatch(mapped)
                if match and match.group(1) == experiment:
                    candidate = f"run{match.group(2)}"
                    if folder not in used.get(candidate, set()):
                        group = candidate
                    break
        if group is None:
            number += 1
            group = f"run{number:03d}"
            used[group] = set()
        used[group].add(folder)
        aliases[identity] = f"{experiment}-{group}-{folder}"
        source = data / identity
        details_path = source / "details.json"
        entries[identity] = dict(
            record=record,
            details=load_json(details_path) if details_path.exists() else None,
            payloads={
                name: file_sha256(source / name)
                for name in inventory(source)
                if name not in {"run.json", "details.json"}
            },
        )
    return dict(
        experiment=experiment, aliases=aliases, originals=entries, completed=False
    )


def _migrate_details(target, original, identity, aliases, journal):
    if original["details"] is not None:
        details = deepcopy(original["details"])
        details["run_id"] = aliases[identity]
        for pin in details.get("inputs", {}).values():
            pin["run_id"] = aliases.get(pin["run_id"], pin["run_id"])
        if journal["completed"] and load_json(target / "details.json") != details:
            raise PingstoreError(f"completed execution details changed: {identity}")
        if not journal["completed"]:
            write_json_atomic(target / "details.json", details)


def migrate_grouped(root, experiment, *, apply=False):
    root = Path(root).absolute()
    if not EXPERIMENT_RE.fullmatch(experiment):
        raise PingstoreError("invalid experiment identifier")
    data = safe_file(root, f"{experiment}/data")
    if apply:
        check_legacy_destination(root, experiment)
    journal_path = data / ".group-migration.json"
    with operation_lock(root):
        if journal_path.exists():
            journal = load_json(journal_path)
        else:
            journal = _plan_migration(root, data, experiment)
        result = dict(experiment=experiment, mapping=journal["aliases"], applied=False)
        if not apply:
            return result
        if not journal_path.exists():
            write_json_atomic(journal_path, journal)
        aliases = journal["aliases"]
        # Publish aliases first: original references resolve as each stage moves.
        write_json_atomic(data / ".legacy-runs.json", aliases)
        for identity, original in journal["originals"].items():
            source = data / identity
            target = run_root(root, aliases[identity])
            claim_stage(root, aliases[identity])
            if source.exists():
                if target.exists():
                    raise FileExistsError(target)
                source.rename(target)
            if not target.is_dir():
                raise PingstoreError(
                    f"migration source and target both missing: {identity}"
                )
            current_payloads = {
                name: file_sha256(target / name)
                for name in inventory(target)
                if name not in {"run.json", "details.json"}
            }
            if current_payloads != original["payloads"]:
                raise PingstoreError(
                    f"scientific payload changed during migration: {identity}"
                )
            record = deepcopy(original["record"])
            record["id"] = aliases[identity]
            record.setdefault("metadata", {})["legacy_id"] = identity
            record["depends_on"] = [
                aliases.get(dep, dep) for dep in record["depends_on"]
            ]
            if journal["completed"] and load_json(target / "run.json") != record:
                raise PingstoreError(f"completed stage metadata changed: {identity}")
            if not journal["completed"]:
                write_json_atomic(target / "run.json", record)
            _migrate_details(target, original, identity, aliases, journal)
            validate_run_directory(target)
        journal["completed"] = True
        write_json_atomic(journal_path, journal)
        Store(root).reindex()
        return {**result, "applied": True}
