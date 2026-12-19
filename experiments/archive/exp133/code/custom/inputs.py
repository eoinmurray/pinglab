"""Resolve explicit experiment sources and preserve their recorded ancestry.

The three stage CLIs use these local helpers to reject conflicting payload pins
and check that source runs remain unchanged while a dependent stage executes."""

import os
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

from experiments.archive.exp133.code import recipe
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    selected_input,
    trial_summary,
)
from libraries.atomic import load_json, replacement, write_json_atomic


def lineage(repo, identity, reference=None):
    found, visiting = {}, set()

    def visit(name, pin):
        if name in visiting:
            raise ValueError("input lineage contains a cycle")
        if name in found:
            if pin is not None and found[name].reference != pin:
                raise ValueError("conflicting input payload pins")
            return
        run = selected_input(repo / "experiments", name, reference=pin)
        visiting.add(name)
        for upstream in run.details["inputs"].values():
            visit(upstream["run_id"], upstream)
        visiting.remove(name)
        found[name] = run

    visit(identity, reference)
    return found


def source(repo, identity, stage, *, reference=None):
    run = lineage(repo, identity, reference)[identity]
    if run.details["stage"] != stage or run.details["experiment"] != recipe.SLUG:
        raise ValueError(f"expected a {recipe.SLUG} {stage} run")
    if run.details.get("scope", "full") != "full":
        raise ValueError("a full compute result is required")
    return run


@contextmanager
def execution(repo, stage, *, sources=None, run_id=None, configuration=None):
    ancestors = {}
    for selected in (sources or {}).values():
        ancestors.update(lineage(repo, selected.details["run_id"], selected.reference))
    target_dir = (
        repo / ".build/figures" / recipe.SLUG
        if stage == "present"
        else repo / "experiments/archive" / recipe.SLUG / "data/live"
    )
    stage_inputs = sources or {}
    with replacement(target_dir) as candidate:
        if stage == "analyse":
            recording_input = stage_inputs["compute"]
            recording_input.check_unchanged()
            shutil.copytree(
                recording_input.directory,
                candidate / "compute",
                copy_function=os.link
                if recording_input.directory == target_dir / "compute"
                else shutil.copy2,
            )
        if stage == "compute":
            for input_record in stage_inputs.values():
                if input_record.directory.parent == target_dir:
                    archive = (
                        target_dir.parent
                        / "archive"
                        / ("upstream-" + input_record.run_id.split("-")[1])
                    )
                    if not archive.exists():
                        with replacement(archive) as copy:
                            shutil.copytree(target_dir, copy, dirs_exist_ok=True)
                    if (
                        load_json(archive / input_record.directory.name / "run.json")
                        != input_record.record
                    ):
                        raise ValueError("Conflicting upstream archive")
        result_dir = candidate if stage == "present" else candidate / stage
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            recipe.SLUG,
            stage,
            configuration or recipe.configuration(),
            stage_inputs,
            identity=str(target_dir) if stage == "present" else None,
        )
        run = SimpleNamespace(
            directory=result_dir,
            export=result_dir,
            scratch=result_dir / ".scratch",
            details=trial_metadata,
            run_id=trial_metadata["run_id"],
        )
        run.scratch.mkdir()
        yield run
        for ancestor in ancestors.values():
            ancestor.check_unchanged()
        shutil.rmtree(run.scratch)
        if not any(result_dir.iterdir()):
            raise ValueError("No results produced")
        for input_record in stage_inputs.values():
            input_record.check_unchanged()
        write_json_atomic(result_dir / "details.json", run.details)
        write_json_atomic(result_dir / "run.json", trial_summary(run.details))
        if stage != "present":
            write_json_atomic(
                candidate / "fingerprints.json", metadata_hashes(candidate)
            )
