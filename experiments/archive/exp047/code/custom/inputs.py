"""Strict v4 sources and complete pinned ancestry, rechecked before completion.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

import os
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

from experiments.archive.exp047.code import recipe
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    selected_input,
    trial_summary,
)
from libraries.atomic import replacement, write_json_atomic


def lineage(repo, identity, reference=None):
    found, visiting = {}, set()

    def visit(name, pin):
        if name in visiting:
            raise ValueError("exp047 input lineage contains a cycle")
        if name in found:
            if pin is not None and found[name].reference != pin:
                raise ValueError("conflicting exp047 input pins")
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
        raise ValueError(f"{identity} is not an exp047 {stage} run")
    return run


@contextmanager
def execution(repo, stage, *, sources, run_id=None, configuration=None):
    ancestors = {}
    for source_ in sources.values():
        for identity, ancestor in lineage(
            repo, source_.details["run_id"], source_.reference
        ).items():
            if (
                identity in ancestors
                and ancestors[identity].reference != ancestor.reference
            ):
                raise ValueError("conflicting exp047 input pins")
            ancestors[identity] = ancestor
    target_dir = (
        repo / ".build/figures" / recipe.SLUG
        if stage == "present"
        else repo / "experiments/archive" / recipe.SLUG / "data/live"
    )
    stage_inputs = sources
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
        result_dir = candidate if stage == "present" else candidate / stage
        result_dir.mkdir(exist_ok=True)
        trial_metadata = describe_trial(
            recipe.SLUG,
            stage,
            configuration,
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
        if stage == "compute":
            from experiments.archive.exp047.code.custom.network_artifacts import (
                record_snapshot_policy,
            )

            record_snapshot_policy(run)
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
