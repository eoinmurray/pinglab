"""Validated v4 inputs and complete ancestry, without implicit source selection.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

import os
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

from experiments.archive.exp080.code import recipe
from experiments.recordings import (
    describe_trial,
    metadata_hashes,
    selected_input,
    trial_summary,
)
from libraries.atomic import replacement, write_json_atomic


def configuration(run):
    cfg = run.details["execution"].get("configuration")
    if (
        not isinstance(cfg, dict)
        or cfg.get("profile") not in ("smoke", "production")
        or cfg != recipe.configuration(smoke=cfg["profile"] == "smoke")
    ):
        raise ValueError("exp080 requires its complete retained scientific recipe")
    return cfg


def lineage(repo, identity, reference=None):
    found, visiting = {}, set()

    def visit(name, pin):
        if name in visiting:
            raise ValueError("exp080 input lineage contains a cycle")
        if name in found:
            if pin is not None and found[name].reference != pin:
                raise ValueError("conflicting exp080 input pins")
            return found[name]
        run = selected_input(
            repo / "experiments", name, experiment=recipe.SLUG, reference=pin
        )
        cfg = configuration(run)
        stage = run.details["stage"]
        roles = {
            "compute": {},
            "analyse": {"compute": "compute"},
            "present": {"analysis": "analyse", "compute": "compute"},
        }[stage]
        if set(run.details["inputs"]) != set(roles):
            raise ValueError("exp080 stage has unexpected input roles")
        visiting.add(name)
        ancestors = {}
        for role, expected in roles.items():
            upstream = run.details["inputs"][role]
            ancestor = visit(upstream["run_id"], upstream)
            if ancestor.details["stage"] != expected or configuration(ancestor) != cfg:
                raise ValueError("exp080 input stage or recipe disagrees")
            ancestors[role] = ancestor
        if stage == "present" and (
            ancestors["analysis"].details["inputs"]["compute"]
            != ancestors["compute"].reference
        ):
            raise ValueError("exp080 presentation has conflicting compute ancestry")
        visiting.remove(name)
        found[name] = run
        return run

    visit(identity, reference)
    return found


def source(repo, identity, stage, *, reference=None):
    result = lineage(repo, identity, reference)[identity]
    if result.details["stage"] != stage:
        raise ValueError(f"{identity} is not an exp080 {stage} run")
    return result


@contextmanager
def execution(repo, stage, *, sources, run_id=None, configuration=None):
    ancestors = {}
    for source in sources.values():
        ancestors.update(lineage(repo, source.details["run_id"], source.reference))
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
