"""Consolidate verified raw evidence or execute selected exp180 tasks."""

import argparse
import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]


from experiments.exp180.code import dataset, recipe
from experiments.exp180.code.custom.context import Payload, working_set
from experiments.recordings import (
    describe_trial,
    file_sha256,
    read_recording,
    trial_summary,
)
from libraries.atomic import load_json, operation_lock, replacement, write_json_atomic

SLOT = dataset.ROOT / recipe.SLUG / "data/live"


def implementation(name):
    folder = Path(__file__).resolve().parent
    digest = sha256()
    for path in sorted(
        [
            folder / "compute.py",
            folder / "dataset.py",
            folder / "recipe.py",
            *list((folder / "custom").glob("*.py")),
            *list((folder / "custom" / name).glob("*.py")),
        ]
    ):
        if path.name not in ("analyse.py",):
            digest.update(
                path.relative_to(folder).as_posix().encode()
                + bytes.fromhex(file_sha256(path))
            )
    return digest.hexdigest()


def preview(selected, previous=None):
    rows = []
    for name in selected:
        seconds = (previous or {}).get(name, {}).get("compute_seconds") or recipe.TASKS[
            name
        ].seconds
        rank = (
            "unknown"
            if seconds is None
            else "fast"
            if seconds < 300
            else "slow"
            if seconds > 2400
            else "medium"
        )
        rows.append(dict(task=name, estimated_seconds=seconds, rank=rank))
    return dict(
        execute=rows,
        reuse=[n for n in recipe.TASKS if n not in selected],
        figures=sorted({f for n in selected for f in recipe.TASKS[n].figures}),
        estimated_seconds=sum(r["estimated_seconds"] for r in rows)
        if all(r["estimated_seconds"] is not None for r in rows)
        else None,
        basis="Historical scientific wall times on mixed hardware. Baseline and strength estimates include older wider sweeps.",
    )


def open_parts(directory, entry, records):
    outputs = []
    for part in entry["parts"]:
        payload = Payload(directory / part["role"], part["record"], part["details"])
        if not payload.export.is_dir():
            raise ValueError(f"Missing task data: {payload.export}")
        records[payload.run_id] = payload
        outputs.append(payload)
    return outputs


def baseline_data(parts, records):
    from experiments.exp180.code.custom.baseline import analyse, full_mnist_baseline

    frontier, dynamics = parts
    full_mnist_baseline.analyse(
        REPO,
        frontier.run_id,
        recipe.BANK,
        run_id=dynamics.details["execution"]["configuration"]["baseline_analysis"],
    )
    return records[analyse.analyse_dynamics(dynamics.run_id)]


def execute(name, parts, records):
    module = recipe.adapter(name, "compute")
    task = recipe.TASKS[name]
    if task.bank is None:
        return [records[module.compute()]]
    bank = task.pins[0]
    if name == "baseline":
        from experiments.exp180.code.custom.baseline import full_mnist_baseline

        frontier = module.compute(bank)
        base = full_mnist_baseline.analyse(REPO, frontier, bank)
        ids = [frontier, module.compute_dynamics(base)]
    elif name == "loop_strength":
        sweep = module.compute(bank)
        base = recipe.adapter(name, "analyse").analyse(sweep)
        ids = [sweep, module.compute_rhythmicity(base)]
    elif name == "artificial":
        baseline = baseline_data(parts["baseline"], records)
        package = recipe.adapter(name, "analyse").prepare_test_inputs(
            recipe.TRAINING, baseline.run_id
        )
        ids = [
            module.compute_matched_input(recipe.TRAINING[0], baseline.run_id),
            module.evaluate_test_inputs(package),
        ]
    elif name == "decision_budget":
        cfg = module.recipe.configuration(
            source_run=parts["artificial"][1].run_id,
            training_run=recipe.TRAINING[0],
            bank_run=bank,
        )
        ids = [module.execute(cfg)]
    elif name == "pool_size":
        cfg = module.recipe.configuration(
            source_run=bank, source_digest="sha256:" + recipe.FINGERPRINTS[bank]
        )
        ids = [module.execute(cfg)]
    else:
        ids = [module.compute(bank)]
    return [records[i] for i in ids]


def inventory(source):
    for path in sorted(source.export.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source.export)
        if path.suffix in (".pdf", ".svg", ".png", ".html"):
            continue
        yield path, rel


def save_parts(name, outputs, target):
    descriptions = []
    total = 0
    roles = (
        ("main", "diagnostic")
        if name in {"baseline", "loop_strength", "artificial"}
        else ("main",)
    )
    for role, source in zip(roles, outputs, strict=True):
        dest = target / role / "export"
        count = 0
        for path, rel in inventory(source):
            count += 1
            total += path.stat().st_size
            output = dest / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output)
            if path.stat().st_size != output.stat().st_size:
                raise ValueError(f"Copy mismatch: {path}")
        if not count:
            raise ValueError(f"No evidence for {name}")
        descriptions.append(
            dict(role=role, record=source.record, details=source.details, files=count)
        )
    return descriptions, total


def compute(requested, *, dry=False):
    with operation_lock(SLOT.parent):
        cfg = recipe.configuration()
        previous = None
        entries = {}
        if SLOT.exists():
            previous = read_recording(SLOT / "compute")
            if (previous.export / "tasks.json").exists():
                entries = load_json(previous.file("tasks.json"))
        if not entries and set(requested) != set(recipe.TASKS):
            raise ValueError(
                "No complete task inventory. Select --all to start from scratch."
            )
        stale = [
            k
            for k, t in recipe.TASKS.items()
            if k not in entries
            or entries[k]["source_hashes"]
            != {i: recipe.FINGERPRINTS[i] for i in t.pins}
            or entries[k]["implementation"] != implementation(k)
        ]
        selected = recipe.affected([*requested, *stale])
        print(
            json.dumps(
                dict(requested=requested, stale=stale, **preview(selected, entries)),
                indent=2,
            )
        )
        if dry:
            dataset.sources()
            return
        records = dataset.sources()
        target_dir = REPO / "experiments" / recipe.SLUG / "data/live"
        stage_inputs = dict(records)
        with replacement(target_dir) as candidate:
            result_dir = candidate / "compute"
            result_dir.mkdir(exist_ok=True)
            trial_metadata = describe_trial(recipe.SLUG, "compute", cfg, stage_inputs)
            (result_dir / ".scratch").mkdir()
            with working_set((result_dir / ".scratch"), records):
                trial_metadata["execution"]["operation"] = "recompute"
                trial_metadata["execution"]["selected_tasks"] = selected
                parts = {}
                for name, task in recipe.TASKS.items():
                    target = result_dir / name
                    if name in selected:
                        print(f"Computing {name}", flush=True)
                        start = perf_counter()
                        outputs = execute(name, parts, records)
                        seconds = perf_counter() - start
                        descriptions, total = save_parts(name, outputs, target)
                        entries[name] = dict(
                            origin="computed",
                            implementation=implementation(name),
                            source_hashes={
                                i: recipe.FINGERPRINTS[i] for i in task.pins
                            },
                            needs={k: [p.run_id for p in parts[k]] for k in task.needs},
                            compute_seconds=seconds,
                            bytes=total,
                            parts=descriptions,
                        )
                    else:
                        shutil.copytree(previous.export / name, target)
                    parts[name] = open_parts(target, entries[name], records)
                write_json_atomic(result_dir / "tasks.json", entries)
                write_json_atomic(result_dir / "selection.json", recipe.FINGERPRINTS)
                from experiments.exp180.code.analyse import measure

                # Validate the full candidate before invalidating the previous live analysis.
                start = perf_counter()
                data, numbers = measure(result_dir, records, (result_dir / ".scratch"))
                numbers["measurement_seconds"] = perf_counter() - start
            shutil.rmtree(result_dir / ".scratch")
            if not any(result_dir.iterdir()):
                raise ValueError("No results produced")
            write_json_atomic(result_dir / "details.json", trial_metadata)
            write_json_atomic(result_dir / "run.json", trial_summary(trial_metadata))
            from experiments.exp180.code.analyse import write_analysis

            write_analysis(candidate, read_recording(result_dir), data, numbers)
            for identity in stage_inputs:
                stage_inputs[identity].check_unchanged()
        print("Live analysis updated. Regenerate figures before using the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--task", choices=list(recipe.TASKS), action="append")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    compute(args.task or list(recipe.TASKS), dry=args.dry_run)
