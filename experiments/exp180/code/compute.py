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

from pingstore.library import (
    PingstoreError,
    file_sha256,
    load_json,
    operation_lock,
    write_json_atomic,
)
from pingstore.live import live_stage, read_stage, verify, workspace

from experiments.exp180.code import dataset, recipe
from experiments.exp180.code.custom.context import Payload, working_set

SLOT = workspace(dataset.ROOT, recipe.SLUG)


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
        if path.name not in ("analyse.py", "migration.py"):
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
            raise PingstoreError(f"Missing task data: {payload.export}")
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
    bank = recipe.TASKS[name].pins[0]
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


def inventory(name, source):
    allowed = None
    if name == "baseline" and source.run_id.endswith("r015-compute"):
        cfg = source.details["execution"]["configuration"]
        allowed = {
            source.file(j["path"], "metrics.json")
            for j in recipe.adapter(name, "recipe").control_jobs(cfg)
        }
    for path in sorted(source.export.rglob("*")):
        if not path.is_file() or (allowed is not None and path not in allowed):
            continue
        rel = path.relative_to(source.export)
        # Historical sweeps included additional presentation-only trials.
        if source.run_id.startswith(recipe.TASKS[name].protocol + "-r"):
            head = rel.parts[0]
            if name in ("frequency", "timestep") and head.startswith("snapshot--"):
                continue
            if name == "insertion_deletion" and head.startswith("jobs--raster"):
                continue
            if (
                name == "loop_strength"
                and source.run_id == "exp038-r012-compute"
                and not (head.startswith("ei_sweep--") or head == "evidence.json")
            ):
                continue
            if name == "recurrent_learning" and not (
                head.startswith("infer--")
                and path.name == "metrics.json"
                or head == "evidence.json"
            ):
                continue
            if name == "replay_jitter" and head in ("cycle.npz", "cell.npz"):
                continue
        if path.suffix in (".pdf", ".svg", ".png", ".html"):
            continue
        yield path, rel


def save_parts(name, outputs, target, *, dry=False):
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
        for path, rel in inventory(name, source):
            count += 1
            total += path.stat().st_size
            output = dest / rel
            if dry:
                print(f"{path} -> {output}")
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output)
            if file_sha256(path) != file_sha256(output):
                raise PingstoreError(f"Copy mismatch: {path}")
        if not count:
            raise PingstoreError(f"No evidence for {name}")
        descriptions.append(
            dict(role=role, record=source.record, details=source.details, files=count)
        )
    return descriptions, total


def compute(requested, *, migrate=False, dry=False):
    with operation_lock(SLOT.parent):
        cfg = recipe.configuration()
        previous = None
        entries = {}
        if SLOT.exists():
            verify(SLOT)
            previous = read_stage(SLOT, "compute")
            if (previous.export / "tasks.json").exists():
                entries = load_json(previous.file("tasks.json"))
        if not migrate and not entries and set(requested) != set(recipe.TASKS):
            raise PingstoreError(
                "No complete task inventory. Import evidence or explicitly select --all."
            )
        if migrate:
            from experiments.exp180.code.custom import migration

            selected = list(recipe.TASKS)
        else:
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
                    dict(
                        requested=requested, stale=stale, **preview(selected, entries)
                    ),
                    indent=2,
                )
            )
            if dry:
                dataset.sources()
                return
        records = dataset.sources()
        if dry:
            total = 0
            for name in selected:
                outputs = list(migration.read(name))
                total += save_parts(
                    name, outputs, SLOT / "compute" / "export" / name, dry=True
                )[1]
            print(f"Verified {len(selected)} tasks, {total:,} bytes")
            return
        with (
            live_stage(REPO, recipe.SLUG, "compute", configuration=cfg) as run,
            working_set(run.scratch, records),
        ):
            run.details["inputs"].update({i: r.reference for i, r in records.items()})
            run.details["execution"]["operation"] = (
                "import-legacy" if migrate else "recompute"
            )
            run.details["execution"]["selected_tasks"] = selected
            parts = {}
            for name, task in recipe.TASKS.items():
                target = run.export / name
                if name in selected:
                    print(
                        f"{'Importing' if migrate else 'Computing'} {name}", flush=True
                    )
                    start = perf_counter()
                    outputs = (
                        list(migration.read(name))
                        if migrate
                        else execute(name, parts, records)
                    )
                    seconds = None if migrate else perf_counter() - start
                    descriptions, total = save_parts(name, outputs, target)
                    entries[name] = dict(
                        origin="imported" if migrate else "computed",
                        implementation=implementation(name),
                        source_hashes={i: recipe.FINGERPRINTS[i] for i in task.pins},
                        needs={k: [p.run_id for p in parts[k]] for k in task.needs},
                        compute_seconds=seconds,
                        bytes=total,
                        parts=descriptions,
                    )
                else:
                    shutil.copytree(previous.export / name, target)
                parts[name] = open_parts(target, entries[name], records)
            write_json_atomic(run.export / "tasks.json", entries)
            write_json_atomic(run.export / "selection.json", recipe.FINGERPRINTS)
            from experiments.exp180.code.analyse import measure

            # Validate the full candidate before invalidating the previous live analysis.
            start = perf_counter()
            data, numbers = measure(run.export, records, run.scratch)
            numbers["measurement_seconds"] = perf_counter() - start
            if (
                migrate
                and previous is not None
                and (SLOT / "analyse").exists()
                and (
                    not (previous.export / "tasks.json").exists()
                    or all(
                        t["origin"] == "imported"
                        for t in load_json(previous.file("tasks.json")).values()
                    )
                )
            ):
                from experiments.exp180.code.analyse import compare, load_coordinates

                compare(load_coordinates(read_stage(SLOT, "analyse").export), data)
        from experiments.exp180.code.analyse import publish

        publish(read_stage(SLOT, "compute"), data, numbers)
        print("Live analysis updated. Regenerate figures before using the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--task", choices=list(recipe.TASKS), action="append")
    mode.add_argument("--import-legacy", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    compute(
        args.task or list(recipe.TASKS), migrate=args.import_legacy, dry=args.dry_run
    )
