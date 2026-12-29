"""Prepare, preview, submit and explicitly recover an exp022 Wilkes3 bank."""

import argparse
import getpass
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experiments.exp022.code import compute, evidence, recipe
from experiments.exp022.code.custom import preflight
from libraries.hpc.provenance import (
    capture_code,
    load_json,
    operation_lock,
    write_json_atomic,
)
from libraries.hpc.slurm_submit import submit_pipeline

REPO = Path(__file__).resolve().parents[4]

# One GPU per model. The two parent/child pairs each share their allocation.
GPU_LIMIT = 24
LIMITS = {
    "tr01": (6, "24:00:00"),
    "parents": (8, "04:00:00"),
    "sweeps": (10, "06:00:00"),
    "students": (8, "02:00:00"),
    "tr01_students": (3, "24:00:00"),
    "collect": (1, "02:00:00"),
}
PARENTS = {
    "tr01": (),
    "parents": (),
    "sweeps": (),
    "students": ("parents",),
    "tr01_students": ("tr01",),
    "collect": tuple(stage for stage in LIMITS if stage != "collect"),
}
TERMINAL_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def schedule(manifest):
    indices = {stage: [] for stage in LIMITS}
    for index, row in enumerate(manifest["cells"]):
        stage = {"TR-01": "tr01", "TR-02": "parents"}.get(
            row["training_run_id"], "sweeps"
        )
        indices[stage].append(index)
    for index, row in enumerate(manifest["students"], start=len(manifest["cells"])):
        stage = {"TR-01": "tr01_students", "TR-02": "students"}[row["training_run_id"]]
        indices[stage].append(index)
    expected = recipe.configuration()
    if any(
        [(r["name"], r["training_run_id"]) for r in manifest[group]]
        != [(r["name"], r["training_run_id"]) for r in expected[group]]
        for group in ("cells", "students")
    ):
        raise ValueError("Unexpected exp022 training registry")
    return indices


def build_plan(path, manifest, code, cache, backup, report=None):
    plan = {
        "schema": "exp022.hpc/v5",
        "preflight": report,
        "repo": str(REPO),
        "code": code,
        "manifest": str(path),
        "manifest_sha256": manifest["manifest_sha256"],
        "campaign_id": manifest["campaign_id"],
        "compute_run_id": manifest["compute_run_id"],
        "mnist_cache": str(cache),
        "backup": backup,
        "account": "OLEARY-SL2-GPU",
        "partition": "ampere",
        "qos": "gpu1",
        "cpus": 8,
        "memory_gb": 32,
        "indices": schedule(manifest),
        "stages": {
            key: {"cap": cap, "walltime": wall, "after": list(PARENTS[key])}
            for key, (cap, wall) in LIMITS.items()
        },
    }
    return dict(plan, plan_sha256=evidence.manifest_hash(plan))


def check_plan(plan):
    if plan.get("schema") != "exp022.hpc/v5" or plan.get("repo") != str(REPO):
        raise ValueError("prepare a fresh v5 plan in the frozen checkout")
    code = capture_code(REPO, REPO)
    if code["dirty"] or code != plan["code"]:
        raise ValueError("HPC execution requires the exact frozen plan source")
    compute.production_runtime(plan["mnist_cache"])
    path = Path(plan["manifest"])
    manifest = evidence.checked_bank_manifest(path)
    if plan != build_plan(
        path, manifest, code, plan["mnist_cache"], plan["backup"], plan["preflight"]
    ):
        raise ValueError("HPC plan, identity or resource assignment changed")
    return manifest


def prepare(args):
    if args.plan.exists() or args.root.exists():
        raise ValueError("choose a fresh plan and bank working root")
    code = capture_code(REPO, REPO)
    if code["dirty"]:
        raise ValueError("commit execution code before preparing HPC work")
    compute.production_runtime(args.mnist_cache)
    args.root.mkdir(parents=True)
    subprocess.run(
        [
            sys.executable,
            str(REPO / "experiments/exp022/code/compute.py"),
            "--bank-create",
            str(args.root / "bank"),
        ],
        cwd=REPO,
        check=True,
    )
    path = args.root / "bank/bank.json"
    manifest = evidence.checked_bank_manifest(path)
    backup = os.environ.get("PINGLAB_RERUN_BACKUP")
    plan = build_plan(
        path,
        manifest,
        code,
        args.mnist_cache,
        str(Path(backup).resolve()) if backup else None,
        preflight.report_reference(),
    )
    check_plan(plan)
    write_json_atomic(args.plan, plan)
    print(json.dumps(plan, indent=2))


def array_spec(indices):
    """Preserve global registry indices, including sparse recovery arrays."""
    if not indices:
        raise ValueError("Empty training array")
    if len(indices) > 1 and indices == list(range(indices[0], indices[-1] + 1)):
        return f"{indices[0]}-{indices[-1]}"
    return ",".join(map(str, indices))


def command(plan, path, stage, dependency=None, *, indices=None):
    spec = plan["stages"][stage]
    logs = Path(plan["manifest"]).parent / "logs"
    args = [
        "sbatch",
        "--parsable",
        "--no-requeue",
        f"--account={plan['account']}",
        f"--partition={plan['partition']}",
        f"--qos={plan['qos']}",
        "--nodes=1",
        f"--job-name=exp022-{stage}",
        f"--time={spec['walltime']}",
        f"--cpus-per-task={plan['cpus']}",
        f"--mem={plan['memory_gb']}G",
        "--gres=gpu:1",
        f"--output={logs}/%x-%A_%a.out",
        f"--error={logs}/%x-%A_%a.err",
        "--export=NONE",
        f"--chdir={REPO}",
    ]
    if stage != "collect":
        selected = plan["indices"][stage] if indices is None else indices
        if not set(selected) <= set(plan["indices"][stage]):
            raise ValueError(f"Unexpected indices for {stage}")
        args.append(f"--array={array_spec(selected)}%{spec['cap']}")
    if dependency:
        args.extend([f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"])
    return [
        *args,
        str(REPO / "libraries/hpc/slurm-stage.sbatch"),
        str(path),
        stage,
        str(REPO),
        "gpu",
        recipe.SLUG,
    ]


def submit(args, plan, indices, receipt, *, existing=None, previous=None):
    if args.live:
        preflight.require_report(reference=plan["preflight"])
    existing = existing or {}
    steps = [s for s in LIMITS if s in indices]
    prerequisites = {
        s: [p for p in PARENTS[s] if p in steps or p in existing] for s in steps
    }
    return submit_pipeline(
        steps=steps,
        prerequisites=prerequisites,
        existing_jobs=existing,
        command_for=lambda stage, dependency: command(
            plan, args.plan, stage, dependency, indices=indices[stage]
        ),
        receipt=receipt,
        live=args.live,
        test_only=getattr(args, "test_only", False),
        context={
            "experiment": recipe.SLUG,
            "plan": str(args.plan),
            "plan_sha256": plan["plan_sha256"],
            "indices": indices,
            "previous": previous,
        },
        runner=subprocess.run,
    )


def requested_indices(args, plan, manifest):
    """Restrict the frozen allocation without renumbering workers or adding jobs."""
    if getattr(args, "collect_only", False):
        if compute.has_selection(args):
            raise ValueError("Cannot combine --collect-only with a training selection")
        for row in evidence.bank_tasks(manifest):
            if not evidence.result_status(manifest, row)["valid"]:
                raise ValueError(
                    f"Incomplete bank, check {row['name']} before collection"
                )
        return {"collect": []}
    if not compute.has_selection(args):
        return plan["indices"]
    tasks = compute.selected_tasks(args)
    rows = evidence.bank_tasks(manifest)
    indices = {}
    for stage, group in plan["indices"].items():
        selected = [i for i in group if rows[i]["name"] in tasks]
        if selected:
            indices[stage] = selected
    if sum(map(len, indices.values())) != len(tasks):
        raise ValueError("Selection differs from the frozen registry")
    students = [row for row in manifest["students"] if row["name"] in tasks]
    evidence.require_parents(manifest, students, tasks)
    return indices


def submission_history(plan, submissions):
    """Include intended allocations even when submission stopped between stages."""
    paths = sorted(submissions.glob("[0-9]*.json"))
    jobs, requested, batches = {}, {}, []
    previous = None
    for i, path in enumerate(paths):
        receipt = load_json(path)
        context = receipt["context"]
        if (
            path.name != f"{i:04d}.json"
            or context["previous"] != previous
            or context["plan_sha256"] != plan["plan_sha256"]
        ):
            raise ValueError("Mismatched or missing submission receipt")
        if set(receipt["commands"]) != set(receipt["jobs"]):
            raise ValueError(
                f"Unconfirmed submission in {path}. Reconcile with Slurm first"
            )
        batch = {}
        for stage, indices in context["indices"].items():
            if (
                stage not in plan["indices"]
                or not set(indices) <= set(plan["indices"][stage])
                or indices != sorted(set(indices))
                or (stage != "collect" and not indices)
            ):
                raise ValueError(f"Invalid allocation in {path}")
            requested.setdefault(stage, set()).update(indices)
        for stage, job in receipt["jobs"].items():
            if not job.isdigit() or job in jobs:
                raise ValueError(f"Invalid job in {path}")
            batch[job] = jobs[job] = (stage, context["indices"][stage])
        batches.append(batch)
        previous = path.name
    return SimpleNamespace(
        jobs=jobs,
        requested=requested,
        batches=batches,
        previous=previous,
        receipt=f"{len(paths):04d}.json",
    )


def _query(command):
    return subprocess.run(
        command, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def active_jobs(jobs):
    """Two batched queries regardless of task count. Missing accounting is unsafe."""
    if not jobs:
        return {}
    queued = {
        job.strip()
        for job in _query(
            ["squeue", "--noheader", "--user", getpass.getuser(), "--format=%F"]
        )
    }
    rows = _query(
        [
            "sacct",
            "--allocations",
            "--array",
            "--noheader",
            "--parsable2",
            "--jobs",
            ",".join(jobs),
            "--format=JobID%64,State%40",
        ]
    )
    states = {}
    for line in rows:
        key, state = line.strip().split("|")
        if key in states or not state.strip():
            raise ValueError(f"Ambiguous accounting for {key}")
        states[key] = state.split()[0]
    active = {}
    for job, (stage, indices) in jobs.items():
        keys = [f"{job}_{i}" for i in indices] if indices else [job]
        if job in queued:
            active[job] = (stage, indices)
        elif any(states.get(key) not in TERMINAL_STATES for key in keys):
            raise ValueError(f"Cannot confirm terminal Slurm state for {job}")
    return active


def peak_slots(indices):
    """Within a submission each student array waits for its own parents."""

    def slots(stage):
        return min(len(indices.get(stage, [])), LIMITS[stage][0])

    return (
        max(slots("tr01"), slots("tr01_students"))
        + max(slots("parents"), slots("students"))
        + slots("sweeps")
    )


def require_capacity(history, active, indices):
    """Count pending arrays too, including separate submissions to the same stage."""
    reserved = sum(
        peak_slots({stage: ids for job, (stage, ids) in batch.items() if job in active})
        for batch in history.batches
    )
    if reserved + peak_slots(indices) > GPU_LIMIT:
        raise ValueError(f"Selection would exceed the {GPU_LIMIT}-GPU campaign limit")


def review(args):
    plan = load_json(args.plan)
    manifest = check_plan(plan)
    root = Path(manifest["bank_root"])
    submissions = root / "submissions"
    # Serialize only receipt checks and submission. Training uses per-model locks.
    with operation_lock(submissions) if args.live else nullcontext():
        history = submission_history(plan, submissions)
        if (
            evidence.publication_path(manifest).exists()
            or "collect" in history.requested
        ):
            raise ValueError(
                "Collection already requested. Use recover to inspect this bank"
            )
        indices = requested_indices(args, plan, manifest)
        for stage, ids in indices.items():
            overlap = history.requested.get(stage, set()).intersection(ids)
            if overlap:
                raise ValueError(
                    f"Already requested {stage} tasks {sorted(overlap)}. Use recover for retries"
                )
        if args.live:
            active = active_jobs(history.jobs)
            if "collect" in indices and active:
                raise ValueError("Wait for active jobs to finish before collection")
            require_capacity(history, active, indices)
        return submit(
            args,
            plan,
            indices,
            submissions / history.receipt,
            previous=history.previous,
        )


def _stale_owner(manifest, name, job_ids, index):
    lock = evidence.lock_path(manifest, name)
    owner = load_json(lock)
    status = load_json(evidence.status_path(manifest, name))
    if (
        owner["cell_name"] != name
        or status["cell_name"] != name
        or status["attempt_id"] != owner["attempt_id"]
        or status["bank_manifest_sha256"] != manifest["manifest_sha256"]
        or status.get("slurm_array_job_id") not in job_ids
        or status.get("slurm_array_task_id") != str(index)
    ):
        raise ValueError(f"Cannot confirm inactive lock owner for {name}")
    return owner["attempt_id"]


def release_stale(manifest, locks):
    """Called under the campaign submission lock after checking all old job IDs."""
    for name, attempt in locks.items():
        path = evidence.lock_path(manifest, name)
        if load_json(path)["attempt_id"] != attempt:
            raise ValueError(f"Attempt owner changed for {name}")
        evidence.release_attempt(path, attempt)


def plan_recovery(plan, manifest, recorded, queued):
    """Select missing work and verify lock owners without changing the bank."""
    if not recorded.previous:
        raise ValueError("No previous submission to recover")
    jobs = recorded.jobs
    active = {}
    for job, (stage, indices) in queued.items():
        # A partial array can share its stage with a failed job from another
        # submission. Wait rather than skip those failures or retry live tasks.
        if stage in active or set(indices) != recorded.requested[stage]:
            raise ValueError(f"Wait for outstanding {stage} subsets before recovery")
        active[stage] = job
    retry, reasons, locks = {}, {}, {}
    recovery = {
        "indices": retry,
        "reasons": reasons,
        "active": active,
        "locks": locks,
        "previous": recorded.previous,
        "receipt": recorded.receipt,
    }
    if "collect" in active:
        raise ValueError("Collector is still queued or running. Wait for it to finish")
    published = evidence.published_run(manifest)
    if published is not None:
        recovery["published"] = published
        return recovery

    if evidence.live_matches(manifest):
        retry["collect"] = []
        reasons["collect"] = ["Verify existing publication and repair its receipt"]
        return recovery

    # An array still in the queue retains its full allowance. New stages can
    # depend on it, but a second copy of that array cannot be submitted.
    rows = evidence.bank_tasks(manifest)
    for stage in plan["indices"]:
        indices = sorted(recorded.requested.get(stage, ()))
        if stage == "collect":
            continue
        if stage in active:
            if any(parent in retry for parent in plan["stages"][stage]["after"]):
                raise ValueError("Waiting for the previous student dependency to clear")
            continue
        for index in indices:
            row = rows[index]
            name = row["name"]
            if evidence.lock_path(manifest, name).exists():
                old = {j for j, (s, ids) in jobs.items() if s == stage and index in ids}
                locks[name] = _stale_owner(manifest, name, old, index)
            status = evidence.result_status(manifest, row)
            if not status["valid"]:
                reasons[name] = status["reasons"]
            elif (
                row["resource_tier"] == "student"
                and set(evidence.student_parents(row).values()) & reasons.keys()
            ):
                reasons[name] = [
                    "Recheck matched parents after recovery, reuse if unchanged"
                ]
            else:
                continue
            retry.setdefault(stage, []).append(index)
    # A student-only request can depend on parents produced directly in
    # a GPU allocation. Never expand the retry to train those parents.
    selected = [rows[i] for ids in retry.values() for i in ids]
    scheduled = {row["name"] for row in selected}
    for _, ids in queued.values():
        scheduled.update(rows[i]["name"] for i in ids)
    evidence.require_parents(
        manifest,
        (row for row in selected if row["resource_tier"] == "student"),
        scheduled,
    )
    if "collect" in recorded.requested:
        retry["collect"] = []
    return recovery


def recover(args):
    plan = load_json(args.plan)
    manifest = check_plan(plan)
    submissions = Path(manifest["bank_root"]) / "submissions"
    with operation_lock(submissions):
        history = submission_history(plan, submissions)
        active = active_jobs(history.jobs)
        recovery = plan_recovery(plan, manifest, history, active)
        print(json.dumps(recovery, indent=2))
        if not recovery["indices"]:
            return
        require_capacity(history, active, recovery["indices"])
        if args.live:
            preflight.require_report(reference=plan["preflight"])
            release_stale(manifest, recovery["locks"])
        submit(
            args,
            plan,
            recovery["indices"],
            submissions / recovery["receipt"],
            existing=recovery["active"],
            previous=recovery["previous"],
        )


def worker(args):
    plan = load_json(args.plan)
    manifest = check_plan(plan)
    stage = args.stage
    preflight.require_report(reference=plan["preflight"], gpu=True)
    os.environ["PINGLAB_PREFLIGHT_REPORT"] = plan["preflight"]["path"]
    if stage == "collect":
        if plan.get("backup"):
            os.environ["PINGLAB_RERUN_BACKUP"] = plan["backup"]
        cmd = [
            sys.executable,
            str(REPO / "experiments/exp022/code/compute.py"),
            "--bank-finalize",
            plan["manifest"],
        ]
    else:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if index not in plan["indices"][stage]:
            raise ValueError(f"Slurm array index outside frozen {stage} allocation")
        row = evidence.bank_tasks(manifest)[index]
        cmd = evidence.bank_worker_command(
            plan["manifest"], row["name"], student=row["resource_tier"] == "student"
        )
    subprocess.run(cmd, cwd=REPO, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepared = sub.add_parser("prepare")
    for flag in ("root", "plan", "mnist-cache"):
        prepared.add_argument("--" + flag, type=Path, required=True)
    for action in ("review", "recover"):
        group_parser = sub.add_parser(action)
        group_parser.add_argument("plan", type=Path)
        group = group_parser.add_mutually_exclusive_group()
        group.add_argument("--live", action="store_true")
        if action == "review":
            group.add_argument("--test-only", action="store_true")
            compute.add_selectors(group_parser)
            group_parser.add_argument(
                "--collect-only",
                action="store_true",
                help="Collect a complete shared bank",
            )
    worker_parser = sub.add_parser("worker")
    worker_parser.add_argument("plan", type=Path)
    worker_parser.add_argument("stage", choices=tuple(LIMITS))
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    if args.action == "prepare":
        args.root = args.root.resolve()
        args.mnist_cache = args.mnist_cache.resolve()
    try:
        {"prepare": prepare, "review": review, "recover": recover, "worker": worker}[
            args.action
        ](args)
    except (
        KeyError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"exp022 HPC: {exc}\n")


if __name__ == "__main__":
    main()
