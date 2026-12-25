"""Read the recorded Slurm campaign and propose only missing work."""

import getpass
import subprocess
from pathlib import Path

from experiments.exp022.code import compute
from libraries.atomic import load_json

TERMINAL = {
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


def _history(plan, submissions):
    paths = sorted(submissions.glob("[0-9]*.json"))
    if not paths:
        raise ValueError("No previous submission to recover")
    jobs = {}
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
        for stage, job in receipt["jobs"].items():
            indices = context["indices"][stage]
            if (
                not job.isdigit()
                or job in jobs
                or not set(indices) <= set(plan["indices"][stage])
                or (stage != "collect" and not indices)
            ):
                raise ValueError(f"Invalid allocation in {path}")
            jobs[job] = (stage, indices)
        previous = path.name
    return jobs, previous, f"{len(paths):04d}.json"


def _query(command):
    return subprocess.run(
        command, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def _active_jobs(jobs):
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
            if stage in active:
                raise ValueError(f"Overlapping active arrays for {stage}")
            active[stage] = job
        elif any(states.get(key) not in TERMINAL for key in keys):
            raise ValueError(f"Cannot confirm terminal Slurm state for {job}")
    return active


def _stale_owner(manifest, name, job_ids, index):
    lock = compute.lock_path(manifest, name)
    owner = load_json(lock)
    status = load_json(compute.status_path(manifest, name))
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
        path = compute.lock_path(manifest, name)
        if load_json(path)["attempt_id"] != attempt:
            raise ValueError(f"Attempt owner changed for {name}")
        compute.release_attempt(path, attempt)


def inspect(plan, manifest, submissions):
    jobs, previous, receipt = _history(plan, submissions)
    active = _active_jobs(jobs)
    retry, reasons, locks = {}, {}, {}
    recovery = dict(
        indices=retry,
        reasons=reasons,
        active=active,
        locks=locks,
        previous=previous,
        receipt=receipt,
    )
    if "collect" in active:
        raise ValueError("Collector is still queued or running. Wait for it to finish")
    marker = Path(manifest["bank_root"]) / "published.json"
    live = compute.REPO / "experiments/exp022/data/live/compute"
    if marker.exists():
        published = load_json(marker)
        details = live / "details.json"
        if published["run_id"] != manifest["compute_run_id"] or published[
            "details_sha256"
        ] != compute.sha256_file(details):
            raise ValueError("Previously published bank was replaced or changed")
        recovery["published"] = published["run_id"]
        return recovery

    summary = live / "run.json"
    if summary.exists() and load_json(summary).get("id") == manifest["compute_run_id"]:
        retry["collect"] = []
        reasons["collect"] = ["Verify existing publication and repair its receipt"]
        return recovery

    # An array still in the queue retains its full allowance. New stages can
    # depend on it, but a second copy of that array cannot be submitted.
    students = compute.student_rows(manifest)
    for stage, indices in plan["indices"].items():
        if stage == "collect":
            continue
        if stage in active:
            if stage == "students" and "parents" in retry:
                raise ValueError("Waiting for the previous student dependency to clear")
            continue
        for index in indices:
            row = (students if stage == "students" else manifest["cells"])[index]
            name = row["name"]
            if compute.lock_path(manifest, name).exists():
                old = {j for j, (s, ids) in jobs.items() if s == stage and index in ids}
                locks[name] = _stale_owner(manifest, name, old, index)
            status = compute.result_status(manifest, row)
            if not status["valid"]:
                reasons[name] = status["reasons"]
            elif (
                stage == "students"
                and set(compute._student_parents(row).values()) & reasons.keys()
            ):
                reasons[name] = [
                    "Recheck matched parents after recovery, reuse if unchanged"
                ]
            else:
                continue
            retry.setdefault(stage, []).append(index)
    retry["collect"] = []
    return recovery
