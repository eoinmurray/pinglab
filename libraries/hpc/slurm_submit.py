"""Receipt-first Slurm submission for experiment-local HPC adapters."""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from libraries.hpc.provenance import write_json_atomic


def submit_pipeline(
    *,
    steps: Sequence[str],
    command_for: Callable[[str, str | None], list[str]],
    receipt: Path,
    live: bool,
    test_only: bool,
    context: Mapping[str, Any] | None = None,
    runner=subprocess.run,
    prerequisites: Mapping[str, Sequence[str]] | None = None,
    existing_jobs: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Submit in topological order. Omitted prerequisites give a linear pipeline."""
    if live and test_only:
        raise ValueError("live submission and test-only are mutually exclusive")
    if receipt.exists():
        raise ValueError(
            "submission was already attempted; inspect its receipt and Slurm before recovery"
        )
    known = dict(existing_jobs or {})
    if any(not job.isdigit() for job in known.values()):
        raise ValueError("invalid existing Slurm job ID")
    parents = (
        {s: list(steps[max(i - 1, 0) : i]) for i, s in enumerate(steps)}
        if prerequisites is None
        else {s: list(p) for s, p in prerequisites.items()}
    )
    seen = set(known)
    if set(parents) != set(steps):
        raise ValueError("expected prerequisites for each step")
    for step in steps:
        if step in seen or not set(parents[step]) <= seen:
            raise ValueError(f"duplicate step or unresolved prerequisite for {step}")
        seen.add(step)
    payload = {
        "schema": "pinglab.slurm-submission/v2",
        "status": "submitting",
        "context": dict(context or {}),
        "prerequisites": parents,
        "existing_jobs": known.copy(),
        "jobs": {},
        "commands": {},
    }
    if live:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also guards a second submitter racing the first.
        receipt.touch(exist_ok=False)
        write_json_atomic(receipt, payload)
    jobs = {}
    for step in steps:
        dependency = ":".join(known.get(p, f"<{p}>") for p in parents[step]) or None
        command = command_for(step, dependency)
        payload["commands"][step] = command
        print(shlex.join(command), flush=True)
        if live:
            # An intent without an acknowledged ID must be reconciled by an operator.
            write_json_atomic(receipt, payload)
            result = runner(command, capture_output=True, text=True)
            print(result.stdout + result.stderr, end="", flush=True)
            result.check_returncode()
            job_id = result.stdout.strip().split(";", 1)[0]
            if not job_id.isdigit():
                raise ValueError(
                    "ambiguous Slurm response; inspect the receipt and scheduler"
                )
            known[step] = jobs[step] = job_id
            payload["jobs"] = jobs
            write_json_atomic(receipt, payload)
        elif test_only:
            # No real IDs exist during --test-only. Show the graph above and
            # validate each resource request independently with the scheduler.
            bare = command_for(step, None)
            result = runner(
                [bare[0], "--test-only", *bare[1:]], capture_output=True, text=True
            )
            print(result.stdout + result.stderr, end="", flush=True)
            result.check_returncode()
    if live:
        payload["status"] = "submitted"
        write_json_atomic(receipt, payload)
    else:
        print("No jobs submitted.")
    return jobs
