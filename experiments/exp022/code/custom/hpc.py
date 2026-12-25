"""Prepare, preview, submit and explicitly recover an exp022 Wilkes3 bank."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experiments.exp022.code import compute, recipe
from experiments.exp022.code.custom import hpc_recovery
from libraries.atomic import load_json, operation_lock, write_json_atomic
from libraries.hpc.provenance import capture_code
from libraries.hpc.slurm_submit import submit_pipeline

REPO = Path(__file__).resolve().parents[4]

# Each stage gets one GPU per task. The two eight-slot arrays never overlap.
LIMITS = {
    "tr01": (6, "24:00:00"),
    "parents": (8, "04:00:00"),
    "sweeps": (10, "06:00:00"),
    "students": (8, "02:00:00"),
    "collect": (1, "02:00:00"),
}
PARENTS = {
    "tr01": (),
    "parents": (),
    "sweeps": (),
    "students": ("parents",),
    "collect": ("tr01", "parents", "sweeps", "students"),
}


def runtime(cache):
    # Login-node manifest creation and the --export=NONE jobs must agree.
    if not (Path(cache) / "MNIST").is_dir():
        raise ValueError("exp022 requires a populated MNIST cache")
    os.environ.update(
        PINGLAB_DEVICE="cuda",
        SNNLAB_DEVICE="cuda",
        OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        PINGLAB_DATASET_CACHE=str(cache),
    )
    compute.torch.set_num_threads(8)


def schedule(manifest):
    indices = {stage: [] for stage in LIMITS}
    for index, row in enumerate(manifest["cells"]):
        stage = {"TR-01": "tr01", "TR-02": "parents"}.get(
            row["training_run_id"], "sweeps"
        )
        indices[stage].append(index)
    indices["students"] = list(range(len(manifest["students"])))
    if [len(v) for v in indices.values()] != [6, 36, 60, 18, 0]:
        raise ValueError("Unexpected exp022 training registry")
    return indices


def build_plan(path, manifest, code, cache, backup):
    plan = dict(
        schema="exp022.hpc/v3",
        repo=str(REPO),
        code=code,
        manifest=str(path),
        manifest_sha256=manifest["manifest_sha256"],
        campaign_id=manifest["campaign_id"],
        compute_run_id=manifest["compute_run_id"],
        mnist_cache=str(cache),
        backup=backup,
        account="OLEARY-SL2-GPU",
        partition="ampere",
        qos="gpu1",
        cpus=8,
        memory_gb=32,
        indices=schedule(manifest),
        stages={
            key: dict(cap=cap, walltime=wall, after=list(PARENTS[key]))
            for key, (cap, wall) in LIMITS.items()
        },
    )
    return dict(plan, plan_sha256=compute.manifest_hash(plan))


def check_plan(plan):
    if plan.get("schema") != "exp022.hpc/v3" or plan.get("repo") != str(REPO):
        raise ValueError("prepare a fresh v3 plan in the frozen checkout")
    code = capture_code(REPO, REPO)
    if code["dirty"] or code != plan["code"]:
        raise ValueError("HPC execution requires the exact frozen plan source")
    runtime(plan["mnist_cache"])
    path = Path(plan["manifest"])
    manifest = compute._checked_bank_manifest(path)
    if plan != build_plan(path, manifest, code, plan["mnist_cache"], plan["backup"]):
        raise ValueError("HPC plan, identity or resource assignment changed")
    return manifest


def prepare(args):
    if args.plan.exists() or args.root.exists():
        raise ValueError("choose a fresh plan and bank working root")
    code = capture_code(REPO, REPO)
    if code["dirty"]:
        raise ValueError("commit execution code before preparing HPC work")
    runtime(args.mnist_cache)
    args.root.mkdir(parents=True)
    subprocess.run(
        [
            sys.executable,
            str(REPO / "experiments/exp022/code/compute.py"),
            "--bank-create",
            str(args.root / "bank"),
            "--execution-origin",
            "slurm-wilkes",
        ],
        cwd=REPO,
        check=True,
    )
    path = args.root / "bank/bank.json"
    manifest = compute._checked_bank_manifest(path)
    backup = os.environ.get("PINGLAB_RERUN_BACKUP")
    plan = build_plan(
        path,
        manifest,
        code,
        args.mnist_cache,
        str(Path(backup).resolve()) if backup else None,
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
        context=dict(
            experiment=recipe.SLUG,
            plan=str(args.plan),
            plan_sha256=plan["plan_sha256"],
            indices=indices,
            previous=previous,
        ),
        runner=subprocess.run,
    )


def review(args):
    plan = load_json(args.plan)
    manifest = check_plan(plan)
    submissions = Path(manifest["bank_root"]) / "submissions"
    receipt = submissions / "0000.json"
    if args.live:
        with operation_lock(submissions):
            return submit(args, plan, plan["indices"], receipt)
    return submit(args, plan, plan["indices"], receipt)


def recover(args):
    plan = load_json(args.plan)
    manifest = check_plan(plan)
    submissions = Path(manifest["bank_root"]) / "submissions"
    with operation_lock(submissions):
        recovery = hpc_recovery.inspect(plan, manifest, submissions)
        print(json.dumps(recovery, indent=2))
        if not recovery["indices"]:
            return
        if args.live:
            hpc_recovery.release_stale(manifest, recovery["locks"])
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
    cmd = [sys.executable, str(REPO / "experiments/exp022/code/compute.py")]
    if stage == "collect":
        if plan.get("backup"):
            os.environ["PINGLAB_RERUN_BACKUP"] = plan["backup"]
        cmd.extend(["--bank-finalize", plan["manifest"]])
    else:
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if index not in plan["indices"][stage]:
            raise ValueError(f"Slurm array index outside frozen {stage} allocation")
        student = stage == "students"
        row = manifest["students" if student else "cells"][index]
        cmd.extend(
            [
                "--bank-train-student" if student else "--bank-train-cell",
                row["name"],
                "--bank",
                plan["manifest"],
            ]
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
