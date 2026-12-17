"""Prepare and review one exp038 Slurm run; submission requires --live.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

from pingstore.core import run_root

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]
from experiments.exp038.code import recipe
from experiments.exp038.code.custom import evidence, inputs
from hpc.slurm_submit import submit_pipeline
from pingstore.library import (
    PingstoreError,
    capture_code,
    load_json,
    reserve_stage,
    stage_reservation,
    write_json_atomic,
)

STAGES = ("compute", "analyse", "present")


def check_plan(plan):
    if plan.get("schema") != "exp038.hpc/v1" or plan.get("repo") != str(REPO):
        raise PingstoreError("plan belongs to another schema or checkout")
    code = capture_code(REPO, REPO)
    if code.get("code_dirty") or code != plan["code"]:
        raise PingstoreError("HPC execution requires the exact frozen plan source")
    cfg = recipe.configuration(smoke=plan["profile"] == "smoke")
    if plan["recipe"] != cfg or plan.get("work_items") != recipe.jobs(cfg):
        raise PingstoreError("HPC recipe or work items changed")
    source = inputs.source(
        REPO,
        plan["bank"]["run_id"],
        "compute",
        experiment="exp022",
        reference=plan["bank"],
    )
    contract = evidence.training_contract(source.export)
    evidence.histories(source.export, contract)
    if not (Path(plan["mnist_cache"]) / "MNIST/raw/t10k-images-idx3-ubyte").is_file():
        raise PingstoreError("persistent MNIST cache is missing")
    return source


def prepare(args):
    if args.plan.exists():
        raise PingstoreError("plan already exists; review it instead of overwriting")
    code = capture_code(REPO, REPO)
    if code.get("code_dirty"):
        raise PingstoreError("commit execution code before preparing HPC work")
    source = inputs.source(REPO, args.source, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=args.profile == "smoke")
    plan = {
        "schema": "exp038.hpc/v1",
        "repo": str(REPO),
        "code": code,
        "bank": source.reference,
        "profile": args.profile,
        "recipe": cfg,
        "work_items": recipe.jobs(cfg),
        "account": args.account,
        "cpu_account": args.cpu_account,
        "partition": "ampere",
        "cpu_partition": "icelake",
        "mnist_cache": str(args.mnist_cache.resolve()),
        "walltime": args.walltime,
        "cpus": 4,
        "memory_gb": 32,
    }
    check_plan(plan)
    identities = {
        stage: reserve_stage(REPO / "experiments", recipe.SLUG, stage, origin="slurm")
        for stage in STAGES
    }
    plan["runs"] = identities
    for _stage, identity in identities.items():
        path = (run_root(REPO / "experiments", identity).with_name(f".{identity}.tmp") / ".reservation.json")
        record = load_json(path)
        record["inputs"] = {"bank": source.reference}
        write_json_atomic(path, record)
    write_json_atomic(args.plan, plan)
    print(json.dumps(plan, indent=2))


def command(plan, path, stage, dependency=None):
    logs = path.parent / "logs"
    args = [
        "sbatch",
        "--parsable",
        f"--account={plan['account'] if stage == 'compute' else plan['cpu_account']}",
        f"--partition={plan['partition'] if stage == 'compute' else plan['cpu_partition']}",
        "--nodes=1",
        f"--job-name=exp038-{stage}",
        f"--time={plan['walltime'] if stage == 'compute' else '00:30:00'}",
        f"--cpus-per-task={plan['cpus']}",
        f"--mem={plan['memory_gb']}G",
        f"--output={logs}/%x-%A.out",
        f"--error={logs}/%x-%A.err",
        "--export=NONE",
        f"--chdir={REPO}",
    ]
    if stage == "compute":
        args += ["--gres=gpu:1"]
    if dependency:
        args += [f"--dependency=afterok:{dependency}"]
    args += [
        str(REPO / "libraries/hpc/slurm-stage.sbatch"),
        str(path),
        stage,
        str(REPO),
        "gpu" if stage == "compute" else "cpu",
        recipe.SLUG,
    ]
    return args


def review(args):
    plan = load_json(args.plan)
    check_plan(plan)
    for stage, identity in plan["runs"].items():
        reservation = stage_reservation(run_root(REPO / "experiments", identity).with_name(f".{identity}.tmp"))
        if reservation["stage"] != stage or reservation.get("inputs") != {
            "bank": plan["bank"]
        }:
            raise PingstoreError("reservation differs from reviewed plan")
    receipt = args.plan.with_suffix(".submitted.json")
    if args.live or args.test_only:
        (args.plan.parent / "logs").mkdir(exist_ok=True)
    submit_pipeline(
        steps=STAGES,
        command_for=lambda stage, dependency: command(
            plan, args.plan, stage, dependency
        ),
        receipt=receipt,
        live=args.live,
        test_only=args.test_only,
        context={"experiment": recipe.SLUG, "plan": str(args.plan)},
        runner=subprocess.run,
    )


def worker(args):
    plan = load_json(args.plan)
    check_plan(plan)
    os.environ["PINGLAB_SMOKE"] = "1" if plan["profile"] == "smoke" else "0"
    from experiments.exp038.code import analyse, compute, present

    ids = plan["runs"]
    if args.stage == "compute":
        import torch

        if not torch.cuda.is_available():
            raise PingstoreError("HPC compute requires a visible CUDA GPU")
        compute.compute(plan["bank"]["run_id"], run_id=ids["compute"])
    elif args.stage == "analyse":
        analyse.analyse(ids["compute"], run_id=ids["analyse"])
    else:
        present.present(ids["analyse"], run_id=ids["present"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--account", required=True)
    p.add_argument("--cpu-account", required=True)
    p.add_argument("--mnist-cache", type=Path, required=True)
    p.add_argument("--profile", choices=("smoke", "production"), default="production")
    p.add_argument("--walltime", default="02:00:00")
    p = sub.add_parser("review")
    p.add_argument("plan", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--test-only", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("plan", type=Path)
    p.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    try:
        {"prepare": prepare, "review": review, "worker": worker}[args.action](args)
    except (PingstoreError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"exp038 HPC: {exc}\n")


if __name__ == "__main__":
    main()
