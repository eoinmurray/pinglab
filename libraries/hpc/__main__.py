"""Deploy frozen experiment sources to CSD3 and submit one explicit stage.

Run ``uv run python -m libraries.hpc deploy --help`` for the public interface.
Deployment previews are local; only --live uploads sources and submits Slurm
work. Receipts retain uncertain submissions for manual scheduler reconciliation.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from libraries.hpc.provenance import (
    EXP022_RUN_SCHEMA,
    Stage,
    experiment_dir,
    file_sha256,
    load_json,
    metadata_hashes,
    replacement,
    write_json_atomic,
)

REPO = Path(__file__).resolve().parents[2]


def run(command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def source_inputs(root, identities, *, include_ancestry=True):
    """Authenticate selected inputs and their complete, explicit ancestry."""
    sources, active = {}, set()

    def visit(identity, reference=None):
        if identity in active:
            raise ValueError("cycle in source ancestry")
        source = Stage.select(root, identity, reference=reference)
        identity = source.run_id
        if identity in sources:
            if source.reference != sources[identity].reference:
                raise ValueError("conflicting input references")
            return
        active.add(identity)
        for upstream in source.record["depends_on"] if include_ancestry else ():
            visit(upstream)
        active.remove(identity)
        sources[identity] = source

    for identity in identities:
        visit(identity)
    return sources


def plan(args, repo=REPO):
    """Resolve a shell-safe remote deployment without contacting CSD3."""
    if not re.fullmatch(r"exp[0-9]{3,}", args.experiment):
        raise ValueError("experiment must be an expXXX identifier")
    entrypoint = (
        (
            experiment_dir(repo / "experiments", args.experiment)
            / "code"
            / f"{args.stage}.py"
        )
        .relative_to(repo)
        .as_posix()
    )
    if not (repo / entrypoint).is_file():
        raise ValueError(f"missing entrypoint: {entrypoint}")
    remote = PurePosixPath(args.remote_dir)
    if not remote.is_absolute() or ".." in remote.parts or str(remote) == "/":
        raise ValueError("--remote-dir must be an absolute, new deployment directory")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", args.host):
        raise ValueError("invalid SSH host")
    if args.cpus < 1 or args.memory_gb < 1 or args.gpus < 0:
        raise ValueError("cpus/memory must be positive and gpus nonnegative")
    if not re.fullmatch(r"(?:[0-9]+-)?[0-9]+:[0-5][0-9]:[0-5][0-9]", args.walltime):
        raise ValueError("walltime must be [days-]hours:minutes:seconds")
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    environment = getattr(args, "environment", None)
    if environment:
        path = PurePosixPath(environment)
        if not path.is_absolute() or ".." in path.parts or str(path) == "/":
            raise ValueError("environment must be an absolute existing virtualenv path")
    commit = run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    account, qos = {
        "SL2": ("OLEARY-SL2-GPU", "gpu1"),
        "SL3": ("OLEARY-SL3-GPU", "gpu2"),
    }[args.service]
    command = [
        "sbatch",
        "--parsable",
        f"--account={account}",
        "--partition=ampere",
        f"--qos={qos}",
        "--nodes=1",
        "--ntasks=1",
        f"--job-name={args.experiment}-{args.stage}",
        f"--time={args.walltime}",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.memory_gb}G",
        "--export=NONE",
        f"--chdir={remote / 'repo'}",
        f"--output={remote}/logs/%x-%j.out",
        f"--error={remote}/logs/%x-%j.err",
    ]
    if args.gpus:
        command.append(f"--gres=gpu:{args.gpus}")
    command.append(str(remote / "job.sbatch"))
    return dict(
        schema="pinglab.hpc-deployment/v1",
        host=args.host,
        remote_dir=str(remote),
        commit=commit,
        experiment=args.experiment,
        stage=args.stage,
        entrypoint=entrypoint,
        arguments=arguments,
        cpus=args.cpus,
        gpus=args.gpus,
        inputs=args.input,
        include_input_ancestry=not getattr(args, "direct_inputs_only", False),
        dataset_cache=getattr(args, "dataset_cache", None),
        environment=environment,
        environment_lock_sha256=file_sha256(repo / "uv.lock") if environment else None,
        command=command,
    )


def job_script(payload):
    """Install locked dependencies and execute only inside the allocation."""
    directory = shlex.quote(payload["remote_dir"] + "/repo")
    dataset_environment = ""
    if payload.get("dataset_cache"):
        dataset_environment = (
            "export PINGLAB_DATASET_CACHE="
            + shlex.quote(payload["dataset_cache"])
            + "\n"
        )
    launch = "uv sync --frozen\nexec .venv/bin/python -m libraries.hpc worker ../deployment.json"
    if environment := payload.get("environment"):
        python = shlex.quote(str(PurePosixPath(environment) / "bin/python"))
        lock = shlex.quote(str(PurePosixPath(environment).parent / "uv.lock"))
        check = shlex.quote(
            "import hashlib,sys; assert hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest() == sys.argv[2], 'environment lock differs from deployment'"
        )
        launch = (
            f"{python} -c {check} {lock} {shlex.quote(payload['environment_lock_sha256'])}\n"
            f"uv pip check --python {python}\n"
            f'export PYTHONPATH="$PWD:$PWD/libraries${{PYTHONPATH:+:$PYTHONPATH}}"\n'
            f"exec {python} -m libraries.hpc worker ../deployment.json"
        )
    return f"""#!/bin/bash
set -euo pipefail
cd {directory}
source libraries/hpc/load-wilkes-modules.sh
export SLURM_EXPORT_ENV=ALL
export OMP_NUM_THREADS={payload["cpus"]}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export SNNLAB_DEVICE={"cuda" if payload["gpus"] else "cpu"}
export PINGLAB_NO_SYNC=1
export PATH="$HOME/.local/bin:$PATH"
{dataset_environment}{launch}
"""


def deploy(args, repo=REPO):
    payload = plan(args, repo)
    print(json.dumps(payload, indent=2), flush=True)
    if not args.live:
        print(
            "Preview only. No upload or jobs submitted. Commit all deployment sources before --live."
        )
        return payload
    # Include untracked files in this check: a new experiment omitted from a
    # committed snapshot would otherwise silently disappear during deployment.
    dirty = run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=repo,
        capture_output=True,
        text=True,
    ).stdout
    if dirty:
        raise ValueError(
            "commit deployment sources first; the checkout has uncommitted changes"
        )
    if args.receipt.exists():
        raise ValueError(
            "deployment already attempted; inspect receipt and Slurm before recovery"
        )
    sources = source_inputs(
        repo / "experiments",
        args.input,
        include_ancestry=payload["include_input_ancestry"],
    )
    payload["input_refs"] = [source.reference for source in sources.values()]
    payload["previous"] = generation(
        experiment_dir(repo / "experiments", args.experiment) / "data/live"
    )
    payload["selectors"] = {
        key: Stage.select(repo / "experiments", key).reference for key in args.input
    }
    for ref in payload["selectors"].values():
        if ref["run_id"] not in sources:
            raise ValueError("Input changed before dispatch")
    with tempfile.TemporaryDirectory(prefix="pinglab-hpc-") as temporary:
        staging = Path(temporary)
        run(
            ["git", "bundle", "create", str(staging / "source.bundle"), "HEAD"],
            cwd=repo,
        )
        (staging / "deployment.json").write_text(json.dumps(payload, indent=2) + "\n")
        (staging / "job.sbatch").write_text(job_script(payload))
        archive = staging / "upload.tar"
        with tarfile.open(archive, "w") as tar:
            for name in ("source.bundle", "deployment.json", "job.sbatch"):
                tar.add(staging / name, arcname=name)
            for source in sources.values():
                tar.add(
                    source.directory,
                    arcname=f"inputs/{source.directory.relative_to(repo / 'experiments').as_posix()}",
                )
        for source in sources.values():
            source.check_unchanged()
        directory = shlex.quote(payload["remote_dir"])
        parent = shlex.quote(str(PurePosixPath(payload["remote_dir"]).parent))
        # mkdir without -p claims a fresh destination; never overwrite a checkout.
        upload = (
            f"mkdir -p {parent} && mkdir {directory} && cd {directory} && tar -xf -"
        )
        receipt = dict(payload, status="uploading", job_id=None)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also prevents two local invocations racing to submit.
        with args.receipt.open("x") as handle:
            json.dump(receipt, handle, indent=2)
        with archive.open("rb") as handle:
            run(["ssh", payload["host"], upload], stdin=handle)
        setup = (
            f"cd {directory} && git clone source.bundle repo && "
            f"git -C repo checkout --detach {shlex.quote(payload['commit'])} && "
            "mkdir logs && "
            "if test -d inputs; then cp -R inputs/. repo/experiments/; fi"
        )
        checkout = payload["remote_dir"] + "/repo"
        run(["ssh", payload["host"], setup])
        command = payload["command"]
        receipt.update(status="submitting", command=command, checkout=checkout)
        write_json_atomic(args.receipt, receipt)
        result = run(
            ["ssh", payload["host"], shlex.join(command)],
            capture_output=True,
            text=True,
        )
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise ValueError(
                "ambiguous sbatch response; inspect receipt and scheduler before recovery"
            )
        receipt.update(status="submitted", job_id=job_id)
        write_json_atomic(args.receipt, receipt)
        print(
            f"Submitted {job_id}; receipt: {args.receipt}; outputs: {checkout}/experiments",
            flush=True,
        )
        return receipt


def worker(path):
    payload = load_json(path)
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("worker requires a Slurm allocation")
    commit = run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if commit != payload["commit"]:
        raise ValueError("deployed commit differs from submission")
    dirty = run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
    if dirty:
        raise ValueError("deployed checkout has uncommitted changes")
    for reference in payload["input_refs"]:
        Stage.select(Path("experiments"), reference["run_id"], reference=reference)
    live = Path(payload["entrypoint"]).parents[1] / "data/live"
    before = generation(live)
    run([sys.executable, payload["entrypoint"], *payload["arguments"]])
    stage = payload["stage"]
    result = generation(live)
    if result.get(stage) == before.get(stage):
        raise ValueError("No new stage result")
    completion = dict(
        job_id=os.environ["SLURM_JOB_ID"],
        commit=commit,
        experiment=payload["experiment"],
        stage=stage,
        generation=result,
        files=inventory(live),
    )
    if payload["experiment"] == "exp022":
        completion["stage_sha256"] = metadata_hashes(live)
    write_json_atomic(path.parent / "completion.json", completion)


def generation(live):
    return {
        stage: Stage.read(live / stage).run_id
        for stage in ("compute", "analyse")
        if (live / stage).exists()
    }


def inventory(live):
    files = {}
    for file in live.rglob("*"):
        if file.is_symlink():
            raise ValueError("Unexpected symbolic link")
        if file.is_file():
            files[file.relative_to(live).as_posix()] = file.stat().st_size
    return files


def collect(receipt, directory, repo=REPO):
    """Import a completed Slurm transfer only into its original local generation."""
    job = load_json(receipt)
    if job["status"] == "collected":
        return
    marker = load_json(directory / "completion.json")
    if job["status"] != "submitted" or any(
        marker[key] != job[key] for key in ("job_id", "commit", "experiment", "stage")
    ):
        raise ValueError("Wrong deployment")
    experiment = job["experiment"]
    if not re.fullmatch("exp[0-9]{3}", experiment):
        raise ValueError("Invalid experiment")
    relative = (
        experiment_dir(repo / "experiments", experiment).relative_to(repo) / "data/live"
    )
    source = directory / "repo" / relative
    target = repo / relative
    with replacement(target) as candidate:
        if generation(target) != job["previous"]:
            raise ValueError("Local results changed since dispatch")
        if inventory(source) != marker["files"]:
            raise ValueError("Incomplete transfer")
        shutil.copytree(source, candidate, dirs_exist_ok=True, symlinks=True)
        if (
            inventory(candidate) != marker["files"]
            or generation(candidate) != marker["generation"]
        ):
            raise ValueError("Transfer changed during collection")
        stage = job["stage"]
        result = Stage.read(candidate / stage)
        if result.record["experiment"] != experiment or result.record["stage"] != stage:
            raise ValueError("Wrong stage")
        compute = result
        if stage == "analyse":
            compute = Stage.read(candidate / "compute")
            if compute.run_id not in result.record["depends_on"]:
                raise ValueError("Mismatched analysis")
        elif (candidate / "analyse").exists():
            analysis = Stage.read(candidate / "analyse")
            if result.run_id not in analysis.record["depends_on"]:
                raise ValueError("Stale analysis")
        if (
            experiment == "exp022"
            and compute.record.get("schema") == EXP022_RUN_SCHEMA
            and "metadata_sha256" in compute.record
        ):
            from experiments.exp022.code.evidence import verify_training_stage

            if marker.get("stage_sha256") != metadata_hashes(candidate):
                raise ValueError("Inconsistent exp022 stage metadata")
            verify_training_stage(compute)
        elif load_json(candidate / "fingerprints.json") != metadata_hashes(candidate):
            raise ValueError("Inconsistent stage metadata")
        for selector, ref in job["selectors"].items():
            Stage.select(repo / "experiments", selector, reference=ref)
    write_json_atomic(receipt, dict(job, status="collected"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser(
        "deploy", help="preview or upload and submit an experiment", allow_abbrev=False
    )
    launch.add_argument("--experiment", required=True)
    launch.add_argument("--stage", choices=("compute", "analyse"), default="compute")
    launch.add_argument("--host", default="csd3")
    launch.add_argument(
        "--remote-dir", required=True, help="new absolute deployment directory on CSD3"
    )
    launch.add_argument("--service", choices=("SL2", "SL3"), default="SL3")
    launch.add_argument("--walltime", required=True)
    launch.add_argument("--cpus", type=int, default=4)
    launch.add_argument("--memory-gb", type=int, default=32)
    launch.add_argument("--gpus", type=int, default=1)
    launch.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="RUN_ID",
        help="transfer a validated local run and its ancestry; repeatable",
    )
    launch.add_argument(
        "--receipt", type=Path, default=REPO / ".scratch/hpc-deployment.json"
    )
    launch.add_argument(
        "--direct-inputs-only",
        action="store_true",
        help="transfer complete named runs without copying their provenance ancestors",
    )
    launch.add_argument(
        "--environment",
        help="reuse an existing locked virtualenv; never sync or copy it",
    )
    launch.add_argument("--live", action="store_true")
    launch.add_argument(
        "--dataset-cache", help="existing dataset cache path on the compute nodes"
    )
    launch.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="experiment arguments after --"
    )
    receive = commands.add_parser("collect", help="collect a transferred deployment")
    receive.add_argument("--receipt", type=Path, required=True)
    receive.add_argument("--directory", type=Path, required=True)
    execute = commands.add_parser("worker", help=argparse.SUPPRESS)
    execute.add_argument("plan", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "worker":
            worker(args.plan)
        elif args.action == "collect":
            collect(args.receipt, args.directory)
        else:
            deploy(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"HPC: {exc}\n")


if __name__ == "__main__":
    main()
