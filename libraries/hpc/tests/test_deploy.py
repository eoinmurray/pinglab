"""Exercise deployment with real Git bundles and a local SSH stand-in."""

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from experiments.exp022.code.evidence import TrainingBank
from libraries.hpc import __main__ as hpc
from libraries.hpc.provenance import (
    Stage,
    describe_trial,
    metadata_hashes,
    trial_summary,
    write_json_atomic,
)


@pytest.fixture
def deployment(tmp_path):
    repo = tmp_path / "source"
    (repo / "experiments/exp999/code").mkdir(parents=True)
    (repo / "experiments/exp999/code/compute.py").write_text("""import hashlib,json
from pathlib import Path
live=Path('experiments/exp999/data/live')
d=live/'compute'
d.mkdir(parents=True,exist_ok=True)
record=dict(id='exp999-fixture-compute',stage='compute',experiment='exp999',depends_on=[])
(d/'run.json').write_text(json.dumps(record))
(d/'details.json').write_text(json.dumps(dict(record,run_id=record['id'])))
(d/'value').write_text('fixture')
(live/'fingerprints.json').write_text(json.dumps(dict(compute=hashlib.sha256((d/'run.json').read_bytes()).hexdigest())))
""")
    (repo / ".gitignore").write_text(
        "experiments/exp*/data/\nexperiments/index.json\nexperiments/.write.lock\nexperiments/.allocations.json\n"
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.com",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repo,
        check=True,
    )
    args = argparse.Namespace(
        experiment="exp999",
        stage="compute",
        host="csd3",
        remote_dir=str(tmp_path / "remote space's" / "deployment"),
        service="SL3",
        walltime="01:00:00",
        cpus=4,
        memory_gb=32,
        gpus=1,
        input=[],
        arguments=["--", "--label", "a value; $(false)"],
        live=False,
        receipt=tmp_path / "receipt.json",
    )
    return repo, args


def local_ssh(monkeypatch, args, *, ambiguous=False):
    actual_run = hpc.run
    observed = []

    def execute(command, **kwargs):
        if command[0] != "ssh":
            return actual_run(command, **kwargs)
        observed.append(command)
        receipt = json.loads(args.receipt.read_text())
        if command[2].startswith("sbatch "):
            assert receipt["status"] == "submitting"
            assert receipt["job_id"] is None
            return subprocess.CompletedProcess(
                command, 0, "unknown\n" if ambiguous else "12345;cluster\n", ""
            )
        assert receipt["status"] == "uploading"
        return actual_run(["bash", "-c", command[2]], **kwargs)

    monkeypatch.setattr(hpc, "run", execute)
    return observed


def test_preview_is_local_and_preserves_arguments(deployment, monkeypatch):
    repo, args = deployment
    actual_run = hpc.run

    def no_remote(command, **kwargs):
        assert command[0] == "git"
        return actual_run(command, **kwargs)

    monkeypatch.setattr(hpc, "run", no_remote)
    result = hpc.deploy(args, repo)
    assert result["arguments"] == args.arguments[1:]
    assert "--qos=gpu2" in result["command"]
    assert not args.receipt.exists()
    assert not Path(args.remote_dir).exists()


def test_live_bundle_preserves_clean_commit_and_receipt(deployment, monkeypatch):
    repo, args = deployment
    args.live = True
    args.dataset_cache = "/shared/data space's/$(false)"
    calls = local_ssh(monkeypatch, args)
    result = hpc.deploy(args, repo)
    checkout = Path(args.remote_dir) / "repo"
    assert result["job_id"] == "12345"
    assert result["status"] == "submitted"
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip()
        == result["commit"]
    )
    assert (
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=checkout, text=True
        )
        == ""
    )
    assert (checkout / "experiments/exp999/code/compute.py").read_bytes() == (
        repo / "experiments/exp999/code/compute.py"
    ).read_bytes()
    script = Path(args.remote_dir, "job.sbatch").read_text()
    assert "worker ../deployment.json" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    environment = subprocess.check_output(
        [
            "bash",
            "-c",
            next(
                line
                for line in script.splitlines()
                if line.startswith("export PINGLAB_DATASET_CACHE=")
            )
            + '; printf "%s" "$PINGLAB_DATASET_CACHE"',
        ],
        text=True,
    )
    assert environment == args.dataset_cache
    import shlex

    command = shlex.split(calls[-1][2])
    assert f"--chdir={checkout}" in command
    assert command[-1] == str(Path(args.remote_dir, "job.sbatch"))
    count = len(calls)
    with pytest.raises(ValueError, match="already attempted"):
        hpc.deploy(args, repo)
    assert len(calls) == count
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    hpc.worker(Path(args.remote_dir) / "deployment.json")
    (checkout / "experiments/exp999/code/compute.py").write_text("changed")
    with pytest.raises(ValueError, match="uncommitted"):
        hpc.worker(Path(args.remote_dir) / "deployment.json")


def test_ambiguous_submission_keeps_receipt_and_blocks_retry(deployment, monkeypatch):
    repo, args = deployment
    args.live = True
    local_ssh(monkeypatch, args, ambiguous=True)
    with pytest.raises(ValueError, match="ambiguous"):
        hpc.deploy(args, repo)
    assert json.loads(args.receipt.read_text())["status"] == "submitting"
    with pytest.raises(ValueError, match="already attempted"):
        hpc.deploy(args, repo)


def test_existing_remote_directory_is_never_overwritten(deployment, monkeypatch):
    repo, args = deployment
    args.live = True
    remote = Path(args.remote_dir)
    remote.mkdir(parents=True)
    (remote / "keep").write_text("original")
    local_ssh(monkeypatch, args)
    with pytest.raises(subprocess.CalledProcessError):
        hpc.deploy(args, repo)
    assert (remote / "keep").read_text() == "original"
    assert json.loads(args.receipt.read_text())["status"] == "uploading"


def test_uncommitted_sources_block_live_before_receipt(deployment):
    repo, args = deployment
    args.live = True
    (repo / "new.py").write_text("uncommitted")
    with pytest.raises(ValueError, match="uncommitted"):
        hpc.deploy(args, repo)
    assert not args.receipt.exists()


@pytest.mark.parametrize(
    "key,value",
    [
        ("experiment", "../exp999"),
        ("remote_dir", "relative"),
        ("host", "-oProxyCommand=bad"),
        ("cpus", 0),
        ("gpus", -1),
        ("walltime", "01:99:00"),
    ],
)
def test_invalid_requests_fail_locally(deployment, key, value):
    repo, args = deployment
    setattr(args, key, value)
    with pytest.raises(ValueError):
        hpc.plan(args, repo)


def test_cpu_plan_uses_sl2_without_gpu_request(deployment):
    repo, args = deployment
    args.gpus = 0
    args.service = "SL2"
    result = hpc.plan(args, repo)
    assert "--qos=gpu1" in result["command"]
    assert not any(arg.startswith("--gres=") for arg in result["command"])
    assert "export SNNLAB_DEVICE=cpu" in hpc.job_script(result)


def test_worker_refuses_login_node(tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    path.write_text("{}")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="allocation"):
        hpc.worker(path)


def deployment_input(repo, stage, *, inputs=None, unit_paths=None):
    directory = repo / "experiments/exp999/data/live" / stage
    details = describe_trial("exp999", stage, {}, inputs or {})
    if unit_paths:
        details["unit_paths"] = unit_paths
    write_json_atomic(directory / "details.json", details)
    write_json_atomic(directory / "run.json", trial_summary(details))
    write_json_atomic(
        directory.parent / "fingerprints.json", metadata_hashes(directory.parent)
    )
    return Stage.select(repo / "experiments", details["run_id"])


@pytest.mark.parametrize("direct_only", [False, True])
def test_live_transfers_validated_input_ancestry(deployment, monkeypatch, direct_only):
    repo, args = deployment
    unit = "tr02/2.5hz/artificial-i/seeds/44"
    compute = deployment_input(repo, "compute", unit_paths={"students/example": unit})
    write_json_atomic(compute.directory / "result.json", {"value": 1})
    write_json_atomic(compute.directory / unit / "result.json", {"value": 3})
    analyse = deployment_input(repo, "analyse", inputs={"compute": compute})
    write_json_atomic(analyse.directory / "numbers.json", {"value": 2})
    args.input = [analyse.run_id]
    args.direct_inputs_only = direct_only
    args.live = True
    local_ssh(monkeypatch, args)
    hpc.deploy(args, repo)
    remote_store = Path(args.remote_dir) / "repo/experiments"
    if direct_only:
        assert not (remote_store / "exp999/data/live/compute").exists()
    else:
        restored = TrainingBank.select(remote_store, compute.run_id)
        assert restored.unit("students", "example") == restored.directory / unit
        assert json.loads(
            restored.file("students/example/result.json").read_text()
        ) == {"value": 3}
    for identity in (
        [analyse.run_id] if direct_only else [compute.run_id, analyse.run_id]
    ):
        original = Stage.select(repo / "experiments", identity)
        restored = Stage.select(remote_store, identity, reference=original.reference)
        assert restored.reference == original.reference
        assert (restored.directory / "run.json").read_bytes() == (
            original.directory / "run.json"
        ).read_bytes()


def test_corrupt_input_blocks_upload_before_receipt(deployment, monkeypatch):
    repo, args = deployment
    compute = deployment_input(repo, "compute")
    write_json_atomic(compute.directory / "result.json", {"value": 1})
    (compute.directory / "run.json").write_text('{"id": "invalid"}\n')
    args.input = [compute.run_id]
    args.live = True
    with pytest.raises(ValueError):
        hpc.deploy(args, repo)
    assert not args.receipt.exists()
    assert not Path(args.remote_dir).exists()


def test_worker_uses_normal_stage_command(deployment, monkeypatch):
    repo, args = deployment
    args.live = True
    local_ssh(monkeypatch, args)
    hpc.deploy(args, repo)
    checkout = Path(args.remote_dir) / "repo"
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    hpc.worker(Path(args.remote_dir) / "deployment.json")


def test_reused_environment_is_lock_checked_without_installation(deployment):
    import sys

    repo, args = deployment
    (repo / "uv.lock").write_text("fixture lock")
    environment = repo.parent / "old repo's/.venv"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").symlink_to(sys.executable)
    lock = environment.parent / "uv.lock"
    lock.write_text("fixture lock")
    args.environment = str(environment)
    payload = hpc.plan(args, repo)
    script = hpc.job_script(payload)
    assert "uv sync" not in script
    assert "uv pip check" in script
    assert "environment lock differs" in script
    assert "export PYTHONPATH=" in script
    assert payload["environment_lock_sha256"] == hpc.file_sha256(repo / "uv.lock")
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    check = next(line for line in script.splitlines() if " -c " in line)
    subprocess.run(["bash", "-c", check], check=True)
    lock.write_text("changed lock")
    assert subprocess.run(["bash", "-c", check], capture_output=True).returncode != 0
    args.environment = "relative/.venv"
    with pytest.raises(ValueError, match="environment"):
        hpc.plan(args, repo)


def test_collect_incomplete_retry_and_late(deployment, monkeypatch):
    repo, args = deployment
    args.live = True
    local_ssh(monkeypatch, args)
    hpc.deploy(args, repo)
    transfer = Path(args.remote_dir)
    monkeypatch.chdir(transfer / "repo")
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    hpc.worker(transfer / "deployment.json")
    relative = Path("experiments/exp999/data/live/compute/value")
    saved = args.receipt.read_bytes()
    remote = transfer / "repo" / relative
    remote.write_text("f")
    with pytest.raises(ValueError, match="Incomplete"):
        hpc.collect(args.receipt, transfer, repo)
    assert not (repo / relative).exists()
    remote.write_text("fixture")
    hpc.collect(args.receipt, transfer, repo)
    hpc.collect(args.receipt, transfer, repo)
    assert (repo / relative).read_text() == "fixture"
    args.receipt.write_bytes(saved)
    with pytest.raises(ValueError, match="changed since"):
        hpc.collect(args.receipt, transfer, repo)
