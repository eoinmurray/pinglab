import subprocess

import pytest

from libraries.hpc.provenance import load_json
from libraries.hpc.slurm_submit import submit_pipeline


def test_receipt_precedes_submission_and_blocks_repeat(tmp_path):
    receipt = tmp_path / "submitted.json"
    observed = []

    def runner(command, **_kwargs):
        observed.append(load_json(receipt)["status"])
        return subprocess.CompletedProcess(command, 0, "12345\n", "")

    jobs = submit_pipeline(
        steps=("compute",),
        command_for=lambda _step, _dependency: ["sbatch", "worker.sbatch"],
        receipt=receipt,
        live=True,
        test_only=False,
        context={"experiment": "fixture"},
        runner=runner,
    )
    assert observed == ["submitting"]
    assert jobs == {"compute": "12345"}
    assert load_json(receipt)["status"] == "submitted"
    with pytest.raises(ValueError, match="already attempted"):
        submit_pipeline(
            steps=("compute",),
            command_for=lambda _step, _dependency: ["sbatch", "worker.sbatch"],
            receipt=receipt,
            live=True,
            test_only=False,
            runner=runner,
        )


def test_dry_run_does_not_write_or_contact_scheduler(tmp_path):
    receipt = tmp_path / "absent" / "submitted.json"

    def fail(*_args, **_kwargs):
        raise AssertionError("dry run contacted scheduler")

    assert (
        submit_pipeline(
            steps=("compute", "collect"),
            command_for=lambda step, dependency: ["sbatch", step, str(dependency)],
            receipt=receipt,
            live=False,
            test_only=False,
            runner=fail,
        )
        == {}
    )
    assert not receipt.exists()
    assert not receipt.parent.exists()


def test_named_dependencies_preview_and_submit(tmp_path, capsys):
    receipt = tmp_path / "receipt.json"
    commands = []

    def submit(live=False, test_only=False):
        def runner(command, **_kwargs):
            if live:
                assert load_json(receipt)["commands"][command[1]] == command
            commands.append(command)
            return subprocess.CompletedProcess(
                command, 0, f"{100 + len(commands)};cluster\n", ""
            )

        return submit_pipeline(
            steps=("a", "b", "c", "d", "collect"),
            prerequisites={
                "a": (),
                "b": (),
                "c": (),
                "d": ("b",),
                "collect": ("a", "b", "c", "d"),
            },
            command_for=lambda step, dep: (
                ["sbatch", step] + ([f"--dependency=afterok:{dep}"] if dep else [])
            ),
            receipt=receipt,
            live=live,
            test_only=test_only,
            runner=runner,
        )

    submit()
    assert "afterok:<a>:<b>:<c>:<d>" in capsys.readouterr().out
    assert not commands
    submit(test_only=True)
    assert all(c[1] == "--test-only" and len(c) == 3 for c in commands)
    assert not receipt.exists()
    commands.clear()
    submit(live=True)
    assert commands[:3] == [["sbatch", name] for name in "abc"]
    assert commands[3][-1] == "--dependency=afterok:102"
    assert commands[4][-1] == "--dependency=afterok:101:102:103:104"


def test_interrupted_submission_keeps_exact_intent(tmp_path):
    receipt = tmp_path / "receipt.json"

    def runner(command, **_kwargs):
        return subprocess.CompletedProcess(
            command, 0, "20" if command[1] == "a" else "lost", ""
        )

    with pytest.raises(ValueError, match="ambiguous"):
        submit_pipeline(
            steps=("a", "b", "c"),
            command_for=lambda s, d: ["sbatch", s, str(d)],
            live=True,
            test_only=False,
            receipt=receipt,
            runner=runner,
        )
    pending = load_json(receipt)
    assert pending["jobs"] == {"a": "20"}
    assert pending["commands"]["b"][-1] == "20"
    assert "c" not in pending["commands"]


def test_invalid_dependency_is_refused_before_sbatch(tmp_path):
    receipt = tmp_path / "receipt.json"
    with pytest.raises(ValueError, match="unresolved"):
        submit_pipeline(
            steps=["a", "b"],
            prerequisites={"a": ["b"], "b": []},
            command_for=lambda *_: pytest.fail("invalid graph"),
            receipt=receipt,
            live=True,
            test_only=False,
        )
    assert not receipt.exists()
