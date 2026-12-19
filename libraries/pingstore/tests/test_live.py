"""Use small text fixtures only, without invoking scientific stages."""

import shutil

import pytest
from pingstore import live
from pingstore.cli import main
from pingstore.core import Store


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "capture_code", lambda repo: {})
    root = tmp_path / "experiments"
    slot = live.workspace(root, "exp183")
    with live.live_stage(
        tmp_path, "exp183", "compute", configuration={"seed": 1}
    ) as run:
        (run.export / "raw").write_text("one")
    compute = live.read_stage(slot, "compute")
    with live.live_stage(
        tmp_path, "exp183", "analyse", configuration={}, compute=compute
    ) as run:
        (run.export / "result").write_text("derived")
    return root, slot


def test_replace_and_restore(pair):
    root, slot = pair
    initial = live.verify(slot)
    compute = live.read_stage(slot, "compute")
    assert main(["--root", str(root), "archive", "exp183", "baseline"]) == 0
    assert Store(root).list() == []
    with pytest.raises(ValueError, match="already exists"):
        live.snapshot(root, "exp183", "baseline")
    with live.live_stage(root.parent, "exp183", "compute", configuration={}) as run:
        (run.export / "raw").write_text("two")
    assert set(live.verify(slot)) == {"compute"}
    assert not (slot / "analyse").exists()
    with (
        pytest.raises(ValueError, match="stale"),
        live.live_stage(
            root.parent, "exp183", "analyse", configuration={}, compute=compute
        ),
    ):
        pytest.fail()
    assert main(["--root", str(root), "restore", "exp183", "baseline"]) == 0
    assert live.verify(slot) == initial
    assert live.verify(slot.parent / "archive/baseline") == initial


@pytest.mark.parametrize("stage", ["compute", "analyse"])
def test_failed_stage_preserves_pair(pair, stage):
    root, slot = pair
    initial = live.verify(slot)
    compute = live.read_stage(slot, "compute") if stage == "analyse" else None
    with (
        pytest.raises(RuntimeError),
        live.live_stage(
            root.parent, "exp183", stage, configuration={}, compute=compute
        ) as run,
    ):
        (run.export / "partial").touch()
        raise RuntimeError
    assert live.verify(slot) == initial


def test_refuse_tampering(pair):
    root, slot = pair
    with pytest.raises(ValueError):
        live.snapshot(root, "exp183", "../live")
    with pytest.raises(ValueError, match="invalid archive name"):
        live.snapshot(root, "exp183", "run017")
    (slot / "compute/export/raw").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        live.snapshot(root, "exp183", "bad")


@pytest.mark.skipif(not shutil.which("rclone"), reason="requires rclone")
def test_backup_local_remote(pair):
    root, slot = pair
    destination = f":local:{root.parent}/backup"
    initial = live.snapshot(root, "exp183", "baseline")
    for _ in range(2):
        assert live.backup_workspace(root, "exp183", destination) == [
            "live",
            "archive/baseline",
        ]
    other = root.parent / "download"
    assert live.recover_workspace(other, "exp183", destination) == initial
    assert live.recover_workspace(other, "exp183", destination, "baseline") == initial


def test_migration_preserves_original_and_refuses_overwrite(pair):
    from pingstore.core import load_json, write_json_atomic

    root, slot = pair
    original = slot.parent / "run017"
    slot.rename(original)
    for stage in ("compute", "analyse"):
        identity = f"exp183-run017-{stage}"
        record = load_json(original / stage / "run.json")
        details = load_json(original / stage / "details.json")
        record["id"] = details["run_id"] = identity
        if stage == "analyse":
            record["depends_on"] = ["exp183-run017-compute"]
            details["inputs"]["compute"]["run_id"] = "exp183-run017-compute"
        write_json_atomic(original / stage / "run.json", record)
        write_json_atomic(original / stage / "details.json", details)
    expected = live.fingerprints(original)
    assert live.migrate_live(root, "exp183", "run017") == expected
    assert live.verify(slot) == live.fingerprints(original)
    with pytest.raises(ValueError, match="already exists"):
        live.migrate_live(root, "exp183", "run017")


def test_failed_exchange_preserves_previous_workspace(pair, monkeypatch):
    root, slot = pair
    initial = live.verify(slot)

    def fail(*args):
        raise OSError("filesystem failed")

    monkeypatch.setattr(live, "_publish", fail)
    with (
        pytest.raises(OSError, match="filesystem failed"),
        live.live_stage(root.parent, "exp183", "compute", configuration={}) as run,
    ):
        (run.export / "raw").write_text("replacement")
    assert live.verify(slot) == initial


@pytest.mark.parametrize("existing", ["code", "data/live", "data/archive/baseline"])
def test_legacy_writers_cannot_recreate_run_directories(tmp_path, existing):
    from pingstore.core import PingstoreError, reserve_stage, stage_run
    from pingstore.grouped import migrate_grouped

    root = tmp_path / "experiments"
    experiment = root / "exp183"
    (experiment / existing).mkdir(parents=True)
    before = set(experiment.rglob("*"))
    with pytest.raises(PingstoreError, match="only data/live"):
        reserve_stage(root, "exp183", "compute")
    with pytest.raises(PingstoreError, match="only data/live"):
        migrate_grouped(root, "exp183", apply=True)
    with (
        pytest.raises(PingstoreError, match="only data/live"),
        stage_run(tmp_path, "exp183", "compute"),
    ):
        pytest.fail()
    for identity in ("exp183-run017-compute", "exp183-r017-compute"):
        with (
            pytest.raises(PingstoreError, match="only data/live"),
            Store(root).create("exp183", identity=identity, stage="compute"),
        ):
            pytest.fail()
    assert set(experiment.rglob("*")) == before
    assert not (root / ".allocations.json").exists()
