"""Grouped stage identity, immutable reruns and byte-preserving migration."""

import json

import pytest
from pingstore import core
from pingstore.core import (
    PingstoreError,
    Store,
    run_reference,
    run_root,
    source_run,
    stage_run,
)
from pingstore.grouped import migrate_grouped


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "capture_code", lambda *a: {"git_commit": "fixture"})
    return tmp_path


def test_analysis_joins_compute_then_reruns_without_copying(repo):
    root = repo / "experiments"
    with stage_run(repo, "exp001", "compute") as compute:
        (compute.export / "raw.bin").write_bytes(b"raw evidence")
    source = source_run(root, compute.run_id)
    with stage_run(repo, "exp001", "analyse", inputs={"compute": source}) as first:
        (first.export / "summary.json").write_text('{"mean": 1}')
    with stage_run(repo, "exp001", "analyse", inputs={"compute": source}) as second:
        (second.export / "summary.json").write_text('{"mean": 2}')
    assert compute.directory == root / "exp001/data/run001/compute"
    assert first.directory == root / "exp001/data/run001/analyse"
    assert second.directory == root / "exp001/data/run002/analyse"
    assert not (second.directory.parent / "compute").exists()
    assert run_reference(first.run_id) == "exp001/run001/analyse"
    assert source_run(root, "exp001/run001/analyse").run_id == first.run_id
    assert Store(root).get(second.run_id).record["depends_on"] == [source.run_id]
    assert not list(second.directory.rglob("raw.bin"))


def test_deleted_and_failed_allocations_are_not_reused(repo):
    root = repo / "experiments"
    with stage_run(repo, "exp001", "compute") as first:
        pass
    Store(root).delete([first.run_id])
    assert not (root / "exp001/data/run001").exists()
    with pytest.raises((FileExistsError, PingstoreError)):
        core.reserve_stage(root, "exp001", "compute", group="run001")
    with pytest.raises(RuntimeError), stage_run(repo, "exp001", "compute"):
        raise RuntimeError("failed attempt")
    with stage_run(repo, "exp001", "compute") as third:
        pass
    assert third.directory.parent.name == "run003"
    assert len(Store(root).list()) == 1


def test_explicit_reservation_accepts_readable_reference(repo):
    root = repo / "experiments"
    identity = core.reserve_stage(root, "exp001", "compute")
    with stage_run(repo, "exp001", "compute", run_id=run_reference(identity)) as run:
        pass
    assert run.run_id == identity
    assert Store(root).get(run_reference(identity)).directory == run.directory


def test_analysis_can_reference_multiple_experiments(repo):
    root = repo / "experiments"
    with stage_run(repo, "exp001", "compute") as first:
        pass
    with stage_run(repo, "exp002", "compute") as other:
        pass
    sources = {"a": source_run(root, first.run_id), "b": source_run(root, other.run_id)}
    with stage_run(repo, "exp001", "analyse", inputs=sources) as analysis:
        pass
    assert Store(root).get(analysis.run_id).record["depends_on"] == [
        first.run_id,
        other.run_id,
    ]
    with pytest.raises(PingstoreError, match="prefix"):
        run_root(root, "exp001/run001/analyse", experiment="exp002")


def legacy(repo):
    root = repo / "experiments"
    store = Store(root)
    with store.create("exp001", identity="exp001-r001-compute", stage="compute") as run:
        core.initialize_layout(run.directory)
        (run.export / "raw.bin").write_bytes(b"unchanged payload")
    with store.create(
        "exp001",
        identity="exp001-r002-analyse",
        stage="analyse",
        depends_on=[run.run_id],
    ) as analysis:
        core.initialize_layout(analysis.directory)
        core.write_json_atomic(
            analysis.directory / "details.json",
            {"run_id": analysis.run_id, "inputs": {"compute": {"run_id": run.run_id}}},
        )
        (analysis.export / "evidence.json").write_text(
            json.dumps({"input": run.run_id})
        )
    return store, run, analysis


def test_group_migration_preserves_payloads_metadata_and_old_references(repo):
    store, original, analysis = legacy(repo)
    record = dict(original.record)
    payload = (analysis.export / "evidence.json").read_bytes()
    plan = migrate_grouped(store.root, "exp001")
    assert not plan["applied"] and original.directory.exists()
    assert not (original.directory.parent / ".group-migration.json").exists()
    result = migrate_grouped(store.root, "exp001", apply=True)
    assert result["mapping"][original.run_id] == "exp001-run001-compute"
    assert (
        store.get(original.run_id).directory
        == store.root / "exp001/data/run001/compute"
    )
    assert (
        store.get("exp001/run001/analyse").file("evidence.json").read_bytes() == payload
    )
    assert store.get(analysis.run_id).record["depends_on"] == ["exp001-run001-compute"]
    assert (
        store.get(analysis.run_id).details["inputs"]["compute"]["run_id"]
        == "exp001-run001-compute"
    )
    journal = core.load_json(store.root / "exp001/data/.group-migration.json")
    assert journal["originals"][original.run_id]["record"] == record
    assert not original.directory.exists()
    assert migrate_grouped(store.root, "exp001", apply=True)["applied"]


def test_interrupted_group_migration_resumes_and_detects_payload_changes(
    repo, monkeypatch
):
    store, original, _ = legacy(repo)
    write = core.write_json_atomic
    from pingstore import grouped

    def interrupt(path, value):
        if path.name == "run.json" and path.parent.name == "compute":
            raise RuntimeError("interrupted after move")
        return write(path, value)

    monkeypatch.setattr(grouped, "write_json_atomic", interrupt)
    with pytest.raises(RuntimeError):
        migrate_grouped(store.root, "exp001", apply=True)
    monkeypatch.setattr(grouped, "write_json_atomic", write)
    migrate_grouped(store.root, "exp001", apply=True)
    assert (
        store.get(original.run_id).file("raw.bin").read_bytes() == b"unchanged payload"
    )
    store.get(original.run_id).file("raw.bin").write_bytes(b"changed")
    with pytest.raises(PingstoreError, match="payload changed"):
        migrate_grouped(store.root, "exp001", apply=True)


def test_unmigrated_external_dependencies_still_warn_after_migration(repo):
    store, original, _ = legacy(repo)
    with store.create("exp002", stage="analyse", depends_on=[original.run_id]) as other:
        pass
    migrate_grouped(store.root, "exp001", apply=True)
    dependencies = store.dependants(["exp001/run001/compute"])
    assert dependencies[other.run_id] == ["exp001-run001-compute"]
    with pytest.raises(PingstoreError, match="dependent runs"):
        store.delete(["exp001/run001/compute"])


def test_deleting_entire_data_tree_keeps_numbering_in_external_ledger(repo):
    import shutil

    root = repo / "experiments"
    with stage_run(repo, "exp001", "compute"):
        pass
    shutil.rmtree(root / "exp001/data")
    (root / "index.json").unlink()
    with stage_run(repo, "exp001", "compute") as second:
        pass
    assert second.directory.parent.name == "run002"
    assert [p.name for p in (root / "exp001/data").iterdir()] == ["run002"]
