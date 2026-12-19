from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from libraries import atomic
from libraries.hpc.concurrent_compute import run_active_workers


def test_replacement_isolated_and_invalidates_analysis(tmp_path, monkeypatch):
    live = tmp_path / "live"
    (live / "analyse").mkdir(parents=True)

    def fail(*args):
        raise OSError("exchange failed")

    with monkeypatch.context() as patch:
        patch.setattr(atomic, "_publish", fail)
        with (
            pytest.raises(OSError, match="exchange"),
            atomic.replacement(live) as output,
        ):
            (output / "compute").mkdir()
    with atomic.replacement(live) as output:
        (output / "compute").mkdir()
        assert (live / "analyse").is_dir()
    assert (live / "compute").is_dir()
    assert not (live / "analyse").exists()


def test_refuse_symlink(tmp_path):
    link = tmp_path / "live"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Unsafe"), atomic.replacement(link):
        pytest.fail("entered unsafe write")


def test_writers_serialize(tmp_path):
    attempted = Event()
    live = tmp_path / "live"

    def second():
        attempted.set()
        with atomic.replacement(live) as out:
            assert (live / "first").exists()
            (out / "second").touch()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with atomic.replacement(live) as out:
            future = pool.submit(second)
            assert attempted.wait(timeout=5)
            (out / "first").touch()
        future.result(timeout=5)
    assert (live / "second").exists()


def worker(directory, item, index):
    (directory / item["id"]).write_text(str(index))
    return index


def inventory(directory, item, index):
    return {item["id"]: (directory / item["id"]).read_text()}


@pytest.mark.parametrize("experiment", ["exp124", "exp153"])
def test_worker_coordination(tmp_path, experiment):
    details = dict(
        run_id=experiment + "-fixture-compute",
        experiment=experiment,
        stage="compute",
        inputs={},
        execution=dict(configuration={}),
        provenance={},
    )
    with atomic.replacement(tmp_path / "live") as stage:
        folder = stage / "compute"
        folder.mkdir()
        (folder / ".writer.lock").touch()
        atomic.write_json_atomic(folder / "details.json", details)
        run = SimpleNamespace(
            directory=folder, details=details, run_id=details["run_id"]
        )
        records = run_active_workers(
            run=run,
            items=[dict(id="first"), dict(id="second")],
            worker=worker,
            inventory=inventory,
        )
        assert [row["result"] for row in records] == [0, 1]
        assert len(details["execution"]["workers"]) == 2


def test_missing_compute_and_existing_archive(tmp_path):
    import shutil

    from experiments.recordings import selected_input

    with pytest.raises(ValueError, match="Missing input"):
        selected_input(tmp_path, "exp023/live/compute")
    data = tmp_path / "exp023/data"
    live = data / "live"
    live.mkdir(parents=True)
    (live / "value").write_text("first")
    archive = data / "archive/example"
    shutil.copytree(live, archive)
    (live / "value").write_text("second")
    with pytest.raises(FileExistsError):
        shutil.copytree(live, archive)
    assert (archive / "value").read_text() == "first"
