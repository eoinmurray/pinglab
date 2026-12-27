"""Offline storage checks. Archive data is read-only and all writes are temporary."""

import shutil
import tempfile
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch
from snnlab import lang, sim
from snnlab.sim.artifacts.snapshots import RunSnapshot, write_run_snapshot

from experiments import test_scientific_rerun as fixtures
from experiments.exp022.code import compute as train, recipe as models
from experiments.exp022.code.custom import (
    artificial_analyse,
    artificial_compute,
    portable,
)
from experiments.exp180.code import dataset, recipe
from experiments.exp180.code.custom import context, selection
from experiments.recordings import Recording, file_sha256
from libraries.atomic import load_json, write_json_atomic
from libraries.portable_snapshots import reference_snapshot, save_weights
from libraries.rerun_evidence import selected_checkpoint

pytestmark = pytest.mark.usefixtures("no_execution")
no_execution = fixtures.no_execution


def test_positive_zero_only(tmp_path):
    path = tmp_path / "weights.pth"
    original = {
        "positive": torch.zeros(12, 12),
        "negative": torch.tensor([[-0.0, 0.0]]),
        "nonzero": torch.tensor([[0.0, 1e-38]]),
    }
    save_weights(path, original)
    saved = torch.load(path, weights_only=True)
    assert saved["positive"].untyped_storage().nbytes() == 4
    for name in original:
        assert torch.equal(
            original[name].view(torch.int32), saved[name].contiguous().view(torch.int32)
        )
    assert saved["negative"].is_contiguous()
    writable = saved["positive"].clone()
    writable[0, 0] = 1
    assert writable.sum() == 1 and not saved["positive"].any()
    with pytest.raises(ValueError, match="FP32"):
        save_weights(tmp_path / "invalid", {"bf16": original["positive"].bfloat16()})


def test_reference_retains_distinct_values_and_rejects_escape(tmp_path):
    source = tmp_path / "weights.pth"
    save_weights(source, {"w": torch.tensor([[1.0, -2.0]])})
    mapping = {"a": "w"}
    for index, value in enumerate((-3.0, -2.0)):
        path = tmp_path / str(index)
        write_run_snapshot(path, RunSnapshot({}, {"a": torch.tensor([[1.0, value]])}))
        assert reference_snapshot(tmp_path, path, source, "identity", mapping) == bool(
            index
        )
        assert (path / "parameters.npz").exists() == (not index)
    record = Recording(tmp_path, {}, {})
    pin = path / "snapshot-reference.json"
    original = load_json(pin)
    write_json_atomic(pin, dict(original, source="../weights.pth"))
    with pytest.raises(ValueError, match="Invalid snapshot reference"):
        record.restore_bundle("1", tmp_path / "escaped")
    write_json_atomic(pin, original)
    source.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="source changed"):
        record.restore_bundle("1", tmp_path / "corrupt")


@pytest.mark.parametrize(
    "run_id,nt,n", [("TR-01", 54000, 60000), ("TR-02", 6300, 7000)]
)
def test_audit_history_and_replay(tmp_path, run_id, nt, n):
    cfg = models.artificial_configuration(training_run_id=run_id, n_e=2, n_i=1)
    labels = np.tile(np.arange(10), n // 10)
    labels[nt : nt + 25] = 2
    ids = np.arange(n)[::-1]
    split = dict(
        optimizer_train_samples=nt,
        validation_samples=n - nt,
        train_ids_sha256=artificial_compute.digest(ids[:nt].astype("<i8")),
        validation_ids_sha256=artificial_compute.digest(ids[nt:].astype("<i8")),
        official_test_used_during_training=False,
    )
    cfg["source_configurations"] = {
        k: {"dataset_split": dict(split)} for k in ("coba", "ping")
    }
    rates = np.ones((n, 2), dtype=np.float64)
    amp = np.ones((n, 2), dtype=np.float32)
    mean, sd = artificial_compute.poisson_expected_moments(rates, amp, cfg)
    data = dict(
        ids=ids,
        labels=labels,
        source_train=ids[:nt],
        source_validation=ids[nt:],
        features=np.zeros((n, 784), dtype=np.uint8),
        poisson_rate_hz=rates,
        amplitude=amp,
    )
    cal = dict(
        ids=ids,
        target_mean=mean.copy(),
        target_sd=sd,
        expected_mean=mean,
        expected_sd=sd,
        max_relative_sd_error=np.zeros(n),
        teacher_i_spike_count=np.zeros((n, 1), dtype=np.int32),
        teacher_i_rate_hz=np.zeros((n, 1), dtype=np.float32),
    )
    cal["target_mean"][n - 1] += 1
    with pytest.raises(AssertionError):
        portable.retain_calibration(tmp_path, data, cal, cfg)
    assert not list(tmp_path.iterdir())
    cal["target_mean"] = mean
    portable.retain_calibration(tmp_path, data, cal, cfg)
    record = Recording(tmp_path, {}, {})
    with pytest.raises(ValueError, match="Full calibration"):
        artificial_analyse.validate_native_dataset(record, cfg)
    with pytest.raises(ValueError, match="audit sample"):
        artificial_compute.reuse_calibration(record, cfg, ids, None, None, None)
    path, row, image, position = portable.first_validation_zero(tmp_path, cfg)
    assert row == 69 and position == 30 and image == ids[nt + 30]
    with np.load(path) as sample:
        assert len(np.unique(sample["ids"])) == 70
        assert np.array_equal(np.bincount(sample["labels"][:50]), [5] * 10)
        assert np.array_equal(sample["indices"][50:66], np.arange(nt, nt + 16))
    with pytest.raises(ValueError, match="missing"):
        portable.replay_rows(tmp_path, [nt + 19])
    assert load_json(tmp_path / "retention.json")["full_validation"]["images"] == n
    if run_id == "TR-01":
        cfg["source_configurations"]["ping"]["dataset_split"]["train_ids_sha256"] = (
            "wrong"
        )
        with pytest.raises(ValueError, match="Different MNIST split"):
            portable.validate_audit(tmp_path, cfg)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        portable.validate_audit(tmp_path, cfg)


def archived_base(run, old, cell):
    name = cell["name"]
    settings = models.training_settings(cell, *models.cell_samples_epochs(cell))
    fixtures.make_cell(run.export, cell, settings)
    unit = run.export / name
    metrics = load_json(unit / "metrics.json")
    original = load_json(old.file(name, "metrics.json"))
    metrics.update({k: original[k] for k in ("epochs", "best_epoch", "best_acc")})
    metrics["checkpoint_tensors"] = {}
    for role, pin in metrics["checkpoints"].items():
        filename = pin["filename"]
        weights = torch.load(
            old.file(name, filename), map_location="cpu", weights_only=True
        )
        metrics["checkpoint_tensors"][role] = save_weights(unit / filename, weights)
        pin.update(
            sha256=file_sha256(unit / filename),
            epoch=original["checkpoints"][role]["epoch"],
        )
        for stage in (
            ["best-validation/end"]
            if role == "best_validation"
            else ["training/end"]
            + (["probe/inference/start"] if cell["seed"] == 42 else [])
        ):
            directory = (
                run.export / "snapshots" / name / "inference/start"
                if stage.startswith("probe/")
                else unit / stage
            )
            params = {
                k: (
                    weights[v].clamp_min(0)
                    if stage.startswith("probe/") and v.startswith("W_ff")
                    else weights[v]
                )
                for k, v in train.PARAMETERS.items()
            }
            observables = (
                ("spikes", "traces") if stage.startswith("probe/") else ("spikes",)
            )
            graph = models.author_network(settings, observables=observables)
            graph.write(directory.parent / "network.bundle", visualise=False)
            write_run_snapshot(
                directory,
                RunSnapshot(dict(graph_digest=graph.manifest["graph_digest"]), params),
            )
    write_json_atomic(unit / "metrics.json", metrics)
    if cell["seed"] != 42:
        return
    probe = run.export / "snapshots" / name
    command = load_json(probe / "probe-command.json")
    command["checkpoint"].update(metrics["checkpoints"]["final_epoch"])
    write_json_atomic(probe / "probe-command.json", command)
    config = load_json(probe / "config.json")
    write_json_atomic(probe / "config.json", dict(config, image_index=3))
    with np.load(old.file("snapshots", name, "recording.npz")) as data:
        # Legacy probes have no reduced score or image ID. These two fields are fixtures.
        portable.retain_probe(
            probe, dict(data), scores=np.zeros(10), image_index=np.int64(3)
        )


def archived_students(run, archives):
    """Reuse the six old endpoints as I/O stand-ins for the twelve untrained students."""
    run.details.update(students={}, student_executions={})
    for identity in archives.training:
        old = archives[identity]
        cfg = old.details["execution"]["configuration"]
        target = cfg["rate_target_hz"]
        for seed in (42, 43, 44):
            key = models.cell_name("coba_artificial", target, seed)
            unit = run.export / "students" / key
            if seed == 42:
                first = unit
                unit.mkdir(parents=True)
                for prefix in (
                    "training/start",
                    "training/end",
                    "teacher/start",
                    "best-validation/end",
                    "network.bundle",
                    "teacher.bundle",
                    "best.checkpoint",
                    "final.checkpoint",
                ):
                    old.restore_bundle(prefix, unit / prefix)
                for name in (
                    "raster.npz",
                    "raster.json",
                    "native-metrics.json",
                    "timings.json",
                    "calibration-timing.json",
                    "network-circuit.svg",
                    "teacher-circuit.svg",
                ):
                    shutil.copyfile(old.file(name), unit / name)
                with (
                    np.load(old.file("dataset.npz")) as data,
                    np.load(old.file("calibration.npz")) as cal,
                ):
                    portable.retain_calibration(unit, dict(data), dict(cal), cfg)
            else:
                shutil.copytree(first, unit)
            new = models.artificial_configuration(
                rate_target_hz=target, seed=seed, source_run=run.run_id, device="cuda"
            )
            pins = {
                new[k + "_cell"]: dict(
                    checkpoint=selection.public_provenance(
                        selection.resolve_checkpoint(
                            run.export / new[k + "_cell"], "final_epoch"
                        )
                    )
                )
                for k in ("ping", "coba")
            }
            artificial_compute.checked_parameters(
                new, Recording(run.export, {}, {}), pins
            )
            run.details["students"][key] = new
            run.details["student_executions"][key] = dict(
                execution=dict(precision=fixtures.CUDA_REPORT)
            )


def check_task_inputs(sources, scratch):
    """Use actual task readers, with fixtures for upstream exp180 measurements."""
    bank = sources[sources.bank]
    checked = {name for name in recipe.TASKS if not sources.hashes(name)}
    assert checked == {"coupling", "mean_field"}
    with context.working_set(scratch, sources):
        for name in (
            "baseline",
            "insertion_deletion",
            "loop_strength",
            "frequency",
            "participation",
            "timestep",
            "recurrent_learning",
            "streams",
        ):
            evidence = import_module(f"experiments.exp180.code.custom.{name}.evidence")
            contract = evidence.training_contract(bank)
            pins = contract.get("checkpoints") or evidence.checkpoints(bank, contract)
            assert pins
            if hasattr(evidence, "histories"):
                evidence.histories(bank, contract)
            checked.add(name)
        from experiments.exp180.code.custom.replay_jitter import inputs

        assert len(inputs.bank_evidence(bank)["checkpoints"]) == 3
        checked.add("replay_jitter")
        decay = recipe.adapter("decay", "compute")
        assert decay.load_weights(bank)[0]["epoch"] == 50
        checked.add("decay")
        pool = recipe.adapter("pool_size", "compute")
        cfg = pool.recipe.configuration(
            source_run=bank.run_id,
            source_digest="sha256:" + sources.fingerprints[bank.run_id],
        )
        assert pool.load_source(cfg)[0] is bank
        checked.add("pool_size")
        with context.component(
            scratch, "exp025", "analyse", inputs={"baseline_bank": bank}
        ) as baseline:
            rows = [
                dict(
                    cell_name=models.cell_name(k, target, 42),
                    seed=42,
                    evaluation_partition="official_mnist_test",
                    evaluation_samples=1000,
                    checkpoint_role="final_epoch",
                    final_acc=0,
                    rate_e=0,
                )
                for target in selection.TARGETS
                for k in ("coba", "ping")
            ]
            write_json_atomic(baseline.export / "results.json", dict(results=rows))
        artificial = recipe.adapter("artificial", "analyse")
        package = sources[
            artificial.prepare_test_inputs(sources.training, baseline.run_id)
        ]
        for case in load_json(package.file("test-inputs.json"))["cases"]:
            folder = package.unit(case["label"])
            for name in ("teacher.bundle", "network.bundle"):
                lang.load_bundle(folder / name)
            sim.NetworkSnapshot.read(
                folder / "teacher/start", parameters=True
            ).load_parameters()
            assert (
                sim.load_training_checkpoint(folder / "final.checkpoint").data_state[
                    "epoch"
                ]
                == 10
            )
        checked.add("artificial")
        decision = recipe.adapter("decision_budget", "compute")
        with context.component(
            scratch, "exp171", "compute", inputs={"test_inputs": package}
        ) as upstream:
            pass
        cfg = decision.recipe.configuration(
            source_run=upstream.run_id,
            training_run=sources.training[0],
            bank_run=bank.run_id,
        )
        assert decision.load_sources(cfg)[1] is bank
        checked.add("decision_budget")
    assert checked == set(recipe.TASKS)


def test_archived_evidence_portable_copy(monkeypatch):
    if not (dataset.ROOT / "exp022/data/archive/wilkes-bank/compute").exists():
        pytest.skip("Archived exp022 results unavailable")
    archives = dataset.sources("archive")
    recorded_precision = [
        archives[key].details["execution"]["configuration"]["precision"]
        for key in archives.training
    ]
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        monkeypatch.setattr(train, "REPO", root)
        with train.bank_stage(models.configuration()) as run:
            for cell in models.CANONICAL_CELLS:
                archived_base(run, archives[archives.bank], cell)
            archived_students(run, archives)
        destination = root / "copy/exp022/data/live/compute"
        shutil.copytree(root / "experiments/exp022/data/live/compute", destination)
        shutil.rmtree(root / "experiments")
        monkeypatch.setattr(dataset, "ROOT", root / "copy")
        sources = dataset.sources()
        bank = sources[sources.bank]
        assert bank.directory == destination
        record = bank.details["retention"]
        assert len(record["snapshot_references"]) >= 102 * 2 + 34 + 6 * 3
        print(
            "Portable fixture bytes",
            sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()),
        )
        check_task_inputs(sources, root)
        assert not list(destination.rglob("dataset.npz"))
        for index, key in enumerate(sources.training):
            student = sources[key]
            best = student.restore_bundle("best.checkpoint", root / f"selected{index}")
            assert (
                selected_checkpoint(student.export)
                == student.export / "final.checkpoint/selected"
            )
            selected = sim.load_training_checkpoint(best)
            cfg = student.details["execution"]["configuration"]
            with pytest.raises(ValueError, match="precision differs"):
                artificial_analyse.validate_native_raster(
                    student, cfg, selected.parameters
                )
            # Authenticate historical replay under its own recorded arithmetic.
            replay_cfg = dict(cfg, precision=recorded_precision[index])
            replay_student = Recording(
                student.directory,
                student.record,
                dict(
                    student.details,
                    execution=dict(
                        student.details["execution"], configuration=replay_cfg
                    ),
                ),
                bank_root=bank.directory,
            )
            review = artificial_analyse.validate_native(replay_student)
            assert review["raster"]["epoch"] == selected.data_state["epoch"]
            assert "70 retained rows" in review["calibration_review"]
            artificial_analyse.snapshot_parameters(student, "training", "end")
        # A standalone selection with additional evidence must survive.
        distinct = root / "distinct"
        shutil.copytree(
            student.export / "final.checkpoint", distinct / "final.checkpoint"
        )
        shutil.copytree(
            selected_checkpoint(student.export), distinct / "best.checkpoint"
        )
        extra = distinct / "best.checkpoint/extra.json"
        write_json_atomic(extra, {"unique": True})
        assert portable.retain_selected(distinct) == extra.parent and extra.exists()
        sources.check_unchanged()
        student = sources[sources.training[0]]
        (student.export / "final.checkpoint/selected/tensors.npz").unlink()
        with pytest.raises(ValueError, match="selected student checkpoint"):
            selected_checkpoint(student.export)
        with pytest.raises(ValueError, match="Changed or incomplete"):
            dataset.sources()
