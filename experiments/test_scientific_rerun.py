"""Read-only checks, compilation and temporary fixtures only. No scientific execution."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from snnlab import sim

from experiments.exp022.code import compute as train
from experiments.exp022.code import recipe as models
from experiments.exp022.code.custom import hpc
from experiments.exp180.code import compute, dataset, recipe
from experiments.exp180.code.custom import selection
from experiments.exp180.code.custom.artificial import recipe as artificial
from experiments.exp180.code.custom.baseline.compute import paired_drive
from experiments.recordings import file_sha256, read_recording
from libraries import scientific_precision as precision
from libraries.atomic import load_json, write_json_atomic
from libraries.rerun_evidence import training_digest, tree_digest, verify_backup


@pytest.fixture(autouse=True)
def no_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Scientific execution is forbidden in readiness tests")

    for module, name in (
        (sim, "train"),
        (sim, "simulate"),
        (sim.GraphExecutor, "forward"),
        (train, "train_cell"),
        (train, "run_inference"),
        (compute, "execute"),
        (hpc, "submit_pipeline"),
    ):
        monkeypatch.setattr(module, name, forbidden)


def test_compile_all():
    training = probes = 0
    for cell in models.CANONICAL_CELLS:
        cfg = models.training_settings(cell, *models.cell_samples_epochs(cell))
        assert cfg["epochs"] == 50 and cfg["seed"] in (42, 43, 44)
        assert cfg["v_grad_dampen"] == 1000
        assert (cfg["refractory_e_ms"], cfg["refractory_i_ms"]) == (1.2, 0.6)
        steps = train.duration_steps(cfg["t_ms"], cfg["dt"])
        assert cfg["t_ms"] == 200
        expected = {0.3: 666, 0.6: 333}.get(cfg["dt"])
        assert steps == (expected or round(200 / cfg["dt"]))
        bundle = models.author_network(cfg)
        assert bundle.training["presentation_duration"]["value"] == pytest.approx(
            199.8 if expected else 200
        )
        sim.plan_graph(bundle.graph)
        training += 1
        if cfg["seed"] == 42:
            request = models.diagnostic_request(cfg, cell)
            if cell["training_run_id"] == "TR-06":
                assert request["input_rate_hz"] == 5
            graph = models.author_network(cfg, observables=request["observables"])
            sim.plan_graph(graph.graph)
            probes += 1
    assert (training, probes) == (102, 34)


@pytest.fixture(scope="module")
def archives():
    if not (dataset.ROOT / "exp022/data/archive/wilkes-bank/compute").exists():
        pytest.skip("Archived exp022 results unavailable")
    return dataset.sources("archive")


def test_wilkes_settings_and_legacy_sources(archives):
    bank = archives[archives.bank]
    for cell in models.configuration()["cells"]:
        cfg = load_json(bank.file(cell["name"], "config.json"))
        for k, v in cell["settings"].items():
            if k.startswith("refractory_") and k not in cfg:
                assert cfg["dt"] == 0.1
                continue
            assert cfg[k] == v, (cell["name"], k)
        assert cfg["validation_encoder_draws"]["count"] == 3
        assert cfg["dataset_split"]["official_test_used_during_training"] is False
    assert len(archives.originals) == 9
    assert archives.configuration["source_mode"] == "archive"
    assert (
        recipe.configuration() == dataset.sources("archive", legacy=True).configuration
    )
    archives.check_unchanged()


def test_student_graphs_and_training(archives):
    for identity, target in zip(archives.training, selection.TARGETS, strict=True):
        prior = archives[identity]
        cfg = models.artificial_configuration(rate_target_hz=target, device="cuda")
        old = prior.details["execution"]["configuration"]
        assert cfg["threads"] == 8 and cfg["calibration_batch_size"] == 64
        assert cfg["precision"] == "highest" and old["precision"] == "auto"
        for k in cfg.keys() & old.keys() - {"source_run", "source_digest", "precision"}:
            assert cfg[k] == old[k], (target, k)
        for teacher, folder in [(False, "network.bundle"), (True, "teacher.bundle")]:
            new = models.artificial_author_network(cfg, teacher=teacher)
            sim.plan_graph(new.graph)
            assert (
                new.manifest["graph_digest"]
                == load_json(prior.file(folder, "manifest.json"))["graph_digest"]
            )
            assert new.graph == artificial.author_network(cfg, teacher=teacher).graph
            if not teacher:
                assert new.training == load_json(prior.file(folder, "training.json"))
                assert (
                    models.artificial_author_network(cfg, record_spikes=True).graph
                    == artificial.author_network(cfg, record_spikes=True).graph
                )
        for kind in ("coba", "ping"):
            pin = old["source_checkpoints"][kind]
            assert pin["epoch"] == 50
            assert pin["sha256"] == file_sha256(
                archives[archives.bank].file(cfg[kind + "_cell"], "weights_final.pth")
            )


def test_precision_checks(monkeypatch):
    before = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    with precision.highest():
        good = dict(precision=dict(policy="highest", matmul="highest", autocast="off"))
        precision.verify(good, "cuda")
        precision.verify(
            dict(precision=dict(policy="highest", matmul="caller", autocast="off")),
            "cpu",
        )
        for bad in [
            {},
            dict(policy="auto"),
            dict(autocast="bfloat16"),
            dict(autocast="float16"),
            dict(matmul="high"),
        ]:
            with pytest.raises(RuntimeError):
                precision.verify(
                    {"precision": dict(good["precision"], **bad)} if bad else {}, "cuda"
                )
        native = dict(
            performance=dict(
                requested={"precision": "highest"},
                resolved=dict(
                    device="cuda:0", precision=dict(matmul="highest", autocast="off")
                ),
            )
        )
        precision.verify(native, "cuda", native=True)
        precision.verify(dict(native, precision="highest"), "cuda", native=True)
        for policy in ("auto", {"policy": "highest", "autocast": "bfloat16"}):
            with pytest.raises(RuntimeError):
                precision.verify(dict(native, precision=policy), "cuda", native=True)
        for device, autocast in [("cpu", "off"), ("cuda", "not_run")]:
            native["performance"]["resolved"].update(
                device=device, precision=dict(autocast=autocast, matmul="highest")
            )
            with pytest.raises(RuntimeError):
                precision.verify(native, "cuda", native=True)
        assert len(precision.report()["observed"]) == 2
        monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
        with pytest.raises(RuntimeError):
            precision.check_caller()
    assert before == (
        torch.get_float32_matmul_precision(),
        torch.backends.cudnn.allow_tf32,
    )


def test_probe_records_encoder_output(tmp_path, monkeypatch):
    drive = torch.zeros(2000, 1, 784)
    drive[57, 0, 9] = 1
    observed = {}
    result = SimpleNamespace(
        outputs=dict(
            spk_e_count=torch.zeros(1, 2),
            spk_i_count=torch.zeros(1, 2),
            class_scores=torch.arange(10)[None],
        ),
        diagnostics={
            k: torch.zeros(2000, 1, 2) for k in ("spk_e", "spk_i", "ge_i", "v_e_1")
        },
    )
    for kind in ("ping", "coba"):
        train.retain_diagnostic(
            tmp_path, result, dict(n_hidden=2, n_inh=2, dt=0.1, n_out=10), drive, 0
        )
        with np.load(tmp_path / "recording.npz") as data:
            observed[kind] = dict(data)
            assert "ge_i" not in data and "v_e_1" not in data
            np.testing.assert_array_equal(data["class_scores"], np.arange(10))
            assert load_json(tmp_path / "retention.json")["omitted"] == [
                "ge_i",
                "v_e_1",
            ]
    np.testing.assert_array_equal(paired_drive(observed, 2000), drive[:, 0].numpy())
    observed["ping"]["input_spikes"][57, 9] = 0
    with pytest.raises(ValueError, match="paired"):
        paired_drive(observed, 2000)


CUDA_REPORT = dict(
    requested="highest",
    observed=[
        dict(device="cuda:0", policy="highest", autocast="off", matmul="highest")
    ],
)


def make_cell(folder, cell, cfg):
    name = cell["name"]
    cfg = dict(
        cfg,
        training_cell_name=name,
        training_run_id=cell["training_run_id"],
        precision="highest",
        executor="snnlab.sim.train",
        validation_encoder_draws=models.validation_protocol(),
        dataset_split=dict(
            checkpoint_selection_partition="validation",
            official_test_used_during_training=False,
            source_train_partition="official_mnist_train",
            source_test_partition="official_mnist_test",
            optimizer_train_samples=int(cfg["max_samples"] * 0.9),
            validation_samples=cfg["max_samples"] // 10,
            split_seed=42,
            validation_fraction=0.1,
            official_test_samples=10000,
        ),
    )
    write_json_atomic(folder / name / "config.json", cfg)
    pins = {}
    for role, filename, epoch in [
        ("final_epoch", "weights_final.pth", 50),
        ("best_validation", "weights.pth", 38),
    ]:
        path = folder / name / filename
        path.write_text(f"{name}-{epoch}")
        pins[role] = dict(filename=filename, epoch=epoch, sha256=file_sha256(path))
    write_json_atomic(
        folder / name / "metrics.json",
        dict(
            training_cell_name=name,
            config=cfg,
            precision=CUDA_REPORT,
            best_epoch=38,
            best_acc=90,
            checkpoints=pins,
            epochs=[dict(ep=i + 1, acc=90, rate_e=2, rate_i=4, contrast=0.4) for i in range(50)],
        ),
    )
    if cfg["seed"] == 42:
        probe = folder / "snapshots" / name
        request = models.diagnostic_request(cfg, cell)
        pin = dict(pins["final_epoch"], role="final_epoch", training_cell=name)
        write_json_atomic(
            probe / "probe-command.json", dict(command=request, checkpoint=pin)
        )
        write_json_atomic(
            probe / "config.json",
            dict(
                cfg,
                digit=0,
                encoder_seed=cfg["seed"],
                sample=0,
                infer=True,
                input_rate_hz=request["input_rate_hz"],
                realized_presentation_duration_ms=train.duration_steps(200, cfg["dt"])
                * cfg["dt"],
            ),
        )
        write_json_atomic(probe / "metrics.json", dict(precision=CUDA_REPORT))
        (probe / "recording.npz").write_bytes(b"fixture")


def fake_student(task, bank, pins, *, rate_target_hz, seed, training_run_id="TR-02"):
    cfg = models.artificial_configuration(
        training_run_id=training_run_id,
        rate_target_hz=rate_target_hz,
        seed=seed,
        source_run=bank.run_id,
        device="cuda",
    )
    cfg["source_checkpoints"] = {
        k: pins[cfg[k + "_cell"]]["checkpoint"] for k in ("coba", "ping")
    }
    cfg["source_configurations"] = {
        k: load_json(bank.file(cfg[k + "_cell"], "config.json"))
        for k in ("coba", "ping")
    }
    cfg["source_code_sha256"] = {"code/recipe.py": "fixture"}
    task.details["execution"]["precision"] = CUDA_REPORT
    root = task.export
    if rate_target_hz is None and seed == 42:
        n = cfg["train_images"] + cfg["validation_images"]
        np.savez(root / "dataset.npz", ids=np.arange(n), labels=np.zeros(n, dtype=int))
    for role, epoch in [("best", 4), ("final", 10)]:
        d = root / (role + ".checkpoint")
        write_json_atomic(
            d / "manifest.json",
            dict(graph_digest="student", data_state={"epoch": epoch}),
        )
        (d / "tensors.npz").write_bytes(b"fixture")
    for folder in ["teacher.bundle", "network.bundle"]:
        write_json_atomic(
            root / folder / "manifest.json",
            dict(graph_digest="teacher" if folder.startswith("teacher") else "student"),
        )
    write_json_atomic(
        root / "teacher/start/snapshot.json", dict(graph_digest="teacher")
    )
    history = [
        dict(
            epoch=i,
            validation_accuracy=0.8,
            validation_cross_entropies={"objective[0]": abs(i - 4)},
            observations={"validation": {"population_rates_hz": {"E": 2}}},
        )
        for i in range(11)
    ]
    updates = 10 * int(np.ceil(cfg["train_images"] / 256))
    write_json_atomic(
        root / "native-metrics.json",
        dict(
            selection_record={"epoch": 4},
            epochs=history,
            batch_counts=dict(
                examples=10 * cfg["train_images"],
                effective_batch_size=256,
                microbatch_size=256,
                microbatches=updates,
                optimizer_updates=updates,
            ),
            performance=dict(
                requested=dict(
                    compile_mode="default", cuda_graphs="auto", precision="highest"
                )
            ),
        ),
    )
    return cfg


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    from experiments.exp022.code.custom import artificial_compute

    def fake_base(cell, plumbing):
        assert not plumbing
        cfg = models.training_settings(cell, *models.cell_samples_epochs(cell))
        make_cell(train.bank_io.training_root(), cell, cfg)

    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(dataset, "ROOT", tmp_path / "experiments")
    monkeypatch.setattr(artificial_compute, "train_student", fake_student)
    monkeypatch.setattr(train, "_train_one_cell", fake_base)
    # This transaction fixture uses placeholder file bytes. Native I/O has its own tests.
    monkeypatch.setattr(train.portable, "compact_bank", lambda run: None)
    monkeypatch.setattr(train.portable, "inventory", lambda *args: None)
    slot = dataset.ROOT / "exp022/data/live"
    with train.bank_stage(models.configuration()) as run:
        train.train_sequential(run)
        train.promote_cells(run.export)
    return read_recording(slot / "compute")


def test_training_folders_and_analysis_replacement(fresh, tmp_path, monkeypatch):
    from experiments.exp022.code import analyse

    slot = fresh.directory.parent
    expected = {f"tr{i:02}" for i in range(1, 8)}
    assert {p.name for p in fresh.directory.glob("tr*")} == expected
    assert len(set(fresh.directory.glob("tr??/*/*/seeds/*"))) == 120
    assert len(set(fresh.directory.glob("tr??/*/*/seeds/*/probe"))) == 34
    for cell in models.CANONICAL_CELLS:
        name = cell["name"]
        model = fresh.unit(name)
        assert model.relative_to(fresh.directory).parts[-2:] == ("seeds", str(cell["seed"]))
        assert fresh.file(name, "config.json") == model / "config.json"
        config = load_json(model / "config.json")
        assert config["training_run_id"] == cell["training_run_id"]
        assert config["training_cell_name"] == name
        assert not (fresh.directory / name).exists()
        assert (model / "probe").is_dir() == (cell["seed"] == 42)
        if cell["seed"] == 42:
            assert fresh.unit("snapshots", name) == model / "probe"
            assert fresh.file(f"snapshots/{name}", "recording.npz") == (
                model / "probe/recording.npz"
            )
    assert {p.name for p in slot.iterdir()} == {"compute", "fingerprints.json"}
    assert not (fresh.directory / "students").exists()
    assert not (fresh.directory / "tr02/students").exists()
    assert not list(fresh.directory.glob("tr??/snapshots"))
    before = training_digest(fresh.directory)
    monkeypatch.setattr(analyse, "REPO", tmp_path)
    monkeypatch.setattr(analyse, "measure_snapshot", lambda src, dst: dst.write_bytes(b"fixture"))
    analyse.measure(fresh)
    assert training_digest(fresh.directory) == before
    assert {p.name for p in slot.iterdir()} == {"compute", "analyse", "fingerprints.json"}
    assert dataset.sources().bank == fresh.run_id
    rows = load_json(slot / "analyse/results.json")["cells"]
    assert [r["name"] for r in rows] == [
        c["name"]
        for c in models.TRAINING_CELLS
        if c not in models.TR01_ARTIFICIAL_CELLS
    ]


def test_other_training_conditions(fresh):
    conditions = {
        "tr01": ("full-mnist",),
        "tr03": ("tau-gaba-4.5ms", "tau-gaba-6ms", "tau-gaba-9ms",
                 "tau-gaba-12ms", "tau-gaba-18ms", "tau-gaba-27ms"),
        "tr04": ("dt-0.05ms", "dt-0.1ms", "dt-0.2ms", "dt-0.3ms", "dt-0.6ms"),
        "tr05": ("frozen-ping", "trainable-ping-init", "trainable-zero-init",
                 "trainable-small-init"),
        "tr06": ("variable-rate",),
        "tr07": ("w-in-0.05", "w-in-0.1", "w-in-0.3", "w-in-0.9"),
    }
    for folder, labels in conditions.items():
        root = fresh.directory / folder
        assert {p.name for p in root.iterdir()} == set(labels)
        kinds = {"ping", "coba"} if folder == "tr01" else {"ping"}
        for label in labels:
            assert {p.name for p in (root / label).iterdir()} == kinds
            for kind in kinds:
                seeds = root / label / kind / "seeds"
                assert {p.name for p in seeds.iterdir()} == {"42", "43", "44"}
                for seed in (42, 43, 44):
                    model = seeds / str(seed)
                    cfg = load_json(model / "config.json")
                    assert cfg["seed"] == seed
                    assert cfg["training_cell_name"].startswith(kind) or folder == "tr05"
                    if folder == "tr03":
                        assert label == f"tau-gaba-{cfg['tau_gaba_ms']:g}ms"
                    if folder == "tr04":
                        assert label == f"dt-{cfg['dt']:g}ms"
                    if folder == "tr07":
                        assert label == f"w-in-{cfg['w_in'][0]:g}"


def test_recurrent_learning_uses_model_identity(fresh):
    from experiments.exp022.report.figures import learning_metrics_path
    from experiments.exp180.code.custom.recurrent_learning import compute as learning

    cfg = learning.recipe.configuration()
    for cell in models.training_run_cells("TR-05"):
        name = cell["name"]
        root = fresh.unit(name)
        assert root.name == str(cell["seed"])
        assert root.parents[2].name == cell["tag"].replace("_", "-")
        path = learning_metrics_path(fresh.directory, fresh.details["unit_paths"], cell)
        assert path == root / "metrics.json"
        assert learning_metrics_path(fresh.directory, None, cell) == (
            fresh.directory / name / "metrics.json"
        )
        pin = selection.resolve_checkpoint(root, "final_epoch")
        job = learning.inference_job(cfg, pin)
        assert job["cell_name"] == name and job["seed"] == cell["seed"]
    with pytest.raises(ValueError, match="TR-05 inference"):
        learning.inference_job(cfg, {"training_cell": "42"})


def test_tr02_target_model_seed_layout(fresh, tmp_path):
    from experiments.exp180.code.custom.replay_jitter import inputs

    root = fresh.directory / "tr02"
    targets = ("no-penalty", "25hz", "10hz", "5hz", "2.5hz", "1hz")
    assert {d.name for d in root.iterdir()} == set(targets)
    for label, target in zip(targets, selection.TARGETS, strict=True):
        folder = root / label
        assert {p.name for p in folder.iterdir()} == {"ping", "coba", "artificial-i"}
        for kind in ("ping", "coba", "artificial-i"):
            seeds = folder / kind / "seeds"
            assert {p.name for p in seeds.iterdir()} == {"42", "43", "44"}
            for seed in (42, 43, 44):
                directory = seeds / str(seed)
                if kind == "artificial-i":
                    name = models.cell_name("coba_artificial", target, seed)
                    assert fresh.unit("students", name) == directory
                    cfg = fresh.details["students"][name]
                    assert cfg["seed"] == seed and cfg["rate_target_hz"] == target
                    for model in ("ping", "coba"):
                        pin = cfg["source_checkpoints"][model]
                        assert pin["training_cell"] == models.cell_name(model, target, seed)
                        assert pin["sha256"] == file_sha256(
                            folder / model / "seeds" / str(seed) / "weights_final.pth"
                        )
                    continue
                name = models.cell_name(kind, target, seed)
                assert fresh.unit(name) == directory
                assert fresh.file(name, "weights.pth") == directory / "weights.pth"
                assert (directory / "probe").is_dir() == (seed == 42)
                if seed == 42:
                    assert fresh.file("snapshots", name, "recording.npz") == (
                        directory / "probe/recording.npz"
                    )
    restored = fresh.restore_bundle(
        "students/coba_artificial__rt2p5hz__seed44/best.checkpoint", tmp_path / "best"
    )
    assert (restored / "tensors.npz").read_bytes() == b"fixture"
    assert [r["training_cell"] for r in inputs.bank_evidence(fresh)["checkpoints"]] == [
        f"ping__off__seed{seed}" for seed in (42, 43, 44)
    ]


def test_training_folder_change_invalidates_selection(fresh):
    sources = dataset.sources()
    (fresh.directory / "tr07" / "extra").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        sources.check_unchanged()
    (fresh.directory / "tr08").mkdir()
    with pytest.raises(ValueError, match="folders"):
        training_digest(fresh.directory)


@pytest.mark.parametrize("relative", [
    "tr02/5hz/artificial-i/seeds/43",
    "tr04/dt-0.3ms/ping/seeds/44",
])
def test_missing_seed_blocks_selection(fresh, relative):
    seed = fresh.directory / relative
    seed.rename(seed.with_name("45"))
    with pytest.raises(ValueError, match="seed directory"):
        dataset.sources()


def test_unexpected_probe_blocks_selection(fresh):
    (fresh.directory / "tr06/variable-rate/ping/seeds/44/probe").mkdir()
    with pytest.raises(ValueError, match="diagnostic probe"):
        dataset.sources()


def test_optional_probe_stays_with_no_penalty_seed42(fresh, monkeypatch):
    from experiments.exp022.code.custom import artificial_compute as ac

    root = fresh.directory / "tr02/no-penalty/artificial-i/seeds/42"
    cfg = fresh.details["students"]["coba_artificial__off__seed42"]

    def selected(path):
        assert path == root / "best.checkpoint"
        return SimpleNamespace(parameters={}, data_state={"epoch": 4})

    def mock_recording(operation, **kwargs):
        assert operation is sim.simulate and kwargs["seed"] == 42
        return SimpleNamespace(outputs={
            "E_spikes": torch.zeros(cfg["steps"], 1, cfg["n_e"], dtype=torch.bool),
            "I_spikes": torch.zeros(cfg["steps"], 1, cfg["n_i"], dtype=torch.bool),
            "scores": torch.zeros(1, 10),
        })

    monkeypatch.setattr(sim, "load_training_checkpoint", selected)
    monkeypatch.setattr(ac, "parameter_file", lambda *args: None)
    monkeypatch.setattr(ac, "dataset_encoder", lambda *args: None)
    monkeypatch.setattr(ac, "dataset_binding", lambda *args: None)
    monkeypatch.setattr(precision, "native", mock_recording)
    train.probe_student()
    updated = read_recording(fresh.directory)
    path = updated.file("student-zero-off.npz")
    assert path == root / "student-zero-off.npz" and path.is_file()
    assert updated.details["digit_zero_off"]["parent_run"] == fresh.run_id
    assert dataset.sources().bank == updated.run_id


def test_grouped_input_transfer(fresh, tmp_path):
    import shutil
    from contextlib import nullcontext

    from libraries.modal_dispatcher import inputs

    volume = tmp_path / "volume"

    class LocalVolume:
        def read_file(self, name):
            return [(volume / name).read_bytes()]

        def batch_upload(self):
            return nullcontext(self)

        def put_file(self, path, name):
            target = volume / name.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    inputs.upload_inputs(LocalVolume(), {fresh.run_id: fresh})
    root = tmp_path / "worker"
    path = "exp022/data/live/compute"
    inputs.restore_inputs(root, volume, [dict(fresh.reference, path=path)])
    restored = read_recording(root / path)
    assert restored.unit("students", "coba_artificial__rt1hz__seed43") == (
        root / path / "tr02/1hz/artificial-i/seeds/43"
    )
    assert not list(restored.directory.parent.glob("tr*"))
    assert selection.Sources(bank=restored).fingerprints == dataset.sources().fingerprints


def test_complete_fresh_selection(fresh, tmp_path, monkeypatch, capsys):
    from experiments.exp180.code.custom.baseline import evidence as baseline
    from experiments.exp180.code.custom.streams import evidence

    sources = dataset.sources()
    assert sources.bank == fresh.run_id and len(sources.originals) == 7
    assert len(sources.training) == 6 and set(sources.fingerprints).isdisjoint(
        recipe.FINGERPRINTS
    )
    assert {
        sources[key].details["execution"]["configuration"]["training_run_id"]
        for key in sources.training
    } == {"TR-02"}
    assert [
        sources[key].details["execution"]["configuration"]["rate_target_hz"]
        for key in sources.training
    ] == list(selection.TARGETS)
    assert all(key.endswith("/artificial-i/seeds/42") for key in sources.training)
    assert {name for name in recipe.TASKS if not sources.hashes(name)} == {
        "mean_field",
        "coupling",
    }
    assert all(
        len(sources.hashes(name)) == 7 for name in ["artificial", "decision_budget"]
    )
    assert {
        pin["epoch"] for pin in evidence.training_contract(fresh)["checkpoints"]
    } == {38}
    assert {
        pin["epoch"] for pin in baseline.training_contract(fresh)["checkpoints"]
    } == {50}
    sources.check_unchanged()
    slot = tmp_path / "experiments/exp180/data/live"
    monkeypatch.setattr(compute, "SLOT", slot)
    compute.compute(list(recipe.TASKS), dry=True)
    assert not slot.parent.exists()
    assert len(json.loads(capsys.readouterr().out)["execute"]) == 15
    fresh.file("students/coba_artificial__rt25hz__seed44/best.checkpoint/tensors.npz").write_bytes(
        b"changed"
    )
    with pytest.raises(ValueError, match="Changed"):
        sources.check_unchanged()


def test_selection_rejects_mixed_inputs(fresh):
    import copy

    for mutation in [
        "parent",
        "duplicate",
        "swapped",
        "missing",
        "archive",
        "group",
        "old_id",
        "base_family",
        "precision",
    ]:
        bank = copy.deepcopy(fresh)
        cfg = bank.details["students"]["coba_artificial__off__seed44"]
        if mutation == "parent":
            cfg["source_checkpoints"]["coba"]["sha256"] = "wrong"
        elif mutation == "duplicate":
            bank.details["students"]["coba_artificial__off__seed43"] = cfg
        elif mutation == "swapped":
            cfg["source_run"] = "exp022-other-compute"
        elif mutation == "missing":
            del bank.details["student_executions"]["coba_artificial__rt1hz__seed43"]
        elif mutation == "archive":
            bank.details["bank_reuse"] = {}
        elif mutation == "group":
            bank.details["unit_paths"]["students/coba_artificial__off__seed44"] = "tr01"
        elif mutation == "old_id":
            cfg["training_run_id"] = "TR-08"
        elif mutation == "base_family":
            cfg["training_family"] = "activity_frontier"
        else:
            cfg["precision"] = "auto"
        with pytest.raises(ValueError):
            selection.Sources(bank=bank)


def test_mock_workers(tmp_path, monkeypatch):
    from unittest.mock import Mock

    manifest = tmp_path / "bank.json"
    frozen = dict(
        cells=models.CANONICAL_CELLS,
        students=models.ARTIFICIAL_CELLS,
        campaign_id="bank",
        compute_run_id="run",
        manifest_sha256="hash",
    )
    plan = hpc.build_plan(manifest, frozen, {}, tmp_path, None)
    path = tmp_path / "plan.json"
    write_json_atomic(path, plan)
    monkeypatch.setattr(hpc, "check_plan", lambda p: frozen)
    launch = Mock()
    monkeypatch.setattr(hpc.subprocess, "run", launch)
    seen = set()
    for stage, ids in plan["indices"].items():
        student = stage == "students"
        for index in ids:
            row = frozen["students" if student else "cells"][index]
            assert row["name"] not in seen
            seen.add(row["name"])
            monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(index))
            hpc.worker(SimpleNamespace(plan=path, stage=stage))
            assert launch.call_args.args[0][-4:] == [
                "--bank-train-student" if student else "--bank-train-cell",
                row["name"],
                "--bank",
                str(manifest),
            ]
    assert len(seen) == 120
    with pytest.raises(ValueError, match="outside"):
        hpc.worker(SimpleNamespace(plan=path, stage="tr01"))
    hpc.worker(SimpleNamespace(plan=path, stage="collect"))
    assert launch.call_args.args[0][-2:] == ["--bank-finalize", str(manifest)]
    assert "--dependency=afterok:77" in hpc.command(plan, path, "collect", "77")
    wrapper = (train.REPO / "libraries/hpc/slurm-stage.sbatch").read_text()
    assert (
        "experiments.exp022.code.custom.hpc" in wrapper
        and "SNNLAB_DEVICE=cuda" in wrapper
    )


def test_backup_guard(tmp_path, monkeypatch):
    import shutil

    repo = tmp_path / "repo"
    original = repo / "experiments"
    backup = tmp_path / "copy"
    for leaf in [
        "exp022/data/live/compute/details.json",
        "exp180/data/live/compute/details.json",
        "exp180/data/live/analyse/coordinates.json",
        "exp180/data/live/analyse/arrays.npz",
        *(
            f"exp180/{target}/assets/figures/figure_grid_{i}.svg"
            for target in ("slides", "article")
            for i in range(1, 6)
        ),
    ]:
        path = original / leaf
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(leaf)
    monkeypatch.setenv("PINGLAB_RERUN_BACKUP", str(backup))
    with pytest.raises(ValueError):
        verify_backup(repo, "exp022")
    shutil.copytree(original, backup)
    verify_backup(repo, "exp022")
    verify_backup(repo, "exp180")
    (backup / leaf).write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_backup(repo, "exp180")


def test_new_bank_adapters(fresh):
    for name in (
        "frequency",
        "timestep",
        "insertion_deletion",
        "loop_strength",
        "participation",
    ):
        recipe.adapter(name, "compute").evidence.training_contract(fresh)


def test_missing_example_and_threshold(monkeypatch, tmp_path):
    from experiments.exp180.code.custom.decision_budget.analyse import threshold_index
    from experiments.exp180.code.custom.streams import evidence
    from experiments.exp180.code.custom.streams import recipe as streams

    assert threshold_index([0.85, 0.7, 0.81, 0.8], 0.8) == 2
    assert threshold_index([0.85, 0.7, 0.81, 0.79], 0.8) is None
    monkeypatch.setattr(streams, "SHOWCASE_CANDIDATE_LIMIT", 1)
    cfg = evidence.showcase_configuration()
    row = dict(
        candidate_index=0,
        digit_seed=streams.SHOWCASE_DIGIT_SEED_BASE,
        encoding_seed=streams.SHOWCASE_ENCODING_SEED_BASE,
        labels=[1, 2, 3, 4, 5],
        predictions=[0] * 5,
        correct=[0] * 5,
        n_correct=0,
    )
    record = dict(
        schema=cfg["schema"],
        configuration=cfg,
        candidates=[row],
        selected=dict(hero=None, alternative=None, original=0),
    )
    write_json_atomic(tmp_path / "evidence.json", record)

    def read_original(root, name, *, conditions):
        assert name == "original"
        return {"spikes_out": np.zeros((5, 10))}, {
            "labels": row["labels"],
            "boundaries": list(range(6)),
        }

    monkeypatch.setattr(evidence, "stream", read_original)
    assert evidence.validate_showcase(tmp_path) == record
    record["selected"]["hero"] = 0
    write_json_atomic(tmp_path / "evidence.json", record)
    with pytest.raises(ValueError):
        evidence.validate_showcase(tmp_path)


def test_comparison_directory(tmp_path, monkeypatch):
    from experiments.exp180.slides import figures

    root = tmp_path / "experiments/exp180/slides"
    slot = root.parent / "data/live"
    write_json_atomic(slot / "fingerprints.json", {"compute": "mock"})
    monkeypatch.setattr(figures, "ROOT", root)
    monkeypatch.setattr(figures, "read_evidence", lambda *a: ({"mock": 1}, {}))
    draws = []
    monkeypatch.setattr(figures, "draw", lambda data, dest: draws.append(dest))
    directory = tmp_path / "comparison"
    figures.render(comparison_dir=directory)
    assert draws == [directory / "figures"]
    assert (directory / "evidence.json").is_file()
    assert not (root / "assets").exists() and not (root.parent / "article").exists()
    for path in (directory, root / "assets"):
        with pytest.raises(ValueError, match="outside experiments"):
            figures.render(comparison_dir=path)


def test_late_student_failure_preserves_previous_bank(fresh, monkeypatch):
    from experiments.exp022.code.custom import artificial_compute

    before = tree_digest(fresh.export.parent)

    def fail_last(*args, rate_target_hz, seed, training_run_id):
        assert training_run_id == "TR-02"
        if rate_target_hz == 1 and seed == 44:
            raise RuntimeError("Last student failed")
        return fake_student(*args, rate_target_hz=rate_target_hz, seed=seed)

    monkeypatch.setattr(artificial_compute, "train_student", fail_last)
    with (
        pytest.raises(RuntimeError, match="Last student failed"),
        train.bank_stage(models.configuration()) as run,
    ):
        for cell in models.CANONICAL_CELLS:
            make_cell(
                run.export,
                cell,
                models.training_settings(cell, *models.cell_samples_epochs(cell)),
            )
        train.train_students(run, run.export, "TR-02")
    assert tree_digest(fresh.export.parent) == before


def test_stale_preview_and_control_isolation(fresh, tmp_path, monkeypatch, capsys):
    from experiments.recordings import describe_trial, trial_summary

    sources = dataset.sources()
    slot = tmp_path / "experiments/exp180/data/live"
    monkeypatch.setattr(compute, "SLOT", slot)
    details = describe_trial(
        "exp180", "compute", sources.configuration, sources.originals
    )
    write_json_atomic(slot / "compute/details.json", details)
    write_json_atomic(slot / "compute/run.json", trial_summary(details))
    tasks = {
        k: dict(
            precision="highest",
            source_hashes=sources.hashes(k),
            implementation=compute.implementation(k),
        )
        for k in recipe.TASKS
    }
    tasks["baseline"]["precision"] = "auto"
    tasks["frequency"]["source_hashes"][fresh.run_id] = "outdated"
    write_json_atomic(slot / "compute/tasks.json", tasks)
    digest = tree_digest(slot)
    compute.compute(["coupling"], dry=True)
    preview = json.loads(capsys.readouterr().out)
    assert set(preview["stale"]) == {"baseline", "frequency"}
    assert {row["task"] for row in preview["execute"]} == {
        "coupling",
        "frequency",
        "participation",
        "baseline",
        "artificial",
        "decision_budget",
    }
    assert digest == tree_digest(slot)
    with pytest.raises(ValueError, match="outside experiments"):
        compute.compute(list(recipe.TASKS), dry=True, control_dir=slot)


def test_precision_cannot_be_overridden():
    for factory in (models.artificial_configuration, artificial.configuration):
        with pytest.raises(ValueError, match="highest"):
            factory(precision="auto")
    with pytest.raises(ValueError):
        precision.require_cuda_report(dict(requested="highest", observed=[]))
    with pytest.raises(ValueError):
        precision.require_cuda_report(
            dict(
                requested="highest",
                observed=[dict(CUDA_REPORT["observed"][0], device="cpu")],
            )
        )


def test_v22_figure_evidence(fresh, tmp_path, monkeypatch):
    from experiments.exp180.slides import figures

    sources = dataset.sources()
    config = sources.configuration
    root = tmp_path / "fixture"
    analysis = root / "analyse"
    computed = root / "compute"
    write_json_atomic(
        computed / "details.json",
        dict(
            run_id="example",
            inputs={k: v.reference for k, v in sources.originals.items()},
            execution={"configuration": config},
        ),
    )
    write_json_atomic(
        analysis / "details.json",
        dict(
            inputs={"compute": {"run_id": "example"}},
            execution={"configuration": config},
        ),
    )
    write_json_atomic(computed / "selection.json", sources.fingerprints)
    tasks = {
        k: dict(precision="highest", source_hashes=sources.hashes(k))
        for k in recipe.TASKS
    }
    write_json_atomic(computed / "tasks.json", tasks)
    write_json_atomic(
        analysis / "numbers.json",
        dict(schema="exp180.sources/v3", sources=config["sources"], tasks=tasks),
    )
    data = dict.fromkeys(
        (
            "pool_reduction",
            "decision_budget",
            "decay_tradeoff",
            "onset",
            "classifiers",
            "loop_transfer",
            "training",
            "participation",
            "perturbations",
            "jitter",
            "timestep",
            "streams",
        )
    )
    data["schema"] = "exp180.coordinates/v2"
    monkeypatch.setattr(figures, "load_coordinates", lambda src: data)
    assert figures.read_evidence(analysis, computed) == (data, config["sources"])
    tasks["artificial"]["source_hashes"][fresh.run_id] = "different"
    write_json_atomic(computed / "tasks.json", tasks)
    with pytest.raises(ValueError, match="selection or precision"):
        figures.read_evidence(analysis, computed)


def test_collect_parallel_candidate(fresh, tmp_path):
    import shutil

    external = tmp_path / "batch"
    for cell in models.CANONICAL_CELLS:
        name = cell["name"]
        shutil.copytree(
            fresh.unit(name), external / name, ignore=shutil.ignore_patterns("probe")
        )
    output = tmp_path / "candidate"
    inventory = train.copy_bank(external, output / "cells")
    assert inventory
    train.promote_cells(output)
    for cell in models.CANONICAL_CELLS:
        if cell["seed"] == 42:
            name = cell["name"]
            shutil.copytree(fresh.unit("snapshots", name), output / "snapshots" / name)
    train.require_base_results(output)
    probe = output / "snapshots/coba__canonical__seed42/recording.npz"
    probe.rename(output / "held.npz")
    with pytest.raises(ValueError, match="Incomplete probe"):
        train.require_base_results(output)
    (output / "held.npz").rename(probe)
    for student in fresh.details["students"]:
        shutil.copytree(fresh.unit("students", student), output / "students" / student)
    candidate = SimpleNamespace(export=output, details={"execution": fresh.details["execution"]})
    train.group_training_outputs(candidate)
    assert candidate.details["unit_paths"] == fresh.details["unit_paths"]
    assert training_digest(output) == training_digest(fresh.directory)


def test_validation_contracts_and_pool_seed(archives):
    from experiments.exp180.code.custom.pool_size import recipe as pool
    from libraries.rerun_evidence import validate_draws

    bank = archives[archives.bank]
    old = load_json(bank.file("ping__off__seed42", "config.json"))[
        "validation_encoder_draws"
    ]
    new = models.validation_protocol()
    validate_draws(old)
    validate_draws(new, native=True)
    assert "input_rate_seeds" not in new and "encoder_seeds" not in new
    with pytest.raises(ValueError):
        validate_draws(old, native=True)
    for bad in (
        dict(new, root_seed=42),
        dict(new, epoch=1),
        dict(old, input_rate_seeds=[]),
    ):
        with pytest.raises(ValueError):
            validate_draws(bad)
    cfg = pool.configuration(source_run=bank.run_id, source_digest="fixture")
    assert cfg["raster_encoder_seed"] == old["encoder_seeds"][0] == 20260415


def test_archived_reference_statistics(archives):
    """Feed saved spikes to the production reducer, without executing a network."""
    from snnlab import analysis

    from experiments.exp022.code.custom.observations import Reference

    bank = archives[archives.bank]
    seen = 0
    for cell in models.CANONICAL_CELLS:
        if cell["seed"] != 42:
            continue
        dt = cell["dt_ms"]
        with np.load(
            bank.file("snapshots", cell["name"], "recording.npz")
        ) as recording:
            e, i = recording["spk_e"], recording["spk_i"]
        batch = SimpleNamespace(
            sample_count=1,
            dt_ms=dt,
            signals={
                "E.spikes": torch.from_numpy(e[:, None]),
                "I.spikes": torch.from_numpy(i[:, None]),
            },
        )
        reducer = Reference({})
        reducer.add(batch)
        result = reducer.finish()
        rhythm = analysis.rhythmicity_metrics(e, dt)
        expected = dict(
            rate_e=analysis.firing_rate(e, dt),
            rate_i=analysis.firing_rate(i, dt),
            cv=analysis.population_spike_count_cv(e, dt),
            act=analysis.active_fraction(e),
            contrast=rhythm["contrast"],
            lobe_lag_ms=rhythm["lobe_lag"],
            trough_lag_ms=rhythm["trough_lag"],
            iei_mode_lag_ms=rhythm["iei_mode_lag"],
            lobe_to_trough=rhythm["lobe_to_trough"],
        )
        assert {k: result[k] for k in expected} == expected
        seen += 1
    assert seen == 34


def test_tr05_contrast_coverage(tmp_path, monkeypatch):
    """Both plotting paths must handle all four cases without writing a figure."""
    from experiments.exp022.report import figures as upstream
    from experiments.exp180.code.custom.recurrent_learning import analyse as learning
    from experiments.exp180.slides import figures as downstream

    conditions = (
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    )
    examples = [
        (0.6, 0.4, 0.0),
        (0.6, 0.4, None),
        (0.6, None, None),
        (None, None, None),
    ]
    cells, curves, outcomes = [], [], {}
    write_json_atomic(tmp_path / "details.json", {})
    for tag, values in zip(conditions, examples, strict=True):
        metrics, endpoints = [], []
        for seed, contrast in zip((42, 43, 44), values, strict=True):
            name = f"{tag}_{seed}"
            final = dict(
                ep=50, contrast=contrast, acc=85, test_rate_e=3, test_rate_i=40
            )
            if contrast is None:
                final["contrast_reason"] = "no_measurable_trough"
            metric = dict(
                training_cell_name=name, training_run_id="TR-05", epochs=[final]
            )
            write_json_atomic(tmp_path / name / "metrics.json", metric)
            cells.append(dict(name=name, seed=seed, tag=tag, rate_e=3, rate_i=40))
            curves.append(dict(name=name, epochs=[50], accuracy_pct=[85]))
            metrics.append(metric)
            endpoints.append(dict(acc=85, e_rate_hz=3, i_rate_hz=40))
        result = learning.final_outcomes(endpoints, metrics)
        outcomes[tag] = result
        assert all(result[k]["n"] == 3 for k in ("acc", "e_rate_hz", "i_rate_hz"))
        contrast = result["contrast"]
        assert contrast["seeds"] == [42, 43, 44]
        assert contrast["values"] == list(values)
        assert contrast["n_total"] == 3 and contrast["n"] == 3 - values.count(None)
        assert (contrast["sem"] is None) == (contrast["n"] < 2)
        assert (contrast["mean"] is None) == (contrast["n"] == 0)
        json.dumps(result, allow_nan=False)
    assert outcomes[conditions[1]]["contrast"]["sem"] == pytest.approx(0.1)

    def verify(axis, rates):
        assert len(rates.patches) == 8
        np.testing.assert_allclose(
            [b.get_height() for b in axis.patches], [1 / 3, 0.5, 0.6]
        )
        assert [t.get_text().splitlines()[-1] for t in axis.get_xticklabels()] == [
            "3/3",
            "2/3",
            "1/3",
            "0/3",
        ]
        assert all(np.isfinite(note.xy[1]) for note in axis.texts)
        assert len(axis.texts) == 4
        errors = axis.containers[0].lines[2][0].get_segments()
        assert len(errors[2]) == 0

    def inspect(fig, name):
        try:
            assert name == "learning"
            verify(*fig.axes)
        finally:
            upstream.plt.close(fig)

    monkeypatch.setattr(upstream, "save", inspect)
    upstream.draw_learning(tmp_path, cells, curves)
    fig, axis = downstream.plt.subplots()
    try:
        verify(axis, downstream.plot_training_overlay(dict(outcomes=outcomes), axis))
    finally:
        downstream.plt.close(fig)


def test_tr05_missing_is_distinct_from_undefined(tmp_path):
    from experiments.exp180.code.custom.recurrent_learning import evidence

    bank = SimpleNamespace(unit=lambda name: tmp_path)
    contract = dict(cells=[dict(cell_name="cell")], configs={"cell": {"epochs": 1}})
    row = dict(ep=1, acc=90, rate_e=1, rate_i=2)
    for fields in (
        {},
        dict(contrast=None),
        dict(contrast=True),
        dict(contrast=2.0),
        dict(contrast=None, contrast_reason="no_excitatory_spikes"),
        dict(contrast=0.0),
    ):
        doc = dict(epochs=[dict(row, **fields)], best_epoch=1, best_acc=90)
        write_json_atomic(tmp_path / "metrics.json", doc)
        if "contrast_reason" in fields or fields == dict(contrast=0.0):
            assert evidence.histories(bank, contract)["cell"] == doc
        else:
            with pytest.raises(ValueError, match="contrast"):
                evidence.histories(bank, contract)


@pytest.fixture
def frozen_bank(tmp_path, monkeypatch):
    """Prepare a real manifest under a temporary checkout with a synthetic identity."""
    monkeypatch.setattr(train, "REPO", tmp_path)
    monkeypatch.setattr(train, "git_identity", lambda repo: ("clean", False))
    monkeypatch.setattr(
        train,
        "execution_identity",
        lambda: dict(dataset_files={}, source={}, versions={}, runtime={}),
    )
    monkeypatch.setattr(train, "_gpu_metadata", lambda: {})
    monkeypatch.setattr(hpc, "REPO", tmp_path)
    monkeypatch.setattr(hpc, "runtime", lambda cache: None)
    code = dict(git_commit="clean", dirty=False, code_dirty=False)
    monkeypatch.setattr(hpc, "capture_code", lambda *args: code)
    folder = tmp_path / "work/bank"
    train._handle_bank_cli(["--bank-create", str(folder)])
    manifest = train._checked_bank_manifest(folder / "bank.json")
    plan = hpc.build_plan(folder / "bank.json", manifest, code, tmp_path, None)
    write_json_atomic(folder.parent / "plan.json", plan)
    return plan, manifest, folder


def test_frozen_plan_rejects_drift(frozen_bank):
    import copy

    plan, manifest, _ = frozen_bank
    assert hpc.check_plan(plan)["compute_run_id"] == manifest["compute_run_id"]
    for field in ("cap", "walltime", "after"):
        altered = copy.deepcopy(plan)
        altered["stages"]["parents"][field] = "changed"
        with pytest.raises(ValueError, match="assignment"):
            hpc.check_plan(altered)
    for field in ("compute_run_id", "manifest_sha256", "account", "mnist_cache"):
        with pytest.raises(ValueError, match="changed"):
            hpc.check_plan(dict(plan, **{field: "different"}))
    plan["indices"]["tr01"].append(6)
    with pytest.raises(ValueError, match="assignment"):
        hpc.check_plan(plan)


def test_full_slurm_bank_and_collector_recovery(frozen_bank, tmp_path, monkeypatch):
    """Drive all 120 worker paths, including pin checks, with placeholder tensors."""
    import shutil
    from experiments.exp022.code.custom import artificial_compute, tr01_students

    plan, manifest, folder = frozen_bank
    monkeypatch.setattr(train, "_checked_bank_manifest", lambda _: manifest)

    def compact_stub(run, *, additions=None):
        run.details["retention"] = {"schema": "exp022.portable/v1"}
        if additions is not None:
            assert set(additions) == {c["name"] for c in models.TR01_ARTIFICIAL_CELLS}

    monkeypatch.setattr(train.portable, "compact_bank", compact_stub)
    monkeypatch.setattr(train.portable, "validate_audit", lambda *a: None)
    monkeypatch.setattr(train, "record_snapshot_policy", lambda run: None)
    monkeypatch.setattr(artificial_compute, "train_student", fake_student)
    validate = train._validate_output

    def validate_fake(manifest, row, directory, *, full):
        if row["resource_tier"] == "student":
            validate(manifest, row, directory, full=full)

    monkeypatch.setattr(train, "_validate_output", validate_fake)
    fixtures = tmp_path / "fake"

    def base(spec, directory, samples, epochs):
        make_cell(fixtures, spec, models.training_settings(spec, samples, epochs))
        (fixtures / spec["name"]).rename(directory)

    monkeypatch.setattr(train, "train_cell", base)
    path = folder / "bank.json"
    students = train.student_rows(manifest)

    def run(row):
        assert (
            train._train_bank_cell(
                path, row["name"], student=row["resource_tier"] == "student"
            )
            == 0
        )

    # Students may start before TR-01 or the other sweeps exist.
    for i in plan["indices"]["parents"]:
        run(manifest["cells"][i])
    for row in students:
        run(row)
    extra = tmp_path / "extra"
    with pytest.raises(ValueError, match="missing"):
        tr01_students.train(path, 42, extra)
    for i in plan["indices"]["tr01"]:
        run(manifest["cells"][i])
    # Only the canonical parents are required. No edits to the original bank.
    before = tree_digest(folder)
    for seed in (42, 43, 44):
        result = tr01_students.train(path, seed, extra)
        cfg = load_json(result / "student.json")["configuration"]
        assert cfg["coba_cell"] == f"coba__canonical__seed{seed}"
        assert cfg["ping_cell"] == f"ping__canonical__seed{seed}"
    assert tree_digest(folder) == before
    with pytest.raises(FileExistsError):
        tr01_students.train(path, 42, extra)
    for i in plan["indices"]["sweeps"]:
        run(manifest["cells"][i])

    def no_training(*args, **kwargs):
        pytest.fail("collector must not train")

    monkeypatch.setattr(artificial_compute, "train_student", no_training)
    monkeypatch.setattr(train, "train_cell", no_training)
    row = students[0]
    directory = folder / "students" / row["name"]
    data = load_json(directory / "student.json")
    original = data["configuration"]
    for change in (
        dict(source_run="wrong"),
        dict(seed=44),
        dict(rate_target_hz=5),
        dict(
            source_checkpoints={
                k: dict(v, epoch=49) for k, v in original["source_checkpoints"].items()
            }
        ),
        dict(source_configurations={"coba": {}, "ping": {}}),
    ):
        write_json_atomic(
            directory / "student.json",
            dict(data, configuration=dict(original, **change)),
        )
        with pytest.raises(ValueError):
            train._check_student(
                directory, row, folder / "cells", manifest["compute_run_id"], full=True
            )
    write_json_atomic(directory / "student.json", data)
    run(row)  # Identical bytes with a changed timestamp are still reusable.
    live = tmp_path / "experiments/exp022/data/live/compute"

    def interrupted(*a):
        raise RuntimeError("interrupted probes")

    monkeypatch.setattr(train, "generate_snapshots", interrupted)
    with pytest.raises(RuntimeError, match="interrupted probes"):
        train.finalize_parallel(path, manifest)
    assert not live.exists()
    monkeypatch.setattr(
        train,
        "generate_snapshots",
        lambda _, out: shutil.copytree(fixtures / "snapshots", out),
    )
    assert train.finalize_parallel(path, manifest) == plan["compute_run_id"]
    sources = selection.Sources(bank=read_recording(live))
    assert sources.bank == manifest["compute_run_id"] and len(sources.training) == 6
    assert len(sources[sources.bank].details["execution"]["bank"]["attempts"]) == 120
    assert not list(live.rglob("attempt.json"))
    assert not list(live.rglob("student.json"))
    (folder / "published.json").unlink()
    monkeypatch.setattr(train, "generate_snapshots", interrupted)
    train.finalize_parallel(path, manifest)
    assert load_json(folder / "published.json")["run_id"] == sources.bank

    destination = tmp_path / "extended"
    before = tree_digest(live)
    last = extra / models.TR01_ARTIFICIAL_CELLS[-1]["name"] / "receipt.json"
    receipt = load_json(last)
    write_json_atomic(last, dict(receipt, manifest_sha256="wrong"))
    with pytest.raises(ValueError, match="source campaign"):
        tr01_students.assemble(live, extra, destination)
    assert not destination.exists()
    write_json_atomic(last, dict(receipt, parent_payloads={}))
    with pytest.raises(ValueError, match="source campaign"):
        tr01_students.assemble(live, extra, destination)
    assert not destination.exists()
    write_json_atomic(last, receipt)
    identity = tr01_students.assemble(live, extra, destination)
    extended = read_recording(destination / "compute")
    assert tree_digest(live) == before
    assert identity == extended.run_id != sources.bank
    assert len(list(extended.directory.glob("tr??/*/*/seeds/*"))) == 123
    assert len(extended.details["students"]) == 21
    assert extended.unit("students", "coba_artificial__canonical__seed44") == (
        extended.directory / "tr01/full-mnist/artificial-i/seeds/44"
    )
    from experiments.exp022.code import analyse
    from experiments.exp022.code.custom.artificial_analyse import student_bank

    assert len(list(analyse.students(extended))) == 21
    comparison = selection.Sources(bank=extended)
    assert len(comparison.training) == 6
    assert all(
        "/tr02/" in name and name.endswith("/42") for name in comparison.training
    )
    full = selection.student(
        extended, "coba_artificial__canonical__seed44", None, 44, "TR-01"
    )
    for student in (full, comparison[comparison.training[0]]):
        cfg = student.details["execution"]["configuration"]
        assert cfg["source_run"] == sources.bank
        assert student_bank(student, cfg).run_id == extended.run_id
    with pytest.raises(FileExistsError):
        tr01_students.assemble(live, extra, destination)


@pytest.fixture
def slurm_campaign(frozen_bank, monkeypatch):
    from libraries.hpc import slurm_submit

    plan, manifest, folder = frozen_bank
    case = SimpleNamespace(
        plan=plan,
        manifest=manifest,
        folder=folder,
        receipt=folder / "submissions/0000.json",
        args=SimpleNamespace(
            plan=folder.parent / "plan.json", live=True, test_only=False
        ),
        commands=[],
        queued=[],
        missing=set(),
        accounting=[],
        queries=[],
    )

    def runner(command, **kwargs):
        assert command[0] == "sbatch"
        job = str(100 + len(case.commands))
        case.commands.append(command)
        stage = command[-4]
        if stage == "collect":
            case.accounting.append(f"{job}|FAILED")
        else:
            for i in plan["indices"][stage]:
                case.accounting.append(f"{job}_{i}|COMPLETED")
        return SimpleNamespace(stdout=job, stderr="", check_returncode=lambda: None)

    def query(command):
        case.queries.append(command[0])
        return case.queued if command[0] == "squeue" else case.accounting

    monkeypatch.setattr(hpc, "subprocess", SimpleNamespace(run=runner))
    monkeypatch.setattr(hpc, "submit_pipeline", slurm_submit.submit_pipeline)
    monkeypatch.setattr(hpc.hpc_recovery, "_query", query)
    monkeypatch.setattr(
        train,
        "result_status",
        lambda m, r: dict(
            valid=r["name"] not in case.missing, reasons=["fixture failure"]
        ),
    )
    hpc.review(case.args)
    assert [cmd[-4] for cmd in case.commands] == [
        "tr01",
        "parents",
        "sweeps",
        "students",
        "collect",
    ]
    assert "--dependency=afterok:101" in case.commands[3]
    assert "--dependency=afterok:100:101:102:103" in case.commands[4]
    return case


def test_recover_parent_and_student_with_long_array_active(slurm_campaign, capsys):
    case = slurm_campaign
    case.queued = ["100"]
    case.missing.add("ping__rt5hz__seed43")
    case.args.live = False
    hpc.recover(case.args)
    preview = capsys.readouterr().out
    assert "--array=34%8" in preview and "--array=10%8" in preview
    assert "afterok:100:<parents>:<students>" in preview
    assert len(case.commands) == 5
    assert not case.receipt.with_name("0001.json").exists()
    assert case.queries == ["squeue", "sacct"]
    case.args.live = True
    hpc.recover(case.args)
    assert "--array=34%8" in case.commands[5]
    assert "--dependency=afterok:105" in case.commands[6]
    assert "--dependency=afterok:100:105:106" in case.commands[7]
    linked = load_json(case.receipt.with_name("0001.json"))
    assert linked["context"]["previous"] == "0000.json"
    assert linked["existing_jobs"] == {"tr01": "100"}
    case.queued = ["107"]
    with pytest.raises(ValueError, match="still queued"):
        hpc.recover(case.args)
    assert len(case.commands) == 8


def test_retry_student_then_collector_only(slurm_campaign):
    case = slurm_campaign
    case.missing.add("coba_artificial__rt1hz__seed44")
    hpc.recover(case.args)
    assert "--array=17%8" in case.commands[5]
    assert "--dependency=afterok:105" in case.commands[6]
    case.missing.clear()
    hpc.recover(case.args)
    assert len(case.commands) == 8 and case.commands[7][-4] == "collect"
    assert not any(opt.startswith("--dependency") for opt in case.commands[7])


def test_recovery_refuses_ambiguous_jobs_and_missing_accounting(slurm_campaign):
    case = slurm_campaign
    case.accounting.pop()
    with pytest.raises(ValueError, match="terminal Slurm state"):
        hpc.recover(case.args)
    record = load_json(case.receipt)
    del record["jobs"]["collect"]
    write_json_atomic(case.receipt, record)
    with pytest.raises(ValueError, match="Unconfirmed submission"):
        hpc.recover(case.args)
    assert len(case.commands) == 5


def test_recovery_requires_matching_inactive_owner(slurm_campaign, monkeypatch):
    case = slurm_campaign
    row = case.manifest["cells"][6]
    name = row["name"]
    case.missing.add(name)
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "101")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "6")
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    record, lock = train.acquire_attempt(case.manifest, row)
    case.args.live = False
    hpc.recover(case.args)
    assert lock.exists()
    case.args.live = True
    write_json_atomic(lock, dict(attempt_id="other", cell_name=name))
    with pytest.raises(ValueError, match="lock owner"):
        hpc.recover(case.args)
    assert lock.exists() and len(case.commands) == 5
    write_json_atomic(lock, dict(attempt_id=record["attempt_id"], cell_name=name))
    hpc.recover(case.args)
    assert not lock.exists()
    assert "--array=6%8" in case.commands[5]


def test_recovery_after_publication_never_schedules_trainers(slurm_campaign):
    case = slurm_campaign
    case.missing.add("coba__canonical__seed42")
    run_id = case.manifest["compute_run_id"]
    live = train.REPO / "experiments/exp022/data/live/compute"
    write_json_atomic(live / "run.json", dict(id=run_id))
    hpc.recover(case.args)
    assert len(case.commands) == 6 and case.commands[5][-4] == "collect"
    write_json_atomic(live / "details.json", dict(run_id=run_id))
    write_json_atomic(
        case.folder / "published.json",
        dict(run_id=run_id, details_sha256=file_sha256(live / "details.json")),
    )
    hpc.recover(case.args)
    assert len(case.commands) == 6


def test_recover_sparse_base_after_partial_submission(slurm_campaign):
    case = slurm_campaign
    receipt = load_json(case.receipt)
    for name in ("students", "collect"):
        del receipt["commands"][name]
        del receipt["jobs"][name]
    receipt["status"] = "submitting"
    write_json_atomic(case.receipt, receipt)
    case.missing.update([case.manifest["cells"][i]["name"] for i in (42, 101)])
    case.missing.update([row["name"] for row in case.manifest["students"]])
    hpc.recover(case.args)
    assert "--array=42,101%10" in case.commands[5]
    assert "--array=0-17%8" in case.commands[6]
    assert "--dependency=afterok:105:106" in case.commands[7]
