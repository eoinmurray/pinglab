"""Validate exp049 scientific and execution contracts.

Run with `uv run pytest experiments/exp049/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from pingstore.core import run_root

import numpy as np
from experiments.exp049 import code as exp049
from pingstore.tests.fixtures import payload_digest, write_fixture_json

"""Synthetic staged probes; no production simulations or historical imports."""


import pytest
from experiments.exp049.code import analyse, present, recipe
from experiments.exp049.code import analyse as measurements
from experiments.exp049.code import compute as compute
from experiments.exp049.code import present as plots
from experiments.exp049.code.custom import inputs
from pingstore import core
from pingstore.library import (
    PingstoreError,
    file_sha256,
    load_json,
)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe, "N_E", 200)
    monkeypatch.setattr(recipe, "N_I", 64)
    for module in (compute, analyse, present):
        monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(
        core, "capture_code", lambda *a: {"git_commit": "fixture", "dirty": False}
    )
    monkeypatch.setenv("PINGLAB_SMOKE", "1")
    with core.stage_run(tmp_path, "exp022", "compute") as run:
        for cell in recipe.bank_cells():
            directory = run.export / cell["cell_name"]
            directory.mkdir(parents=True)
            cfg = {
                **recipe.training_settings(cell),
                **recipe.RUNTIME_REQUIREMENTS,
                "n_in": 784,
                "n_out": 10,
                "dataset_split": {
                    "optimizer_train_samples": 6300,
                    "validation_samples": 700,
                    "official_test_samples": 10000,
                    "checkpoint_selection_partition": "validation",
                    "official_test_used_during_training": False,
                    "source_train_partition": "official_mnist_train",
                    "source_test_partition": "official_mnist_test",
                },
                "dt": 0.1,
                "seed": cell["seed"],
                "n_hidden": 200,
                "n_inh": 64,
                "hidden_sizes": [200],
                "ei_strength": {
                    "frozen_ping": 1.0,
                    "trainable_ping_init": 1.0,
                    "trainable_zero_init": 0.0,
                    "trainable_small_init": 0.1,
                }[cell["condition"]],
                "trainable_w_ei": cell["condition"] != "frozen_ping",
                "trainable_w_ie": cell["condition"] != "frozen_ping",
                "ei_ratio": 2.0,
                "recurrent_initial_zero_fraction": 0.0,
                "trainable_w_ee": False,
                "trainable_w_ii": False,
                "w_ee": [0.0, 0.0],
            }
            write_fixture_json(directory / "config.json", cfg)
            cps = {}
            for role, filename, epoch in (
                ("best_validation", "weights.pth", 43),
                ("final_epoch", "weights_final.pth", 50),
            ):
                target = directory / filename
                import torch

                torch.save(
                    {
                        "W_ff.0": torch.full((784, 200), 0.002),
                        "W_ff.1": torch.full((200, 10), 0.002),
                        "W_ee.1": torch.zeros((200, 200)),
                        "W_ii.1": torch.zeros((64, 64)),
                        "W_ei.1": torch.full((200, 64), 0.002),
                        "W_ie.1": torch.full((64, 200), 0.002),
                    },
                    target,
                )
                cps[role] = {
                    "filename": filename,
                    "epoch": epoch,
                    "sha256": file_sha256(target),
                }
            write_fixture_json(
                directory / "metrics.json",
                {
                    "config": cfg,
                    "training_cell_name": cell["cell_name"],
                    "best_epoch": 43,
                    "best_acc": 91.0,
                    "checkpoints": cps,
                    "epochs": [
                        {
                            "ep": ep,
                            "acc": 80 + ep / 10,
                            "rate_e": ep / 2,
                            "rate_i": ep / 5,
                            "contrast": 0.7
                            if cell["condition"] == "frozen_ping"
                            else 0.1,
                            "weight_norms": {}
                            if cell["condition"] == "frozen_ping"
                            else {"W_ei.1": ep * 0.01, "W_ie.1": ep * 0.02},
                            "test_rate_e": ep / 3,
                            "test_rate_i": ep / 4,
                        }
                        for ep in range(1, 51)
                    ],
                },
            )
    calls = []

    def simulate(train_dir, train, checkpoint, cfg, data, export, device):
        for job in (j for j in recipe.jobs(cfg) if j["cell_name"] == train_dir.name):
            calls.append(job)
            out = export / job["path"]
            out.mkdir(parents=True)
            if job["kind"] == "weights_dump":
                matrices = {
                    key: np.full(
                        (200, 64) if key.startswith("W_ei") else (64, 200),
                        0.001 if key.endswith("init") else 0.002,
                        dtype=np.float32,
                    )
                    for key in recipe.WEIGHT_ARRAYS
                }
                np.savez_compressed(
                    out / "weights_dump.npz",
                    W_ei_1_init=matrices["W_ei_1_init"],
                    W_ie_1_init=matrices["W_ie_1_init"],
                    W_ei_1_trained=matrices["W_ei_1_trained"],
                    W_ie_1_trained=matrices["W_ie_1_trained"],
                )
            elif job["kind"] == "snapshot":
                e, i = (
                    np.zeros((2000, 200), dtype=bool),
                    np.zeros((2000, 64), dtype=bool),
                )
                e[::20, ::2] = True
                i[::30] = True
                np.savez_compressed(
                    out / "recording.npz",
                    dt=0.1,
                    n_e=200,
                    n_i=64,
                    label=7,
                    spk_e=e,
                    spk_i=i,
                )
            else:
                n = job["samples"]
                pop = np.tile(
                    (
                        20 + 10 * np.sin(2 * np.pi * 60 * np.arange(2000) * 0.0001)
                    ).astype(np.float32),
                    (n, 1),
                )
                np.savez_compressed(
                    out / "pop_traces.npz", dt=np.float32(0.1), pop_e=pop
                )
                write_fixture_json(
                    out / "metrics.json",
                    {
                        "config": {
                            **train,
                            "load_weights": f"{job['cell_name']}/weights_final.pth",
                            "evaluation_partition": "official_mnist_test",
                            "evaluation_samples": n,
                        },
                        "best_acc": 90.0,
                        "n_correct": n * 9 // 10,
                        "n_total": n,
                        "rates_hz": {"hid": 20.0, "inh": 10.0},
                    },
                )
        return []

    monkeypatch.setattr(
        compute,
        "evaluation",
        lambda _: (
            np.zeros((1, 784), np.float32),
            np.zeros(1, np.int64),
            np.zeros(1, np.int64),
        ),
    )
    monkeypatch.setattr(compute, "evaluate_cell", simulate)
    return tmp_path, run.run_id, calls


def resign(directory):
    path = directory / "details.json"
    record = load_json(path)
    record["payload_digest"] = payload_digest(directory)
    write_fixture_json(path, record)


def test_inputs_allow_upstream_metadata_amendment(lab):
    root, bank, _ = lab
    cid = compute.compute(bank)
    p = run_root(root / "experiments", bank) / "details.json"
    d = load_json(p)
    d["execution"]["extra"] = "changed"
    write_fixture_json(p, d)
    assert analyse.analyse(cid).endswith("-analyse")


def test_failed_simulation_never_completes(lab, monkeypatch):
    root, bank, _ = lab

    def fail(*a, **k):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(compute, "evaluate_cell", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        compute.compute(bank)
    assert not list((root / "experiments/exp049/data").glob("exp049-*-compute"))
    assert list((root / "experiments/exp049/data").glob(".exp049-*-compute.tmp"))


def test_v2_and_wrong_stage_inputs_are_rejected(lab):
    root, bank_id, _ = lab
    cid = compute.compute(bank_id)
    with pytest.raises(PingstoreError, match="not a"):
        present.present(cid)
    path = run_root(root / "experiments", cid) / "details.json"
    record = load_json(path)
    record["schema"] = "pingstore.run/v2"
    write_fixture_json(path, record)
    with pytest.raises(PingstoreError):
        analyse.analyse(cid)


def test_source_readme_change_during_compute_is_allowed(lab, monkeypatch):
    root, bank_id, _ = lab
    original = compute.evaluate_cell

    def simulate(*args, **kwargs):
        result = original(*args, **kwargs)
        path = run_root(root / "experiments", bank_id) / "README.md"
        path.write_text("changed while running\n")
        return result

    monkeypatch.setattr(compute, "evaluate_cell", simulate)
    identity = compute.compute(bank_id)
    assert (run_root(root / "experiments", identity)).is_dir()


def test_present_rejects_resigned_incomplete_analysis(lab):
    root, bank_id, _ = lab
    cid = compute.compute(bank_id)
    aid = analyse.analyse(cid)
    source = inputs.source(root, aid, "analyse")
    path = source.export / "results.json"
    result = load_json(path)
    result["summary"].pop()
    write_fixture_json(path, result)
    resign(source.directory)
    with pytest.raises(PingstoreError, match="incomplete"):
        present.present(aid)
    assert not list((root / "experiments/exp049/data").glob("*-present"))


def test_independent_stages_preserve_roles_and_never_publish(lab, monkeypatch):
    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    cid = compute.compute(bank_id)
    assert len(calls) == 28
    c = inputs.source(root, cid, "compute")
    for filename, keys in recipe.ARRAYS.items():
        for path in c.export.rglob(filename):
            with np.load(path) as data:
                assert set(data.files) == set(keys)
    monkeypatch.setattr(
        compute, "evaluate_cell", lambda *a, **k: pytest.fail("downstream simulation")
    )
    aid = analyse.analyse(cid)
    a = inputs.source(root, aid, "analyse")
    result = load_json(a.export / "results.json")
    assert len(result["summary"]) == 12
    assert {r["f_gamma_hz"] for r in result["summary"]} == {60.0}
    assert {r["epoch"] for r in result["checkpoint_provenance"]} == {50}
    assert result["plot_data"]["cards"]["frozen_ping"]["curves"]["rate_e"]["last"] == 25
    assert result["epoch_curves"]["frozen_ping__seed42"]["rate_e"][-1] == 50 / 3
    for name in (
        "endpoint",
        "trajectories",
        "raster",
        "card",
        "weight_distributions",
        "final_outcomes",
    ):
        monkeypatch.setattr(
            measurements, name, lambda *a, **k: pytest.fail("presentation measurement")
        )
    save_figure = plots.save_figure

    def check_card_labels(fig, path, **kwargs):
        if path.name.startswith("card__"):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes:
                for text in ax.texts:
                    if text.get_text().startswith("mean peak"):
                        bounds = text.get_window_extent(renderer)
                        assert ax.bbox.contains(bounds.x0, bounds.y0)
                        assert ax.bbox.contains(bounds.x1, bounds.y1)
        save_figure(fig, path, **kwargs)

    monkeypatch.setattr(plots, "save_figure", check_card_labels)
    pid = present.present(aid)
    p = inputs.source(root, pid, "present")
    assert {f.name for f in p.export.iterdir()} == {
        "numbers.json",
        *recipe.FIGURES,
    }
    assert p.details["inputs"] == {"analysis": a.reference}
    assert not (root / ".artifacts").exists()
    bank.check_unchanged()


@pytest.mark.parametrize(
    "fault", ["samples", "weights", "snapshot", "trace", "missing"]
)
def test_invalid_resigned_compute_is_rejected(lab, fault):
    root, bank, _ = lab
    cid = compute.compute(bank)
    c = inputs.source(root, cid, "compute")
    kind = {"weights": "weights_dump", "snapshot": "snapshot"}.get(fault, "infer")
    job = next(
        j for j in recipe.jobs(recipe.configuration(smoke=True)) if j["kind"] == kind
    )
    directory = c.unit(job["path"]) if kind == "infer" else None
    if fault == "samples":
        assert directory is not None
        path = directory / "metrics.json"
        m = load_json(path)
        m["n_total"] -= 1
        write_fixture_json(path, m)
    elif fault == "missing":
        assert directory is not None
        (directory / "pop_traces.npz").unlink()
    else:
        filename, key = {
            "weights": ("weights_dump.npz", "W_ei_1_trained"),
            "snapshot": ("recording.npz", "spk_e"),
            "trace": ("pop_traces.npz", "pop_e"),
        }[fault]
        path = c.file(job["path"], filename)
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        arrays[key] = np.full_like(arrays[key], -1, dtype=np.float32)
        np.savez(path, **arrays)
    resign(c.directory)
    with pytest.raises((PingstoreError, OSError, ValueError)):
        analyse.analyse(cid)
    assert not list((root / "experiments/exp049/data").glob("*-analyse"))


def test_degenerate_psd_and_history_null_semantics():
    arrays = (np.zeros((2, 2), np.float32),) * 4
    endpoint = measurements.endpoint(
        {"dt": 0.1},
        {"best_acc": 80, "rates_hz": {"hid": 0, "inh": 0}},
        np.zeros((3, 2000), np.float32),
        arrays,
    )
    assert measurements.clean(endpoint)["f_gamma_hz"] is None
    rows = [
        {
            "ep": 1,
            "acc": 80,
            "rate_e": 7,
            "rate_i": 10,
            "test_rate_e": None,
            "contrast": None,
        },
        {"ep": 2, "acc": 90, "rate_e": 9, "rate_i": 11, "contrast": 0.2},
    ]
    curve = measurements.epoch_curve(rows, "trainable_ping_init")
    assert curve["rate_e"] == [None, 9]
    assert (
        "rate_e"
        not in measurements.trajectories({"x": curve})["trainable_ping_init"]["panels"]
    )
    assert measurements.rhythmicity({"x": curve})["epoch1_contrast_trainable"] == 0.2


def test_trajectory_labels_and_limits_preserve_saved_measurements(
    tmp_path, monkeypatch
):
    from matplotlib.collections import LineCollection

    curves = {
        cond: measurements.epoch_curve(
            [
                {
                    "ep": ep,
                    "acc": 80 + ep,
                    "rate_e": 7,
                    "rate_i": 8,
                    "test_rate_e": 120 + ep,
                    "test_rate_i": 160 + ep,
                    "contrast": 0.9 if cond == "frozen_ping" else 0.1,
                }
                for ep in range(1, 4)
            ],
            cond,
        )
        for cond in recipe.COND_ORDER
    }
    data = {"trajectories": measurements.trajectories(curves), "last_epoch": 3}
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda fig, *a, **k: figures.append(fig))
    plots.fig_training_curves(data, tmp_path / "training", "fixture")
    axes = figures[-1].axes
    assert axes[0].get_ylabel() == "Validation accuracy (%)"
    assert axes[3].get_ylabel() == "Reference contrast R"
    for ax, key in zip(axes[1:3], ("rate_e", "rate_i"), strict=True):
        for line, cond in zip(ax.lines, recipe.COND_ORDER, strict=True):
            saved = data["trajectories"][cond]["panels"][key]
            np.testing.assert_array_equal(line.get_ydata(), saved["mean"])
            assert ax.get_ylim()[1] >= max(saved["hi"])

    for render in (plots.fig_phase_portrait, plots.fig_acc_rate_trajectory):
        render(data, tmp_path / render.__name__, "fixture")
        ax = figures[-1].axes[0]
        assert ax.get_xlabel() == "Validation E rate (Hz)"
        assert not ax.lines  # No inferred rate boundary.
        assert not ax.patches  # No shaded basin.
        assert any("epoch 1" in text.get_text() for text in ax.texts)
        assert all("epoch 0" not in text.get_text() for text in ax.texts)
        segments = [c for c in ax.collections if isinstance(c, LineCollection)]
        conditions = recipe.COND_ORDER
        if render is plots.fig_phase_portrait:
            conditions = [c for c in conditions if c != "frozen_ping"]
        for line, cond in zip(segments, conditions, strict=True):
            saved = data["trajectories"][cond]["phase"]
            key = "p" if render is plots.fig_phase_portrait else "a"
            points = np.column_stack((saved["e"], saved[key]))
            np.testing.assert_array_equal(
                line.get_segments(), np.stack((points[:-1], points[1:]), axis=1)
            )


def test_production_recipe_and_raster_selection(tmp_path):
    jobs = recipe.jobs(recipe.configuration())
    assert len(jobs) == 28 and len({j["path"] for j in jobs}) == 28
    assert {j["samples"] for j in jobs if j["kind"] == "infer"} == {1000}
    e = np.arange(20 * 256).reshape(20, 256) % 3 == 0
    i = np.arange(20 * 128).reshape(20, 128) % 5 == 0
    np.savez(
        tmp_path / "recording.npz", spk_e=e[:, None, :], spk_i=i[:, None, :], label=7
    )
    data = measurements.raster(tmp_path, {"dt": 0.1, "t_ms": 2.0})
    rng = np.random.default_rng(42)
    ei = np.sort(rng.choice(256, 200, replace=False))
    ii = np.sort(rng.choice(128, 50, replace=False))
    et, en = np.where(e[:, ei])
    it, inn = np.where(i[:, ii])
    for key, values in (
        ("e_t", et * 0.1),
        ("e_n", en),
        ("i_t", it * 0.1),
        ("i_n", inn),
    ):
        np.testing.assert_array_equal(data[key], values)


def test_smoke_and_single_sample_inference_caps():
    cfg = recipe.configuration(smoke=True)
    jobs = recipe.jobs(cfg)
    assert {j["samples"] for j in jobs if j["kind"] == "infer"} == {100}
    assert {j["sample_index"] for j in jobs if j["kind"] == "snapshot"} == {0}
    assert cfg["evaluation_batch_size"] == 64


@pytest.mark.parametrize("fault", ["training_recipe", "history", "final_epoch"])
def test_bank_contract_rejects_resigned_mismatches(lab, fault):
    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    directory = bank.export / recipe.cell_name("frozen_ping", 42)
    path = directory / ("config.json" if fault == "training_recipe" else "metrics.json")
    record = load_json(path)
    if fault == "training_recipe":
        record["hidden_sizes"] = [999]
    elif fault == "history":
        record["epochs"].pop()
    else:
        record["checkpoints"]["final_epoch"]["epoch"] = 49
    write_fixture_json(path, record)
    resign(bank.directory)
    with pytest.raises((PingstoreError, RuntimeError)):
        compute.compute(bank_id)
    assert not calls
    assert not list((root / "experiments/exp049/data").glob("exp049-*-compute"))


def test_weight_summaries_keep_e_to_i_and_i_to_e_pruning_separate():
    w_ei = exp049.weight_summary(np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.3]))
    w_ie = exp049.weight_summary(np.array([0.4, 0.5, 0.6]), np.array([0.4, 0.5, 0.6]))

    assert w_ei["trained_zero_fraction"] == 2 / 3
    assert w_ie["trained_zero_fraction"] == 0.0
    assert w_ei["trained_mean"] != w_ie["trained_mean"]


def test_weight_distributions_retain_network_values_and_equal_weight_pooling():
    arrays = [
        (
            np.array([[0.0, float(seed)]]),
            np.array([[float(seed), float(seed)]]),
            np.array([[0.0, 2.0 * seed]]),
            np.array([[2.0 * seed, 2.0 * seed]]),
        )
        for seed in (1, 2, 3)
    ]

    distributions = measurements.weight_distributions(arrays)

    for direction in ("ei", "ie"):
        entry = distributions[direction]
        assert len(entry["per_network"]) == 3
        for phase in ("init", "trained"):
            pooled_mean = entry["stats"][f"{phase}_mean"]
            network_means = [r[f"{phase}_mean"] for r in entry["per_network"]]
            assert pooled_mean == pytest.approx(np.mean(network_means))
            pooled_positive = 1 - entry["stats"][f"{phase}_zero_fraction"]
            network_positive = [
                1 - r[f"{phase}_zero_fraction"] for r in entry["per_network"]
            ]
            assert pooled_positive == pytest.approx(np.mean(network_positive))


def test_final_outcomes_uses_sample_sem_and_raw_final_contrast():
    endpoints = [dict(acc=v, e_rate_hz=2 * v, i_rate_hz=0) for v in (1, 2, 3)]
    metrics = [{"epochs": [{"contrast": 99}, {"contrast": v}]} for v in (0.1, 0.2, 0.3)]
    result = measurements.final_outcomes(endpoints, metrics)
    assert result["acc"]["n"] == 3
    assert result["acc"]["mean"] == 2
    assert result["acc"]["sem"] == pytest.approx(1 / np.sqrt(3))
    assert result["contrast"]["mean"] == pytest.approx(0.2)
    assert result["contrast"]["sem"] == pytest.approx(0.1 / np.sqrt(3))
    assert result["i_rate_hz"]["sem"] == 0


def test_reconstructed_initial_parameters_preserve_rng_and_condition_scaling():
    import torch

    train = {
        **recipe.training_settings(recipe.bank_cells()[0]),
        "n_in": 784,
        "n_out": 10,
        "ei_ratio": 2.0,
        "n_hidden": 12,
        "n_inh": 4,
    }
    state = torch.get_rng_state().clone()
    initial = recipe.initial_parameters(train)
    assert torch.equal(state, torch.get_rng_state())
    small = recipe.initial_parameters({**train, "ei_strength": 0.1})
    zero = recipe.initial_parameters({**train, "ei_strength": 0.0})
    for name in ("input_to_E.weight", "readout_projection.weight"):
        assert torch.equal(initial[name], small[name])
        assert torch.equal(initial[name], zero[name])
    for name in ("E_to_I.weight", "I_to_E.weight"):
        torch.testing.assert_close(small[name], initial[name] * 0.1)
        assert not torch.count_nonzero(zero[name])
    assert (initial["input_to_E.weight"] == 0).float().mean().item() == pytest.approx(
        0.95, abs=0.01
    )


@pytest.mark.parametrize("missing", [True, False])
def test_historical_unspecified_ee_requires_zero_checkpoint(lab, missing):
    from experiments.exp049.code.custom import evidence

    root, bank_id, _ = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    directory = bank.export / recipe.bank_cells()[0]["cell_name"]
    cfg = load_json(directory / "config.json")
    if missing:
        cfg.pop("w_ee")
    else:
        cfg["w_ee"] = None
    write_fixture_json(directory / "config.json", cfg)
    evidence.training_contract(bank.export)
    import torch

    path = directory / "weights_final.pth"
    state = torch.load(path, weights_only=True)
    state["W_ee.1"][0, 0] = 0.1
    torch.save(state, path)
    metrics = load_json(directory / "metrics.json")
    metrics["checkpoints"]["final_epoch"]["sha256"] = file_sha256(path)
    write_fixture_json(directory / "metrics.json", metrics)
    with pytest.raises(PingstoreError, match="same-population"):
        evidence.training_contract(bank.export)


def test_paired_rasters_preserve_stage_inputs_and_reject_unmatched_drive(
    lab, monkeypatch
):
    import shutil

    root, bank_id, _ = lab
    cid = compute.compute(bank_id)
    source = inputs.source(root, cid, "compute")
    _, bank, contract = inputs.compute_evidence(root, source)
    cfg = recipe.raster_configuration()
    drive = np.zeros((2000, 1, 784), np.float32)
    with inputs.execution(
        root,
        "compute",
        sources={"endpoints": source, "bank": bank},
        configuration=cfg,
    ) as paired:
        np.savez_compressed(
            paired.export / "input.npz",
            pixels=np.zeros((28, 28)),
            label=7,
            spikes=drive,
        )
        entries = []
        for cond in recipe.COND_ORDER:
            name = recipe.cell_name(cond, cfg["seed"])
            checkpoint = next(
                r for r in contract["checkpoints"] if r["training_cell"] == name
            )
            for stage in cfg["stages"]:
                filename = f"{stage}/{name}/recording.npz"
                path = paired.export / filename
                path.parent.mkdir(parents=True)
                shutil.copyfile(source.file("snapshot", name, "recording.npz"), path)
                entries.append(
                    dict(
                        condition=cond,
                        stage=stage,
                        file=filename,
                        checkpoint=checkpoint if stage == "after" else None,
                        encoded_spikes_sha256=compute.array_digest(drive),
                    )
                )
        write_fixture_json(
            paired.export / "paired-rasters.json", dict(config=cfg, entries=entries)
        )
    aid = analyse.analyse(cid, raster_source=paired.run_id)
    analysis = inputs.source(root, aid, "analyse")
    result = load_json(analysis.export / "results.json")
    assert len(result["paired_rasters"]) == 8
    assert analysis.details["inputs"]["paired"]["run_id"] == paired.run_id
    monkeypatch.setattr(
        measurements,
        "raster",
        lambda *a: pytest.fail("presentation simulation/measurement"),
    )
    captured = []
    original = plots.save_figure

    def inspect(fig, path, **kwargs):
        if path.name == "before_after_rasters":
            captured.append(fig)
            assert len(fig.axes) == 9  # Eight rasters and one image.
            for left, right in zip(fig.axes[:8:2], fig.axes[1:8:2], strict=True):
                assert left.get_xlim() == right.get_xlim() == (0, 200)
                assert left.get_ylim() == right.get_ylim()
                for a, b in zip(left.collections, right.collections, strict=True):
                    np.testing.assert_array_equal(a.get_offsets(), b.get_offsets())
        original(fig, path, **kwargs)

    monkeypatch.setattr(plots, "save_figure", inspect)
    pid = present.present(aid)
    presentation = inputs.source(root, pid, "present")
    assert captured
    for suffix in ("svg", "pdf", "png"):
        assert presentation.file(f"before_after_rasters.{suffix}").is_file()
    path = paired.export / "paired-rasters.json"
    saved = load_json(path)
    saved["entries"][0]["encoded_spikes_sha256"] = "0" * 64
    write_fixture_json(path, saved)
    resign(paired.directory)
    with pytest.raises(PingstoreError, match="input or checkpoint"):
        analyse.analyse(cid, raster_source=paired.run_id)


def test_native_paired_replay_resets_state_between_columns(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace

    import torch

    cond = "frozen_ping"
    name = recipe.cell_name(cond, 42)
    train = {
        **recipe.training_settings(recipe.bank_cells()[0]),
        **recipe.RUNTIME_REQUIREMENTS,
        "n_in": 784,
        "n_out": 10,
        "n_hidden": 12,
        "n_inh": 4,
        "t_ms": 5.0,
    }
    initial = recipe.initial_parameters(train)
    checkpoint_dir = tmp_path / "bank" / name
    checkpoint_dir.mkdir(parents=True)
    checkpoint_path = checkpoint_dir / "weights_final.pth"
    torch.save(
        {
            **{
                key: initial[param]
                for param, key in recipe.CHECKPOINT_PARAMETERS.items()
            },
            "W_ee.1": torch.zeros((12, 12)),
            "W_ii.1": torch.zeros((4, 4)),
        },
        checkpoint_path,
    )
    saved = tmp_path / "source" / "weights_dump" / name
    saved.mkdir(parents=True)
    np.savez_compressed(
        saved / "weights_dump.npz", **recipe.initial_recurrence(train)[0]
    )
    contract = dict(
        configs={name: train},
        checkpoints=[
            dict(
                training_cell=name,
                filename="weights_final.pth",
                sha256=file_sha256(checkpoint_path),
            )
        ],
    )
    source = SimpleNamespace(file=lambda *parts: tmp_path / "source" / Path(*parts))
    bank = SimpleNamespace(file=lambda *parts: tmp_path / "bank" / Path(*parts))
    run = SimpleNamespace(export=tmp_path / "export")
    run.export.mkdir()
    pixels = np.ones((1, 784), np.float32)
    drive = torch.ones((50, 1, 784))
    compute.paired_raster_cell(
        source,
        bank,
        contract,
        recipe.raster_configuration(),
        pixels,
        np.array([7]),
        drive,
        run,
        cond,
    )
    with (
        np.load(run.export / "before" / name / "recording.npz") as before,
        np.load(run.export / "after" / name / "recording.npz") as after,
    ):
        assert before["spk_e"].any()
        for key in ("spk_e", "spk_i"):
            np.testing.assert_array_equal(before[key], after[key])
