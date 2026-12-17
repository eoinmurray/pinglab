"""Synthetic staged probes; no production simulations or historical imports.

Run with `uv run pytest experiments/exp038/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from pingstore.core import run_root

from itertools import pairwise

import numpy as np
import pytest
from experiments.exp038.code import analyse, compute, present, recipe
from experiments.exp038.code import analyse as measurements
from experiments.exp038.code import recipe as exp022
from experiments.exp038.code.custom import inputs
from experiments.exp038.code.recipe import refractory_configuration
from pingstore.tests.fixtures import payload_digest, write_fixture_json


def _common_config() -> dict:
    return {
        **refractory_configuration(),
        "model": "ping",
        "dataset": "mnist",
        "max_samples": 7000,
        "epochs": 50,
        "t_ms": 200.0,
        "tau_ampa_ms": 2.0,
        "tau_gaba_ms": 6.0,
        "input_rate": 25.0,
        "input_rate_sampling": "fixed",
        "hidden_sizes": [1024],
        "n_in": 784,
        "n_hidden": 1024,
        "n_inh": 256,
        "n_out": 10,
        "ei_strength": 1.0,
        "ei_ratio": 2.0,
        "w_in": [0.9, 0.09],
        "w_in_initial_zero_fraction": 0.95,
        "recurrent_initial_zero_fraction": 0.0,
        "readout_w_init_mean": 1.12060546875,
        "readout_w_init_std": 0.8349609375,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "trainable_w_ei": False,
        "trainable_w_ie": False,
        "trainable_w_ee": False,
        "trainable_w_ii": False,
        "fr_reg_upper_strength": 0.0,
        "fr_reg_upper_target_hz": 0.0,
        "readout_mode": "mem-mean",
        "surrogate_slope": 1.0,
        "lr": 0.0004,
        "batch_size": 256,
        "v_grad_dampen": 1000.0,
        "dales_law": True,
        "dataset_split": {
            "optimizer_train_samples": 6300,
            "validation_samples": 700,
            "official_test_samples": 10000,
            "checkpoint_selection_partition": "validation",
            "official_test_used_during_training": False,
            "source_train_partition": "official_mnist_train",
            "source_test_partition": "official_mnist_test",
            "split_seed": 42,
            "validation_fraction": 0.1,
        },
        "validation_encoder_draws": {
            "count": 3,
            "encoder_seeds": [1, 2, 3],
            "input_rate_seeds": [4, 5, 6],
        },
        "adaptive_threshold": False,
        "train_leak": False,
        "signed_readout": False,
        "readout_bias": False,
        "state_clamp": False,
    }


from pingstore import core
from pingstore.library import (
    PingstoreError,
    file_sha256,
    load_json,
)


@pytest.fixture
def lab(tmp_path, monkeypatch):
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
                **_common_config(),
                "dt": 0.1,
                "seed": cell["seed"],
                "n_hidden": 200,
                "n_inh": 64,
                "hidden_sizes": [200],
                "ei_strength": float(cell["model"] == "ping"),
                "ei_ratio": 2.0,
                "v_grad_dampen": 1000.0,
                "fr_reg_upper_strength": 0.0
                if cell["rate_target_hz"] is None
                else 0.041,
                "fr_reg_upper_target_hz": cell["rate_target_hz"] or 0.0,
            }
            write_fixture_json(directory / "config.json", cfg)
            cps = {}
            for role, filename, epoch in (
                ("best_validation", "weights.pth", 43),
                ("final_epoch", "weights_final.pth", 50),
            ):
                target = directory / filename
                target.write_bytes((cell["cell_name"] + role).encode())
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
                            "test_rate_e": ep / 3,
                            "test_rate_i": ep / 4,
                        }
                        for ep in range(1, 51)
                    ],
                },
            )
    calls = []

    def simulate(*, train, output, attachments, training, request, author, **kwargs):
        out = output
        calls.append(request)
        out.mkdir(parents=True)
        attachments.mkdir(parents=True, exist_ok=True)
        write_fixture_json(attachments / "request.json", request)

        def save(path, **arrays):
            np.savez_compressed(path, **arrays)

        train = training
        uniform = request["input"] == "synthetic"
        strength = request.get("ei_strength", training["ei_strength"])
        rate = request["input_rate_hz"]
        cfg = {
            "max_samples": request.get("samples"),
            "perturb_mode": request.get("perturb_mode"),
            "perturb_level": [request.get("perturb_level", 0)],
        }
        if request["input"] == "snapshot":
            cfg["sample_index"] = request["sample_index"]
            e, i = np.zeros((2000, 200), dtype=bool), np.zeros((2000, 64), dtype=bool)
            e[::20, ::2] = True
            i[::30] = True
            save(
                out / "recording.npz",
                dt=0.1,
                n_e=200,
                n_i=64,
                label=7,
                spk_e=e,
                spk_i=i,
            )
        elif uniform:
            cfg["n_batch"] = request["trials"]
            write_fixture_json(
                out / "metrics.json",
                {
                    "config": {
                        **train,
                        "ei_strength": strength,
                        "input_rate_hz": rate,
                        "n_batch": cfg["n_batch"],
                    },
                    "rate_e_hz": rate / 2,
                    "rate_i_hz": rate,
                },
            )
        else:
            n = cfg["max_samples"]
            write_fixture_json(
                out / "metrics.json",
                {
                    "config": {
                        **train,
                        "ei_strength": strength,
                        "evaluation_partition": "official_mnist_test",
                        "evaluation_samples": n,
                    },
                    "best_acc": 90.0,
                    "n_correct": n * 9 // 10,
                    "n_total": n,
                    "rates_hz": {"hid": 20.0, "inh": 10.0},
                },
            )

    monkeypatch.setattr(compute, "run_inference", simulate)
    return tmp_path, run.run_id, calls


def resign(directory):
    path = directory / "details.json"
    record = load_json(path)
    record["payload_digest"] = payload_digest(directory)
    write_fixture_json(path, record)


def test_independent_stages_preserve_roles_and_never_publish(lab, monkeypatch):
    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    cid = compute.compute(bank_id)
    assert len(calls) == 20
    c = inputs.source(root, cid, "compute")
    for p in c.export.rglob("recording.npz"):
        with np.load(p) as d:
            assert set(d.files) == {"dt", "n_e", "n_i", "label", "spk_e", "spk_i"}
    monkeypatch.setattr(
        compute, "run_inference", lambda *a, **k: pytest.fail("downstream simulation")
    )
    aid = analyse.analyse(cid)
    a = inputs.source(root, aid, "analyse")
    result = load_json(a.export / "results.json")
    assert len(result["baseline_results"]) == 36
    assert {r["rate_e"] for r in result["baseline_results"]} == {25.0}
    assert {r["epoch"] for r in result["checkpoint_provenance"]} == {43}
    assert {r["role"] for r in result["checkpoint_provenance"]} == {"best_validation"}
    monkeypatch.setattr(
        measurements,
        "summarize_ei_points",
        lambda *a: pytest.fail("presentation aggregation"),
    )
    monkeypatch.setattr(
        measurements, "raster", lambda *a: pytest.fail("presentation measurement")
    )
    pid = present.present(aid)
    p = inputs.source(root, pid, "present")
    labels = load_json(p.export / "numbers.json")["illustrative_labels"]
    assert labels == {"rate_rasters": [7, 7, 7], "ei_rasters": [7, 7]}
    assert {f.name for f in p.export.iterdir()} == {
        "numbers.json",
        *recipe.FIGURES,
    }
    assert p.details["inputs"] == {"analysis": a.reference, "compute": c.reference}
    assert not (root / ".artifacts").exists()
    assert not (run_root(root / "experiments", pid).with_name(f".{pid}.tmp")).exists()
    bank.check_unchanged()


def test_recipe_retains_full_production_grid():
    jobs = recipe.jobs(recipe.configuration())
    assert len(jobs) == 101
    assert {
        kind: sum(j["kind"] == kind for j in jobs)
        for kind in ("rate_raster", "fi_uniform", "ei_sweep", "ei_raster")
    } == {"rate_raster": 10, "fi_uniform": 52, "ei_sweep": 33, "ei_raster": 6}
    assert len({j["path"] for j in jobs}) == 101
    assert {j["samples"] for j in jobs if "samples" in j} == {1000}
    assert {j["trials"] for j in jobs if "trials" in j} == {32}
    assert (
        recipe.configuration()["rate_rasters"] == np.linspace(0, 100, 40)[:10].tolist()
    )


def test_frontier_registry_and_ei_summary_are_multiseed(tmp_path):
    expected = {
        cell["name"] for cell in exp022.CELLS if cell["training_run_id"] == "TR-02"
    }
    observed = {
        recipe.cell_name(model, target, seed)
        for model in recipe.MODELS
        for target in recipe.RATE_TARGET_GRID_HZ
        for seed in recipe.seeds_for(target)
    }
    assert observed == expected

    points = [
        {
            "seed": seed,
            "ei_strength": ei,
            "acc": acc,
            "hid_rate_hz": rate,
            "inh_rate_hz": rate / 2,
            "n_total": 1400,
        }
        for ei, accs, rates in (
            (0.0, (88, 90, 92), (120, 130, 140)),
            (1.0, (50, 55, 60), (8, 9, 10)),
        )
        for seed, acc, rate in zip(recipe.SEEDS_BASELINE, accs, rates, strict=True)
    ]
    summary = measurements.summarize_ei_points(points)
    assert [row["ei_strength"] for row in summary] == [0.0, 1.0]
    assert summary[0]["acc"] == 90.0
    assert summary[0]["acc_sd"] == 2.0
    assert summary[1]["hid_rate_hz"] == 9.0
    assert summary[1]["hid_rate_hz_sd"] == 1.0

    assert callable(recipe.inference_request)


def test_snapshots_preserve_full_population_rate_and_rng_selection(tmp_path):
    e = np.zeros((20, 256), bool)
    i = np.zeros((20, 128), bool)
    e[::2, :] = True
    i[::4, :] = True
    np.savez(
        tmp_path / "recording.npz", spk_e=e[:, None, :], spk_i=i[:, None, :], label=7
    )
    result = measurements.raster(
        tmp_path, {"dt": 0.1, "t_ms": 2.0}, {"kind": "rate_raster", "input_rate": 10.0}
    )
    rng = np.random.default_rng(0)
    ei = np.sort(rng.choice(256, 200, replace=False))
    ii = np.sort(rng.choice(128, 64, replace=False))
    np.testing.assert_array_equal(result["e"], e[:, ei])
    np.testing.assert_array_equal(result["i"], i[:, ii])
    assert result["e_rate_hz"] == 5000.0
    assert result["i_rate_hz"] == 2500.0


@pytest.mark.parametrize("mutation", ["sample_count", "snapshot", "missing"])
def test_analyse_rejects_corrupt_even_resigned_payload(lab, mutation):
    root, bank, _ = lab
    cid = compute.compute(bank)
    c = inputs.source(root, cid, "compute")
    cfg = recipe.configuration(smoke=True)
    jobs = recipe.jobs(cfg)
    if mutation == "snapshot":
        p = c.file(jobs[0]["path"], "recording.npz")
        with np.load(p) as raw:
            data = {k: raw[k] for k in raw.files}
        data["spk_e"] = np.full_like(data["spk_e"], 2, dtype=np.int8)
        np.savez_compressed(p, **data)
    else:
        job = next(j for j in jobs if j["kind"] == "ei_sweep")
        p = c.file(job["path"], "metrics.json")
        if mutation == "missing":
            p.unlink()
        else:
            d = load_json(p)
            d["n_total"] -= 1
            write_fixture_json(p, d)
    resign(c.directory)
    with pytest.raises((PingstoreError, OSError, ValueError)):
        analyse.analyse(cid)
    assert not list((root / "experiments/exp038/data").glob("*-analyse"))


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

    monkeypatch.setattr(compute, "run_inference", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        compute.compute(bank)
    assert not list((root / "experiments/exp038/data").glob("exp038-*-compute"))
    assert list((root / "experiments/exp038/data").glob(".exp038-*-compute.tmp"))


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
    original = compute.run_inference

    def simulate(*args, **kwargs):
        original(*args, **kwargs)
        path = run_root(root / "experiments", bank_id) / "README.md"
        path.write_text("changed while running\n")

    monkeypatch.setattr(compute, "run_inference", simulate)
    identity = compute.compute(bank_id)
    assert (run_root(root / "experiments", identity)).is_dir()


def test_present_rejects_resigned_incomplete_analysis(lab):
    root, bank_id, _ = lab
    cid = compute.compute(bank_id)
    aid = analyse.analyse(cid)
    source = inputs.source(root, aid, "analyse")
    path = source.export / "results.json"
    result = load_json(path)
    result["ei_sweep"].pop()
    write_fixture_json(path, result)
    resign(source.directory)
    with pytest.raises(PingstoreError, match="incomplete"):
        present.present(aid)
    assert not list((root / "experiments/exp038/data").glob("*-present"))


def test_raster_labels_use_recorded_class_and_do_not_overlap(tmp_path, monkeypatch):
    from experiments.exp038.code import present as plots

    samples = [
        {
            "e": np.zeros((20, 200), bool),
            "i": np.zeros((20, 64), bool),
            "dt": 0.1,
            "t_ms": 2.0,
            "spike_rate": float(rate),
            "e_rate_hz": 10.0,
            "i_rate_hz": 45.0,
            "label": 7,
        }
        for rate in range(10)
    ]
    figures = []
    monkeypatch.setattr(plots, "save_figure", lambda fig, *a, **k: figures.append(fig))
    plots.plot_rate_rasters(samples, tmp_path / "rasters", "fixture")
    plots.plot_fi_curve(samples, tmp_path / "curve", "fixture")
    raster, curve = figures
    raster.canvas.draw()
    renderer = raster.canvas.get_renderer()
    boxes = [ax.texts[0].get_window_extent(renderer) for ax in raster.axes]
    assert all(a.y0 > b.y1 for a, b in pairwise(boxes))
    assert all(box.x1 < raster.bbox.x1 and box.y0 > 0 for box in boxes)
    assert "label 7" in raster.axes[0].get_title(loc="left")
    assert "label 7" in curve._suptitle.get_text()


def test_hpc_commands_use_gpu_then_dependent_cpu(tmp_path):
    from experiments.exp038.code.custom import hpc

    plan = {
        "account": "gpu-account",
        "cpu_account": "cpu-account",
        "partition": "ampere",
        "cpu_partition": "icelake",
        "walltime": "02:00:00",
        "cpus": 4,
        "memory_gb": 32,
    }
    compute_cmd = hpc.command(plan, tmp_path / "plan.json", "compute")
    present_cmd = hpc.command(plan, tmp_path / "plan.json", "present", dependency="456")
    assert "--account=gpu-account" in compute_cmd
    assert "--gres=gpu:1" in compute_cmd
    assert "--account=cpu-account" in present_cmd
    assert "--partition=icelake" in present_cmd
    assert "--dependency=afterok:456" in present_cmd
    assert "--gres=gpu:1" not in present_cmd


def test_complete_rhythmicity_sweep_preserves_original_test_results(lab):
    root, bank_id, calls = lab
    computed_id = compute.compute(bank_id)
    previous_id = analyse.analyse(computed_id)
    previous = inputs.source(root, previous_id, "analyse")
    before = load_json(previous.file("results.json"))
    calls.clear()
    diagnostic_id = compute.compute_rhythmicity(previous_id)
    assert [request["ei_strength"] for request in calls] == before["recipe"][
        "ei_strengths"
    ]
    assert all(
        request["input"] == "snapshot"
        and request["batch_size"] == 1
        and request["device"] == "cpu"
        for request in calls
    )
    completed_id = analyse.extend_analysis(
        previous_id, rhythmicity_source=diagnostic_id
    )
    completed = inputs.source(root, completed_id, "analyse")
    after = load_json(completed.file("results.json"))
    assert {key: value for key, value in before.items() if key != "rhythmicity"} == {
        key: value for key, value in after.items() if key != "rhythmicity"
    }
    assert [row["ei_strength"] for row in after["rhythmicity"]["rows"]] == before[
        "recipe"
    ]["ei_strengths"]
    assert all(
        row["source_run_id"] == diagnostic_id for row in after["rhythmicity"]["rows"]
    )


def test_retained_rhythmicity_uses_full_population_and_native_metric(tmp_path):
    from snnlab.analysis import rhythmicity_metrics

    spikes = np.zeros((2000, 8), dtype=np.float32)
    spikes[::200, :] = 1
    path = tmp_path / "recording.npz"
    np.savez(path, spk_e=spikes, dt=0.1, n_e=8, label=7)
    train = dict(dt=0.1, t_ms=200, n_hidden=8)
    job = dict(ei_strength=1, seed=42, sample_index=0, path="probe")
    row, curves = analyse.rhythmicity_recording(path, train, job)
    expected = rhythmicity_metrics(spikes, 0.1, bin_ms=1, max_lag_ms=100)
    assert row["n_e"] == 8
    assert row["n_events"] == int(spikes.sum())
    assert row["contrast"] == expected["contrast"]
    np.testing.assert_array_equal(curves["ac"], expected["ac"])
    # Reject a subsampled population even when its own metadata is consistent.
    train["n_hidden"] = 16
    with pytest.raises(PingstoreError, match="complete binary E"):
        analyse.rhythmicity_recording(path, train, job)


def test_retained_rhythmicity_preserves_undefined_measurement(tmp_path):
    path = tmp_path / "silent.npz"
    np.savez(path, spk_e=np.zeros((2000, 8)), dt=0.1, n_e=8, label=7)
    row, _ = analyse.rhythmicity_recording(
        path,
        dict(dt=0.1, t_ms=200, n_hidden=8),
        dict(ei_strength=0, seed=42, sample_index=0, path="silent"),
    )
    assert row["contrast"] is None
    assert row["n_events"] == 0
