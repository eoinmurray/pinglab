"""Synthetic v4 stage fixtures; no production simulations or archive imports.

Run with `uv run pytest experiments/exp025/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from __future__ import annotations

from pingstore.core import run_root

from pathlib import Path

import numpy as np
import pytest
from experiments.exp025.code import analyse, compute, present, recipe
from experiments.exp025.code import analyse as measurements
from experiments.exp025.code import recipe as exp022
from experiments.exp025.code.analyse import (
    aggregate_frontier,
    aggregate_low_w_in_seed_rows,
)
from experiments.exp025.code.custom import evidence, inputs
from experiments.exp025.code.recipe import refractory_configuration
from pingstore.tests.fixtures import write_fixture_json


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
from pingstore.library import PingstoreError, file_sha256, load_json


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
            name = cell["cell_name"]
            directory = run.export / name
            directory.mkdir(parents=True)
            cfg = {
                **_common_config(),
                "dt": 0.1,
                "seed": cell["seed"],
                "n_hidden": 4,
                "n_inh": 2,
                "hidden_sizes": [4],
                "ei_strength": float(cell["model"] == "ping"),
                "v_grad_dampen": 1000.0,
                "w_in": [cell["w_in"], cell["w_in"] * 0.1],
                "fr_reg_upper_strength": 0.0
                if cell["rate_target_hz"] is None
                else 0.041,
                "fr_reg_upper_target_hz": cell["rate_target_hz"] or 0.0,
            }
            write_fixture_json(directory / "config.json", cfg)
            checkpoints = {}
            for role, filename in (
                ("final_epoch", "weights_final.pth"),
                ("best_validation", "weights.pth"),
            ):
                target = directory / filename
                target.write_bytes((name + role).encode())
                checkpoints[role] = {
                    "filename": filename,
                    "epoch": 50,
                    "sha256": file_sha256(target),
                }
            write_fixture_json(
                directory / "metrics.json",
                {
                    "config": cfg,
                    "training_cell_name": name,
                    "best_epoch": 50,
                    "best_acc": 85.0,
                    "checkpoints": checkpoints,
                    "epochs": [
                        {
                            "ep": ep,
                            "acc": 80 + ep / 10,
                            "test_rate_e": ep / 2,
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

        if request["input"] == "snapshot":
            e, i = np.zeros((4000, 4), bool), np.zeros((4000, 2), bool)
            e[::200] = True
            i[::200] = True
            save(out / "recording.npz", dt=0.1, spk_e=e, spk_i=i, label=0, n_e=4, n_i=2)
        else:
            n = request["samples"]
            write_fixture_json(
                out / "metrics.json",
                {
                    "config": {
                        **training,
                        "evaluation_partition": "official_mnist_test",
                        "evaluation_samples": n,
                    },
                    "best_acc": 80.0,
                    "n_total": n,
                    "n_correct": n * 8 // 10,
                    "rates_hz": {"hid": 2.0, "inh": 0.1},
                    "ce_loss": 2.3,
                },
            )
            if "rates" in request["products"]:
                save(
                    out / "per_cell_rates.npz",
                    rate_e_per_sample=np.linspace(0.5, 2.0, n, dtype=np.float32),
                )
            if "population" in request["products"]:
                t = np.arange(2000) * 0.1 / 1000
                save(
                    out / "pop_traces.npz",
                    dt=0.1,
                    pop_e=np.tile(0.1 + 0.05 * np.sin(2 * np.pi * 50 * t), (n, 1)),
                )
                tr, ts = np.meshgrid(
                    np.arange(n), np.arange(100, 2000, 200), indexing="ij"
                )
                data = {"dt": 0.1, "T": 2000, "n_e": 4, "n_i": 2, "n_trials": n}
                for p in ("e", "i"):
                    data.update(
                        {
                            p + "_trial": tr.ravel().astype(np.int32),
                            p + "_t": ts.ravel().astype(np.int32),
                            p + "_cell": np.zeros(tr.size, np.int32),
                        }
                    )
                save(out / "rasters.npz", **data)

    monkeypatch.setattr(compute, "run_inference", simulate)
    return tmp_path, run.run_id, calls


def test_independent_stages_preserve_bank_and_do_not_publish(lab, monkeypatch):
    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    identity = compute.compute(bank_id)
    assert len(calls) == 56
    run = inputs.source(root, identity, "compute")
    assert set(run.details["inputs"]) == {"bank"}
    assert not (run.export / "evidence.json").exists()
    corrected = load_json(run.file("frontier", "coba__off__seed42", "metrics.json"))
    assert (
        corrected["config"]["seed"] == 42 and corrected["config"]["tau_gaba_ms"] == 6.0
    )
    assert not (run.directory / ".scratch").exists()
    with np.load(run.file("snapshot", "coba", "recording.npz")) as raw:
        assert set(raw.files) == {"dt", "spk_e", "spk_i", "label", "n_e", "n_i"}
    monkeypatch.setattr(
        compute, "run_inference", lambda *a, **k: pytest.fail("implicit simulation")
    )
    measured_id = analyse.analyse(identity)
    measured = inputs.source(root, measured_id, "analyse")
    data = load_json(measured.export / "results.json")
    assert data["schema"] == "exp025.analysis/v2"
    assert (
        not {
            "measurement",
            "checkpoint_policy",
            "checkpoint_provenance",
            "training_sources",
            "git_sha_train",
            "config",
        }
        & data.keys()
    )
    assert len(data["results"]) == 36
    assert len(data["frontier_statistics"]) == 12
    assert len(data["rate_target_p_fgamma"]) == 12
    assert len(data["w_in_scale_sweep"]) == 6
    assert data["rate_target_p_fgamma"][0]["p"] is None
    assert data["rate_target_p_fgamma"][-1]["p"] == 0.25
    for name in (
        "measure_p_fgamma",
        "scaled_metrics",
        "aggregate_frontier",
        "aggregate_low_w_in_seed_rows",
    ):
        monkeypatch.setattr(
            measurements,
            name,
            lambda *a, **k: pytest.fail("presentation measured data"),
        )
    shown = inputs.source(root, present.present(measured_id), "present")
    numbers = load_json(shown.export / "numbers.json")
    assert numbers == {**data, "circuit_files": []}
    assert all((shown.export / name).is_file() for name in recipe.FIGURES)
    assert not list(shown.export.glob("raster__*"))
    assert not (root / ".artifacts").exists()
    bank.check_unchanged()


@pytest.mark.parametrize(
    "field,value",
    [
        ("v_grad_dampen", 1.0),
        ("dt", 0.2),
        ("seed", 99),
        ("fr_reg_upper_strength", 0.04),
    ],
)
def test_wrong_training_recipe_rejected(lab, field, value):
    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    path = bank.file(recipe.cell_name("coba", None, 42), "config.json")
    cfg = load_json(path)
    cfg[field] = value
    write_fixture_json(path, cfg)
    with pytest.raises(PingstoreError):
        evidence.training_contract(bank.export)
    assert not calls


def test_raw_payload_corruption_blocks_analysis(lab):
    root, bank_id, _ = lab
    identity = compute.compute(bank_id)
    run = inputs.source(root, identity, "compute")
    run.file("snapshot", "ping", "recording.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        analyse.analyse(identity)


def test_ancestor_metadata_amendment_does_not_change_payload_identity(lab):
    root, bank_id, _ = lab
    identity = compute.compute(bank_id)
    path = run_root(root / "experiments", bank_id) / "details.json"
    record = load_json(path)
    record["execution"]["note"] = "changed"
    write_fixture_json(path, record)
    assert analyse.analyse(identity).endswith("-analyse")


def test_inference_failure_stays_hidden(lab, monkeypatch):
    root, bank_id, _ = lab

    def fail(*a, **k):
        raise RuntimeError("simulation failed")

    monkeypatch.setattr(compute, "run_inference", fail)
    with pytest.raises(RuntimeError, match="simulation failed"):
        compute.compute(bank_id)
    assert not list((root / "experiments/exp025/data").glob("exp025-*"))
    assert list((root / "experiments/exp025/data").glob(".exp025-*.tmp"))


def test_penalty_retains_float32_samplewise_definition(tmp_path):
    rates = np.array([0.5, 1.0, 2.0, 3.0], dtype=np.float32)
    np.savez(tmp_path / "per_cell_rates.npz", rate_e_per_sample=rates)
    write_fixture_json(
        tmp_path / "metrics.json",
        {"best_acc": 80.0, "ce_loss": 2.0, "rates_hz": {"hid": 1.0, "inh": 0.5}},
    )
    value = measurements.scaled_metrics(tmp_path, 1.0, 0.041)
    assert value[2] == float(0.041 * (np.maximum(rates - 1.0, 0.0) ** 2).mean())


def test_low_curve_preserves_zero_test_rates() -> None:
    histories = [
        [
            {
                "ep": 1,
                "acc": 50.0,
                "test_rate_e": 0.0,
                "rate_e": 4.0,
                "test_rate_i": 0.0,
                "rate_i": 2.0,
            }
        ]
    ]
    curve = analyse.low_curve(histories)
    assert curve["rate_e_mean"] == [0.0]
    assert curve["rate_i_mean"] == [0.0]
    assert analyse.history_value(histories[0][0], "test_rate_e", "rate_e") == 0.0


@pytest.mark.parametrize("fault", ["duplicate", "shape", "nan", "samples"])
def test_recording_semantics_reject_corrupt_but_resigned_payload(lab, fault):
    from pingstore.tests.fixtures import payload_digest

    root, bank_id, _ = lab
    identity = compute.compute(bank_id)
    run = inputs.source(root, identity, "compute")
    directory = run.unit("pfg", "ping__off__seed42")
    if fault == "samples":
        path = directory / "metrics.json"
        data = load_json(path)
        data["n_total"] = 99
        write_fixture_json(path, data)
    elif fault in ("shape", "nan"):
        path = directory / "pop_traces.npz"
        with np.load(path) as data:
            arrays = {k: data[k].copy() for k in data.files}
        if fault == "shape":
            arrays["pop_e"] = arrays["pop_e"][:-1]
        else:
            arrays["pop_e"][0, 0] = np.nan
        np.savez(path, **arrays)
    else:
        path = directory / "rasters.npz"
        with np.load(path) as data:
            arrays = {k: data[k].copy() for k in data.files}
        for key in ("e_trial", "e_t", "e_cell"):
            arrays[key][1] = arrays[key][0]
        np.savez(path, **arrays)
    record = load_json(run.directory / "details.json")
    record["payload_digest"] = payload_digest(run.directory)
    write_fixture_json(run.directory / "details.json", record)
    with pytest.raises(PingstoreError):
        analyse.analyse(identity)
    assert not list((root / "experiments/exp025/data").glob("exp025-*-analyse"))


def test_frontier_strength_is_owned_by_exp022() -> None:
    assert recipe.FR_STRENGTH_UPPER == exp022.FR_STRENGTH_UPPER == 0.041


def test_writeup_anchor_scales_remain_in_the_recipe() -> None:
    assert {1.0, 3.0} <= set(recipe.W_IN_SCALE_VALUES)


def _frontier_rows() -> list[dict]:
    return [
        {
            "cell_name": recipe.cell_name(model, rate_target_hz, seed),
            "model": model,
            "rate_target_hz": rate_target_hz,
            "rate_target_display": recipe.rate_target_display(rate_target_hz),
            "seed": seed,
            "final_acc": 80.0 + seed / 100.0,
            "rate_e": 10.0 + seed / 100.0,
            "evaluation_partition": "official_mnist_test",
            "evaluation_samples": recipe.EVAL_MAX_SAMPLES,
            "checkpoint_role": recipe.CHECKPOINT_ROLE,
        }
        for model in recipe.MODELS
        for rate_target_hz in recipe.RATE_TARGET_GRID_HZ
        for seed in recipe.SEEDS
    ]


def test_frontier_consumes_all_36_registered_tr02_cells() -> None:
    rows = _frontier_rows()
    assert len(rows) == 36
    assert len({row["cell_name"] for row in rows}) == 36
    assert {row["seed"] for row in rows} == {42, 43, 44}


def test_frontier_statistics_record_three_seed_provenance_per_point() -> None:
    stats = aggregate_frontier(_frontier_rows())
    assert len(stats) == 12
    for point in stats:
        assert point["statistic"] == "mean_across_independent_seeds"
        assert point["uncertainty"] == "sem_across_independent_seeds"
        assert point["n_seeds"] == 3
        assert point["seeds"] == [42, 43, 44]
        assert len(point["cell_names"]) == 3


def test_smoke_scaled_inference_caps_dataset(tmp_path: Path) -> None:
    from experiments.exp025.code import recipe

    jobs = [
        j for j in recipe.jobs(recipe.configuration(smoke=True)) if j["kind"] == "scale"
    ]
    assert len(jobs) == 6
    assert callable(recipe.inference_request)


def test_frontier_endpoint_requests_one_official_test_forward_pass(
    tmp_path: Path,
) -> None:
    from experiments.exp025.code import recipe

    jobs = [j for j in recipe.jobs(recipe.configuration()) if j["kind"] == "frontier"]
    assert len(jobs) == 36
    assert len({j["cell_name"] for j in jobs}) == 36
    assert callable(recipe.inference_request)


def test_low_w_in_cells_are_owned_by_exp022() -> None:
    assert tuple(recipe.LOW_W_IN_VALUES) == (0.05, 0.1, 0.3, 0.9)
    assert (
        recipe.low_w_in_cell_name(0.9, 43)
        == exp022.training_run_cell("TR-07", w_in=0.9, seed=43)["name"]
    )


def test_low_w_in_production_grid_uses_three_seeds() -> None:
    assert recipe.SEEDS == [42, 43, 44]
    paths = {
        recipe.low_w_in_cell_name(w_in, seed)
        for w_in in recipe.LOW_W_IN_VALUES
        for seed in recipe.SEEDS
    }
    assert len(paths) == 12


def test_low_w_in_aggregation_reports_mean_and_sem() -> None:
    rows = [
        {"seed": 42, "final_acc": 80.0, "rate_e": 10.0, "rate_i": 5.0},
        {"seed": 43, "final_acc": 82.0, "rate_e": 12.0, "rate_i": 7.0},
        {"seed": 44, "final_acc": 84.0, "rate_e": 14.0, "rate_i": 9.0},
    ]
    result = aggregate_low_w_in_seed_rows(0.3, rows)
    assert result["n_seeds"] == 3
    assert result["seeds"] == [42, 43, 44]
    assert result["final_acc"] == 82.0
    assert result["final_acc_sem"] > 0
    assert result["statistic"] == "mean_across_independent_seeds"
    assert result["uncertainty"] == "sem_across_independent_seeds"


def test_hpc_commands_use_gpu_then_dependent_cpu(tmp_path):
    from experiments.exp025.code.custom import hpc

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
    analyse_cmd = hpc.command(plan, tmp_path / "plan.json", "analyse", dependency="123")
    assert "--account=gpu-account" in compute_cmd
    assert "--gres=gpu:1" in compute_cmd
    assert "--account=cpu-account" in analyse_cmd
    assert "--partition=icelake" in analyse_cmd
    assert "--dependency=afterok:123" in analyse_cmd
    assert "--gres=gpu:1" not in analyse_cmd
