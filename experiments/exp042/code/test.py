"""Synthetic fixtures only: no historical import, dataset download or scientific run.

Run with `uv run pytest experiments/exp042/code/test.py`. Fixtures use temporary stores;
bounded native checks validate numerical behavior without production runs.
"""

from pingstore.core import run_root

from pathlib import Path

import numpy as np
import pytest
from experiments.exp042.code import analyse, compute, present, recipe
from experiments.exp042.code.custom import inputs, simulation, transforms
from pingstore import core
from pingstore.library import PingstoreError, file_sha256, load_json
from pingstore.tests.fixtures import write_fixture_json


def test_execution_identity_covers_reorganised_snnlab_sources(monkeypatch):
    monkeypatch.setenv("PINGLAB_DEVICE", "cpu")
    settings = simulation.execution_settings()
    root = Path(simulation.snnlab.__file__).parent
    hashes = settings["snnlab_source_sha256"]
    for relative in (
        "__init__.py",
        "_shared/timing.py",
        "sim/graph/executor.py",
        "sim/inputs/encoders.py",
        "sim/training/trainer.py",
    ):
        assert hashes[relative] == file_sha256(root / relative)
    assert all(not Path(relative).is_absolute() for relative in hashes)
    assert settings["source_sha256"][recipe.__name__] == file_sha256(
        Path(recipe.__file__)
    )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for module in (compute, analyse, present):
        monkeypatch.setattr(module, "REPO", tmp_path)

    def code(*args):
        return {"git_commit": "fixture", "dirty": False, "code_dirty": False}

    monkeypatch.setattr(core, "capture_code", code)
    monkeypatch.setattr(compute, "capture_code", code)
    monkeypatch.setattr(recipe, "RASTER_N_E_PLOT", 2)
    monkeypatch.setattr(recipe, "RASTER_N_I_PLOT", 1)
    monkeypatch.setenv("PINGLAB_SMOKE", "1")
    with core.stage_run(tmp_path, "exp022", "compute") as bank:
        for seed in recipe.SEEDS:
            cell = bank.export / recipe.cell_name(seed)
            cell.mkdir(parents=True)
            config = {
                "training_run_id": "TR-02",
                "training_cell_name": cell.name,
                "seed": seed,
                "dataset": "mnist",
                "model": "ping",
                "readout_mode": "mem-mean",
                "input_rate_sampling": "fixed",
                "dales_law": True,
                "hidden_sizes": [4],
                "n_in": 784,
                "n_out": 10,
                "signed_readout": False,
                "readout_bias": False,
                "train_leak": False,
                "adaptive_threshold": False,
                "state_clamp": False,
                "tau_ampa_ms": 2.0,
                "input_rate": 25.0,
                "surrogate_slope": 1.0,
                "v_grad_dampen": 1000.0,
                "ei_strength": 1.0,
                "fr_reg_upper_strength": 0.0,
                "dt": 0.1,
                "t_ms": 2.0,
                "n_hidden": 4,
                "n_inh": 2,
                "epochs": 50,
                "tau_gaba_ms": 6.0,
                "ei_ratio": 2.0,
                "w_in": [0.9, 0.09],
            }
            write_fixture_json(cell / "config.json", config)
            (cell / "weights_final.pth").write_bytes(b"final epoch")
            (cell / "weights.pth").write_bytes(b"not the selected checkpoint")
            write_fixture_json(
                cell / "metrics.json",
                {
                    "config": config,
                    "checkpoints": {
                        "final_epoch": {
                            "filename": "weights_final.pth",
                            "epoch": 50,
                            "sha256": file_sha256(cell / "weights_final.pth"),
                        }
                    },
                },
            )
    calls = []

    import torch

    monkeypatch.setattr(
        simulation,
        "load_dataset",
        lambda *a, **k: (
            None,
            np.zeros((10000, 784), dtype=np.float32),
            None,
            np.zeros(10000, dtype=np.int64),
        ),
    )
    monkeypatch.setattr(
        inputs,
        "checkpoint_tensors",
        lambda *a: {
            "W_ff.0": torch.zeros(784, 4),
            "W_ff.1": torch.zeros(4, 10),
            "W_ei.1": torch.zeros(4, 2),
            "W_ie.1": torch.zeros(2, 4),
            "W_ee.1": torch.zeros(4, 4),
            "W_ii.1": torch.zeros(2, 2),
        },
    )

    def infer(model, cfg, configuration, data, *, recording, rasters=None, sample=None):
        calls.append(
            {"recording": recording, "replay": rasters is not None, "sample": sample}
        )
        if sample is not None:
            e, i = np.zeros((20, 4), dtype=bool), np.zeros((20, 2), dtype=bool)
            e[::4] = True
            i[::3] = True
            arrays = {"spk_i": i, "label": np.int64(0)}
            if recording == "spikes":
                arrays["spk_e"] = e
            return arrays
        samples = configuration["evaluation_samples"]
        return {
            "best_acc": 90 + cfg["seed"] - 42,
            "n_total": samples,
            "rates_hz": {"hid": 10 + cfg["seed"] - 42, "inh": 20},
        }, {
            "T": np.int32(20),
            "n_i": np.int32(2),
            "n_trials": np.int32(samples),
            "i_trial": np.array([0, 0], dtype=np.int32),
            "i_t": np.array([2, 12], dtype=np.int32),
            "i_cell": np.array([0, 1], dtype=np.int32),
        }

    monkeypatch.setattr(simulation, "infer_batches", infer)
    return tmp_path, bank.run_id, calls


def test_stages_preserve_small_evidence_and_never_run_upstream(lab, monkeypatch):
    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    before = bank.reference
    old = root / ".artifacts/exp042/xtau_raw_sweeps.svg"
    old.parent.mkdir(parents=True)
    old.write_text("unrelated historical view")
    identity = compute.compute(bank_id)
    raw = inputs.source(root, identity, "compute")
    assert len(list(raw.export.glob("eval__*--metrics.json"))) == 30
    assert len(calls) == 33  # 30 sweep evaluations plus three illustrative launches
    for job in recipe.jobs(recipe.configuration(smoke=True)):
        if job["condition"] == "cell_jitter_sigma_0":
            row = load_json(raw.file(job["id"] + "--metrics.json"))
            source = recipe.replay_job(job)["id"]
            assert row["replay_of"] == source
            assert (
                row["metrics"]
                == load_json(raw.file(source + "--metrics.json"))["metrics"]
            )
    assert raw.details["inputs"] == {"bank": before}
    assert not list(raw.directory.glob(".scratch-*"))
    assert not list(raw.export.rglob("rasters.npz"))
    for filename in ("cell.npz", "cycle.npz"):
        with np.load(raw.export / filename) as data:
            assert set(data.files) == {"spk_e", "spk_i", "label"}
    artifact_units = {p.name for p in raw.export.iterdir() if p.is_dir()}
    assert artifact_units
    assert {
        p.name for p in raw.export.iterdir() if not p.name.startswith("circuit-")
    } - artifact_units == {
        *(
            job["id"] + "--metrics.json"
            for job in recipe.jobs(recipe.configuration(smoke=True))
        ),
        "cell.npz",
        "cycle.npz",
        "evidence.json",
    }
    monkeypatch.setattr(
        simulation,
        "infer_batches",
        lambda *a, **k: pytest.fail("downstream simulation"),
    )
    monkeypatch.setenv("PINGLAB_SMOKE", "0")
    analysis_id = analyse.analyse(identity)
    analysis = inputs.source(root, analysis_id, "analyse")
    results = load_json(analysis.export / "results.json")
    assert results["recipe"]["profile"] == "smoke"
    assert "results" not in results
    assert "conditions" not in results["config"]
    assert results["aggregate"]["jitter_sweep"][0]["e_rate_hz"]["mean"] == 11
    assert results["aggregate"]["jitter_sweep"][0]["e_rate_hz"]["sem"] == pytest.approx(
        1 / np.sqrt(3)
    )
    assert results["rasters"]["cycle"]["e_rate_hz"] == 2500
    presentation_id = present.present(analysis_id)
    presentation = inputs.source(root, presentation_id, "present")
    assert presentation.details["inputs"] == {"analysis": analysis.reference}
    assert all(path.is_file() for path in presentation.export.iterdir())
    assert {
        p.name
        for p in presentation.export.iterdir()
        if not p.name.startswith("circuit-")
    } == {
        *recipe.FIGURES,
        "numbers.json",
    }
    assert (
        inputs.source(root, bank_id, "compute", experiment="exp022").reference == before
    )
    assert old.read_text() == "unrelated historical view"


def test_missing_metric_fails_without_simulation(lab, monkeypatch):
    root, bank_id, _ = lab
    identity = compute.compute(bank_id)
    raw = inputs.source(root, identity, "compute")
    next(raw.export.glob("eval__*--metrics.json")).unlink()
    monkeypatch.setattr(
        simulation,
        "infer_batches",
        lambda *a, **k: pytest.fail("missing-data fallback"),
    )
    with pytest.raises(PingstoreError, match="missing|invalid"):
        analyse.analyse(identity)


@pytest.mark.parametrize("stage", ["analyse", "present"])
def test_wrong_source_stage_rejected_before_reservation(lab, stage):
    root, bank_id, calls = lab
    before = sorted(p.name for p in (root / "experiments/exp042/data").iterdir())
    with pytest.raises(PingstoreError):
        getattr({"analyse": analyse, "present": present}[stage], stage)(bank_id)
    assert before == sorted(p.name for p in (root / "experiments/exp042/data").iterdir())
    assert not calls


def test_v2_and_missing_ancestor_rejected_before_reservation(lab):
    root, bank_id, calls = lab
    path = run_root(root / "experiments", bank_id) / "details.json"
    record = load_json(path)
    write_fixture_json(path, {**record, "schema": "pingstore.run/v2"})
    with pytest.raises(PingstoreError, match="migrate old records"):
        compute.compute(bank_id)
    record["inputs"] = {
        "missing": {
            "run_id": "exp022-r999-compute",
            "payload_digest": "sha256:" + "a" * 64,
        }
    }
    write_fixture_json(path, record)
    with pytest.raises(PingstoreError):
        compute.compute(bank_id)
    assert len(list((root / "experiments/exp042/data").iterdir())) == 1
    assert not calls


def test_failure_is_hidden_and_source_immutable(lab, monkeypatch):
    root, bank_id, _ = lab
    source = inputs.source(root, bank_id, "compute", experiment="exp022")
    monkeypatch.setattr(
        simulation,
        "infer_batches",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fixture failure")),
    )
    with pytest.raises(RuntimeError, match="fixture failure"):
        compute.compute(bank_id)
    assert not list((root / "experiments/exp042/data").glob("exp042-*"))
    failed = next((root / "experiments/exp042/data").glob(".exp042-*"))
    assert not list(failed.glob(".scratch-*"))
    source.check_unchanged()


def test_shards_are_pinned_resumable_and_collect_without_repeating_sweeps(lab):
    root, bank_id, calls = lab
    identity = core.reserve_stage(
        root / "experiments", "exp042", "compute", origin="slurm-wilkes"
    )
    with pytest.raises((PingstoreError, OSError)):
        compute.compute(bank_id, run_id=identity, collect=True)
    for index in range(8):
        compute.shard(bank_id, run_id=identity, index=index)
    before = len(calls)
    assert before == 30  # shared baselines and zero replays run once, not per shard
    compute.shard(bank_id, run_id=identity, index=0)
    assert len(calls) == before
    compute.compute(bank_id, run_id=identity, collect=True)
    assert (
        len(calls) == before + 3
    )  # only two illustrative arms and their shared baseline
    output = inputs.source(root, identity, "compute")
    assert len(list(output.export.glob("eval__*--metrics.json"))) == 30
    assert output.details["origin"] == "slurm-wilkes"
    assert output.details["execution"]["requests"]
    assert all(
        isinstance(request, dict) for request in output.details["execution"]["requests"]
    )
    assert not (output.directory / ".baseline-scratch").exists()
    with pytest.raises((PingstoreError, OSError)):
        compute.shard(bank_id, run_id=identity, index=0)


def test_hpc_pipeline_uses_reviewed_eight_shard_array(tmp_path):
    from experiments.exp042.code.custom import hpc

    plan = {
        "account": "gpu",
        "cpu_account": "cpu",
        "partition": "ampere",
        "cpu_partition": "icelake",
        "walltime": "02:00:00",
        "collector_walltime": "00:30:00",
        "cpus": 4,
        "memory_gb": 32,
    }
    compute_command = hpc.command(plan, tmp_path / "plan.json", "compute")
    collect_command = hpc.command(plan, tmp_path / "plan.json", "collect", "123")
    assert "--array=0-7%8" in compute_command
    assert "--gres=gpu:1" in compute_command
    assert "--dependency=afterok:123" in collect_command
    assert compute_command[-1] == "exp042"


def test_production_retains_all_figure_rows(lab, monkeypatch):
    root, bank_id, calls = lab
    monkeypatch.setenv("PINGLAB_SMOKE", "0")
    identity = compute.compute(bank_id)
    raw = inputs.source(root, identity, "compute")
    assert len(list(raw.export.glob("eval__*--metrics.json"))) == 57
    assert len(calls) == 60
    assert sum(call["sample"] is not None for call in calls) == 3


def test_zero_replay_is_shared_between_concurrent_workers(lab):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    root, bank_id, calls = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=True)
    jobs = [
        j
        for j in recipe.jobs(cfg)
        if j["seed"] == 42
        and j["condition"] in ("jitter_sigma_0", "cell_jitter_sigma_0")
    ]
    barrier = Barrier(2)

    def worker(index):
        data = simulation.load_evaluation(cfg)
        barrier.wait(timeout=5)
        return next(
            simulation.evaluate_jobs(
                bank,
                cfg,
                data,
                root / "shared",
                [jobs[index]],
                [],
                root / f"worker-{index}-artifacts",
            )
        )[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(worker, range(2)))
    assert a == b
    assert len(calls) == 2  # one baseline and one zero replay
    assert sum(call["replay"] for call in calls) == 1


def test_writeup_anchor_levels_remain_in_the_recipe():
    assert {0.0, 14.0, 100.0} <= set(recipe.JITTER_SIGMAS_MS)
    assert {0.0, 0.5, 1.0, 2.0, 5.0, 9.0, 14.0} <= set(recipe.CELL_JITTER_SIGMAS_MS)


def test_zero_replay_cache_rejects_recipe_drift(lab):
    root, bank_id, _ = lab
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=True)
    job = next(j for j in recipe.jobs(cfg) if j["condition"] == "jitter_sigma_0")
    scratch = root / "scratch"
    scratch.mkdir()
    data = simulation.load_evaluation(cfg)
    list(
        simulation.evaluate_jobs(
            bank, cfg, data, scratch, [job], [], root / "first-artifacts"
        )
    )
    path = next(scratch.glob("zero-replay/*/*/result.json"))
    record = load_json(path)
    record["request"]["recipe"]["evaluation_samples"] += 1
    write_fixture_json(path, record)
    with pytest.raises(PingstoreError, match="zero-replay scratch"):
        list(
            simulation.evaluate_jobs(
                bank, cfg, data, scratch, [job], [], root / "retry-artifacts"
            )
        )


def test_shard_does_not_reuse_tampered_metrics(lab):
    root, bank_id, _ = lab
    identity = core.reserve_stage(root / "experiments", "exp042", "compute")
    record = compute.shard(bank_id, run_id=identity, index=0)
    directory = run_root(root / "experiments", identity).with_name(f".{identity}.tmp")
    assert record["schema"] == "pinglab.concurrent-shard/v1"
    assert record["experiment"] == "exp042"
    assert record["inputs"]["bank"]["run_id"] == bank_id
    (directory / "export" / (record["work_items"][0] + "--metrics.json")).write_text(
        "{}"
    )
    with pytest.raises(PingstoreError, match="changed"):
        compute.shard(bank_id, run_id=identity, index=0)


def test_transforms_are_deterministic_binary_and_count_preserving_over_full_grid():
    import torch

    generator = torch.Generator().manual_seed(7)
    baseline = (torch.rand(61, 3, 5, generator=generator) < 0.16).float()
    baseline[0, :, :] = 1
    baseline[-1, :, :] = 1
    for name in ("jitter_sigma_0", "cell_jitter_sigma_0"):
        actual, diagnostics = transforms._build_override(
            baseline,
            name,
            torch.Generator().manual_seed(42),
            return_diagnostics=True,
        )
        assert torch.equal(actual, baseline)
        assert diagnostics["input_spikes"] == diagnostics["output_spikes"]
        assert diagnostics["per_trial_cell_count_invariant"] is True
    conditions = [f"jitter_sigma_{sigma:g}" for sigma in recipe.JITTER_SIGMAS_MS]
    conditions += [
        f"cell_jitter_sigma_{sigma:g}" for sigma in recipe.CELL_JITTER_SIGMAS_MS
    ]
    for name in conditions:
        a, diagnostics = transforms._build_override(
            baseline,
            name,
            torch.Generator().manual_seed(42),
            return_diagnostics=True,
        )
        b = transforms._build_override(
            baseline, name, torch.Generator().manual_seed(42)
        )
        assert torch.equal(a, b)
        assert set(a.unique().tolist()) <= {0.0, 1.0}
        assert torch.equal(a.sum(dim=0), baseline.sum(dim=0))
        assert diagnostics["input_spikes"] == diagnostics["output_spikes"]
        assert diagnostics["per_trial_cell_count_invariant"] is True


@pytest.mark.parametrize(
    ("condition", "seed"),
    [("jitter_sigma_100", 0), ("cell_jitter_sigma_100", 1)],
)
def test_temporal_boundaries_reflect_without_losing_spikes(condition, seed):
    import torch

    baseline = torch.zeros(20, 1, 1)
    baseline[0:2, 0, 0] = 1
    actual, diagnostics = transforms._build_override(
        baseline,
        condition,
        torch.Generator().manual_seed(seed),
        dt_ms=1.0,
        return_diagnostics=True,
    )
    assert int(actual.sum()) == 2
    assert torch.equal(actual.sum(dim=0), baseline.sum(dim=0))
    assert diagnostics["boundary_reflected_spikes"] > 0
    assert diagnostics["input_spikes"] == diagnostics["output_spikes"] == 2


def test_collision_resolution_is_binary_nearest_free_and_count_preserving():
    import torch

    candidates = torch.zeros(7, dtype=torch.long)
    batch = torch.zeros(7, dtype=torch.long)
    cells = torch.zeros(7, dtype=torch.long)
    resolved, moved, max_steps = transforms._resolve_collisions(
        candidates, batch, cells, T=7, N_I=1
    )
    assert resolved.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert int(moved.sum()) == 6
    assert max_steps == 6


def test_integer_reflection_handles_both_edges_and_multiple_bounces():
    import torch

    proposed = torch.tensor([-9, -1, 0, 4, 5, 9, 13])
    reflected = transforms._reflect_into_interval(
        proposed, torch.tensor(0), torch.tensor(4)
    )
    assert reflected.tolist() == [1, 1, 0, 4, 3, 1, 3]


def test_collision_resolution_near_upper_edge_does_not_wrap():
    import torch

    candidates = torch.full((7,), 6, dtype=torch.long)
    batch = torch.zeros(7, dtype=torch.long)
    cells = torch.zeros(7, dtype=torch.long)
    resolved, _moved, _max_steps = transforms._resolve_collisions(
        candidates, batch, cells, T=7, N_I=1
    )
    assert resolved.tolist() == [6, 5, 4, 3, 2, 1, 0]


def test_fixed_window_arm_moves_same_window_population_events_together():
    import torch

    baseline = torch.zeros(600, 1, 2)
    baseline[10:12, 0, :] = 1
    actual = transforms._build_override(
        baseline, "jitter_sigma_1", torch.Generator().manual_seed(3)
    )
    assert torch.equal(actual[:, 0, 0], actual[:, 0, 1])
    assert int(actual[:, 0, 0].sum()) == 2


def test_fixed_window_boundary_reflects_one_shared_displacement():
    import torch

    baseline = torch.zeros(20, 1, 2)
    baseline[0, 0, 0] = 1
    baseline[2, 0, 1] = 1
    actual, diagnostics = transforms._build_override(
        baseline,
        "jitter_sigma_100",
        torch.Generator().manual_seed(0),
        dt_ms=1.0,
        return_diagnostics=True,
    )
    new_t_0 = int(actual[:, 0, 0].nonzero()[0])
    new_t_1 = int(actual[:, 0, 1].nonzero()[0])
    assert new_t_0 - 0 == new_t_1 - 2
    assert diagnostics["boundary_reflected_spikes"] == 2


@pytest.mark.parametrize("condition", ["jitter_sigma_100", "cell_jitter_sigma_50"])
def test_sparse_override_serialization_retains_every_trial_cell_count(
    tmp_path, condition
):
    import torch

    R = {
        "T": np.int32(20),
        "n_i": np.int32(2),
        "n_trials": np.int32(2),
        "i_trial": np.array([0, 0, 0, 1, 1, 1], dtype="int32"),
        "i_t": np.array([0, 1, 19, 0, 18, 19], dtype="int32"),
        "i_cell": np.array([0, 0, 1, 1, 1, 0], dtype="int32"),
    }
    output, diagnostics = simulation.override_rasters(
        R,
        condition,
        torch.Generator().manual_seed(0),
        1.0,
        recipe.configuration(),
    )
    source_counts = np.zeros((2, 2), dtype=int)
    np.add.at(source_counts, (R["i_trial"], R["i_cell"]), 1)
    output_counts = np.zeros((2, 2), dtype=int)
    np.add.at(output_counts, (output["i_trial"], output["i_cell"]), 1)
    assert np.array_equal(output_counts, source_counts)
    assert diagnostics["input_spikes"] == diagnostics["output_spikes"] == 6
    assert diagnostics["trials_checked"] == 2
    assert diagnostics["cells_checked_per_trial"] == 2
    assert diagnostics["per_trial_cell_count_invariant"] is True


def test_sparse_override_rejects_duplicate_baseline_events(tmp_path):
    import torch

    R = {
        "T": np.int32(20),
        "n_i": np.int32(2),
        "n_trials": np.int32(1),
        "i_trial": np.array([0, 0], dtype="int32"),
        "i_t": np.array([3, 3], dtype="int32"),
        "i_cell": np.array([1, 1], dtype="int32"),
    }
    with pytest.raises(PingstoreError, match="duplicate coordinates"):
        simulation.override_rasters(
            R,
            "cell_jitter_sigma_50",
            torch.Generator().manual_seed(0),
            1.0,
            recipe.configuration(),
        )


def test_analysis_rejects_missing_or_false_count_invariant():
    cfg = recipe.configuration(smoke=True)
    job = recipe.jobs(cfg)[0]
    metrics = {
        "best_acc": 90.0,
        "n_total": cfg["evaluation_samples"],
        "rates_hz": {"hid": 10.0, "inh": 20.0},
    }
    with pytest.raises(PingstoreError, match="spike-count invariant"):
        analyse.measurement(metrics, job, cfg)
    metrics["override_transform"] = {
        "schema": "exp042.override/v2",
        "boundary_policy": cfg["jitter_policy"]["boundary"],
        "collision_policy": cfg["jitter_policy"]["collision"],
        "input_spikes": 2,
        "output_spikes": 1,
        "boundary_reflected_spikes": 1,
        "collision_resolved_spikes": 0,
        "max_collision_resolution_steps": 0,
        "trials_checked": cfg["evaluation_samples"],
        "cells_checked_per_trial": 2,
        "per_trial_cell_count_invariant": False,
    }
    with pytest.raises(PingstoreError, match="spike-count invariant"):
        analyse.measurement(metrics, job, cfg)


def test_active_worker_blocks_collection(lab):
    root, bank_id, _ = lab
    identity = core.reserve_stage(root / "experiments", "exp042", "compute")
    directory = run_root(root / "experiments", identity).with_name(f".{identity}.tmp")
    with (
        compute._compute_lock(directory, exclusive=False),
        pytest.raises(PingstoreError, match="busy"),
    ):
        compute.compute(bank_id, run_id=identity, collect=True)
    assert not (directory / "details.json").exists()


@pytest.mark.parametrize("envelope", [{"requests": {}}, {"requests": ["invalid"]}, {}])
def test_malformed_shard_requests_are_rejected(tmp_path, envelope):
    path = tmp_path / "requests.json"
    write_fixture_json(path, envelope)
    with pytest.raises(PingstoreError, match="invalid shard request envelope"):
        compute._shard_requests(path)


def test_ancestor_metadata_amendment_does_not_change_payload_identity(lab):
    root, bank_id, _ = lab
    compute_id = compute.compute(bank_id)
    bank = inputs.source(root, bank_id, "compute", experiment="exp022")
    record = dict(bank.details)
    record["execution"] = {**record["execution"], "note": "fixture manifest change"}
    write_fixture_json(bank.directory / "details.json", record)
    assert analyse.analyse(compute_id).endswith("-analyse")
