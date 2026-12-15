"""Non-simulating checks for the three displayed conditions and their measurements."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from experiments.exp179 import recipe


def test_scrambled_private_inhibition_matches_moments_and_preserves_counts():
    from experiments.exp179.compute import scrambled_inhibition_events

    cfg = recipe.configuration()
    cfg["dt_ms"] = 1.0
    settings = recipe.scrambled_delay_configuration()
    target = (0.5 + 0.2 * np.sin(np.arange(2400) * np.pi / 10))[:, None] * np.array(
        [[1.0, 1.5, 2.0]]
    )
    events, history, q, fit = scrambled_inhibition_events(target, cfg, settings)
    np.testing.assert_array_equal(
        fit["pre_scramble_counts"], fit["post_scramble_counts"]
    )
    np.testing.assert_array_equal(
        np.vstack([history, events]).sum(0), fit["post_scramble_counts"]
    )
    decay = np.exp(-cfg["dt_ms"] / cfg["network"]["local"]["I_to_E"]["tau_ms"])
    rate = fit["event_rate_hz"]
    np.testing.assert_allclose(
        q * rate * 0.001 / (1 - decay), fit["target_mean"], rtol=1e-6
    )
    np.testing.assert_allclose(
        q * q * rate * 0.001 / (1 - decay * decay), fit["target_sd"] ** 2, rtol=1e-6
    )
    assert not np.array_equal(events[:, 0], events[:, 1])
    bundle = recipe.author_network(recipe.configuration(), artificial_c=True)
    projections = {p["id"]: p for p in bundle.graph["projections"]}
    assert projections["C_I_to_E"]["enabled"] is False
    assert "private_C_0_to_E" in projections
    assert "private_C_1_to_E" not in projections


def test_no_cross_experiment_imports():
    for path in Path(__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("experiments.exp")
            ):
                assert node.module.startswith("experiments.exp179"), path


def test_exact_initialization_preserves_sparse_heterogeneous_matrices():
    from snnlab.sim import Performance, build

    torch.set_num_threads(1)
    cfg = recipe.configuration()
    bundle = recipe.author_network(cfg)
    native = build(
        graph=bundle.graph,
        seed=188,
        device="cpu",
        performance=Performance(compile_mode=None),
    ).model.parameter_map()
    original = {name: value.detach().clone() for name, value in native.items()}
    original["A_I_to_I.weight"] *= 0.1
    original["sensory_A.weight"][::2] = 0
    original["sensory_A.weight"][:, 0] *= 1.7
    parameters = recipe.initial_parameters(native, original)
    for name in original:
        assert torch.equal(parameters[name], original[name])
    parameters["A_I_to_I.weight"].zero_()
    assert original["A_I_to_I.weight"].any()
    with pytest.raises(ValueError):
        recipe.initial_parameters(native, {})


def test_sender_permutation_preserves_per_neuron_counts_in_declared_windows():
    from experiments.exp179.compute import scramble_sender_events

    cfg = recipe.configuration()
    cfg["dt_ms"] = 1.0
    settings = recipe.sender_scramble_configuration()
    raw = np.zeros((2400, 40), dtype=np.uint8)
    raw[::20] = 1
    shuffled = scramble_sender_events({"A_E": raw, "B_E": raw}, cfg, settings)
    for c in "AB":
        for lo, hi in zip(
            settings["boundaries_ms"][:-1], settings["boundaries_ms"][1:], strict=True
        ):
            np.testing.assert_array_equal(
                shuffled[c][int(lo) : int(hi)].sum(0), raw[int(lo) : int(hi)].sum(0)
            )
        assert shuffled[c].sum(1).max() < raw.sum(1).max()
    assert not np.array_equal(shuffled["A"], shuffled["B"])


@pytest.mark.parametrize(
    "source_id,folder,artificial,replay",
    [
        (
            "exp179-r20261203181709040216987829-compute-phase-equal-contrast-delays",
            "delay-0ms",
            False,
            False,
        ),
        (
            "exp179-r20261203182934578376929547-compute-phase-scrambled-inhibition-delays",
            "delay-0ms",
            True,
            False,
        ),
        (
            "exp179-r20261203191606215089292723-compute-phase-scrambled-sender-delays",
            "sender_delays/delay-0ms",
            False,
            True,
        ),
    ],
)
def test_native_graph_matches_saved_displayed_condition(
    source_id, folder, artificial, replay
):
    from pingstore.library import source_run
    from snnlab import lang

    root = Path(__file__).resolve().parents[2]
    source = source_run(root / ".pingstore", source_id)
    cfg = json.loads(source.file(folder, "configuration.json").read_text())
    actual = recipe.author_network(cfg, artificial_c=artificial, replay_both=replay)
    expected = lang.load_bundle(source.file(folder, "network.bundle"))
    assert actual.graph == expected.graph


def test_equal_contrast_configuration_and_delay_validation():
    cfg = recipe.configuration(b_extra_delay_ms=15)
    assert cfg["contrast_ratio"] == 1
    bundle = recipe.author_network(cfg)
    delays = {p["id"]: p["delay"]["value"] for p in bundle.graph["projections"]}
    assert delays["A_E_to_C_E"] == 2
    assert delays["B_E_to_C_E"] == 17
    for overrides in [
        dict(b_extra_delay_ms=-1),
        dict(b_extra_delay_ms=0.15),
        dict(contrast_ratio=3),
        dict(cue_hz=1),
    ]:
        with pytest.raises(ValueError):
            recipe.configuration(**overrides)


def test_inhibitory_replay_keeps_weights_and_removes_feedback_source():
    cfg = recipe.configuration(a_delay_ms=0, b_extra_delay_ms=10)
    bundle = recipe.author_network(cfg, replay_c_inhibition=True)
    paths = {p["id"]: p for p in bundle.graph["projections"]}
    assert paths["A_E_to_C_E"]["delay"]["value"] == 0
    assert paths["B_E_to_C_E"]["delay"]["value"] == 12
    assert paths["C_I_to_E"]["source"].split(".")[0] == "replay_C_I"
    assert paths["C_I_to_E"].get("enabled", True) is True


def test_arrivals_do_not_wrap_and_counts_remain_unfitted():
    from experiments.exp179.analyse import arrival_spikes, neuron_count_profiles

    cfg = dict(
        dt_ms=1,
        switch_ms=5,
        duration_ms=10,
        network=dict(cross=dict(delay_ms=2)),
        b_extra_delay_ms=3,
    )
    events = np.zeros((10, 2), dtype=np.uint8)
    events[[0, 9], 0] = 1
    events[1, 1] = 1
    spikes = {"A_E": events, "B_E": events, "C_E": np.zeros_like(events)}
    arrivals = arrival_spikes(spikes, cfg)
    assert np.flatnonzero(arrivals["effective_B"][:, 0]).tolist() == [5]
    assert np.flatnonzero(arrivals["effective_A"][:, 1]).tolist() == [3]
    zero_a = arrival_spikes(spikes, {**cfg, "a_delay_ms": 0})
    np.testing.assert_array_equal(zero_a["effective_A"], events)
    epoch = neuron_count_profiles(spikes, cfg)["epochs"][0]
    assert epoch["counts"]["sum"] == [2, 2]
    assert epoch["comparisons"]["sum"]["rmse_counts"] == 2


def test_spatial_fit_separates_background_from_both_patterns():
    from experiments.exp179.analyse import spatial_response

    cfg = recipe.configuration()
    cfg["dt_ms"] = 1
    x = np.arange(400) / 400
    sigma = np.sqrt(
        sum(
            cfg[k] ** 2
            for k in ("spatial_sigma", "sensory_kernel_sigma", "cross_kernel_sigma")
        )
    )
    profile = (
        5 + 12 * recipe.gaussian(x, 0.25, sigma) + 7 * recipe.gaussian(x, 0.75, sigma)
    )
    fitted = spatial_response({"C_E": np.tile(profile / 1000, (10, 1))}, cfg, [0, 10])
    assert fitted == pytest.approx(dict(background=5, A=12, B=7))


@pytest.mark.parametrize("identity,expected", [("A", 0), ("B", 1), ("weak", 0)])
def test_cycle_dominance_decodes_complete_volleys_and_keeps_unresolved(
    identity, expected
):
    from experiments.exp179.analyse import cycle_dominance

    cfg = recipe.configuration()
    cfg["dt_ms"] = 1
    settings = recipe.dominance_configuration()
    x = np.arange(400) / 400
    sigma = np.sqrt(
        sum(
            cfg[key] ** 2
            for key in ("spatial_sigma", "sensory_kernel_sigma", "cross_kernel_sigma")
        )
    )
    # Analytic rate arrays test the decoder without simulating a network.
    profile = (
        np.full(400, 5.0)
        if identity == "weak"
        else (5 + 20 * recipe.gaussian(x, 0.25 if identity == "A" else 0.75, sigma))
    )
    events = np.zeros((2400, 400))
    events[np.arange(20, 2400, 40)] = profile * 0.04
    measured = cycle_dominance({"C_E": events}, cfg, [250, 2300], settings)
    assert measured["cycle_count"] > 40
    assert measured["B_fraction"] == expected
    assert measured["unresolved_count"] == (
        measured["cycle_count"] if identity == "weak" else 0
    )
    assert measured["median_peak_interval_ms"] == pytest.approx(40)
    assert all(c["start_ms"] >= 250 and c["end_ms"] <= 2300 for c in measured["cycles"])


def test_cycle_dominance_no_cycles_is_unavailable():
    from experiments.exp179.analyse import cycle_dominance

    cfg = recipe.configuration()
    cfg["dt_ms"] = 1
    measured = cycle_dominance(
        {"C_E": np.zeros((2400, 400))},
        cfg,
        [250, 2300],
        recipe.dominance_configuration(),
    )
    assert measured["cycle_count"] == 0
    assert measured["B_fraction"] is None
    assert measured["unresolved_fraction"] is None


def test_fixed_time_bins_include_weak_bins_and_do_not_require_cycles():
    from experiments.exp179.analyse import binned_dominance

    cfg = recipe.configuration()
    cfg["dt_ms"] = 1
    settings = recipe.causal_configuration()
    x = np.arange(400) / 400
    sigma = np.sqrt(
        sum(
            cfg[k] ** 2
            for k in ("spatial_sigma", "sensory_kernel_sigma", "cross_kernel_sigma")
        )
    )
    a = recipe.gaussian(x, 0.25, sigma)
    b = recipe.gaussian(x, 0.75, sigma)
    profiles = np.vstack(
        [
            np.tile((5 + 10 * a) / 1000, (50, 1)),
            np.tile((5 + 10 * b) / 1000, (50, 1)),
            np.tile(np.ones(400) * 0.005, (50, 1)),
        ]
    )
    result = binned_dominance({"C_E": profiles}, cfg, [0, 150], settings)
    assert (
        result["bin_count"] == 3
        and result["B_count"] == 1
        and result["unresolved_count"] == 1
    )
    assert result["B_fraction"] == pytest.approx(1 / 3)


def test_clock_packet_counts_refractory_and_timing_change():
    settings = recipe.causal_configuration()
    source = np.zeros((2400, 4), dtype=np.uint8)
    source[20::40] = 1
    a = recipe.packet_events(source, 1, 64, 0, "A", 1791209, settings)
    b = recipe.packet_events(source, 1, 64, 5.5, "A", 1791209, settings)
    assert not np.array_equal(a, b)
    for lo, hi in zip(
        settings["count_blocks_ms"][:-1], settings["count_blocks_ms"][1:], strict=True
    ):
        np.testing.assert_array_equal(a[lo:hi].sum(0), source[lo:hi].sum(0))
        np.testing.assert_array_equal(b[lo:hi].sum(0), source[lo:hi].sum(0))
    for neuron in range(4):
        assert np.diff(np.flatnonzero(a[:, neuron])).min() >= 3
    np.testing.assert_array_equal(
        recipe.shifted_events(a, 1, [300, 1900], 7)[300:1900].sum(0), a[300:1900].sum(0)
    )


def test_clock_capture_detects_a_missing_receiver_cycle():
    from experiments.exp179.analyse import clock_capture

    settings = recipe.causal_configuration()
    settings["clock_window_ms"] = [0, 2400]
    cfg = recipe.configuration()
    t = np.arange(24000) * cfg["dt_ms"]
    events = (0.01 + 0.005 * np.cos(2 * np.pi * 45 * t / 1000))[:, None]
    locked = clock_capture(events, 0.1, settings)
    assert locked["phase_range_cycles"] < 0.01
    events[np.abs(t - 1000) < 11.12] = 0.005
    slipped = clock_capture(events, 0.1, settings)
    assert slipped["phase_range_cycles"] > 0.8


def test_report_native_weight_reader_uses_arrays_not_initializers(tmp_path):
    import subprocess

    array = np.array([[0, 1, 2], [0, 0, 3]], dtype=np.float32)
    parameter_file = tmp_path / "parameters.npz"
    np.savez_compressed(parameter_file, parameter_0000=array)
    module = (Path(__file__).parent / "report/native-weights.ts").resolve()
    program = tmp_path / "read.ts"
    program.write_text(
        f'import {{weightStatistics}} from {json.dumps(str(module))};\nconsole.log(JSON.stringify(weightStatistics(await Bun.file(process.argv[2]).bytes(),"parameter_0000")));\n'
    )
    actual = json.loads(
        subprocess.run(
            ["bun", "run", str(program), str(parameter_file)],
            check=True,
            text=True,
            capture_output=True,
        ).stdout
    )
    assert actual["total"] == 6 and actual["nonzero"] == 3
    assert actual["mean"] == pytest.approx(2)
    assert actual["sd"] == pytest.approx(np.std([1, 2, 3]))


def test_formal_causal_pipeline_has_no_scratch_imports_or_default_weight_fallback():
    root = Path(__file__).parent
    for name in ["recipe.py", "compute.py", "analyse.py", "present.py"]:
        text = (root / name).read_text()
        assert ".scratch/" not in text
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("runner", "coherence", "fresh_noise", "evidence")
                )
