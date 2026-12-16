"""Data and report contracts only; these tests never simulate a network."""

import re

import numpy as np
import pytest
from experiments.exp180 import analyse, recipe
from pingstore.library import PingstoreError, SourceRun


def test_coordinate_archive_preserves_spikes_and_undefined_values(tmp_path):
    original = np.array([[0, 1], [1, 0]], dtype=np.int8)
    analyse.save_coordinates(tmp_path, {"spikes": original, "undefined": float("nan")})
    restored = analyse.load_coordinates(tmp_path)
    np.testing.assert_array_equal(restored["spikes"], original)
    assert restored["spikes"].dtype == original.dtype
    assert np.isnan(restored["undefined"])


def test_coordinate_archive_rejects_unreferenced_arrays(tmp_path):
    analyse.save_coordinates(tmp_path, {"scalar": 1})
    np.savez(tmp_path / "arrays.npz", unreferenced=np.ones(2))
    with pytest.raises(PingstoreError, match="Unreferenced"):
        analyse.load_coordinates(tmp_path)


def test_coordinate_archive_rejects_infinity(tmp_path):
    with pytest.raises(PingstoreError, match="numerical arrays"):
        analyse.save_coordinates(tmp_path, {"values": np.array([np.inf])})


def test_manuscript_and_five_slides_consume_only_exp180():
    root = analyse.REPO
    report = (root / "experiments/exp180/report/report.mdx").read_text()
    manuscript = (root / "notes/manuscript/index.mdx").read_text()
    appendix = (root / "notes/manuscript/appendix.mdx").read_text()
    slides = re.findall(r"<Slide\s.*?</Slide>", report, re.S)
    assert len(slides) == 5
    names = tuple(f"figure_grid_{i}.svg" for i in range(1, 6))
    for slide, name in zip(slides, names, strict=True):
        assert f'file="{name}"' in slide
    for text, count in ((report, 5), (manuscript, 10), (appendix, 4)):
        assert (
            re.findall(r'<PublishedFigure\s+experiment="([^"]+)"', text)
            == ["exp180"] * count
        )
    assert "remaining grid cell" not in report
    assert "reportSnapshots" not in appendix


@pytest.mark.regression
def test_import_reads_data_and_never_upstream_presentations(monkeypatch):
    if not (analyse.REPO / ".pingstore/runs" / recipe.SOURCES["exp023"]).is_dir():
        pytest.skip("Pinned local scientific evidence is unavailable")
    original_file = SourceRun.file

    def data_file(run, *parts):
        assert run.record.get("stage") != "present"
        assert run.record["experiment"] != "exp110"
        assert str(parts[-1]).endswith((".json", ".npz"))
        return original_file(run, *parts)

    monkeypatch.setattr(SourceRun, "file", data_file)
    sources, coordinates, numbers = analyse.import_data(recipe.configuration())
    assert all(
        run.record.get("stage") in {"analyse", "compute"} for run in sources.values()
    )
    assert set(coordinates) == {
        "schema",
        "pool_reduction",
        "decision_budget",
        "decay_tradeoff",
        *[f"figure{i:02d}" for i in range(1, 11)],
    }
    assert len(numbers["sources"]) == 16
    artificial = coordinates["figure03"]["artificial"]
    assert artificial["raster"]["E_spikes"].shape == (2000, 1024)
    assert artificial["raster_selection"]["label"] == 0
    assert (
        artificial["raster_selection"]["original_index"]
        == coordinates["figure03"]["dynamics"]["matched_input"]["image_index"]
    )
    assert (
        coordinates["figure03"]["dynamics"]["matched_input"]["anchor_input_sha256"]
        == artificial["raster_selection"]["shared_sensory_sha256"]
    )
    assert len(artificial["frontier"]) == 6
    assert numbers["artificial_inhibition"]["test_protocol"]["samples"] == 1000
    assert coordinates["figure10"]["stream"]["correct"] == [1] * 5
    assert all(
        not name.endswith((".svg", ".pdf", ".png"))
        for names in numbers["source_files"].values()
        for name in names
    )


def test_analysis_override_cannot_select_presentation():
    sources = {**recipe.SOURCES, "exp023": "exp023-r030-present"}
    if not (analyse.REPO / ".pingstore/runs/exp023-r030-present").is_dir():
        pytest.skip("Pinned presentation metadata unavailable")
    with pytest.raises(PingstoreError, match="not a analyse run"):
        analyse.import_data(recipe.configuration(sources=sources))


@pytest.mark.regression
def test_decay_composite_has_square_left_panels_and_larger_right_plot(monkeypatch):
    if not (analyse.REPO / ".pingstore/runs" / recipe.SOURCES["exp123"]).is_dir():
        pytest.skip("Pinned inhibitory-decay evidence unavailable")
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        assert len(figure.axes) == 6  # Four data panels and two colour scales.
        left = [axis.get_position() for axis in figure.axes[:2]]
        right = figure.axes[3].get_position()
        assert right.x0 > max(box.x1 for box in left)
        width, height = figure.get_size_inches()
        for box in left:
            assert box.width * width == pytest.approx(box.height * height)
        assert right.width > 1.5 * max(box.width for box in left)
        assert [len(axis.lines[0].get_xdata()) for axis in figure.axes[:2]] == [19] * 2
        assert len(figure.axes[3].collections[0].get_offsets()) == 14
        distributions = coordinates["figure06"]["cycles"]["per_tau_equal_network"]
        expected = [
            [
                distributions[f"tau_{tau:g}"][key]
                for key in ("frac_zero", "frac_one", "frac_two", "frac_three_plus")
            ]
            for tau in (4.5, 6, 9, 12, 18, 27)
        ]
        np.testing.assert_array_equal(figure.axes[2].images[0].get_array(), expected)
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    previous = present.theme.PAPER_MODE
    try:
        present.theme.set_paper_mode(True)
        present.plot_timescale_participation_cost(
            coordinates["decay_tradeoff"],
            coordinates["figure06"]["cycles"],
            analyse.REPO,
        )
    finally:
        present.theme.set_paper_mode(previous)
        present.theme.apply()
    assert checked


@pytest.mark.regression
def test_unified_opening_uses_trained_rasters_spectra_and_rate_sweep(monkeypatch):
    from experiments.exp180 import present

    _, coordinates, numbers = analyse.import_data(recipe.configuration())
    data = coordinates["figure03"]
    assert numbers["trained_dynamics"]["parents"] == {
        key: {"run_id": recipe.SOURCES[key]} for key in ("exp025", "exp171")
    }
    assert data["dynamics"]["anchor_validation"].startswith("exact per-neuron")
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        panels = {
            letter: next(
                axis
                for axis in figure.axes
                if letter
                in [text.get_text() for text in axis.texts if text.get_zorder() == 100]
            )
            for letter in "ABCDEFGHI"
        }
        for line, kind in zip(
            panels["D"].lines, ("coba", "ping", "artificial"), strict=True
        ):
            spectrum = data["dynamics"]["spectra"][kind]
            band = (spectrum["frequency_hz"] >= 5) & (spectrum["frequency_hz"] <= 150)
            np.testing.assert_array_equal(
                line.get_ydata(), spectrum["band_normalized_density"][band]
            )
            np.testing.assert_allclose(
                np.trapezoid(line.get_ydata(), line.get_xdata()), 1.0, rtol=1e-12
            )
        assert panels["D"].get_yscale() == "linear"
        for letter, population in (("E", "e"), ("F", "i")):
            kinds = (
                ("coba", "ping", "artificial")
                if population == "e"
                else ("ping", "artificial")
            )
            for line, kind in zip(panels[letter].lines, kinds, strict=True):
                np.testing.assert_array_equal(
                    line.get_xdata(),
                    data["dynamics"]["configuration"]["input_rates_hz"],
                )
                np.testing.assert_array_equal(
                    line.get_ydata(),
                    data["dynamics"]["rates"][kind][
                        "events"
                        if (kind, population) == ("artificial", "i")
                        else population
                    ],
                )
        assert panels["E"].get_ylim() == panels["F"].get_ylim()
        np.testing.assert_array_equal(
            panels["G"].lines[0].get_ydata(),
            data["results"]["plot_data"]["baseline"]["coba"]["acc_mean"],
        )
        for letter in "DEFGHI":
            assert panels[letter].get_position().width == pytest.approx(
                panels["A"].get_position().width
            )
        assert panels["G"].get_position().y0 == pytest.approx(
            panels["I"].get_position().y0
        )
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.fig_unified_opening(data, coordinates["figure09"], analyse.REPO)
    assert checked


@pytest.mark.regression
def test_figure_three_embeds_timestep_as_bottom_right_panel_f(monkeypatch):
    if not (analyse.REPO / ".pingstore/runs" / recipe.SOURCES["exp044"]).is_dir():
        pytest.skip("Pinned timestep evidence unavailable")
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    data = coordinates["figure03"]
    timestep = coordinates["figure09"]
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        assert len(figure.axes) == 7  # Six panels plus F's accuracy axis.
        bottom = [axis.get_position() for axis in figure.axes[3:6]]
        assert bottom[0].x0 < bottom[1].x0 < bottom[2].x0
        assert bottom[0].y0 == pytest.approx(bottom[2].y0)
        assert "F" in [text.get_text() for text in figure.axes[5].texts]
        np.testing.assert_array_equal(
            figure.axes[5].lines[0].get_ydata(),
            [row["e_rate_hz"]["mean"] for row in timestep],
        )
        np.testing.assert_array_equal(
            figure.axes[6].lines[0].get_ydata(),
            [row["acc"]["mean"] for row in timestep],
        )
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    previous = present.theme.PAPER_MODE
    try:
        present.theme.set_paper_mode(True)
        present.fig_results_compound(
            data["results"]["plot_data"]["baseline"],
            data["rasters"],
            data["artificial"],
            timestep,
            analyse.REPO,
        )
    finally:
        present.theme.set_paper_mode(previous)
        present.theme.apply()
    assert checked


@pytest.mark.regression
def test_decision_pool_figure_keeps_protocols_in_separate_rows(monkeypatch):
    if not (analyse.REPO / ".pingstore/runs" / recipe.SOURCES["exp174"]).is_dir():
        pytest.skip("Pinned decision-budget evidence unavailable")
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        assert len(figure.axes) == 6
        top, bottom = figure.axes[:3], figure.axes[3:]
        assert min(axis.get_position().y0 for axis in top) > max(
            axis.get_position().y1 for axis in bottom
        )
        assert len(top[1].lines[0].get_xdata()) == 2000
        assert bottom[0].get_xscale() == "log"
        np.testing.assert_array_equal(
            bottom[1].lines[0].get_ydata(),
            [
                row["test_accuracy"]["percent"]
                for row in coordinates["pool_reduction"]["rates"]
            ],
        )
        for letter, axis in zip("ABCDEF", figure.axes, strict=True):
            assert letter in [text.get_text() for text in axis.texts]
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    previous = present.theme.PAPER_MODE
    try:
        present.theme.set_paper_mode(True)
        present.plot_decision_pool_compound(
            coordinates["decision_budget"], coordinates["pool_reduction"], analyse.REPO
        )
    finally:
        present.theme.set_paper_mode(previous)
        present.theme.apply()
    assert checked


@pytest.mark.regression
def test_perturbation_figure_preserves_curves_and_replay_panels(monkeypatch):
    if not (analyse.REPO / ".pingstore/runs" / recipe.SOURCES["exp042"]).is_dir():
        pytest.skip("Pinned replay evidence unavailable")
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    replay = coordinates["figure08"]
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        assert len(figure.axes) == 8  # Six panels plus two accuracy axes.
        for letter, axis in zip("ABCDEF", figure.axes[:6], strict=True):
            assert letter in [text.get_text() for text in axis.texts]
        assert len(figure.axes[2].collections) == 2
        assert len(figure.axes[3].collections) == 2
        np.testing.assert_array_equal(
            figure.axes[0].lines[0].get_ydata(),
            coordinates["figure07"]["panels"]["drop"]["coba"]["mean"],
        )
        for axis_index, key in ((4, "cell_jitter_sweep"), (5, "jitter_sweep")):
            rows = replay["results"]["aggregate"][key]
            np.testing.assert_array_equal(
                figure.axes[axis_index].lines[0].get_ydata(),
                [row["e_rate_hz"]["mean"] for row in rows],
            )
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    previous = present.theme.PAPER_MODE
    try:
        present.theme.set_paper_mode(True)
        present.plot_perturbation_compound(
            coordinates["figure07"], replay, analyse.REPO
        )
    finally:
        present.theme.set_paper_mode(previous)
        present.theme.apply()
    assert checked


@pytest.mark.regression
def test_loop_transfer_imports_rhythmicity_and_drops_rasters(monkeypatch):
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    data = coordinates["figure04"]
    assert set(data) == {"points", "rhythmicity"}
    checked = []

    def inspect(figure, destination, **kwargs):
        figure.canvas.draw()
        assert (
            len(figure.axes) == 2
        )  # Accuracy/rhythmicity above rates, sharing the bottom x axis.
        accuracy, rhythm = figure.axes
        (rate,) = accuracy.child_axes
        assert rate.get_gid() == "loop-rate-inset"
        assert accuracy.get_ylim() == (0, 100)
        assert accuracy.yaxis.get_label_position() == "left"
        assert rhythm.yaxis.get_label_position() == "right"
        assert rhythm.spines["right"].get_position() == ("outward", 0)
        assert rhythm.get_ylabel() == "Rhythmicity"
        assert rhythm.get_position().bounds == accuracy.get_position().bounds
        assert rate.get_position().y1 < accuracy.get_position().y0
        assert rate.get_position().x0 == pytest.approx(accuracy.get_position().x0)
        assert rate.get_position().width == pytest.approx(accuracy.get_position().width)
        assert rate.get_position().height == pytest.approx(
            accuracy.get_position().height
        )
        assert rate.get_shared_x_axes().joined(rate, accuracy)
        assert not any(label.get_visible() for label in accuracy.get_xticklabels())
        assert rate.get_xlim() == accuracy.get_xlim() == (-0.05, 1.05)
        np.testing.assert_array_equal(
            rhythm.lines[0].get_ydata(),
            [row["contrast"] for row in data["rhythmicity"]["rows"]],
        )
        np.testing.assert_array_equal(
            rate.lines[0].get_ydata(),
            [row["hid_rate_hz"] for row in data["points"]],
        )
        np.testing.assert_array_equal(
            accuracy.lines[0].get_ydata(),
            [row["acc"] for row in data["points"]],
        )
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.fig_loop_transfer_compound(
        data["points"],
        data["rhythmicity"]["rows"],
        analyse.REPO,
        "",
    )
    assert checked


@pytest.mark.regression
def test_training_summary_preserves_individual_networks_and_endpoint_summaries(
    monkeypatch,
):
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    data = coordinates["figure05"]
    conditions = [
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    ]
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        assert len(figure.axes) == 2
        assert figure.axes[1].get_ylim() == (84, 94)
        for axis, key, container, offset, letter in [
            (figure.axes[0], "e_rate_hz", 0, -0.18, "A"),
            (figure.axes[0], "i_rate_hz", 1, 0.18, "A"),
        ]:
            assert letter in [text.get_text() for text in axis.texts]
            line, _, errorbars = axis.containers[container].lines
            assert line.get_linestyle() == "None"
            np.testing.assert_array_equal(line.get_xdata(), np.arange(4) + offset)
            for index, condition in enumerate(conditions):
                np.testing.assert_array_equal(
                    axis.collections[index + 5 * container].get_offsets()[:, 1],
                    data["outcomes"][condition][key]["values"],
                )
            means = np.array(
                [data["outcomes"][condition][key]["mean"] for condition in conditions]
            )
            sem = np.array(
                [data["outcomes"][condition][key]["sem"] for condition in conditions]
            )
            np.testing.assert_array_equal(line.get_ydata(), means)
            np.testing.assert_allclose(
                [segment[:, 1] for segment in errorbars[0].get_segments()],
                np.column_stack([means - sem, means + sem]),
            )
        for container, condition in zip(
            figure.axes[1].containers, conditions, strict=True
        ):
            line, _, bars = container.lines
            outcome = data["outcomes"][condition]
            np.testing.assert_array_equal(
                line.get_xdata(), [outcome["contrast"]["mean"]]
            )
            np.testing.assert_array_equal(line.get_ydata(), [outcome["acc"]["mean"]])
            for bar, key, dimension in zip(
                bars, ("contrast", "acc"), (0, 1), strict=True
            ):
                point = outcome[key]
                np.testing.assert_allclose(
                    bar.get_segments()[0][:, dimension],
                    [point["mean"] - point["sem"], point["mean"] + point["sem"]],
                )
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.fig_training_summary(data, analyse.REPO, "")
    assert checked


@pytest.mark.regression
def test_loop_training_compound_keeps_protocols_in_separate_panels(monkeypatch):
    from experiments.exp180 import present

    _, coordinates, _ = analyse.import_data(recipe.configuration())
    checked = []

    def inspect(figure, destination):
        figure.canvas.draw()
        assert len(figure.axes) == 4
        insertion, activity, performance = figure.axes[:3]
        assert insertion.child_axes[0].get_gid() == "loop-rate-inset"
        assert insertion.get_position().x1 < activity.get_position().x0
        assert activity.get_position().y0 > performance.get_position().y1
        assert len(activity.containers) == 2
        assert len(performance.containers) == 4
        assert {text.get_text() for text in performance.texts} >= {
            "Frozen",
            "Std.",
            "10%",
            "Zero",
            "C",
        }
        for letter, axis in zip("ABC", figure.axes[:3], strict=True):
            assert letter in [text.get_text() for text in axis.texts]
        checked.append(True)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.fig_loop_training_compound(
        coordinates["figure04"], coordinates["figure05"], analyse.REPO
    )
    assert checked


@pytest.mark.regression
def test_packed_grids_preserve_plot_order_and_six_empty_cells(monkeypatch, tmp_path):
    from experiments.exp180 import present

    _, data, _ = analyse.import_data(recipe.configuration())
    checked = []

    def inspect(fig, destination):
        panels = {
            text.get_text(): axis
            for axis in fig.axes
            for text in axis.texts
            if text.get_zorder() == 100
        }
        name = destination.name
        assert fig.get_gid() == "packed-grid"
        assert len(panels) == (3 if name == "stream_grid" else 9)
        if name == "timescale_decision_grid":
            np.testing.assert_array_equal(
                panels["A"].lines[0].get_ydata(),
                [
                    r["participation_e_pct"]
                    for r in data["decay_tradeoff"]["dynamics"]["summaries"]
                ],
            )
            assert panels["H"].get_xscale() == "log"
        elif name == "training_perturbation_grid":
            assert panels["A"].get_yscale() == "log"
            np.testing.assert_array_equal(
                panels["I"].lines[0].get_ydata(),
                [
                    r["e_rate_hz"]["mean"]
                    for r in data["figure08"]["results"]["aggregate"][
                        "cell_jitter_sweep"
                    ]
                ],
            )
        else:
            assert all(axis.get_position().y0 > 0.65 for axis in panels.values())
            assert not panels["B"].axison
            np.testing.assert_array_equal(
                panels["C"].images[0].get_array(),
                100 * np.asarray(data["figure10"]["summary"]["grid"]),
            )
            assert len([a for a in fig.axes if a.get_gid() == "stream-detail"]) == 9
        checked.append(name)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.plot_packed_grids(data, tmp_path)
    assert tuple(checked) == present.PACKED_FIGURES


@pytest.mark.regression
def test_two_by_two_keeps_panel_ids_and_matches_raster_spectra(monkeypatch, tmp_path):
    from experiments.exp180 import present

    _, data, _ = analyse.import_data(recipe.configuration())
    seen = []
    collected = {}

    def inspect(fig, path):
        panels = {
            axis.get_gid(): axis
            for axis in fig.axes
            if re.fullmatch(r"F\d+", axis.get_gid() or "")
        }
        number = len(seen) + 1
        collected.update(panels)
        ids = (
            (1, 2, 3, 4),
            (5, 8, 10),
            (12, 14, 15, 16, 17),
            (18, 19, 20, 21),
            (22, 23),
        )[number - 1]
        count, start = len(ids), 0
        assert set(panels) == {f"F{i}" for i in ids}
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pt = renderer.points_to_pixels(1)
        _check_grid_layout(fig, panels, ids, start, count, number, renderer, pt)
        _check_neutral_axes(fig)
        if number == 1:
            response = collected["F4"]
            assert not response.axison
            conditions = response.child_axes
            assert len(conditions) == 3
            assert conditions[0].get_ylabel() == "Rate (Hz)"
            assert [len(ax.lines) for ax in conditions] == [1, 2, 2]
            assert [ax.texts[0].get_text() for ax in conditions] == [
                "Loop off",
                "Loop on",
                "Artificial I",
            ]
            assert all(
                conditions[0].get_shared_y_axes().joined(conditions[0], ax)
                for ax in conditions[1:]
            )
            assert all(
                not tick.get_visible()
                for ax in conditions[1:]
                for tick in ax.get_yticklabels()
            )
            assert [t.get_text() for t in conditions[0].get_legend().get_texts()] == [
                "E",
                "I",
            ]
            assert all(ax.get_legend() is None for ax in conditions[1:])
            dynamics = data["figure03"]["dynamics"]
            expected = [
                ("coba", "e"),
                ("ping", "e"),
                ("ping", "i"),
                ("artificial", "e"),
                ("artificial", "i"),
            ]
            for line, (kind, population) in zip(
                [line for ax in conditions for line in ax.lines], expected, strict=True
            ):
                assert line.get_color() == (
                    present.theme.DEEP_RED
                    if population == "i"
                    else present.theme.INK_BLACK
                )
                assert line.get_marker() == "o"
                assert line.get_linestyle() == "-"
                assert line.get_markerfacecolor() == line.get_color()
                np.testing.assert_array_equal(
                    line.get_xdata(), dynamics["configuration"]["input_rates_hz"]
                )
                np.testing.assert_array_equal(
                    line.get_ydata(),
                    dynamics["rates"][kind]["events"]
                    if (kind, population) == ("artificial", "i")
                    else dynamics["rates"][kind][population],
                )
            for name, kind in (("F1", "coba"), ("F2", "ping"), ("F3", "artificial")):
                (inset,) = panels[name].findobj(
                    lambda item: item.get_gid() == "loop-psd-inset"
                )
                assert inset.get_xlabel() == "Frequency (Hz)"
                assert inset.get_xlim() == (5, 150)
                np.testing.assert_array_equal(inset.get_xticks(), [5, 50, 100, 150])
                (frame,) = panels[name].child_axes
                label = inset.xaxis.label.get_window_extent(renderer)
                assert frame.bbox.contains(label.x0, label.y0)
                assert frame.bbox.contains(label.x1, label.y1)
                assert label.y1 < min(
                    t.get_window_extent(renderer).y0 for t in inset.get_xticklabels()
                )
                values = data["figure03"]["dynamics"]["spectra"][kind]
                hz = values["frequency_hz"]
                band = (hz >= 5) & (hz <= 150)
                np.testing.assert_array_equal(inset.lines[0].get_xdata(), hz[band])
                np.testing.assert_array_equal(
                    inset.lines[0].get_ydata(), values["band_normalized_density"][band]
                )
        elif number == 3:
            assert collected["F12"].get_legend() is None
            assert collected["F14"].get_legend() is None
            _check_ceiling_outcomes(collected["F14"], data)
            assert len(fig.legends) == 1
            assert len(collected["F16"].child_axes) == 2
            decay_key = collected["F16"].child_axes[1]
            assert decay_key.get_title(loc="left") == "I decay (ms)"
            assert [tick.get_text() for tick in decay_key.get_xticklabels()] == [
                "30",
                "12",
                "6",
                "3",
            ]
            assert collected["F16"].yaxis.get_label_position() == "left"
            pool = collected["F15"]
            pool_twin = next(
                ax
                for ax in fig.axes
                if ax is not pool and ax.get_shared_x_axes().joined(pool, ax)
            )
            frontier, temporal = collected["F16"], collected["F17"]
            assert (
                frontier.yaxis.label.get_window_extent(renderer).x0
                - pool_twin.get_tightbbox(renderer).x1
            ) / pt >= 6
            assert (
                temporal.yaxis.label.get_window_extent(renderer).x0
                - frontier.get_tightbbox(renderer).x1
            ) / pt >= 6

            label_boxes = [
                ax.yaxis.label.get_window_extent(renderer)
                for ax in fig.axes
                if ax.get_ylabel()
            ]
            assert all(
                not box.overlaps(other)
                for i, box in enumerate(label_boxes)
                for other in label_boxes[:i]
            )
            off, on, artificial, connector = collected["F12"].lines
            for curve in (off, on):
                assert curve.get_markevery()[-1] == len(curve.get_xdata()) - 1
            assert connector.get_linestyle() == "--"
            np.testing.assert_array_equal(
                connector.get_xydata(),
                [off.get_xydata()[-1], artificial.get_xydata()[0]],
            )
        elif number == 2:
            maps = collected["F5"].child_axes
            assert (
                maps[0].images[0].get_clim() == maps[1].images[0].get_clim() == (0, 300)
            )
            assert maps[2].images[0].get_clim() == (0, 1)
            assert all(
                maps[0].get_shared_y_axes().joined(maps[0], other) for other in maps[1:]
            )
            assert any(
                ax.get_gid() == "frequency-inset" for ax in collected["F10"].child_axes
            )
            (inset,) = [
                ax
                for ax in collected["F10"].child_axes
                if ax.get_gid() == "amplitude-inset"
            ]
            _, _, sweep, _ = present._adapt_exp117_figure2(data["figure02"]["theory"])
            for line, direction in zip(inset.lines, ("up", "down"), strict=True):
                np.testing.assert_array_equal(
                    line.get_xdata(), [r["I_ext"] for r in sweep[direction]]
                )
                np.testing.assert_allclose(
                    line.get_ydata(), [1000 * r["amp"] for r in sweep[direction]]
                )
        elif number == 4:
            _check_loop_and_decision(fig, collected, data, present)
        elif number == 5:
            _check_training_and_perturbation(collected, data, pt, present)
        if number == 5:
            rate = collected["F21"]
            (accuracy,) = [
                ax
                for ax in rate.figure.axes
                if ax.get_ylabel() == "Test accuracy (%)"
                and ax.get_shared_x_axes().joined(rate, ax)
            ]
            assert accuracy.spines["right"].get_linestyle() == "-"
            assert rate.spines["left"].get_linestyle() == "-"
            assert len(rate.lines) == len(accuracy.lines) == 2
            for index, (key, colour) in enumerate(
                (
                    ("cell_jitter_sweep", present.theme.INK_BLACK),
                    ("jitter_sweep", present.theme.DEEP_RED),
                )
            ):
                rows = [
                    r
                    for r in data["figure08"]["results"]["aggregate"][key]
                    if r["sigma_ms"] <= 14
                ]
                for axis, field, style in (
                    (rate, "e_rate_hz", "--"),
                    (accuracy, "acc", "-"),
                ):
                    line = axis.lines[index]
                    assert line.get_color() == colour
                    assert line.get_linestyle() == style
                    np.testing.assert_array_equal(
                        line.get_xdata(), [r["sigma_ms"] for r in rows]
                    )
                    np.testing.assert_array_equal(
                        line.get_ydata(), [r[field]["mean"] for r in rows]
                    )
                assert rate.lines[index].get_markerfacecolor() == colour
                assert accuracy.lines[index].get_markerfacecolor() == colour
            assert not collected["F22"].axison
            assert collected["F22"].bbox.width > 2 * collected["F23"].bbox.width
            _check_stream_panel_centering(fig, collected, renderer, pt)
            stream_axes = [
                axis
                for axis in fig.axes
                if axis.get_gid() == "stream-detail"
                and axis.get_subplotspec() is not None
            ]
            assert len(stream_axes) == 3
            evidence = next(
                axis for axis in stream_axes if axis.get_ylabel() == "Count share"
            )
            raster = next(axis for axis in stream_axes if axis.collections)
            assert (evidence.bbox.y0 - raster.bbox.y1) / pt == pytest.approx(10)
            _check_stream_visual_hierarchy(evidence, raster, data, fig)

            assert all(axis.spines["left"].get_visible() for axis in stream_axes)
            assert all(
                axis.spines["left"].get_linewidth() == 0.8 for axis in stream_axes
            )

            assert [text.get_text() for text in fig.legends[0].get_texts()] == [
                "True class",
                "Runner-up",
            ]
            assert collected["F23"].child_axes[0]._colorbar.orientation == "horizontal"
            assert collected["F23"].child_axes[0].bbox.y0 > collected["F23"].bbox.y1

            image = collected["F23"].images[0]
            assert image.to_rgba(100)[0] < image.to_rgba(0)[0]
            np.testing.assert_array_equal(
                collected["F23"].images[0].get_array(),
                100 * np.asarray(data["figure10"]["summary"]["grid"]),
            )
        seen.append(path.name)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.plot_two_by_two(data, tmp_path)
    assert tuple(seen) == present.TWO_BY_TWO_FIGURES


def _check_training_and_perturbation(collected, data, pt, present):
    from matplotlib.colors import to_rgba

    overlay = collected["F19"]
    assert overlay.get_subplotspec().colspan.start == 1
    assert overlay.get_ylabel() == "Rhythmicity"
    rates = next(
        axis
        for axis in overlay.figure.axes
        if axis.get_ylabel() == "Per-neuron rate (Hz)"
    )
    assert rates.yaxis.get_label_position() == "right"
    assert len(rates.patches) == 8
    assert len(overlay.patches) == 4
    conditions = (
        "frozen_ping",
        "trainable_ping_init",
        "trainable_small_init",
        "trainable_zero_init",
    )
    for index, condition in enumerate(conditions):
        outcome = data["figure05"]["outcomes"][condition]
        bar = overlay.patches[index]
        assert bar.get_height() == outcome["contrast"]["mean"]
        assert bar.get_facecolor() == to_rgba(present.theme.INK_BLACK)
        assert bar.get_x() + bar.get_width() / 2 == pytest.approx(index - 0.26)
        _, _, bars = overlay.containers[0].lines
        np.testing.assert_allclose(
            bars[0].get_segments()[index][:, 1],
            [
                outcome["contrast"]["mean"] - outcome["contrast"]["sem"],
                outcome["contrast"]["mean"] + outcome["contrast"]["sem"],
            ],
        )
        for population, key in enumerate(("e_rate_hz", "i_rate_hz")):
            bar = rates.patches[population * 4 + index]
            assert bar.get_height() == outcome[key]["mean"]
            assert bar.get_facecolor()[3] == 0.08
            assert bar.get_linewidth() > 0
        assert any(
            f"{outcome['acc']['mean']:.1f}±{outcome['acc']['sem']:.1f}%"
            == note.get_text()
            for note in overlay.texts
        )
        top = max(
            scale.transData.transform(
                (index, outcome[key]["mean"] + outcome[key]["sem"])
            )[1]
            for key, scale in (
                ("contrast", overlay),
                ("e_rate_hz", rates),
                ("i_rate_hz", rates),
            )
        )
        label = overlay.texts[index].get_window_extent(
            overlay.figure.canvas.get_renderer()
        )
        assert (label.y0 - top) / pt >= 3
        assert label.y1 < overlay.get_legend().get_window_extent().y0
    accuracy_labels = [
        note for note in overlay.texts if note.get_gid() == "training-accuracy"
    ]
    assert len({round(note.get_window_extent().y0, 5) for note in accuracy_labels}) == 1
    assert any(note.get_text() == "Accuracy (%)" for note in overlay.texts)
    assert overlay.get_legend().get_window_extent().y0 > overlay.bbox.y1
    np.testing.assert_array_equal(
        collected["F20"].lines[0].get_ydata(),
        data["figure07"]["panels"]["drop"]["coba"]["mean"],
    )
    merged = collected["F20"]
    assert len(merged.lines) == 4
    off, on = merged.lines[:2]
    assert (off.get_markevery(), on.get_markevery()) == ((0, 2), (1, 2))
    assert off.get_linewidth() > on.get_linewidth()
    assert on.get_zorder() > off.get_zorder() > merged.lines[2].get_zorder()
    assert [line.get_linestyle() for line in merged.lines] == ["-", "-", "--", "--"]
    for line, (key, model) in zip(
        merged.lines,
        (("drop", "coba"), ("drop", "ping"), ("add", "coba"), ("add", "ping")),
        strict=True,
    ):
        row = data["figure07"]["panels"][key][model]
        np.testing.assert_array_equal(line.get_xdata(), row["x"])
        np.testing.assert_array_equal(line.get_ydata(), row["mean"])
    assert len(merged.collections) == 4


def _check_loop_and_decision(fig, collected, data, present):
    fig.canvas.draw()
    upper = collected["F18"]
    (lower,) = upper.child_axes
    reference = collected["F19"].get_position()
    assert upper.get_position().y1 == pytest.approx(reference.y1)
    assert lower.get_position().y0 == pytest.approx(reference.y0)
    assert upper.get_position().height == pytest.approx(lower.get_position().height)
    renderer = fig.canvas.get_renderer()
    assert upper.get_legend().get_window_extent(renderer).y0 > upper.bbox.y1
    (inset,) = [
        ax
        for ax in collected["F8"].child_axes
        if ax.get_gid() == "cycle-fractions-inset"
    ]
    taus, fractions = present.cycle_fraction_matrix(data["figure06"]["cycles"])
    for index, line in enumerate(inset.lines):
        np.testing.assert_array_equal(line.get_xdata(), taus)
        np.testing.assert_allclose(line.get_ydata(), 100 * fractions[:, index])
    main = collected["F17"]
    (cost,) = main.child_axes
    assert cost.get_gid() == "decision-inset"
    assert cost.get_legend() is None
    assert cost.get_xlabel() == "Latency (ms)"
    assert cost.get_ylabel() == "E spikes"
    assert [tick.get_text() for tick in cost.get_yticklabels()] == ["1k", "2k"]
    assert all(
        not cost.yaxis.label.get_window_extent(renderer).overlaps(
            note.get_window_extent(renderer)
        )
        for note in main.texts
    )
    (gains,) = collected["F15"].child_axes
    styles = [
        (present.theme.INK_BLACK, "o"),
        (present.theme.GREY_MID, "^"),
        (present.theme.GREY_LIGHT, "s"),
    ]
    for line, (colour, marker) in zip(collected["F15"].lines, styles, strict=True):
        assert line.get_color() == colour
        assert line.get_marker() == marker
    assert [line.get_color() for line in gains.lines] == [
        present.theme.INK_BLACK,
        present.theme.GREY_MID,
    ]
    assert gains.get_ylabel() == ""
    assert not gains.get_xticks().size and not gains.get_yticks().size
    assert not any(spine.get_visible() for spine in gains.spines.values())
    assert [text.get_text() for text in gains.texts] == ["I→E", "E→I", "256×", "1×"]
    assert gains.get_xscale() == gains.get_yscale() == "log"
    from matplotlib.text import Text

    for inset in (cost, gains):
        labels = [*inset.texts, *inset.get_xticklabels(), *inset.get_yticklabels()]
        boxes = [Text.get_window_extent(text, renderer) for text in labels]
        assert all(
            not box.overlaps(other)
            for i, box in enumerate(boxes)
            for other in boxes[:i]
        )
    assert main.get_legend() is None
    assert [t.get_text() for t in main.figure.legends[0].get_texts()] == [
        "Loop off",
        "Loop on",
        "Artificial I",
    ]
    rows = data["decision_budget"]["numbers"]["conditions"]
    assert [t.get_text() for t in main.texts] == [
        f"{r['latency_ms']:g} ms" for r in rows
    ]
    assert [t.get_text() for t in cost.texts] == ["Loop off", "Loop on", "Artificial I"]
    assert len(main.collections) == len(cost.collections) == 3
    assert not cost.lines
    for point, row in zip(cost.collections, rows, strict=True):
        np.testing.assert_array_equal(
            point.get_offsets(), [[row["latency_ms"], row["e_spikes_at_threshold"]]]
        )
    np.testing.assert_array_equal(
        collected["F8"].lines[0].get_ydata(),
        [
            r["participation_e_pct"]
            for r in data["decay_tradeoff"]["dynamics"]["summaries"]
        ],
    )


def _check_ceiling_outcomes(ceiling, data):
    assert not ceiling.axison
    accuracy, rate = ceiling.child_axes
    assert accuracy.get_ylabel() == "Test accuracy (%)"
    assert rate.get_ylabel() == "Mean E rate (Hz)"
    assert accuracy.get_shared_x_axes().joined(accuracy, rate)
    assert accuracy.get_position().y0 > rate.get_position().y1
    assert not accuracy.get_xticklabels()
    assert [tick.get_text() for tick in rate.get_xticklabels()] == [
        "1",
        "2.5",
        "5",
        "10",
        "25",
        "None",
    ]
    for outcome in (accuracy, rate):
        assert outcome.yaxis.get_label_position() == "left"
        assert len(outcome.lines) == 3
        assert all(line.get_linestyle() == "-" for line in outcome.lines)
    cases = data["figure03"]["artificial"]["frontier"]
    ordered = sorted(
        (row for row in cases if row["target_hz"] is not None),
        key=lambda row: row["target_hz"],
    )
    ordered += [row for row in cases if row["target_hz"] is None]
    for index, kind in enumerate(("coba", "ping", "artificial")):
        points = [
            row["test"] if kind == "artificial" else row["controls"][kind]
            for row in ordered
        ]
        np.testing.assert_array_equal(
            accuracy.lines[index].get_ydata(),
            [point["accuracy_pct"] for point in points],
        )
        np.testing.assert_array_equal(
            rate.lines[index].get_ydata(),
            [point["e_rate_hz"] for point in points],
        )


def _check_grid_layout(fig, panels, ids, start, count, number, renderer, pt):
    tags = [t for t in fig.texts if t.get_gid() == "panel-id"]
    headings = [t for t in fig.texts if t.get_gid() == "panel-heading"]
    descriptions = [t for t in fig.texts if t.get_gid() == "panel-description"]
    assert [tag.get_text() for tag in tags] == [chr(ord("A") + i) for i in range(count)]
    (figure_number,) = [t for t in fig.texts if t.get_gid() == "figure-number"]
    assert figure_number.get_text() == f"Figure {number}"
    number_box = figure_number.get_window_extent(renderer)
    assert fig.bbox.contains(number_box.x0, number_box.y0)
    assert fig.bbox.contains(number_box.x1, number_box.y1)
    assert all(not number_box.overlaps(t.get_window_extent(renderer)) for t in tags)
    assert not headings
    assert not descriptions
    from experiments import theme

    for index, tag in enumerate(tags):
        name = f"F{ids[start + index]}"
        axis = panels[name]
        assert tag.get_fontsize() == 11 and tag.get_weight() == "bold"
        assert tag.get_family() == ["IBM Plex Sans"]
        assert tag.get_color() == theme.INK_BLACK
        cell = axis.get_subplotspec().get_topmost_subplotspec()
        bounds = (
            axis.get_position() if number == 5 else cell.get_position(fig)
        ).transformed(fig.transFigure)
        if number == 5 and index == 1:
            bounds.y1 = max(bounds.y1, axis.child_axes[0].get_tightbbox(renderer).y1)
        label_box = tag.get_window_extent(renderer)
        assert label_box.x0 == pytest.approx(bounds.x0)
        assert (label_box.y0 - bounds.y1) / pt == pytest.approx(8)
        assert fig.bbox.contains(label_box.x0, label_box.y0)
        assert fig.bbox.contains(label_box.x1, label_box.y1)
        legend = axis.get_legend()
        if legend is not None:
            assert not label_box.overlaps(legend.get_window_extent(renderer))
        # Ratios measured on the final export before panel descriptions.
        expected = (2.150, 1.995, 2.053, 1.988, 1.994)[number - 1]
        if number == 2 and name == "F5":
            expected = 2 * expected + 96 / 103
        elif name in ("F1", "F2", "F3"):
            expected = 3.215
        elif name in ("F8", "F12", "F14", "F15", "F19", "F21"):
            expected /= 0.78
        elif name == "F18":
            expected /= 0.78 * 0.435
        if number == 5:
            expected = fig.get_figwidth() * 72 * 0.84 * 0.60 / 195 if index == 0 else 1
        if number == 3:
            widths = (0.45, 0.45, 0.24, 0.20, 0.36)
            expected = fig.get_figwidth() * 72 * 0.84 * widths[index] / 125
            if name == "F15":
                expected /= 0.78
        assert axis.bbox.width / axis.bbox.height == pytest.approx(expected, abs=0.003)
        if cell.rowspan.start:
            above = [
                candidate
                for candidate in panels.values()
                if candidate.get_subplotspec().get_topmost_subplotspec().rowspan.start
                == cell.rowspan.start - 1
                and candidate.get_subplotspec().get_topmost_subplotspec().colspan.start
                == cell.colspan.start
            ]
            if above:
                gap = (
                    above[0].get_tightbbox(renderer).y0
                    - tag.get_window_extent(renderer).y1
                )
                assert gap / pt >= 18
        if axis.get_legend() is not None:
            assert all(t.get_fontsize() == 7.5 for t in axis.get_legend().get_texts())
    for i in range(count):
        _check_panel_cell_geometry(panels[f"F{ids[start + i]}"], number, i)


def _check_neutral_axes(fig):
    from experiments import theme
    from matplotlib.axes import Axes
    from matplotlib.colors import to_rgba

    for axis in fig.findobj(Axes):
        for spine in axis.spines.values():
            assert spine.get_linestyle() == "-"
            assert spine.get_edgecolor() == to_rgba(theme.INK_BLACK)
        assert axis.xaxis.label.get_family() == ["IBM Plex Sans"]
        assert axis.yaxis.label.get_family() == ["IBM Plex Sans"]
        assert to_rgba(axis.xaxis.label.get_color()) == to_rgba(theme.INK_BLACK)
        assert to_rgba(axis.yaxis.label.get_color()) == to_rgba(theme.INK_BLACK)
        for tick in axis.get_xticklabels() + axis.get_yticklabels():
            assert to_rgba(tick.get_color()) == to_rgba(theme.INK_BLACK)


def _check_stream_visual_hierarchy(evidence, raster, data, fig):
    from experiments import theme

    styles = {
        "stream-count-true": (theme.DEEP_RED, 1.2),
        "stream-count-other": ("#888888", 0.65),
    }
    for trace in evidence.lines:
        if trace.get_gid() in styles:
            colour, width = styles[trace.get_gid()]
            assert trace.get_color() == colour
            assert trace.get_linewidth() == width
    for points in raster.collections:
        np.testing.assert_array_equal(points.get_sizes(), [0.55])
    thumbnails = [
        axis.images[0]
        for axis in fig.axes
        if axis.get_gid() == "stream-detail" and axis.images
    ]
    rates = np.asarray(
        [condition[1] for condition in data["figure10"]["stream"]["conditions"]]
    )
    widths = [image.axes.bbox.width for image in thumbnails]
    heights = [image.axes.bbox.height for image in thumbnails]
    np.testing.assert_allclose(widths, widths[0])
    np.testing.assert_allclose(heights, widths)
    stream = data["figure10"]["stream"]
    boundaries = np.asarray(stream["boundaries"]) * stream["dt_ms"]
    centres = [
        raster.transData.transform(((start + stop) / 2, 0))[0]
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    np.testing.assert_allclose(
        [image.axes.bbox.x0 + image.axes.bbox.width / 2 for image in thumbnails],
        centres,
    )
    alphas = np.asarray([image.get_alpha() for image in thumbnails])
    assert np.all(np.diff(alphas[np.argsort(rates)]) >= 0)
    assert alphas.min() < alphas.max()


def _check_stream_panel_centering(fig, panels, renderer, pt):
    from matplotlib.transforms import Bbox

    heading = next(text for text in fig.texts if text.get_gid() == "figure-number")
    top = heading.get_window_extent(renderer).y0 - 12 * pt
    bottom = 18 * pt
    tags = [text for text in fig.texts if text.get_gid() == "panel-id"]
    stream_axes = [
        axis for axis in fig.axes if axis.get_gid() in ("F22", "stream-detail")
    ]
    boxes_a = [axis.get_tightbbox(renderer) for axis in stream_axes]
    boxes_a += [
        tags[0].get_window_extent(renderer),
        fig.legends[0].get_window_extent(renderer),
    ]
    boxes_b = [
        panels["F23"].get_tightbbox(renderer),
        tags[1].get_window_extent(renderer),
    ]
    for boxes in (boxes_a, boxes_b):
        bounds = Bbox.union([box for box in boxes if box is not None])
        assert (top - bounds.y1) == pytest.approx(bounds.y0 - bottom, abs=1)


def _check_panel_cell_geometry(axis, number, i):
    cell = axis.get_subplotspec().get_topmost_subplotspec()
    if number == 5:
        assert cell.rowspan.start == 0
        assert (cell.colspan.start, len(cell.colspan)) == ((0, 600), (740, 260))[i]
        return
    if number == 3:
        row, left, width = (
            (0, 0, 450),
            (0, 550, 450),
            (1, 0, 216),
            (1, 380, 180),
            (1, 676, 324),
        )[i]
        assert (cell.rowspan.start, cell.colspan.start, len(cell.colspan)) == (
            row,
            left,
            width,
        )
    else:
        position = (0, 2, 3)[i] if number == 2 else i
        assert (cell.rowspan.start, cell.colspan.start) == divmod(position, 2)
        assert len(cell.colspan) == (2 if number == 2 and i == 0 else 1)
    assert len(cell.rowspan) == 1
