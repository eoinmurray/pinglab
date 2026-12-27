"""Data and report contracts only; these tests never simulate a network."""

import re

import numpy as np
import pytest

from experiments.exp180.code import analyse, compute, recipe
from experiments.recordings import metadata_hashes, read_recording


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
    with pytest.raises(ValueError, match="Unreferenced"):
        analyse.load_coordinates(tmp_path)


def test_coordinate_archive_rejects_infinity(tmp_path):
    with pytest.raises(ValueError, match="numerical arrays"):
        analyse.save_coordinates(tmp_path, {"values": np.array([np.inf])})


def test_deck_contains_only_five_grids():
    root = analyse.REPO
    report = (root / "experiments/exp180/slides/index.html").read_text()
    slides = re.findall(r'<figure class="central-figure".*?</figure>', report, re.S)
    assert report.count('<section class="slide ') == 7
    assert report.count("<figcaption") == 5
    assert all('<figcaption class="visually-hidden">' in slide for slide in slides)
    assert len(slides) == 5
    names = tuple(f"figure_grid_{i}.svg" for i in range(1, 6))
    for slide, name in zip(slides, names, strict=True):
        assert f'src="assets/figures/{name}"' in slide
    expected = {
        f"figure_grid_{i}.{fmt}" for i in range(1, 6) for fmt in ("png", "svg", "pdf")
    }
    assert {
        p.name for p in (root / "experiments/exp180/slides/assets/figures").iterdir()
    } == expected


def test_article_shares_slide_figures_and_evidence():
    experiment = analyse.REPO / "experiments/exp180"
    article = experiment / "article"
    assert not (article / "figures.py").exists()
    html = (article / "index.html").read_text()
    assets = experiment / "slides/assets"
    for source in [assets / "evidence.json", *(assets / "figures").iterdir()]:
        relative = source.relative_to(assets)
        assert (article / "assets" / relative).read_bytes() == source.read_bytes()
    # The manuscript introduces the shared grids in order as results are migrated.
    figures = re.findall(r'<figure\b.*?</figure>', html, re.S)
    assert figures
    for number, figure in enumerate(figures, 1):
        name = f"figures/figure_grid_{number}.svg"
        assert (assets / name).is_file()
        assert f'id="figure-{number}"' in figure
        assert f'src="assets/{name}"' in figure
        assert f'href="assets/{name}"' in figure


def test_only_pinned_source_experiments():
    assert set(recipe.SOURCES) == {"exp022"}
    assert set(recipe.FINGERPRINTS) == {
        i for pins in recipe.SOURCES.values() for i in pins
    }
    assert len(recipe.TASKS) == 15
    seen = set()
    for task in recipe.TASKS.values():
        assert set(task.pins) <= set(recipe.FINGERPRINTS)
        assert all(
            list(recipe.TASKS).index(parent) < list(recipe.TASKS.values()).index(task)
            for parent in task.needs
        )
        assert task.protocol not in seen
        seen.add(task.protocol)


@pytest.mark.parametrize(
    "requested,expected",
    [
        (["frequency"], ["frequency", "participation"]),
        (["baseline"], ["baseline", "artificial", "decision_budget"]),
        (["participation"], ["participation"]),
        (["artificial", "decision_budget"], ["artificial", "decision_budget"]),
    ],
)
def test_selective_execution(requested, expected):
    selected = recipe.affected(requested)
    assert selected == expected
    preview = compute.preview(selected)
    assert set(preview["reuse"]) == set(recipe.TASKS) - set(expected)
    assert preview["estimated_seconds"] == sum(
        recipe.TASKS[n].seconds for n in expected
    )


def test_unknown_task_and_missing_input_fail_closed(tmp_path):
    from experiments.exp180.code.custom.context import resolve, working_set

    with pytest.raises(ValueError):
        recipe.affected(["unknown"])
    with working_set(tmp_path, {}), pytest.raises(ValueError, match="Undeclared"):
        resolve(tmp_path, "exp025-r015-compute")


def test_change_detection():
    analyse.compare({"a": np.array([np.nan, 1])}, {"a": np.array([np.nan, 1])})
    with pytest.raises(AssertionError):
        analyse.compare({"a": np.array([np.nan, 1])}, {"a": np.array([0, 1])})


@pytest.mark.regression
def test_report_science(report_evidence):
    coordinates, numbers = report_evidence
    assert len(numbers["tasks"]) == 15
    artificial = coordinates["classifiers"]["artificial"]
    assert artificial["raster"]["E_spikes"].shape == (2000, 1024)
    assert artificial["raster_selection"]["label"] == 0
    assert (
        artificial["raster_selection"]["original_index"]
        == coordinates["classifiers"]["dynamics"]["matched_input"]["image_index"]
    )
    assert (
        coordinates["classifiers"]["dynamics"]["matched_input"]["anchor_input_sha256"]
        == artificial["raster_selection"]["shared_sensory_sha256"]
    )
    assert len(artificial["frontier"]) == 6
    assert coordinates["streams"]["stream"]["runner_up"] == [2, 2, 4, 8, 6]


def test_numbered_archive_is_rejected_before_rendering():
    from experiments.exp180.slides import figures

    with pytest.raises(ValueError, match="invalid archive name"):
        figures.render("run017")


@pytest.fixture(scope="module")
def report_evidence():
    """Use the report's selected workspace without reimporting its parents."""
    from experiments.exp180.slides import figures
    from libraries.atomic import operation_lock

    manifest = figures.load_json(figures.ROOT / "assets/evidence.json")
    match = re.fullmatch(
        r"exp180/(?:live|archive/([a-z0-9_-]+))/analyse", manifest["analysis_run"]
    )
    assert match
    slot = (
        analyse.REPO
        / "experiments/exp180/data"
        / ("archive/" + match.group(1) if match.group(1) else "live")
    )
    prefix = manifest["analysis_run"].rsplit("/", 1)[0]
    assert manifest["compute_runs"] == {"compute": f"{prefix}/compute"}
    if not slot.is_dir():
        pytest.skip("Pinned local scientific evidence is unavailable")
    with operation_lock(slot.parent):
        assert metadata_hashes(slot) == manifest["fingerprints"]
        analysis = read_recording(slot / "analyse")
        data, sources = figures.read_evidence(analysis.directory, slot / "compute")
        assert sources == manifest["scientific_sources"]
        return data, figures.load_json(analysis.file("numbers.json"))


def test_report_records_verified_sources_and_fingerprints(report_evidence):
    data, numbers = report_evidence
    assert set(numbers["sources"]) == {"exp022"}
    f = data["onset"]
    for tau, median in f["median_hz"].items():
        values = [
            r["f_gamma_hz"] for r in f["frequencies"] if r["tau_gaba_ms"] == float(tau)
        ]
        assert median == np.median(values)


@pytest.mark.regression
def test_grids_keep_panel_ids_and_matches_raster_spectra(
    report_evidence, monkeypatch, tmp_path
):
    from experiments.exp180.slides import figures as present

    data, _ = report_evidence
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
            (12, 14, 15, 16, 17, 24),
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
                "No inhibition",
                "Feedback",
                "Poisson",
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
            dynamics = data["classifiers"]["dynamics"]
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
                    present.DEEP_RED if population == "i" else present.INK_BLACK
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
                values = data["classifiers"]["dynamics"]["spectra"][kind]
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
            frontier, temporal, cost = (collected[k] for k in ("F16", "F17", "F24"))
            assert pool.get_position().y0 > cost.get_position().y1
            for left, right in ((frontier, temporal), (temporal, cost)):
                assert (
                    right.yaxis.label.get_window_extent(renderer).x0
                    - left.get_tightbbox(renderer).x1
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
            assert maps[0].images[0].get_clim() == (0, 30)
            assert maps[1].images[0].get_clim() == (0, 300)
            assert all(ax.get_xlabel() and ax.get_ylabel() for ax in maps)
            assert all(ax.images[0].get_cmap().name == "magma" for ax in maps)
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
            _, _, sweep, _ = present._adapt_exp117_figure2(data["onset"]["theory"])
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
                    ("cell_jitter_sweep", present.INK_BLACK),
                    ("jitter_sweep", present.DEEP_RED),
                )
            ):
                rows = [r for r in data["jitter"][key] if r["sigma_ms"] <= 14]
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
                axis
                for axis in stream_axes
                if axis.get_ylabel() == "Softmax probability"
            )
            raster = next(axis for axis in stream_axes if axis.collections)
            digits = next(
                axis for axis in stream_axes if axis.get_xlabel() == "Time (ms)"
            )
            assert digits.get_ylabel() == "Input digit"
            assert all(line.get_gid() != "stream-gap-border" for line in evidence.lines)
            assert (evidence.bbox.y0 - raster.bbox.y1) / pt == pytest.approx(10)
            assert (raster.bbox.y0 - digits.bbox.y1) / pt == pytest.approx(10)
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
                100 * np.asarray(data["streams"]["summary"]["grid"]),
            )
        seen.append(path.name)

    monkeypatch.setattr(present, "save_figure", inspect)
    present.plot_grids(data, tmp_path)
    assert tuple(seen) == present.FIGURES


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
        outcome = data["training"]["outcomes"][condition]
        bar = overlay.patches[index]
        assert bar.get_height() == outcome["contrast"]["mean"]
        assert bar.get_facecolor() == to_rgba(present.INK_BLACK)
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
        data["perturbations"]["panels"]["drop"]["coba"]["mean"],
    )
    merged = collected["F20"]
    assert len(merged.lines) == 4
    assert [t.get_text() for t in merged.get_legend().get_texts()] == [
        "No inhibition, deletion",
        "Feedback, deletion",
        "No inhibition, insertion",
        "Feedback, insertion",
    ]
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
        row = data["perturbations"]["panels"][key][model]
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
    taus, fractions = present.cycle_fraction_matrix(data["participation"])
    for index, line in enumerate(inset.lines):
        np.testing.assert_array_equal(line.get_xdata(), taus)
        np.testing.assert_allclose(line.get_ydata(), 100 * fractions[:, index])
    main = collected["F17"]
    cost = collected["F24"]
    assert not main.child_axes
    assert cost.get_legend() is None
    assert cost.get_xlabel() == "Mean cumulative E spikes per image"
    assert cost.get_ylabel() == "Test accuracy (%)"
    (gains,) = collected["F15"].child_axes
    styles = [
        (present.INK_BLACK, "o"),
        (present.GREY_MID, "^"),
        (present.GREY_LIGHT, "s"),
    ]
    for line, (colour, marker) in zip(collected["F15"].lines, styles, strict=True):
        assert line.get_color() == colour
        assert line.get_marker() == marker
    assert [line.get_color() for line in gains.lines] == [
        present.INK_BLACK,
        present.GREY_MID,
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
        "No inhibition",
        "Feedback",
        "Poisson",
    ]
    rows = data["decision_budget"]["numbers"]["conditions"]
    assert [t.get_text() for t in main.texts] == [
        f"{r['latency_ms']:g} ms" for r in rows
    ]
    assert [t.get_text() for t in cost.texts] == [
        f"{r['e_spikes_at_threshold']:,.0f}" for r in rows
    ]
    assert len(main.collections) == len(cost.collections) == 3
    curves = data["decision_budget"]["curves"]
    for line, point, row in zip(cost.lines[:3], cost.collections, rows, strict=True):
        kind = row["kind"]
        np.testing.assert_array_equal(line.get_xdata(), curves[kind + "_e_spikes"])
        np.testing.assert_array_equal(
            line.get_ydata(), 100 * curves[kind + "_accuracy"]
        )
        index = np.searchsorted(curves["time_ms"], row["latency_ms"])
        np.testing.assert_allclose(
            point.get_offsets(),
            [[row["e_spikes_at_threshold"], line.get_ydata()[index]]],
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
    cases = data["classifiers"]["artificial"]["frontier"]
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
    from experiments.exp180.slides import figures as theme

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
            expected = fig.get_figwidth() * 72 * 0.84 * 0.68 / 210 if index == 0 else 1
        if number == 3:
            height = 125 if index < 3 else 112.5
            expected = fig.get_figwidth() * 72 * 0.84 * 0.25 / height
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
    from matplotlib.axes import Axes
    from matplotlib.colors import to_rgba

    from experiments.exp180.slides import figures as theme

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
    from experiments.exp180.slides import figures as theme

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
        [condition[1] for condition in data["streams"]["stream"]["conditions"]]
    )
    widths = [image.axes.bbox.width for image in thumbnails]
    heights = [image.axes.bbox.height for image in thumbnails]
    np.testing.assert_allclose(widths, widths[0])
    np.testing.assert_allclose(heights, widths)
    stream = data["streams"]["stream"]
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
        assert (cell.colspan.start, len(cell.colspan)) == ((0, 680), (790, 210))[i]
        return
    if number == 3:
        row, column = divmod(i, 3)
        left, width = column * 375, 250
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


def test_task_transaction_reuse_and_rollback(tmp_path, monkeypatch):
    """Use disposable scientific payloads and atomic directory exchanges."""

    from experiments.exp180.code import dataset
    from experiments.exp180.code.custom.context import component

    root = tmp_path.resolve()
    slot = root / "experiments" / "exp180" / "data" / "live"
    slot.parent.mkdir(parents=True)
    for module in (compute, analyse):
        monkeypatch.setattr(module, "REPO", root)
    monkeypatch.setattr(compute, "SLOT", slot)
    from experiments.exp180.code.custom.selection import Sources

    monkeypatch.setattr(dataset, "sources", lambda mode: Sources({}))
    monkeypatch.setattr(compute, "verify_backup", lambda *args: None)
    calls = []

    def execute(name, parts, records):
        calls.append(name)
        made = []
        for _ in range(2 if name in {"baseline", "loop_strength", "artificial"} else 1):
            with component(
                root, recipe.TASKS[name].protocol, "compute", inputs={}
            ) as run:
                (run.export / "sample").write_text(name)
            made.append(records[run.run_id])
        return made

    monkeypatch.setattr(compute, "execute", execute)
    monkeypatch.setattr(analyse, "measure", lambda *a: ({"a": np.arange(2)}, {}))
    compute.compute(list(recipe.TASKS))

    def manifest():
        return compute.load_json(read_recording(slot / "compute").file("tasks.json"))

    before = manifest()
    calls.clear()
    compute.compute(["frequency"], dry=True)
    assert not calls and manifest() == before
    compute.compute(["frequency"])
    assert calls == ["frequency", "participation"]
    after = manifest()
    assert [n for n in before if before[n] != after[n]] == calls
    assert after["participation"]["needs"]["frequency"] == [
        after["frequency"]["parts"][0]["record"]["id"]
    ]
    fingerprints = metadata_hashes(slot)

    def reject(*args):
        raise ValueError("Failed candidate")

    monkeypatch.setattr(analyse, "measure", reject)
    with pytest.raises(ValueError, match="Failed candidate"):
        compute.compute(["artificial"])
    assert metadata_hashes(slot) == fingerprints
    assert manifest() == after


def test_source_selection_requires_exact_input(tmp_path, monkeypatch):
    from experiments.exp180.code import dataset

    monkeypatch.setattr(dataset, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Missing input"):
        dataset.sources()


def test_no_intermediate_imports():
    import ast
    from pathlib import Path

    root = Path(__file__).parent
    for p in root.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not re.match(
                    r"experiments\.(?:archive\.)?exp(?!180)\d+", node.module or ""
                ), p
            elif isinstance(node, ast.Import):
                assert not any(
                    re.match(r"experiments\.(?:archive\.)?exp(?!180)\d+", alias.name)
                    for alias in node.names
                ), p


def test_adapter_contracts():
    for name in recipe.TASKS:
        module = recipe.adapter(name, "compute")
        assert callable(
            getattr(
                module,
                {
                    "pool_size": "execute",
                    "decision_budget": "execute",
                    "artificial": "compute_matched_input",
                }.get(name, "compute"),
            )
        )
        assert callable(
            getattr(
                recipe.adapter(name, "analyse"),
                {
                    "baseline": "analyse_dynamics",
                    "artificial": "analyse_matched_input",
                }.get(name, "analyse"),
            )
        )


@pytest.mark.regression
def test_live_operational_lineage():
    """Only sources may be opened outside exp180 after the import."""
    from libraries.atomic import load_json, operation_lock

    slot = compute.SLOT
    if not slot.exists():
        pytest.skip("No local recordings")
    with operation_lock(slot.parent):
        stage = read_recording(slot / "compute")
        cfg = stage.details["execution"]["configuration"]
        pins = load_json(stage.file("selection.json"))
        if cfg["schema"] == "exp180.recipe/v21":
            assert pins == recipe.FINGERPRINTS
        else:
            assert cfg["precision"] == "highest"
        assert (
            set(stage.record["depends_on"])
            == set(pins)
            == set(cfg["sources"]["exp022"])
        )
        assert read_recording(slot / "analyse").record["depends_on"] == [stage.run_id]
        entries = load_json(stage.file("tasks.json"))
        assert set(entries) == set(recipe.TASKS)
        for name, task in recipe.TASKS.items():
            entry = entries[name]
            assert entry["origin"] in {"computed", "imported"}
            assert entry["source_hashes"] == {
                p: pins[p] for p in cfg["tasks"][name]["pins"]
            }
            assert entry["needs"] == {
                k: [p["record"]["id"] for p in entries[k]["parts"]] for k in task.needs
            }
            for part in entry["parts"]:
                assert part["files"] > 0
                assert (stage.export / name / part["role"] / "export").is_dir()


def test_distinct_decision_criteria():
    from experiments.exp180.code.custom.decision_budget.analyse import threshold_index

    values = np.array([0.75, 0.8, 0.78, 0.81, 0.8])
    assert np.flatnonzero(values >= 0.8)[0] == 1
    assert threshold_index(values, 0.8) == 3
    assert threshold_index(values[:3], 0.8) is None


def test_bank_free_tasks():
    for name in ("coupling", "mean_field"):
        task = recipe.TASKS[name]
        assert task.pins == task.needs == ()
        assert task.figures == (2,)
        assert recipe.affected([name]) == [name]


def test_historical_mean_field_settings():
    from experiments.exp180.code.custom.mean_field import recipe as model

    old = model.configuration()
    old["schema"] = "exp117.recipe/v3"
    old["numerical_protocol"]["equilibrium_root"] = {"method": "recorded"}
    assert model.validate(old, historical=True) is old
    with pytest.raises(ValueError, match="inconsistent"):
        model.validate(old)


@pytest.mark.regression
@pytest.mark.parametrize("name", ["coupling", "mean_field"])
def test_imported_onset_measurements(name, tmp_path):
    """The two independent adapters must reproduce the archived evidence."""
    from experiments.exp180.code.custom.context import working_set
    from libraries.atomic import load_json

    if not compute.SLOT.exists():
        pytest.skip("No local recordings")
    stage = read_recording(compute.SLOT / "compute")
    entry = load_json(stage.file("tasks.json"))[name]
    if entry["origin"] != "imported":
        pytest.skip("Live task has since been recomputed")
    archive = compute.SLOT.parent / "archive" / entry["archive"]
    original = read_recording(archive / "analyse")
    records = {}
    with working_set(tmp_path, records):
        (source,) = compute.open_parts(stage.export / name, entry, records)
        assert original.record["depends_on"] == [source.run_id]
        assert set(entry["original_selection"]) == {source.run_id, original.run_id}
        measured = records[recipe.adapter(name, "analyse").analyse(source.run_id)]
        if name == "coupling":
            from experiments.exp180.code.custom.coupling import evidence

            analyse.compare(
                evidence.read(original.export), evidence.read(measured.export)
            )
        else:
            assert load_json(original.file("plot_coordinates.json")) == load_json(
                measured.file("plot_coordinates.json")
            )
