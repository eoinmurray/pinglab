"""Exp180-style 2×2 causal entrainment summary; retained recordings, no simulation."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp181 import recipe
from pingstore.library import source_run, stage_run


def case(rows, seed, coupling, kind="live", shift=0.0):
    matches = [
        r
        for r in rows
        if r["seed"] == seed
        and r["coupling_us"] == coupling
        and r["kind"] == kind
        and r["shift_ms"] == shift
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one retained case: {seed}/{coupling}/{kind}/{shift}"
        )
    return matches[0]


def rhythm_panel(axes, rows, traces, cfg, selected, seed, window):
    """Use identical absolute rate axes for disconnected and connected examples."""
    lo, hi = [round(v / cfg["dt_ms"]) for v in window]
    time = np.arange(lo, hi) * cfg["dt_ms"]
    maximum = 0.0
    for ax, coupling, route in zip(
        axes,
        (0.0, selected),
        ("A   ×   B", "A → B"),
        strict=True,
    ):
        row = case(rows, seed, coupling)
        for population, color in (("A", theme.INK_BLACK), ("B", theme.DEEP_RED)):
            rate = traces[row["name"] + "__" + population + "__rate"][lo:hi]
            maximum = max(maximum, float(rate.max()))
            ax.plot(time, rate, color=color, lw=1.1, label=population)
        ax.text(
            0.98, 0.96, route, transform=ax.transAxes, ha="right", va="top", fontsize=10
        )
        ax.set(xlim=window, ylabel="I rate (Hz)")
        ax.set_yticks([0, 200, 400])
    for ax in axes:
        ax.set_ylim(0, maximum * 1.28)
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.87),
        ncol=2,
        fontsize=9,
        frameon=False,
    )
    for ax in axes:
        ax.set_xlabel("Time (ms)")


def shift_panel(ax, rows, traces, cfg, selected, seed):
    """Circular phase displacements expressed as equivalent timing shifts in ms."""
    base = case(rows, seed, selected, kind="replay")
    phase0 = traces[base["name"] + "__B__phase_cycles"]
    frequency = base["after"]["a_frequency_hz"]
    time = np.arange(len(phase0)) * cfg["dt_ms"] - cfg["intervention_ms"]
    window = [-100.0, cfg["response_window_ms"][1] - cfg["intervention_ms"]]
    displayed = (time >= window[0]) & (time <= window[1])
    for shift, color, label in (
        (-5.0, theme.INK_BLACK, "A advanced 5 ms"),
        (5.0, theme.DEEP_RED, "A delayed 5 ms"),
    ):
        row = case(rows, seed, selected, kind="replay", shift=shift)
        phase = traces[row["name"] + "__B__phase_cycles"] - phase0
        circular = np.angle(np.exp(2j * np.pi * phase)) / (2 * np.pi)
        displacement = -1000 * circular / frequency
        # Sample at actual B peaks: interpolation between a pre-onset peak and a
        # shifted post-onset peak must not visually anticipate the intervention.
        peaks = np.rint(traces[row["name"] + "__B__peaks_ms"] / cfg["dt_ms"]).astype(
            int
        )
        valid = displayed[peaks] & np.isfinite(displacement[peaks])
        ax.step(
            time[peaks[valid]],
            displacement[peaks[valid]],
            where="post",
            color=color,
            lw=1.1,
            label=label,
        )
        ax.axhline(shift, color=color, alpha=0.3, ls=":", lw=0.8)
    # Plot the measured disconnected counterfactual, rather than a synthetic zero.
    off_base = case(rows, seed, 0.0, kind="replay")
    off_phase0 = traces[off_base["name"] + "__B__phase_cycles"]
    off_frequency = off_base["after"]["a_frequency_hz"]
    for index, shift in enumerate((-5.0, 5.0)):
        row = case(rows, seed, 0.0, kind="replay", shift=shift)
        phase = traces[row["name"] + "__B__phase_cycles"] - off_phase0
        displacement = (
            -1000 * np.angle(np.exp(2j * np.pi * phase)) / (2 * np.pi * off_frequency)
        )
        valid = displayed & np.isfinite(displacement)
        ax.plot(
            time[valid],
            displacement[valid],
            color=theme.GREY_MID,
            ls="--",
            lw=1,
            label="Disconnected (both shifts)" if index == 0 else None,
        )
    ax.axvline(0, color=theme.GREY_MID, ls=":", lw=1)
    ax.axvspan(
        cfg["response_window_ms"][0] - cfg["intervention_ms"],
        window[1],
        color=theme.GREY_LIGHT,
        alpha=0.22,
        zorder=-1,
    )
    ax.text(
        0.03, 0.97, "Shift A", transform=ax.transAxes, ha="left", va="top", fontsize=9
    )
    ax.set(
        xlim=window,
        ylim=(-11.5, 11.5),
        yticks=[-10, -5, 0, 5, 10],
        xlabel="Time after shifting A (ms)",
        ylabel="B phase shift (ms)",
    )
    ax.legend(loc="lower right", fontsize=9, frameon=False)


def repeat_panel(ax, responses):
    """Keep exact coordinates; large open rings reveal the intermittent draw."""
    ax.plot([-6, 6], [-6, 6], color=theme.GREY_MID, ls=":", lw=1, zorder=0)
    ax.axhline(0, color=theme.GREY_LIGHT, lw=0.8, zorder=0)
    groups = (
        (lambda r: r["coupling_us"] == 0, theme.INK_BLACK, True, 30, "Disconnected"),
        (
            lambda r: r["coupling_us"] > 0 and r["follows"],
            theme.DEEP_RED,
            True,
            30,
            "Connected: 1:1 locking",
        ),
        (
            lambda r: r["coupling_us"] > 0 and not r["follows"],
            theme.DEEP_RED,
            False,
            95,
            "Connected: extra cycles",
        ),
    )
    for predicate, color, filled, size, label in groups:
        values = [r for r in responses if r["valid"] and predicate(r)]
        if values:
            ax.scatter(
                [r["shift_ms"] for r in values],
                [r["b_response_ms"] for r in values],
                facecolors=color if filled else "none",
                edgecolors=color,
                linewidths=1.3,
                s=size,
                label=label,
                zorder=3 if filled else 4,
            )
    ax.set(
        xlim=(-6.7, 6.7),
        ylim=(-6.7, 6.7),
        xticks=[-5, 0, 5],
        yticks=[-5, 0, 5],
        xlabel="Imposed A shift (ms)",
        ylabel="Measured B phase shift (ms)",
    )
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)


def grid_headings(fig, axes):
    """Match exp180's row-major 2×2 furniture without importing another experiment."""
    from matplotlib.ticker import AutoLocator, MaxNLocator

    titles = (
        "Disconnected rhythms",
        "Coupled rhythms",
        "Shift A; B follows",
        "Across input draws",
    )
    descriptions = (
        "A→B removed; independent inputs",
        "Native A→B; consistent peak timing",
        "Advance or delay A by 5 ms",
        "3 input draws; one fixed circuit",
    )
    for ax, letter, title, description in zip(
        axes, "ABCD", titles, descriptions, strict=True
    ):
        ax.set_aspect("auto")
        ax.xaxis.labelpad = ax.yaxis.labelpad = 5
        ax.tick_params(axis="both", which="major", direction="out", pad=3)
        for coordinate in (ax.xaxis, ax.yaxis):
            if isinstance(coordinate.get_major_locator(), AutoLocator):
                coordinate.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        for location in ("left", "center", "right"):
            ax.set_title("", loc=location)
        cell = ax.get_subplotspec().get_position(fig)
        ax.set_title(
            f"{letter}  {title}",
            loc="left",
            y=1.04,
            pad=0,
            ha="left",
            va="bottom",
            fontsize=theme.SIZE_TITLE,
            fontweight=theme.PANEL_TITLE_WEIGHT,
        )
        ax._left_title.set_gid("panel-title")
        ax._left_title.set_transform(fig.transFigure)
        ax._left_title.set_position((cell.x0, cell.y1 + 0.039))
        fig.text(
            cell.x0,
            cell.y1 + 0.014,
            description,
            ha="left",
            va="bottom",
            fontsize=theme.SIZE_ANNOTATION,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.set_frame_on(False)
            legend.borderaxespad = 0.4
    axes[2].set_ylabel("B shift (ms)")
    axes[3].set_ylabel("B shift (ms)")
    axes[3].set_xlabel("A shift (ms)")
    handles, _ = axes[2].get_legend_handles_labels()
    axes[2].legend(
        handles,
        ["Advance", "Delay", "Off"],
        loc="upper center",
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=0.7,
    )


def balance_margins(fig):
    """Fit rendered content inside exp180's equal 16-pt physical margins."""
    margin_x = 16 / (72 * fig.get_figwidth())
    margin_y = 16 / (72 * fig.get_figheight())
    for _ in range(4):
        fig.canvas.draw()
        bounds = fig.get_tightbbox(fig.canvas.get_renderer()).transformed(
            fig.dpi_scale_trans
        )
        bounds = bounds.transformed(fig.transFigure.inverted())
        sx, sy = (1 - 2 * margin_x) / bounds.width, (1 - 2 * margin_y) / bounds.height
        dx, dy = margin_x - sx * bounds.x0, margin_y - sy * bounds.y0
        positions = [(axis, axis.get_position().frozen()) for axis in fig.axes]
        headings = [
            (axis._left_title, axis._left_title.get_position()) for axis in fig.axes
        ]
        notes = [(note, note.get_position()) for note in fig.texts]
        for axis, box in positions:
            axis.set_position(
                (dx + sx * box.x0, dy + sy * box.y0, sx * box.width, sy * box.height)
            )
        for note, (x, y) in headings + notes:
            note.set_position((dx + sx * x, dy + sy * y))


def present(identity):
    start = perf_counter()
    source = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    cfg = json.loads(source.file("configuration.json").read_text())
    metrics = json.loads(source.file("metrics.json").read_text())
    summary = metrics["summary"]
    selected = summary["selected_coupling_us"]
    if not summary["supporting_input_seeds"]:
        raise ValueError(
            "The intuitive summary requires a documented clean capture example"
        )
    seed = summary["supporting_input_seeds"][0]
    window_start = sum(cfg["baseline_window_ms"]) / 2
    window = [window_start, min(window_start + 200, cfg["baseline_window_ms"][1])]
    theme.set_paper_mode(True)
    theme.apply()
    fig = plt.figure(figsize=(theme.FIGURE_WIDTH_IN, theme.SLIDE_HEIGHT_IN))
    grid = fig.add_gridspec(
        2, 2, left=0.10, right=0.93, bottom=0.085, top=0.88, wspace=0.65, hspace=0.78
    )
    axes = [fig.add_subplot(grid[i // 2, i % 2]) for i in range(4)]
    with np.load(source.file("traces.npz")) as traces:
        rhythm_panel(axes[:2], metrics["cases"], traces, cfg, selected, seed, window)
        shift_panel(axes[2], metrics["cases"], traces, cfg, selected, seed)
    repeat_panel(axes[3], metrics["responses"])
    grid_headings(fig, axes)
    presentation = dict(
        layout="2×2, row-major, exp180 canvas and grid geometry",
        example_seed=seed,
        rate_window_ms=window,
        normalization="None: both rate plots use Hz/neuron and identical axes",
        timing_units="Circular phase converted to ms using recorded A frequency",
        source_analysis=identity,
        simulation_executed=False,
    )
    with stage_run(
        REPO,
        recipe.SLUG,
        "present",
        inputs={"analysis": source},
        configuration=dict(configuration=cfg, presentation=presentation),
    ) as run:
        (run.export / "present.py").write_bytes(Path(__file__).read_bytes())
        (run.export / "theme.py").write_bytes(Path(theme.__file__).read_bytes())
        theme.standardize_figure(fig)
        balance_margins(fig)
        with plt.rc_context({"savefig.bbox": None, "svg.fonttype": "none"}):
            for extension in ("png", "pdf", "svg"):
                fig.savefig(
                    run.export / ("causal-entrainment." + extension),
                    dpi=300,
                    bbox_inches=None,
                    facecolor="white",
                )
        (run.export / "numbers.json").write_text(
            json.dumps(
                dict(
                    summary=summary,
                    configuration=cfg,
                    responses=metrics["responses"],
                    example_seed=seed,
                    rate_window_ms=window,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        (run.export / "presentation.json").write_text(
            json.dumps(presentation, indent=2) + "\n"
        )
        (run.export / "timing.json").write_text(
            json.dumps(dict(seconds=perf_counter() - start))
        )
    plt.close(fig)
    print(run.run_id, flush=True)
    return run.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    present(parser.parse_args().source)
