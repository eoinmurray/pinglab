"""Render the retained compound figure from analysis only; never launch upstream work.

Invoke this stage explicitly from the repository root. Scientific outputs
and input provenance belong to its independently completed Pingstore run.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]

import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp042.code import recipe
from experiments.exp042.code.custom import inputs
from experiments.exp042.code.custom.network_artifacts import copy_circuits
from pingstore.library import PingstoreError, load_json, write_json_atomic
from snnlab import viz

DEFAULT_FORMATS = ("svg", "pdf")


def schematic_diagrams():
    """Lay out the documented model; these are illustrations, not execution evidence."""
    specifications = [
        {
            "name": "ping",
            "title": "PING classifier",
            "nodes": [
                ("X", "Poisson spikes", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("I", "Inhibitory neurons", "population", (0, 300)),
                ("R", "Class readout", "population", (360, 0)),
            ],
            "edges": [
                ("X", "E", "excitatory"),
                ("E", "I", "excitatory"),
                ("I", "E", "inhibitory"),
                ("E", "R", "signal"),
            ],
        },
        {
            "name": "replay",
            "title": "Externally replayed inhibition",
            "nodes": [
                ("X", "Pixel spike events", "input", (-360, 0)),
                ("E", "Excitatory neurons", "population", (0, 0)),
                ("J", "Recorded I spikes", "input", (0, 300)),
                ("R", "Class readout", "population", (360, 0)),
            ],
            "edges": [
                ("X", "E", "excitatory"),
                ("J", "E", "inhibitory"),
                ("E", "R", "signal"),
            ],
        },
    ]
    diagrams = {}
    ports = dict(
        top_left=(0.25, 0),
        top_right=(0.75, 0),
        bottom_left=(0.25, 1),
        bottom_right=(0.75, 1),
    )
    for spec in specifications:
        visual = viz.Diagram(
            name="exp042_" + spec["name"],
            title=spec["title"],
            nodes=tuple(
                viz.DiagramNode(identifier, identifier, detail, "", kind=kind)
                for identifier, detail, kind, _ in spec["nodes"]
            ),
            edges=tuple(
                viz.DiagramEdge(
                    source,
                    target,
                    id=source + "_to_" + target,
                    role="signal" if role == "average" else role,
                )
                for source, target, role in spec["edges"]
            ),
            metadata=dict(
                view="illustrative documented model; no historical bundle reconstructed"
            ),
        )
        positions = {
            identifier: position for identifier, _, _, position in spec["nodes"]
        }
        routes = {}
        for source, target, role in spec["edges"]:
            label = (
                r"$\langle V-E_L\rangle_t$"
                if role == "average"
                else rf"$W_{{{target},{source}}}$"
            )
            if (source, target) == ("E", "I"):
                route = dict(source_port="bottom_left", target_port="top_left")
            elif (source, target) == ("I", "E"):
                route = dict(source_port="top_right", target_port="bottom_right")
            elif source == "J":
                route = dict(source_port="top", target_port="bottom")
            elif positions[source][0] == positions[target][0]:
                route = dict(source_port="bottom", target_port="top")
            elif positions[source][0] > positions[target][0]:
                route = dict(source_port="left", target_port="right")
            else:
                route = dict(source_port="right", target_port="left")
            routes[source + "_to_" + target] = viz.EdgeLayout(
                label=viz.DiagramLabel(label), **route
            )
        layout = viz.DiagramLayout(
            nodes={
                identifier: viz.NodeLayout(
                    position=position,
                    label=f"${identifier}$",
                    min_size=(240, 160),
                    ports=ports,
                )
                for identifier, position in positions.items()
            },
            edges=routes,
            defaults=viz.LayoutDefaults(
                node=viz.NodeLayout(content_align="center", padding=16), gap=30
            ),
        )
        with matplotlib.rc_context({"savefig.bbox": None}):
            diagrams[spec["name"]] = viz.resolve_diagram(
                visual, layout=layout, theme=viz.DiagramTheme(secondary_size=13)
            )
    return diagrams


def draw_schematics():
    """Regenerate report-local SVG illustrations without executing scientific stages."""
    destination = Path(__file__).parent.parent / "report" / "images"
    destination.mkdir(exist_ok=True)
    with matplotlib.rc_context({"savefig.bbox": None}):
        for name, diagram in schematic_diagrams().items():
            viz.render_diagram(diagram, destination / (name + "-network.svg"))


def save_figure(fig, stem, formats=DEFAULT_FORMATS) -> list[Path]:
    """Write *fig* to <stem>.<ext> for each ext in *formats*.

    *stem* is a path without an extension (a trailing .png/.pdf/.svg is
    stripped, so existing call sites that pass "foo.png" keep working).
    Format is inferred from the extension; rcParams (dpi, bbox, fonttype)
    come from the active theme profile.
    """
    stem = Path(stem)
    if stem.suffix:
        stem = stem.with_suffix("")
    out: list[Path] = []
    for ext in formats:
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p)
        out.append(p)
    return out


def present(identity, *, run_id=None):

    analysis = inputs.source(REPO, identity, "analyse")
    if set(analysis.details["inputs"]) != {"compute", "bank"}:
        raise PingstoreError("exp042 analysis must pin compute and bank")
    ref = analysis.details["inputs"]["compute"]
    compute = inputs.source(REPO, ref["run_id"], "compute", reference=ref)
    cfg = inputs.configuration(compute)
    data = load_json(analysis.export / "results.json")
    if (
        compute.details["inputs"]["bank"] != analysis.details["inputs"]["bank"]
        or data.get("schema") != "exp042.analysis/v4"
        or data.get("recipe") != cfg
        or data.get("measurement") != analysis.details["execution"]["configuration"]
    ):
        raise PingstoreError("inconsistent exp042 analysis lineage or payload")
    samples = {}
    with np.load(analysis.export / "rasters.npz", allow_pickle=False) as arrays:
        for name in ("cycle", "cell"):
            samples[name] = {
                **data["rasters"][name],
                "e": arrays[name + "__e"],
                "i": arrays[name + "__i"],
            }
    with inputs.execution(
        REPO,
        "present",
        sources={"analysis": analysis},
        run_id=run_id,
        configuration={"schema": "exp042.presentation/v5", "paper_mode": True},
    ) as run:
        theme.set_paper_mode(True)
        cyc, cell = (
            data["aggregate"]["jitter_sweep"],
            data["aggregate"]["cell_jitter_sweep"],
        )
        fig_rhythm_compound(
            cyc, cell, samples["cycle"], samples["cell"], run.export / "rhythm_compound"
        )
        write_json_atomic(
            run.export / "numbers.json",
            {**data, "run_id": run.run_id, "circuit_files": copy_circuits(run)},
        )
        run.details["presentation_lineage"] = {
            "analysis": analysis.reference,
            "operation": "render saved summaries and illustrative spikes",
        }
        if not all((run.export / filename).is_file() for filename in recipe.FIGURES):
            raise PingstoreError("incomplete exp042 presentation")
    return run.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="completed exp042 analyse ID")
    parser.add_argument("--run-id", help="unused v4 reservation")
    args = parser.parse_args()
    try:
        present(args.source, run_id=args.run_id)
    except (PingstoreError, OSError, ValueError) as exc:
        parser.exit(1, f"exp042 present: {exc}\n")


def _despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _compound_raster_panel(ax, s: dict, title: str) -> None:
    """One raster panel — E (black) below, I (red) above."""
    n_e, n_i, gap = s["e"].shape[1], s["i"].shape[1], 6
    T = s["e"].shape[0]
    t_axis = np.arange(T) * s["dt"]
    e_t, e_n = np.where(s["e"])
    i_t, i_n = np.where(s["i"])
    ax.scatter(t_axis[e_t], e_n, s=1.5, c=theme.INK_BLACK, marker="|", linewidths=0.4)
    ax.scatter(
        t_axis[i_t],
        i_n + n_e + gap,
        s=1.5,
        c=theme.DEEP_RED,
        marker="|",
        linewidths=0.4,
    )
    ax.set_ylim(-2, n_e + n_i + gap + 2)
    ax.set_yticks([n_e / 2, n_e + gap + n_i / 2])
    ax.set_yticklabels(["E", "I"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, s["t_ms"])
    ax.set_title(title, fontsize=theme.SIZE_LABEL)
    _despine(ax)


def _compound_sweep_panel(
    ax,
    rows: list[dict],
    *,
    xlabel: str,
    title: str,
    xlim: tuple[float, float],
    legend_loc: str,
) -> None:
    """One sweep panel — E (black), I (red), accuracy (grey, twin axis) vs σ."""
    sig = [r["sigma_ms"] for r in rows]
    e_means = [r["e_rate_hz"]["mean"] for r in rows]
    i_means = [r["i_rate_hz"]["mean"] for r in rows]
    a_means = [r["acc"]["mean"] for r in rows]

    ax.plot(
        sig, e_means, marker="o", ms=3, lw=1.4, color=theme.INK_BLACK, label="E rate"
    )
    # Realised mean I-spike rate is shown on the same Hz axis. Count-preserving
    # replay keeps this rate fixed; it does not measure inhibitory conductance.
    ax.plot(
        sig,
        i_means,
        marker="s",
        ms=3,
        lw=1.4,
        color=theme.DEEP_RED,
        ls="-",
        label="realised I",
    )
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=theme.SIZE_LABEL)
    ax.set_ylabel("firing rate (Hz)", color=theme.INK_BLACK, fontsize=theme.SIZE_LABEL)
    ax.tick_params(axis="y", labelcolor=theme.INK_BLACK)
    ax.set_title(title, fontsize=theme.SIZE_LABEL)

    ax_acc = ax.twinx()
    ax_acc.plot(
        sig, a_means, marker="s", ms=3, lw=1.4, color=theme.GREY_MID, label="accuracy"
    )
    ax_acc.set_ylabel("accuracy (%)", color=theme.GREY_MID, fontsize=theme.SIZE_LABEL)
    ax_acc.tick_params(axis="y", labelcolor=theme.GREY_MID)
    ax_acc.set_ylim(0, 100)
    ax.spines["top"].set_visible(False)
    ax_acc.spines["top"].set_visible(False)

    # Self-identify all three traces; combine both axes' handles into one legend.
    h_rate, l_rate = ax.get_legend_handles_labels()
    h_acc, l_acc = ax_acc.get_legend_handles_labels()
    ax.legend(
        h_rate + h_acc,
        l_rate + l_acc,
        loc=legend_loc,
        frameon=False,
        fontsize=theme.SIZE_ANNOTATION,
    )


def fig_rhythm_compound(
    cyc_rows: list[dict],
    cell_rows: list[dict],
    raster_cyc: dict,
    raster_cell: dict,
    out_path: Path,
) -> None:
    """2×2 compound comparing independent-spike and fixed-window jitter.

    Top row: illustrative single-trial rasters. Bottom row: full sweep means.
    The figure reports realised spike rates without claiming measured synchrony
    or matched postsynaptic conductance.
    """
    theme.apply()
    prev_bbox = plt.rcParams["savefig.bbox"]
    plt.rcParams["savefig.bbox"] = "standard"
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 4.5))
    shared_sweep_xlim = (0.0, 14.0)

    _compound_raster_panel(
        axes[0, 0],
        raster_cell,
        "Independent-spike jitter",
    )
    _compound_raster_panel(
        axes[0, 1],
        raster_cyc,
        "Fixed-window group jitter",
    )
    _compound_sweep_panel(
        axes[1, 0],
        cell_rows,
        xlabel="jitter σ (ms)",
        title="Independent-spike jitter",
        xlim=shared_sweep_xlim,
        legend_loc="center right",
    )
    _compound_sweep_panel(
        axes[1, 1],
        cyc_rows,
        xlabel="jitter σ (ms)",
        title="Fixed-window group jitter",
        xlim=shared_sweep_xlim,
        legend_loc="center left",
    )
    handles, labels = axes[1, 0].get_legend_handles_labels()
    legend = axes[1, 0].get_legend()
    handles = legend.legend_handles
    labels = [text.get_text() for text in legend.get_texts()]
    for ax in axes[1]:
        ax.get_legend().remove()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.02, 1.0),
        ncol=3,
        frameon=False,
        fontsize=theme.SIZE_BASE,
    )
    for ax in axes[0]:
        ax.set_xlabel("time (ms)")
    # The caption carries the findings.
    theme.label_panels(axes.flat)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.5, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_path, formats=("svg",))
    plt.close(fig)
    plt.rcParams["savefig.bbox"] = prev_bbox


if __name__ == "__main__":
    if "--draw-schematics" in sys.argv[1:]:
        parser = argparse.ArgumentParser(
            description="Render illustrative model diagrams only."
        )
        parser.add_argument("--draw-schematics", action="store_true", required=True)
        parser.parse_args()
        draw_schematics()
    else:
        main()
