"""Plot retained learning curves, without making an independent-test claim."""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "libraries")]

from experiments import theme
from experiments.exp175 import recipe
from pingstore.library import source_run, stage_run, write_json_atomic
from snnlab import lang, sim, viz


def circuit_routes(edges, symbols):
    ports = dict(
        top_left=(0.25, 0),
        top_right=(0.75, 0),
        bottom_left=(0.25, 1),
        bottom_right=(0.75, 1),
        upper_left=(0, 0.3),
        lower_left=(0, 0.7),
        upper_right=(1, 0.3),
        lower_right=(1, 0.7),
    )
    relay_routes = {
        "A_E_to_C_E": dict(
            source_port="lower_right",
            target_port="upper_left",
            waypoints=((300, 20), (300, 340), (650, 340)),
        ),
        "B_E_to_C_E": dict(
            source_port="lower_right",
            target_port="lower_left",
            waypoints=((360, 740), (360, 380), (650, 380)),
        ),
        "A_E_to_C_I": dict(
            source_port="upper_right",
            target_port="upper_left",
            waypoints=((500, -20), (500, 80), (650, 80)),
        ),
        "B_E_to_C_I": dict(
            source_port="upper_right",
            target_port="lower_left",
            waypoints=((440, 700), (440, 120), (650, 120)),
        ),
    }
    routes = {}
    for edge in edges:
        label = rf"$W_{{{symbols[edge.target]},{symbols[edge.source]}}}$"
        route = dict(source_port="right", target_port="left")
        offset = (0, -38)
        position = None
        if edge.id.startswith("sensory_"):
            label = r"$W_{\mathrm{enc}}$"
        elif edge.id == "readout_projection":
            label = r"$W_{\mathrm{dec}}$"
        elif edge.id in relay_routes:
            route = relay_routes[edge.id]
            position = 0.4 if edge.id == "A_E_to_C_I" else 0.8
            offset = (0, 38 if edge.source == "B_E" else -38)
            if edge.id == "B_E_to_C_I":
                offset = (-90, 0)
        elif edge.id.endswith("E_to_I"):
            route = dict(source_port="top_right", target_port="bottom_right")
            offset = (105, 0)
        elif edge.id.endswith("I_to_E"):
            route = dict(source_port="bottom_left", target_port="top_left")
            offset = (-105, 0)
        routes[edge.id] = viz.EdgeLayout(
            **route, label=viz.DiagramLabel(label, position=position, offset=offset)
        )
    return ports, routes


def circuit(bundle, destination):
    """Style the retained native circuit, showing its enabled neural pathways."""
    native = lang.diagram(bundle, view="circuit")
    relay = any(p["id"] == "C_E" for p in bundle.graph["populations"])
    symbols = {f"{s}_{k}": f"{k}_{s}" for s in "ABC" for k in "EI"}
    symbols.update(X_A="X_A", X_B="X_B", readout="R")
    enabled = {p["id"] for p in bundle.graph["projections"] if p.get("enabled", True)}
    nodes = tuple(
        replace(
            n,
            detail=n.detail.splitlines()[0]
            if n.kind == "population"
            else "784 input channels",
            badge="",
        )
        for n in native.nodes
        if n.id in symbols
    )
    edges = tuple(
        e
        for e in native.edges
        if e.id in enabled and e.source in symbols and e.target in symbols
    )
    diagram = replace(
        native,
        title="A/B → C relay" if relay else "Single PING",
        groups=(),
        nodes=nodes,
        edges=edges,
    )
    positions = dict(X_A=(-500, 0), A_E=(0, 0), A_I=(0, -280), readout=(500, 0))
    if relay:
        positions.update(
            X_A=(-500, 0),
            X_B=(-500, 720),
            B_E=(0, 720),
            B_I=(0, 440),
            C_E=(800, 360),
            C_I=(800, 100),
            readout=(1240, 360),
        )
    ports, routes = circuit_routes(edges, symbols)
    layout = viz.DiagramLayout(
        nodes={
            n.id: viz.NodeLayout(
                position=positions[n.id],
                label=f"${symbols[n.id]}$",
                min_size=(200, 120),
                ports=ports,
            )
            for n in nodes
        },
        edges=routes,
        defaults=viz.LayoutDefaults(
            node=viz.NodeLayout(content_align="center", padding=16), gap=30
        ),
    )
    style = viz.DiagramTheme(
        font_name="monospace",
        background=theme.PAPER,
        ink=theme.INK_BLACK,
        muted=theme.MUTED,
        line=theme.RULE,
        neutral=theme.PAPER,
        signal=theme.INK_BLACK,
        inhibitory=theme.DEEP_RED,
        input_fill=theme.PAPER,
        input_border=theme.INK_BLACK,
        population_fill=theme.PAPER,
        population_border=theme.INK_BLACK,
        output=theme.PAPER,
        output_border=theme.INK_BLACK,
        title_size=20,
        label_size=18,
        secondary_size=13,
    )
    resolved = viz.resolve_diagram(diagram, layout=layout, theme=style)
    for path in (destination, destination.with_suffix(".png")):
        viz.render_diagram(resolved, path)


def attention_score(output, target, distractor):
    """Normalised cosine preference; zero for blank output, NaN if undefined."""
    output, target, distractor = (
        np.asarray(image, dtype=float).reshape(-1)
        for image in (output, target, distractor)
    )
    if not all(np.isfinite(image).all() for image in (output, target, distractor)):
        raise ValueError("Attention score requires finite pixel values")
    norms = [np.linalg.norm(image) for image in (output, target, distractor)]
    if norms[1] == 0 or norms[2] == 0:
        return float("nan")
    target, distractor = target / norms[1], distractor / norms[2]
    denominator = 1 - np.clip(np.dot(target, distractor), -1, 1)
    if denominator <= 1e-12:
        return float("nan")
    if norms[0] == 0:
        return 0.0
    return float(
        np.clip(np.dot(output / norms[0], target - distractor) / denominator, -1, 1)
    )


def varied_transfer_targets(images):
    """First saved validation target per digit, cycling cue and scoring phase."""
    indices = []
    for digit in range(10):
        matches = np.flatnonzero(
            (images["digits"] == digit)
            & (images["cue"] == (digit % 4) // 2)
            & (images["phase"] == digit % 2)
        )
        if not len(matches):
            raise ValueError(
                f"Missing transfer example for digit {digit} and its cue condition"
            )
        indices.append(int(matches[0]))
    return indices


def examples(
    source, run, plt, filename, output, keys, titles, indices=None, attention=False
):
    with np.load(source.file(filename)) as images:
        indices = (
            list(range(len(images["targets"]))) if indices is None else indices(images)
        )
        fig, axes = plt.subplots(
            len(indices),
            len(keys),
            figsize=(2 * len(keys), 1.6 * len(indices)),
            squeeze=False,
            layout="constrained",
        )
        scores = []
        for row, index in enumerate(indices):
            for col, key in enumerate(keys):
                axes[row, col].imshow(
                    images[key][index].reshape(28, 28),
                    cmap="gray_r",
                    vmin=0,
                    vmax=1,
                )
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
            axes[row, 0].set_ylabel(
                f"Cue {'AB'[images['cue'][index]]} · phase {images['phase'][index] + 1}"
            )
            if attention:
                distractor = images[
                    "images_B" if images["cue"][index] == 0 else "images_A"
                ][index]
                score = attention_score(
                    images["reconstructed"][index],
                    images["targets"][index],
                    distractor,
                )
                label = f"{score:+.2f}" if np.isfinite(score) else "undefined"
                axes[row, -1].text(
                    1.08,
                    0.5,
                    f"Attention\n{label}",
                    transform=axes[row, -1].transAxes,
                    va="center",
                    ha="left",
                    color=theme.INK_BLACK,
                )
                scores.append(
                    dict(
                        row=row + 1,
                        source_index=int(index),
                        cue="AB"[images["cue"][index]],
                        phase=int(images["phase"][index]) + 1,
                        attention_score=score if np.isfinite(score) else None,
                    )
                )
        for ax, title in zip(axes[0], titles, strict=True):
            ax.set_title(title)
        fig.savefig(run.export / f"{output}.png", dpi=150)
        fig.savefig(run.export / f"{output}.svg")
        plt.close(fig)
        if attention:
            write_json_atomic(
                run.export / "attention-scores.json",
                dict(
                    definition="clip((cos(output,target)-cos(output,distractor))/(1-cos(target,distractor)), -1, 1)",
                    blank_output_score=0,
                    undefined_score=None,
                    pixels="Unclipped saved reconstructions",
                    rows=scores,
                ),
            )


def present(identity):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    started = time.perf_counter()
    source = source_run(
        ROOT / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    summary = json.loads(source.file("summary.json").read_text())
    theme.apply()
    with stage_run(ROOT, recipe.SLUG, "present", inputs={"analyse": source}) as run:
        conditions = [("Single PING", summary, theme.DEEP_RED)]
        if "direct" in summary:
            conditions.insert(0, ("Full Relay", summary["direct"], theme.INK_BLACK))
        fig, axes = plt.subplots(
            1,
            len(conditions),
            figsize=(6 * len(conditions), 3.5),
            squeeze=False,
            layout="constrained",
        )
        for ax, (label, result, color) in zip(axes[0], conditions, strict=True):
            curve = result["curve"]
            ax.plot(
                [r["epoch"] for r in curve],
                [r["validation_loss"] for r in curve],
                color=color,
                marker="o",
                label="Validation",
            )
            trained = [r for r in curve if "train_loss" in r]
            ax.plot(
                [r["epoch"] for r in trained],
                [r["train_loss"] for r in trained],
                color=color,
                linestyle="--",
                label="Training (online)",
            )
            ax.scatter(
                [result["selected_epoch"]],
                [result["selected_validation_mse"]],
                color=color,
                marker="*",
                s=130,
                zorder=4,
                label="Selected",
            )
            ax.set(title=label, xlabel="Epoch", ylabel="Pixel MSE (dimensionless)")
            ax.legend()
        fig.savefig(run.export / "learning-curves.svg")
        fig.savefig(run.export / "learning-curves.png", dpi=180)
        plt.close(fig)

        if "direct" in summary:
            examples(
                source,
                run,
                plt,
                "direct-reconstructions.npz",
                "reconstructions",
                ("images_A", "images_B", "targets", "reconstructed"),
                ("Image A", "Image B", "Target", "Full Relay"),
            )
        else:
            examples(
                source,
                run,
                plt,
                "reconstructions.npz",
                "reconstructions",
                ("images_A", "images_B", "targets", "reconstructed"),
                ("Image A", "Image B", "Target", "Single PING"),
            )
        if "transfer" in summary:
            examples(
                source,
                run,
                plt,
                "transfer-reconstructions.npz",
                "transfer-reconstructions",
                ("images_A", "images_B", "targets", "single", "relay"),
                ("Image A", "Image B", "Target", "Single PING", "Single Transfer"),
                varied_transfer_targets,
            )
            relay_source = source_run(
                ROOT / ".pingstore",
                source.details["inputs"].get(
                    "transfer", source.details["inputs"]["compute"]
                )["run_id"],
            )
            circuit(
                lang.load_bundle(relay_source.file("relay.bundle")),
                run.export / "relay-circuit.svg",
            )
        single_source = source_run(
            ROOT / ".pingstore", source.details["inputs"]["compute"]["run_id"]
        )
        circuit(
            lang.load_bundle(single_source.file("network.bundle")),
            run.export / "circuit.svg",
        )
        if "direct" in summary:
            full_source = source_run(
                ROOT / ".pingstore",
                source.details["inputs"]["direct"]["run_id"],
                experiment=recipe.SLUG,
                stage="compute",
            )
            learned = []
            for trained_source in (full_source, single_source):
                snapshot = sim.NetworkSnapshot.read(
                    trained_source.file("best-validation")
                )
                learned.append(snapshot.load_parameters(names=recipe.TRAINABLE))
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            for ax, name, title in zip(
                axes, recipe.TRAINABLE, ("Encoder", "Decoder"), strict=True
            ):
                arrays = [weights[name].numpy().ravel() for weights in learned]
                for values in arrays:
                    if not np.isfinite(values).all() or np.any(values < 0):
                        raise ValueError(f"Invalid learned weights: {name}")
                bins = np.histogram_bin_edges(np.concatenate(arrays), bins=60)
                for values, label, color in zip(
                    arrays,
                    ("Full Relay", "Single PING / Single Transfer"),
                    (theme.INK_BLACK, theme.DEEP_RED),
                    strict=True,
                ):
                    ax.hist(
                        values,
                        bins=bins,
                        density=True,
                        histtype="step",
                        linewidth=1.8,
                        color=color,
                        label=label,
                    )
                ax.set(
                    title=title,
                    xlabel="Weight (µS)",
                    ylabel="Probability density (µS⁻¹)",
                    yscale="log",
                )
                ax.legend(frameon=False)
            theme.label_panels(axes)
            fig.savefig(run.export / "learned-weight-distributions.svg")
            fig.savefig(run.export / "learned-weight-distributions.png", dpi=180)
            plt.close(fig)
        if "spike_similarity" in summary:
            comparisons = json.loads(source.file("spike-comparisons.json").read_text())
            values = [
                r[k]
                for r in comparisons["rows"]
                for k in ("target_cosine", "distractor_cosine")
            ]
            bins = np.linspace(min(values), max(values), 31)
            fig, axes = plt.subplots(
                1, 2, figsize=(10, 3.8), sharex=True, sharey=True, layout="constrained"
            )
            for ax, case in zip(axes, ("Full Relay", "Single Transfer"), strict=True):
                rows = [r for r in comparisons["rows"] if r["case"] == case]
                for key, label, color in (
                    ("target_cosine", "Attended sender", theme.INK_BLACK),
                    ("distractor_cosine", "Distractor sender", theme.DEEP_RED),
                ):
                    data = [r[key] for r in rows]
                    ax.hist(
                        data,
                        bins=bins,
                        density=True,
                        histtype="step",
                        linewidth=1.8,
                        label=label,
                        color=color,
                    )
                    ax.axvline(
                        np.median(data), color=color, linestyle="--", linewidth=0.9
                    )
                ax.set(title=case, xlabel="Filtered-spike cosine similarity")
                ax.legend(frameon=False)
            axes[0].set_ylabel("Probability density")
            theme.label_panels(axes)
            protocol = comparisons["protocol"]
            fig.suptitle(
                f"{protocol['validation_images']} validation images × 4 cue conditions per case\n"
                f"{protocol['tau_ms']:g} ms filtering; {protocol['lag_ms']:g} ms lag compensation; dashed lines mark medians",
                fontsize=theme.SIZE_BASE,
            )
            fig.savefig(run.export / "filtered-spike-cosine-distributions.svg")
            fig.savefig(run.export / "filtered-spike-cosine-distributions.png", dpi=180)
            plt.close(fig)
        write_json_atomic(run.export / "numbers.json", summary)
        write_json_atomic(run.export / "summary.json", summary)
        write_json_atomic(
            run.export / "timing.json",
            dict(total_seconds=time.perf_counter() - started),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    present(parser.parse_args().source)
