"""Restore the archived article figures without running a simulation."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt


def restore_figures(script):
    report = Path(script).resolve().parent
    assets = report / "assets"
    manifest = json.loads((assets / "evidence.json").read_text())
    data = report.parent / "data"
    source = data / "archive/publication/figures"
    if (
        manifest["experiment"] != report.parent.name
        or manifest["figure_source"] != "archive/publication/figures"
    ):
        raise ValueError("Unexpected publication archive")
    for pin in [manifest] + (
        [manifest["comparison"]] if "comparison" in manifest else []
    ):
        slot = data / "archive" / ("publication" if pin is manifest else "comparison")
        if json.loads((slot / "fingerprints.json").read_text()) != pin["fingerprints"]:
            raise ValueError("Report references a different archive")
    figures = assets / "figures"
    images = [Path(name) for name in manifest["images"]]
    if any(
        len(name.parts) != 1
        or name.suffix not in {".png", ".jpg", ".svg"}
        or not (source / name).is_file()
        for name in images
    ):
        raise ValueError("Missing or invalid archived figure")
    figures.mkdir(exist_ok=True)
    for name in images:
        shutil.copyfile(source / name, figures / name)
    return source, figures


def plot(export, figures):
    def read(name):
        return json.loads((export / (name + ".json")).read_text())

    ink = "#20201e"
    plt.rcParams.update(
        {"axes.spines.right": False, "axes.spines.top": False, "font.size": 11}
    )

    def save(fig, name):
        fig.savefig(figures / (name + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    nodes = read("circuit")["nodes"]
    plant = nodes["plant"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), layout="constrained", sharex=True)
    for index, (name, colour) in enumerate([("flexor", ink), ("extensor", "#a52d40")]):
        motor = nodes[name]
        spikes = [
            t
            for t, value in zip(motor["time_ms"], motor["spikes"], strict=True)
            if value[0]
        ]
        axes[0].plot(spikes, [index] * len(spikes), "|", ms=12, color=colour)
        axes[1].plot(
            plant["time_ms"],
            [pair[index] for pair in plant["activation"]],
            color=colour,
            lw=1,
        )
    axes[0].set(
        yticks=[0, 1],
        yticklabels=["Flexor", "Extensor"],
        ylim=(-0.5, 1.5),
        title="Motor spikes",
    )
    axes[1].set_ylabel("Activation")
    axes[2].plot(plant["time_ms"], plant["angle"], color=ink, lw=1)
    axes[2].set(xlabel="Elapsed time (ms)", ylabel="Joint angle (rad)")
    save(fig, "joint")


if __name__ == "__main__":
    plot(*restore_figures(__file__))
