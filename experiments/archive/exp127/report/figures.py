"""Restore the archived article figures without running a simulation."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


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

    ink, red = "#20201e", "#a52d40"
    plt.rcParams.update(
        {"axes.spines.right": False, "axes.spines.top": False, "font.size": 11}
    )

    def save(fig, name):
        fig.savefig(figures / (name + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    loss = read("training")["losses"]
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ax.plot(np.arange(1, len(loss) + 1), loss, color=ink, marker=".", lw=1)
    ax.set(xlabel="Training update", ylabel="Batch loss")
    save(fig, "loss")
    examples = read("classifier")["examples"]
    fig, axes = plt.subplots(
        1, len(examples), figsize=(8, 3), layout="constrained", sharey=True
    )
    for ax, item in zip(axes, examples, strict=True):
        for i, (name, color) in enumerate([("before", ink), ("after", red)]):
            ax.bar(
                np.arange(2) + (i - 0.5) * 0.36,
                item["modes"][name]["counts"],
                width=0.36,
                color=color,
                label=name.capitalize(),
            )
        ax.set_xticks([0, 1], ["Output A", "Output B"])
        ax.set_title(f"Example {item['index'] + 1}", loc="left")
    axes[0].set_ylabel("Spike count")
    axes[-1].legend(frameon=False)
    save(fig, "classification")


if __name__ == "__main__":
    plot(*restore_figures(__file__))
