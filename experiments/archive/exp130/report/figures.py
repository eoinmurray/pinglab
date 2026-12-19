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

    recording = read("circuit")
    conditions = recording.get("conditions", {"Seed 7": recording})
    fig, axes = plt.subplots(
        3,
        len(conditions),
        figsize=(9, 6),
        squeeze=False,
        layout="constrained",
        sharex="col",
    )
    for col, (label, data) in enumerate(conditions.items()):
        rate, conductance, voltage = axes[:, col]
        rate.set_title(label.capitalize(), loc="left")
        for group, color, style in [("e", ink, "-"), ("i", red, "--")]:
            for ax, values, unit in [
                (rate, data["afferent_rates_hz"][group], "Input rate (Hz)"),
                (conductance, data["means"]["mean_g_" + group], "Conductance (µS)"),
                (voltage, data["means"]["mean_v_" + group], "Voltage (mV)"),
            ]:
                ax.plot(
                    np.arange(len(values)) * data["dt_ms"],
                    values,
                    style,
                    color=color,
                    lw=1,
                    label=group.upper(),
                )
                if not col:
                    ax.set_ylabel(unit)
        rate.legend(frameon=False, ncol=2)
        voltage.set_xlabel("Time (ms)")
    save(fig, "population")


if __name__ == "__main__":
    plot(*restore_figures(__file__))
