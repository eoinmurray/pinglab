"""Restore the archived article figures without running a simulation."""

import json
import shutil
from pathlib import Path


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


if __name__ == "__main__":
    restore_figures(__file__)
