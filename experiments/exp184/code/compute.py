"""Resolve the manuscript cohort and pin the parent metadata without simulation."""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "libraries"))

from pingstore.library import file_sha256, load_json, source_run, write_json_atomic
from pingstore.live import live_stage

from experiments.exp184.code import recipe


def select_sources(cfg):
    """Keep immutable IDs and the metadata that identifies recordings and settings."""
    selection = {}
    for experiment, identity in cfg["sources"].items():
        parent = source_run(
            REPO / "experiments", identity, experiment=experiment, stage="analyse"
        )
        selection[experiment] = dict(
            run_id=parent.run_id,
            inputs=parent.details["inputs"],
            details_sha256=file_sha256(parent.directory / "details.json"),
        )
    return selection


def compute(sources=None):
    cfg = recipe.configuration(sources=sources)
    with live_stage(REPO, recipe.SLUG, "compute", configuration=cfg) as run:
        selection = select_sources(cfg)
        run.details["inputs"].update(
            {key: {"run_id": value["run_id"]} for key, value in selection.items()}
        )
        write_json_atomic(run.export / "selection.json", selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        help="JSON mapping of all 13 experiments to immutable analysis IDs",
    )
    args = parser.parse_args()
    compute(load_json(args.sources) if args.sources else None)
