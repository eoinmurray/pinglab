"""Validated v4 inputs only, with exact upstream pins and no active-run fallback.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

from pathlib import Path

from experiments.archive.exp023.code import recipe
from experiments.recordings import Recording, selected_input


def source(
    repo: Path, identity: str, stage: str, *, reference: dict | None = None
) -> Recording:
    return selected_input(
        repo / "experiments",
        identity,
        stage=stage,
        experiment=recipe.SLUG,
        reference=reference,
    )


def configuration(run: Recording) -> dict:
    cfg = run.details["execution"].get("configuration")
    if not isinstance(cfg, dict) or cfg.get("schema") not in (
        "exp023.recipe/v4",
        "exp023.recipe/v5",
    ):
        raise ValueError("exp023 processing requires unified graph recipe v4 or v5")
    if cfg != recipe.configuration(
        smoke=cfg.get("profile") == "smoke",
        version=int(cfg["schema"].rsplit("v", 1)[1]),
    ):
        raise ValueError("exp023 recipe differs from the explicit graph model")
    if run.details["inputs"]:
        raise ValueError("exp023 initial compute must not have upstream inputs")
    return cfg
