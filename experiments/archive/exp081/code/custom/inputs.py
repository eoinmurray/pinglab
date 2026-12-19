"""Validated v4 runs for exp081; no legacy or implicit selection fallback.

The owning experiment calls these local definitions from its explicit stages.
Inputs and outputs retain that stage’s validated scientific contract; importing
this module does not start computation or select a scientific run.
"""

from pathlib import Path

from experiments.archive.exp081.code import recipe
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
    if not isinstance(cfg, dict) or cfg.get("schema") != "exp081.recipe/v1":
        raise ValueError("exp081 requires a retained scientific recipe")
    return cfg
