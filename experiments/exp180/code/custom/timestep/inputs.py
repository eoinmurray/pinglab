"""Timestep scientific adapter, based on exp044."""

from pingstore.library import PingstoreError

from experiments.exp180.code.custom.context import component, resolve
from experiments.exp180.code.custom.timestep import recipe

SOURCE_POLICY = "selected-v4-training-bank"


def source(repo, identity, stage, *, experiment=recipe.SLUG, reference=None):
    return resolve(
        repo, identity, stage=stage, experiment=experiment, reference=reference
    )


def execution(repo, stage, *, sources, configuration=None, **options):
    return component(
        repo, recipe.SLUG, stage, inputs=sources, configuration=configuration, **options
    )


def configuration(compute) -> dict:
    cfg = compute.details["execution"].get("configuration")
    if cfg.get("schema") == "exp044.recipe/v2":
        current = recipe.configuration()
        for key in (
            "profile",
            "evaluation_samples",
            "seeds",
            "jitter_sigmas_ms",
            "cell_jitter_sigmas_ms",
            "dt_sweep_ms",
            "checkpoint_policy",
        ):
            if key in current and cfg.get(key) != current[key]:
                raise PingstoreError(f"Historical {key} differs")
        return cfg
    if (
        not isinstance(cfg, dict)
        or cfg.get("schema") != "exp044.recipe/v3"
        or cfg.get("profile") not in ("smoke", "production")
        or cfg
        != recipe.configuration(
            smoke=cfg["profile"] == "smoke",
        )
    ):
        raise PingstoreError("unsupported or inconsistent retained exp044 recipe")
    if set(compute.details["inputs"]) != {"bank"}:
        raise PingstoreError("exp044 compute must pin exactly its training bank")
    return cfg
