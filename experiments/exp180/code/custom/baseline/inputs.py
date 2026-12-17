"""Baseline scientific adapter, based on exp025."""

from pingstore.library import PingstoreError, load_json

from experiments.exp180.code.custom.baseline import recipe
from experiments.exp180.code.custom.context import component, resolve


def source(repo, identity, stage, *, experiment=recipe.SLUG, reference=None):
    return resolve(
        repo, identity, stage=stage, experiment=experiment, reference=reference
    )


def execution(repo, stage, *, sources, configuration=None, **options):
    return component(
        repo, recipe.SLUG, stage, inputs=sources, configuration=configuration, **options
    )


def configuration(run):
    cfg = run.details["execution"].get("configuration")
    if (
        not isinstance(cfg, dict)
        or cfg.get("schema") not in ("exp025.recipe/v1", "exp025.recipe/v2")
        or cfg.get("profile") not in ("smoke", "production")
        or cfg
        != recipe.configuration(
            smoke=cfg["profile"] == "smoke",
            version=int(cfg["schema"].rsplit("v", 1)[1]),
        )
        or set(run.details["inputs"]) != {"bank"}
    ):
        raise PingstoreError("inconsistent exp025 compute recipe or bank input")
    return cfg


def compute_evidence(repo, run):
    from experiments.exp180.code.custom.baseline import evidence

    cfg = configuration(run)
    pin = run.details["inputs"]["bank"]
    bank = source(repo, pin["run_id"], "compute", experiment="exp022", reference=pin)
    contract = evidence.training_contract(bank.export)
    # Historical v4 imports retained this metadata envelope in the payload.
    # Validate it when present, but future compute runs keep execution metadata
    # solely in run.json and export only scientific outputs.
    legacy = run.export / "evidence.json"
    if legacy.is_file():
        expected = {
            "schema": "exp025.compute/v1",
            "recipe": cfg,
            "training_contract": contract,
            "jobs": recipe.jobs(cfg),
        }
        if load_json(legacy) != expected:
            raise PingstoreError("compute evidence differs from the pinned bank/recipe")
    return cfg, bank, contract
