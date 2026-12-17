"""Insertion deletion scientific adapter, based on exp037."""

from pingstore.library import PingstoreError, load_json

from experiments.exp180.code.custom.context import component, resolve
from experiments.exp180.code.custom.insertion_deletion import recipe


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
        or cfg.get("schema")
        not in ("exp037.recipe/v1", "exp037.recipe/v2", "exp037.recipe/v3")
        or cfg.get("profile") not in ("smoke", "production")
        or cfg
        != recipe.configuration(
            smoke=cfg["profile"] == "smoke",
            version=int(cfg["schema"].rsplit("v", 1)[1]),
        )
        or set(run.details["inputs"]) != {"bank"}
    ):
        raise PingstoreError("inconsistent exp037 compute recipe or bank input")
    return cfg


def compute_evidence(repo, run):
    from experiments.exp180.code.custom.insertion_deletion import evidence

    cfg = configuration(run)
    pin = run.details["inputs"]["bank"]
    bank = source(repo, pin["run_id"], "compute", experiment="exp022", reference=pin)
    contract = evidence.training_contract(bank.export)
    expected = {
        "schema": "exp037.compute/v2" if recipe.relative(cfg) else "exp037.compute/v1",
        "recipe": cfg,
        "training_contract": contract,
        "jobs": evidence.resolved_jobs(
            cfg, contract, lambda j: run.file(j["path"], "metrics.json")
        ),
    }
    if load_json(run.export / "evidence.json") != expected:
        raise PingstoreError("compute evidence differs from the pinned bank/recipe")
    return cfg, bank, contract
