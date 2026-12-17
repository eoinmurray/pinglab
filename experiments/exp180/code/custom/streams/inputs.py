"""Streams scientific adapter, based on exp082."""

from pingstore.library import PingstoreError, load_json

from experiments.exp180.code.custom.context import component, resolve
from experiments.exp180.code.custom.streams import recipe


def source(repo, identity, stage, *, experiment=recipe.SLUG, reference=None):
    return resolve(
        repo, identity, stage=stage, experiment=experiment, reference=reference
    )


def execution(repo, stage, *, sources, configuration=None, **options):
    return component(
        repo, recipe.SLUG, stage, inputs=sources, configuration=configuration, **options
    )


def configuration(run):
    cfg = recipe.validate_configuration(run.details["execution"].get("configuration"))
    if set(run.details["inputs"]) != {"bank"}:
        raise PingstoreError("exp082 compute must pin exactly one bank")
    return cfg


def compute_evidence(repo, run):
    from experiments.exp180.code.custom.streams import evidence

    cfg = configuration(run)
    pin = run.details["inputs"]["bank"]
    bank = source(repo, pin["run_id"], "compute", experiment="exp022", reference=pin)
    contract = evidence.training_contract(bank.export)
    expected = {
        "schema": (
            "exp082.compute/v2"
            if cfg["schema"] == "exp082.recipe/v3"
            else "exp082.compute/v1"
        ),
        "recipe": cfg,
        "training_contract": contract,
        "jobs": recipe.jobs(cfg),
    }
    saved = load_json(run.export / "evidence.json")
    if saved.get("schema") == "exp082.compute/v3":
        expected["schema"] = "exp082.compute/v3"
        expected["showcase"] = evidence.validate_showcase(run.export)
        if expected["showcase"].get("training_contract") != contract:
            raise PingstoreError("combined showcase training contract differs")
        if (
            run.details.get("showcase_configuration")
            != expected["showcase"]["configuration"]
        ):
            raise PingstoreError("combined showcase execution configuration differs")
    historical = saved.get("condition_evidence") == "historical-aggregate/v1"
    if historical:
        evidence.validate_import(run, cfg)
        expected["condition_evidence"] = "historical-aggregate/v1"
    if cfg["schema"] == "exp082.recipe/v3":
        expected["image_stream_bank"] = evidence.validate_image_stream_bank(
            saved.get("image_stream_bank"), cfg
        )
    if saved != expected:
        raise PingstoreError("compute evidence differs from pinned bank and recipe")
    evidence.validate_compute(run.export, cfg, historical=historical)
    return cfg, bank, contract
