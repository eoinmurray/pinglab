"""Participation scientific adapter, based on exp046."""

from pingstore.library import PingstoreError, load_json

from experiments.exp180.code.custom.context import component, resolve
from experiments.exp180.code.custom.participation import recipe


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
        or cfg.get("schema") not in ("exp046.recipe/v1", "exp046.recipe/v2")
        or cfg.get("profile") not in ("smoke", "production")
        or cfg
        != recipe.configuration(
            smoke=cfg["profile"] == "smoke",
            version=int(cfg["schema"].rsplit("v", 1)[1]),
        )
        or set(run.details["inputs"]) != {"bank"}
    ):
        raise PingstoreError("inconsistent exp046 compute recipe or bank input")
    return cfg


def compute_evidence(repo, compute):
    from experiments.exp180.code.custom.participation import evidence

    cfg = configuration(compute)
    ref = compute.details["inputs"]["bank"]
    bank = source(repo, ref["run_id"], "compute", experiment="exp022", reference=ref)
    contract = evidence.training_contract(bank.export)
    checkpoints = evidence.checkpoints(bank.export, contract)
    retained = load_json(compute.export / "evidence.json")
    from experiments.exp180.code.custom.participation.source_exp041_custom_evidence import (
        retained_contract,
    )

    if retained != {
        "schema": "exp046.compute/v1",
        "config": cfg,
        "training_contract": retained_contract(
            retained.get("training_contract"), contract, bank.export
        ),
        "checkpoint_provenance": checkpoints,
    }:
        raise PingstoreError("exp046 compute evidence differs from its pinned bank")
    return cfg, bank, contract, checkpoints


def frequency_evidence(repo, frequencies, bank, cfg, checkpoints):
    from experiments.exp180.code.custom.frequency import inputs as upstream_inputs
    from experiments.exp180.code.custom.frequency.analyse import MEASUREMENT
    from experiments.exp180.code.custom.participation.evidence import finite

    refs = frequencies.details["inputs"]
    if set(refs) != {"compute", "bank"} or refs["bank"] != bank.reference:
        raise PingstoreError(
            "exp041 frequencies and exp046 require the same pinned training bank"
        )
    upstream = source(
        repo,
        refs["compute"]["run_id"],
        "compute",
        experiment="exp041",
        reference=refs["compute"],
    )
    upstream_cfg = upstream_inputs.configuration(upstream)
    if (
        upstream.details["inputs"]["bank"] != bank.reference
        or upstream_cfg["profile"] != cfg["profile"]
        or upstream_cfg["evaluation_samples"] != cfg["evaluation_samples"]
    ):
        raise PingstoreError(
            "exp041 and exp046 evaluation profiles or bank pins differ"
        )
    result = load_json(frequencies.export / "results.json")
    if (
        result.get("schema") != "exp041.analysis/v1"
        or result.get("recipe") != upstream_cfg
        or result.get("measurement") != MEASUREMENT
        or frequencies.details["execution"].get("configuration") != MEASUREMENT
        or result.get("checkpoint_provenance") != checkpoints
    ):
        raise PingstoreError("inconsistent exp041 frequency or checkpoint evidence")
    found = {}
    expected = {
        (tau, seed) for tau in recipe.TAU_GABA_SWEEP_MS for seed in recipe.SEEDS
    }
    for row in result["results"]:
        key = (row["tau_gaba_ms"], row["seed"])
        if (
            key not in expected
            or key in found
            or row.get("n_total") != cfg["evaluation_samples"]
        ):
            raise PingstoreError("incomplete or duplicate exp041 frequency grid")
        value = finite(row.get("f_gamma_hz"), "upstream gamma frequency")
        if value <= 0:
            raise PingstoreError("upstream gamma frequency must be positive")
        found[key] = value
    if set(found) != expected:
        raise PingstoreError("incomplete exp041 frequency grid")
    return found
