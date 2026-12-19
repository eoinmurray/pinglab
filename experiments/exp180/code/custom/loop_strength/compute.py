"""Loop strength scientific adapter, based on exp038."""

from pathlib import Path

from experiments.exp180.code.custom.context import component, resolve
from experiments.exp180.code.custom.inference import run_inference

REPO = Path(__file__).resolve().parents[5]

import os

import torch
from pingstore.library import PingstoreError, load_json, write_json_atomic

from experiments.exp180.code.custom.loop_strength import evidence, inputs, recipe


def compute(identity, *, run_id=None):
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    contract = evidence.training_contract(bank.export)
    evidence.histories(bank.export, contract)
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        env = {"PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0"}
        run.details["execution"]["environment"] = env
        write_json_atomic(
            run.export / "evidence.json",
            {
                "schema": "exp038.compute/v1",
                "recipe": cfg,
                "training_contract": contract,
                "jobs": recipe.jobs(cfg),
            },
        )
        for job in recipe.jobs(cfg):
            if job["kind"] != "ei_sweep":
                continue
            name = job["cell_name"]
            output = run.export / job["path"]
            training = contract["configs"][name]
            run_inference(
                train=bank.unit(name),
                output=output,
                attachments=run.scratch / "simulations" / job["path"],
                training=training,
                request=recipe.inference_request(training, job),
                author=recipe.author_network,
            )
            evidence.recordings(output, training, job)
    return run.run_id


def compute_rhythmicity(identity, *, run_id=None):
    """Rerun only the single-image diagnostic, keeping the test sweep frozen."""
    from time import monotonic

    from experiments.exp180.code.custom.snapshots import record_snapshot_policy

    started = monotonic()
    previous = resolve(
        REPO / "experiments", identity, experiment=recipe.SLUG, stage="analyse"
    )
    result = load_json(previous.file("results.json"))
    if result.get("schema") != "exp038.analysis/v2":
        raise PingstoreError("Expected the retained rhythmicity analysis")
    pin = previous.details["inputs"]["compute"]
    computed = resolve(
        REPO / "experiments",
        pin["run_id"],
        reference=pin,
        experiment=recipe.SLUG,
        stage="compute",
    )
    envelope = load_json(computed.file("evidence.json"))
    if (
        envelope["recipe"] != result["recipe"]
        or envelope["training_contract"]["checkpoints"]
        != result["checkpoint_provenance"]
    ):
        raise PingstoreError("Original checkpoint or recipe differs")
    bank_pin = computed.details["inputs"]["bank"]
    bank = resolve(
        REPO / "experiments",
        bank_pin["run_id"],
        reference=bank_pin,
        experiment="exp022",
        stage="compute",
    )
    cfg = recipe.rhythmicity_sweep_configuration(result["recipe"])
    template = next(job for job in envelope["jobs"] if job["kind"] == "ei_raster")
    if (template["seed"], template["sample_index"]) != (
        cfg["seed"],
        cfg["sample_index"],
    ):
        raise PingstoreError("Diagnostic seed or image differs")
    jobs = [
        dict(
            template,
            ei_strength=strength,
            path=f"ei_raster/coba__seed{cfg['seed']}__{strength:g}",
        )
        for strength in cfg["strengths"]
    ]
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(cfg["torch_threads"])
    try:
        with component(
            REPO,
            recipe.SLUG,
            "compute",
            run_id=run_id,
            inputs={
                "previous_analysis": previous,
                "original_compute": computed,
                "bank": bank,
            },
            configuration=cfg,
        ) as run:
            for job in jobs:
                training = envelope["training_contract"]["configs"][job["cell_name"]]
                request = dict(
                    recipe.inference_request(training, job), device=cfg["device"]
                )
                run_inference(
                    train=bank.unit(job["cell_name"]),
                    output=run.export / job["path"],
                    attachments=run.export / job["path"] / "provenance",
                    training=training,
                    request=request,
                    author=recipe.author_network,
                )
                evidence.recordings(run.export / job["path"], training, job)
            write_json_atomic(
                run.export / "evidence.json",
                dict(
                    schema="exp038.rhythmicity-compute/v1",
                    configuration=cfg,
                    jobs=jobs,
                    training_contract=envelope["training_contract"],
                    previous_analysis=previous.run_id,
                    original_compute=computed.run_id,
                    elapsed_seconds=monotonic() - started,
                ),
            )
            record_snapshot_policy(run)
            run.details["execution"]["elapsed_seconds"] = monotonic() - started
        return run.run_id
    finally:
        torch.set_num_threads(previous_threads)
