"""Insertion deletion scientific adapter, based on exp037."""

from pathlib import Path

from experiments.exp180.code.custom.inference import run_inference

REPO = Path(__file__).resolve().parents[5]

import os

import torch
from pingstore.library import PingstoreError, write_json_atomic
from snnlab.sim import (
    resolve_device,
)

from experiments.exp180.code.custom.insertion_deletion import evidence, inputs, recipe
from experiments.exp180.code.custom.insertion_deletion.simulation import perturb_forward


def _run_jobs(bank, directory, jobs, contract):
    for job in jobs:
        if job["kind"] == "raster":
            continue
        if job.get("level_units"):
            calibration = {
                **job,
                "id": f"calibration__{job['model']}__seed{job['seed']}__drop__0",
                "kind": "calibration",
                "mode": "drop",
                "level": 0.0,
            }
            calibration.pop("level_units")
            m = evidence.metric(
                directory / "export/jobs" / calibration["id"] / "metrics.json",
                contract["configs"][job["cell_name"]],
                calibration,
            )
            job = recipe.resolve_job(
                job,
                float(m["rates_hz"]["hid"]),
                contract["configs"][job["cell_name"]]["dt"],
            )
        output = directory / "export" / job["path"]
        attachments = directory / ".scratch/simulations" / job["path"]
        if output.exists() or attachments.exists():
            raise PingstoreError(
                "incomplete job already exists; explicit recovery or a fresh run is required"
            )
        attachments.mkdir(parents=True)
        train = bank.unit(job["cell_name"])
        cfg = contract["configs"][job["cell_name"]]
        request = recipe.inference_request(cfg, job)
        generator = torch.Generator(
            device=resolve_device(os.environ.get("PINGLAB_DEVICE", "auto"))
        ).manual_seed(request["perturb_seed"])
        run_inference(
            train=train,
            output=output,
            attachments=attachments,
            training=cfg,
            request=request,
            author=recipe.author_network,
            forward=perturb_forward(generator),
        )
        evidence.recordings(output, cfg, job)


def compute(identity, *, run_id=None):
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    contract = evidence.training_contract(bank.export)
    evidence.histories(bank.export, contract)
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        environment = {"PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0"}
        run.details["execution"]["environment"] = environment
        _run_jobs(bank, run.directory, recipe.jobs(cfg), contract)
        resolved = evidence.resolved_jobs(
            cfg, contract, lambda j: run.export / j["path"] / "metrics.json"
        )
        for job in resolved:
            if job["kind"] == "raster":
                continue
            train = contract["configs"][job["cell_name"]]
            evidence.recordings(run.export / job["path"], train, job)
        write_json_atomic(
            run.export / "evidence.json",
            {
                "schema": "exp037.compute/v2",
                "recipe": cfg,
                "training_contract": contract,
                "jobs": resolved,
            },
        )
    return run.run_id
