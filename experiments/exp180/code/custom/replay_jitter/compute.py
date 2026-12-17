"""Replay jitter scientific adapter, based on exp042."""

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[5]

import numpy as np
from pingstore.library import write_json_atomic

from experiments.exp180.code.custom.replay_jitter import inputs, recipe, simulation


def _job_path(export, job):
    return export / (job["id"] + "--metrics.json")


def _run_jobs(bank, cfg, data, root, export, jobs, requests):
    for job, metrics in simulation.evaluate_jobs(
        bank, cfg, data, root, jobs, requests, export
    ):
        record = {"job": job, "metrics": metrics}
        canonical = recipe.replay_job(job)
        if canonical != job:
            record["replay_of"] = canonical["id"]
        write_json_atomic(_job_path(export, job), record)


@contextmanager
def _threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def compute(identity, *, run_id=None):
    with _threads():
        return _compute(identity, run_id=run_id)


def _compute(identity, *, run_id=None):
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    evidence = inputs.bank_evidence(bank)
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    data = simulation.load_evaluation(cfg)
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        root = run.scratch
        environment = {
            "PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0",
            **(
                {"PINGLAB_DEVICE": os.environ["PINGLAB_DEVICE"]}
                if os.environ.get("PINGLAB_DEVICE")
                else {}
            ),
        }
        run.details["execution"]["environment"] = environment
        run.details["execution"].update(
            executor=cfg["executor"],
            **data["protocol"],
            parameter_binding=dict(recipe.CHECKPOINT_PARAMETERS),
        )
        requests = []
        _run_jobs(bank, cfg, data, root, run.export, recipe.jobs(cfg), requests)
        train_dir = bank.unit(recipe.cell_name(cfg["raster"]["seed"]))
        for name, snapshot in simulation.recordings(
            train_dir,
            cfg,
            data,
            bank.reference,
            requests,
            run.export,
        ):
            np.savez_compressed(run.export / f"{name}.npz", **snapshot)
        run.details["execution"]["requests"] = requests
        shared_baseline = run.directory / ".baseline-scratch"
        if shared_baseline.exists():
            shutil.rmtree(shared_baseline)
        write_json_atomic(
            run.export / "evidence.json",
            {
                "schema": "exp042.compute/v4",
                "recipe": cfg,
                "bank_evidence": evidence,
                "jobs": recipe.jobs(cfg),
                "recordings": ["cycle.npz", "cell.npz"],
            },
        )
    return run.run_id
