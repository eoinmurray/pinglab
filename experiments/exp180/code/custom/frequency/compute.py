"""Frequency scientific adapter, based on exp041."""

from pathlib import Path

from experiments.exp180.code.custom.inference import run_inference

REPO = Path(__file__).resolve().parents[5]

import os

from pingstore.library import write_json_atomic

from experiments.exp180.code.custom.frequency import evidence, inputs, recipe


def compute(identity: str, *, run_id: str | None = None) -> str:
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    contract = evidence.training_contract(bank.export)
    checkpoint_rows = evidence.checkpoints(bank.export, contract)
    evidence.histories(bank.export, contract)
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        environment = {"PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0"}
        run.details["execution"]["environment"] = environment
        write_json_atomic(
            run.export / "evidence.json",
            {
                "schema": "exp041.compute/v1",
                "config": cfg,
                "training_contract": contract,
                "checkpoint_provenance": checkpoint_rows,
            },
        )
        for cell, _checkpoint in zip(contract["cells"], checkpoint_rows, strict=True):
            train = bank.unit(cell["cell_name"])
            training = {
                **contract["common"],
                "seed": cell["seed"],
                "tau_gaba_ms": cell["tau_gaba_ms"],
            }
            modes = ["infer"]
            for mode in modes:
                destination = run.export / mode / cell["cell_name"]
                run_inference(
                    train=train,
                    output=destination,
                    attachments=run.scratch / "simulations" / mode / cell["cell_name"],
                    training=training,
                    request=recipe.inference_request(
                        training, cfg, snapshot=mode == "snapshot"
                    ),
                    author=recipe.author_network,
                )
                if mode == "infer":
                    evidence.measurement(
                        destination / "metrics.json",
                        cell,
                        contract["common"],
                        cfg["evaluation_samples"],
                    )
                    evidence.population_traces(
                        destination / "pop_traces.npz",
                        contract["common"],
                        cfg["evaluation_samples"],
                    )
    return run.run_id
