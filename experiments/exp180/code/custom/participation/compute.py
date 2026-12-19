"""Participation scientific adapter, based on exp046."""

from pathlib import Path

from experiments.exp180.code.custom.inference import run_inference

REPO = Path(__file__).resolve().parents[5]

import os

from pingstore.library import write_json_atomic

from experiments.exp180.code.custom.participation import evidence, inputs, recipe


def compute(identity, *, run_id=None):
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    contract = evidence.training_contract(bank.export)
    checkpoints = evidence.checkpoints(bank.export, contract)
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        smoke = "1" if cfg["profile"] == "smoke" else "0"
        run.details["execution"]["environment"] = {"PINGLAB_SMOKE": smoke}
        write_json_atomic(
            run.export / "evidence.json",
            {
                "schema": "exp046.compute/v1",
                "config": cfg,
                "training_contract": contract,
                "checkpoint_provenance": checkpoints,
            },
        )
        for cell, _checkpoint in zip(contract["cells"], checkpoints, strict=True):
            training = {
                **contract["common"],
                "seed": cell["seed"],
                "tau_gaba_ms": cell["tau_gaba_ms"],
            }
            output = run.export / "infer" / cell["cell_name"]
            run_inference(
                train=bank.unit(cell["cell_name"]),
                output=output,
                attachments=run.scratch / "simulations" / cell["cell_name"],
                training=training,
                request=recipe.inference_request(training, cfg),
                author=recipe.author_network,
            )
            evidence.measurement(
                output / "metrics.json",
                cell,
                contract["common"],
                cfg["evaluation_samples"],
            )
            evidence.recordings(output, contract["common"], cfg["evaluation_samples"])
    return run.run_id
