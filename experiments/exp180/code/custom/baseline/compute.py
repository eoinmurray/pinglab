"""Baseline scientific adapter, based on exp025."""

from pathlib import Path

from experiments.exp180.code.custom.context import component, resolve
from experiments.exp180.code.custom.inference import PARAMETERS, run_inference

REPO = Path(__file__).resolve().parents[5]

import hashlib
import os
import time

import numpy as np
import torch
from libraries import scientific_precision as precision
from snnlab import sim

from experiments.exp180.code.custom.baseline import evidence, inputs, recipe
from experiments.recordings import file_sha256
from libraries.atomic import load_json, write_json_atomic


def compute(identity, *, run_id=None):
    bank = inputs.source(REPO, identity, "compute", experiment="exp022")
    cfg = recipe.configuration(smoke=os.environ.get("PINGLAB_SMOKE") == "1")
    contract = evidence.training_contract(bank)
    evidence.histories(bank, contract)
    with inputs.execution(
        REPO, "compute", sources={"bank": bank}, run_id=run_id, configuration=cfg
    ) as run:
        run.details["execution"]["environment"] = {
            "PINGLAB_SMOKE": "1" if cfg["profile"] == "smoke" else "0"
        }
        for job in recipe.control_jobs(cfg):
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


def paired_drive(original, steps):
    drive = original["coba"]["input_spikes"]
    if (
        drive.shape != (steps, 784)
        or not np.isin(drive, (0, 1)).all()
        or not np.array_equal(drive, original["ping"]["input_spikes"])
    ):
        raise ValueError("Retained sensory drives are not paired")
    return drive


def compute_dynamics(identity, bank_run, *, run_id=None):
    started = time.monotonic()
    cfg = recipe.dynamics_configuration(identity, bank_run)
    torch.set_num_threads(cfg["threads"])
    analysis = resolve(
        REPO / "experiments",
        cfg["baseline_analysis"],
        experiment="exp025",
        stage="analyse",
    )
    bank = resolve(
        REPO / "experiments", cfg["bank_run"], experiment="exp022", stage="compute"
    )
    if analysis.details["inputs"]["baseline_bank"]["run_id"] != bank.run_id:
        raise ValueError("Figure 3 baseline bank differs")
    baseline = load_json(analysis.file("results.json"))["baseline"]
    _, pixels, _, labels = sim.load_dataset(
        "mnist", split=True, evaluation_only=True, evaluation_split="test"
    )
    image_id = int(np.flatnonzero(labels == cfg["digit"])[cfg["sample"]])
    image = torch.as_tensor(pixels[image_id], dtype=torch.float32)
    steps = round(cfg["duration_ms"] / cfg["dt_ms"])
    generator = torch.Generator().manual_seed(cfg["encoder_seed"])
    uniforms = torch.rand((steps, 1, image.numel()), generator=generator)
    rates = torch.tensor(cfg["input_rates_hz"], dtype=torch.float32)
    drive = (
        uniforms < image[None, None, :] * rates[None, :, None] * cfg["dt_ms"] / 1000
    ).float()
    original = {}
    for kind in cfg["models"]:
        with np.load(
            bank.file("snapshots", kind + "__canonical__seed42", "recording.npz"),
            allow_pickle=False,
        ) as raw:
            original[kind] = {
                key: raw[key].copy() for key in ("spk_e", "spk_i", "input_spikes")
            }
    paired_drive(original, steps)
    anchor = cfg["input_rates_hz"].index(25)
    drive[:, anchor] = torch.as_tensor(
        original["coba"]["input_spikes"], dtype=torch.float32
    )
    cfg["image_index"] = image_id
    performance = sim.Performance(
        compile_mode=None, precision="highest", projection_mode="fast"
    )
    with component(
        REPO,
        "exp025",
        "compute",
        inputs={"baseline_analysis": analysis, "bank": bank},
        configuration=cfg,
        run_id=run_id,
    ) as run:
        np.savez_compressed(
            run.export / "stimulus.npz",
            image=pixels[image_id],
            image_index=image_id,
            input_rates_hz=rates.numpy(),
            drive=drive.numpy().astype(bool),
        )
        results, pins, timings = {}, {}, {}
        for kind in cfg["models"]:
            tick = time.monotonic()
            cell = kind + "__canonical__seed42"
            training = load_json(bank.file(cell, "config.json"))
            expected = dict(
                seed=42,
                epochs=50,
                dt=0.1,
                t_ms=200.0,
                n_in=784,
                n_hidden=1024,
                n_inh=256,
                fr_reg_upper_strength=0.0,
                ei_strength=float(kind == "ping"),
                readout_mode="mem-mean",
            )
            if any(training.get(key) != value for key, value in expected.items()):
                raise ValueError("TR01 configuration differs")
            pin = next(
                p
                for p in baseline["checkpoint_provenance"]
                if p["training_cell"] == cell
            )
            checkpoint = bank.file(cell, pin["filename"])
            if (
                pin["role"] != "final_epoch"
                or pin["epoch"] != 50
                or file_sha256(checkpoint) != pin["sha256"]
            ):
                raise ValueError("TR01 checkpoint differs")
            raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if any(torch.count_nonzero(raw[key]) for key in ("W_ee.1", "W_ii.1")):
                raise ValueError("Unsupported same-population recurrence")
            if kind == "coba" and any(
                torch.count_nonzero(raw[key]) for key in ("W_ei.1", "W_ie.1")
            ):
                raise ValueError("Loop-off recurrent weights are not zero")
            bundle = recipe.author_network(training)
            out = run.export / kind
            out.mkdir()
            bundle.write(out / "network.bundle", visualise=False)
            bundle.visualise(out / "network-circuit.svg", view="circuit")
            built = sim.build(
                bundle=bundle, seed=cfg["seed"], device="cpu", performance=performance
            )
            if set(built.model.parameter_map()) != set(PARAMETERS):
                raise ValueError("Unexpected native parameter roles")
            with torch.no_grad():
                for name, value in built.model.parameter_map().items():
                    value.copy_(raw[PARAMETERS[name]].clamp_min(0))
            native = run.scratch / (kind + ".pt")
            torch.save(built.model.state_dict(), native)
            print(f"{kind}: running {len(rates)} frozen 200-ms trials", flush=True)
            with torch.inference_mode():
                result = precision.native(
                    sim.simulate,
                    bundle=bundle,
                    checkpoint=native,
                    input_bindings=[sim.DenseArrayBinding("drive", drive)],
                    seed=cfg["seed"],
                    device="cpu",
                    diagnostics=False,
                    performance=performance,
                    snapshot=sim.SnapshotSpec(
                        out / "start", stage="start", parameters=True
                    ),
                    retain_parameters=False,
                    retain_final_state=False,
                    retain_runtime_state=False,
                )
            counts = {
                key: result.outputs["spk_" + key + "_count"].detach().cpu().numpy()
                for key in ("e", "i")
            }
            if any(
                value.shape
                != (len(rates), training["n_hidden" if key == "e" else "n_inh"])
                or not np.isfinite(value).all()
                or np.any(value < 0)
                for key, value in counts.items()
            ):
                raise ValueError("Invalid native spike counts")
            np.savez_compressed(out / "counts.npz", **counts)
            results[kind] = {
                key: (value.mean(axis=1) / (cfg["duration_ms"] / 1000)).tolist()
                for key, value in counts.items()
            }
            results[kind]["anchor_replay"] = {
                key: dict(
                    retained_spikes=int(original[kind]["spk_" + key].sum()),
                    native_spikes=int(counts[key][anchor].sum()),
                )
                for key in ("e", "i")
            }
            pins[kind] = pin
            timings[kind] = time.monotonic() - tick
            write_json_atomic(out / "performance.json", result.metrics["performance"])
            print(
                f"{kind}: done in {timings[kind]:.2f}s; anchor {results[kind]['anchor_replay']}",
                flush=True,
            )
        write_json_atomic(
            run.export / "results.json",
            dict(
                schema="exp025.tr01-dynamics/v1",
                configuration=cfg,
                source_checkpoints=pins,
                rates=results,
                timings_s=timings,
                anchor_input_sha256=hashlib.sha256(
                    original["coba"]["input_spikes"].astype(bool).tobytes()
                ).hexdigest(),
            ),
        )
        run.details["scientific_artifacts"] = {
            "snapshot_stages": {kind: ["start"] for kind in cfg["models"]}
        }
        run.details["execution"]["elapsed_seconds"] = time.monotonic() - started
    return run.run_id
