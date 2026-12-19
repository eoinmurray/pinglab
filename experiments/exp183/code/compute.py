"""Simulation helpers for the paired trained networks used in the slides."""

import numpy as np
import torch
from snnlab.sim import DenseArrayBinding, Performance, SnapshotSpec, simulate

from experiments.exp183.code import recipe


def simulate_row(bundle, cfg, bindings, output, checkpoint=None):
    """Simulate all signed drive differences at one strength."""
    output.mkdir(parents=True)
    result = simulate(
        graph=bundle.graph,
        checkpoint=checkpoint,
        seed=cfg["network_seed"],
        device="cpu",
        input_bindings=bindings,
        inference_overrides={"projection_scales": cfg["projection_scales"]},
        snapshot=SnapshotSpec(
            output / "simulation" / "start", stage="start", parameters=True
        ),
        performance=Performance(**cfg["performance"]),
    )
    np.savez_compressed(
        output / "spikes.npz",
        **{
            name: values.detach().cpu().numpy().astype(np.uint8)
            for name, values in result.diagnostics.items()
        },
    )


def digit_row(export, name, cfg, folder):
    torch.set_num_threads(1)
    bundle = recipe.author_network(
        trained=True,
        sparse_cross=cfg.get("cross_connectivity") != "all_to_all",
        refractory_i_ms=cfg["refractory_i_ms"],
    )
    with np.load(export / folder / "inputs.npz") as inputs:
        bindings = tuple(
            DenseArrayBinding(key, torch.from_numpy(inputs[key]).float())
            for key in inputs
        )
    simulate_row(bundle, cfg, bindings, export / folder / name, export / "paired.pth")
    return folder + "/" + name
