"""Fresh native cells with only private GABA conductance and pending input history."""

import numpy as np
import torch
from scipy.signal import lfilter
from snnlab.sim import (
    GraphRuntimeState,
    runtime_state_compatibility,
    runtime_state_signature,
)


def initial_private_state(model, histories, amplitudes, dt_ms, tau_ms, resting_mv):
    plan = model.plan
    pops = {p["id"]: p for p in plan.populations}
    voltages = {
        name: torch.full((1, p["size"]), resting_mv) for name, p in pops.items()
    }
    conductances = {
        p.id: torch.zeros((1, pops[p.target.partition(".")[0]]["size"]))
        for p in plan.projections
    }
    for name, history in histories.items():
        delayed = np.vstack([np.zeros((1, history.shape[1])), history[:-1]])
        filtered = lfilter([1.0], [1.0, -np.exp(-dt_ms / tau_ms)], delayed, axis=0)
        conductances[name + "_to_E"] = torch.from_numpy(
            (filtered[-1] * amplitudes[name]).astype(np.float32)[None]
        )
    input_histories = {}
    for row in plan.graph.get("inputs", []):
        name = row["id"]
        length = max(
            (
                p.delay_steps
                for p in plan.projections
                if p.root_source.partition(".")[0] == name
            ),
            default=0,
        )
        if length:
            input_histories[name] = torch.zeros((length, 1, row["shape"][-1]))
            if name in histories:
                input_histories[name] = torch.from_numpy(
                    histories[name][-length:, None, :]
                ).float()
    return GraphRuntimeState(
        signature=runtime_state_signature(plan),
        compatibility=runtime_state_compatibility(plan),
        completed_steps=0,
        voltages=voltages,
        refractory={
            name: torch.zeros_like(v, dtype=torch.long) for name, v in voltages.items()
        },
        conductances=conductances,
        population_histories={
            name: torch.zeros(
                (
                    max(
                        (
                            p.delay_steps
                            for p in plan.projections
                            if p.root_source.startswith(name + ".")
                            and p.delay_steps > 0
                        ),
                        default=1,
                    ),
                    1,
                    row["size"],
                )
            )
            for name, row in pops.items()
        },
        input_histories=input_histories,
    )
