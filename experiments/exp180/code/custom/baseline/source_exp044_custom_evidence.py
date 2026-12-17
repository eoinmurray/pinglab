"""Baseline scientific adapter, based on exp025."""

from pathlib import Path

import numpy as np
from pingstore.library import PingstoreError

from experiments.exp180.code.custom.baseline.source_exp044_recipe import duration_steps


def snapshot(path: Path, dt: float, common: dict) -> dict:
    with np.load(path, allow_pickle=False) as data:
        if not np.isclose(float(data["dt"]), dt):
            raise PingstoreError("snapshot timestep mismatch")
        result = {key: np.array(data[key]) for key in ("spk_e", "spk_i")}
    steps = duration_steps(common["t_ms"], dt)
    for key, population in (("spk_e", "n_hidden"), ("spk_i", "n_inh")):
        array = result[key]
        if array.shape != (steps, common[population]) or not np.all(
            (array == 0) | (array == 1)
        ):
            raise PingstoreError(f"invalid snapshot shape or spikes for {key}")
    return result
