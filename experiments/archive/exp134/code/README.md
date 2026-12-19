# exp134 — Leak and capacitance modulation of PING dynamics

Compare paired leak-conductance and membrane-capacitance interventions in one frozen
trained PING circuit, measuring frequency, firing, participation and rhythm contrast
while reusing the same images and encoded spike trains.

## Run

These legacy commands document the original workflow. Pingstore now blocks
numbered writes in the working repository. Use a detached legacy store for
historical reproduction.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/exp134/code/compute.py --source TRAINING_RUN
uv run python experiments/exp134/code/analyse.py --source COMPUTE_ID
uv run python experiments/exp134/code/present.py --source ANALYSE_ID
```

Replace `COMPUTE_ID` and `ANALYSE_ID` with the completed run IDs
from the preceding stages.

`TRAINING_RUN` is a completed exp022 training-bank compute run.

The official MNIST test split must be cached under `PINGLAB_DATASET_CACHE`
(default `/tmp/mnist`). Compute recreates the balanced pool with seed 123 and
checks all 500 image IDs, labels and pixel arrays against the historical digest.

To run automated checks:

```sh
uv run pytest experiments/exp134/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `present.py` — generate figures and report assets.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — report, appendix and supporting components.
7. `test.py` — automated checks.
