# exp042 — Inhibitory Replay and E Firing

Replay count-preserving perturbations of recorded inhibitory spikes and measure their
effects on frozen classifiers’ excitatory activity and accuracy.

## Run

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/exp042/code/compute.py --source TRAINING_RUN
uv run python experiments/exp042/code/analyse.py --source COMPUTE_ID
uv run python experiments/exp042/code/present.py --source ANALYSE_ID
```

Replace `COMPUTE_ID` and `ANALYSE_ID` with the completed run IDs
from the preceding stages.

`TRAINING_RUN` is a completed exp022 training-bank compute run.

To run automated checks:

```sh
uv run pytest experiments/exp042/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `present.py` — generate figures and report assets.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — report, appendix and supporting components.
7. `test.py` — automated checks.
