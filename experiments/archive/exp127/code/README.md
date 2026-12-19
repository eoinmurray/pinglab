# exp127 — Introduction to spiking neural networks

Explain current-based integration and train a six-weight synthetic classifier. Recorded
before/after responses and a separate fixed-batch teaching trace illustrate inference
and surrogate-gradient learning.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp127/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp127/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute trains models and requires explicit authorisation.

```sh
uv run python experiments/archive/exp127/code/compute.py
uv run python experiments/archive/exp127/code/analyse.py --source exp127/live/compute
uv run python experiments/archive/exp127/code/custom/plots.py --source exp127/live/analyse
```

To run automated checks:

```sh
uv run pytest experiments/archive/exp127/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `dataset.py` — input preparation and encoding.
3. `compute.py` — train models and save evidence.
4. `analyse.py` — calculate measurements from saved evidence.
5. `custom/plots.py` — preview new figures from an explicit analysis.
6. `custom/` — experiment-specific models, helpers and execution tools.
7. `../report/` — Demolab Article, evidence manifest and figure restoration.
8. `test.py` — automated checks.
