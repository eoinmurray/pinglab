# exp147 — NMT Half-Centre Oscillator

Implement the Neuromorphic Toolbox proposal’s pair of reciprocally inhibited
sodium/potassium neurons. Compare with an independent Euler implementation; Toolbox
reference traces are not available.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp147/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp147/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/archive/exp147/code/compute.py
uv run python experiments/archive/exp147/code/analyse.py --source exp147/live/compute
uv run python experiments/archive/exp147/code/custom/plots.py --source exp147/live/analyse
```

To run automated checks:

```sh
uv run pytest experiments/archive/exp147/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `custom/plots.py` — preview new figures from an explicit analysis.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — Demolab Article, evidence manifest and figure restoration.
7. `test.py` — automated checks.
