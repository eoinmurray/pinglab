# exp047 — Pool Size and Synaptic Scaling

Separate inhibitory-pool-size effects under fixed summed coupling and fixed expected
per-synapse strength, using paired untrained-network controls.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp047/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp047/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/archive/exp047/code/compute.py
uv run python experiments/archive/exp047/code/analyse.py --source exp047/live/compute
uv run python experiments/archive/exp047/code/custom/plots.py --source exp047/live/analyse
```

To run automated checks:

```sh
uv run pytest experiments/archive/exp047/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `custom/plots.py` — preview new figures from an explicit analysis.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — Demolab Article, evidence manifest and figure restoration.
7. `test.py` — automated checks.
