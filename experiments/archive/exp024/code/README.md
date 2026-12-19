# exp024 — Accuracy Plateaus While Firing Rate Rises

Audit whether validation accuracy and population firing rates settle together in the six
unregularised COBA and PING learning histories.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp024/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp024/` and leave the article unchanged.

From the repository root, run these stages in order.
This experiment analyses saved evidence without running a compute stage.

```sh
uv run python experiments/archive/exp024/code/analyse.py --source exp022/archive/original-bank/compute
uv run python experiments/archive/exp024/code/custom/plots.py --source exp024/live/analyse
```

To run automated checks:

```sh
uv run pytest experiments/archive/exp024/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `analyse.py` — calculate measurements from saved evidence.
3. `custom/plots.py` — preview new figures from an explicit analysis.
4. `custom/` — experiment-specific models, helpers and execution tools.
5. `../report/` — Demolab Article, evidence manifest and figure restoration.
6. `test.py` — automated checks.
