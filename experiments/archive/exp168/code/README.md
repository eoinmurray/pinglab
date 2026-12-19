# exp168 — AI and PING with and without EE/II recurrence

Compare asynchronous and rhythmic activity with and without excitatory and inhibitory
self-recurrence. The conditions use selected single-seed network and input settings.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp168/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp168/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/archive/exp168/code/compute.py simulate
uv run python experiments/archive/exp168/code/analyse.py --comparison-source exp168/live/compute
uv run python experiments/archive/exp168/code/custom/plots.py --source exp168/live/analyse
```

The comparison uses the supplied EE/II-on result and the original EE/II-off result from `exp168-r038-compute`. Omit `--comparison-source` to analyse both historical conditions.

## Fixed-wiring transition

The third results section reuses Figure 1B's actual sampled dense-input EE/II-on
network. External→E gain stays at 1; External→I gain falls from 1 to 0 between
1,050 and 1,550 ms, followed by a hold through 3,550 ms. Wiring, source rate and
all sampled matrices stay fixed. The baseline is AI-like; low firing limits
single-cell CV estimates. All retained evidence is independent of scratch files.

To import an already completed trajectory, without simulating:

```sh
uv run python experiments/archive/exp168/code/compute.py import-transition COMPLETED_TRAJECTORY_DIRECTORY
uv run python experiments/archive/exp168/code/analyse.py --transition-source exp168/live/compute
uv run python experiments/archive/exp168/code/custom/plots.py --source exp168/live/analyse --base-present exp168/archive/comparison/figures
```

The import directory must contain the native bundle, start snapshot, events and
summary, with the original fixed checkpoint in its parent directory. Import
validates the graph and every sampled matrix against the scientific source.
The optional `--base-present` preserves the earlier figures byte-for-byte after
checking that their comparison configurations and metrics match the analysis.

An explicitly authorised replay uses retained recordings:

```sh
uv run python experiments/archive/exp168/code/compute.py transition --source exp168/live/compute
```

Pass the live compute path to analysis as above. Review preview figures separately from the historical article.

To run automated checks:

```sh
uv run pytest experiments/archive/exp168/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `dataset.py` — input preparation and encoding.
3. `compute.py` — run simulations and save evidence.
4. `analyse.py` — calculate measurements from saved evidence.
5. `custom/plots.py` — preview new figures from an explicit analysis.
6. `../report/` — Demolab Article, evidence manifest and figure restoration.
7. `test.py` — automated checks.
