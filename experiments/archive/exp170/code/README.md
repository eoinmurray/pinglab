# exp170 — COBA with conductance-matched Poisson inhibition

Run one frozen COBA trial with independent private Poisson input to each E neuron.
Rates and constant event amplitudes are fitted once to PING's per-E conductance
mean and variance. Original sensory/readout weights and the fitted private
weights stay frozen. There is no training.

The versioned `poisson_moment_matched_v1` method draws independent Poisson counts
per 0.1-ms bin, including coincident events. It uses the exact stationary moments
of the discrete 6-ms GABA filter with one-step delay. For decay factor
`a = exp(-dt/tau)`, amplitude is `(1+a)*variance/mean`; rate in Hz is
`mean**2*(1-a)/(dt_seconds*(1+a)*variance)`.

Keep 60 ms of inhibition-only prehistory; carry only private conductance and
pending events into fresh neurons at t=0. Match stationary expectations, not
individual random trials: save and report achieved trial mean/SD errors without
conditioning counts, rejecting draws, or rescaling sampled traces. Artificial
rates need not equal PING I rates. Private streams also remove shared
fluctuations, so this single-image COBA/PING comparison does not isolate gamma.
Expected retention remains below 40 MB. Historical fixed-count runs retain their
original generator and validation semantics.

The exp169 control is absent locally. The consolidated
`exp170-r014-compute` record supplies its source ID, digest, control rate and
checkpoint metadata. The exp022 bank supplies both recordings and the weights.
The article preserves the historical fixed-count trial. The current compute
recipe uses Poisson input and must be interpreted separately.

## Archived article

Open [the article](../report/index.html) directly. To restore its figures from
verified local evidence, run `uv run python experiments/archive/exp170/report/figures.py`.
The [manifest](../report/assets/evidence.json) pins the publication archive and
the original figure export. Missing inputs stop restoration.

## New results

Scientific stages replace `data/live/compute` and `data/live/analyse`. A new compute invalidates its prior analysis.
Plot previews go to `.build/figures/exp170/` and leave the article unchanged.

From the repository root, run these stages in order.
Compute runs simulations and requires explicit authorisation.

```sh
uv run python experiments/archive/exp170/code/compute.py
uv run python -c 'from pathlib import Path; import shutil; d=Path("experiments/archive/exp170/data"); shutil.copytree(d/"live", d/"archive"/"control")'
uv run python experiments/archive/exp170/code/compute.py --record-traces exp170/archive/control/compute
uv run python -c 'from pathlib import Path; import shutil; d=Path("experiments/archive/exp170/data"); shutil.copytree(d/"live", d/"archive"/"traces")'
uv run python experiments/archive/exp170/code/analyse.py --source exp170/archive/control/compute
uv run python experiments/archive/exp170/code/custom/plots.py --source exp170/live/analyse --traces exp170/archive/traces/compute
```

Use fresh archive names each time. Historical replay requires the original control and bank inputs.

To run automated checks:

```sh
uv run pytest experiments/archive/exp170/code/test.py -q
```

## Folder guide

1. `recipe.py` — configuration and model definition.
2. `compute.py` — run simulations and save evidence.
3. `analyse.py` — calculate measurements from saved evidence.
4. `custom/plots.py` — preview new figures from an explicit analysis.
5. `custom/` — experiment-specific models, helpers and execution tools.
6. `../report/` — Demolab Article, evidence manifest and figure restoration.
7. `test.py` — automated checks.
