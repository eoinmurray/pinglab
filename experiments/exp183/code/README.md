# Exp183 — Input correlation and gamma entrainment

The slides compare two trained PING networks as excitatory cells share more
pixel spikes within each network. The networks receive independent streams.

Run from the Pinglab root to check the saved evidence and redraw the slides.

```sh
uv run python -m pytest -q experiments/exp183/code/test.py
uv run python experiments/exp183/report/figures.py
```

The report reads `data/live/analyse/export/` and verifies both Pingstore stages.
Keep the entire Git-ignored `data/live/` directory with the checkout.
The stage records document an import of saved results. Their timestamps refer
to the import. The compute export contains trial results, not full recordings.
The redraw needs neither a simulation nor scratch files.

1. Figure 1 uses the cited Lowet image in `report/assets/figures/lowet.png`.
2. Figure 2 uses `deck_network.json` and `pixels.npy`.
3. Figures 3 and 6 use the `deck_weak` and `deck_private` JSON and NPZ pairs.
   These are shared and independent inputs respectively, with seeds 8807 and 8808.
4. Figures 4 and 5 use `deck_inputs.npz` for receptive fields, input correlations
   and weighted spikes in 5 ms bins.
5. Figures 7 and 8 use `moderate.csv`, `uniform_cells.csv` and `coupling.csv`.
   The coupling lookup comes from `data/live/compute/export/uniform_trials.csv`.
   The tests compare the fixed-coupling slice and all 1,092 map means with the
   4,368 trial records.

The original trial drivers used the trained network in `recipe.py`, the row
simulators in `compute.py` and the phase and validation functions in `analyse.py`.
These modules are helpers. The saved files support redrawing the slides and
checking the results. Repeating the full simulation sweep also needs the
original input generators and trial drivers outside this directory.
