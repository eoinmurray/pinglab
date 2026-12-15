# Manuscript figures

Redraw the manuscript figures, exp173's inhibitory-pool comparison and exp174's
decision-budget comparison from
explicit scientific analysis runs and recorded spikes. No simulation, training or upstream rendered figures are used by exp180.
Parent exp025 owns the trained baseline diagnostics; parent exp171 owns the
matched artificial-I replay and diagnostics. `report/report.mdx` is a five-slide report at
`/exp180`, four panels per slide.
The manuscript note consumes this experiment's presentation for every figure,
streaming accuracy value and retained native-parameter evidence.

1. Import coordinates: `uv run python experiments/exp180/analyse.py`.
   `recipe.py` pins sixteen source analyses. `--sources PATH` accepts a JSON mapping
   with all sixteen experiment IDs and explicit analysis IDs; `--run-id` accepts a
   reserved identity. Recorded compute inputs supply the required spike arrays.
2. Draw figures: `uv run python experiments/exp180/present.py --source RUN_ID`.
   The required source is an exp180 analysis run. Outputs are twenty-three SVG/PDF/PNG
   figures, four freshly drawn model schematics, and `numbers.json` with source
   provenance and individual plotting timings. No upstream presentation is read.
3. Check without simulation: `uv run pytest experiments/exp180/test.py`.

The imported coordinates and arrays are retained in the analysis run, so plotting
does not reopen upstream data. Undefined historical autocorrelations retain NaN
markers. Missing historical native parameter snapshots are recorded explicitly
and remain unavailable; recipe defaults never replace them. The diagrams are
illustrations of the documented models, not reconstructed historical bundles.

Panel designs adapt the original plotting definitions into code owned by this
experiment. Rasters use dots, I above E, and the shared paper theme. Figure 10's
I/E panels are B/C; the manuscript's references and caption follow that ordering.

The opening slide combines trained TR01 rasters and hidden-loop diagrams,
recorded spectra, a frozen digit-zero input-rate sweep, the timestep comparison,
validation learning and the matched artificial-I test frontier. TR01 curves
average three seeds; artificial-I learning uses seed 42 and ten additional epochs
after TR02 epoch 50. The frontier uses seed 42, without SEM. The standalone
`results_compound` export retains the manuscript note’s original six-panel layout.

The ten slides use row-major 2×2 grids, retaining all 39 plot units in order.
Every plot heading includes its explicit figure/panel ID: Fig1A–D through
Fig9A–D, then Fig10A–C. The streaming example remains one composite plot.
The final grid cell remains empty. Captions identify the distinct protocols.
Legacy exports remain available for the manuscript note.

All slide figures use the same fixed 240 × 190 mm canvas and 11-pt bold plot
headings. The shared viewer fits complete figures to the window; full captions
are available through Figure details and source images open when clicked.

The opening figure merges the former Figures 1 and 3. Parent exp025 supplies
A/B, their spectra and input-rate curves; parent exp171 supplies the corrected
C raster, its spectrum and input-rate curve. A–C share digit-zero test image 3
and exactly the same 25-Hz sensory spike train. D contains three E-population spectra labelled A/B/C; E and F separately show
E and biological-I rates, with the same three condition colours and rate scale.
The third row contains learning (G), test accuracy/activity (H), and timestep (I). Private inhibition is calibrated separately from the TR02 teacher at each
paired sensory-rate draw; the 25-Hz setting supplies C’s raster. All diagnostics are single-image/seed-42.
The artificial-I training, frontier and timestep protocols remain identified.
