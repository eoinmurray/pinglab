# Manuscript

[Read the article](../report/index.html). Exp184 assembles the manuscript from
13 pinned historical analyses. It uses no simulations, training or inference.
The article, figures and plotting code are independent of the MDX notes and
the exp180 slide deck. The architecture drawings are illustrative. Original
classifier snapshots and the timing run cited in the manuscript were unavailable.

Run these commands from the repository root.

1. `uv run python experiments/exp184/code/compute.py` records the source IDs and
   metadata hashes from `recipe.py`. Optional `--sources PATH` takes a JSON object
   mapping every listed experiment to a pinned legacy analysis ID. Replacement
   of live compute invalidates live analysis.
2. `uv run python experiments/exp184/code/analyse.py` checks the selection,
   imports measurements and checks classifier snapshot availability, checks the stream grid
   and computes frequency medians. Successful stages replace their own
   `data/live/` outputs. Both require the original historical inputs.
3. `uv run python experiments/exp184/report/figures.py` verifies live evidence,
   redraws the ten figures and updates bound values and
   [fingerprints](../report/assets/evidence.json). Use `--archive NAME` for a
   named snapshot. Review narrative, captions and fixed protocol descriptions
   whenever changing the scientific selection.
4. `uv run pytest experiments/exp184/code/test.py` checks the article and data
   contracts. The live binding check requires the local stages.
5. After equation edits run
   `uv run --project system/tools system/tools/render_math.py experiments/exp184/report/index.html`.
   Check with `uv run python system/tools/check_report.py experiments/exp184/report`.
   Export with `uv run python system/tools/export_report.py experiments/exp184/report --out DEST`
   to a new directory. Reading needs only the export.
