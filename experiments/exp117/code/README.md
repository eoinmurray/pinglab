# Mean-Field Hopf Bifurcation in PING networks

Locate the stability crossing in a four-state mean-field model and compare increasing and decreasing current ramps. The original exp117-r023-compute records the historical v3 solver. Analysis accepts those settings. New computation uses the native SNNLab v4 recipe and should be compared with the historical calculation before revising claims.

## Workflow

Run from the repository root. Only run compute with explicit authorisation.

1. `uv run python experiments/exp117/code/compute.py` replaces live compute and invalidates the previous analysis on success.
2. `uv run python experiments/exp117/code/analyse.py` measures saved live evidence without simulation.
3. `uv run python experiments/exp117/report/figures.py` renders the slides’ SVG, PDF and PNG figures from verified analysis. Pass `--archive NAME` to select a named snapshot. Review the text against the selected evidence after changing runs.
4. `uv run python .demolab/tools/check_report.py experiments/exp117/report` checks the offline report.

Keep the named input archives read-only. Exp180 still pins the original sources.
