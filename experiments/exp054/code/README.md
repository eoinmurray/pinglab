# Rhythmicity and Robustness in PING networks

Compare a reciprocal coupling grid with private and shared input controls. The imported recordings are from exp054-r015-compute. The full grid uses 136 distinct probes. PINGLAB_DEVICE selects the execution device. PINGLAB_SMOKE=1 selects a reduced grid for development and would replace the full workspace. The report requires the complete grid.

## Workflow

Run from the repository root. Only run compute with explicit authorisation.

1. `uv run python experiments/exp054/code/compute.py` replaces live compute and invalidates the previous analysis on success.
2. `uv run python experiments/exp054/code/analyse.py` measures saved live evidence without simulation.
3. `uv run python experiments/exp054/report/figures.py` renders the slides’ SVG, PDF and PNG figures from verified analysis. Pass `--archive NAME` to select a named snapshot. Review the text against the selected evidence after changing runs.
4. `uv run python ~/demolab/demolab/tools/check_report.py experiments/exp054/report` checks the offline report.

Keep numbered inputs read-only. Exp180 still pins the original sources.
