# EI Networks trained on MNIST

TR-01 to TR-07 train 102 models over seeds 42–44 and record 34 fixed-image probes. TR-08 adapts six seed-42 COBA students using the corresponding final TR-02 checkpoints and frozen PING teachers. Validation selects checkpoints by cross-entropy. The original source bank is exp022-r039-compute and the six adaptations are exp022-r171047-compute through exp022-r171052-compute. The bank retains older namespaced records for provenance. Only registered cells enter the analysis.

## Workflow

Run from the repository root. Only run compute with explicit authorisation.

1. `uv run python experiments/exp022/code/compute.py` replaces live compute and invalidates the previous analysis on success.
2. For the Figure 8 diagnostic, `uv run python experiments/exp022/code/compute.py --probe-student-zero` retains the bank and adds a CPU replay of the first validation zero at the selected no-penalty student checkpoint. This requires inference permission.
3. `uv run python experiments/exp022/code/analyse.py` measures saved live evidence without simulation.
4. `uv run python experiments/exp022/report/figures.py` renders the slides’ SVG, PDF and PNG figures from verified analysis. Pass `--archive NAME` to select a named snapshot. Review the text against the selected evidence after changing runs.
5. `uv run python ~/demolab/demolab/tools/check_report.py experiments/exp022/report` checks the offline report.

Keep numbered inputs read-only. Exp180 still pins the original sources.

The default compute stage trains sequentially. Set `SNNLAB_DEVICE` and
`PINGLAB_DATASET_CACHE` for the device and MNIST cache. For parallel training,
see `custom/hpc.py --help`. The collector validates all 102 cells and runs
the six adaptations before publishing a single live workspace.
