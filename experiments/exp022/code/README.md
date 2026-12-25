# Training PING networks on MNIST

TR-01 to TR-07 use the 102 models and 34 fixed-image probes from the Wilkes bank
(`exp022-r038-compute`), the source for exp180's baseline. The 21 retrained
COBA models and all PING models use a voltage-gradient divisor of 1,000.
TR-08 uses six seed-42 adaptations (`exp022-r171047-compute` through
`exp022-r171052-compute`) from final TR-02 COBA checkpoints with frozen PING
teachers. The previous live selection, based on `exp022-r039-compute`, is
preserved in `data/archive/pre-wilkes-live` with the original TR-08 probes.

The report uses validation cross-entropy to select checkpoints. For Table 1,
read `test_rate_e` and `test_rate_i` from `epochs[best_epoch - 1]` in each
1 Hz TR-02 metrics.json. These legacy fields measure validation activity.
The rates in analyse/results.json describe the final epoch instead.

## Workflow

Run from the repository root. Only run compute with explicit authorisation.

1. `uv run python experiments/exp022/code/compute.py` replaces live compute and invalidates the previous analysis on success.
2. For the Figure 11 diagnostic, `uv run python experiments/exp022/code/compute.py --probe-student-zero` retains the bank and adds a CPU replay of the first validation zero at the selected no-penalty student checkpoint. This requires inference permission.
3. `uv run python experiments/exp022/code/analyse.py` measures saved live evidence without simulation.
4. `uv run python experiments/exp022/report/figures.py` renders the slides’ SVG, PDF and PNG figures from verified analysis. Pass `--archive NAME` to select a named snapshot. Review the text against the selected evidence after changing runs.
5. `uv run python .demolab/tools/check_report.py experiments/exp022/report` checks the offline report.

Keep the named input archives read-only. Exp180 still pins the original sources.

The default compute stage trains sequentially. Set `SNNLAB_DEVICE` and
`PINGLAB_DATASET_CACHE` for the device and MNIST cache. For parallel training,
see `custom/hpc.py --help`. The collector validates all 102 cells and runs
the six adaptations before publishing a single live workspace.
