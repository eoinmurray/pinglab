# exp181 — Causal entrainment between two native PING networks

One report, one 2×2 figure: disconnected rhythms, coupled rhythms, the receiver's
response to shifting sender spikes, and replication with disconnected controls.
`report/report.mdx` contains only that figure and its caption.

1. `recipe.py` defines the fixed circuit and protocol. A is exp179's sender A;
   B is its receiver C, renamed. Exact local/sensory matrices come from the pinned
   native snapshot. Scale the original A→receiver projection pattern to 1.28 µS
   mean incoming conductance; its original E→I projection stays zero. Independent
   stationary inputs have A mean 26 Hz and B background 24 Hz. Retain the native
   E/I feedback loops; no sharpened or synthetic periodic sender spikes.
2. `uv run python experiments/exp181/compute.py` reproduces only the 24 figure
   cases: input seeds 188–190, disconnected/connected, native coupling and replay
   shifted by −5/0/+5 ms after 1500 ms. Shifted projection events preserve each
   sender neuron's count in 1500–3000 ms. Reproduction requires simulation
   authorisation. It does not scan or tune parameters.
3. `uv run python experiments/exp181/analyse.py --source COMPUTE_RUN` validates
   the complete fixed comparison and exact replay controls, then measures native
   I-population clocks, locking and paired phase displacement. Peak prominence is
   calibrated before the intervention. Locking requires PLV ≥0.9, phase range
   ≤0.25 cycles, frequency difference ≤1 Hz, and both rhythms in 20–100 Hz.
   Assess capture in 300–1300 and 1900–2800 ms. These are operational criteria,
   not universal thresholds or statistical significance tests.
4. `uv run python experiments/exp181/present.py --source ANALYSIS_RUN` draws only
   `causal-entrainment.{svg,pdf,png}` using the shared theme and exp180's 240-mm,
   16:9 2×2 layout. `numbers.json` supplies the report's caption from the same
   presentation. Phase shifts are timing equivalents modulo one cycle; panel C
   samples actual inhibitory-rate peaks and does not estimate subcycle latency.
5. `uv run pytest experiments/exp181/test.py -q` checks measurement logic without
   simulation. Pingstore retains recordings, bundles, diagrams, native start
   snapshots, source code and timings. Historical exploratory runs remain intact;
   the figure's analysis does not consume their tuning scans.

The displayed circuit and coupling were chosen exploratorily. All six timing
interventions move B's phase by 4.98–5.05 ms, with bitwise unchanged receiver spikes
when disconnected. Seeds 188 and 190 meet uninterrupted capture criteria in both
directions; seed 189 tracks timing but has extra cycles. These are three input
draws in one fixed circuit. The original displayed suite took 277 seconds.

Phase-locking measurements follow the coupled-PING approach of
[Lowet et al. (2017)](https://doi.org/10.7554/eLife.26642); the paired sender-timing
intervention is this experiment's causal test.
