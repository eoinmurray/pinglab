# exp179 — Gamma Entrainment and Selection

The report centres on a count-matched coherence rescue and a direct intervention
on C's captured inhibitory clock. The original intact-PING, artificial-inhibition
and sender-scrambled delay sweeps remain as controls. Primary dominance readouts
use fixed 50-ms bins; the former cycle fraction is retained only as a diagnostic
because its 15-ms peak rule censors fast control activity.

1. `recipe.py` owns network definitions and the causal protocol, count-preserving
   event construction, refractory enforcement and derived graph authentication.
2. `compute.py import-causal --archive ARCHIVE --source ORIGINAL_ANALYSIS` imports
   investigated evidence into an immutable Pingstore run, retains native snapshots,
   and regenerates all distinct published sender trains before accepting them.
3. `compute.py causal --source CAUSAL_IMPORT --cases CASE_ID ...` reproduces selected
   interventions using only retained Pingstore graphs, matrices, count references
   and recorded protocol settings. Every output must match the imported spikes
   exactly. This creates a verification run, not a replacement for the complete
   evidence archive.
4. `analyse.py --causal --source CAUSAL_IMPORT` recomputes spatial fits, time-bin
   dominance, rates and unwrapped clock drift from the retained raw recordings.
5. `present.py --source CAUSAL_ANALYSIS` renders the three-panel findings summary, supporting figures and six
   native architecture diagrams. The appendix reads retained NPZ weight arrays
   through the selected lineage; it does not treat stale initializers as weights.
6. `uv run pytest experiments/exp179/test.py -q` runs focused non-simulating checks.

Typical commands:

```sh
uv run python experiments/exp179/analyse.py --causal --source CAUSAL_IMPORT
uv run python experiments/exp179/present.py --source CAUSAL_ANALYSIS
uv run python experiments/exp179/compute.py causal --source CAUSAL_IMPORT --cases CASE_ID
```

The selected causal comparison uses 45-Hz replayed events, κ=64, B envelope lag
5.5 ms, and a 7.5-ms inhibitory shift inside 300–1900 ms. Exact per-neuron counts
are retained in 0–250, 250–1200, 1200–2300 and 2300–2400 ms; replayed senders obey
a 3-ms refractory interval. Input draws 188/189/190 share one matrix set. The two
supplementary gain controls explicitly rescale I→E; main causal pairs keep the
original matrices. Artificial inhibition retains its original calibration.

The sharp-volley probe is a controlled intervention, not an unchanged replay of
the original A/B dynamics. Do not equate rhythmic output with causal selection,
or treat input draws as independent network initialisations. Full methods and
limitations are in `report/report.mdx`; exact provenance remains in each run.
Historical delay commands require their explicit saved source IDs. Simulations
require execution authorisation; analysis and presentation do not simulate.
