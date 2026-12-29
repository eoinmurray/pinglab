# Exp180 after the exp022 training rerun

Exp022 now exports `exp022.recipe/v13` with 81 base models and 21
artificial-inhibition students. **Exp180 still needs the changes below
before it can use v13.** Preserve the v9, v10 and archived readers for
the existing figures. The comparison uses the six seed-42 TR-02 students.
Keep TR-01 students and other seeds separate from that comparison.

## Resolve shared controls before inference

1. Verify the complete v13 bank. Expect 102 physical models, including
   21 students, and nine entries in
   `bank.details["execution"]["configuration"]["shared_controls"]`.
   Earlier v12 banks have 123 models and separate controls. Never apply
   v13 mappings to historical evidence.
2. Keep the requested sweep label in the analysis. Resolve it once to the
   actual source before opening the folder. For example, TR-04 at 0.1 ms
   and seed 42 requests `ping__dt0p1__seed42`. The same unpenalised TR-02
   PING source supplies TR-03 at 6 ms and TR-05 frozen recurrence.

   ```python
   requested = "ping__dt0p1__seed42"
   controls = bank.details["execution"]["configuration"]["shared_controls"]
   source = controls.get(requested, requested)
   assert source == "ping__off__seed42"
   directory = bank.unit(source)
   ```

3. In frequency, participation, timestep and recurrent learning, verify the
   source identity, settings, seed, weight role and digest. Record both names.
   Reject missing, chained, cross-seed or inconsistent mappings. Each
   comparison retains three seeds. Shared baselines cannot count as new
   independent replicates across sweeps.
4. Remove TR-07 from the v13 baseline contract and history checks. Preserve
   TR-02 inference that scales trained weights. Scaling at inference and
   varying initial weights during training are separate interventions.
5. Test all nine mappings, a direct lookup and invalid mappings before
   replacing any evidence. The following steps remain future exp180 work.

## Read the three-file model folders

1. **Select the complete bank.** In [selection](code/custom/selection.py)
   call [verify_training_stage](../exp022/code/evidence.py) on the
   compute recording. Require production settings and highest precision.
   Check the three validation draws, split hashes and all 21 parent pairs.
   The new `compute/run.json` (`exp022.run/v1`) has one `models` index
   with a `path` per entry and optional Slurm provenance. The recording
   reader exposes these paths through `bank.details["unit_paths"]`,
   `bank.unit(name)` and `bank.unit("students", name)`. Enumerate the index
   and read each base or student configuration from its own `config.json`.
   Only shared settings remain under `execution.configuration`. Remove
   assumptions about `cells`, `students` and `student_executions` in the
   v13 selection path. Its fingerprint now uses the merged `run.json`
   after verifying the payload. Older banks keep their original hashes.
2. **Read configuration and history.** Use `identity.model` to distinguish
   COBA and PING, which share the same training implementation. Read
   `settings`, `network`, `dataset`, `execution.precision` and `validation`.
   Use `read_model_history(directory, config)` for the training curves in
   [dataset](code/dataset.py), baseline, frequency, timestep, recurrent
   learning, loop strength, insertion/deletion and streams. Replace training
   `metrics.json`, JSONL and `native-metrics.json` lookups. Keep exp180's own
   inference results separate. The CSV records `epoch`, `train_loss`,
   `val_loss` (cross-entropy without the penalty), `val_accuracy_pct`
   (already a percentage), `val_e_hz`, `val_i_hz` and `grad_norm`. Base epochs
   run from 1 to 50. Students include epoch 0 through 10 and leave training
   loss, inhibitory rate and gradient norm blank. Preserve these as missing.
   Read selected accuracy at `checkpoints.best_validation.epoch`. Selection
   minimises validation loss, breaking ties by accuracy then earlier epoch.
3. **Load the requested weight role.** Adapt [checkpoints](code/custom/checkpoints.py)
   and [inference](code/custom/inference.py) to use
   `read_model_weights(directory, config)[role]` from the same shared library.
   This checks `weights_sha256` for the entire file and
   `checkpoints[role].sha256` for each set of tensors. Record the role, epoch
   and tensor digest in exp180. A file hash alone cannot identify the role.
   Update direct PyTorch loads and filename checks in baseline, timestep,
   recurrent learning, insertion/deletion, replay jitter, decay, decision
   budget and pool size. Remove assumptions about `weights.pth`,
   `weights_final.pth` and native training checkpoints on the v13 path.
   Preserve each task's role. Deployment performance uses `best_validation`
   and endpoint dynamics use `final_epoch`.
4. **Rebuild the networks.** The portable bank contains no SNNLab bundles
   or snapshots. Rebuild the training definitions using exp180's own
   builders or shared code. Check them against `network.graph_digest` and
   `network.teacher_graph_digest` before adding inference outputs. Check
   dimensions, FP32 dtype, readout, timing and refractory settings. Preserve
   TR-06 spike counts and the 199.8 ms realised duration at 0.3 and 0.6 ms.
   Record the actual inference graph and loaded parameters in exp180.
5. **Reconstruct the student inputs.** Check `parents.ping` and
   `parents.coba` against the same TR, target and seed at epoch 50 using
   the parent role hashes. For the frozen teacher, take the PING
   `final_epoch` weights, replace negative entries with zero and map
   `W_ff.0`, `W_ff.1`, `W_ei.1`, `W_ie.1` to `input_to_E.weight`,
   `readout_projection.weight`, `E_to_I.weight`, `I_to_E.weight`, respectively.
   The other two base matrices are zero placeholders. For the initial
   student use the COBA parent with the same mapping and add
   `artificial_to_E.weight` filled with ones of shape `(1, n_e)`.
   Trained student weights already use all five native names.
6. **Adapt artificial-inhibition staging.** In
   [prepare_test_inputs](code/custom/artificial/analyse.py) and
   [student compute](code/custom/artificial/compute.py), replace copies of
   `teacher.bundle`, `network.bundle`, `teacher/start`, `best.checkpoint`
   and `final.checkpoint` with the verified graph definitions and role
   tensors. The matched-image comparison uses `best_validation`, which
   can be epoch 0. The 1,000-image test and decision budget use
   `final_epoch` at epoch 10. Derive completed updates from the epoch and
   `execution.updates_per_epoch`. The TR-02 endpoint has 250 updates.
   Update `selected-checkpoint-source.json` and the decision-budget checks
   to use this provenance. The native checkpoint manifest and
   `tensors.npz` hash are unavailable in v13.
   Read `calibration` as a training summary only. Generate the per-image
   teacher conductances and Poisson parameters for exp180's test inputs.
   Use the moment-matched Poisson path and the recorded device encoder
   settings. Skip the old calibration cache and count-matching options
   (`target_events_per_source`, `timing_bisections`, `bracket_attempts`).
   The fit is analytic and uses no separate calibration seed. Neither
   the working bank nor the portable export retains rows for replay.

## Inference to run in exp180

1. **Generate the Figure 3 recordings during [baseline compute](code/custom/baseline/compute.py).**
   Load the seed-42 TR-01 PING and COBA **final** weights (epoch 50).
   Present the first zero in the official MNIST test set for 200 ms at
   0.1 ms per step. Generate the 25 Hz input once with encoder seed 42
   and use the same spike train for both models. Keep the existing encoder
   stream for the other rates. Record the actual stimulus, image index,
   encoder settings, checkpoint identities and precision in exp180 compute.
2. **Record spikes and counts together.** Capture excitatory and inhibitory
   spikes at 25 Hz in the same execution that measures the rate response.
   Verify per-neuron counts against that recording. Update the
   [baseline reader](code/custom/baseline/full_mnist_baseline.py) and
   [analysis](code/custom/baseline/analyse.py) to derive rasters and spectra
   from exp180's saved recordings. Keep training curves from exp022.
   Analysis and plotting must work without running inference again.
3. **Preserve matched artificial inhibition.** Pass the saved baseline
   stimulus to [the matched-input computation](code/custom/artificial/compute.py).
   Check its hash, image and rate ordering. Set the test draw in exp180
   independently of any archived training-set draw.
4. **Replace TR-02 probe metadata lookups.** In
   [decision budget](code/custom/decision_budget/compute.py) and
   [pool size](code/custom/pool_size/compute.py), verify the no-penalty
   seed-42 checkpoints against training records. Read timestep, presentation
   duration and refractory settings from the saved training configurations
   and verify them against the network definitions.
5. **Recover the final fixed-image measurements.** Generate a separate
   25 Hz input for the first official MNIST test zero, using encoder seed
   **0** for 200 ms at 0.1 ms per step. Figure 3 uses seed 42. Save the
   seed-0 stimulus once and present it to the epoch-50 checkpoints below.
   The bank has no per-epoch reference rates or rhythmicity trajectory.
   1. For [TR-05 recurrent learning](code/custom/recurrent_learning/analyse.py),
      record excitatory spikes for all four conditions and three model seeds.
      Compute Figure 4B contrast with `snnlab.analysis.rhythmicity_metrics`.
      Update the [history reader](code/custom/recurrent_learning/evidence.py)
      to accept validation-only rates in v13. Preserve undefined contrasts as
      null with a reason, count genuine zeros and report measurable seeds out
      of three. Show a mean for at least one measurement and a standard error
      for at least two. Accuracy and rates still use all three seeds.
   2. For [TR-02 insertion/deletion](code/custom/insertion_deletion/analyse.py),
      derive the reference excitatory rate for all 36 PING and COBA parents
      from their spike counts. Use these rates in `baseline_rows`. Reject
      missing measurements instead of silently assigning zero. Keep the
      separate test-set baseline for relative perturbations.
6. **Test both layouts.** Cover v13 selection without probes, missing or
   swapped roles, epoch-zero selection, wrong parents, graph mismatches,
   missing CSV values, stimulus mismatches, spike-count reconciliation
   and offline reanalysis. Test missing and undefined reference measurements
   separately. Check that earlier banks still use their original recordings.
   Keep highest precision throughout.

## Once the bank is available

1. Transfer the complete `experiments/exp022/data/live/compute/` directory.
   Compare the SHA-256 of `run.json` with `run_sha256` in the CSD3
   publication receipt and verify the bank. This directory contains all
   the exp022 files needed by exp180. Preserve the current exp180 evidence
   and all five figure grids.
2. Follow the [execution guide](code/README.md#scientific-execution) to
   preview the tasks, then run authorised compute and analysis. Keep new
   inference evidence in exp180's own `data/live/compute/`.
3. Render into a separate comparison directory. Compare all five grids
   and their underlying measurements with the originals. Judge whether
   the scientific conclusions hold, allowing individual spikes to differ.
   Reserve the historical-input control for a change in conclusions.
