# Initial-state sensitivity: experiment 2

Run in the existing environment, from the project root:

```bash
~/miniforge3/envs/fly-brain-mac/bin/python -u experiments/initial_state_sensitivity.py > experiments/logs/exp2/run.log 2>&1
# Only snapshot verification:
~/miniforge3/envs/fly-brain-mac/bin/python -u experiments/initial_state_sensitivity.py --validate-only
# Existing trial files -> regenerate figures and summary:
~/miniforge3/envs/fly-brain-mac/bin/python experiments/initial_state_sensitivity.py --analyze-only
```

The main run recreates a deterministic 100 ms burn-in checkpoint, validates it, and runs all conditions. It does not install packages or download data. Existing exp2 results are updated. `summary.json` is written only after all 300 perturbations finish; inspect its `success` and trial count, not partially written CSV files during execution.

## Model and checkpoint

Same 138,639-neuron / 15,091,983-connection v783 network, original upstream LIF equations, 0.1 ms timestep, 21 sugar GRN PoissonInputs at 200 Hz, seed 783. Python, NumPy and Brian2 RNGs are controlled. Every continuation starts at the same 100 ms checkpoint and advances exactly 500 ms. All displayed times are relative to the checkpoint.

Brian2 C++ standalone does not implement `Network.store/restore` in installed version 2.8.0.4 (`devices/cpp_standalone/device.py`). This experiment uses the **same installed environment**, with Brian2's **Cython-compiled CPU runtime**, which supports full synaptic queue restoration; no model parameters or installed package files were edited.

`brain_snapshot.pkl` is an official Network.store internal-state snapshot (about 250 MB), including v, g, refractory state / lastspike, all synaptic state/connectivity, pending spike queue, clocks, monitors and RNG. Equations and object construction come from the experiment script and upstream model, as required by Brian2's snapshot format. `python_random_snapshot.pkl` separately preserves Python's built-in random state, which Brian2 does not store. Trial forks use sequential complete restores of this checkpoint, avoiding concurrent full-brain RAM duplication.

### RNG snapshot correction

Installed Brian2 2.8.0.4 `RuntimeDevice.get_random_state` serializes raw pointers to Cython uniform/normal buffers. Cython `_rand` frees/refills buffers every 20,000 draws, so restoring a stale pointer loses the actual buffered draws and can corrupt memory. The first full-brain restore crashed in macOS memory deallocation; it did not proceed to formal trials. `experiments/logs/exp2/snapshot_validation_failed_original_rng.log` preserves that attempt.

`install_complete_rng_snapshot()` in the experiment script applies a process-local correction: serialize buffer contents and cursor plus NumPy RNG state; on restore, copy into the current live allocation, never restore the old address. Empty/exhausted buffers are normalized because the next draw refills them. The RNG algorithm and input generation code are unchanged. Installed environment files remain unchanged. Checkpoint use from another process requires installing this same local correction before restoring.

A runnable self-check serializes a mid-buffer snapshot and compares 30,000 subsequent uniform and normal draws exactly (crossing the 20,000-draw buffer boundary). Full-brain validation compares (1) uninterrupted continuation, (2) disk checkpoint restore, (3) second checkpoint restore. All spike events, all 51 sampled whole-population v/g arrays, and final RNG contents must be exactly equal before any formal perturbation trial begins. See `rng_buffer_selfcheck.json` and `snapshot_validation.json`.

## Selection and interventions

`selected_neurons.csv` selects 30 neurons using **burn-in activity only**, before inspecting intervention outcomes. Exclude direct Poisson input targets, neurons in refractory state at the checkpoint, and neurons with threshold margin less than 1 mV. Rank eligible active neurons by burn-in spike count, tie-break on index, split into three activity terciles, and choose 10 rank-spaced neurons per tercile. Low group has 1–2 burn-in spikes, medium 2–4, high 4–14. Groups can overlap in count at tied tercile boundaries. Never-active neurons were not sampled; this is a targeted screen of the active subnetwork, not a random sample of all 138,639 neurons.

Each target receives exactly one voltage change: ±1, ±0.1, ±0.01, ±0.001, ±0.0001 mV. Other neuron states, g, refractory variables, weights, queued events and RNG contents are restored unchanged. Initial threshold crossing is checked explicitly and should be false for all 300 trials due to selection. Actual floating-point voltage changes are recorded. All voltage-perturbation trials assert final RNG contents equal baseline: the same input RNG sequence was consumed. External drive configuration and simulation scheduling are unchanged.

Noise controls restore the same checkpoint without voltage change, then replace the continuation seed with 784, 785 or 786. They retain the original pending events and network state while changing subsequent stochastic input.

## Definitions (fixed before examining results)

- **Spike event**: `(neuron index, 0.1 ms tick)`. A shifted spike contributes two unmatched events: its missing old time and additional new time.
- **First divergence**: first time with unequal event sets. Blank / JSON null means no difference within 500 ms; it is censored, not a 500 ms event.
- **Jaccard**: active-neuron intersection / union over all 500 ms.
- **Firing-rate correlation**: Pearson correlation over the complete neuron universe; also reported over active union. Duration is fixed, so counts and rates have the same correlation.
- **Marked divergence**: cumulative unmatched spike events >=1% of baseline spikes (minimum 10), AND >=10 affected non-target neurons. This is an explicit reporting criterion, not a universal scientific boundary.
- **Divergence over time**: non-overlapping 10 ms bins, including per-neuron count L1, unmatched events, and cumulative unmatched events. A cumulative metric cannot decrease even when later activity recovers; use the window metric for recovery.
- **Population state distance**: full-neuron voltage RMS/L2/max and g RMS, plus combined L2 `sqrt(sum(dv^2)+sum(dg^2))`, in mV (g is a voltage-valued synaptic drive in this model). Baseline full arrays are saved at 0,10,...,500 ms; trial arrays are compared online and discarded. `max_state_amplification` divides maximum sampled combined L2 by actual initial |delta V|. Peaks between sample times may be missed.
- **No spike effect**: exact spike equality across all 500 ms. Small residual voltage differences can still exist; see state-distance columns.
- **Activity recovery**: there was an earlier spike-event difference, but zero unmatched events during the final 100 ms. This is finite-window activity resynchronization, not a guarantee about future behavior or all internal state.
- **Near state recovery**: activity recovery plus final max absolute voltage difference <1e-6 mV and g RMS difference <1e-6 mV.
- **Delayed downstream case**: first non-target event difference >=20 ms, and target's first changed spike >=10 ms (or no target event difference). Exact times are provided; this is a screening label.

## Files

- `trial_summary.csv`: 300 per-intervention records.
- `noise_control.csv`: 3 changed-seed controls.
- `divergence_over_time.csv`: 50 windows for each intervention and each noise control; 15,150 rows expected.
- `spikes/*.parquet`: baseline, both unperturbed validation forks, each perturbation and control, with neuron_index, flywire_id and time_ms.
- `burnin_neurons.parquet`, `selected_neurons.csv`: selection evidence and snapshot neuron values.
- `baseline_population_samples.npz`: compressed 51-sample v/g reference.
- `summary.json`, `typical_cases.csv`: aggregate results and representative cases.
- `divergence_over_time.png`, `delta_v_vs_final_divergence.png`, `delta_v_vs_first_divergence.png`, `neuron_sensitivity.png`: basic plots. The “final divergence” plot reports cumulative event mismatch over the complete 500 ms, not endpoint membrane distance; endpoint state distance is separately available in CSV.
- `run_metadata.json`: backend, versions, parameters, durations, selection rule, runtime and peak RSS.

All conclusions refer to this checkpoint, selected targets, parameter set and finite continuation window. No inference about chaos is made.
