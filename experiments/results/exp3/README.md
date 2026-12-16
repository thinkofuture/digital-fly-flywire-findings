# Experiment 3: DNa02 left/right decision proxy

This is an output-activity proxy in the FlyWire v783 LIF network. It does not simulate a body, legs, ventral nerve cord or closed-loop sensory feedback and is not a measured turn or a validated behavioral choice.

## Biological identity and side convention

- LEFT DNa02: **720575940629327659**.
- RIGHT DNa02: **720575940604737708**.
- Source: [FlyWire annotation release v2.1.0, v783](https://github.com/flyconnectome/flywire_annotations/blob/v2.1.0/supplemental_files/Supplemental_file1_neuron_annotations.tsv), `hemibrain_type=DNa02`, `super_class=descending`, and `side` (soma side). The exact downloaded TSV and extracted `readout_annotation.csv` are retained.
- The upstream `code/paper-phil-drosophila/example.ipynb` contains these same IDs but **reverses their left/right labels** relative to the official annotation. This conflict was resolved using the annotation before any perturbation. The notebook's P9 pair is also reversed in side labels; bilateral equal drive is unaffected by this reversal.
- [Rayshubskiy et al., Neural circuit mechanisms for steering control in walking Drosophila](https://elifesciences.org/articles/102230) reports steering-related right-left differences in DNa02 firing rates and describes excitatory/inhibitory pathways supporting opponent steering signals.
- [Yang et al., Fine-grained descending control of steering in walking Drosophila](https://doi.org/10.1016/j.cell.2024.08.033) reports ipsiversive relationships for DNa02 using soma-side convention, including unilateral perturbation experiments.

These sources motivate the readout identity and sign. They do not validate this model's numerical spike-count rule as actual behavior.

## Fixed rule and input-only pilots

`protocol.json` records the rule before input pilots or perturbations: count DNa02 spikes in **[0,500) ms after a 100 ms burn-in checkpoint**. Let D=L−R, T=L+R. LEFT if D >= max(2, 0.05T); RIGHT if −D >= max(2, 0.05T); otherwise UNDECIDED. The decision is evaluated at **500 ms**, not an inferred reaction time. Only LEFT↔RIGHT counts as a flip. UNDECIDED transitions are separate.

Input-pilot acceptance: both sides at least 5 spikes, a definite choice, and |D|/T <=0.20. The rule was never adjusted based on perturbations. `pilot_summary.csv` recalculates every pilot from raw spikes using the final authoritative side convention (early raw log labels used notebook sides and are superseded).

Sensory candidates came from the upstream notebook. Its nominal bilateral JO list had 209/209 cells annotated left: that exploratory pilot is excluded regardless of its result. The sugar list likewise contains only annotated left cells and was not used as bilateral drive. Or56a and LC4 pilots deterministically selected equal counts per annotated side, using sorted root IDs, but failed the output acceptance gate. Input-only pilots also varied the common P9 drive rate. The first qualifying candidate was **p9_220**: LEFT 13 and RIGHT 16, D=−3, |D|/T=0.103448, hence RIGHT.

The selected input is equal **220 Hz independent Poisson drive to both P9/DNp09 cells**, IDs 720575940635872101 (left) and 720575940627652358 (right), reusing the notebook's P9 stimulation design. This is symmetric command-neuron stimulation, **not a calibrated physical sensory scene**. The two sides have equal input statistics, not identical Poisson trains; every baseline/perturbed fork uses the exact same restored realization. Neither DNa02 readout is directly driven. Equal drive does not assume a symmetric anatomical connectome or prove bistability.

## Snapshots and interventions

Uses the existing native arm64 `fly-brain-mac` environment, Brian2 2.8.0.4 Cython CPU runtime. Experiment 2's `Experiment`, snapshot validation, spike comparison and process-local random-buffer snapshot correction are reused by importing `initial_state_sensitivity.py`. Installed packages and LIF parameters remain unchanged. C++ standalone lacks full store/restore; this experiment therefore uses the same CPU runtime snapshot approach as Experiment 2.

A **new full snapshot** is required because the input differs from Experiment 2 sugar drive. It stores network state, delayed spike queue, clocks and Brian2/NumPy RNG; Python random state is saved separately. The uninterrupted continuation and two complete restores must have exactly equal spike events, all 51 population v/g samples and final RNG contents, before any sweep. `snapshot_validation.json` records these assertions and disk snapshot hash.

All trials restore the identical snapshot, then change only one membrane voltage by ±0.1, ±0.01, ±0.001 or ±0.0001 mV. Direct input targets and readouts are excluded; voltage margin exceeds 0.1 mV, and every trial asserts no immediate threshold crossing. Final RNG content must match baseline in every artificial-perturbation trial. All continuations last 500 ms, seed 783, dt 0.1 ms.

Targets were fixed before perturbation: all 30 eligible Experiment 2 neurons, plus 10 additional cells ranked by spike count in the **unperturbed new-input baseline** (ties by neuron index). Experiment 2 sensitive group: 22 cells whose maximum unmatched events exceeded 14. Low-impact/insensitive control: 8 cells with at most 14 unmatched events across all 10 Experiment 2 deltas, including 3 with exactly zero. This is a descriptive prior-context label, not an assertion of intrinsic insensitivity. Most Experiment 2 targets are inactive under the new input; baseline counts are recorded in `selected_neurons.csv`.

Thus there are **40×8=320 voltage conditions**, with 64 prior-insensitive control conditions among them. Twenty further controls restore the snapshot with no voltage change and replace the continuation random seed with 784–803. Input statistics remain identical while the subsequent realization changes. These controls provide empirical fractions at this one checkpoint; they do not estimate population-wide probabilities or independent biological replication.

## Metrics and delayed cases

`trial_summary.csv` includes baseline/perturbed choices and L/R counts, strict choice flip, UNDECIDED transitions, fixed decision time, full-brain spike differences, target count difference, first neural divergence and first changed spike event in the output cell opposite to baseline choice. The last metric means an observed change in the opposite **DNa02 output**, not a traced causal route through every upstream neuron.

Events are compared as `(neuron, 0.1 ms tick)`; shifting one spike counts as two unmatched events. First-divergence fields are null if no difference occurs within the observation window. Rate correlations include the whole neuron universe, as in Experiment 2.

The predeclared delayed-case screen requires a strict choice flip, unchanged target total spike count, no target event difference before 10 ms, first opposite-output event difference at or after 20 ms, and no initial threshold crossing. This identifies delayed propagation candidates, not a mechanistic proof of the intervening path.

`divergence_over_time.csv` has 10 ms bins and both DNa02 output counts, alongside full-brain event and sampled state distances. Raw spikes for baseline, both validation forks, all 320 voltage conditions and 20 controls are retained in `spikes/`. Population sampling and distance definitions are inherited from Experiment 2.

Plots use empirical fractions, pooling positive and negative perturbations at each magnitude. The activity plot prefers LEFT→RIGHT if available; otherwise it explicitly labels the observed flip direction, or states that no flip was found. No flipped case is fabricated when absent.

## Reproduction

From `<REPO_ROOT>`, with the existing environment:

```bash
~/miniforge3/envs/fly-brain-mac/bin/python -u experiments/decision_flip_test.py --run p9_220 > experiments/logs/exp3/run.log 2>&1
# Regenerate comparisons summary and plots from completed files:
~/miniforge3/envs/fly-brain-mac/bin/python experiments/decision_flip_test.py --analyze-only
# Reproduce an input pilot (formal results unaffected):
~/miniforge3/envs/fly-brain-mac/bin/python experiments/decision_flip_test.py --pilot p9_220
```

No installation or connectome download occurs. Annotation TSV is already saved locally. A run recreates and verifies the same selected-input snapshot and overwrites exp3 simulation outputs. The final `summary.json` is produced only after all conditions finish. The preserved rejected JO pilot used an earlier permissive input loader; the current script correctly rejects that unilateral group.

Key files: `protocol.json`, `frozen_design.json`, `pilot_summary.csv`, `selected_neurons.csv`, `trial_summary.csv`, `choice_flip_cases.csv`, `noise_control.csv`, `divergence_over_time.csv`, `typical_cases.csv`, `neuron_flip_rates.csv`, `summary.json`, `snapshot_validation.json`, `brain_snapshot.pkl`, `run_metadata.json`, and the three PNG plots.

## Completed observations

320/320 voltage conditions and 20/20 changed-seed controls completed. All 320 artificial perturbations had RIGHT output, LEFT=13 and RIGHT=16, without UNDECIDED cases or threshold crossings. Choice flips: 0/320. Prior-insensitive controls: 0/64, including strict zero-effect Experiment 2 controls 0/24. Changed-seed controls: 0/20 flips, with varying L/R counts but all RIGHT. Thirteen voltage conditions changed spike events, all without changing per-neuron total counts or the decision proxy. No delayed choice flip was found. `choice_flip_cases.csv` deliberately contains a header and zero data rows. `typical_cases.csv` therefore lists the three largest neural-event changes without a choice flip. `most_sensitive` is empty because all neurons tie at zero choice-flip fraction.

`output_verification.json` records independent rereading of all 340 trial parquet files, both identical forks, recomputation of choices and event mismatches, 17,000 timeline rows, and verification of the frozen protocol and full snapshot hashes.
