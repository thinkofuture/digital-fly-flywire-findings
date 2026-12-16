# Full-Chain Number Traceability & Data Audit Table (Exp 1–10b)

- **Generated (UTC)**: `2026-12-11T02:31:52.874013+00:00`
- **Audit Script**: `release/audit/audit_all_experiments.py` (read-only over `experiments/results/` and `data/`)
- **Machine-Readable Manifest**: `release/audit/full_audit_manifest.json`
- **Overall Integrity Status**: **PASS_WITH_DOCUMENTED_METADATA_NOTES**

## 1. Global Integrity & Verification Gates

| Gate | Status | Key Evidence | Source |
|---|---|---|---|
| FlyWire v783 Core Data SHA256 | PASS | 2/2 core files match (`2025_Completeness_783.csv`, `2025_Connectivity_783.parquet`) | `experiments/data.sha256` |
| FlyWire Annotations v2.1.0 & v3.1.0 SHA256 | PASS | v2.1.0 (`30be6c73...`, 139,255 rows) & v3.1.0 (`9a4f8b2f...`, 139,248 rows) match | `data/annotations/manifest.json` |
| PoissonInput Duplicate-Registration Audit | PASS | Exp 3B–7 **NOT AFFECTED** (CLEAN); Exp 8 **CORRECTED**; Exp 9–10b disable `PoissonInput` on continuation (Exp 10b exclusivity asserted) | `experiments/results/poisson_bug_audit.md`, `experiments/results/audit/fixed/poisson_registration_audit.json`, `experiments/results/exp10b/output_verification.json` |
| Brian2 Cython RNG Buffer Self-Check | PASS | **23/23** `rng_buffer_selfcheck.json` files report `exact_equality: true` (30,000 uniform + 30,000 normal draws); Exp 2 SHA256 untouched (`33f25e0d5bab...`) | `experiments/results/**/rng_buffer_selfcheck.json` |

## 2. Known Metadata Inconsistencies & Canonical Ground-Truth Rules

Historical files under `experiments/results/` are **strictly immutable**. The following 3 metadata discrepancies were detected by cross-checking raw CSVs against summary/verification JSONs. All reports, manuscripts, and downstream analyses **MUST** cite the Canonical Ground Truth column below:

| ID | Experiment | Stale / Misleading Metadata Field | Reported Value | Canonical Ground Truth | Ground-Truth Source & Root Cause |
|---|---|---|---|---|---|
| `EXP7-META-001` | Exp 7 | `experiments/results/exp7/prediction_results.json :: exploratory_warning` | `Only six choice-flip rows are available in the primary model...` | **`5`** | experiments/results/exp7/context_features.csv (filtered by model_eligible == True); also confirmed by prediction_results.json :: sample_counts.choice_flip_any == 5 and output_verification.json :: choice_flip_any_count == 5 — Hardcoded warning string in experiments/context_sensitivity_analysis.py:1543 ('Only six choice-flip rows') not updated when primary model positive count was 5 (4 same-direction + 1 reverse-direction). |
| `EXP8-META-001` | Exp 8 | `experiments/results/exp8/output_verification.json & run_metadata.json :: context_pair_count, matched_applied_count` | `{'output_verification.context_pair_count': 1840, 'output_verification.matched_applied_count': 1722, 'run_metadata.verification.context_pair_count': 1840}` | **`{'context_pairs.csv_rows': 928, 'matched_applied_rows': 868, 'prestate_features.csv_rows': 866, 'insensitive_control_rows': 60}`** | experiments/results/exp8/context_pairs.csv (928 deduplicated rows), experiments/results/exp8/prestate_features.csv (866 rows), and experiments/results/exp8/prediction_results.json :: sample_counts — During --analyze-only refresh (experiments/logs/exp8_analyze.log), analyze() deduplicated context_pairs.csv to 928 rows and updated prediction_results.json, but did not overwrite output_verification.json or run_metadata.json (which retained pre-dedup counts 1840 / 1722). |
| `EXP8-META-002` | Exp 8 | `experiments/results/exp8/prediction_results.json :: phenomena_checks.reverse_flip_count` | `7` | **`{'total_flips': 7, 'right_to_left_flips': 4, 'left_to_right_flips': 3}`** | experiments/results/exp8/prestate_features.csv (7 rows with choice_flip == True: 4 RIGHT->LEFT + 3 LEFT->RIGHT) — experiments/matched_context_sensitivity.py:931-940 computes reverse_flip_count as (RIGHT->LEFT).sum() + (LEFT->RIGHT).sum(), i.e., total bidirectional definite flips rather than strictly reverse-direction (LEFT->RIGHT) flips. |

## 3. Experiment-by-Experiment Verified Number Traceability (Exp 1–10b)

### Exp 1: Determinism & Baseline Sugar GRN Perturbation (0.1 s / 1.0 s, C++ standalone) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `a1_total_spikes` | `1700` | `experiments/results/A1.parquet` | `len(df)` | **VERIFIED** | experiment_comparison.json A.baseline_spikes=1700 |
| `a2_total_spikes` | `1700` | `experiments/results/A2.parquet` | `len(df)` | **VERIFIED** | experiment_comparison.json A.other_spikes=1700 |
| `a1_a2_exact_spike_equality` | `True` | `experiments/results/A1.parquet; experiments/results/A2.parquet` | `array_equal(time_ms, neuron_index)` | **VERIFIED** | experiment_comparison.json A.exact_spike_train_equality=True |
| `a1_active_neurons` | `339` | `experiments/results/A1.parquet` | `neuron_index.nunique()` | **VERIFIED** | experiment_comparison.json A.baseline_active=339 |
| `b_perturbed_total_spikes` | `472` | `experiments/results/B.parquet` | `len(df)` | **VERIFIED** | experiment_comparison.json B.other_spikes=472 (diff=-1228) |
| `b_perturbed_active_neurons` | `21` | `experiments/results/B.parquet` | `neuron_index.nunique()` | **VERIFIED** | experiment_comparison.json B.other_active=21 |
| `b_active_neuron_jaccard` | `0.061947` | `experiments/results/A1.parquet; experiments/results/B.parquet` | `|A1 & B| / |A1 | B|` | **VERIFIED** | experiment_comparison.json B.active_neuron_jaccard=0.061947 |
| `smoke_0p1s_total_spikes` | `1475` | `experiments/results/smoke_test_summary.json` | `total_spikes` | **VERIFIED** | active_neurons=316 |
| `extension_1s_total_spikes` | `17058` | `experiments/results/extension_1s_summary.json` | `total_spikes` | **VERIFIED** | active_neurons=408, sim_time=2.14s |
| `reproduction_sha256_all_match` | `True` | `experiments/results/reproduction_success.json` | `sha256 (15 files)` | **VERIFIED** | checked=15, mismatches=0, acceptance=READY |

### Exp 2: Initial-State Micro-Voltage Perturbation Sensitivity (30 neurons x 10 ΔV, Sugar 200 Hz) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `trial_count` | `300` | `experiments/results/exp2/trial_summary.csv` | `len(df)` | **VERIFIED** | summary.json trials=300 |
| `neuron_count` | `30` | `experiments/results/exp2/trial_summary.csv` | `neuron_index.nunique()` | **VERIFIED** | summary.json neurons=30 |
| `marked_divergence_trials` | `55` | `experiments/results/exp2/trial_summary.csv` | `marked_divergence.sum()` | **VERIFIED** | summary.json=55 (18.3333%) |
| `spike_no_effect_trials` | `206` | `experiments/results/exp2/trial_summary.csv` | `exact_spike_equality.sum()` | **VERIFIED** | summary.json=206 (68.6667%) |
| `activity_recovery_trials` | `39` | `experiments/results/exp2/trial_summary.csv` | `activity_recovery_last100ms.sum()` | **VERIFIED** | summary.json=39 |
| `near_state_recovery_trials` | `39` | `experiments/results/exp2/trial_summary.csv` | `near_state_recovery.sum()` | **VERIFIED** | summary.json=39 |
| `delayed_downstream_trials` | `22` | `experiments/results/exp2/trial_summary.csv` | `delayed_downstream_case.sum()` | **VERIFIED** | summary.json=22 |
| `direct_threshold_crossing_trials` | `0` | `experiments/results/exp2/trial_summary.csv` | `direct_threshold_crossing.sum()` | **VERIFIED** | summary.json=0 |
| `min_abs_delta_any_spike_effect_mV` | `0.0001` | `experiments/results/exp2/trial_summary.csv` | `min(|delta_v_mV|) where ~exact_spike_equality` | **VERIFIED** | summary.json=0.0001 |
| `min_abs_delta_marked_divergence_mV` | `0.01` | `experiments/results/exp2/trial_summary.csv` | `min(|delta_v_mV|) where marked_divergence` | **VERIFIED** | summary.json=0.01 |
| `noise_control_trials` | `3` | `experiments/results/exp2/noise_control.csv` | `len(df)` | **VERIFIED** | summary.json noise_controls=3 |
| `snapshot_validation_exact` | `True` | `experiments/results/exp2/snapshot_validation.json` | `checks[*].exact_spike_equality & all_51_population_samples_identical & final_rng_identical` | **VERIFIED** | n_checks=2, baseline_spikes=8351 |

### Exp 3: Symmetric P9 Decision-Flip Voltage Perturbation (40 neurons x 8 ΔV, P9 200/200 Hz) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `trial_count` | `320` | `experiments/results/exp3/trial_summary.csv` | `len(df)` | **VERIFIED** | summary.json=320 |
| `neuron_count` | `40` | `experiments/results/exp3/trial_summary.csv` | `neuron_index.nunique()` | **VERIFIED** | summary.json=40 |
| `choice_flip_count` | `0` | `experiments/results/exp3/trial_summary.csv` | `choice_flip.sum()` | **VERIFIED** | summary.json=0 |
| `neural_effect_trials` | `13` | `experiments/results/exp3/trial_summary.csv` | `(~exact_spike_equality).sum()` | **VERIFIED** | summary.json=13 |
| `undecided_perturbation_trials` | `0` | `experiments/results/exp3/trial_summary.csv` | `(perturbed_choice=='UNDECIDED').sum()` | **VERIFIED** | summary.json=0 |
| `noise_control_trials_and_flips` | `20 trials / 0 flips` | `experiments/results/exp3/noise_control.csv` | `len(df), choice_flip.sum()` | **VERIFIED** | summary.json noise_trials=20, noise_flips=0 |
| `baseline_dna02_choice` | `RIGHT (L=13, R=16)` | `experiments/results/exp3/summary.json` | `baseline` | **VERIFIED** | official v783 sides (DNa02 L=720575940629327659, R=720575940604737708) |
| `snapshot_validation_exact` | `True` | `experiments/results/exp3/snapshot_validation.json` | `checks[*].exact_spike_equality & all_51_population_samples_identical & final_rng_identical` | **VERIFIED** | n_checks=2, baseline_spikes=1075 |

### Exp 3B: Asymmetric P9 L/R Decision Boundary Scan & Seed Stability (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `boundary_scan_rows` | `541` | `experiments/results/exp3b/boundary_scan.csv` | `len(df)` | **VERIFIED** | coarse=289, fine=247, control=5 |
| `decision_distribution` | `{"LEFT": 67, "RIGHT": 335, "UNDECIDED": 139}` | `experiments/results/exp3b/boundary_scan.csv` | `decision.value_counts()` | **VERIFIED** | UNDECIDED_rate=25.6932% |
| `dna02_total_spikes_L_R` | `{"left": 5586, "right": 9067}` | `experiments/results/exp3b/boundary_scan.csv` | `sum(d_na02_left_spikes), sum(d_na02_right_spikes)` | **VERIFIED** | matches poisson_registration_audit.json |
| `min_input_change_for_flip_hz` | `1.0` | `experiments/results/exp3b/selected_boundary_conditions.json` | `minimum_input_change_for_left_right_flip` | **VERIFIED** | LEFT (223.5, 180) margin=-2 -> RIGHT (224.5, 180) margin=+2 |
| `seed_stability_rows_and_conditions` | `{"rows": 276, "conditions": 23}` | `experiments/results/exp3b/seed_stability.csv` | `len(df), input_condition_id.nunique()` | **VERIFIED** | 23 conditions x 12 seeds = 276 rows |

### Exp 3C: Near-Boundary Micro-Voltage Perturbation Test (33 neurons x 8 ΔV x 5 conditions) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `trial_count` | `1320` | `experiments/results/exp3c/trial_summary.csv` | `len(df)` | **VERIFIED** | groups={'near_boundary': 792, 'stable_left_control': 264, 'stable_right_control': 264} |
| `target_count` | `33` | `experiments/results/exp3c/trial_summary.csv` | `neuron_index.nunique()` | **VERIFIED** | output_verification=33 |
| `choice_flip_count` | `0` | `experiments/results/exp3c/trial_summary.csv` | `choice_flip.sum()` | **VERIFIED** | 0/1320 ΔV choice flips |
| `direct_threshold_crossing_count` | `0` | `experiments/results/exp3c/trial_summary.csv` | `direct_threshold_crossing.sum()` | **VERIFIED** |  |
| `seed_only_control` | `{"trials": 36, "flips": 11, "flip_rate": 0.305556}` | `experiments/results/exp3c/output_verification.json` | `seed_only_trials, seed_only_flip_count` | **VERIFIED** | 11/36 = 30.56% seed-only flips |
| `baseline_dna02_total_spikes_L_R` | `{"left": 13464, "right": 19536}` | `experiments/results/exp3c/trial_summary.csv` | `sum(baseline_d_na02_left/right_spikes)` | **VERIFIED** | matches poisson_registration_audit.json |

### Exp 4: Decision Causal Map (Silence & +1 Spike Activation Across 113 Candidates + Micro-ΔV) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `candidate_count` | `113` | `experiments/results/exp4/candidate_neurons.csv` | `len(df)` | **VERIFIED** | output_verification=113 |
| `causal_trial_count` | `1130` | `experiments/results/exp4/intervention_results.csv` | `len(df)` | **VERIFIED** | output_verification=1130 |
| `causal_choice_flip_count` | `26` | `experiments/results/exp4/intervention_results.csv` | `choice_flip.sum()` | **VERIFIED** | rate=2.3009%, transitions={'RIGHT_TO_LEFT': 24, 'LEFT_TO_RIGHT': 2} |
| `decision_sensitive_neuron_count` | `88` | `experiments/results/exp4/decision_sensitive_neurons.csv` | `len(df)` | **VERIFIED** | output_verification=88 |
| `microperturbation_trials_and_flips` | `{"trials": 400, "flips": 0}` | `experiments/results/exp4/microperturbation_results.csv` | `len(df), choice_flip.sum()` | **VERIFIED** | 10 top decision-sensitive targets x 8 ΔV x 5 conditions = 400, 0 flips |

### Exp 5: Minimal Single-Spike Perturbation (Add / Delete / Timing Shift) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `trial_count` | `520` | `experiments/results/exp5/trial_summary.csv` | `len(df)` | **VERIFIED** | single_spike_trials=515, applied=520 |
| `choice_flip_count` | `17` | `experiments/results/exp5/trial_summary.csv` | `choice_flip.sum()` | **VERIFIED** | rate=3.2692%, R->L=17, L->R=0, timing_only=1 |
| `minimal_changed_spike_count` | `1` | `experiments/results/exp5/output_verification.json` | `minimal_changed_spike_count` | **VERIFIED** | flip cell types={'DNa11': 5, 'DNpe024': 4, 'CB0757': 2, 'LAL015': 2, 'LAL046': 2, 'PS059': 1, 'LAL074,LAL084': 1} |
| `control_flips_all_zero` | `True` | `experiments/results/exp5/output_verification.json` | `stable/insensitive/random_control_flip_count` | **VERIFIED** | 0 flips across all controls |
| `baseline_dna02_total_spikes_L_R` | `{"left": 5340, "right": 7539}` | `experiments/results/exp5/trial_summary.csv` | `sum(baseline_d_na02_left/right_spikes)` | **VERIFIED** | matches poisson_registration_audit.json |

### Exp 6: Single-Spike Flip Robustness Across Contexts, Seeds, and Timing Windows (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `trial_count` | `744` | `experiments/results/exp6/trial_summary.csv` | `len(df)` | **VERIFIED** | applied=366, skipped=378 |
| `applied_trial_count` | `366` | `experiments/results/exp6/trial_summary.csv` | `(trial_status=='APPLIED').sum()` | **VERIFIED** | skipped breakdown: original_spike_missing=270, baseline_undecided=108 |
| `choice_flip_count` | `25` | `experiments/results/exp6/trial_summary.csv` | `choice_flip.sum()` | **VERIFIED** | rate_all=3.3602%, rate_applied=6.8306%, same_dir=23 (R->L), reverse_dir=2 (L->R) |
| `choice_transitions` | `{"NOT_APPLIED": 378, "NO_CHOICE_CHANGE": 288, "LEFT_TO_UNDECIDED": 41, "RIGHT_TO_LEFT": 23, "RIGHT_TO_UNDECIDED": 12, "LEFT_TO_RIGHT": 2}` | `experiments/results/exp6/trial_summary.csv` | `choice_transition.value_counts()` | **VERIFIED** | includes 41 LEFT_TO_UNDECIDED and 12 RIGHT_TO_UNDECIDED |
| `canonical_cases_reproduced` | `17/17` | `experiments/results/exp6/output_verification.json` | `canonical_cases_with_same_direction_flip / canonical_case_count` | **VERIFIED** | 17/17 canonical Exp 5 cases reproduce; 0 flips across all controls |

### Exp 7: Exploratory Pre-State Predictability of Single-Spike Flip (DNpe024-R) (`PASS_WITH_DOCUMENTED_METADATA_NOTES`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `feature_row_count_total` | `43` | `experiments/results/exp7/context_features.csv` | `len(df)` | **VERIFIED** | all_rows_flips=8, perturbed_UNDECIDED=10/43 |
| `model_eligible_rows_and_groups` | `{"rows": 36, "snapshot_groups": 18}` | `experiments/results/exp7/context_features.csv` | `model_eligible==True` | **VERIFIED** | d_na11_timing_exploratory_rows=7 |
| `model_eligible_choice_flips` | `{"flips": 5, "no_flip": 31, "same_dir": 4, "reverse_dir": 1}` | `experiments/results/exp7/context_features.csv` | `model_eligible==True -> choice_flip_any/same/reverse` | **VERIFIED_WITH_METADATA_NOTE** | matches sample_counts & output_verification (5 flips); exploratory_warning text erroneously says 'six'; See discrepancy EXP7-META-001 |
| `small_decision_tree_cv` | `{"roc_auc": 0.677419, "balanced_accuracy": 0.683871}` | `experiments/results/exp7/prediction_results.json` | `cross_validation.models.small_decision_tree.metrics` | **VERIFIED** | best simple state model (exploratory) |
| `logistic_regression_cv` | `{"roc_auc": 0.070968, "balanced_accuracy": 0.467742}` | `experiments/results/exp7/prediction_results.json` | `cross_validation.models.logistic_regression.metrics` | **VERIFIED** |  |
| `random_forest_cv` | `{"roc_auc": 0.258065, "balanced_accuracy": 0.5}` | `experiments/results/exp7/prediction_results.json` | `cross_validation.models.random_forest.metrics` | **VERIFIED** |  |
| `identifier_only_logistic_cv` | `{"roc_auc": 0.803226, "balanced_accuracy": 0.719355}` | `experiments/results/exp7/prediction_results.json` | `cross_validation.models.identifier_only_logistic.metrics` | **VERIFIED** | exceeds state models -> seed/condition confounding warning motivates Exp 8 |

### Exp 8: Matched-Context Mid-Trajectory Pre-State Predictability (DNpe024-R, Poisson-Fixed) (`PASS_WITH_DOCUMENTED_METADATA_NOTES`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `context_pairs_dedup_rows` | `928` | `experiments/results/exp8/context_pairs.csv` | `len(df)` | **VERIFIED_WITH_METADATA_NOTE** | matches prediction_results.json (928); stale output_verification.json says 1840; See discrepancy EXP8-META-001 |
| `matched_applied_contexts` | `868` | `experiments/results/exp8/context_pairs.csv` | `control_type=='matched' & trial_status=='APPLIED'` | **VERIFIED_WITH_METADATA_NOTE** | matches prediction_results.json (868); insensitive_control=60; 2 snap_90ms rows absent from prestate_features (['near_225p5_183__seed_783__snap_90ms__add_0ms', 'near_225p5_183__seed_783__snap_90ms__add_2p2ms']); See discrepancy EXP8-META-001 |
| `prestate_feature_rows_and_families` | `{"rows": 866, "snapshot_families": 14}` | `experiments/results/exp8/prestate_features.csv` | `len(df), snapshot_family_id.nunique()` | **VERIFIED** | baseline_UNDECIDED=97/866 (11.20%), perturbed_UNDECIDED=123/866 (14.20%) |
| `choice_flips_and_directions` | `{"total_flips": 7, "no_flip": 859, "flip_rate": 0.008083, "right_to_left": 4, "left_to_right": 3}` | `experiments/results/exp8/prestate_features.csv` | `choice_flip==True grouped by baseline_choice->perturbed_choice` | **VERIFIED_WITH_METADATA_NOTE** | total=7 (4 R->L + 3 L->R); phenomena_checks.reverse_flip_count=7 sums both directions; See discrepancy EXP8-META-002 |
| `logistic_regression_cv` | `{"roc_auc": 0.411774, "balanced_accuracy": 0.493015}` | `experiments/results/exp8/prediction_results.json` | `cross_validation.models.logistic_regression.metrics` | **VERIFIED** |  |
| `small_decision_tree_cv` | `{"roc_auc": 0.482538, "balanced_accuracy": 0.482538}` | `experiments/results/exp8/prediction_results.json` | `cross_validation.models.small_decision_tree.metrics` | **VERIFIED** |  |
| `random_forest_cv` | `{"roc_auc": 0.448445, "balanced_accuracy": 0.5}` | `experiments/results/exp8/prediction_results.json` | `cross_validation.models.random_forest.metrics` | **VERIFIED** |  |
| `identifier_only_logistic_cv` | `{"roc_auc": 0.227424, "balanced_accuracy": 0.319558}` | `experiments/results/exp8/prediction_results.json` | `cross_validation.models.identifier_only_logistic.metrics` | **VERIFIED** | below chance after matched-context control |

### Exp 9: Choice Variability Decomposition (A/B/C/D Exact Event-Tick Replay & 4-Layer Ladder) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `total_replay_rows` | `545` | `experiments/results/exp9/replay_results.csv` | `len(df)` | **VERIFIED** | groups={'C': 150, 'D': 150, 'B': 145, 'A': 100}, future_input_replay_exact=100% (545/545) |
| `group_A_exact_determinism` | `{"count": 100, "choice_consistent": true, "event_hash_consistent": true}` | `experiments/results/exp9/replay_results.csv` | `comparison_group=='A'` | **VERIFIED** | 100/100 bit-identical replay |
| `group_B_same_state_diff_future` | `{"count": 145, "LEFT": 16, "RIGHT": 110, "UNDECIDED": 19, "undecided_rate": 0.131034, "definite_count": 126, "definite_flip_rate": 0.126984, "choice_change_rate": 0.241379}` | `experiments/results/exp9/replay_results.csv` | `comparison_group=='B'` | **VERIFIED** | stochastic future input variability |
| `group_C_diff_state_same_future` | `{"count": 150, "LEFT": 20, "RIGHT": 130, "UNDECIDED": 0, "undecided_rate": 0.0, "definite_count": 150, "definite_flip_rate": 0.133333, "choice_change_rate": 0.133333}` | `experiments/results/exp9/replay_results.csv` | `comparison_group=='C'` | **VERIFIED** | brain-state variability with fixed future input |
| `group_D_diff_state_diff_future` | `{"count": 150, "LEFT": 16, "RIGHT": 110, "UNDECIDED": 24, "undecided_rate": 0.16, "definite_count": 126, "definite_flip_rate": 0.126984, "choice_change_rate": 0.266667}` | `experiments/results/exp9/replay_results.csv` | `comparison_group=='D'` | **VERIFIED** | combined variability |
| `predictability_ladder_eligible_rows` | `502` | `experiments/results/exp9/replay_results.csv` | `decision in {LEFT, RIGHT}` | **VERIFIED** | 502 definite rows (450 RIGHT, 52 LEFT) across 155 snapshot groups |
| `predictability_ladder_4_layers` | `4 rows` (see table below / JSON) | `experiments/results/exp9/predictability_ladder.csv` | `rows 0-3` | **VERIFIED** | env 0.4583 -> recent 0.5459 -> pathway 0.4965 -> broader 0.5706 |
| `future_input_trains_sha256` | `58d721b09023354e3231f61357513571d8550683146d7008e74a1f39fe3cf0a1` | `experiments/results/exp9/future_input_trains.npz` | `sha256` | **VERIFIED** | matches output_verification.json (58d721b09023...) |

#### Exp 9 Four-Layer Predictability Ladder (`experiments/results/exp9/predictability_ladder.csv`)

| Layer | Features | N (Definite) | ROC-AUC | Balanced Accuracy |
|---|---:|---:|---:|---:|
| `environment_only` | 4 | 502 | 0.458333 | 0.537949 |
| `recent_neural_activity` | 24 | 502 | 0.545940 | 0.529530 |
| `decision_pathways` | 194 | 502 | 0.496496 | 0.505641 |
| `broader_brain_state` | 271 | 502 | 0.570641 | 0.591154 |

### Exp 10: Whole-Brain State Completeness & Predictability Curve (L0-L6, 1210 Replays / 1000 Balanced) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `all_replay_rows_and_conditions` | `{"rows": 1210, "conditions": 7, "trajectories": 121}` | `experiments/results/exp10/dataset_manifest.csv` | `len(df), condition_id.nunique(), snapshot_id.nunique()` | **VERIFIED** | exact_replay=100% (True), no_future_leak=True |
| `all_rows_decision_distribution` | `{"LEFT": 501, "RIGHT": 549, "UNDECIDED": 160, "undecided_rate": 0.132231}` | `experiments/results/exp10/dataset_manifest.csv` | `decision.value_counts()` | **VERIFIED** | 160/1210 UNDECIDED (13.22%) preserved |
| `balanced_binary_subset` | `{"total": 1000, "LEFT": 500, "RIGHT": 500}` | `experiments/results/exp10/output_verification.json` | `binary_sample_count / binary_left_count / binary_right_count` | **VERIFIED** | exact 500/500 balance across 121 trajectories |
| `predictability_curve_12_layers` | `12 rows` (see table below / JSON) | `experiments/results/exp10/predictability_curve.csv` | `rows 0-11 (L0..L6)` | **VERIFIED** | 100% numeric agreement between predictability_curve.csv and model_results.json |
| `l5_vs_l6_gap` | `{"L5_roc_auc": 0.772334, "L5_balanced_accuracy": 0.735, "L5_brier_score": 0.203068, "L6_oracle_roc_auc": 1.0, "L6_oracle_balanced_accuracy": 1.0, "L5_to_L6_balanced_accuracy_gain": 0.265}` | `experiments/results/exp10/predictability_curve.csv` | `L5 vs L6` | **VERIFIED** | oracle_replay_control=True |
| `future_input_trains_sha256` | `1a8ae4c1154a18d18854245b4bf3b8c5da9970f3cb069f2ceba9a92ed3b24f5d` | `experiments/results/exp10/future_input_trains.npz` | `sha256` | **VERIFIED** | matches output_verification.json (1a8ae4c1154a...) |

#### Exp 10 Twelve-Layer State Completeness Curve (`experiments/results/exp10/predictability_curve.csv`)

| Layer | Label | Brain Frac | Raw Feats | Model Feats | N | ROC-AUC | Bal. Acc | L Recall | R Recall | Brier | JSON Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `L0` | Environment only | 0.000000 | 2 | 2 | 1000 | 0.867616 | 0.875000 | 0.860 | 0.890 | 0.110053 | YES |
| `L1` | Macro brain state | 0.000000 | 36 | 36 | 1000 | 0.878600 | 0.875000 | 0.860 | 0.890 | 0.111314 | YES |
| `L2` | Decision network | 0.010199 | 14176 | 14176 | 1000 | 0.590444 | 0.566000 | 0.582 | 0.550 | 0.353082 | YES |
| `L3` | Local extended network | 0.036065 | 50036 | 50036 | 1000 | 0.568202 | 0.553000 | 0.520 | 0.586 | 0.374021 | YES |
| `L4_001pct` | Whole-brain fraction 1% | 0.010004 | 13906 | 1060 | 1000 | 0.679592 | 0.664000 | 0.672 | 0.656 | 0.261043 | YES |
| `L4_005pct` | Whole-brain fraction 5% | 0.050000 | 69356 | 1060 | 1000 | 0.715792 | 0.677000 | 0.666 | 0.688 | 0.234445 | YES |
| `L4_010pct` | Whole-brain fraction 10% | 0.100001 | 138676 | 1060 | 1000 | 0.675338 | 0.652000 | 0.652 | 0.652 | 0.261415 | YES |
| `L4_025pct` | Whole-brain fraction 25% | 0.250002 | 346636 | 1060 | 1000 | 0.719618 | 0.680000 | 0.626 | 0.734 | 0.233877 | YES |
| `L4_050pct` | Whole-brain fraction 50% | 0.500004 | 693236 | 1060 | 1000 | 0.739072 | 0.697000 | 0.682 | 0.712 | 0.222300 | YES |
| `L4_100pct` | Whole-brain fraction 100% | 1.000000 | 1386426 | 1060 | 1000 | 0.772334 | 0.735000 | 0.742 | 0.728 | 0.203068 | YES |
| `L5` | Full current brain state | 1.000000 | 1386426 | 1060 | 1000 | 0.772334 | 0.735000 | 0.742 | 0.728 | 0.203068 | YES |
| `L6` | Full state + exact future input | 1.000000 | 1396426 | 1396426 | 121 | 1.000000 | 1.000000 | 1.000 | 1.000 | 0.000000 | YES |

### Exp 10b: Direct Bayes Optimal Predictability Bound (121 Trajectories x K=30 = 3,630 Independent Fresh Replays) (`PASS`)

| Metric Key | Verified Value | Ground-Truth Source File | Field / Row Locator | Audit Status | Cross-Check / Notes |
|---|---|---|---|---|---|
| `verification_gate_12_of_12` | `{"passed": true, "checks_passed": "12/12", "rng_selfcheck_ok": true, "exp2_rng_untouched": true}` | `experiments/results/exp10b/output_verification.json` | `passed, checks (12), exp2_rng_selfcheck_audit` | **VERIFIED** | 12/12 checks green; exp10b/rng_buffer_selfcheck.json exact_equality=True (30k/30k); exp2/rng_buffer_selfcheck.json SHA256 untouched (33f25e0d5bab...) |
| `l6_reconstruction_bit_exact` | `{"trajectories": 121, "state_hash_match": 121, "ref_event_hash_match": 121, "ref_replay_exact": 121, "ref_decision_match": true}` | `experiments/results/exp10b/reconstruction_verification.csv` | `len(df), state_hash_match, ref_event_hash_match, ref_replay_exact` | **VERIFIED** | 121/121 Exp 10 trajectories reconstructed bit-identically (57 L / 53 R / 11 U) |
| `fresh_replay_trials_and_outcomes` | `{"total_trials": 3630, "trajectories": 121, "k_fresh": 30, "LEFT": 1628, "RIGHT": 1477, "UNDECIDED": 525, "definite": 3105, "undecided_rate": 0.144628, "unique_fresh_input_hashes": 3630, "unique_brain_event_hashes": 3630, "exact_replay_all": true}` | `experiments/results/exp10b/fresh_replay_trials.csv` | `len(df), decision.value_counts(), fresh_input_hash.nunique()` | **VERIFIED** | 3630=121x30; L/R/U=1628/1477/525 (UNDECIDED=14.46%); 3630/3630 unique fresh_input_hash; matches output_verification.json |
| `trajectory_posterior_recomputation_check` | `{"trajectories": 121, "recomputed_loo_acc": 0.881804, "recomputed_loo_bal_acc": 0.884082, "recomputed_loo_brier": 0.104188, "matches_bayes_bound_summary": true}` | `experiments/results/exp10b/trajectory_posterior_summary.csv` | `sum(loo_correct_right/left_sum) / sum(k_definite)` | **VERIFIED** | direct recomputation from 121-trajectory posterior table matches bayes_bound_summary.json to 1e-12 |
| `scope_all7_bayes_bound_and_95ci` | `{"loo_acc": 0.8818035426731079, "loo_acc_95ci": [0.8653488531352594, 0.8981240476242554], "loo_bal_acc": 0.8840823420207307, "loo_bal_acc_95ci": [0.8622417478271752, 0.9000675832139211], "loo_auc": 0.8986613329030391, "loo_auc_95ci": [0.875724668936334, 0.9138819506317805], "loo_brier": 0.10418754375864311, "loo_brier_95ci": [0.09193197015734444, 0.11640638834811562], "loo_3class_acc": 0.7542699724517906}` | `experiments/results/exp10b/bayes_bound_summary.json` | `scopes.all_7_conditions (fresh_binary_regimes + cluster_bootstrap_95ci)` | **VERIFIED** | 121 trajs / 3105 definite trials; 2000-rep trajectory-cluster bootstrap 95% CIs |
| `scope_near6_bayes_bound_and_95ci` | `{"n_trajectories": 66, "total_trials": 1980, "n_definite": 1640, "undecided_rate": 0.1717171717171717, "loo_acc": 0.8384146341463414, "loo_acc_95ci": [0.8156409279931451, 0.8594930467945651], "loo_bal_acc": 0.5, "loo_auc": 0.5711313893653517, "loo_auc_95ci": [0.5019143305097913, 0.6159726097370831], "loo_brier": 0.1378651627066008, "loo_brier_95ci": [0.122606468472027, 0.15314394188874794]}` | `experiments/results/exp10b/bayes_bound_summary.json` | `scopes.near_boundary_6_conditions` | **VERIFIED** | 6 near-boundary conditions (66 trajs / 1640 definite: 265 L, 1375 R, 340 U=17.17%) |
| `exp10_1000_strict_holdout_evaluation` | `{"n_samples": 1000, "L0_fresh_bal_acc": 0.875, "L0_fresh_auc": 0.875694, "L0_fresh_brier": 0.110881, "L5_Bayes_fresh_bal_acc": 0.875, "L5_Bayes_fresh_auc": 0.877198, "L5_Bayes_fresh_brier": 0.115605, "L5_Bayes_prior_cal_brier": 0.114962, "delta_L5_minus_L0_bal_acc": 0.0, "delta_L5_minus_L0_auc": 0.001504}` | `experiments/results/exp10b/bayes_bound_summary.json` | `scopes.all_7_conditions.exp10_holdout_evaluation` | **VERIFIED** | Strict independent holdout on Exp 10 balanced 1000 samples (500 L / 500 R): ΔBalAcc=0.000, ΔAUC=+0.001504 |
| `miller_madow_entropy_and_mi_decomposition` | `3 rows` (see table below / JSON) | `experiments/results/exp10b/bayes_bound_summary.json` | `scopes.*.entropy_decomposition_natural` | **VERIFIED** | all7: 48.99% L0 / 1.96% S100|L0 (0.0196 bits) / 49.05% irreducible; near6: 2.94% S100|L0 (0.0187 bits) / 97.06% irreducible |
| `per_condition_7rows_and_heterogeneity_tests` | `7 rows` (see table below / JSON) | `experiments/results/exp10b/condition_summary.csv` | `rows 0-6 (7 conditions)` | **VERIFIED** | All 7 condition counts verified against fresh_replay_trials.csv; near_229p5_184 significant heterogeneity (LRT p=0.0087, perm p=0.0056, sigma_traj=0.0934) |
| `unified_predictability_ladder_24_rows` | `24 rows` (see table below / JSON) | `experiments/results/exp10b/predictability_ladder_exp10b.csv` | `rows 0-23 (Exp 10 + Exp 10b)` | **VERIFIED** | Exp 10 L0-L6 reference rows match exp10/predictability_curve.csv; Exp 10b rows match bayes_bound_summary.json |

#### Exp 10b Scope Summary, 95% Cluster Bootstrap CIs & Exp 10 Holdout (`experiments/results/exp10b/bayes_bound_summary.json`)

| Scope | Trajs | Fresh Trials | Def. (L / R / U, U%) | LOO Acc [95% CI] | LOO BalAcc [95% CI] | LOO ROC-AUC [95% CI] | LOO Brier [95% CI] | Exp 10 Holdout N (L5 vs L0 BalAcc / AUC) |
|---|---:|---:|---|---|---|---|---|---|
| `all_7_conditions` | 121 | 3630 | 3105 (1628/1477/525, 14.46%) | 0.8818 [0.8653, 0.8981] | 0.8841 [0.8622, 0.9001] | 0.8987 [0.8757, 0.9139] | 0.1042 [0.0919, 0.1164] | N=1000 (0.875 vs 0.875 / 0.8772 vs 0.8757) |
| `near_boundary_6_conditions` | 66 | 1980 | 1640 (265/1375/340, 17.17%) | 0.8384 [0.8156, 0.8595] | 0.5000 [0.5000, 0.5000] | 0.5711 [0.5019, 0.6160] | 0.1379 [0.1226, 0.1531] | N=515 (0.500 vs 0.500 / 0.5302 vs 0.5056) |
| `control_near_300_180` | 55 | 1650 | 1465 (1363/102/185, 11.21%) | 0.9304 [0.9148, 0.9448] | 0.5000 [0.5000, 0.5000] | 0.5657 [0.4738, 0.6317] | 0.0665 [0.0533, 0.0802] | N=485 (0.500 vs 0.500 / 0.4834 vs 0.5000) |

#### Exp 10b Miller-Madow Entropy & Mutual Information Decomposition (`experiments/results/exp10b/bayes_bound_summary.json`)

| Scope | H2(Y) bits | H2(Y\|L0)_MM | H2(Y\|S100)_MM [95% CI] | I2(Y;L0)_MM | I2(Y;S100\|L0)_MM [95% CI] | % L0 | % S100 beyond L0 | % Irreducible Future | H3(Y\|S100)_MM | I3(Y;S100\|L0)_MM |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| `all_7_conditions` | 0.9983 | 0.5092 | 0.4897 [0.4414, 0.5371] | 0.4890 | 0.0196 [0.0075, 0.0273] | 48.99% | 1.96% | 49.05% | 1.0073 | 0.0201 |
| `near_boundary_6_conditions` | 0.6381 | 0.6381 | 0.6194 [0.5670, 0.6722] | -0.0000 | 0.0187 [0.0023, 0.0281] | -0.00% | 2.94% | 97.06% | 1.1656 | 0.0255 |
| `control_near_300_180` | 0.3645 | 0.3650 | 0.3445 [0.2846, 0.4064] | -0.0005 | 0.0205 [0.0061, 0.0342] | -0.14% | 5.64% | 94.50% | 0.8172 | 0.0136 |

#### Exp 10b Per-Condition 7-Row Summary & Beta-Binomial / Permutation Heterogeneity Tests (`experiments/results/exp10b/condition_summary.csv`)

| Condition | Role | Trajs | Trials | L / R / U | U% | p(R) | L0 LOTO | L5 Bayes LOO | I2(S100\|L0)_MM | BB LRT | BB LRT p | Perm chi2 p | sigma_traj (MLE / MoM) | CSV Match |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `near_223p5_180` | `near_boundary` | 11 | 330 | 43/223/64 | 19.39% | 0.8383 | 0.8383 | 0.8383 | 0.0163 | 0.0091 | 0.4620 | 0.3059 | 0.0165 / 0.0323 | YES |
| `near_224p5_180` | `near_boundary` | 11 | 330 | 43/225/62 | 18.79% | 0.8396 | 0.8396 | 0.8396 | 0.0191 | 1.5957 | 0.1033 | 0.0477 | 0.0566 / 0.0684 | YES |
| `near_227p5_190` | `near_boundary` | 11 | 330 | 34/243/53 | 16.06% | 0.8773 | 0.8773 | 0.8773 | 0.0047 | 0.0217 | 0.4415 | 0.3451 | 0.0164 / 0.0237 | YES |
| `near_225p5_183` | `near_boundary` | 11 | 330 | 53/227/50 | 15.15% | 0.8107 | 0.8107 | 0.8107 | 0.0057 | 0.1190 | 0.3651 | 0.2230 | 0.0300 / 0.0446 | YES |
| `near_229p5_183` | `near_boundary` | 11 | 330 | 42/235/53 | 16.06% | 0.8484 | 0.8484 | 0.8484 | 0.0228 | 1.9657 | 0.0805 | 0.0474 | 0.0603 / 0.0652 | YES |
| `near_229p5_184` | `near_boundary` | 11 | 330 | 50/222/58 | 17.58% | 0.8162 | 0.8162 | 0.8162 | 0.0444 | 5.6503 | 0.0087 | 0.0056 | 0.0934 / 0.0952 | YES |
| `near_300_180` | `stable_left_control` | 55 | 1650 | 1363/102/185 | 11.21% | 0.0696 | 0.9304 | 0.9304 | 0.0205 | 2.5686 | 0.0545 | 0.0533 | 0.0298 / 0.0290 | YES |

#### Exp 10b Unified 24-Row Predictability Ladder (`experiments/results/exp10b/predictability_ladder_exp10b.csv`)

| Layer | Source | Scope | Evaluation Set | N | ROC-AUC | Bal. Acc | Accuracy | Brier |
|---|---|---|---|---:|---:|---:|---:|---:|
| `L0` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.867616 | 0.875000 | 0.875000 | 0.110053 |
| `L1` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.878600 | 0.875000 | 0.875000 | 0.111314 |
| `L2` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.590444 | 0.566000 | 0.566000 | 0.353082 |
| `L3` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.568202 | 0.553000 | 0.553000 | 0.374021 |
| `L4_001pct` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.679592 | 0.664000 | 0.664000 | 0.261043 |
| `L4_005pct` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.715792 | 0.677000 | 0.677000 | 0.234445 |
| `L4_010pct` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.675338 | 0.652000 | 0.652000 | 0.261415 |
| `L4_025pct` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.719618 | 0.680000 | 0.680000 | 0.233877 |
| `L4_050pct` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.739072 | 0.697000 | 0.697000 | 0.222300 |
| `L4_100pct` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.772334 | 0.735000 | 0.735000 | 0.203068 |
| `L5` | `exp10` | `all_7_conditions` | `exp10_balanced_1000_5fold_group_cv` | 1000 | 0.772334 | 0.735000 | 0.735000 | 0.203068 |
| `L6` | `exp10` | `all_7_conditions` | `exp10_121_oracle_replay` | 121 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| `L0_fresh_holdout_exp10` | `exp10b` | `all_7_conditions` | `exp10_balanced_1000_strict_holdout` | 1000 | 0.875694 | 0.875000 | 0.875000 | 0.110881 |
| `L0_fresh_holdout_exp10_prior_cal` | `exp10b` | `all_7_conditions` | `exp10_balanced_1000_strict_holdout` | 1000 | 0.875694 | 0.875000 | 0.875000 | 0.110329 |
| `L5_Bayes_fresh_holdout_exp10` | `exp10b` | `all_7_conditions` | `exp10_balanced_1000_strict_holdout` | 1000 | 0.877198 | 0.875000 | 0.875000 | 0.115605 |
| `L5_Bayes_fresh_holdout_exp10_prior_cal` | `exp10b` | `all_7_conditions` | `exp10_balanced_1000_strict_holdout` | 1000 | 0.877198 | 0.875000 | 0.875000 | 0.114962 |
| `L5_Bayes_fresh_LOO_all7_natural` | `exp10b` | `all_7_conditions` | `exp10b_fresh_K30_definite` | 3105 | 0.898661 | 0.884082 | 0.881804 | 0.104188 |
| `L5_Bayes_fresh_LOO_all7_traj_eq` | `exp10b` | `all_7_conditions` | `exp10b_fresh_K30_definite` | 3105 | 0.895316 | 0.881036 | 0.879772 | 0.105857 |
| `L5_Bayes_fresh_split_half_all7_natural` | `exp10b` | `all_7_conditions` | `exp10b_fresh_K30_definite` | 3105 | 0.896778 | 0.881058 | 0.878929 | 0.107929 |
| `L5_Bayes_fresh_plugin_all7_natural` | `exp10b` | `all_7_conditions` | `exp10b_fresh_K30_definite` | 3105 | 0.926970 | 0.884082 | 0.881804 | 0.096102 |
| `L5_Bayes_fresh_LOO_3class_all7` | `exp10b` | `all_7_conditions` | `exp10b_fresh_K30_all_3class` | 3630 | — | — | 0.754270 | — |
| `L0_fresh_LOTO_near6_natural` | `exp10b` | `near_boundary_6_conditions` | `exp10b_fresh_K30_near6_definite` | 1640 | 0.465983 | 0.500000 | 0.838415 | 0.136723 |
| `L5_Bayes_fresh_LOO_near6_natural` | `exp10b` | `near_boundary_6_conditions` | `exp10b_fresh_K30_near6_definite` | 1640 | 0.571131 | 0.500000 | 0.838415 | 0.137865 |
| `L6_exp10b_reconstruction_gate` | `exp10b` | `all_7_conditions` | `exp10_reference_train_bit_exact_gate` | 121 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |

## 4. Key Result File SHA256 Registry

| File | Bytes | SHA256 |
|---|---:|---|
| `experiments/results/A1.parquet` | 23878 | `fa62b96c16b9ab56a1992ffea7c66d0b385cc413165c9df6f092fa0376143ab6` |
| `experiments/results/A2.parquet` | 23878 | `801c593a8d40494c368a69dea2f7d5cbd568b25426e98446930c445526a97ec9` |
| `experiments/results/B.parquet` | 10041 | `7b4b3e8e50226e56be668452007127097a2f4f5d42f975309ca713bcefb0a356` |
| `experiments/results/experiment_comparison.json` | 3759 | `4e8c7de087978a72a4ad443e19152fdb822e3338a4a479dcedd4b40b468580d7` |
| `experiments/results/reproduction_success.json` | 1910 | `f93b09e3b8788e053efe3b6e91797bf8e439d5726883d1a7fccead754c2111cf` |
| `experiments/results/acceptance.json` | 785 | `96cddc6504a0feede57b1609989859b4bda56ce78622e6b00e595c9f3a945960` |
| `experiments/results/seed_audit.json` | 662 | `8d46f5e063eaf9a2e2dfcd6aac910f2fdac3f39d7f5f9c0ca5edfdfd39232e43` |
| `experiments/results/extension_1s_summary.json` | 1394 | `1e00066c5ca2091fe4c4806cc9e005e3bd5d3d2f3b784c404444fff3e507642f` |
| `experiments/results/exp2/trial_summary.csv` | 104719 | `97599b1d4a48474b0fe8039b6a9b7a03f4840f244dfdc6d2e26f1944ec20c60f` |
| `experiments/results/exp2/noise_control.csv` | 1977 | `704254fe02957ed2f657c724c9ec392dc9d9d2e1767c39af75dd44ce7af18401` |
| `experiments/results/exp2/summary.json` | 15321 | `7b0c7d771ea2417a639be0e288e1bcad5545678493403ddf68e1ac52c62a803a` |
| `experiments/results/exp2/snapshot_validation.json` | 2389 | `89bb7c0e8392df3f52e95e80175ccdf5a1965529d5817a56f4436127b695bed9` |
| `experiments/results/exp2/output_verification.json` | 149 | `c39fb44d41fd5522d037e532994e1e38a1338e6b87aed86a645b3b7bdc1458e9` |
| `experiments/results/exp2/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp3/trial_summary.csv` | 134764 | `fe2f28041255734351538dd32c4af324f3f069c60be3e10ca539257c453fb9cf` |
| `experiments/results/exp3/noise_control.csv` | 9762 | `3204535512c47f63c32696a6fe3cf3a344faca3867e79c207338bf7d6f9042a2` |
| `experiments/results/exp3/summary.json` | 7614 | `ab3fe9a9b4d988a38ce45c95bbacdb8f61122a28b21b7305d4d67609e433f588` |
| `experiments/results/exp3/snapshot_validation.json` | 2388 | `ed1fb435c4652a1caccf6d4dc7b5e95b1ac431b3ea7f023d3888a260b8427ead` |
| `experiments/results/exp3/output_verification.json` | 248 | `d0d473773d84ac084fc00a73e268e03d4d8d8b63a1f2d83e3bc0c2e47d9acb4d` |
| `experiments/results/exp3/readout_annotation.csv` | 1099 | `b8445de7240d58c65dfa7b2b77d9594888c0f1dada19c8e33be84cdf2ace2b05` |
| `experiments/results/exp3b/boundary_scan.csv` | 82492 | `a199794b7cc4eac283150fc83596d3b4e58bcd046844988c4227e9111cf5dbf6` |
| `experiments/results/exp3b/seed_stability.csv` | 72904 | `64067d1c110fcd5884a73d948f7c6ee7fed223dd01f7ab5c3e6eb2e8471e4eb0` |
| `experiments/results/exp3b/selected_boundary_conditions.json` | 7117 | `850876085ed85d30f14bf4f19d448136b360a61b64d28aa272a8ed52f732d825` |
| `experiments/results/exp3b/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp3c/trial_summary.csv` | 397374 | `a837e4a059cbf845e971f642203eca2c0ce49c215c7569beb8a9168edef76963` |
| `experiments/results/exp3c/control_summary.csv` | 15421 | `0a636e3bb2d1e573944e64727ab10b43fa225c98ef34298b98170a1482941656` |
| `experiments/results/exp3c/output_verification.json` | 303 | `a20b7d044798d96753eabd12ec741f9f2959da3907960fc62b346b7fb7a341a6` |
| `experiments/results/exp3c/run_metadata.json` | 2202 | `281ed7306002f03e70150ed8d9ac38900be96be4319f097fa51ce193fad70196` |
| `experiments/results/exp3c/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp4/candidate_neurons.csv` | 50372 | `0dd95762b940bf1fca6ce78e360f8b9a8f68672f1449ac6442aeaf5cfd453c77` |
| `experiments/results/exp4/decision_sensitive_neurons.csv` | 44900 | `af33bc2f703f66c73b915d733f7a7807634ffe73f6d18cfc04389f36197deef7` |
| `experiments/results/exp4/intervention_results.csv` | 299827 | `f1a5adee5de065d0fd9967af1d4b6430706c75814040dbea24eae1da9d336d62` |
| `experiments/results/exp4/microperturbation_results.csv` | 105196 | `f520081866ccd8112f35ca5580478b90b3b2cbf4af598399f5bbe2bbdf8b0a2f` |
| `experiments/results/exp4/output_verification.json` | 244 | `8e8b368bc60c445798394c52c408d216d63be865166871a3befeab11cd2e2836` |
| `experiments/results/exp4/run_metadata.json` | 2479 | `a5fd1fd473b6d3c6b0e882e5b0995cfcf09029cd07d49eaa754d6538a6dade54` |
| `experiments/results/exp4/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp5/trial_summary.csv` | 234063 | `04f5ca2d808efff40b477285bdbfad7b1b4175fd98baf58dd6d0dbb0f90f6f50` |
| `experiments/results/exp5/choice_flip_cases.csv` | 8265 | `abaec526dd957ba3b00c56a425c96f813b303a4357f9565a1983fda56f7806fb` |
| `experiments/results/exp5/minimal_effective_perturbations.csv` | 8265 | `9fccea182fa59793a5c482e2c29652783864e127ee8ecd8897baf341e80a54eb` |
| `experiments/results/exp5/output_verification.json` | 576 | `b0a125e8f641f8b3c67a88137f033a09fc99427c3b430086f07c2c15e59291af` |
| `experiments/results/exp5/run_metadata.json` | 1232 | `c72c38f23dddbea6e1bec57220460dbd5eb2dff988c74d53c067cb8f89472e00` |
| `experiments/results/exp5/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp6/trial_summary.csv` | 347063 | `9938f9b8285d31bb15e96f51541dd872ccd680fc69a25d17527872d2d874bd30` |
| `experiments/results/exp6/case_robustness.csv` | 5665 | `19328b19592e6c9d6f88341620b868934f548b7b209285fb9377b5a9c555ffce` |
| `experiments/results/exp6/timing_window.csv` | 911 | `25298cb4f531ac4f2621b0113be30b525ac63e6c29982fbd1bda425df077df3e` |
| `experiments/results/exp6/output_verification.json` | 535 | `b1361680b0959612cfa334aef52005fe5566243551d321cf2f54f3ef3f1edaf7` |
| `experiments/results/exp6/run_metadata.json` | 870 | `5cfe39ea7aa900bfdb046bb66a8ef8e93938615a1e64debb44b4edf10f340196` |
| `experiments/results/exp6/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp7/context_features.csv` | 80994 | `7b4f15e266d01e21de79a0cf8c341275e413c8e40b6119f86d9ab56640567971` |
| `experiments/results/exp7/feature_statistics.csv` | 69351 | `00c40872d2a4f1352e8ab6dee5cedcfebc798ee48eeb0c8d0f46acb649e94123` |
| `experiments/results/exp7/feature_importance.csv` | 39130 | `4571e6f7f7ab502f9714cb8ea51ff084d030901ea627c02bf02d684be6ae9fb2` |
| `experiments/results/exp7/prediction_results.json` | 23050 | `8b5ea4ece8d59c3e4e6a908c01d1775b79e9bfe16a6312b2bef98dbb7b714fd6` |
| `experiments/results/exp7/output_verification.json` | 495 | `6672d24a19f5c1d1e4575f0ae1063832247d23545dc0f0985caedd3974a927bb` |
| `experiments/results/exp7/run_metadata.json` | 5552 | `628518d89be81557590cfadb47f6e58c00bd78869709d4e2beb43f2e5b7c5ed7` |
| `experiments/results/exp7/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp8/context_pairs.csv` | 398468 | `f7e550f8f4d3c9e23aa60aaaf80f4b9ee0fe802edb4a37cecbb887c9ee53dfc8` |
| `experiments/results/exp8/prestate_features.csv` | 1657411 | `13171dd3543ce3295109080e2d8bea0fd5b2b118146f01c15c78845d96e68d96` |
| `experiments/results/exp8/feature_statistics.csv` | 165365 | `eaed7e3bba42c0ed61282c3e012ab578c9853355c28ecceddbcceeeca3e546f2` |
| `experiments/results/exp8/prediction_results.json` | 16349 | `95b1f16e59998225b6fd571b59481e4d0192a146341f353e8b25ede2b3cc26f6` |
| `experiments/results/exp8/output_verification.json` | 338 | `735280ee6cebd1551f944e8e1236b29e68f71eed88327923a4ab25bc83b0b456` |
| `experiments/results/exp8/run_metadata.json` | 4510 | `59ce80305c29545f8a88b4dbebc3cac3ab3b050c6eb1a190ccf30cfdbdd91ce1` |
| `experiments/results/exp8/rng_buffer_selfcheck.json` | 171 | `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9` |
| `experiments/results/exp9/replay_results.csv` | 1807125 | `b390ed98d529c8b75bbbd27532854ac7513a63aa9de4bffe40e46caa9ae0e940` |
| `experiments/results/exp9/predictability_ladder.csv` | 21285 | `38daa797e570ec46b9ef8b8954d7379feadc6cdebb8bfc145d6650a265080c81` |
| `experiments/results/exp9/future_input_metadata.csv` | 22308 | `1ef5679ece4ec1d26ead20fd2e0e953bad1e648feea369ba03320ac61ae34a3d` |
| `experiments/results/exp9/future_input_trains.npz` | 53381 | `58d721b09023354e3231f61357513571d8550683146d7008e74a1f39fe3cf0a1` |
| `experiments/results/exp9/variability_summary.json` | 5084 | `015564a917372e142a770a8b3cb9219cb42adc9f379de19051876f79c43e389d` |
| `experiments/results/exp9/output_verification.json` | 1335 | `dfac6cc8e73f734a3eb760be933af92f0429189923c0b18488ce53461e491b0a` |
| `experiments/results/exp9/run_metadata.json` | 3214 | `72ca742a893a7640bc12108132716e16a03bdbe1910cb971bdbc6fa83a5a1551` |
| `experiments/results/exp10/dataset_manifest.csv` | 6339587 | `7c9f15c4710a5a4ac653025327f6033d8c577f1879889b00d3da1657a97825f2` |
| `experiments/results/exp10/predictability_curve.csv` | 16780 | `3d0b7ad1d8f21e59464256699571e60839ac5c406718a74e81c8d29026eadf10` |
| `experiments/results/exp10/pilot_condition_summary.csv` | 184 | `5524d1a02d54caa24552353d6b0457ee1c941627ff121a1f516048812cd91b90` |
| `experiments/results/exp10/future_input_metadata.csv` | 10405 | `f524e5a87f7549d2919a3aa753ea2631ce4f28e9715741eb0135f1f45079bb40` |
| `experiments/results/exp10/future_input_trains.npz` | 26618 | `1a8ae4c1154a18d18854245b4bf3b8c5da9970f3cb069f2ceba9a92ed3b24f5d` |
| `experiments/results/exp10/model_results.json` | 377440 | `c7d541f232fd29e4bbee47bdb9cc7a416ea44019ef20b81521e50009eccb944b` |
| `experiments/results/exp10/output_verification.json` | 1866 | `9c90c42d11c1c12b250f6387ef5ed7f6b38851fc46904d4767d8afe02c197549` |
| `experiments/results/exp10/run_metadata.json` | 2243 | `f5a0bd43cbc638f52f4cc3dc0e8d4046517e9bd377a2109bb41913aca841c1b3` |
| `experiments/results/exp10b/output_verification.json` | 2003 | `9e008620437334fe82e6e78c8ba593ea3e490dc1c85d945c3d4e3af077c0fc13` |
| `experiments/results/exp10b/rng_buffer_selfcheck.json` | 288 | `8d45c6885554f56db7f0808dc462eda8df0ad452c646c05d43d9dd3de75639c4` |
| `experiments/results/exp10b/run_metadata.json` | 1305 | `8c0f71b9a53833d5587cdb71fa7f6524d651c81b759b96b9b7eef217dd254aee` |
| `experiments/results/exp10b/bayes_bound_summary.json` | 90586 | `2798ded8ee47b11fcd9515a80294e014edf83e7622af3721d258c6f4130021bb` |
| `experiments/results/exp10b/reconstruction_verification.csv` | 52847 | `0c096fb74b8e25b5dabc8a2af19112ea9987fcdf1b58c832482bf91e4d7fc2ca` |
| `experiments/results/exp10b/fresh_replay_trials.csv` | 1409995 | `348c8376a72a917a43a444fccf0c5b01162481ff9af298e8fdd83291bb80a672` |
| `experiments/results/exp10b/trajectory_posterior_summary.csv` | 59628 | `4adc045bd43d2bfcb706fbedc6057eea61bbf90f0e64cc393d681dfa0d207f8d` |
| `experiments/results/exp10b/condition_summary.csv` | 5083 | `84e27aa29d1d8e2f5664207922202587ea31d8cf5c7fd00583a481b21bf5ef2d` |
| `experiments/results/exp10b/predictability_ladder_exp10b.csv` | 7066 | `9a9ed5e2e4dc353b84eaaadfc825142265bed14a46dd8b1312fe8599be1cea91` |
| `experiments/results/exp10b/fresh_future_input_trains.npz` | 1480088 | `dfcf25fd52c6f110c74b0303a3220a00c97fa7398c69cdf547b5ca09ab94e2f8` |
