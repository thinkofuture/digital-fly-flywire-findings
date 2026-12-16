# Independent Adversarial Peer Review Report

- **Target Manuscript & Artifacts**: *Decomposing Decision Unpredictability in a Whole-Brain Drosophila Connectome: Single-Spike Causal Flips, State Sensitivity, and the Limits of State Completeness* (`release/paper_en.md`, `release/report_zh.md`, `release/README_PUBLIC.md`, `release/RELEASE_GUIDE.md`, `release/methodological_notes/*`, `release/figures/fig1..fig6.png`, `experiments/exp10b_bayes_bound.py`, `experiments/results/exp10b/*`)
- **Reviewer Persona**: Independent Adversarial Reviewer (*PLOS Computational Biology* / *eLife* Computational Neuroscience & Reproducibility Standards)
- **Review Date**: 2026-12-11
- **Repository Root**: `<REPO_ROOT>`

---

## Editorial Decision: **`MINOR_REVISION`**

### Executive Assessment

This study delivers an impressively disciplined, end-to-end computational dissection of determinism, single-spike causal sensitivity, and whole-brain state predictability in the unmodified FlyWire v783 adult *Drosophila* LIF connectome (`138,639` neurons; `15,091,983` connections). Independent code review and from-scratch recomputation of the new core experiment (`experiments/exp10b_bayes_bound.py`, `3,630` independent fresh replays across `121` bit-exact reconstructed trajectories) **confirm the integrity of the computational kernel and primary scientific conclusions**:

- **Zero `CRITICAL` or `MAJOR` methodological/code defects**: No future-information leakage was found in LOO, 100× Split-Half, Exp 10 Holdout (`tau=0.5`, prior-odds calibration, 5-fold `StratifiedGroupKFold` threshold calibration), or condition-only LOTO; the in-sample Youden reference is transparently labeled in JSON and is never misrepresented as an unbiased generalization metric in the manuscripts. Independent trial-by-trial recomputation from `fresh_replay_trials.csv` matches `bayes_bound_summary.json` to floating-point machine precision (`max abs diff = 0.00e+00`). Seed spaces are strictly disjoint (`900,000,000`–`912,000,029`; `0` overlap with Exp 9/10), `PoissonInput` exclusivity is enforced via runtime assertions, `121/121` `state_hash` and `future_brain_event_hash` gates execute genuinely, `UNDECIDED` trials (`525/3,630 = 14.46%`) are rigorously preserved, and both community reproducer scripts (`repro_brian2_rng_bug.py` and `verify_hemisphere_annotations.py`) run cleanly.
- **No re-simulation is required.**

However, rigorous cross-verification across manuscripts, figure scripts, rendered PNGs, raw CSVs, and reference lists uncovered **8 mandatory `MODERATE` issues** (factual text–figure contradictions, an anatomical unit error, inaccurate descriptions of simulation/ML mechanisms relative to source code, missing multiple-testing and state-boundary caveats, CI/rounding inconsistencies, and bibliographic author/year errors) plus **7 recommended `MINOR` issues**. **All 8 `MODERATE` issues must be resolved and re-verified before acceptance or public release.**

| Severity | Count | Summary |
|---|---:|---|
| `CRITICAL` | 0 | None (no data fabrication, no leakage, no core statistical or simulation bug) |
| `MAJOR` | 0 | None (core experiment, code, and headline conclusions all hold under independent audit) |
| `MODERATE` | 8 | Mandatory revisions prior to acceptance (`MOD-01` through `MOD-08`) |
| `MINOR` | 7 | Recommended polish & reproducibility refinements (`MIN-01` through `MIN-07`) |

---

## Five-Dimension Independent Verification Summary

### Dimension 1: Exp 10b Code, RNG Safety & Statistical Correctness
- **Leakage Audit (`experiments/exp10b_bayes_bound.py`)**: **PASS**.
  - LOO (`lines 1523-1588`, `1632-1655`): closed-form exact trial-level leave-one-out (`p_for_right = (n_r - 1)/(m - 1)`, `p_for_left = n_r/(m - 1)`); zero leakage.
  - 100× Split-Half (`lines 1728-1834`): strictly disjoint random `15/15` est/eval halves per trajectory; zero leakage.
  - Exp 10 Holdout (`lines 2218-2423`): posteriors $\hat{p}(S_{100})$ and natural prior computed solely from Exp 10b fresh trials; `target_prior = 0.5` is the fixed balanced design prior; 5-fold `StratifiedGroupKFold` threshold calibration groups strictly by `trajectory_id`. In-sample Youden (`lines 2343-2358`, key `l5_bayes_fresh_youden_upper_ref`) is explicitly labeled as an upper reference in JSON and is not cited as an unbiased metric in any manuscript.
  - Condition-only LOTO (`lines 1675-1690`): excludes the entire trajectory's counts from its condition pool; zero leakage.
- **RNG & `PoissonInput` Isolation**: **PASS**.
  - `3,630/3,630` unique `fresh_input_seed` (`900,000,000`..`912,000,029`) and `3,630/3,630` unique `fresh_input_hash`; `0` seed overlap and `0` hash overlap with Exp 10 (`dataset_manifest.csv`) and Exp 9 CSVs.
  - Exact Brian2 `PoissonInput` lexicographical registration order asserted (`lines 660-679`), burn-in asserts exactly 2 active `PoissonInput` objects and inactive `ReplayInputController` (`lines 808-814`), replay asserts `0` active `PoissonInput` objects (`lines 852-858`).
  - Process-local RNG buffer patch (`lines 400-452`) never touches `experiments/results/exp2/rng_buffer_selfcheck.json` (SHA256 verified identical before and after: `33f25e0d5bab6cfa33252cfb1fa99917ad3a2b35e7ee94a93a31c779538b3aa9`).
  - L6 reconstruction gates (`lines 977-1005`) genuinely compare recomputed `state_hash` and `future_brain_event_hash` against Exp 10 manifest (`121/121` exact matches verified in `reconstruction_verification.csv`).
- **Independent Statistical Recomputation (Read-Only)**: **PASS (`0.00e+00` discrepancy)**.
  - Total rows: `3,630` (`LEFT = 1,628`, `RIGHT = 1,477`, `UNDECIDED = 525` [`14.46%`], definite = `3,105`).
  - All-7 Natural LOO: `Acc = 0.8818035427`, `BalAcc = 0.8840823420`, `ROC-AUC = 0.8986613329`, `Brier = 0.1041875438` (all exact matches).
  - Near-6 Natural LOO: `Acc = 0.8384146341`, `BalAcc = 0.5000000000`, `ROC-AUC = 0.5711313894` (exact match; corroborated by 100× split-half AUC `0.563617`).
  - Exp 10 `1,000`-Sample Holdout (`tau=0.5`): `BalAcc = 0.8750000000`, `ROC-AUC = 0.8771980000`, `left_recall = 0.8600`, `right_recall = 0.8900`, `Brier = 0.1156052837` (all exact matches).
  - Mathematical formulas verified: Kleinman/Cochran unbiased MoM overdispersion estimator (`line 2159`), 50:50 boundary mixture $\frac{1}{2}\delta_0 + \frac{1}{2}\chi^2_1$ Beta–Binomial LRT (`line 2198`), Miller–Madow entropy correction (`line 1387`).
  - **Statistical caveat flagged (`MOD-05`, `MIN-01`, `MIN-02`)**: Multiple-testing adjustments across 7 conditions are omitted from both code and text; `H(Y)` is uncorrected while `H(Y|L_0)` uses Miller–Madow, yielding tiny negative `I_Y_L0_mm_bits` (`-9.56e-8` binary, `-9.84e-4` 3-class on Near-6).

### Dimension 2: End-to-End Number Traceability & Cross-Document Verification
- `release/audit/audit_all_experiments.py` executed cleanly (`overall_status=PASS_WITH_DOCUMENTED_METADATA_NOTES`, `23/23` RNG self-checks, `data.sha256` PASS, `v2.1.0`/`v3.1.0` annotations PASS, Poisson audit PASS, 3 documented metadata notes properly reconciled in canonical CSV terms across all manuscripts).
- Both standalone methodological scripts executed and passed:
  - `release/methodological_notes/repro_brian2_rng_bug.py`: `"all_passed": true` (note: unpatched cross-process crash triggered `SIGTRAP` / `-5` on this arm64 run rather than `SIGSEGV` / `-11`; see `MIN-04`).
  - `release/methodological_notes/verify_hemisphere_annotations.py`: verified both TSV SHA256 hashes, all 4 inverted pairs, and unilateral stimulus lists (note: `xs_sorted[n // 2]` yields `131,352` for even `n=98` `center` neurons whereas `np.median` yields `131,284.0`; see `MIN-03`).
- **Discrepancies uncovered**: See `MOD-01`, `MOD-02`, `MOD-03`, `MOD-04`, `MOD-06`, `MOD-07`, `MOD-08`.

### Dimension 3: Scientific Claims, Causality & Scope Restraint
- **Philosophical & Biological Restraint**: **STRONG PASS**. All manuscripts explicitly reject any extrapolation to biological *Drosophila* agency or "free will" and clearly enumerate static LIF idealization, absence of intrinsic noise/plasticity/neuromodulation/closed-loop feedback, `P9 → DNa02` proxy limits, finite `100 ms + 500 ms` window, and single-individual FlyWire v783 asymmetry.
- **Interpretive Gaps Flagged (`MOD-05`)**:
  1. Missing 7-test multiple-comparison adjustment (Bonferroni / BH-FDR) and pooled 6-condition heterogeneity test.
  2. Missing explicit statement that `L5_Bayes` conditions on the full Brian2 simulator snapshot including the `1.8 ms` in-flight synaptic delay queue (`_spikequeue`), whereas Exp 10 `L5_ML` features extract only 10 per-neuron state channels (without exact sub-millisecond in-flight synaptic queues).
  3. Missing explicit reconciliation in `paper_en.md` of the apparent tension between Exp 9 Group C (`near_225p5_183`: `20/30 = 66.7%` flips under one fixed knife-edge future train) and Exp 10b (`near_225p5_183`: non-significant heterogeneity LRT $p = 0.3651$ when marginalizing over 30 independent future trains).

### Dimension 4: Visual Inspection of All 7 Rendered PNG Figures
All 7 PNG files were visually inspected directly:
- `release/figures/fig1_determinism_and_amplification.png`: Clean layout, high legibility; minor legend box overlap over the flat tail (`180–500 ms`) of the green `Transient recovery (-0.1 mV)` curve in Panel D (`MIN-05`).
- `release/figures/fig2_boundary_and_single_spike_flips.png`: Clean layout; minor red callout arrowhead touching the digit `2` on the `DNa11-L` bar in Panel C (`MIN-05`).
- `release/figures/fig3_fragility_and_matched_context.png`: **Two substantive labeling issues**: (i) Panel A abbreviates `delay_spike` as `del` (`#09 DNa11-R (del 17.4ms)`, `#17 DNa11-L (del 9.6ms)`), which readers will misread as `delete` (`MOD-06`); (ii) Panel C falsely states `"Excluded UNDECIDED baselines: 97"` even though those 97 rows are **included** inside the `866` modeled rows (`MOD-02`).
- `release/figures/fig4_exp9_variability_decomposition.png`: Clean layout; Panel B directly exposes the text error in `paper_en.md:187` (`3.6%–24.0%` in Fig 4B vs. `6.9%–26.9%` in text; `MOD-01`). Panel C displays `0.496` for `0.496496`, matching exact 3-decimal rounding (`0.496`), whereas text rounds to 4 decimals (`0.4965`); legend in Panel A slightly overlaps lower blue bar bases (`MIN-05`).
- `release/figures/fig5_exp10_exp10b_predictability_ladder.png` & `experiments/results/exp10b/exp10b_bayes_bound_ladder.png`: Confirmed pixel-identical copy. **Substantive CI mismatch**: Panel B banner prints `95% CI [0.0024, 0.0274]` (stratified bootstrap), contradicting `[0.0023, 0.0281]` (unstratified bootstrap) printed in `paper_en.md`, `report_zh.md` (including Fig 5's own caption!), and `README_PUBLIC.md` (`MOD-06`). Minor text-line graze on `87.5%` under `L1 Macro` and `87.50%` under `L5_Bayes Holdout` in Panel A (`MIN-05`).
- `release/figures/fig6_exp10b_heterogeneity_and_methodological_notes.png`: **Substantive anatomical unit error**: Panel C x-axis labels FlyWire `soma_x` as `×10³ nm`, when FlyWire `v3.1.0` `soma_x` is in **`4 nm` voxels** (`MOD-03`). Also Panel C legend prints `center med=131.3k` (`np.median = 131,284`) vs. `131.4k` (`131,352`) in text (`MIN-03`), and Panel A prints unadjusted `p=0.05` (actually `0.0545`) without noting unadjusted LRT p-values (`MOD-05`).

### Dimension 5: Historical Baseline Immutability & Repository Safety
- **PASS**.
  - `experiments/results/exp1`..`exp10/` contain zero modifications since `Sep 14` (only macOS `.DS_Store` metadata timestamps exist on `Sep 25`; `exp3/pilots/p9_220` predates this session at `Sep 13 14:48`).
  - `experiments/results/exp2/rng_buffer_selfcheck.json` SHA256 (`33f25e0d5bab...`) is untouched.
  - `experiments/data.sha256` passes `2/2 OK`.
  - `git status -sb` confirms `main...origin/main [ahead 1, behind 1]` at historical commit `75dd87f` (`Freeze Experiment 1-3 baseline metadata`) with no `git push` performed.

---

## Itemized Issue Register

### Mandatory Revisions (`MODERATE` — Must Fix Before Acceptance)

#### `[MOD-01]` Factual Numerical Error in Exp 9 Group B Per-Condition Flip Range (Text vs. Fig 4B & Raw CSV)
- **Location**: `release/paper_en.md:187`
- **Issue**: The manuscript states: *"varying future inputs (Groups B and D) induced flips across all five conditions (`6.9%–26.9%` per condition in Group B)."* This contradicts both Figure 4 Panel B in the same manuscript and the raw CSV.
- **Verification Evidence**: Direct aggregation of `experiments/results/exp9/replay_results.csv` (`comparison_group == 'B'`, `n = 145`) gives per-condition definite flip rates (`LEFT / (LEFT + RIGHT)`) of:
  - `near_227p5_190`: `1/28 = 3.57%` (`3.6%`)
  - `near_225p5_183`: `2/26 = 7.69%` (`7.7%`)
  - `near_223p5_180`: `2/24 = 8.33%` (`8.3%`)
  - `near_229p5_184`: `5/23 = 21.74%` (`21.7%`)
  - `near_229p5_183`: `6/25 = 24.00%` (`24.0%`)
  (Even total non-`RIGHT` change rates including `UNDECIDED` span `6.90%–37.93%`, not `6.9%–26.9%`.)
- **Acceptance Requirement**: Correct `release/paper_en.md:187` to `3.6%–24.0%` (definite flip rate across the five conditions in Group B; and `7.7%–25.0%` in Group D if mentioned) so that text, Figure 4 Panel B, and `replay_results.csv` match verbatim.

#### `[MOD-02]` Incorrect "Excluded UNDECIDED baselines: 97" Annotation in Figure 3 Panel C
- **Location**: `release/scripts/generate_publication_figures.py:717-723` and rendered `release/figures/fig3_fragility_and_matched_context.png` (Panel C, bottom-right inset box)
- **Issue**: Panel C displays: `Matched pairs: 866 modeled (14 families) / Flip rate: 7/866 (0.81%) / Excluded UNDECIDED baselines: 97`. Calling those 97 baselines *"Excluded"* falsely implies they were removed from the `866`-row denominator.
- **Verification Evidence**: Direct inspection of `experiments/results/exp8/prestate_features.csv` (`n = 866` rows) yields `baseline_choice` counts of `{'RIGHT': 546, 'LEFT': 223, 'UNDECIDED': 97}` (`546 + 223 + 97 = 866`). Thus, the 97 `UNDECIDED` baseline rows are **included inside** the `866` modeled rows (and counted as `choice_flip = False`, consistent with `paper_en.md:173` and `report_zh.md:181` reporting `97/866 = 11.20%`).
- **Acceptance Requirement**: Change the Figure 3 Panel C annotation to `"Baseline UNDECIDED (included): 97/866 (11.2%)"` (or `"UNDECIDED baselines in set: 97 (11.2%)"`) and regenerate `fig3_fragility_and_matched_context.{png,pdf}`.

#### `[MOD-03]` Physical Coordinate Unit Error (`nm` vs. `4 nm` Voxels) in Figure 6 Panel C
- **Location**: `release/scripts/generate_publication_figures.py:1349` and rendered `release/figures/fig6_exp10b_heterogeneity_and_methodological_notes.png` (Panel C, x-axis label)
- **Issue**: The x-axis is labeled `"FlyWire v3.1.0 soma_x coordinate (×10³ nm; anatomical LEFT < midline < RIGHT)"`.
- **Verification Evidence**: In `data/annotations/v3.1.0/Supplemental_file1_neuron_annotations.tsv`, coordinate ranges are `soma_x ∈ [21,315, 225,592]`, `soma_y ∈ [19,219, 111,408]`, `soma_z ∈ [16, 6,975]`. These are standard FlyWire FAFB v14.1 **voxel coordinates (`4 × 4 × 40 nm/voxel`)**, not nanometers (`225,592 × 4 nm ≈ 902 µm` brain width; labeling them `nm` shrinks the adult *Drosophila* brain by 4× to `225 µm`).
- **Acceptance Requirement**: Update `generate_publication_figures.py:1349` to `"FlyWire v3.1.0 soma_x coordinate (×10³ voxels, 4 nm/voxel; anatomical LEFT < midline < RIGHT)"` (or convert to `µm` by multiplying by `0.004`, while keeping median annotations consistent) and regenerate `fig6_exp10b_heterogeneity_and_methodological_notes.{png,pdf}`.

#### `[MOD-04]` Inaccurate Method Descriptions Relative to Source Code (`SpikeGeneratorGroup` and `linear/SVD`)
- **Locations**:
  - `release/paper_en.md:115` (`SpikeGeneratorGroup`)
  - `release/README_PUBLIC.md:17, 32, 49` and `release/RELEASE_GUIDE.md:215, 287` (`linear/SVD` / `SVD/linear`)
- **Issue**:
  1. `paper_en.md:115` states Exp 9 injected exact event-tick trains *"via deterministic `SpikeGeneratorGroup`"*. In fact, `experiments/choice_variability_decomposition.py` contains **zero** references to `SpikeGeneratorGroup`; it uses a custom Brian2 `NetworkOperation` (`ReplayInputController.apply_input`, `lines 270-312`, `when="synapses", order=0`) that directly increments `neu.v[p9_idx] += input_weight`, matching Exp 10 and Exp 10b.
  2. `README_PUBLIC.md` (3 locations) and `RELEASE_GUIDE.md` (2 locations) describe Exp 10's classifier as `"linear/SVD"` or `"SVD/linear"`. In fact, `experiments/state_completeness.py` contains **zero** references to SVD or `TruncatedSVD`; it uses pre-standardization linear-congruential **signed feature hashing** (`hashed_state_matrix`, `1,024` buckets, `lines 608-654`) + `StandardScaler` + `LogisticRegression(penalty="l2", C=1.0)` (as correctly diagnosed in `paper_en.md:221` and `report_zh.md:233`).
- **Acceptance Requirement**:
  1. Replace `SpikeGeneratorGroup` in `paper_en.md:115` with `NetworkOperation` (`ReplayInputController`, applying tick-aligned membrane increments `neu.v[p9_idx] += w_syn * f_poi` at `when="synapses", order=0`).
  2. Replace all occurrences of `linear/SVD` / `SVD/linear` in `README_PUBLIC.md` and `RELEASE_GUIDE.md` with `signed feature hashing + L2 logistic regression` (and `特征哈希 + L2 逻辑回归` in Chinese).

#### `[MOD-05]` Three Missing Statistical & Physical Interpretive Caveats in Exp 10b Discussion
- **Locations**: `release/paper_en.md` (Sections 2.5, 3.5, 3.6, 5.1, Table 6), `release/report_zh.md` (Sections 3.5.2, 3.6.2, 5.1, Table 4), and `release/figures/fig6_exp10b_heterogeneity_and_methodological_notes.png` (Panel A)
- **Issue**:
  1. **No multiple-comparison adjustment across the 7 within-condition heterogeneity tests**: Neither manuscript mentions Bonferroni or Benjamini–Hochberg FDR correction across the 7 simultaneous tests. Independent recomputation yields:
     - `near_229p5_184`: unadjusted Beta–Binomial LRT $p = 0.0087$ becomes **Bonferroni = `0.0611` / BH-FDR = `0.0611`** ($> 0.05$); Pearson $\chi^2$ $p = 0.0068$ becomes **Bonf/BH = `0.0477`**; permutation $p = 0.0056$ becomes **Bonf = `0.0392`**.
     - The three "borderline" conditions (`near_224p5_180` perm $p=0.0477$, `near_229p5_183` perm $p=0.0474$, `near_300_180` LRT $p=0.0545$) are **non-significant after correction** (Bonf `0.33–0.72`, BH-FDR `0.097–0.181`).
     - Conversely, **pooled multi-condition tests** provide robust aggregate evidence of weak real heterogeneity across the 6 near-boundary conditions: summed $\chi^2 = 96.60$ ($df = 60$, $p = 0.00192$) and Fisher-combined LRT $p = 0.0188$ (all 7 conditions summed $\chi^2 = 168.51$, $df = 114$, $p = 0.00073$).
     - In addition, Fig 6 Panel A prints `p=0.05` above `near_300_180` (true LRT $p = 0.0545$) without clarifying that displayed $p$-values are unadjusted.
  2. **State-definition nuance (`L5_Bayes` full simulator state with `_spikequeue` vs. Exp 10 `L5_ML` 10-channel state features)**: Neither manuscript notes that Brian2's restored snapshot $S_{100}$ includes the exact `1.8 ms` in-flight synaptic delay queue (`_spikequeue`), whereas Exp 10's `1,386,390`-feature ML matrix captures only 10 per-neuron channels (without exact sub-millisecond in-flight synaptic delivery timestamps). Because $S_{100}^{\text{full}} \supseteq X_{100}^{\text{10-ch}}$, `L5_Bayes` is technically an upper bound on any decoder of the 10-channel representation (strengthening the conclusion that even full physical state adds only `~2–3%` entropy), but this distinction must be stated explicitly for rigor.
  3. **Explicit reconciliation of Exp 9 Group C vs. Exp 10b on `near_225p5_183` missing in `paper_en.md`**: In Exp 9 Group C, `near_225p5_183` produced `20/30 = 66.7%` flips under varying $S_{100}$, whereas in Exp 10b the exact same condition shows non-significant trajectory heterogeneity (LRT $p = 0.3651$, perm $p = 0.2230$, $\hat{\sigma}_{\text{traj}} = 0.0300$). `paper_en.md` Section 5.1 does not explicitly reconcile these two numbers, and `report_zh.md` does not directly link Exp 9's `near_225p5_183` result to Exp 10b's `near_225p5_183` $p = 0.3651$.
- **Acceptance Requirement**:
  1. Add explicit multiple-comparison reporting (Bonferroni / BH-FDR for the 7 tests alongside the pooled 6-condition $\sum\chi^2 = 96.60, df = 60, p = 0.0019$ and Fisher-combined LRT $p = 0.0188$) in both `paper_en.md` (Section 3.6 & Table 6 footnote) and `report_zh.md` (Section 3.6.2 & Table 4 footnote), toning down unadjusted $p \approx 0.047\text{–}0.055$ descriptions; clarify in Fig 6 Panel A caption that plotted $p$-values are unadjusted Beta–Binomial LRT $p$-values (and format `near_300_180` as `p=0.055` rather than `p=0.05`).
  2. Explicitly state the `_spikequeue` (`1.8 ms` in-flight synaptic queue) vs. 10-channel ML feature-set distinction in `paper_en.md` (Section 2.5 or 3.5) and `report_zh.md` (Section 3.5.2).
  3. Add a clear 2–3 sentence statistical/physical reconciliation of Exp 9 Group C (`near_225p5_183` conditioned on a single rare knife-edge future spike train `inputs[0]`) vs. Exp 10b (`near_225p5_183` marginalized over 30 independent future spike trains) in both `paper_en.md` Section 5.1 and `report_zh.md` Section 5.1.

#### `[MOD-06]` Cross-Document & Figure-vs-Text Inconsistencies (Bootstrap CI Type, Rounding, Abbreviations, Stage Count)
- **Locations**:
  - `release/scripts/generate_publication_figures.py:1067` & `fig5_exp10_exp10b_predictability_ladder.png` (Panel B) vs. `paper_en.md:266,275`, `report_zh.md:222,293,302`, `README_PUBLIC.md:54`
  - `release/paper_en.md:233,247` vs. `release/report_zh.md:255,266`
  - `release/paper_en.md:278,290` & `release/report_zh.md:312` (`near_229p5_183` LRT $p$-value)
  - `release/scripts/generate_publication_figures.py:575` & `fig3_fragility_and_matched_context.png` (Panel A)
  - Stage counts across `paper_en.md` (`11-stage`), `report_zh.md` (`十阶段`), `README_PUBLIC.md` (`13 轮`), `RELEASE_GUIDE.md` (`13-stage`)
- **Verification Evidence**:
  1. **Fig 5 Panel B vs. Text CI Conflict**: `generate_publication_figures.py:1067` pulls `cluster_bootstrap_stratified_95ci` for Near-6 $I_2(Y; S_{100} \mid L_0)_{\text{MM}}$, printing `[0.0024, 0.0274]` (`[0.002370, 0.027408]`), whereas `paper_en.md`, `report_zh.md` (including Fig 5 Panel B's own caption at line 222!), and `README_PUBLIC.md` all report unstratified `[0.0023, 0.0281]` (`[0.002322, 0.028121]`).
  2. **EN vs. ZH Holdout CI Mismatch**: `paper_en.md:233` reports unstratified Near-6 Holdout AUC CI `[0.4811, 0.5792]` (`[0.481094, 0.579157]`), whereas `report_zh.md:266` reports stratified `[0.4811, 0.5782]` (`[0.481090, 0.578209]`). Similarly, Table 4 of `paper_en.md` reports unstratified CIs for `L5_Bayes_holdout` (`[0.8590, 0.8874]` / `[0.8600, 0.8908]`) while Table 2 of `report_zh.md` reports stratified CIs (`[0.8623, 0.8873]` / `[0.8631, 0.8907]`).
  3. **Rounding Error**: `experiments/results/exp10b/condition_summary.csv` has `near_229p5_183` `betabinom_lrt_pvalue = 0.0804504307369046`, which rounds to **`0.0805`** at 4 decimal places—not `0.0804` as printed in `paper_en.md:278,290` and `report_zh.md:312`.
  4. **Ambiguous Abbreviation in Fig 3 Panel A**: `op_short` maps `delay_spike -> "del"` (`#09 DNa11-R (del 17.4ms)`, `#17 DNa11-L (del 9.6ms)`), which is standard shorthand for *delete* rather than *delay*.
  5. **Inconsistent Stage Count**: The same Exp 1–10b progression (13 distinct sub-experiments: Exp 1, 2, 3, 3B, 3C, 4, 5, 6, 7, 8, 9, 10, 10b) is called `"11-stage"` in `paper_en.md`, `"十阶段"` (10-stage) in `report_zh.md`, and `"13-stage / 13 轮"` in `README_PUBLIC.md` and `RELEASE_GUIDE.md`.
- **Acceptance Requirement**:
  1. Standardize **all** primary text, tables, and Figure 5/6 annotations onto a single canonical bootstrap CI convention (recommended: unstratified cluster bootstrap as primary across all tables/figures, matching `predictability_ladder_exp10b.csv`, with stratified bootstrap noted as a sensitivity check in text/footnotes); regenerate `fig5_exp10_exp10b_predictability_ladder.{png,pdf}` and its copy `experiments/results/exp10b/exp10b_bayes_bound_ladder.png`.
  2. Correct `0.0804` → `0.0805` in `paper_en.md:278,290` and `report_zh.md:312`.
  3. Change `op_short["delay_spike"] = "del"` to `"dly"` in `generate_publication_figures.py:575` and regenerate Fig 3.
  4. Unify stage-count phrasing across all four documents (e.g., *"13-stage progression (Experiments 1–10b, organized into 10 numbered phases including 3B, 3C, and 10b)"*).

#### `[MOD-07]` Bibliographic Author Spelling, Year, and Cross-Manuscript Citation Errors
- **Locations**: `release/paper_en.md:25,364,385,394,398`, `release/report_zh.md:419,428`, `release/README_PUBLIC.md:179`
- **Verification Evidence**:
  1. **Misspelled/duplicated author in Shiu et al. (2024)**: Both `report_zh.md:419` and `README_PUBLIC.md:179` list `"Eichler, K., Eichler, A. S."`—the second author is **`Bates, A. S.`** (correctly listed in `paper_en.md:396`).
  2. **Misspelled author in Dorkenwald et al. (2024)**: `paper_en.md:385` lists `"Silicki, W."`—the actual author is **`Silversmith, W.`** (correctly listed in `report_zh.md:420`).
  3. **Rayshubskiy et al. year & version inconsistency**: `paper_en.md:25,364,394` cites `Rayshubskiy et al. (2025)` in *eLife*, whereas the published *eLife* paper (*"Neural circuit mechanisms for steering control in walking Drosophila"*) appeared in **2024**; meanwhile `report_zh.md:428` cites the older 2020 *bioRxiv* preprint with a different author list.
  4. **Incomplete citation for Yang et al. (2024)**: `paper_en.md:398` writes `Yang, H. H., et al. (2024). Fine-grained descending control of steering in walking Drosophila. Cell.` without volume/pages (`Cell, 187(22), 6290–6308.e27`).
- **Acceptance Requirement**: Fix `Eichler, A. S.` → `Bates, A. S.` (`report_zh.md`, `README_PUBLIC.md`), fix `Silicki, W.` → `Silversmith, W.` (`paper_en.md`), harmonize Rayshubskiy et al. (`eLife`, 2024, verified DOI/volume) across both manuscripts, and complete the citation details for Yang et al. (2024, *Cell*, 187(22), 6290–6308.e27).

#### `[MOD-08]` Methodological Notes 01 & 02 Out of Sync with Exp 10b (`22/22` vs. `23/23` Self-Checks)
- **Locations**:
  - `release/methodological_notes/01_brian2_rng_buffer_bug.md:4, 6, 123, 125, 141-142`
  - `release/methodological_notes/02_upstream_dna02_p9_hemisphere_inversion.md:4, 115, 117`
- **Issue**: Note 01 still reports scope `Exp 2–10` and **`22/22`** `rng_buffer_selfcheck.json` artifacts, contradicting `paper_en.md`, `report_zh.md`, `README_PUBLIC.md`, Figure 6C, and `audit_all_experiments.py` (which all report **`23/23`**, including `experiments/results/exp10b/rng_buffer_selfcheck.json`). Similarly, Note 02 still states `Exp 3–10` instead of `Exp 3–10b`.
- **Acceptance Requirement**: Update Note 01 (summary, Section 5 title, and Table 5.1) to include Exp 10b's isolated `rng_buffer_selfcheck.json` (`23/23 exact_equality: true`), and update Note 02 scope references from `Exp 3–10` to `Exp 3–10b`.

---

### Recommended Improvements (`MINOR` — Optional / Polish)

#### `[MIN-01]` Slight Negative `I(Y; L_0)_MM` Values in `exp10b_bayes_bound.py` Near-6 Scope
- **Location**: `experiments/exp10b_bayes_bound.py:1918,1950,2070`
- **Observation**: `H_Y_bits` uses the plug-in entropy without Miller–Madow correction while `H_Y_given_L0_mm_bits` applies Miller–Madow per condition, yielding tiny negative values on Near-6 (`I_Y_L0_mm_bits = -9.56e-8`, `I3_Y_L0_mm_bits = -9.84e-4`) and on the single-condition control `near_300_180` (`-0.0005` bits, shown verbatim in `paper_en.md` Table 5 and `report_zh.md` Table 3).
- **Recommendation**: Add a one-sentence footnote to Table 5 (`paper_en.md`) and Table 3 (`report_zh.md`) explaining that small negative `I(Y; L_0)_MM` values (`≤ 0.001` bits) are an expected finite-sample artifact when applying Miller–Madow correction to `H(Y | L_0)` while leaving marginal `H(Y)` uncorrected (and confirming that true $I(Y; L_0) = 0$ identically within a single condition).

#### `[MIN-02]` Subtle LOO ROC-AUC Within-Trajectory Anti-Tie Effect & LOTO Anti-Correlation Note
- **Location**: `experiments/exp10b_bayes_bound.py:1536-1537, 1647-1655` and `paper_en.md:251-252` / `report_zh.md:261-262`
- **Observation**: In binary LOO, within any trajectory $i$, `loo_p_for_right = (n_r - 1)/(m - 1)` is strictly lower than `loo_p_for_left = n_r/(m - 1)` by `1/(m - 1)`, making within-trajectory `(RIGHT, LEFT)` pairs discordant (`0` rather than `0.5` tie); similarly, `L0_LOTO` on Near-6 yields `ROC-AUC = 0.4660 < 0.50` due to leave-one-trajectory-out negative correlation with the excluded trajectory. Notice that `100× Split-Half` (`0.5636 ± 0.0183`) avoids the within-trajectory LOO pair effect and closely agrees with LOO (`0.5711`).
- **Recommendation**: Add a brief technical note explaining why `L0_LOTO` AUC is `< 0.50` (`0.4660`) on Near-6 and noting that agreement between LOO (`0.5711`) and 100× Split-Half (`0.5636`) confirms negligible distortion.

#### `[MIN-03]` Even-Sample Median Definition Discrepancy for `center` Neurons (`131,352` vs. `131,284`)
- **Location**: `release/methodological_notes/verify_hemisphere_annotations.py:219` vs. `release/scripts/generate_publication_figures.py:1299`
- **Observation**: For the `n = 98` (even) `center` neurons in FlyWire `v3.1.0`, `cx[48] = 131,216` and `cx[49] = 131,352`. `verify_hemisphere_annotations.py:219` uses `xs_sorted[n // 2] = 131,352` (`131.4k` in text), whereas `generate_publication_figures.py:1299` uses `np.median(...) = 131,284.0` (`131.3k` in Fig 6C legend).
- **Recommendation**: Use `statistics.median(xs_sorted)` in `verify_hemisphere_annotations.py:219` (giving `131,284` / `131.3k`) so the script, notes, manuscripts, and Figure 6C legend agree to the last digit.

#### `[MIN-04]` Cross-Process Unpatched Crash Signal on Apple Silicon (`SIGSEGV` vs. `SIGTRAP`)
- **Location**: `release/methodological_notes/01_brian2_rng_buffer_bug.md:4,15,77,179-180`, `release/paper_en.md:308`, `release/report_zh.md:331`
- **Observation**: Running `repro_brian2_rng_bug.py` during this review reproduced the unpatched cross-process crash cleanly (`"crashed_as_expected": true`), but exited with `returncode = -5` (`SIGTRAP`) rather than `-11` (`SIGSEGV`) due to arm64 virtual address/malloc-zone layout variation across runs.
- **Recommendation**: Note parenthetically that dereferencing a foreign/stale heap pointer triggers a native fatal signal (`SIGSEGV` `-11`, or occasionally `SIGBUS`/`SIGTRAP` on macOS arm64 depending on virtual address layout).

#### `[MIN-05]` Minor Visual Polish Across Figures 1, 2, 4, 5, and 6
- **Locations**: `release/scripts/generate_publication_figures.py`
  1. **Fig 1 Panel D**: Legend box overlaps the flat bottom tail (`180–500 ms`) of `Transient recovery (-0.1 mV)`; moving the legend to `loc="center right"` or `(0.98, 0.35)` frees the bottom curve cleanly.
  2. **Fig 2 Panel C**: The red arrow pointing to `DNa11-L` slightly touches the bold numeral `2`; terminating `xy=(2.32, ...)` avoids the digit.
  3. **Fig 4 Panel A & Fig 6 Panel B**: Bottom-anchored legends sit directly over the lower portions of the blue stacked bars; moving them below the x-axis (as done cleanly in Fig 5 Panel B) improves visual polish.
  4. **Fig 5 Panel A**: Numeric labels `87.5%` (below `L1 Macro`) and `87.50%` (below `L5_Bayes Holdout`) slightly graze the red dashed / teal dotted lines; a `3–4 pt` vertical/horizontal nudge clears both completely.

#### `[MIN-06]` Document `249.6 MB` (SI) vs. `238 MiB` (Binary) Disk Snapshot Units Consistently
- **Locations**: `paper_en.md:13,86`, `report_zh.md:132,333`, `RELEASE_GUIDE.md:41,42,205`
- **Observation**: `exp2/brain_snapshot.pkl` is `249,603,362 bytes` = `249.60 MB` (SI) = `238.04 MiB` (binary). Manuscripts cite `249.6 MB` while `RELEASE_GUIDE.md` cites `238 MB` without specifying `MiB`.
- **Recommendation**: Write `238 MiB (249.6 MB)` in `RELEASE_GUIDE.md` for unambiguous consistency.

#### `[MIN-07]` Explicitly Note `exp3/pilots/p9_220` Historical Hash Drift in Release Guide
- **Location**: `experiments/baseline/historical_result_hashes.sha256` & `release/RELEASE_GUIDE.md:29`
- **Observation**: Checking `experiments/baseline/historical_result_hashes.sha256` (created `Sep 13 14:28`) shows `781/783` exact matches; the 2 mismatches are `exp3/pilots/p9_220/{brain_snapshot.pkl, pilot_summary.json}`, which were regenerated 20 minutes later (`Sep 13 14:48`) during the original Exp 3 pilot session—not during the current release.
- **Recommendation**: Mention this historical pilot refresh in `RELEASE_GUIDE.md` (or exclude `historical_result_hashes.sha256` from the public repo if `brain_snapshot.pkl` files are excluded) so external auditors do not mistake the `Sep 13` pilot refresh for tampering.

---

## Mandatory Pre-Acceptance Verification Checklist

- [x] **`MOD-01`**: `release/paper_en.md:187` Group B per-condition flip range corrected to `3.6%–24.0%` (matching Fig 4B and `exp9/replay_results.csv`).
- [x] **`MOD-02`**: Fig 3 Panel C updated so the `97` `UNDECIDED` baselines are accurately labeled as *included* inside the `866` modeled rows (not *Excluded*).
- [x] **`MOD-03`**: Fig 6 Panel C x-axis unit corrected from `×10³ nm` to `×10³ voxels; 4 nm/voxel`.
- [x] **`MOD-04`**: `SpikeGeneratorGroup` (`paper_en.md:115`) replaced with `NetworkOperation` (`ReplayInputController`), and all `linear/SVD` / `SVD/linear` mentions (`README_PUBLIC.md`, `RELEASE_GUIDE.md`) replaced with `signed feature hashing + L2 logistic regression`.
- [x] **`MOD-05`**: Added (a) 7-test Bonferroni/BH-FDR multiple-testing adjustment + pooled 6-condition $\sum\chi^2 = 96.60$ ($p=0.00192$) / Fisher LRT ($p=0.0188$) & Fig 6A `p=0.055` clarification; (b) `L5_Bayes` full state (`_spikequeue`) vs. Exp 10 10-channel ML feature distinction; (c) explicit reconciliation of Exp 9 Group C vs. Exp 10b on `near_225p5_183`.
- [x] **`MOD-06`**: Bootstrap CI convention unified across `paper_en.md`, `report_zh.md`, `README_PUBLIC.md`, and Fig 5 Panel B (and `exp10b_bayes_bound_ladder.png`); `near_229p5_183` LRT $p$ corrected to `0.0805`; Fig 3 Panel A `del` → `dly`; experiment stage count unified across all documents.
- [x] **`MOD-07`**: Bibliographic fixes applied (`Bates, A. S.`, `Silversmith, W.`, Rayshubskiy et al. 2024 *eLife* harmonized, Yang et al. 2024 *Cell* volume/pages added).
- [x] **`MOD-08`**: Methodological Notes 01 & 02 updated to include Exp 10b (`23/23` RNG self-checks; `Exp 2/3–10b`).
- [x] Re-run `python release/scripts/generate_publication_figures.py` and `python release/audit/audit_all_experiments.py`, visually inspect regenerated Figs 1–6, and confirm historical `experiments/results/exp1..exp10/` remain untouched.

---

## Round 2 Re-Review & Final Sign-Off

- **Re-Review Date**: 2026-12-11
- **Final Editorial Decision**: **`APPROVE`**

All **8 `MODERATE`** issues and all **7 `MINOR`** recommendations from Round 1 have been independently verified against the updated manuscripts, methodological notes, audit artifacts, standalone verification scripts, and newly rendered publication PNGs. Zero unresolved defects and zero newly introduced regressions were found.

### Itemized Closure Matrix

| ID | Severity | Status | Round 2 Verification Evidence |
|---|---|---|---|
| `MOD-01` | `MODERATE` | **`CLOSED`** | `release/paper_en.md:187` now states `3.6%–24.0% definite flip rate per condition in Group B—ranging from 1/28 = 3.57% in near_227p5_190 to 6/25 = 24.00% in near_229p5_183—and 7.7%–25.0% in Group D`; matches Fig 4B and `exp9/replay_results.csv` exactly. |
| `MOD-02` | `MODERATE` | **`CLOSED`** | Visual inspection of regenerated `fig3_fragility_and_matched_context.png` (Panel C) confirms `Baseline UNDECIDED (included): 97/866 (11.2%)` with clean layout and zero text collisions. |
| `MOD-03` | `MODERATE` | **`CLOSED`** | Visual inspection of regenerated `fig6_exp10b_heterogeneity_and_methodological_notes.png` (Panel C) confirms x-axis label `Soma X coordinate (×10³ voxels; 4 nm/voxel; anatomical LEFT < midline < RIGHT)`. |
| `MOD-04` | `MODERATE` | **`CLOSED`** | `SpikeGeneratorGroup` removed (`0` matches across all release docs; replaced by `NetworkOperation` / `ReplayInputController` in `paper_en.md`). All `SVD` references purged (`0` matches across `README_PUBLIC.md` and `RELEASE_GUIDE.md`; replaced with signed feature hashing + `StandardScaler` + L2 `LogisticRegression`). |
| `MOD-05` | `MODERATE` | **`CLOSED`** | `paper_en.md` and `report_zh.md` both now report 7-test Bonferroni/BH-FDR adjustments (`near_229p5_184`: LRT `0.0611`, Pearson $\chi^2$ `0.0477`, permutation `0.0392`; 3 borderline conditions non-significant) alongside pooled 6-NB $\sum\chi^2 = 96.60$ ($df=60, p=0.00192$) and Fisher LRT $p=0.0188$; Fig 6A adds subtitle `Uncorrected Beta-Binomial LRT p-values (pooled 6-NB χ² p=0.0019)` and prints `p=0.055` for `near_300_180`. Both manuscripts explicitly explain the `_spikequeue` full-state vs. 10-channel ML upper-bound distinction and reconcile Exp 9 Group C (`near_225p5_183`, `66.7%`) vs. Exp 10b (`near_225p5_183`, LRT $p=0.3651$). |
| `MOD-06` | `MODERATE` | **`CLOSED`** | Unstratified trajectory-cluster bootstrap 95% CIs are now 100% consistent across `paper_en.md`, `report_zh.md`, `README_PUBLIC.md`, and regenerated `fig5_exp10_exp10b_predictability_ladder.png` Panel B (`[0.0023, 0.0281]`), which is byte-identical (SHA256 match) to `experiments/results/exp10b/exp10b_bayes_bound_ladder.png`. `near_229p5_183` LRT $p$ is harmonized to `0.0805` in `paper_en.md`, `report_zh.md`, and `number_traceability_table.md` (with `report_zh.md:319` transparently noting raw `0.0804504...` rounding to `0.0805`). Fig 3A uses `dly` (`#09`, `#17`). Stage phrasing is unified across all 4 documents (`13 sequential experiments (Exp 1–10b)` / `13 项递进实验（Exp 1–10b）`; `11-stage` and `十阶段` purged). |
| `MOD-07` | `MODERATE` | **`CLOSED`** | `Eichler, A. S.` → `Bates, A. S.` (`report_zh.md`, `README_PUBLIC.md`), `Silicki, W.` → `Silversmith, W.` (`paper_en.md`), Rayshubskiy et al. harmonized to `(2024)` *eLife* in both manuscripts, and Yang et al. (2024) completed with `*Cell*, 187(22), 6290–6308.e27`. |
| `MOD-08` | `MODERATE` | **`CLOSED`** | `01_brian2_rng_buffer_bug.md` updated to `Exp 2–10b` and `23/23` verified `rng_buffer_selfcheck.json` files (`22/22` purged); `02_upstream_dna02_p9_hemisphere_inversion.md` updated to `Exp 3–10b`. |
| `MIN-01` | `MINOR` | **`CLOSED`** | Footnote explaining tiny negative `I(Y; L_0)_MM` artifact added to entropy decomposition tables. |
| `MIN-02` | `MINOR` | **`CLOSED`** | `L0_LOTO` negative-correlation AUC (`0.4660`) and LOO (`0.5711`) vs. 100× Split-Half (`0.5636`) agreement explicitly noted in `paper_en.md` and `report_zh.md`. |
| `MIN-03` | `MINOR` | **`CLOSED`** | `verify_hemisphere_annotations.py` executed cleanly (exit 0) and now reports standard median `center median=131284` (`131.3k`), matching Fig 6C and all release documents (`131,352` / `131.4k` purged). |
| `MIN-04` | `MINOR` | **`CLOSED`** | `01_brian2_rng_buffer_bug.md` notes macOS arm64 native fatal signal variability (`SIGSEGV` / `SIGBUS` / `SIGTRAP`). |
| `MIN-05` | `MINOR` | **`CLOSED`** | Visual re-inspection of all 6 regenerated PNGs confirms clean spacing: Fig 1D legend moved clear of green tail, Fig 2C red arrow clear of `2`, Fig 4A and Fig 6B legends relocated neatly below x-axes, and Fig 5A `87.5%`/`87.50%` labels moved clear of trend lines. |
| `MIN-06` | `MINOR` | **`CLOSED`** | `RELEASE_GUIDE.md` clarifies `238 MiB (249.6 MB)` snapshot sizing. |
| `MIN-07` | `MINOR` | **`CLOSED`** | `RELEASE_GUIDE.md` documents the `Sep 13 14:48` `exp3/pilots/p9_220` historical refresh (`781/783` in `historical_result_hashes.sha256`). |

### Final Pipeline & Immutability Sign-Off
- `release/audit/audit_all_experiments.py`: Exit `0`, `overall_status=PASS_WITH_DOCUMENTED_METADATA_NOTES`, `23/23` RNG self-checks verified, `data.sha256` PASS, annotations `v2.1.0`/`v3.1.0` PASS.
- `release/methodological_notes/verify_hemisphere_annotations.py`: Exit `0`, `center median=131284`, all 12 named neurons verified.
- Historical immutability: `git status --short` and filesystem mtime checks confirm **zero modifications** to `experiments/results/exp1..exp10/`.

**Sign-Off**: All mandatory scientific, statistical, visual, bibliographic, and reproducibility gates are satisfied. The manuscript package, figures, audit suite, and community methodological notes are **`APPROVED`** for release.
