# Whole-Brain Determinism, Single-Spike Fragility, and Bayes-Optimal Choice Predictability in the FlyWire v783 *Drosophila* Connectome Model

[![Model](https://img.shields.io/badge/Connectome-FlyWire%20v783%20(138%2C639%20neurons)-1B4F72)](#overview)
[![Simulator](https://img.shields.io/badge/Simulator-Brian2%202.8.0.4%20(CPU%20C%2B%2B%2FCython)-2E86C1)](#quickstart-verification--reproduction)
[![Audit](https://img.shields.io/badge/Audit-100%25%20Traceable%20(Exp%201%E2%80%9310b)-117A65)](release/audit/number_traceability_table.md)
[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-566573)](LICENSE)

> **Positioning & Scope**: A mechanistic, end-to-end study across **13 sequential experiments (Exp 1–10b)** of bit-exact determinism, microscopic perturbation sensitivity, single-spike causal leverage, and information-theoretic choice predictability in the **unpruned** FlyWire v783 adult *Drosophila* leaky integrate-and-fire (LIF) whole-brain model (**138,639 neurons**, **15,091,983 weighted connectivity rows**; Shiu et al. 2024 *Nature*). All claims strictly concern this computational connectome model under controlled Poisson sensory/command drive—this work makes **no** claims about biological "free will" or human agency.

<details>
<summary><strong>中文概要 / Chinese Summary（点击展开）</strong></summary>

本研究在未裁剪的 **FlyWire v783 成年果蝇全脑 LIF 模型**（138,639 个神经元、15,091,983 条突触连接记录；Shiu et al. 2024 *Nature*）上，围绕 **P9（DNp09）左右非对称驱动 → DNa02 左右转向读出** 范式，系统完成了 **13 项递进实验（Exp 1–10b）**与全链条数据审计：

1. **严格确定性与局部放大**：在锁定环境中，全脑仿真及全状态磁盘快照恢复可达到 **100% 逐 bit 相等**；在糖觉 200 Hz 网络中，最小 `10⁻⁴ mV` 单神经元电压微扰即可触发下游脉冲分歧（`0.01 mV` 触发显著分歧），但在 P9→DNa02 决策范式下，总计 **2,040 次** 跨稳态/近边界亚阈值微扰（Exp 3 / 3C / 4）均未引起 **1 次** 决策翻转（`0/2040`）。
2. **单脉冲因果杠杆与极端语境脆弱性**：仅改变 **1 个关键神经元上的 1 个脉冲**（Exp 5，17/520 次翻转，如 `DNa11`、`DNpe024`）即可翻转宏观转向决策；但在严格匹配语境与时间窗口后（Exp 8），单脉冲翻转率骤降至 **0.81%（7/866）**，且常规前态分类器全线回落至随机水平（ROC-AUC 0.41–0.48）。
3. **高维预测悖论的消解与 Bayes 最优可预测性上限（Exp 10 → Exp 10b）**：Exp 10 中直接基于 138 万维全脑状态 $S_{100}$ 拟合**符号特征哈希（1,024 维，含偶数模数同号退化 bug）+ StandardScaler + L2 逻辑回归**分类器时，平衡准确率反而低于仅用 2 维输入速率的 `L0`（`0.735` vs `0.875`）。Exp 10b 通过对全部 121 条轨迹各做 $K=30$ 次**全新独立 Poisson 续跑**（共 **3,630 次**精确回放），绕过有限样本过拟合直接测得 $S_{100}$ 的真实 Bayes 最优上限：在全部 7 条件下 LOO 平衡准确率达 **0.8841**（非分层轨迹聚类 Bootstrap 95% CI `[0.8622, 0.9001]`，ROC-AUC **0.8987**），在 Exp 10 严格独立测试集上与 `L0` 持平（BalAcc `0.8750` vs `0.8750`，$\Delta$AUC = `+0.0015`）。信息论分解表明：全部条件下不确定性中 **48.99%** 来自外部输入速率 $L_0$、仅 **1.96%**（`0.0196 bits`）来自完整内部脑态 $S_{100}\mid L_0$、其余 **49.05%** 为未来随机输入导致的不可约不确定性；在 6 个近边界条件下，**97.06%** 的决策不确定性来自未来随机输入，内部全脑状态仅贡献 **2.94%**（`0.0187 bits`），但单个条件内存在统计学显著的脑态异质性（如 `near_229p5_184`，未校正 LRT $p=0.0087$，置换检验 $p=0.0056$）。
4. **两项可直接回馈社区的方法学副产物**：(a) 定位并无侵入修复 **Brian2 2.8.0.4 Cython Runtime RNG 缓冲裸指针序列化导致跨进程原生崩溃（通常为 `SIGSEGV (-11)`，在 macOS arm64 上亦可能表现为 `SIGBUS (-10)` / `SIGTRAP (-5)`）** 的底层缺陷；(b) 检出并经 FlyWire `v2.1.0`/`v3.1.0` 官方注释与全脑 `soma_x` 矢状中线双验证了上游示例代码中 **`DNa02`、`P9 (DNp09)`、`DNa01`、`MN9` 共 4 对 8 神经元的左右半球标反** 及单侧刺激列表问题。

- 完整公开发布整理指南与多渠道发帖/提单模板见：[`release/RELEASE_GUIDE.md`](release/RELEASE_GUIDE.md)
- 全链条数字可溯源审计表见：[`release/audit/number_traceability_table.md`](release/audit/number_traceability_table.md)

</details>

---

<!-- When publishing this file as the public repository's root README.md, the relative path below resolves directly on GitHub. -->
<p align="center">
  <img src="release/figures/fig5_exp10_exp10b_predictability_ladder.png" alt="Unified Predictability Ladder and Miller-Madow Entropy Decomposition across Exp 10 and Exp 10b" width="100%">
</p>
<p align="center">
  <em><strong>Main Result (Figure 5):</strong> Left: Unified predictability ladder reconciling the apparent Exp 10 high-dimensional classifier dip (<code>L5</code> signed feature hashing [1,024 buckets, even-modulus sign bug] + StandardScaler + L2 LogisticRegression balanced accuracy = 0.735 vs. <code>L0</code> = 0.875) via Exp 10b's direct Bayes-optimal bound (121 trajectories &times; K=30 = 3,630 fresh replays: LOO BalAcc = 0.8841 [0.8622, 0.9001] unstratified cluster bootstrap 95% CI, ROC-AUC = 0.8987; strict Exp 10 holdout = 0.8750 vs. <code>L0</code> 0.8750), while fixing future input ticks (<code>L6</code>) restores 1.0000 bit-exact determinism. Right: Miller-Madow entropy decomposition showing that 49.05% of binary choice entropy across all 7 conditions—and <strong>97.06%</strong> across the 6 near-boundary conditions—is irreducible future input stochasticity, with complete whole-brain state <code>S<sub>100</sub></code> contributing a small but non-zero 1.96%–2.94% beyond <code>L0</code>.</em>
</p>

---

## Key Scientific Findings

1. **Bit-Exact Determinism Coexists with Asymmetric Sub-Threshold Amplification (Exp 1–3C)**
   Under fixed seeds and exact snapshot restoration, the unpruned 138,639-neuron network reproduces spike trains identically to the last bit (`1,700/1,700` spikes in Exp 1; `0/8,351` and `0/1,075` event mismatches across full 249.6 MB disk snapshots in Exp 2 & Exp 3). In the sugar-GRN network, micro-voltage perturbations as small as `1e-4 mV` alter downstream spike timing and `0.01 mV` triggers marked divergence (`55/300` trials, Exp 2). Yet in the P9 → `DNa02` steering paradigm, **0 out of 2,040** sub-threshold single-neuron $\Delta V$ trials—even directly adjacent to a `1.0 Hz` decision boundary (Exp 3: `0/320`; Exp 3C: `0/1,320`; Exp 4 top-10 targets: `0/400`)—flipped the macroscopic turn choice, whereas changing the stochastic input seed alone flipped **30.56% (`11/36`)** of near-boundary trials.

2. **Single-Spike Causal Leverage Is Real but Extremely Context-Fragile (Exp 4–8)**
   Crossing from sub-threshold $\Delta V$ to discrete spike interventions reveals sharp causal sensitivity: silencing or adding `+1` spike across 113 candidates produces **26/1,130 (`2.30%`)** choice flips (88 decision-sensitive neurons, Exp 4), and perturbing a **single spike** (add, delete, or timing shift) flips steering in **17/520 (`3.27%`)** trials (Exp 5, led by `DNa11` and `DNpe024`, with `0` control flips). However, once evaluated across broader contexts (`25/366` applied = `6.83%` in Exp 6) and strictly matched mid-trajectory states (`DNpe024-R`, Exp 8), the flip rate drops to **0.81% (`7/866`: 4 R→L, 3 L→R)** and standard pre-state classifiers collapse to chance (`ROC-AUC = 0.41–0.48`), highlighting why uncontrolled identifier leakage in Exp 7 (`identifier_only` AUC `0.8032`) had to be eliminated via matched-context controls.

3. **Exact Variability Decomposition Separates Brain-State and Future-Input Contributions (Exp 9)**
   Using fixed event-tick replay (`545/545` exact; `PoissonInput` disabled during continuation), Group A (same $S_{100}$, same future input) is **100/100 bit-identical (`0%` flip)**. Varying only future Poisson spike trains from the same brain state (Group B, $n=145$) yields a **12.70%** definite flip rate (`24.14%` total change including `13.10%` `UNDECIDED`), while varying only the burn-in brain state under an identical future input train (Group C, $n=150$) yields a **13.33%** definite flip rate (`0%` `UNDECIDED`). Both internal state and future input independently alter near-boundary outcomes.

4. **Resolving the High-Dimensional Predictability Paradox (Exp 10 → Exp 10b)**
   In Exp 10 (`1,210` replays; `1,000` balanced binary subset across 121 trajectories), projecting high-dimensional neural features through **signed feature hashing (1,024 buckets, even-modulus sign bug) + StandardScaler + L2 LogisticRegression** caused 5-fold grouped-CV balanced accuracy to **drop** from `0.875` (`L0` environment rates, 2 features; `L1` macro state, 36 features) down to `0.566` (`L2`, 14,176 features), `0.553` (`L3`, 50,036 features), and `0.735` (`L5`, full $S_{100}$, 1,386,426 raw features). Exp 10b resolves this directly—without relying on any finite-sample feature extractor—by reconstructing all **121/121** Exp 10 states bit-identically and running **$K=30$ independent fresh continuations per trajectory (`3,630` trials; `3,105` definite, `525` `UNDECIDED` [14.46%])**. The direct Bayes-optimal estimator confirms that Exp 10's `L5 < L0` dip was **finite-sample high-dimensional overfitting**, not information loss: the true $S_{100}$ Bayes bound reaches **0.8841** LOO balanced accuracy (`unstratified cluster bootstrap 95% CI [0.8622, 0.9001]`, ROC-AUC **0.8987** `[0.8757, 0.9139]`, Brier **0.1042**), and on Exp 10's strict `1,000`-sample holdout matches `L0` in balanced accuracy (`0.8750` vs. `0.8750`) with a slight AUC edge (`0.8772` vs. `0.8757`, $\Delta$AUC = `+0.0015`).

5. **Irreducible Future Stochasticity Dominates Near the Decision Boundary (Exp 10b Information Decomposition)**
   Under Miller-Madow bias-corrected entropy decomposition:
   - **All 7 conditions** ($H_2(Y) = 0.9983$ bits): **48.99%** is explained by external input rates $L_0$ (`0.4890` bits), **1.96%** (`0.0196` bits, `95% CI [0.0075, 0.0273]`) is incremental mutual information in complete internal brain state $S_{100}$ beyond $L_0$, and **49.05%** (`0.4897` bits) is irreducible future input randomness.
   - **6 near-boundary conditions** ($H_2(Y) = 0.6381$ bits; 66 trajectories / 1,640 definite trials, `17.17%` `UNDECIDED`): **97.06%** of choice uncertainty is irreducible future stochasticity, while complete internal brain state $S_{100}$ carries a modest but real **2.94%** (`0.0187` bits, `95% CI [0.0023, 0.0281]`; LOO ROC-AUC `0.5711` `[0.5019, 0.6160]`). Within individual fixed-rate conditions, Beta-Binomial likelihood-ratio and 10,000-permutation $\chi^2$ tests detect statistically significant state heterogeneity (strongest in `near_229p5_184`: LRT $p = 0.0087$, perm $p = 0.0056$, $\sigma_{\text{traj}} = 0.0934$).

---

## Community Methodological Contributions

Two independent, reusable software and annotation findings emerged during verification and are packaged with standalone reproducible scripts:

| # | Methodological Finding | Impact & Verification | Note & Standalone Script |
|---|---|---|---|
| **01** | **Brian2 2.8.0.4 Cython Runtime RNG Buffer Raw-Pointer Crash Bug** | `RuntimeDevice.get_random_state()` (`brian2/devices/device.py:576-590`) serializes the raw 64-bit C heap pointer (`np.intp`) to the 20,000-`double` RNG buffer instead of its values. Cross-process `Network.restore(..., restore_random_state=True)` immediately crashes with a native fatal signal (**`SIGSEGV` (`-11`)**, or occasionally **`SIGBUS` (`-10`)** / **`SIGTRAP` (`-5`)** on macOS arm64 depending on virtual address layout), and in-process restores past `_BUFFER_SIZE = 20000` trigger **use-after-free / double-free**. Our non-intrusive process-local fix (`experiments/initial_state_sensitivity.py:68-121`) is verified by **23/23** `rng_buffer_selfcheck.json` artifacts (`exact_equality: true` across 30,000 uniform + 30,000 normal draws). | [Note 01](release/methodological_notes/01_brian2_rng_buffer_bug.md)<br>[`repro_brian2_rng_bug.py`](release/methodological_notes/repro_brian2_rng_bug.py) |
| **02** | **Upstream Hemisphere Label Inversion (`DNa02`, `P9`, `DNa01`, `MN9`) & Unilateral Stimulus Lists** | In upstream `code/paper-phil-drosophila/example.ipynb` (Cell 3) and `code/benchmark.py` (lines 91–94), **4 pairs (8 neurons)**—including `P9_left/right` (`DNp09`) and `DNa02_left/right`—have left/right labels **inverted** relative to official FlyWire `v2.1.0` & `v3.1.0` annotations (`100%` cross-version agreement) and the global 3D anatomical sagittal midline (`soma_x` median in `4 nm` voxels: left `77,736`, center `131,284`, right `183,856`). Additionally, `#Bilateral JO-CE` (`all_JOs`, `209/209`) and `sugar_GRNs` (`23/23` in notebook; `21/21` in `benchmark.py`) are **100% unilateral (`left`)**. All experiments Exp 3–10b enforce official FlyWire `side` via `code/annotation_loader.py`. | [Note 02](release/methodological_notes/02_upstream_dna02_p9_hemisphere_inversion.md)<br>[`verify_hemisphere_annotations.py`](release/methodological_notes/verify_hemisphere_annotations.py) |

---

## Experiment Summary (Exp 1 → Exp 10b)

Every number below is machine-verified directly against raw CSV/Parquet/JSON outputs in [`release/audit/number_traceability_table.md`](release/audit/number_traceability_table.md) and [`release/audit/full_audit_manifest.json`](release/audit/full_audit_manifest.json) (overall audit status: `PASS_WITH_DOCUMENTED_METADATA_NOTES`).

| Exp | Paradigm & Scale | Key Audited Quantitative Outcomes | Script |
|---|---|---|---|
| **Exp 1** | Determinism & sugar GRN outgoing silencing (`0.1 s` / `1.0 s`, C++ standalone) | `A1 = A2 = 1,700` spikes (`339` active, bit-exact); silenced `B = 472` spikes (`21` active, Jaccard `0.061947`); `1 s` ext = `17,058` spikes; `15/15` SHA256 match | `experiments/determinism_test.py` |
| **Exp 2** | Initial-state micro-$\Delta V$ sensitivity (`30` neurons &times; `10` $\Delta V$ = `300` trials, Sugar 200 Hz) | `206/300` (`68.67%`) exact equality; `55/300` (`18.33%`) marked divergence; `39/300` recovery; `0/300` direct threshold crossing; min $\|\Delta V\|$ any effect = `0.0001 mV`, marked = `0.01 mV`; disk snapshot bit-exact (`0/8,351` mismatches) | `experiments/initial_state_sensitivity.py` |
| **Exp 3** | Symmetric P9 (`200/200 Hz`) steering $\Delta V$ test (`40` neurons &times; `8` $\Delta V$ = `320` trials) | Baseline `RIGHT` (`DNa02` L=13, R=16); **`0/320` choice flips** (`13/320` neural effect, `0` UNDECIDED); `0/20` noise-control flips; disk snapshot bit-exact (`0/1,075` mismatches) | `experiments/decision_flip_test.py` |
| **Exp 3B** | Asymmetric P9 L/R boundary scan & seed stability (`541` pairs + `23 × 12 = 276` seed runs) | `67` LEFT / `335` RIGHT / `139` UNDECIDED (`25.69%`); min L↔R input flip = **`1.0 Hz`** (`(223.5, 180)` → `(224.5, 180)`) | `experiments/decision_boundary_scan.py` |
| **Exp 3C** | Near-boundary micro-$\Delta V$ test (`33` neurons &times; `8` $\Delta V$ &times; `5` conds = `1,320` trials) | **`0/1,320` $\Delta V$ choice flips** (`0` direct threshold crossings) vs. **`11/36` (`30.56%`)** seed-only control flips | `experiments/decision_flip_boundary_test.py` |
| **Exp 4** | Causal map (`113` candidates, `1,130` silence/`+1`-spike trials) + top-10 micro-$\Delta V$ (`400` trials) | **`26/1,130` (`2.30%`)** causal choice flips (`24` R→L, `2` L→R); `88/113` decision-sensitive neurons; **`0/400`** follow-up micro-$\Delta V$ flips | `experiments/decision_causal_map.py` |
| **Exp 5** | Minimal single-spike perturbation (add/delete/timing shift, `520` trials; `515` single-spike) | **`17/520` (`3.27%`)** choice flips (all `17` R→L, incl. `1` timing-only); minimal effective perturbation = **`1` spike** (`DNa11` 5, `DNpe024` 4, etc.); `0` control flips | `experiments/minimal_spike_perturbation.py` |
| **Exp 6** | Single-spike robustness across contexts, seeds & windows (`744` trials: `366` applied, `378` skipped) | **`25/366` (`6.83%` applied; `3.36%` all)** choice flips (`23` R→L, `2` L→R; plus `53` → UNDECIDED); **`17/17`** canonical Exp 5 cases reproduced; `0` control flips | `experiments/spike_flip_robustness.py` |
| **Exp 7** | Exploratory pre-state predictability (`DNpe024-R`, `43` total / `36` eligible rows, `18` groups) | **`5/36`** eligible flips (`4` R→L, `1` L→R)\*; SmallTree CV AUC `0.6774` (BalAcc `0.6839`), but `identifier_only` AUC **`0.8032`** exposed seed/condition confounding | `experiments/context_sensitivity_analysis.py` |
| **Exp 8** | Matched-context mid-trajectory predictability (`DNpe024-R`, Poisson-fixed; `928` pairs / `866` model rows, `14` families)\* | **`7/866` (`0.81%`)** flips (`4` R→L, `3` L→R)\*; all state models at/below chance (LogReg AUC `0.4118`, SmallTree `0.4825`, RF `0.4484`, ID-only `0.2274`) | `experiments/matched_context_sensitivity.py` |
| **Exp 9** | Choice variability decomposition A/B/C/D (`545` exact event-tick replays) & 4-layer ladder (`N=502`) | Group A: **`100/100` exact** (`0%` flip); B (diff future): `12.70%` def. flip (`24.14%` change); C (diff state): `13.33%` def. flip; D (both): `12.70%` def. flip (`26.67%` change); Ladder AUC `0.4583` (`env`) → `0.5706` (`broader`) | `experiments/choice_variability_decomposition.py` |
| **Exp 10** | 12-layer state completeness curve (`1,210` replays, `160` UNDECIDED [`13.22%`], `1,000` balanced binary across `121` trajs) | 5-fold grouped CV: `L0` AUC `0.8676` / BalAcc `0.8750`; `L1` `0.8786` / `0.8750`; `L2`/`L3` dip to `0.5660`/`0.5530`; `L5` (1.39M feats) `0.7723` / `0.7350`; `L6` oracle (`121/121`) = **`1.0000`** | `experiments/state_completeness.py` |
| **Exp 10b** | Direct Bayes-optimal bound (`121` trajs &times; `K=30` = **`3,630`** independent fresh replays; `3,105` def., `525` U [`14.46%`]) | `12/12` verification gates; `121/121` bit-exact `L6` reconstruction; **All-7 LOO**: Acc `0.8818`, BalAcc **`0.8841`** `[0.8622, 0.9001]`, AUC **`0.8987`** `[0.8757, 0.9139]`, Brier `0.1042`; **Exp 10 holdout**: `L5` BalAcc `0.8750` vs `L0` `0.8750` ($\Delta$AUC `+0.0015`); **Entropy**: All-7 = `48.99%` $L_0$ / `1.96%` $S_{100}\mid L_0$ / `49.05%` irreducible; Near-6 = `2.94%` $S_{100}\mid L_0$ / **`97.06%`** irreducible | `experiments/exp10b_bayes_bound.py` |

> \* **Immutable Metadata Transparency Note**: Historical files under `experiments/results/` are never silently overwritten. Our automated audit explicitly flags and documents 3 minor metadata-summary discrepancies (`EXP7-META-001`, `EXP8-META-001`, `EXP8-META-002`)—such as a hardcoded `"six"` warning string in Exp 7 where CSV ground truth is `5`, and pre-deduplication counts (`1840`/`1722`) retained in Exp 8's `output_verification.json` after deduplicating `context_pairs.csv` to `928`/`868`. All values above cite the canonical CSV ground truth; see Section 2 of [`release/audit/number_traceability_table.md`](release/audit/number_traceability_table.md).

---

## Publication Figures

All 6 figures are generated deterministically from audited CSV/JSON outputs in both **300 DPI PNG** and **vector PDF** formats under [`release/figures/`](release/figures/):

| Figure | File | Content |
|---|---|---|
| **Fig 1** | [`fig1_determinism_and_amplification.png`](release/figures/fig1_determinism_and_amplification.png) ([PDF](release/figures/fig1_determinism_and_amplification.pdf)) | Exp 1 bit-exact determinism & outgoing silencing + Exp 2 sub-threshold $\Delta V$ amplification across `1e-4`–`1 mV` |
| **Fig 2** | [`fig2_boundary_and_single_spike_flips.png`](release/figures/fig2_boundary_and_single_spike_flips.png) ([PDF](release/figures/fig2_boundary_and_single_spike_flips.pdf)) | Exp 3B asymmetric P9 decision map (`1.0 Hz` flip), Exp 3/3C/4 zero $\Delta V$ flips vs. `30.56%` seed flips, Exp 4/5 single-spike causal flips |
| **Fig 3** | [`fig3_fragility_and_matched_context.png`](release/figures/fig3_fragility_and_matched_context.png) ([PDF](release/figures/fig3_fragility_and_matched_context.pdf)) | Exp 6 robustness & `UNDECIDED` transitions + Exp 7 confounding vs. Exp 8 matched-context collapse (`0.81%` flips, chance-level classifiers) |
| **Fig 4** | [`fig4_exp9_variability_decomposition.png`](release/figures/fig4_exp9_variability_decomposition.png) ([PDF](release/figures/fig4_exp9_variability_decomposition.pdf)) | Exp 9 A/B/C/D exact event-tick replay variability decomposition + 4-layer predictability ladder |
| **Fig 5** | [`fig5_exp10_exp10b_predictability_ladder.png`](release/figures/fig5_exp10_exp10b_predictability_ladder.png) ([PDF](release/figures/fig5_exp10_exp10b_predictability_ladder.pdf)) | **Main Figure**: Unified Exp 10 + Exp 10b predictability ladder (resolving `L5 < L0` overfitting) & Miller-Madow entropy decomposition |
| **Fig 6** | [`fig6_exp10b_heterogeneity_and_methodological_notes.png`](release/figures/fig6_exp10b_heterogeneity_and_methodological_notes.png) ([PDF](release/figures/fig6_exp10b_heterogeneity_and_methodological_notes.pdf)) | Per-condition posterior heterogeneity across 121 trajectories (Beta-Binomial LRT & permutation tests) + Brian2 RNG self-checks (`23/23`) & FlyWire `soma_x` hemisphere audit |

---

## Quickstart: Verification & Reproduction

### 1. Environment Setup (Apple Silicon / CPU)

Tested on macOS arm64 (Apple M4, 10 cores, 16 GiB RAM, Apple clang 17.0.0), Python `3.10.21`, Brian2 `2.8.0.4`, NumPy `1.26.4`.

```bash
# Option A: Exact locked build on macOS arm64 (recommended)
conda create -n fly-brain-mac --file experiments/conda-osx-arm64.lock.txt
conda activate fly-brain-mac

# Option B: Cross-platform minimal environment (Linux / macOS)
conda env create -f experiments/environment-macos.yml
conda activate fly-brain-mac

# Optional (macOS 16 GB RAM C++ standalone builds): cap parallel clang jobs to -j2
git apply experiments/macos-compatibility.patch
```

### 2. Core Data & Annotation SHA256 Verification

Obtain the two FlyWire v783 connectome files (`data/2025_Completeness_783.csv`, `data/2025_Connectivity_783.parquet`) from FlyWire / upstream `eonsystemspbc/fly-brain` (or our Zenodo archive) and fetch the official FlyWire annotation TSVs (`v2.1.0` & `v3.1.0`) from the pinned URLs in [`data/annotations/manifest.json`](data/annotations/manifest.json), then verify checksums:

```bash
shasum -a 256 -c experiments/data.sha256
python release/methodological_notes/verify_hemisphere_annotations.py
```

### 3. Fast Read-Only Verification (~1 Minute, Zero Simulation)

Re-verify every number across Exp 1–10b, regenerate all 6 publication figures, run both standalone methodological scripts, and re-run Exp 10b statistical analysis & `12/12` verification gates:

```bash
export MPLBACKEND=Agg PYTHONHASHSEED=783

# 1) Full-chain audit across Exp 1–10b (read-only over experiments/results/ and data/)
python release/audit/audit_all_experiments.py

# 2) Regenerate all 6 publication-grade figures (300 DPI PNG + vector PDF)
python release/scripts/generate_publication_figures.py

# 3) Reproduce Brian2 2.8.0.4 Cython RNG crash bug (SIGSEGV/-11, or SIGBUS/-10 / SIGTRAP/-5 on macOS arm64) & verify fix
python release/methodological_notes/repro_brian2_rng_bug.py

# 4) Verify FlyWire v2.1.0/v3.1.0 hemisphere inversions & unilateral stimulus lists
python release/methodological_notes/verify_hemisphere_annotations.py

# 5) Re-run Exp 10b Bayes bound analysis, 2000-rep cluster bootstrap & 12/12 checks
python experiments/exp10b_bayes_bound.py --analyze-only
```

### 4. Re-Simulating Exp 10b From Scratch (~24 Minutes on Apple M4)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=783 MPLBACKEND=Agg

# Quick 3-trajectory smoke test (~1 min)
python experiments/exp10b_bayes_bound.py --smoke --workers 2 --output-dir /tmp/exp10b_smoke

# Full 121-trajectory x K=30 (3,630 fresh replays; ~23.8 min with 4 workers on Apple M4)
python experiments/exp10b_bayes_bound.py --workers 4 --k 30 --output-dir /tmp/exp10b_repro
```

For the full 3-tier reproduction guide (including Exp 1–10 from scratch), clean repository packaging rules, and multi-channel publishing templates, see [`release/RELEASE_GUIDE.md`](release/RELEASE_GUIDE.md).

---

## Upstream Acknowledgments & References

This work builds directly upon open connectomics and computational neuroscience infrastructure:

- **Whole-Brain *Drosophila* LIF Model**: Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A., Zhou, J., Simha, N., Kang, C. H., Yu, S., Kim, J. S., Dorkenwald, S., Matsliah, A., Schlegel, P., Yu, S.-c., McKellar, C. E., Sterling, A., Costa, M., Eichler, K., Bates, A. S., Jefferis, G. S. X. E., Murthy, M., & Scott, K. (2024). *A Drosophila computational brain model reveals sensorimotor processing*. **Nature**, 634, 210–219. [`philshiu/Drosophila_brain_model`](https://github.com/philshiu/Drosophila_brain_model)
- **Multi-Backend Benchmark Harness**: [`eonsystemspbc/fly-brain`](https://github.com/eonsystemspbc/fly-brain) (pinned baseline commit `a3db62f9436074e485c0278290c2164ed6150808`).
- **FlyWire v783 Connectome & Neuron Annotations**: Dorkenwald, S. et al. (2024) *Nature* 634, 124–138; Schlegel, P. et al. (2024) *Nature* 634, 139–152; official annotation releases `v2.1.0` & `v3.1.0` from [`flyconnectome/flywire_annotations`](https://github.com/flyconnectome/flywire_annotations).
- **Spiking Neural Network Simulator**: Stimberg, M., Brette, R., & Goodman, D. F. M. (2019). *Brian 2, an intuitive and efficient neural simulator*. **eLife**, 8, e47314. [`brian-team/brian2`](https://github.com/brian-team/brian2)

---

## Scope, Limitations & Non-Claims

- **Model Abstraction**: The Shiu et al. (2024) LIF model omits dendritic compartments, synaptic plasticity, neuromodulation, gap junctions, glia, intrinsic ion-channel noise, and closed-loop sensory-motor/body feedback.
- **Paradigm Specificity**: Choice-predictability bounds (`Exp 9`, `Exp 10`, `Exp 10b`) characterize a single open-loop steering paradigm (asymmetric `P9 / DNp09` Poisson drive read out by `DNa02` L/R spike counts over a `100 ms` burn-in + `500 ms` continuation window across `7` rate conditions). Different circuits, longer integration horizons, or closed-loop sensory feedback could shift the relative shares of state vs. future-input entropy.
- **Bitwise Determinism Scope**: Bit-exact equality is verified on locked arm64 macOS (`Python 3.10.21`, `Brian2 2.8.0.4`, `Apple clang 17.0.0`, single-threaded simulation). Cross-architecture/cross-compiler floating-point bit-identity is not claimed, though statistical conclusions (Bayes bounds, entropy fractions, causal flip rates) are architecture-invariant.
- **No Philosophical Claims**: Mechanistic determinism in a simulated ODE/event-driven system, sensitivity to single spikes, or irreducible unpredictability under unobserved future Poisson inputs should **not** be extrapolated to claims regarding biological determinism, consciousness, or "free will".

## License

Code in this repository follows the upstream **GNU General Public License v2.0** ([`LICENSE`](LICENSE)). FlyWire connectome data and neuron annotations remain subject to their respective upstream open-data licenses (CC-BY 4.0 via FlyWire / Codex).
