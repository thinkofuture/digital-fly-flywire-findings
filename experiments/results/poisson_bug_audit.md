# PoissonInput 重复注册 bug audit

## STATUS

**CLEAN**

Exp3B–Exp7 的历史运行路径均未把重复的 `(left_input_hz, right_input_hz)` 传给实际的 P9 input initializer，因此没有历史结果需要修复或重跑。Exp8 当前实现已确认通过 `unique_rate_specs(...)` 去重；Exp8 本身属于已 **CORRECTED** 状态。

本次没有启动任何新的 Brian2 模拟，没有修改历史结果文件、decision rule、model、connectome 或 backend。

## 审计判据

bug 的实际触发条件是：使用 `BoundaryPerturbationExperiment.initialize_conditions`，并在 `specs` 中为同一个 P9 rate pair 创建多组 `PoissonInput`。该函数按每个 spec 直接创建输入对象；重复 rate pair 会留下重复的网络输入对象。

仅有多个 seed 不足以触发 bug。若多个 seed 通过 `prepare_condition(...)` 复用已经注册的输入对象，则不会重复注册。

## Affected experiments

### Exp3B — NOT AFFECTED

- 使用 `decision_boundary_scan.BoundaryExperiment._cached_p9_input`，cache key 是 `(side, rate_hz)`，本身按 rate 去重。
- 主扫描使用固定 seed 783；seed-stability 只复用相同的 cached input objects。
- 541 个扫描 rate pairs 全部唯一。
- baseline、P9 input、DNa02 L/R spike counts、choice map、seed-stability 统计均未受影响。

证据：

- `experiments/decision_boundary_scan.py:171-188`
- `experiments/decision_boundary_scan.py:354-378`
- `experiments/decision_boundary_scan.py:546-612`
- `experiments/results/exp3b/boundary_scan.csv`
- `experiments/results/exp3b/seed_stability.csv`

历史核心结果保持有效：541 个 boundary rows；choice 为 LEFT 67、RIGHT 335、UNDECIDED 139；DNa02 L/R 总 spike count 为 5586/9067。

### Exp3C — NOT AFFECTED

- `BoundaryPerturbationExperiment.initialize_conditions` 的实现存在潜在重复注册风险，但本次实际传入的 `load_condition_specs()` 只有 5 个 rate pairs，5 个均唯一。
- seed-only control 通过 `prepare_condition(...)` 改变 seed，没有再次调用 initializer。
- 因此 baseline、P9 input、ΔV trial choice、DNa02 counts 和 zero-flip 结论均未受影响。

证据：

- `experiments/decision_flip_boundary_test.py:123-157`
- `experiments/decision_flip_boundary_test.py:252-318`
- `experiments/decision_flip_boundary_test.py:687-710`
- `experiments/results/exp3c/trial_summary.csv`

历史核心结果保持有效：1320 trials、0 choice flip。

### Exp4 — NOT AFFECTED

- `CausalExperiment` 继承 Exp3C 的 snapshot/input machinery。
- `decision_causal_map.py` 使用 `exp3c.load_condition_specs()` 的 5 个唯一 rate pairs。
- causal intervention 和 microperturbation 只改变神经元状态/干预，不重新注册 P9 input。
- baseline、P9 input、choice、DNa02 counts 和 candidate sensitivity 统计均未受影响。

证据：

- `experiments/decision_causal_map.py:537-542`
- `experiments/decision_causal_map.py:1141-1169`
- `experiments/results/exp4/run_metadata.json`
- `experiments/results/exp4/intervention_results.csv`

历史核心结果保持有效：1130 causal trials、26 choice flips、88 decision-sensitive neurons、400 microperturbation trials 且 0 flips。

### Exp5 — NOT AFFECTED

- Exp5 的 `build_contexts(...)` 使用 Exp3C 的 5 个唯一 rate specs。
- 后续 single-stage / multi-stage spike trials 只调用 `prepare_condition(...)` 和 snapshot restore，不重新初始化 P9 inputs。
- baseline、perturbed choice、DNa02 counts、17 个 single-spike flip cases 和 minimal perturbation 结论均未受影响。

证据：

- `experiments/minimal_spike_perturbation.py:1122-1149`
- `experiments/minimal_spike_perturbation.py:1169-1249`
- `experiments/minimal_spike_perturbation.py:1415-1422`
- `experiments/results/exp5/run_metadata.json`

历史核心结果保持有效：520 trials、17 choice flips，全部为 RIGHT→LEFT。

### Exp6 — NOT AFFECTED

- Exp6 的 context loop 确实使用多个 seed，但这些 context specs 没有直接传给 initializer。
- `all_rate_specs` 明确只从 4 个 near-boundary rate pairs 和 2 个 stable rate pairs 各创建一条 spec，共 6 个唯一 rate pairs。
- 多 seed 只发生在后续 `prepare_context(...)` / `prepare_condition(...)`，不会叠加 PoissonInput。
- baseline、P9 input、DNa02 counts、flip rate、same-direction/reverse-direction 统计均未受影响。

证据：

- `experiments/spike_flip_robustness.py:259-279`
- `experiments/spike_flip_robustness.py:1134-1163`
- `experiments/results/exp6/run_metadata.json`
- `experiments/results/exp6/trial_summary.csv`

历史核心结果保持有效：744 trials、366 applied trials、25 flips，其中 23 个 same-direction flips、2 个 reverse-direction flips。

### Exp7 — NOT AFFECTED

- Exp7 先生成 18 个 context specs，包含多个 seed。
- 传入 initializer 前，`all_specs` 通过 `(condition_id, condition_group, left_input_hz, right_input_hz)` 字典 key 压缩为 4 个 entries；4 个 rate pairs 唯一。
- 后续对每个 seed 只调用 `prepare_context(...)` / `prepare_condition(...)`。
- pre-state feature、flip/no-flip labels、feature statistics 和 grouped model 结果均未受影响。

证据：

- `experiments/context_sensitivity_analysis.py:318-339`
- `experiments/context_sensitivity_analysis.py:1356-1382`
- `experiments/results/exp7/context_features.csv`
- `experiments/results/exp7/prediction_results.json`

历史核心结果保持有效：43 feature rows、5 个 model-eligible choice flips、small decision tree ROC-AUC 0.6774；原结论仍应保持 exploratory。

### PARTIALLY AFFECTED / AFFECTED

没有发现实际运行中属于 PARTIALLY AFFECTED 或 AFFECTED 的 Exp3B–Exp7。

Exp3C、Exp4、Exp5、Exp6、Exp7 所依赖的 initializer 仍有潜在代码风险：未来若直接传入重复 rate specs，可能重新触发 bug。但本次历史运行的实际 specs 均已核对为唯一，不能据此把历史结果标记为受影响。

## Changed results

没有实际变化的核心数字：

- choice：0
- DNa02 L/R spike counts：0
- flip rate：0
- 核心统计：0

由于没有确认受影响的 Exp3B–Exp7，按要求没有启动 fixed simulation。old vs fixed 的审计比较依据是 initializer spec 的精确去重检查，而不是用不同输入重新模拟后“碰巧”得到相同结果。

对应 machine-readable 比较结果：

- `experiments/results/audit/fixed/old_vs_fixed.csv`
- `experiments/results/audit/fixed/poisson_registration_audit.json`

## Conclusions

- Exp3B 的 boundary / seed-stability 结论仍成立。
- Exp3C 的无 ΔV choice flip 结论仍成立。
- Exp4 的 causal candidate / decision-sensitive neuron 结论仍成立。
- Exp5 的 17 个 single-spike flip cases 仍成立。
- Exp6 的 context-dependent flip、反向 flip 现象仍成立。
- Exp7 的 pre-state association 结果仍成立，但原有 exploratory 限定不变。
- Exp8 当前已经不会重复注册 PoissonInput：14 个 context/seed specs 经 `unique_rate_specs(...)` 压缩为 4 个 initializer specs。

## Files

审计报告：

- `experiments/results/poisson_bug_audit.md`

审计及 fixed-side 校验文件：

- `experiments/results/audit/fixed/README.md`
- `experiments/results/audit/fixed/poisson_registration_audit.json`
- `experiments/results/audit/fixed/old_vs_fixed.csv`

Exp3B–Exp7 没有 fixed simulation result files，因为没有实验被判定为实际受影响。历史 `experiments/results/exp3b` 至 `experiments/results/exp7` 文件均未修改。
