# 全脑连接组中的决策不可预测性分解：FlyWire v783 果蝇全脑模型实证研究

[English](README.md) | **简体中文**

[![连接组](https://img.shields.io/badge/Connectome-FlyWire%20v783%20(138%2C639%20神经元)-1B4F72)](#核心科学发现)
[![仿真器](https://img.shields.io/badge/Simulator-Brian2%202.8.0.4%20(CPU%20C%2B%2B%2FCython)-2E86C1)](#快速核验与复现)
[![审计](https://img.shields.io/badge/Audit-100%25%20全链条溯源%20(Exp%201%E2%80%9310b)-117A65)](release/audit/number_traceability_table.md)
[![上游提单](https://img.shields.io/badge/Upstream%20Issue-fly--brain%2313-D68910)](https://github.com/eonsystemspbc/fly-brain/issues/13)
[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-566573)](LICENSE)

> **姊妹仓库**：参见 [`thinkofuture/digital-fly-malecns-findings`](https://github.com/thinkofuture/digital-fly-malecns-findings)——在 Apple Silicon（Metal）上对 166,700 神经元的 **MaleCNS v1.0** 连接组完成的 104 项闭环控制实验。两个仓库共同构成果蝇全脑连接组仿真的对照研究系列：本仓库聚焦 **FlyWire v783 开环 LIF 模型**下的确定性、单脉冲因果翻转、决策变异性分解与贝叶斯预测上限。

> **定位与科学边界**：本研究在未裁剪的 **FlyWire v783 成年果蝇全脑 LIF 模型**（**138,639 神经元**、**15,091,983 条加权连接记录**；Shiu et al. 2024 *Nature*）上完成了 **13 项递进实验（Exp 1–10b）** 与全链条数据审计。全部结论严格限定于该确定性静态 LIF 计算模型与受控 Poisson 刺激范式，**绝不宣称证明或证伪真实生物果蝇的“自由意志”**。

**核心文档直达**：
- 中文深度研究总结报告：[`release/report_zh.md`](release/report_zh.md)
- 完整英文学术 Preprint：[`release/paper_en.md`](release/paper_en.md)
- 独立对抗式审稿验收报告（`APPROVE`）：[`release/PEER_REVIEW_REPORT.md`](release/PEER_REVIEW_REPORT.md)
- 100% 数字溯源审计表：[`release/audit/number_traceability_table.md`](release/audit/number_traceability_table.md)

---

<p align="center">
  <img src="release/figures/fig5_exp10_exp10b_predictability_ladder.png" alt="Exp 10 与 Exp 10b 完整可预测性阶梯与信息论熵分解" width="100%">
</p>
<p align="center">
  <em><strong>核心主图（Figure 5）：</strong>左：拉直 Exp 10 与 Exp 10b 的完整可预测性阶梯，证实原 Exp 10 中高维线性/特征哈希模型掉分（<code>L5_ML = 73.5%</code>）为过拟合与偶数模数哈希 bug 伪影，而直接测算的真正 <code>L5_Bayes</code> 理论上限为 <strong>87.50%</strong>（严格独立 Holdout）/ <strong>88.41%</strong>（Fresh LOO 平衡准确率，95% CI <code>[86.22%, 90.01%]</code>），将 <code>L5_ML → L6 (100%)</code> 的 <code>+26.5 pp</code> 缺口精确拆解为 <strong>+14.0 pp (52.8%) 模型/哈希误差</strong> + <strong>+12.5 pp (47.2%) 不可约未来外部输入随机性</strong>。右：Miller–Madow 熵分解显示，全 7 条件 <strong>49.05%</strong>、6 近边界条件 <strong>97.06%</strong> 的决策不确定性来自未来随机输入，完整全脑状态 <code>S<sub>100</sub></code> 仅额外贡献 1.96%–2.94%。</em>
</p>

---

## 核心科学发现

1. **严格确定性与微观蝴蝶效应并存，但宏观转向极抗亚阈值微扰（Exp 1–3C）**
   在锁定环境下，138,639 神经元全脑仿真及磁盘快照恢复可做到 **100% 逐 bit 相等**（Exp 1 `1,700/1,700`、Exp 2 `0/8,351`、Exp 3 `0/1,075` 脉冲误差）。在糖觉网络中，`10⁻⁴ mV` 亚阈值微扰即可触发下游脉冲分歧，`0.01 mV` 触发显著分歧（峰值放大 **87,748.5×**，Exp 2）。但在 `P9 → DNa02` 左右转向决策范式下，跨稳态与 `1.0 Hz` 锐利决策边界的累计 **2,040 次** 亚阈值单神经元 $\Delta V$ 微扰（Exp 3 `0/320` + Exp 3C `0/1,320` + Exp 4 `0/400`）全部 **0 次翻转**，而仅更换未来输入种子即可在近边界翻转 **30.56%（11/36）**。

2. **单脉冲因果翻转真实存在，但高度依赖语境且极其脆弱（Exp 4–8）**
   从亚阈值跨越到离散脉冲级干预后，单点强干预产生 `26/1,130 (2.30%)` 翻转（识别出 88 个决策敏感神经元，Exp 4），仅增/删/移 **1 个脉冲** 即可翻转全脑决策（Exp 5：`17/520 = 3.27%`，含 `DNa11-L` 唯一 1 例纯时序延迟 `7.6→9.6 ms` 翻转）。然而跨语境复测显示 **0/17 稳健、13/17 脆弱**（Exp 6）；在消除 Exp 7 的种子混淆（标识符 AUC `0.8032`）并严格匹配中段轨迹上下文后（Exp 8），单脉冲翻转率降至 **0.81%（7/866：4 R→L + 3 L→R）**，所有前态分类器均回落至随机水平（ROC-AUC `0.41–0.48`）。

3. **2×2 因子分解量化脑状态与未来输入的各自贡献（Exp 9）**
   续跑期禁用 `PoissonInput` 并做确定性事件回放（`545/545` 精确一致）：同态同未来 Group A **100/100 逐 bit 相等（0% 翻转）**；同态异未来 Group B 明确翻转 **12.70%**；异态同未来 Group C 明确翻转 **13.33%**（且全部集中于单一边界输入条件 `near_225p5_183`）；异态异未来 Group D 为 **12.70%**。

4. **拆解高维 ML 过拟合假象，直接测算真正的 `L5_Bayes` 理论上限（Exp 10 → Exp 10b）**
   Exp 10b 逐 bit 重建全部 **121/121** 条 Exp 10 轨迹，并对每条轨迹施加 **$K=30$ 条零跨轨迹共享的全新独立未来 Poisson 输入（共 3,630 次续跑；保留 `UNDECIDED = 525/3,630 = 14.46%`）**。结果显示：
   - 完整当前脑态 $S_{100}$ 的真正无偏贝叶斯上限为 **88.41%**（Fresh LOO 平衡准确率，非分层轨迹聚类 Bootstrap 95% CI `[86.22%, 90.01%]`，ROC-AUC **0.8987**；三分类含 `UNDECIDED` 准确率 **75.43%**），在 Exp 10 原 1,000 样本独立测试集上与 `L0` 持平（`87.50%` vs `87.50%`，$\Delta\text{AUC} = +0.0015$）。
   - 固定刺激条件下确实存在微弱但真实的轨迹异质性（6 近边界合并 $\sum\chi^2 = 96.60, df = 60, p = 0.00192$；`near_229p5_184` 未校正 LRT $p = 0.0087$，置换 $p = 0.0056$，$\hat{\sigma}_{\text{traj}} = 0.0934$；6 近边界去偏 LOO AUC `0.5711 [0.5019, 0.6160]`），但 **0/121 条轨迹跨越 `0.5` 决策边界**，故全脑状态仅温和调制连续概率而不改变 0–1 贝叶斯最优决策类标。

---

## 两项社区方法学与工程副产物

1. **上游示例代码 4 对神经元左右半球标反 + 单侧刺激列表纠偏**（已向 **`eonsystemspbc/fly-brain`** 提交 **[Issue #13](https://github.com/eonsystemspbc/fly-brain/issues/13)**）：
   - `code/paper-phil-drosophila/example.ipynb`（Cell 3）与 `code/benchmark.py`（L92–93）中，`P9 (DNp09)`、`DNa02`、`DNa01`、`MN9` 共 4 对 8 神经元相对 FlyWire 官方 `v2.1.0`/`v3.1.0` 注释及全脑 `soma_x` 矢状中线（`left` `77,736` / `center` `131,284` / `right` `183,856`，`4 nm/voxel`）完全标反；`#Bilateral JO-CE`（`all_JOs` 209/209）与 `sugar_GRNs`（23/23）实为 100% 单侧 `left`。
   - 文档与只读一键核验脚本：[`02_upstream_dna02_p9_hemisphere_inversion.md`](release/methodological_notes/02_upstream_dna02_p9_hemisphere_inversion.md) / [`verify_hemisphere_annotations.py`](release/methodological_notes/verify_hemisphere_annotations.py)

2. **Brian2 2.8.0.4 Cython Runtime RNG Buffer 裸指针序列化崩溃 Bug**（上游已于 [`brian-team/brian2#1893`](https://github.com/brian-team/brian2/issues/1893) 独立确认并修复）：
   - `RuntimeDevice.get_random_state()` 序列化 20,000 长度随机缓冲区的 C 堆裸指针而非内容，跨进程恢复即触发 `SIGSEGV (-11)`（macOS arm64 亦可能表现为 `SIGBUS (-10)` / `SIGTRAP (-5)`）。本项目提供适用于锁定版 `2.8.0.4` 的无侵入进程内修复，并经全系列 **23/23** 跨 30,000+30,000 抽样自检通过。
   - 文档与最小复现脚本：[`01_brian2_rng_buffer_bug.md`](release/methodological_notes/01_brian2_rng_buffer_bug.md) / [`repro_brian2_rng_bug.py`](release/methodological_notes/repro_brian2_rng_bug.py)

---

## 快速核验与复现

完整 3 档复现指南（1 分钟只读核验 / 24 分钟 Exp 10b 全量重跑 / Exp 1–10b 全链条重跑）与外部大文件 SHA256 下载命令见 [`README.md`](README.md#quickstart-verification--reproduction) 与 [`release/RELEASE_GUIDE.md`](release/RELEASE_GUIDE.md)。

```bash
# 1 分钟只读复验链（在激活 fly-brain-mac 环境并拉取外部连接组/注释文件后运行）
export MPLBACKEND=Agg PYTHONHASHSEED=783
shasum -a 256 -c experiments/data.sha256
python release/audit/audit_all_experiments.py
python release/scripts/generate_publication_figures.py
python release/methodological_notes/repro_brian2_rng_bug.py
python release/methodological_notes/verify_hemisphere_annotations.py
python experiments/exp10b_bayes_bound.py --analyze-only
```

## 许可协议

本仓库代码遵循上游 **GNU General Public License v2.0**（[`LICENSE`](LICENSE)）。FlyWire 连接组数据与官方神经元注释遵循其各自上游开放许可协议（CC-BY 4.0）。
