# 公开发布整理指南与多渠道发布清单（Release & Publishing Guide）

本指南面向将本地完整研发仓（约 **5.6 GB**）整理为**干净、轻量化（约 28–35 MB）、可一键复现审计**的 GitHub 公开仓，并同步完成 **Zenodo DOI 归档、bioRxiv 预印本、LessWrong / Alignment Forum 技术发帖** 以及 **2 项上游开源社区 Bug 提单**。

> **安全边界提醒**：本指南仅提供只读审计结果、建议配置与可直接复制的命令/模板；**请勿**在当前工作仓直接 `git push` 或删除历史结果文件（`experiments/results/` 保持严格不可变）。推荐通过下方 `rsync` 导出到独立的干净目录后再初始化公开仓。

---

## 一、公开仓目录瘦身与收纳清单（Include vs. Exclude）

### 1.1 当前工作仓实测体积概览

| 路径 | 实测体积 | 组成说明 |
|---|---:|---|
| `experiments/` | **4.6 GB** | `results/` (`2.9 GB`) + `build_A1/A2/B` (`1.76 GB`) + 脚本与锁文件 (`~700 KB`) + `logs/` (`652 KB`) |
| `code/` | **585 MB** | `code/output/` 编译产物 (`585 MB`) + Python 源码与上游 `paper-phil-drosophila/` (`~260 KB`) |
| `data/` | **242 MB** | `2025_Connectivity_783.parquet` (`96 MB` / `100,804,642 B`) + `archive/` (`86 MB`) + `annotations/` (`56 MB`) + `2025_Completeness_783.csv` (`3.3 MB`) |
| `release/` | **4.3 MB** | 6 张出版级配图 PNG+PDF、审计脚本/清单、2 份方法学副产物与脚本、发布文档 |
| 根目录其余文件 | **~50 KB** | `LICENSE`、`main.py`、`README.md`、`environment*.yml` |

### 1.2 必须纳入干净公开仓（Include 清单，合计约 ~28–35 MB）

| 目录 / 文件 | 实测体积 | 纳入理由与关键注意事项 |
|---|---:|---|
| `release/README_PUBLIC.md` → **复制为根目录 `README.md`** | ~20 KB | 面向公众的干净首页（首屏直出 `release/figures/fig5_exp10_exp10b_predictability_ladder.png`） |
| `release/` 全部内容（剔除 `__pycache__/`） | 4.3 MB | 含 `audit/`（审计脚本 + `number_traceability_table.md` + `full_audit_manifest.json`）、`figures/`（6 组 300 DPI PNG + 矢量 PDF）、`methodological_notes/`（2 份说明 + 2 份独立复现脚本）、`scripts/generate_publication_figures.py`、`RELEASE_GUIDE.md` |
| `experiments/*.py`、`experiments/run_first_experiment.sh` | ~630 KB | Exp 1 → Exp 10b 全部完整实验脚本（17 个脚本） |
| `experiments/environment-macos.yml`、`experiments/conda-osx-arm64.lock.txt`、`experiments/data.sha256`、`experiments/macos-compatibility.patch`、`experiments/README.md`、`experiments/REPORT.md` | ~38 KB | 锁定环境、SHA256 校验源与 macOS 最小编译补丁 |
| `experiments/baseline/`（`baseline.json` + `historical_result_hashes.sha256`） | 104 KB | 历史基线哈希锁（见下方历史刷新注记） |
| `experiments/results/` **轻量级核心结果**（见下表细则） | **~22 MB** | 保留全部 CSV / JSON / MD / NPZ / PNG、`A1.parquet`（23 KB）、`A2.parquet`（23 KB）、`B.parquet`（9.8 KB），以及 `exp3/pilots/*/rng_buffer_selfcheck.json`（10 份 × 171 B）和 `exp8_test_*/rng_buffer_selfcheck.json` / `exp3b_smoke/rng_buffer_selfcheck.json`（4 份 × 171 B），确保 `audit_all_experiments.py` 检出全部 **23/23** 自检文件 |
| `code/annotation_loader.py`、`code/*.py`、`code/paper-phil-drosophila/`、`main.py` | ~260 KB | 官方模型、注释加载器与上游 `example.ipynb`/`benchmark.py`（供 `verify_hemisphere_annotations.py` 只读比对） |
| `data/annotations/manifest.json`、`annotation_version.env`、`README.md`、`exp2_exp3_annotation_diff.{csv,json}`、`exp2_exp3_annotation_changes.csv` | ~100 KB | 官方注释版本清单与 SHA256 真源（不含 26 MB / 30 MB 原始 TSV） |
| `LICENSE`、`data/benchmark-results.csv`、`data/sez_neurons.pickle`、`data/results/nature_2026_07/{manifest.csv,checksums.sha256}` | ~200 KB | GPL v2 许可证与上游轻量元数据 |

> **关键细节（避免踩坑）**：
> 1. 上游 `.gitignore` 中包含全局 `*.parquet`，会意外忽略 `experiments/results/{A1,A2,B}.parquet`（三者合计仅 **56 KB**，且被 `release/audit/audit_all_experiments.py` 直接读取）。公开仓 `.gitignore` 中务必用 `!experiments/results/A1.parquet` 等白名单显式放行。
> 2. **历史基线哈希刷新注记（`historical_result_hashes.sha256`）**：该文件创建于 `Sep 13 14:28`，在完整本地工作仓中校验结果为 **`781/783` 匹配**；仅有的 2 个失配文件为 `experiments/results/exp3/pilots/p9_220/{brain_snapshot.pkl, pilot_summary.json}`，系原始 Exp 3 pilot 会话 20 分钟后（`Sep 13 14:48`）重跑刷新所致，与本次 Exp 10b 及公开发布收尾零关联。公开仓因按 1.3 节排除 `brain_snapshot.pkl` 等大文件，外部复现者请以 `release/audit/audit_all_experiments.py` 作为标准完整性门禁，避免直接对 `historical_result_hashes.sha256` 跑全量 `shasum -c` 而误判。

### 1.3 必须排除或转存 Zenodo / 外部获取（Exclude 清单，削减 >5.5 GB）

| 目录 / 文件 | 实测体积 | 处理方式与原因 |
|---|---:|---|
| `experiments/results/exp3/pilots/*/brain_snapshot.pkl`（10 份）及 `burnin_neurons.parquet`、`spikes/` | **2.3 GB** | **排除 / 可选转存 Zenodo**。每份 `brain_snapshot.pkl` 约 `238 MiB (249.6 MB)`；仅保留其中的 `rng_buffer_selfcheck.json` / `pilot_summary.json` / `input.json`（总计 `<10 KB`）即可满足全链条审计 |
| `experiments/results/exp2/brain_snapshot.pkl` & `exp3/brain_snapshot.pkl` | **476 MiB (499.2 MB)**（各 `238 MiB (249.6 MB)`） | **排除并转存 Zenodo**。超出 GitHub 单文件 100 MB 限制，重跑 Exp 2 / Exp 3 亦可按 SHA256 重建 |
| `experiments/build_A1/`、`build_A2/`、`build_B/`、`build_tiny/` | **1.76 GB**（前三个各 `585 MB`） | **彻底排除**。Brian2 C++ standalone 本地编译目录，运行脚本会自动重新生成 |
| `code/output/` | **585 MB** | **彻底排除**。官方 runner 本地编译与静态数组目录 |
| `data/2025_Connectivity_783.parquet`（`100,804,642 B`）与 `data/2025_Completeness_783.csv`（`3.3 MB`） | **99.3 MB** | **排除，外部获取 + SHA256 校验**。Connectivity 文件略超 GitHub 100 MB 硬上限；用户从 FlyWire / 上游 `eonsystemspbc/fly-brain` / Zenodo 下载后执行 `shasum -a 256 -c experiments/data.sha256` |
| `data/annotations/v2.1.0/*.tsv`（`26 MB`）、`v3.1.0/*.tsv`（`30 MB`）、`experiments/results/exp3/flywire_annotations_v2.1.0.tsv`（`26 MB`） | **82 MB** | **排除，按 `data/annotations/manifest.json` 官方 URL 一键下载**（指向 `flyconnectome/flywire_annotations` 固定 tag），再运行 `verify_hemisphere_annotations.py` 自动校哈希 |
| `data/archive/` | **86 MB** | **排除**。上游历史归档，与 Exp 1–10b 无关 |
| `experiments/results/exp2/spikes/`（`17 MB`）、`exp3/spikes/`（`4.0 MB`）、`exp2/baseline_population_samples.npz`（`8.0 MB`）、`exp3/baseline_population_samples.npz`（`14 MB`）、`exp*/burnin_neurons.parquet`（`3.5 MB`）、`per_neuron_comparison.csv`（`5.2 MB`） | **~52 MB** | **转存 Zenodo 补充归档**。原始逐脉冲轨迹与大体积采样矩阵，非 `audit_all_experiments.py` 或 6 张主图生成所必需 |
| `experiments/results/exp10b/checkpoints/`（121 份中间 JSON） | **3.8 MB** | **建议转存 Zenodo 或排除**。Exp 10b 最终聚合结果已在 `fresh_replay_trials.csv` / `trajectory_posterior_summary.csv` / `bayes_bound_summary.json` 中完整保存；`--analyze-only` 不依赖 `checkpoints/` |
| `experiments/logs/`（`652 KB`） | **652 KB** | **排除（或脱敏后放 Zenodo）**。日志中包含本机绝对路径 `<HOME>/...`，仅需在 Methodological Note 01 中引用的关键报错片段已内嵌于文档 |
| `__pycache__/`、`.DS_Store`、`.mplconfig/`、`experiments/results/exp5_smoke*`、`exp3c_smoke`、`exp3b_control_probe` | ~1 MB | **彻底排除**。本地缓存与空 smoke 目录 |

> **隐私/路径核查提示**：`experiments/results/exp10b/run_metadata.json`、`exp7/run_metadata.json` 等少量 JSON 中记录了本机路径（如 `/Volumes/SSD2T/...` 或 `<HOME>/...`）。这些属于标准复现元数据，不含密钥或敏感凭据；若希望公开仓完全不含本地用户名，可在**导出后的新公开仓**内仅对 `run_metadata.json` 做路径脱敏（注意：不要改动任何被 `number_traceability_table.md` 收录 SHA256 的数据 CSV/JSON，以免哈希失配）。

### 1.4 公开仓建议 `.gitignore`（供新公开仓使用，切勿修改当前仓）

```gitignore
# Python / macOS / Matplotlib caches
__pycache__/
*.py[cod]
*.egg-info/
.DS_Store
.mplconfig/

# Brian2 standalone build outputs
code/output*/
experiments/build_*/

# Large binary snapshots, raw spike dumps, and local checkpoints
**/brain_snapshot.pkl
**/python_random_snapshot.pkl
**/baseline_population_samples.npz
experiments/results/exp2/spikes/
experiments/results/exp3/spikes/
experiments/results/exp3/pilots/*/spikes/
experiments/results/exp3/flywire_annotations_v2.1.0.tsv
experiments/results/exp10b/checkpoints/
experiments/results/per_neuron_comparison.csv
experiments/logs/

# Large Parquet files (keep only tiny Exp 1 A1/A2/B parquets for audit)
*.parquet
!experiments/results/A1.parquet
!experiments/results/A2.parquet
!experiments/results/B.parquet

# External FlyWire connectome & official annotation TSVs (fetched via SHA256 manifests)
data/2025_Connectivity_783.parquet
data/2025_Completeness_783.csv
data/annotations/v2.1.0/*.tsv
data/annotations/v3.1.0/*.tsv
data/archive/
data/weight_coo.pkl
data/weight_csr.pkl
data/ground-truth-comparison.json
data/results/*
!data/results/nature_2026_07/
data/results/nature_2026_07/analysis*
data/results/nature_2026_07/logs*
data/results/nature_2026_07/archive*
```

### 1.5 只读导出干净公开仓的一键打包命令（示例）

在确认目标路径（如 `/tmp/fly-brain-public`）为空后执行，**完全不修改原工作仓**：

```bash
SRC="<REPO_ROOT>"
DST="/tmp/fly-brain-public"
mkdir -p "$DST"

rsync -av \
  --exclude='.git/' --exclude='.DS_Store' --exclude='__pycache__/' --exclude='.mplconfig/' \
  --exclude='code/output/' \
  --exclude='data/archive/' \
  --exclude='data/2025_Connectivity_783.parquet' --exclude='data/2025_Completeness_783.csv' \
  --exclude='data/annotations/v2.1.0/*.tsv' --exclude='data/annotations/v3.1.0/*.tsv' \
  --exclude='experiments/build_*/' --exclude='experiments/logs/' \
  --exclude='**/brain_snapshot.pkl' --exclude='**/python_random_snapshot.pkl' \
  --exclude='**/baseline_population_samples.npz' --exclude='**/burnin_neurons.parquet' \
  --exclude='experiments/results/exp2/spikes/' --exclude='experiments/results/exp3/spikes/' \
  --exclude='experiments/results/exp3/pilots/*/spikes/' \
  --exclude='experiments/results/exp3/flywire_annotations_v2.1.0.tsv' \
  --exclude='experiments/results/exp10b/checkpoints/' \
  --exclude='experiments/results/per_neuron_comparison.csv' \
  --exclude='experiments/results/exp5_smoke*/' --exclude='experiments/results/exp3c_smoke/' \
  --exclude='experiments/results/exp3b_control_probe/' \
  "$SRC/" "$DST/"

# 用公开版首页替换根目录 README.md
cp "$SRC/release/README_PUBLIC.md" "$DST/README.md"

# 核验导出体积（预期约 28–35 MB，无单文件 >10 MB）
du -sh "$DST"
find "$DST" -type f -size +10M -ls
```

**外部大文件一键拉取命令（供公开仓克隆用户使用）**：

```bash
# 1) 拉取官方 FlyWire v2.1.0 与 v3.1.0 注释 TSV（严格匹配 data/annotations/manifest.json）
mkdir -p data/annotations/v2.1.0 data/annotations/v3.1.0
curl -L --fail -o data/annotations/v2.1.0/Supplemental_file1_neuron_annotations.tsv \
  https://raw.githubusercontent.com/flyconnectome/flywire_annotations/v2.1.0/supplemental_files/Supplemental_file1_neuron_annotations.tsv
curl -L --fail -o data/annotations/v3.1.0/Supplemental_file1_neuron_annotations.tsv \
  https://raw.githubusercontent.com/flyconnectome/flywire_annotations/v3.1.0/supplemental_files/Supplemental_file1_neuron_annotations.tsv

# 2) 将 2025_Completeness_783.csv 与 2025_Connectivity_783.parquet 放入 data/ 后校验
shasum -a 256 -c experiments/data.sha256
```

---

## 二、一键复现验证路径（3 档耗时菜单）

所有命令假设已激活锁定环境 `fly-brain-mac`（`Python 3.10.21`、`Brian2 2.8.0.4`、`NumPy 1.26.4`）。

### Tier 1（约 1 分钟）：快速只读核验链（零 Brian2 全脑仿真）

适合审稿人、复现检查者与发布前最后一道门禁。全程只读历史数据，重新计算全部统计量与图表：

```bash
export MPLBACKEND=Agg PYTHONHASHSEED=783

# 1. 核心数据 SHA256 核验（2/2 PASS）
shasum -a 256 -c experiments/data.sha256

# 2. 全链条 Exp 1–10b 数字溯源审计（核验 23/23 RNG 自检、Poisson 审计、全部指标与 3 条元数据说明）
python release/audit/audit_all_experiments.py

# 3. 6 张出版级配图（300 DPI PNG + 矢量 PDF）从零重绘
python release/scripts/generate_publication_figures.py

# 4. 方法学副产物 01：复现 Brian2 2.8.0.4 Cython RNG 裸指针跨进程崩溃（SIGSEGV -11；macOS arm64 上亦可能为 SIGBUS -10 / SIGTRAP -5）并验证补丁跨进程 30,000+30,000 相等
python release/methodological_notes/repro_brian2_rng_bug.py

# 5. 方法学副产物 02：独立核验 FlyWire v2.1.0/v3.1.0 4 对 8 神经元左右标反与单侧刺激列表
python release/methodological_notes/verify_hemisphere_annotations.py

# 6. Exp 10b 统计重算（Bayes 上界、2000 次轨迹簇 Bootstrap 95% CI、Miller-Madow 熵分解、10000 次置换检验与 12/12 门控）
python experiments/exp10b_bayes_bound.py --analyze-only
```

### Tier 2（约 25 分钟）：Exp 10b 核心补正全量独立复现（121 轨迹 × K=30 = 3,630 次全新续跑）

在 Apple M4（10 核 / 16 GiB RAM）实测 `simulation_elapsed_seconds = 1424.99 s`（**约 23.8 分钟**，4 并行 worker）：

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=783 MPLBACKEND=Agg

# 可选：先跑 3 轨迹冒烟测试（约 1 分钟）
python experiments/exp10b_bayes_bound.py --smoke --workers 2 --output-dir /tmp/exp10b_smoke

# 全量 121 × 30 = 3,630 次独立新鲜 Poisson 续跑（输出到隔离目录，不覆盖历史结果）
python experiments/exp10b_bayes_bound.py --workers 4 --k 30 --output-dir /tmp/exp10b_repro
```

- **硬件与内存提示**：每个 Brian2 Cython worker 约占 `1.5–2.2 GiB` RAM；16 GiB 机器推荐 `--workers 4`（`--stagger-seconds 1.0` 错峰启动），32 GiB+ 机器可提至 `--workers 6`–`8`。

### Tier 3（数小时）：全链条 Exp 1 → Exp 10b 从头重跑指南

| 阶段 | 脚本 | 依赖前置 | 实测 / 预估耗时（Apple M4） | 备注 |
|---|---|---|---|---|
| **Exp 1** | `./experiments/run_first_experiment.sh` | FlyWire v783 数据 + `macos-compatibility.patch` | ~3–5 min | C++ standalone；会占用 ~1.8 GB 临时编译目录 |
| **Exp 2** | `python experiments/initial_state_sensitivity.py` | Exp 1 环境 | ~7.3 min (`437 s`) | 生成 `238 MiB (249.6 MB)` 的 `brain_snapshot.pkl` 并校验 0 误差 |
| **Exp 3** | `python experiments/decision_flip_test.py` | FlyWire `v2.1.0`/`v3.1.0` 注释 | ~10–15 min（含 pilots 需额外磁盘 ~2.5 GB） | 官方 `DNa02`/`P9` 左右映射自此锁定 |
| **Exp 3B** | `python experiments/decision_boundary_scan.py` | 同上 | ~20–30 min | 541 组非对称 P9 扫描 + 276 组种子稳定性 |
| **Exp 3C** | `python experiments/decision_flip_boundary_test.py` | Exp 3B 选定边界条件 | ~20–30 min | 1,320 次近边界 $\Delta V$ + 36 次 seed-only 对照 |
| **Exp 4** | `python experiments/decision_causal_map.py` | Exp 3B / 3C | ~30–40 min | 113 候选神经元 × 1,130 因果干预 + 400 微扰 |
| **Exp 5** | `python experiments/minimal_spike_perturbation.py` | Exp 4 敏感列表 | ~15–20 min | 520 次单脉冲增/删/时移 |
| **Exp 6** | `python experiments/spike_flip_robustness.py` | Exp 5 案例 | ~20–30 min | 744 次跨语境/种子/时间窗稳健性 |
| **Exp 7** | `python experiments/context_sensitivity_analysis.py` | Exp 6 结果 | ~1 min (`49 s`) | 探索性前态特征与分类 |
| **Exp 8** | `python experiments/matched_context_sensitivity.py` | Exp 6 / 7（Poisson 已修复） | ~72 min (`4326 s`) | 928 组匹配语境中段分叉（已含 `unique_rate_specs`） |
| **Exp 9** | `python experiments/choice_variability_decomposition.py` | Exp 3B 条件 | ~27 min (`1597 s`) | 545 次精确 event-tick 回放（A/B/C/D 四组） |
| **Exp 10** | `python experiments/state_completeness.py` | Exp 9 框架 | ~45–60 min | 1,210 次回放 + 12 层符号特征哈希（1,024 维，含偶数模数同号退化 bug）+ StandardScaler + L2 逻辑回归分组 CV |
| **Exp 10b** | `python experiments/exp10b_bayes_bound.py --workers 4 --k 30` | Exp 10 轨迹清单 | ~24 min (`1425 s`) | 3,630 次全新独立续跑 + Bayes 上界与熵分解 |

> **全局确定性环境变量**：运行全链条时统一设置 `export CXX=/usr/bin/clang++ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=783 MPLBACKEND=Agg`。建议预留 **≥16 GiB RAM** 与 **≥6 GB 可用磁盘空间**（如保留全部 `brain_snapshot.pkl` 与 `build_*`）。

---

## 三、一页多渠道发帖与发布清单（Publishing & Posting Checklist）

### Channel 1: GitHub Public Repo + Zenodo DOI Archive

- [ ] **干净导出与体积检查**：使用 1.5 节 `rsync` 导出至独立目录，核验总体积 `<40 MB` 且无单个文件 `>50 MB`。
- [ ] **首页与链接核验**：确认 `release/README_PUBLIC.md` 已复制为根目录 `README.md`，且首屏图 `release/figures/fig5_exp10_exp10b_predictability_ladder.png` 路径正确、6 张图与 2 份方法学说明链接全部可点击。
- [ ] **License 与上游致谢核验**：保留 `LICENSE`（GNU GPL v2.0），显式引用 Shiu et al. 2024 *Nature*、`philshiu/Drosophila_brain_model`、`eonsystemspbc/fly-brain`（commit `a3db62f`）、FlyWire v783（Dorkenwald et al. 2024; Schlegel et al. 2024; `flyconnectome/flywire_annotations` `v2.1.0`/`v3.1.0`）及 Brian2（Stimberg et al. 2019）。
- [ ] **干净仓复验**：在新公开仓内放入外部大文件后完整跑通 Tier 1（审计 `PASS_WITH_DOCUMENTED_METADATA_NOTES`、6 图一致、两份副产物脚本通过、Exp 10b `12/12` 通过）。
- [ ] **GitHub Release + Zenodo 铸造 DOI**：
  1. 在 [Zenodo](https://zenodo.org/) 绑定新公开 GitHub 仓库并开启 webhook；
  2. 打标签 `v1.0.0` 并创建 GitHub Release（附摘要与 `full_audit_manifest.json` 校验哈希）；
  3. 同步上传 **Zenodo Supplementary Archive**（压缩包收纳 `exp2/brain_snapshot.pkl`、`exp3/brain_snapshot.pkl`、`exp2/spikes/`、`exp3/spikes/`、`exp10b/checkpoints/` 及原始 SHA256 清单）；
  4. 将生成的 Zenodo DOI Badge 补回 `README.md` 与预印本 Data Availability。

---

### Channel 2: bioRxiv / arXiv (`q-bio.NC`) Preprint

- [ ] **图表格式就绪**：`release/figures/fig1`–`fig6` 均已同时提供 **300 DPI PNG**（便于 Word/Markdown/审稿预览）与 **矢量 PDF**（推荐 LaTeX `\includegraphics{fig5_exp10_exp10b_predictability_ladder.pdf}` 直接嵌入，确保排版锐度与字体不失真）。
- [ ] **数字一致性终审**：正文、图表标注与附表全部对照 [`release/audit/number_traceability_table.md`](audit/number_traceability_table.md) 核验，特别注意 `EXP7-META-001`（`5` 而非 `6`）、`EXP8-META-001`（`928`/`868`/`866` 而非 `1840`/`1722`）、`EXP8-META-002`（`7 = 4 R→L + 3 L→R`）。
- [ ] **伦理与利益冲突声明**：纯计算仿真研究，无活体动物实验（No live animal experiments; computational connectome study using publicly released FlyWire v783 data）。
- [ ] **Data & Code Availability Statement（可直接复制的英文模板）**：

```text
Data and Code Availability
All simulation code, locked environment specifications (conda-osx-arm64.lock.txt),
automated verification and number-traceability audit scripts, standalone methodological
reproducers, and derived result tables for Experiments 1–10b are publicly available at
[GitHub URL] and permanently archived on Zenodo (DOI: [10.5281/zenodo.XXXXXXX]).
The underlying FlyWire v783 adult Drosophila connectome (138,639 neurons; 15,091,983
connectivity records) and official neuron annotation releases (v2.1.0 and v3.1.0) are
publicly available from FlyWire / Codex (https://codex.flywire.ai/) and
https://github.com/flyconnectome/flywire_annotations, with exact SHA-256 digests pinned
in experiments/data.sha256 and data/annotations/manifest.json.
```

---

### Channel 3: LessWrong / Alignment Forum

- **发帖定位**：克制、高信息密度、去哲学炒作——直击「确定性系统中的高维可预测性陷阱（有限样本过拟合 vs. 真实 Bayes 上限）」「单脉冲因果杠杆与语境脆弱性」以及「近边界不可约外部随机性的信息论量化」。
- **可直接复制的英文开篇 TL;DR 草稿**：

```markdown
# How Predictable Is a Deterministic Whole-Brain Model? Lessons from 138,639 FlyWire Neurons

**TL;DR:** We conducted 13 sequential experiments (Exp 1–10b)—a mechanistic and
information-theoretic study on the unpruned FlyWire v783 adult *Drosophila* leaky
integrate-and-fire whole-brain model (138,639 neurons, 15.1M connectivity rows; Shiu et al.
2024 *Nature*), focusing on asymmetric `P9 (DNp09)` command drive read out by `DNa02`
left/right steering neurons. Three results stood out—each correcting an intuitive trap:

1. **Micro-sensitivity is sharp in activity, blunt in behavior—until you cross a discrete spike.**
   The model is 100% bit-exact deterministic under fixed seeds and exact snapshots (Exp 1–3).
   A `1e-4 mV` single-neuron perturbation alters spike timing in the sugar network (Exp 2),
   yet **0 / 2,040** sub-threshold single-neuron $\Delta V$ perturbations flipped steering
   choice even next to a `1.0 Hz` decision boundary (Exp 3 / 3C / 4)—whereas changing only
   the stochastic input seed flipped **30.56% (11/36)**. Flipping a **single spike** in key
   descending/LAL neurons (`DNa11`, `DNpe024`) *does* flip steering (`17/520 = 3.27%`, Exp 5),
   but under strictly matched mid-trajectory states (Exp 8), that leverage collapses to
   **0.81% (7/866)** and standard pre-state classifiers drop to chance (ROC-AUC 0.41–0.48).

2. **High-dimensional "whole-brain" classifiers can look worse than environment-only baselines
   purely from finite-sample overfitting—not information loss.**
   In Exp 10 (121 trajectories, 1,000 balanced replays), predicting choice from all 1.39M
   whole-brain state variables (`L5`) via signed feature hashing (1,024 buckets,
   even-modulus sign bug) + StandardScaler + L2 LogisticRegression yielded *lower*
   grouped-CV balanced accuracy than using just the 2 external input rates (`L0`: `0.875` vs.
   `L5`: `0.735`). To bypass feature-extractor bottlenecks, Exp 10b reconstructed all 121
   states bit-identically and ran **K = 30 independent fresh Poisson continuations per state
   (3,630 replays)** to estimate the direct Bayes-optimal bound of the complete state `S_100`.
   The paradox vanished: true Bayes LOO balanced accuracy is **0.8841** (unstratified
   cluster bootstrap 95% CI `[0.8622, 0.9001]`, ROC-AUC **0.8987**), matching `L0` on Exp 10's
   strict 1,000-sample holdout (`0.8750` vs. `0.8750`, $\Delta$AUC = `+0.0015`). Fixing
   future input ticks (`L6`) restores `1.0000`.

3. **Near the decision boundary, ~97% of choice entropy is irreducible future input noise—even
   with God's-eye access to every membrane voltage and conductance.**
   Miller-Madow entropy decomposition of the 3,630 fresh replays shows that across all 7
   conditions (`H = 0.9983 bits`), `48.99%` is explained by external rates `L0`, **`1.96%`
   (`0.0196 bits`)** is incremental mutual information in complete brain state `S_100 | L0`,
   and **`49.05%`** is irreducible future Poisson stochasticity. Restricting to the 6
   near-boundary conditions (`1,640` definite trials, `17.17%` `UNDECIDED`), **`97.06%`** of
   choice entropy is irreducible future input randomness and `S_100` adds just **`2.94%`
   (`0.0187 bits`)**—small, yet statistically real within fixed-rate conditions (e.g.,
   `near_229p5_184`: Beta-Binomial LRT $p = 0.0087$, permutation $p = 0.0056$, $\sigma_{\text{traj}} = 0.0934$).

*(Bonus for computational neuroscientists: along the way we isolated a raw-pointer crash
bug (`SIGSEGV (-11)`, or `SIGBUS (-10)` / `SIGTRAP (-5)` on macOS arm64) in Brian2 2.8.0.4
Cython RNG snapshot serialization, and a 4-pair left/right hemisphere label
inversion—including `DNa02` and `P9`—in upstream FlyWire example code. Full code, audit
manifest, and minimal reproducers are linked below.)*
```

---

### Channel 4: Upstream Community Contributions（2 份可直接提交的 Bug Report 模板）

#### Template 4A — Brian2 (`brian-team/brian2`) GitHub Issue

- **Suggested Title**: `[Bug] Cython runtime RuntimeDevice.get_random_state()/set_random_state() serializes raw C heap pointer (SIGSEGV/SIGBUS/SIGTRAP on cross-process restore, UAF/double-free across _BUFFER_SIZE=20000)`
- **Issue Body（可直接复制）**：

```markdown
### Summary
In `brian2 == 2.8.0.4` with the `runtime` device and `prefs.codegen.target = 'cython'`,
`RuntimeDevice.get_random_state()` copies the raw 64-bit C heap pointer stored in
`self.rand_buffer` / `self.randn_buffer` (`dtype=np.intp`, shape `(1,)`) instead of the
buffered `float64` values (`_BUFFER_SIZE = 20000`). Restoring that state via
`Network.restore(..., restore_random_state=True)` writes the stale/foreign pointer back
into `self.rand_buffer` / `self.randn_buffer`, causing:

1. **Immediate fatal crash (`SIGSEGV` exit code `-11`, or occasionally `SIGBUS (-10)` / `SIGTRAP (-5)` on macOS arm64 depending on virtual address layout)** when a pickled checkpoint (`net.store()` / `net._stored_state`) is restored in a new process and `net.run()` draws from `_rand()` or `_randn()`.
2. **In-process use-after-free / double-free** when >20,000 draws occur between `store()`
   and `restore()` (triggering `free(buffer)` on refill in `cython_generator.py`), followed
   by restoring the already-freed pointer.
3. **Heap memory leak** of the active 160 KB buffer overwritten by `set_random_state()`.

### Exact Source Locations
- `brian2/devices/device.py:482-484`: `self.rand_buffer = np.zeros(1, dtype=np.intp)`
- `brian2/codegen/generators/cython_generator.py:484-509`: `_BUFFER_SIZE = 20000`,
  `free(buffer)` on `_namespace_rand_buffer_index[0] == 0`, clears `NPY_OWNDATA` and stores
  raw `double*` in `buffer_pointer[0]`.
- `brian2/devices/device.py:576-590`: `get_random_state()` returns `np.array(self.rand_buffer)`
  (raw address); `set_random_state()` assigns `self.rand_buffer[:] = state["rand_buffer"]`.

### Environment
- Brian2: `2.8.0.4` (conda-forge)
- Python: `3.10.21`, NumPy: `1.26.4`
- OS / Arch / Compiler: macOS arm64 (Apple Silicon), Apple clang 17.0.0
- Backend: `runtime` + `cython`

### Minimal Reproducer & Observed Output
A self-contained reproducer is available at
`release/methodological_notes/repro_brian2_rng_bug.py` (runs a 1-neuron network for 7.3 ms
to put `rand_buffer_index = 73`, pickles the stored state, and restores in a subprocess):

- Unpatched `get_random_state()` stores `rand_buffer` with `dtype=int64`, `shape=(1,)`,
  raw pointer e.g. `0x140008000`, `rand_buffer_index=73`.
- Subprocess restore crashes with a native fatal signal (typically `returncode = -11` / `SIGSEGV`, or `-10` `SIGBUS` / `-5` `SIGTRAP` on macOS arm64 depending on virtual address layout).

### Suggested Fix
In `RuntimeDevice.get_random_state()` / `set_random_state()`:
1. When `ptr != 0` and `index != 0`, serialize a deep copy of the `_BUFFER_SIZE` (`20000`)
   `float64` buffer contents (or an empty `float64` array when `index == 0`).
2. On restore, copy those `float64` values into the currently live `double*` buffer
   (allocating a `malloc`'d `20000 * sizeof(double)` block only if the current pointer is
   `NULL`, so Cython's subsequent `free(buffer)` remains allocator-compatible), never
   overwriting `self.rand_buffer[0]` with a serialized pointer address.
3. Add a regression test exercising `store()` -> `pickle` roundtrip -> `>_BUFFER_SIZE`
   draws -> `restore(restore_random_state=True)` -> `>_BUFFER_SIZE` draws in a subprocess
   for both `rand()` and `randn()`.

Full write-up and verified workaround (tested across 23 self-checks of 30,000 uniform +
30,000 normal draws and two 238 MiB [249.6 MB] whole-brain checkpoints):
`release/methodological_notes/01_brian2_rng_buffer_bug.md`.
```

#### Template 4B — `philshiu/Drosophila_brain_model`（及 `eonsystemspbc/fly-brain`）GitHub Issue / PR 摘要

- **Suggested Title**: `[Bug] Left/right hemisphere labels inverted for 4 neuron pairs (P9/DNp09, DNa02, DNa01, MN9) in example.ipynb Cell 3 & benchmark.py; unilateral JO-CE / sugar_GRNs lists`
- **Issue / PR Body（可直接复制）**：

```markdown
### Summary
While cross-checking neuron IDs against official FlyWire v783 annotations (`v2.1.0` and
`v3.1.0` from `flyconnectome/flywire_annotations`) for asymmetric steering experiments, we
found that **4 bilateral pairs (8 neurons)** in `example.ipynb` (Cell 3) and `code/benchmark.py`
(lines 91–94) have their **left/right hemisphere labels inverted**, whereas `P9_oDN1` and
`aDN1` in the very same Cell 3 match FlyWire's anatomical convention.

In addition, two sensory lists in the example code are strictly **unilateral (100% left)**:
- `all_JOs` (`example.ipynb` Cell 25 `#Bilateral JO-CE` & Cell 27): **209 / 209 `left`**
- `sugar_GRNs` (`example.ipynb` Cell 10: **23 / 23 `left`**; `code/benchmark.py:61-83`:
  **21 / 21 `left`**)

### Evidence (100% Identical Across FlyWire `v2.1.0` & `v3.1.0` + 3D `soma_x` Midline)
In FlyWire `v3.1.0` (118,104 neurons with soma coordinates), the anatomical sagittal midline
is `soma_x ≈ 131,284` (in `4 nm` voxels; medians: `left = 77,736`, `center = 131,284`,
`right = 183,856`).

| Upstream Variable | FlyWire `root_id` | Upstream Claim | Official `side` (v2.1 / v3.1) | `soma_x` | Status |
|---|---|---|:---:|---:|:---:|
| `P9_left` (`benchmark.py:92`) | `720575940627652358` | left | **right** | `158,656` | **INVERTED** |
| `P9_right` (`benchmark.py:93`) | `720575940635872101` | right | **left** | `106,056` | **INVERTED** |
| `DNa02_right` | `720575940629327659` | right | **left** | `101,328` | **INVERTED** |
| `DNa02_left` | `720575940604737708` | left | **right** | `163,432` | **INVERTED** |
| `DNa01_right` | `720575940627787609` | right | **left** | `105,064` | **INVERTED** |
| `DNa01_left` | `720575940644438551` | left | **right** | `157,176` | **INVERTED** |
| `MN9_left` | `720575940660219265` | left | **right** | `145,856` | **INVERTED** |
| `MN9_right` | `720575940618238523` | right | **left** | `115,232` | **INVERTED** |
| `P9_oDN1_left` / `_right` | `...626730883` / `...620300308` | left / right | left / right | `118,592` / `141,040` | MATCH |
| `aDN1_left` / `_right` | `...624319124` / `...616185531` | left / right | left / right | `114,379` / `148,928` | MATCH |

### Impact
- Symmetric bilateral activation benchmarks (e.g., `benchmark.py` `p9` at 100 Hz on both IDs)
  are unaffected in total spike count.
- **Any asymmetric or unilateral stimulation, steering readout (`DNa02`/`DNa01` L vs. R),
  or ipsilateral/contralateral pathway analysis** that reuses these variable names directly
  will silently invert both input and readout laterality.

### Suggested Fix
1. Swap the `left`/`right` assignments for `P9`, `DNa02`, `DNa01`, and `MN9` in
   `example.ipynb` (Cell 3) and update the two comments in `code/benchmark.py:92-93`.
2. Clarify in `example.ipynb` Cell 25/27 and Cell 10 (and `benchmark.py`) that `all_JOs`
   and `sugar_GRNs` are unilateral (`left`) lists—or provide matching right-hemisphere IDs
   if bilateral stimulation is intended.

A read-only verification script reproducing every TSV line number, SHA-256 digest, and
coordinate check is included at `release/methodological_notes/verify_hemisphere_annotations.py`
(full report: `release/methodological_notes/02_upstream_dna02_p9_hemisphere_inversion.md`).
```
