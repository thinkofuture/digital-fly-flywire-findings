# FlyWire v783：Mac 原生全脑 LIF 最小实验

项目位于 `<REPO_ROOT>`。官方仓库为 https://github.com/eonsystemspbc/fly-brain ，分支 `main`，基准 commit `a3db62f9436074e485c0278290c2164ed6150808`。模型没有裁剪：138,639 个神经元，15,091,983 条 parquet 连接记录。这里的“连接”指一行加权连接记录，不等同于解剖学单个 synapse 数量。

## 当前机器和环境

- macOS 26.3.1 (a)，Apple M4，arm64，16 GiB RAM，10 CPU cores。
- Python 3.10.21，Brian2 2.8.0.4，NumPy 1.26.4，Apple clang 17.0.0。
- Miniforge：`~/miniforge3`；独立环境：`fly-brain-mac`。未修改系统 Python，未执行 conda init。
- 初始磁盘可用约 7.7 GiB；保留的全脑编译目录约 585 MiB/个。复现实验顺序执行，复用同名构建目录；首次各条件完整编译，重跑时 make 可复用未改变的对象文件，但每次 simulation 都真实重新执行。
- Xcode 开发路径 `/Applications/Xcode.app/Contents/Developer`，真实 C++ 编译已验证。

## 仓库获取

本次工作开始时目标目录不存在，执行 `git clone https://github.com/eonsystemspbc/fly-brain.git ~/projects/fly-brain`。在新目录复现固定版本时：

```bash
git clone https://github.com/eonsystemspbc/fly-brain.git ~/projects/fly-brain
cd ~/projects/fly-brain
git checkout a3db62f9436074e485c0278290c2164ed6150808
# 将本次 experiments/ 目录复制到该 checkout，然后应用 CPU 编译并行数限制：
git apply experiments/macos-compatibility.patch
```

已有目录时先 `git status`，不要覆盖其用户文件。当前 checkout 已经应用补丁，不要重复 apply。

## 环境创建与激活

本次先检查 PATH 和常见安装目录，没有已有 conda/miniforge/micromamba，然后执行：

```bash
curl -L --fail https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh -o /tmp/fly-Miniforge3-arm64.sh
bash /tmp/fly-Miniforge3-arm64.sh -b -p "$HOME/miniforge3"
"$HOME/miniforge3/bin/conda" create -n fly-brain-mac --override-channels -c conda-forge python=3.10 brian2=2.8 numpy=1.26.4 pandas pyarrow joblib matplotlib-base -y
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate fly-brain-mac
python -c 'import platform; print(platform.machine())'  # arm64
```

在另一台 arm64 Mac 精确重建包版本，使用本次的显式锁文件（已有此环境时不需要再次创建）：

```bash
conda create -n fly-brain-mac --file experiments/conda-osx-arm64.lock.txt
```

`environment-macos.yml` 是最小顶层依赖；`conda-osx-arm64.lock.txt` 包含所有实际包的精确构建。CPU runner 实际 import pandas、Brian2、joblib；parquet 使用 pyarrow，实验分析使用 NumPy 和 matplotlib。没有安装 CUDA、Brian2CUDA、GeNN、NEST GPU 或 PyTorch。官方 environment.yml 含 CUDA wheel 源和 GeNN，因此不适用于本任务，未尝试安装其中 GPU 包。

## 一键复现（已实际执行验收）

```bash
cd "$HOME/projects/fly-brain"
./experiments/run_first_experiment.sh > experiments/logs/reproduction.log 2>&1
cat experiments/results/reproduction_success.json
```

该脚本验证 arm64 和数据 SHA256，检查环境与完整数据，编译运行微型测试，运行官方 0.1 s smoke，再在三个独立进程中重新构建并运行 A1、A2、B，读取 parquet 比较、写 JSON/CSV、绘图并断言通过。不会重新下载数据。会更新本任务的同名结果、构建目录和日志；保留官方已提交的历史 benchmark 行并更新本任务标签。可用 `FLY_BRAIN_PYTHON=/absolute/path/to/env/bin/python` 指定等效环境。不要同时启动两个复现脚本，因为官方 runner 共用 `code/output`。

## 单独运行

```bash
cd "$HOME/projects/fly-brain"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate fly-brain-mac
export CXX=/usr/bin/clang++ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=783 MPLBACKEND=Agg
python experiments/preflight.py
python experiments/brian2_smoke.py
/usr/bin/time -l python main.py --brian2-cpu --t_run 0.1 --n_run 1 --run-label mac_smoke --no_log_file > experiments/logs/full_brain_smoke.log 2>&1
python experiments/summarize_smoke.py
python experiments/determinism_test.py
# 已有结果时只重新比较和绘图（需要保留 build_A1/A2/B 源码以审计 seed）：
python experiments/determinism_test.py --analyze-only
# 额外已验证的 1 秒官方 CPU 路径：
/usr/bin/time -l python main.py --brian2-cpu --t_run 1 --n_run 1 --run-label mac_extension --no_log_file > experiments/logs/full_brain_1s.log 2>&1
```

不要运行无 backend 参数的 main.py。官方 n_run>1 的 CPU 路径是 joblib runtime；本实验每次 n_run=1，A1/A2 是独立 C++ standalone 构建和执行。

## 实验定义及比较

A1/A2：官方 sugar 实验的 21 个 GRNs，以 200 Hz 的 N=1 PoissonInput 输入；duration=100 ms，dt=0.1 ms。初始 v=-52 mV、g=0，其他参数和方程直接复用 `code/run_brian2_cuda.py`。每个进程都固定 Python random、NumPy 和 Brian2 seed=783；Brian2 seed 在设备激活之后调用，从而把 seed 写入生成的 C++，不是只固定 Python。单线程 C++ 仿真，不启用 OpenMP；编译 `-j2` 仅并行构建文件，不影响仿真执行顺序。实验编译选项为 `-O3 -std=c++11`，不使用 fast-math。

B：同一初始状态、同一输入与 seed，只调用官方 `silence_neurons` 把全部 21 个 sugar GRNs 的传出权重置零。保留这些神经元自身活动、输入和传入连接。target ID 的完整列表及参数在 A1/B_summary.json；名称和 ID 直接来源于 `code/benchmark.py::EXPERIMENTS['sugar']`，未给未知神经元猜测身份。

官方 README 把 silence 描述为双向断连，但实际 runner 与 paper model 都只处理 presynaptic/outgoing 权重；本实验遵循源码并准确命名为“传出阻断”。原 paper 文件实际位于 `code/paper-phil-drosophila/model.py`、`example.ipynb`；README 中的 `paper-brian2` 目录名已经过时。

比较使用完整神经元全集的 spike counts 和固定 duration 的 firing rates，同时额外给出 active union 上的相关系数，避免大量不活动神经元对解释的影响。exact 比较排除条件标签 exp_name，将神经元与 0.1 ms tick 排序，允许时间到 tick 的误差不超过 1e-9 ms；另外报告原始浮点时间戳是否逐项相等。首次差异按 (time tick, neuron) 事件多重集合求差，计数相等但时间不同也能检出。比较函数附带已知时间移动反例的断言。

每个 10 ms 非重叠窗口计算 `divergence = sum_i abs(baseline_count_i - perturbed_count_i)`；这是窗口 spike count 的 L1 差异，不是混沌指数。affected neurons 同时报告总计数改变者和 spike train 改变者；downstream 指排除受干预输入目标后输出受影响的神经元，并不声称已做完整图路径因果识别。

## 结果与证据

- `results/environment_and_data.json`：机器、数据行数/字节数/schema/SHA256，索引与 FlyWire ID 一致性已验证。
- `results/brian2_smoke.json`：微型编译运行的 8 个 spike。
- `results/smoke_test_summary.json`、`smoke_spike_preview.csv`：官方 smoke 的活动统计、真实字段与前 10 行、时序范围、top 10、内存和耗时。
- `results/A1.parquet`、`A2.parquet`、`B.parquet`：逐条 spike，包含 trial、neuron_index、flywire_id、time_ms、t（秒）、exp_name。
- `results/A1_summary.json`、`A2_summary.json`、`B_summary.json`：参数、初态、seed、构建/执行耗时、连接数、有限状态校验。
- `results/experiment_comparison.json`、`per_neuron_comparison.csv`：完整比较、差异最大的神经元。
- `results/seed_audit.json`：生成 C++ 的显式 seed、A1/A2 main.cpp 相同、A1/B 的 21 个 Poisson codeobjects 相同、输入目标 spike trains 相同。
- `results/divergence_over_time.csv`、`activity_comparison.png`、`divergence.png`：10 ms 窗口及两张图。
- `logs/`：环境安装、命令展开、编译架构、独立 trial、官方 CLI、复现输出。
- `build_tiny`、`build_A1`、`build_A2`、`build_B`：生成源码、makefile、原生可执行程序、静态输入和二进制状态；官方构建位于 `code/output`。
- `macos-compatibility.patch`：官方源码最小改动，只有 macOS 编译任务数限制；没有模型科学参数修改，不需要 fallback。

查看 parquet：

```bash
python -c "import pandas as pd; print(pd.read_parquet('experiments/results/A1.parquet').head())"
open experiments/results/activity_comparison.png
open experiments/results/divergence.png
```

## 耗时和限制

官方 `sim_time` 及实验 `executable_run` 包括 C++ 可执行程序的数据装载、网络初始化、数值推进和二进制状态写出；parquet 导出在其外。`brian_solver_loop_seconds` 是 Brian2 记录的内部 network.run 时间，单独列出。官方 `total_time` 是 runner 自己累计的阶段时间，不包括首次 Python import 等开销；`/usr/bin/time` 日志记录完整进程 wall time。峰值 RSS 是 macOS 进程资源统计，不是所有并发进程的 RSS 总和；实验区分 Python 与 child 最大 RSS。

当前只验证本机、当前锁定版本、一个 seed、100 ms 的受控科学实验，另有 1 s 可运行性扩展。跨 CPU/编译器/Brian2 版本的 bitwise 一致性未经验证。官方 smoke 本身没有 seed，重新运行得到的计数可变化；A/B 实验有明确 seed 和独立重复验收。Poisson 驱动是伪随机输入；固定 seed 下可复现不代表模型不包含随机机制。完整模型加载所有神经元不意味着它们都应活跃：此输入条件只激活一个局部传播子集。

这些结果仅支持当前 FlyWire v783 + LIF computational model 的确定性复现和受控网络传播分析，不能推广为真实果蝇的必然行为，更不涉及自由意志的证明。
