# STATUS

READY

全部 18 项验收完成；完整入口脚本真实执行成功，时间 2026-09-13T03:18:25.846528+00:00。

## Environment

Apple M4 / arm64 原生，macOS 26.3.1(a)，16 GiB，10 核；Python 3.10.21，Brian2 2.8.0.4，Apple clang 17。项目 main，commit `a3db62f9436074e485c0278290c2164ed6150808`，另有已记录的 3 行 macOS 编译兼容补丁。

## Brain model

138,639 neurons；15,091,983 加权连接记录，全部加载，未裁剪。最终 smoke 模拟 0.1 s：加载 0.475 s，setup 0.667 s，编译 6.760 s，可执行程序运行 0.884 s，runner 阶段总计 8.555 s，峰值 RSS 3.124 GiB。可执行程序耗时包含初始化和二进制输出，不等于纯数值推进耗时。A1 纯 Brian2 network.run 时间为 0.125137 s。

额外 1 s 已真实运行：17,058 spikes、408 active neurons，可执行程序运行 2.140 s。

## Smoke test

最终复现轮 1,475 spikes、316 active neurons，时间 0.4–99.9 ms，parquet 17,555 bytes。6 个字段真实存在，输出与最终 v/g 均为有限值。官方 smoke 未设置 seed，各次 smoke 计数可变化；这与下面固定 seed 的实验不同。

## Experiment A

A1/A2 各 1,700 spikes、339 active neurons。总计数差 0，活跃集合 Jaccard=1，firing-rate correlation≈1。每神经元计数和原始浮点时间戳均完全相同，first difference=null。两个全新进程各自生成编译执行，seed=783，单线程仿真，生成 C++ 的 main.cpp 也逐字相同。

## Experiment B

只阻断官方定义的 21 个 sugar GRNs 的传出权重；200 Hz Poisson 输入、初态和 seed 不变，输入目标 spike trains 经比较完全相同。总 spikes 从 1,700 降到 472，active neurons 从 339 降到 21。318 个非目标下游神经元的 spike trains 和计数改变，首次差异 4.7 ms。Jaccard=0.06194690；全脑 firing-rate correlation=0.77194140，active union correlation=0.85123012。变化最大的两个 FlyWire IDs 720575940622695448、720575940629888530 都从 17 spikes 降到 0，未推断其生物学身份。

## Files created

见 [README](README.md) 的结果清单和精确命令。核心入口 [run_first_experiment.sh](run_first_experiment.sh)、[determinism_test.py](determinism_test.py)，逐条 spike 位于 results/A1.parquet、A2.parquet、B.parquet；JSON/CSV/PNG、环境锁文件、日志、兼容 diff 和生成的 C++ 均保留。结果 SHA256 在 results/reproduction_success.json。

## Scientific interpretation

在当前 FlyWire v783 + LIF computational model、软件版本、初态、输入和 seed 下，两次独立执行得到完全相同的神经活动。该模型含伪随机 Poisson 输入，固定 seed 使本次输入可重复。阻断 sugar GRNs 传出连接消除了本次 100 ms 内的 318 个非目标活跃神经元活动，支持这些活动依赖所测试的网络传播。这里只测试一个 seed 和一种干预，不构成普遍的确定性或混沌性结论。结果不能推出真实果蝇的必然行为或关于自由意志的结论。

## Problems / workarounds

官方 GPU environment 不适用于本机，使用纯 conda-forge arm64 CPU 环境；未装 CUDA 或 GPU 框架。官方源码仅增加 macOS 下 make -j2，科学模型参数未改，无需 fallback。实验脚本单独固定 RNG 并关闭 OpenMP；官方 README 的 paper-brian2 路径已经过时，实际 paper-phil-drosophila；README 对 silence 的双向描述与源码不一致，本实验精确采用源码的传出断连语义。首次动态库/字体导入较慢，随后正常；非阻断 setuptools 警告保留在日志。当前保留构建证据后磁盘约 2.8 GiB 可用。

## Acceptance

- [x] Apple Silicon 原生环境
- [x] Brian2 import 成功
- [x] C++ standalone compile 成功
- [x] FlyWire v783 neuron data 成功加载
- [x] FlyWire v783 connectivity 成功加载
- [x] 全脑模型初始化成功
- [x] 0.1 s 全脑 simulation 成功
- [x] spike output 非空
- [x] spike parquet 可以正常读取
- [x] A1 完成
- [x] A2 完成
- [x] A1/A2 comparison 完成
- [x] perturbation run 完成
- [x] baseline vs perturbation comparison 完成
- [x] CSV/JSON 结果生成
- [x] 两张图生成
- [x] reproduction script 成功
- [x] README 完成
