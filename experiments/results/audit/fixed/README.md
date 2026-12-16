# PoissonInput bug audit fixed directory

本目录保存本次 bug audit 的 fixed-side 审计结果。

Exp3B–Exp7 的实际运行路径都没有把重复的 `(left_input_hz, right_input_hz)` 传给 PoissonInput 初始化器，因此没有必要启动新的 Brian2 模拟。历史结果未修改；`poisson_registration_audit.json` 保存了 initializer spec 数量、唯一 rate pair 数量、历史核心统计和 old/fixed 比较结论。

Exp8 当前通过 `unique_rate_specs(...)` 将 14 个 seed/context specs 压缩为 4 个唯一 P9 rate pairs，确认不会重复注册 PoissonInput。
