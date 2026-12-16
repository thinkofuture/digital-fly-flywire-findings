# Methodological Note 01: Brian2 2.8.0.4 Cython Runtime RNG Buffer Raw-Pointer Serialization Crash Bug

> **中文概要**
> 在基于 FlyWire v783 全脑模型（138,639 神经元、15,091,983 突触连接）开展全状态快照（`Network.store` / `Network.restore`）与确定性分叉实验（Exp 2–10b）时，我们定位并实证了 **Brian2 2.8.0.4 Cython Runtime 模式下的一个高危底层内存缺陷**：`RuntimeDevice.get_random_state()` 直接序列化了指向 20,000 个 `double` 随机数缓冲区的 **裸 64 位 C 堆指针（`np.intp`）** 而非缓冲区内容；`set_random_state()` 恢复时又将该裸指针直接写回设备状态。这会导致跨进程磁盘快照恢复立即触发原生致命信号崩溃（`SIGSEGV` exit code `-11`；在 macOS arm64 上因虚拟地址空间布局亦可表现为 `SIGBUS` `-10` 或 `SIGTRAP` `-5`，均属同一非法裸指针恢复导致的进程异常终止），并在同进程跨过 `_BUFFER_SIZE = 20000` 缓冲边界后引发 **use-after-free / double-free 堆破坏**。
>
> 为在不修改上游已安装 Brian2 源码、不改变随机数算法与采样流的前提下保证全脑实验逐 bit 确定性，我们在 `experiments/initial_state_sensitivity.py:68-104`（及 `experiments/exp10b_bayes_bound.py:400-452`）实现了进程内无侵入补丁 `install_complete_rng_snapshot()`，并配套了跨 20,000 边界的 30,000 次均匀/正态采样自检（`106-121`）。全系列实验（Exp 2–10b）共 **23 份 `rng_buffer_selfcheck.json`**（覆盖 Exp 2–8 及其所有 pilot/control 与 Exp 10b 独立自检产物，且 Exp 9–10 继承同一初始化链路）全部达到 `exact_equality: true`，且 Exp 2 与 Exp 3 的全脑 249.6 MB 磁盘快照恢复验证与无中断基线 100% 逐 bit 相等。本文附带独立最小复现脚本 [`repro_brian2_rng_bug.py`](repro_brian2_rng_bug.py)，已在锁定环境中实测复现未打补丁时的原生信号崩溃（`SIGSEGV`/`SIGBUS`/`SIGTRAP`）及打补丁后跨进程 30,000 次采样 100% 相等。

---

## 1. Summary & Impact

- **Affected Package / Version**: `brian2 == 2.8.0.4` (verified in `conda-osx-arm64.lock.txt`, Python 3.10.21, Apple Silicon arm64, Apple clang 17.0.0)
- **Affected Backend**: `runtime` device with `prefs.codegen.target = 'cython'`
- **Affected API**: `RuntimeDevice.get_random_state()`, `RuntimeDevice.set_random_state()`, and therefore `Network.store()` / `Network.restore(..., restore_random_state=True)` whenever checkpoints are serialized to disk or restored across buffer refills.
- **Severity**: **Critical (Memory Safety & Scientific Reproducibility)** — triggers an immediate native fatal signal on cross-process checkpoint restore (`SIGSEGV` `-11`, or on macOS arm64 also `SIGBUS` `-10` / `SIGTRAP` `-5` depending on virtual address-space layout), and causes silent RNG corruption / use-after-free / double-free in-process once >20,000 draws occur between `store()` and `restore()`.

---

## 2. Root Cause Analysis (Exact Upstream Source Locations)

In Brian2's Cython runtime code generator, `_rand` and `_randn` draw random numbers in batches of `_BUFFER_SIZE = 20000` (`160,000` bytes of `float64`) from NumPy, strip NumPy's ownership flag (`NPY_OWNDATA`), and store the resulting raw C heap pointer (`double *`) inside a 1-element `np.intp` NumPy array on `RuntimeDevice`:

1. **`brian2/devices/device.py:482-484`** (device buffer pointer slots):
   ```python
   self.rand_buffer = np.zeros(1, dtype=np.intp)
   ...
   self.rand_buffer_index = np.zeros(1, dtype=np.int32)
   ```
   (Identical slots exist for `self.randn_buffer` and `self.randn_buffer_index`.)

2. **`brian2/codegen/generators/cython_generator.py:484-509`** (Cython raw-pointer refill & `free`):
   ```cython
   _BUFFER_SIZE = 20000

   cdef double _rand(int _idx):
       cdef double **buffer_pointer = <double**>_namespace_rand_buffer
       cdef double *buffer = buffer_pointer[0]
       cdef _numpy.ndarray _new_rand

       if(_namespace_rand_buffer_index[0] == 0):
           if buffer != NULL:
               free(buffer)
           _new_rand = _numpy.random.rand(_BUFFER_SIZE)
           buffer = <double *>_numpy.PyArray_DATA(_new_rand)
           PyArray_CLEARFLAGS(<_numpy.PyArrayObject*>_new_rand, _numpy.NPY_OWNDATA)
           buffer_pointer[0] = buffer

       cdef double val = buffer[_namespace_rand_buffer_index[0]]
       _namespace_rand_buffer_index[0] += 1
       if _namespace_rand_buffer_index[0] == _BUFFER_SIZE:
           _namespace_rand_buffer_index[0] = 0
       return val
   ```

3. **`brian2/devices/device.py:576-590`** (buggy raw-pointer save/restore):
   ```python
   def get_random_state(self):
       return {
           "numpy_state": np.random.get_state(),
           "rand_buffer_index": np.array(self.rand_buffer_index),
           "rand_buffer": np.array(self.rand_buffer),          # <-- BUG: copies raw 64-bit pointer!
           "randn_buffer_index": np.array(self.randn_buffer_index),
           "randn_buffer": np.array(self.randn_buffer),        # <-- BUG: copies raw 64-bit pointer!
       }

   def set_random_state(self, state):
       np.random.set_state(state["numpy_state"])
       self.rand_buffer_index[:] = state["rand_buffer_index"]
       self.rand_buffer[:] = state["rand_buffer"]              # <-- BUG: writes stale/foreign pointer!
       self.randn_buffer_index[:] = state["randn_buffer_index"]
       self.randn_buffer[:] = state["randn_buffer"]            # <-- BUG: writes stale/foreign pointer!
   ```

### Resulting Failure Modes

1. **Cross-Process / Disk Checkpoint Crash (`SIGSEGV` / `SIGBUS` / `SIGTRAP`)**:
   Pickling `net._stored_state` (or calling `net.store(filename=...)`) writes the 64-bit virtual address (e.g., `0x140008000`) to disk. When a new Python process loads that snapshot and calls `net.restore(..., restore_random_state=True)` followed by `net.run(...)`, `_rand()` dereferences `buffer[_namespace_rand_buffer_index[0]]` at an unmapped or invalid foreign virtual address, immediately terminating the process with a native fatal signal — typically **`SIGSEGV` (signal `-11`)**, or on macOS arm64 occasionally **`SIGBUS` (`-10`)** or **`SIGTRAP` (`-5`)** depending on virtual address-space / malloc-zone layout (all caused by the same illegal raw-pointer restoration) — with no Python traceback.
2. **In-Process Use-After-Free & Double-Free**:
   Even inside a single process, if continuation after `net.store()` draws past the `_BUFFER_SIZE = 20000` boundary, `_rand()` calls `free(buffer)` (line 494) and allocates a new heap block. A subsequent `net.restore(..., restore_random_state=True)` overwrites `self.rand_buffer[0]` with the **already-freed dangling pointer**, causing silent RNG corruption (reading freed/reallocated heap memory) and a **double-free** (`free(buffer)`) when the index wraps back to `0`.
3. **Heap Memory Leak**:
   Writing an older pointer into `self.rand_buffer[:]` leaks the currently active 160 KB buffer without freeing it.

---

## 3. Historical Crash Evidence in This Repository

During Exp 2 development (100 ms burn-in full-brain disk snapshot of 138,639 neurons / 15,091,983 synapses):

- **Pre-fix crash log**: [`experiments/logs/exp2/snapshot_validation_failed_original_rng.log`](../../experiments/logs/exp2/snapshot_validation_failed_original_rng.log)
  ```text
  Initialized full brain: 138639 neurons, 15091983 connections
  Burn-in complete: 1700 spikes; full disk snapshot saved
  ```
  The process terminated abruptly right when restoring `brain_snapshot.pkl` and resuming continuation — no Python exception was printed because the Cython extension segfaulted on the stale `rand_buffer` pointer.

- **Post-fix validation log**: [`experiments/logs/exp2/snapshot_validation.log`](../../experiments/logs/exp2/snapshot_validation.log)
  ```text
  RNG buffer checkpoint self-test passed (30,000 uniform and normal draws).
  Initialized full brain: 138639 neurons, 15091983 connections
  Burn-in complete: 1700 spikes; full disk snapshot saved
  SNAPSHOT VERIFIED: disk restore and second fork equal uninterrupted baseline, including 51 population states and final RNG.
  ```

---

## 4. Non-Intrusive Process-Local Fix & Cross-Boundary Self-Check

Our production fix in [`experiments/initial_state_sensitivity.py`](../../experiments/initial_state_sensitivity.py) (lines 68–104) patches `dev.get_random_state` and `dev.set_random_state` **strictly in-process** without altering any installed Brian2 package file, RNG algorithm, seed schedule, or generated random stream:

- **On `get_state()` (`experiments/initial_state_sensitivity.py:82-89`)**:
  - Reads the raw pointer `ptr = int(state[kind + '_buffer'][0])` and current `index = int(state[kind + '_buffer_index'][0])`.
  - If `ptr != 0` and `index != 0`, copies all `_BUFFER_SIZE` (`20,000`) `float64` values out of heap memory via `np.ctypeslib.as_array((ctypes.c_double * _BUFFER_SIZE).from_address(ptr)).copy()`.
  - If `index == 0`, stores an empty `float64` array because the next Cython draw unconditionally triggers a refill.
- **On `set_state()` (`experiments/initial_state_sensitivity.py:90-102`)**:
  - Checks the currently live pointer `current = int(getattr(dev, kind + '_buffer')[0])`.
  - If `len(values) > 0` (verified to be `20000` `float64` elements), reuses `current` if non-null or allocates a fresh `values.nbytes` (160,000-byte) block via `libc.malloc` (compatible with Brian2's C `free()`), copies the saved values into live memory via `ctypes.memmove`, and passes `np.array([current], dtype=np.intp)` to `original_set(raw)`.
- **Mandatory Startup Self-Check (`experiments/initial_state_sensitivity.py:106-121`)**:
  - Runs a 1-neuron Cython network calling `x = rand(); y = randn()` every `0.1 ms` for `7.3 ms` (73 draws -> mid-buffer, `index = 73`).
  - Calls `net.store('check')`, roundtrips the stored state through `pickle.dumps(..., protocol=5)` / `pickle.loads(...)`, runs `3000 ms` (**30,000** uniform draws + **30,000** normal draws, crossing the 20,000 refill boundary), restores from the pickled snapshot, re-runs `3000 ms`, asserts `np.array_equal` on all 30,000 uniform and 30,000 normal draws, and writes `rng_buffer_selfcheck.json`.

---

## 5. Comprehensive Verification Evidence Across Exp 2–10b

### 5.1 Self-Check JSON Registry (23/23 `exact_equality: true`)

Every `rng_buffer_selfcheck.json` file across `experiments/results/` (audited automatically by `release/audit/audit_all_experiments.py`) reports verified exact equality over 30,000 uniform and 30,000 normal post-snapshot draws:
`{"success": true, "uniform_draws_after_snapshot": 30000, "normal_draws_after_snapshot": 30000, "checkpoint_serialized_roundtrip": true, "exact_equality": true}`:

| Scope | Files Verified | Exact Equality |
|---|---|---|
| Exp 2 (Main) | `experiments/results/exp2/rng_buffer_selfcheck.json` | **1/1 (`true`)** |
| Exp 3 Pilots | `experiments/results/exp3/pilots/{jo_300,lc4_200,odor_250,p9_0,p9_150,p9_180,p9_200,p9_220,p9_250,p9_300}/rng_buffer_selfcheck.json` | **10/10 (`true`)** |
| Exp 3B (+ smoke) | `experiments/results/exp3b/rng_buffer_selfcheck.json`, `exp3b_smoke/rng_buffer_selfcheck.json` | **2/2 (`true`)** |
| Exp 3C | `experiments/results/exp3c/rng_buffer_selfcheck.json` | **1/1 (`true`)** |
| Exp 4 | `experiments/results/exp4/rng_buffer_selfcheck.json` | **1/1 (`true`)** |
| Exp 5 | `experiments/results/exp5/rng_buffer_selfcheck.json` | **1/1 (`true`)** |
| Exp 6 | `experiments/results/exp6/rng_buffer_selfcheck.json` | **1/1 (`true`)** |
| Exp 7 | `experiments/results/exp7/rng_buffer_selfcheck.json` | **1/1 (`true`)** |
| Exp 8 (+ test batches) | `experiments/results/exp8/rng_buffer_selfcheck.json`, `exp8_test_{one,batch,batch_fixed}/rng_buffer_selfcheck.json` | **4/4 (`true`)** |
| Exp 9 & Exp 10 | Inherit `base.Experiment.__init__()` -> run `install_complete_rng_snapshot()` & `rng_checkpoint_selfcheck()` at startup (confirmed in `experiments/logs/exp9_run.log:3`) | **Verified** |
| Exp 10b (Bayes Bound) | `experiments/results/exp10b/rng_buffer_selfcheck.json` (isolated process-local self-check; preserves `exp2/rng_buffer_selfcheck.json` untouched) | **1/1 (`true`)** |
| **Total JSON Artifacts** | **`experiments/results/**/rng_buffer_selfcheck.json`** | **23/23 (`true`)** |

### 5.2 Whole-Brain Disk-Snapshot Bit-Exact Validation (Exp 2 & Exp 3)

| Experiment | Snapshot File (`brain_snapshot.pkl`) | Snapshot SHA256 | Fork Checks | Baseline Spikes | Event Mismatches | 51 Population States Identical | Final RNG Identical | Source |
|---|---:|---|---:|---:|---:|:---:|:---:|---|
| **Exp 2** (Sugar 200 Hz) | 249,603,362 bytes | `4a0f6da2cd2b...816ea28` | 2 (`snapshot_fork_1`, `snapshot_fork_2`) | 8,351 (363 active) | **0** | **true** | **true** | `experiments/results/exp2/snapshot_validation.json` |
| **Exp 3** (P9 200/200 Hz) | 249,582,393 bytes | `60a09ce9240c...bf90083` | 2 (`snapshot_fork_1`, `snapshot_fork_2`) | 1,075 (117 active) | **0** | **true** | **true** | `experiments/results/exp3/snapshot_validation.json` |

---

## 6. Standalone Minimal Reproducer & Live Verified Output

Run the self-contained script (uses a temporary directory; modifies zero repository files):

```bash
~/miniforge3/envs/fly-brain-mac/bin/python release/methodological_notes/repro_brian2_rng_bug.py
```

Observed output in the locked `fly-brain-mac` environment (`brian2 == 2.8.0.4`; note that on macOS arm64, `cross_process_restore_signal` may appear as `SIGSEGV` `-11`, `SIGBUS` `-10`, or `SIGTRAP` `-5` across runs depending on virtual address-space layout, all reflecting the same invalid raw-pointer dereference):

```json
{
  "brian2_version": "2.8.0.4",
  "cython_buffer_size": 20000,
  "burn_in_ms": 7.3,
  "continuation_ms": 3000.0,
  "draws_after_snapshot": 30000,
  "unpatched_reproduction": {
    "saved_state_metadata": {
      "rand_buffer_dtype": "int64",
      "rand_buffer_shape": [1],
      "rand_buffer_raw_ptr_hex": "0x140008000",
      "rand_buffer_index": 73,
      "randn_buffer_raw_ptr_hex": "0x140030000",
      "randn_buffer_index": 73
    },
    "cross_process_restore_returncode": -11,
    "cross_process_restore_signal": "SIGSEGV",
    "crashed_as_expected": true
  },
  "patched_verification": {
    "saved_rand_buffer_dtype": "float64",
    "saved_rand_buffer_shape": [20000],
    "saved_rand_buffer_index": 73,
    "saved_randn_buffer_shape": [20000],
    "saved_randn_buffer_index": 73,
    "in_process_30000_draws_exact_equality": true,
    "cross_process_restore": {
      "cross_process_restore_completed": true,
      "uniform_draws_checked": 30000,
      "normal_draws_checked": 30000,
      "exact_uniform_equality": true,
      "exact_normal_equality": true,
      "exact_equality": true
    },
    "all_passed": true
  }
}
```

---

## 7. Recommended Upstream Fix for Brian2

In `brian2/devices/device.py` (`RuntimeDevice.get_random_state` and `RuntimeDevice.set_random_state`), Brian2 should:
1. Serialize a copy of the `_BUFFER_SIZE` `float64` slice (or empty array when `buffer_index == 0`) instead of `np.array(self.rand_buffer)` / `np.array(self.randn_buffer)`.
2. On restore, write the copied doubles into the live buffer allocation (allocating via `malloc` if `NULL`), never overwriting `self.rand_buffer[0]` / `self.randn_buffer[0]` with a serialized pointer address.
3. Add a unit test exercising `net.store()` -> `pickle.loads(pickle.dumps(...))` -> >`_BUFFER_SIZE` draws -> `net.restore(restore_random_state=True)` -> >`_BUFFER_SIZE` draws across both `rand()` and `randn()`, ideally in a subprocess.
