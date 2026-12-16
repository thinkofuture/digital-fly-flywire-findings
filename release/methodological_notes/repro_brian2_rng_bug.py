#!/usr/bin/env python3
"""Minimal standalone reproducer & verifier for the Brian2 2.8.0.4 Cython Runtime RNG Buffer Snapshot Bug.

Demonstrates:
  1. Unpatched Brian2 2.8.0.4 `RuntimeDevice.get_random_state()` stores raw 64-bit
     C heap pointers (`rand_buffer`, `randn_buffer`, dtype=intp, shape=(1,))
     instead of the `_BUFFER_SIZE = 20000` float64 buffer contents.
  2. Restoring an unpatched pickled checkpoint across processes (fresh virtual
     address space) dereferences an unmapped pointer -> native crash (SIGSEGV/SIGBUS)
     or memory corruption.
  3. Applying the process-local `install_complete_rng_snapshot()` patch (zero edits
     to installed Brian2 files or RNG stream) serializes buffer contents and restores
     into live heap allocations, achieving 100% bit-exact equality across 30,000
     uniform (`rand()`) and 30,000 normal (`randn()`) draws spanning the 20,000-draw
     buffer refill boundary — both in-process and across a fresh child process.

Usage:
    ~/miniforge3/envs/fly-brain-mac/bin/python release/methodological_notes/repro_brian2_rng_bug.py
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CXX", "/usr/bin/clang++")
os.environ.setdefault("CC", "/usr/bin/clang")

import numpy as np
import brian2 as b
from brian2.codegen.generators.cython_generator import _BUFFER_SIZE

SEED = 783
DT_MS = 0.1
BURN_MS = 7.3      # 73 ticks -> mid-buffer (0 < index < 20000)
FOLLOW_MS = 3000.0 # 30,000 ticks -> crosses _BUFFER_SIZE = 20000 boundary


def configure_brian2_cython() -> None:
    b.set_device("runtime")
    b.start_scope()
    b.prefs.codegen.target = "cython"
    b.prefs.codegen.cpp.compiler = "unix"
    b.prefs.codegen.cpp.extra_compile_args = ["-O3", "-std=c++11"]
    b.defaultclock.dt = DT_MS * b.ms


def install_complete_rng_snapshot() -> None:
    """Process-local fix: serialize Cython RNG buffer contents instead of raw pointers."""
    assert _BUFFER_SIZE == 20000 and b.__version__ == "2.8.0.4", (
        f"Expected Brian2 2.8.0.4 with _BUFFER_SIZE=20000, got {b.__version__} / {_BUFFER_SIZE}"
    )
    dev = b.get_device()
    original_get = dev.get_random_state
    original_set = dev.set_random_state
    libc = ctypes.CDLL(None)
    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.malloc.restype = ctypes.c_void_p

    def get_state():
        state = original_get()
        for kind in ("rand", "randn"):
            ptr = int(state[kind + "_buffer"][0])
            index = int(state[kind + "_buffer_index"][0])
            # At index == 0 the next Cython draw refills the buffer; old contents are unused.
            state[kind + "_buffer"] = (
                np.ctypeslib.as_array((ctypes.c_double * _BUFFER_SIZE).from_address(ptr)).copy()
                if ptr and index
                else np.empty(0, dtype=np.float64)
            )
        return state

    def set_state(state):
        raw = dict(state)
        for kind in ("rand", "randn"):
            values = state[kind + "_buffer"]
            current = int(getattr(dev, kind + "_buffer")[0])
            if len(values):
                assert len(values) == _BUFFER_SIZE and values.dtype == np.float64
                if not current:
                    current = libc.malloc(values.nbytes)
                    if not current:
                        raise MemoryError("Failed to allocate RNG buffer")
                ctypes.memmove(current, values.ctypes.data, values.nbytes)
            raw[kind + "_buffer"] = np.array([current], dtype=np.intp)
        original_set(raw)

    dev.get_random_state = get_state
    dev.set_random_state = set_state


def build_test_network():
    b.start_scope()
    b.defaultclock.dt = DT_MS * b.ms
    b.seed(SEED)
    n = b.NeuronGroup(1, "x : 1\ny : 1", name="rng_check_neuron")
    op = n.run_regularly("x = rand(); y = randn()", name="rng_check_draws")
    m = b.StateMonitor(n, ["x", "y"], record=True, when="end", name="rng_check_monitor")
    net = b.Network(n, op, m)
    return net, m


def _worker_save_unpatched(snap_path: Path, ref_path: Path) -> None:
    configure_brian2_cython()
    net, m = build_test_network()
    net.run(BURN_MS * b.ms, namespace={})
    net.store("check")
    raw_rng = net._stored_state["check"]["_random_generator_state"]
    meta = {
        "rand_buffer_dtype": str(raw_rng["rand_buffer"].dtype),
        "rand_buffer_shape": list(raw_rng["rand_buffer"].shape),
        "rand_buffer_raw_ptr_hex": hex(int(raw_rng["rand_buffer"][0])),
        "rand_buffer_index": int(raw_rng["rand_buffer_index"][0]),
        "randn_buffer_raw_ptr_hex": hex(int(raw_rng["randn_buffer"][0])),
        "randn_buffer_index": int(raw_rng["randn_buffer_index"][0]),
    }
    snap_path.write_bytes(pickle.dumps(net._stored_state["check"], protocol=5))
    net.run(FOLLOW_MS * b.ms, namespace={})
    np.savez(ref_path, x=m.x[:].copy(), y=m.y[:].copy())
    print(json.dumps(meta))


def _worker_load_unpatched(snap_path: Path, ref_path: Path) -> None:
    configure_brian2_cython()
    net, m = build_test_network()
    # Run 1 tick to compile Cython objects, then load unpatched pickled checkpoint from another process
    net.run(DT_MS * b.ms, namespace={})
    net._stored_state["check"] = pickle.loads(snap_path.read_bytes())
    net.restore("check", restore_random_state=True)
    # Dereferencing the foreign virtual address triggers SIGSEGV / SIGBUS
    net.run(FOLLOW_MS * b.ms, namespace={})
    ref = np.load(ref_path)
    exact = bool(np.array_equal(ref["x"], m.x[:]) and np.array_equal(ref["y"], m.y[:]))
    print(json.dumps({"completed_without_crash": True, "exact_equality": exact}))


def _worker_load_patched(snap_path: Path, ref_path: Path) -> None:
    configure_brian2_cython()
    install_complete_rng_snapshot()
    net, m = build_test_network()
    net.run(DT_MS * b.ms, namespace={})
    net._stored_state["check"] = pickle.loads(snap_path.read_bytes())
    net.restore("check", restore_random_state=True)
    net.run(FOLLOW_MS * b.ms, namespace={})
    ref = np.load(ref_path)
    exact_x = bool(np.array_equal(ref["x"], m.x[:]))
    exact_y = bool(np.array_equal(ref["y"], m.y[:]))
    print(json.dumps({
        "cross_process_restore_completed": True,
        "uniform_draws_checked": int(m.x.size - 73),
        "normal_draws_checked": int(m.y.size - 73),
        "exact_uniform_equality": exact_x,
        "exact_normal_equality": exact_y,
        "exact_equality": exact_x and exact_y,
    }))


def run_full_verification() -> dict:
    report: dict = {
        "brian2_version": b.__version__,
        "cython_buffer_size": _BUFFER_SIZE,
        "burn_in_ms": BURN_MS,
        "continuation_ms": FOLLOW_MS,
        "draws_after_snapshot": int(round(FOLLOW_MS / DT_MS)),
    }

    with tempfile.TemporaryDirectory(prefix="brian2_rng_repro_") as tmpdir:
        tmp = Path(tmpdir)
        unpatched_snap = tmp / "unpatched_snap.pkl"
        unpatched_ref = tmp / "unpatched_ref.npz"
        patched_snap = tmp / "patched_snap.pkl"
        patched_ref = tmp / "patched_ref.npz"

        # Phase 1: Demonstrate unpatched raw-pointer serialization & cross-process crash
        p_save = subprocess.run(
            [sys.executable, __file__, "--worker", "save_unpatched", str(unpatched_snap), str(unpatched_ref)],
            capture_output=True, text=True, check=True,
        )
        unpatched_meta = json.loads(p_save.stdout.strip().splitlines()[-1])

        p_load = subprocess.run(
            [sys.executable, __file__, "--worker", "load_unpatched", str(unpatched_snap), str(unpatched_ref)],
            capture_output=True, text=True,
        )
        sig_name = None
        if p_load.returncode < 0:
            try:
                sig_name = signal.Signals(-p_load.returncode).name
            except ValueError:
                sig_name = f"SIG{-p_load.returncode}"

        report["unpatched_reproduction"] = {
            "saved_state_metadata": unpatched_meta,
            "cross_process_restore_returncode": p_load.returncode,
            "cross_process_restore_signal": sig_name,
            "crashed_as_expected": p_load.returncode < 0,
        }

        # Phase 2: Patched in-process + cross-process 30,000-draw verification
        configure_brian2_cython()
        install_complete_rng_snapshot()
        net, m = build_test_network()
        net.run(BURN_MS * b.ms, namespace={})
        net.store("check")
        patched_rng = net._stored_state["check"]["_random_generator_state"]
        patched_snap_bytes = pickle.dumps(net._stored_state["check"], protocol=5)
        patched_snap.write_bytes(patched_snap_bytes)

        net.run(FOLLOW_MS * b.ms, namespace={})
        ref_x = m.x[:].copy()
        ref_y = m.y[:].copy()
        np.savez(patched_ref, x=ref_x, y=ref_y)

        # In-process restore from pickled roundtrip
        net._stored_state["check"] = pickle.loads(patched_snap_bytes)
        net.restore("check", restore_random_state=True)
        net.run(FOLLOW_MS * b.ms, namespace={})
        in_proc_exact = bool(np.array_equal(ref_x, m.x[:]) and np.array_equal(ref_y, m.y[:]))

        # Cross-process restore in brand-new virtual address space
        p_patched = subprocess.run(
            [sys.executable, __file__, "--worker", "load_patched", str(patched_snap), str(patched_ref)],
            capture_output=True, text=True, check=True,
        )
        cross_proc = json.loads(p_patched.stdout.strip().splitlines()[-1])

        report["patched_verification"] = {
            "saved_rand_buffer_dtype": str(patched_rng["rand_buffer"].dtype),
            "saved_rand_buffer_shape": list(patched_rng["rand_buffer"].shape),
            "saved_rand_buffer_index": int(patched_rng["rand_buffer_index"][0]),
            "saved_randn_buffer_shape": list(patched_rng["randn_buffer"].shape),
            "saved_randn_buffer_index": int(patched_rng["randn_buffer_index"][0]),
            "in_process_30000_draws_exact_equality": in_proc_exact,
            "cross_process_restore": cross_proc,
            "all_passed": bool(in_proc_exact and cross_proc["exact_equality"]),
        }

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce and verify Brian2 2.8.0.4 Cython RNG buffer snapshot bug.")
    parser.add_argument("--worker", choices=["save_unpatched", "load_unpatched", "load_patched"], default=None)
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()

    if args.worker == "save_unpatched":
        _worker_save_unpatched(Path(args.paths[0]), Path(args.paths[1]))
        return 0
    if args.worker == "load_unpatched":
        _worker_load_unpatched(Path(args.paths[0]), Path(args.paths[1]))
        return 0
    if args.worker == "load_patched":
        _worker_load_patched(Path(args.paths[0]), Path(args.paths[1]))
        return 0

    report = run_full_verification()
    print(json.dumps(report, indent=2))
    return 0 if report["patched_verification"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
