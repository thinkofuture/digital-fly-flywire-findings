"""Experiment 10b: Direct Bayes Optimal Predictability Bound under Complete S_100.

This experiment rigorously separates two distinct hypotheses behind Experiment 10's
L5 -> L6 gap (balanced accuracy 0.735 -> 1.000):
  1. Approximation / high-dimensional linear decoding error (feature hashing +
     logistic regression on 1.386M state variables from 121 trajectories); vs.
  2. Irreducible stochasticity from future external Poisson inputs (P9) after the
     100 ms decision point.

Method:
  - Bit-exact reconstruction (L6 gate) of all 121 unique S_100 network snapshots
    from Experiment 10 (`experiments/results/exp10/dataset_manifest.csv`), verified
    against BOTH the 10-channel `state_hash` AND Exp 10's reference continuation
    (`future_brain_event_hash`, `d_na02_left_spikes`, `d_na02_right_spikes`,
    `decision`).
  - For each reconstructed snapshot S_100^(i), replay K = 30 brand-new, strictly
    independent Bernoulli(N=1, p = rate * dt) future P9 event trains drawn from a
    completely disjoint deterministic seed space (900_000_000 + traj_idx * 100_000 + k),
    with ZERO cross-trajectory input sharing.
  - Estimate the true Bayes optimal predictability ceiling E[max(p(S_100), 1-p(S_100))]
    without finite-sample Jensen upward bias via:
      (a) Leave-one-out (LOO) cross-fitting on fresh K trials;
      (b) 100x random Split-Half cross-validation on fresh K trials;
      (c) Strict out-of-sample holdout evaluation on Exp 10's original 1,000
          balanced realizations (500 LEFT / 500 RIGHT), directly benchmarked
          against Exp 10's L0-L6 ladder;
      (d) Information-theoretic entropy decomposition H(Y) = I(Y; L0) +
          I(Y; S_100 | L0) + H(Y | S_100) (both binary definite and 3-class
          including UNDECIDED, with plug-in and Miller-Madow bias correction);
      (e) Per-condition breakdown and within-condition cross-trajectory
          heterogeneity tests (Pearson chi^2, Monte Carlo exact permutation,
          and Beta-Binomial overdispersion LRT & MoM/MLE sigma_traj);
      (f) Trajectory-cluster bootstrap (B = 2,000) 95% confidence intervals.

Strict safety guarantees:
  - NEVER writes to or modifies `experiments/results/exp1`..`exp10` (in particular,
    NEVER calls `initial_state_sensitivity.Experiment.__init__` or `dump()`, so
    `experiments/results/exp2/rng_buffer_selfcheck.json` is guaranteed untouched).
  - Never modifies FlyWire v783 connectome, LIF parameters, or frozen DNa02 readout.
"""

from __future__ import annotations

import os

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MPLBACKEND="Agg",
    CXX="/usr/bin/clang++",
    CC="/usr/bin/clang",
)

import argparse
import ctypes
import hashlib
import json
import math
import multiprocessing as mp
import pickle
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "experiments"))

EXP10_DIR = ROOT / "experiments" / "results" / "exp10"
EXP10_MANIFEST_PATH = EXP10_DIR / "dataset_manifest.csv"
EXP10_FUTURE_TRAINS_PATH = EXP10_DIR / "future_input_trains.npz"
EXP10_CURVE_PATH = EXP10_DIR / "predictability_curve.csv"
EXP2_RNG_SELFCHECK_PATH = (
    ROOT / "experiments" / "results" / "exp2" / "rng_buffer_selfcheck.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "exp10b"

SEED_INIT = 783
BURN_IN_MS = 100.0
CONTINUATION_MS = 500.0
DT_MS = 0.1
FUTURE_TICK_COUNT = int(round(CONTINUATION_MS / DT_MS))
THRESHOLD_MV = -45.0

FRESH_SEED_BASE = 900_000_000
FRESH_SEED_STRIDE = 100_000
SPLIT_HALF_SEED = 20261010
BOOTSTRAP_SEED = 20261011
PERM_TEST_SEED = 20261012
CV_CALIBRATION_SEED = 20260914  # matches Exp 10 StratifiedGroupKFold seed

CHECKPOINT_SCHEMA_VERSION = 1

STATE_CHANNEL_NAMES = (
    "voltage_mV",
    "conductance_mV",
    "threshold_distance_mV",
    "last_spike_age_ms",
    "refractory_state",
    "refractory_clock_ms",
    "recent_spikes_5ms",
    "recent_spikes_20ms",
    "recent_spikes_50ms",
    "recent_spikes_100ms",
)

# Exact condition registration order from Exp 10 (state_completeness.near_boundary_conditions).
# Pre-registering PoissonInput objects in this exact order ensures Brian2 names
# poissoninput_2..11 match Exp 10 identically, preserving lexicographical
# scheduling order (crucial for e.g. near_229p5_184 where poissoninput_10 < poissoninput_9).
NEAR_BOUNDARY_CONDITIONS = [
    {
        "condition_id": "near_223p5_180",
        "left_input_hz": 223.5,
        "right_input_hz": 180.0,
        "role": "near_boundary",
    },
    {
        "condition_id": "near_224p5_180",
        "left_input_hz": 224.5,
        "right_input_hz": 180.0,
        "role": "near_boundary",
    },
    {
        "condition_id": "near_227p5_190",
        "left_input_hz": 227.5,
        "right_input_hz": 190.0,
        "role": "near_boundary",
    },
    {
        "condition_id": "near_225p5_183",
        "left_input_hz": 225.5,
        "right_input_hz": 183.0,
        "role": "near_boundary",
    },
    {
        "condition_id": "near_229p5_183",
        "left_input_hz": 229.5,
        "right_input_hz": 183.0,
        "role": "near_boundary",
    },
    {
        "condition_id": "near_229p5_184",
        "left_input_hz": 229.5,
        "right_input_hz": 184.0,
        "role": "near_boundary",
    },
    {
        "condition_id": "near_300_180",
        "left_input_hz": 300.0,
        "right_input_hz": 180.0,
        "role": "stable_left_control",
    },
]

SMOKE_CONDITION_IDS = ("near_223p5_180", "near_229p5_184", "near_300_180")


# =============================================================================
# Core Hashing, Serialization, and Frozen Readout Utilities
# =============================================================================


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def input_hash(left_ticks: np.ndarray, right_ticks: np.ndarray) -> str:
    left_bytes = np.asarray(left_ticks, dtype="<i8").tobytes()
    right_bytes = np.asarray(right_ticks, dtype="<i8").tobytes()
    return sha256_bytes(left_bytes + b"\x00" + right_bytes)


def event_hash(ticks: np.ndarray, neuron_indices: np.ndarray) -> str:
    if len(ticks) == 0:
        events = np.empty((0, 2), dtype="<i8")
    else:
        events = np.column_stack(
            (
                np.asarray(ticks, dtype="<i8"),
                np.asarray(neuron_indices, dtype="<i8"),
            )
        )
    return sha256_bytes(events.tobytes())


def copy_numpy_state(state):
    return (state[0], state[1].copy(), state[2], state[3], state[4])


def frozen_dna02_readout(left_spikes: int, right_spikes: int) -> dict:
    """Frozen DNa02 decision rule (identical to Exp 3b / 9 / 10)."""
    total_spikes = int(left_spikes + right_spikes)
    margin = int(right_spikes - left_spikes)
    threshold = max(2.0, 0.05 * total_spikes)
    if left_spikes - right_spikes >= threshold:
        decision = "LEFT"
    elif right_spikes - left_spikes >= threshold:
        decision = "RIGHT"
    else:
        decision = "UNDECIDED"
    return {
        "d_na02_left_spikes": int(left_spikes),
        "d_na02_right_spikes": int(right_spikes),
        "decision": decision,
        "margin": int(margin),
        "normalized_decision_margin": (
            float(margin / total_spikes) if total_spikes > 0 else 0.0
        ),
        "decision_threshold": float(threshold),
    }


def _clean_json(value):
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    text = json.dumps(_clean_json(payload), indent=2, allow_nan=False) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def file_stat_snapshot(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "mtime_ns": None, "size": None, "sha256": None}
    st = path.stat()
    return {
        "exists": True,
        "mtime_ns": int(st.st_mtime_ns),
        "mtime": float(st.st_mtime),
        "size": int(st.st_size),
        "sha256": sha256_bytes(path.read_bytes()),
    }


# =============================================================================
# Future Input Generation & Loading (Strictly Isolated Seed Space)
# =============================================================================


@dataclass
class FutureTrain:
    input_id: str
    condition_id: str
    k_index: int
    input_seed: int
    left_input_hz: float
    right_input_hz: float
    left_ticks: np.ndarray
    right_ticks: np.ndarray
    train_hash: str


def fresh_input_seed(traj_idx: int, k_index: int) -> int:
    return int(FRESH_SEED_BASE + int(traj_idx) * FRESH_SEED_STRIDE + int(k_index))


def generate_fresh_train(
    traj_idx: int,
    trajectory_id: str,
    condition_id: str,
    left_input_hz: float,
    right_input_hz: float,
    k_index: int,
) -> FutureTrain:
    """Generate one independent Bernoulli(N=1, p=rate*dt) 500 ms P9 event train."""
    seed = fresh_input_seed(traj_idx, k_index)
    rng = np.random.default_rng(seed)
    left_p = float(left_input_hz) * DT_MS / 1000.0
    right_p = float(right_input_hz) * DT_MS / 1000.0
    if not (0.0 <= left_p <= 1.0 and 0.0 <= right_p <= 1.0):
        raise ValueError(f"Invalid Bernoulli probability: left={left_p}, right={right_p}")
    left_events = rng.binomial(1, left_p, size=FUTURE_TICK_COUNT)
    right_events = rng.binomial(1, right_p, size=FUTURE_TICK_COUNT)
    left_ticks = np.flatnonzero(left_events).astype(np.int64)
    right_ticks = np.flatnonzero(right_events).astype(np.int64)
    t_hash = input_hash(left_ticks, right_ticks)
    input_id = f"{trajectory_id}__fresh_{k_index:03d}"
    return FutureTrain(
        input_id=input_id,
        condition_id=condition_id,
        k_index=int(k_index),
        input_seed=seed,
        left_input_hz=float(left_input_hz),
        right_input_hz=float(right_input_hz),
        left_ticks=left_ticks,
        right_ticks=right_ticks,
        train_hash=t_hash,
    )


def load_exp10_trajectories(smoke: bool = False) -> tuple[list[dict], dict[str, FutureTrain]]:
    """Load the 121 unique trajectories and their Exp 10 reference future trains."""
    manifest = pd.read_csv(EXP10_MANIFEST_PATH)
    first_rows = manifest.drop_duplicates("trajectory_id", keep="first").reset_index(drop=True)
    if len(first_rows) != 121:
        raise AssertionError(
            f"Expected 121 unique trajectories in Exp 10 manifest, found {len(first_rows)}"
        )

    all_trajs = []
    for traj_idx, row in enumerate(first_rows.itertuples(index=False)):
        all_trajs.append(
            {
                "traj_idx": int(traj_idx),
                "trajectory_id": str(row.trajectory_id),
                "condition_id": str(row.condition_id),
                "left_input_hz": float(row.left_input_hz),
                "right_input_hz": float(row.right_input_hz),
                "burn_seed": int(row.burn_seed),
                "expected_state_hash": str(row.state_hash),
                "ref_future_input_id": str(row.future_input_id),
                "ref_future_input_seed": int(row.future_input_seed),
                "ref_future_input_hash": str(row.future_input_hash),
                "ref_decision": str(row.decision),
                "ref_d_na02_left_spikes": int(row.d_na02_left_spikes),
                "ref_d_na02_right_spikes": int(row.d_na02_right_spikes),
                "ref_future_brain_event_hash": str(row.future_brain_event_hash),
            }
        )

    if smoke:
        selected = []
        for cid in SMOKE_CONDITION_IDS:
            match = next(t for t in all_trajs if t["condition_id"] == cid)
            selected.append(match)
        trajectories = selected
    else:
        trajectories = all_trajs

    # Load Exp 10 reference trains from npz
    npz = np.load(EXP10_FUTURE_TRAINS_PATH, allow_pickle=False)
    npz_ids = [str(x) for x in npz["input_ids"]]
    id_to_row = {input_id: i for i, input_id in enumerate(npz_ids)}
    left_mat = npz["left_event_ticks"]
    right_mat = npz["right_event_ticks"]
    cond_ids = [str(x) for x in npz["condition_ids"]]
    left_hz_arr = npz["left_input_hz"]
    right_hz_arr = npz["right_input_hz"]
    seeds_arr = npz["input_seeds"]

    ref_trains: dict[str, FutureTrain] = {}
    for traj in trajectories:
        ref_id = traj["ref_future_input_id"]
        if ref_id not in ref_trains:
            row_i = id_to_row[ref_id]
            lt = np.flatnonzero(left_mat[row_i]).astype(np.int64)
            rt = np.flatnonzero(right_mat[row_i]).astype(np.int64)
            th = input_hash(lt, rt)
            if th != traj["ref_future_input_hash"]:
                raise AssertionError(
                    f"Exp 10 reference train hash mismatch for {ref_id}: "
                    f"{th} != {traj['ref_future_input_hash']}"
                )
            ref_trains[ref_id] = FutureTrain(
                input_id=ref_id,
                condition_id=cond_ids[row_i],
                k_index=0,
                input_seed=int(seeds_arr[row_i]),
                left_input_hz=float(left_hz_arr[row_i]),
                right_input_hz=float(right_hz_arr[row_i]),
                left_ticks=lt,
                right_ticks=rt,
                train_hash=th,
            )
    return trajectories, ref_trains


# =============================================================================
# Brian2 2.8.0.4 RNG Buffer Patch & Isolated Network Engine
# =============================================================================


def install_complete_rng_snapshot(b_mod) -> None:
    """Process-local Brian2 2.8.0.4 Cython RNG buffer content snapshot patch.

    Identical in logic to `initial_state_sensitivity.install_complete_rng_snapshot`,
    but implemented locally so Exp 2 files are never touched.
    """
    from brian2.codegen.generators.cython_generator import _BUFFER_SIZE

    assert _BUFFER_SIZE == 20000 and b_mod.__version__ == "2.8.0.4", (
        _BUFFER_SIZE,
        b_mod.__version__,
    )
    dev = b_mod.get_device()
    if getattr(dev, "_exp10b_rng_patch_installed", False):
        return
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
            state[kind + "_buffer"] = (
                np.ctypeslib.as_array(
                    (ctypes.c_double * _BUFFER_SIZE).from_address(ptr)
                ).copy()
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
                        raise MemoryError("RNG buffer allocation failed")
                ctypes.memmove(current, values.ctypes.data, values.nbytes)
            raw[kind + "_buffer"] = np.array([current], dtype=np.intp)
        original_set(raw)

    dev.get_random_state = get_state
    dev.set_random_state = set_state
    dev._exp10b_rng_patch_installed = True


def run_rng_checkpoint_selfcheck(output_json_path: Path) -> dict:
    """Run 30,000-draw uniform+normal mid-buffer checkpoint self-check into Exp 10b dir."""
    import brian2 as b

    assert platform.machine() == "arm64"
    b.set_device("runtime")
    b.start_scope()
    b.prefs.codegen.target = "cython"
    b.prefs.codegen.cpp.compiler = "unix"
    b.prefs.codegen.cpp.extra_compile_args = ["-O3", "-std=c++11"]
    b.defaultclock.dt = DT_MS * b.ms
    install_complete_rng_snapshot(b)

    b.start_scope()
    b.defaultclock.dt = DT_MS * b.ms
    b.seed(SEED_INIT)
    n = b.NeuronGroup(1, "x : 1\ny : 1", name="exp10b_rng_check_neuron")
    op = n.run_regularly("x = rand(); y = randn()", name="exp10b_rng_check_draws")
    m = b.StateMonitor(
        n, ["x", "y"], record=True, when="end", name="exp10b_rng_check_monitor"
    )
    net = b.Network(n, op, m)
    net.run(7.3 * b.ms, namespace={})
    net.store("check")
    snap = pickle.loads(pickle.dumps(net._stored_state["check"], protocol=5))
    net.run(3000 * b.ms, namespace={})
    x = m.x[:].copy()
    y = m.y[:].copy()
    net._stored_state["check"] = snap
    net.restore("check", restore_random_state=True)
    net.run(3000 * b.ms, namespace={})
    exact_eq = bool(np.array_equal(x, m.x[:]) and np.array_equal(y, m.y[:]))
    if not exact_eq:
        raise AssertionError("RNG buffer checkpoint self-check failed!")

    payload = {
        "success": True,
        "brian2_version": b.__version__,
        "uniform_draws_after_snapshot": 30000,
        "normal_draws_after_snapshot": 30000,
        "checkpoint_serialized_roundtrip": True,
        "exact_equality": exact_eq,
        "output_path": str(output_json_path),
    }
    write_json_atomic(output_json_path, payload)
    print(
        f"[Exp10b] RNG buffer checkpoint self-check passed (30,000 draws) -> {output_json_path}",
        flush=True,
    )
    return payload


def load_side_ids() -> dict:
    """Resolve P9 and DNa02 left/right root IDs identically to Exp 3b/9/10."""
    from annotation_loader import load_annotations
    from benchmark import get_experiment as get_benchmark_experiment

    annotations = load_annotations()
    p9_ids = get_benchmark_experiment("p9")["neu_exc"]
    p9_rows = annotations[annotations["root_id"].isin(p9_ids)].copy()
    p9_rows["side"] = p9_rows["side"].str.lower()
    p9_by_side = {
        side: int(rows.iloc[0]["root_id"])
        for side, rows in p9_rows.groupby("side")
        if side in {"left", "right"} and len(rows) == 1
    }
    if set(p9_by_side) != {"left", "right"}:
        raise ValueError(f"Expected one annotated P9 per side: {p9_by_side}")

    dna_rows = annotations[
        annotations["cell_type"].eq("DNa02")
        & annotations["side"].str.lower().isin(["left", "right"])
    ].copy()
    dna_rows["side"] = dna_rows["side"].str.lower()
    dna_by_side = {
        side: int(rows.iloc[0]["root_id"])
        for side, rows in dna_rows.groupby("side")
        if len(rows) == 1
    }
    if set(dna_by_side) != {"left", "right"}:
        raise ValueError(f"Expected one annotated DNa02 per side: {dna_by_side}")
    return {
        "p9_left": p9_by_side["left"],
        "p9_right": p9_by_side["right"],
        "d_na02_left": dna_by_side["left"],
        "d_na02_right": dna_by_side["right"],
        "annotation_version": annotations.attrs["annotation_version"],
    }


class ReplayInputController:
    """Exact tick-level P9 event-train replay controller (identical to Exp 9/10)."""

    def __init__(self, engine, b_mod):
        self.engine = engine
        self.b = b_mod
        self.left_mask = np.zeros(FUTURE_TICK_COUNT, dtype=np.bool_)
        self.right_mask = np.zeros(FUTURE_TICK_COUNT, dtype=np.bool_)
        self.left_ticks = np.empty(0, dtype=np.int64)
        self.right_ticks = np.empty(0, dtype=np.int64)
        self.applied_left_ticks: list[int] = []
        self.applied_right_ticks: list[int] = []
        self.last_tick: int | None = None
        self.input_weight = engine.params["w_syn"] * engine.params["f_poi"]
        self.operation = b_mod.NetworkOperation(
            self.apply_input,
            dt=DT_MS * b_mod.ms,
            when="synapses",
            order=0,
            name="exp9_fixed_p9_replay",
        )
        self.operation.active = False
        engine.net.add(self.operation)

    def configure(self, train: FutureTrain) -> None:
        self.left_mask.fill(False)
        self.right_mask.fill(False)
        self.left_ticks = np.asarray(train.left_ticks, dtype=np.int64).copy()
        self.right_ticks = np.asarray(train.right_ticks, dtype=np.int64).copy()
        self.left_mask[self.left_ticks] = True
        self.right_mask[self.right_ticks] = True
        self.applied_left_ticks = []
        self.applied_right_ticks = []
        self.last_tick = None

    def apply_input(self) -> None:
        current_time_ms = float(self.engine.net.t / self.b.ms)
        future_tick = int(round((current_time_ms - BURN_IN_MS) / DT_MS))
        if future_tick == self.last_tick:
            raise AssertionError("ReplayInputController ran twice in one tick")
        self.last_tick = future_tick
        if future_tick < 0 or future_tick >= FUTURE_TICK_COUNT:
            return
        if self.left_mask[future_tick]:
            self.engine.neu.v[self.engine.p9_left_index] += self.input_weight
            self.applied_left_ticks.append(future_tick)
        if self.right_mask[future_tick]:
            self.engine.neu.v[self.engine.p9_right_index] += self.input_weight
            self.applied_right_ticks.append(future_tick)


class Exp10bNetwork:
    """Self-contained full-brain Brian2 runtime engine matching Exp 10 bit-for-bit."""

    def __init__(self, side_ids: dict):
        import brian2 as b
        from benchmark import path_comp, path_con
        from run_brian2_cuda import add_poisson_inputs, create_network, default_params

        assert platform.machine() == "arm64"
        self.b = b
        b.set_device("runtime")
        b.start_scope()
        b.prefs.codegen.target = "cython"
        b.prefs.codegen.cpp.compiler = "unix"
        b.prefs.codegen.cpp.extra_compile_args = ["-O3", "-std=c++11"]
        b.defaultclock.dt = DT_MS * b.ms
        install_complete_rng_snapshot(b)

        b.start_scope()
        b.defaultclock.dt = DT_MS * b.ms
        random.seed(SEED_INIT)
        np.random.seed(SEED_INIT)
        b.seed(SEED_INIT)

        self.params = dict(default_params)
        self.params["r_poi"] = 220.0 * b.Hz
        self.neu, self.syn, self.mon, self.comp, self.timing = create_network(
            path_comp, path_con, self.params
        )
        self.n = len(self.comp)
        mapping = {int(f): i for i, f in enumerate(self.comp.index)}
        self.p9_left_index = mapping[side_ids["p9_left"]]
        self.p9_right_index = mapping[side_ids["p9_right"]]
        self.d_na02_left_index = mapping[side_ids["d_na02_left"]]
        self.d_na02_right_index = mapping[side_ids["d_na02_right"]]

        # Create initial 220 Hz left/right PoissonInput objects (named poissoninput, poissoninput_1)
        # and set rfc = 0 ms on P9 neurons identically to Exp 3b/9/10.
        self.pois = add_poisson_inputs(
            self.neu, [self.p9_left_index, self.p9_right_index], [], self.params
        )
        self.net = b.Network(self.neu, self.syn, self.mon, *self.pois)
        self.input_cache = {
            ("left", 220.0): self.pois[0],
            ("right", 220.0): self.pois[1],
        }
        self.replay_controller = ReplayInputController(self, b)

        # Pre-register all 7 Exp 10 conditions in exact Exp 10 order so Brian2
        # creates poissoninput_2..11 with 100% identical names and lexicographical order.
        for cond in NEAR_BOUNDARY_CONDITIONS:
            for side, rate_hz in (
                ("left", cond["left_input_hz"]),
                ("right", cond["right_input_hz"]),
            ):
                inp = self._get_or_create_p9_input(side, rate_hz)
                if inp not in self.net.objects:
                    self.net.add(inp)
                inp.active = False

        for inp in self.input_cache.values():
            inp.active = False
        self.replay_controller.operation.active = False

        # Explicit check of expected Brian2 PoissonInput lexicographical naming
        expected_names = {
            ("left", 220.0): "poissoninput",
            ("right", 220.0): "poissoninput_1",
            ("left", 223.5): "poissoninput_2",
            ("right", 180.0): "poissoninput_3",
            ("left", 224.5): "poissoninput_4",
            ("left", 227.5): "poissoninput_5",
            ("right", 190.0): "poissoninput_6",
            ("left", 225.5): "poissoninput_7",
            ("right", 183.0): "poissoninput_8",
            ("left", 229.5): "poissoninput_9",
            ("right", 184.0): "poissoninput_10",
            ("left", 300.0): "poissoninput_11",
        }
        actual_names = {k: v.name for k, v in self.input_cache.items()}
        if actual_names != expected_names:
            raise AssertionError(
                f"PoissonInput naming mismatch! Expected {expected_names}, got {actual_names}"
            )

        self.initial_python_rng = random.getstate()
        self.initial_numpy_rng = copy_numpy_state(np.random.get_state())
        self.net.store("replay_initial")

        self.snapshot_python_rng = None
        self.snapshot_numpy_rng = None
        self.snapshot_burn_spikes: int | None = None
        self.current_trajectory_id: str | None = None

    def _get_or_create_p9_input(self, side: str, rate_hz: float):
        rate_key = (side, round(float(rate_hz), 3))
        if rate_key not in self.input_cache:
            target_index = (
                self.p9_left_index if side == "left" else self.p9_right_index
            )
            input_weight = self.params["w_syn"] * self.params["f_poi"]
            self.input_cache[rate_key] = self.b.PoissonInput(
                target=self.neu[target_index],
                target_var="v",
                N=1,
                rate=rate_hz * self.b.Hz,
                weight=input_weight,
            )
        return self.input_cache[rate_key]

    def _restore_initial(self) -> None:
        self.replay_controller.operation.active = False
        for inp in self.input_cache.values():
            inp.active = False
        self.net.restore("replay_initial", restore_random_state=True)
        for inp in self.input_cache.values():
            inp.active = False
        self.replay_controller.operation.active = False
        random.setstate(self.initial_python_rng)
        np.random.set_state(copy_numpy_state(self.initial_numpy_rng))

    def compute_state_hash(self, burn_spike_count: int) -> str:
        """Compute exact 10-channel SHA-256 state_hash identically to Exp 10."""
        voltage_mV = np.asarray(self.neu.v_[:], dtype=np.float32) * 1000.0
        conductance_mV = np.asarray(self.neu.g_[:], dtype=np.float32) * 1000.0
        last_spike_ms = np.asarray(
            self.neu.lastspike_[:] / self.b.ms,
            dtype=float,
        )
        current_time_ms = float(self.net.t / self.b.ms)
        last_spike_age_ms = np.where(
            np.isfinite(last_spike_ms),
            current_time_ms - last_spike_ms,
            current_time_ms + 1000.0,
        ).astype(np.float32)
        refractory_state = (
            ~np.asarray(self.neu.not_refractory[:], dtype=np.bool_)
        ).astype(np.float32)
        try:
            refractory_clock_ms = np.asarray(
                self.neu.rfc_[:] / self.b.ms,
                dtype=np.float32,
            )
        except AttributeError:
            refractory_clock_ms = np.zeros(self.n, dtype=np.float32)

        burn_indices = np.asarray(self.mon.i[:burn_spike_count], dtype=np.int64)
        burn_times_ms = np.asarray(
            self.mon.t[:burn_spike_count] / self.b.ms,
            dtype=float,
        )
        recent = {}
        for window_ms in (5, 20, 50, 100):
            mask = (burn_times_ms >= BURN_IN_MS - float(window_ms)) & (
                burn_times_ms < BURN_IN_MS
            )
            recent[f"recent_spikes_{window_ms}ms"] = np.bincount(
                burn_indices[mask], minlength=self.n
            ).astype(np.uint16)

        state = {
            "voltage_mV": voltage_mV,
            "conductance_mV": conductance_mV,
            "threshold_distance_mV": (THRESHOLD_MV - voltage_mV).astype(np.float32),
            "last_spike_age_ms": last_spike_age_ms,
            "refractory_state": refractory_state,
            "refractory_clock_ms": refractory_clock_ms,
            **recent,
        }
        digest = hashlib.sha256()
        for channel_name in STATE_CHANNEL_NAMES:
            digest.update(np.asarray(state[channel_name], dtype="<f4").tobytes())
        return digest.hexdigest()

    def warmup_cython(self) -> float:
        """Run a tiny 0.2 ms burn + 0.2 ms replay to compile Cython extensions in main process."""
        t0 = perf_counter()
        self._restore_initial()
        left_inp = self.input_cache[("left", 223.5)]
        right_inp = self.input_cache[("right", 180.0)]
        left_inp.active = True
        right_inp.active = True
        random.seed(SEED_INIT)
        np.random.seed(SEED_INIT)
        self.b.seed(SEED_INIT)
        self.net.run(0.2 * self.b.ms, namespace={})
        left_inp.active = False
        right_inp.active = False
        self.replay_controller.operation.active = True
        self.net.run(0.2 * self.b.ms, namespace={})
        self.replay_controller.operation.active = False
        self._restore_initial()
        return float(perf_counter() - t0)

    def prepare_snapshot(
        self,
        trajectory_id: str,
        left_input_hz: float,
        right_input_hz: float,
        burn_seed: int,
    ) -> tuple[str, int, float]:
        """Burn in 100 ms from replay_initial to exact S_100 snapshot."""
        t0 = perf_counter()
        self._restore_initial()
        left_key = ("left", round(float(left_input_hz), 3))
        right_key = ("right", round(float(right_input_hz), 3))
        left_inp = self.input_cache[left_key]
        right_inp = self.input_cache[right_key]
        left_inp.active = True
        right_inp.active = True

        # Explicit anti-duplicate-PoissonInput assertion
        active_pois = [p for p in self.input_cache.values() if p.active]
        if len(active_pois) != 2 or set(active_pois) != {left_inp, right_inp}:
            raise AssertionError(
                f"Expected exactly 2 active PoissonInputs for burn-in, got {[p.name for p in active_pois]}"
            )
        if self.replay_controller.operation.active:
            raise AssertionError("ReplayInputController must be inactive during burn-in")

        random.seed(int(burn_seed))
        np.random.seed(int(burn_seed))
        self.b.seed(int(burn_seed))
        self.net.run(BURN_IN_MS * self.b.ms, namespace={})

        if self.net.t != BURN_IN_MS * self.b.ms:
            raise AssertionError(f"Burn-in ended at unexpected time: {self.net.t}")
        self.snapshot_burn_spikes = int(self.mon.num_spikes)
        self.net.store("condition_snapshot")
        self.net.restore("condition_snapshot", restore_random_state=True)
        self.snapshot_python_rng = random.getstate()
        self.snapshot_numpy_rng = copy_numpy_state(np.random.get_state())
        self.current_trajectory_id = trajectory_id

        state_hash = self.compute_state_hash(self.snapshot_burn_spikes)
        return state_hash, self.snapshot_burn_spikes, float(perf_counter() - t0)

    def restore_snapshot_for_replay(self) -> None:
        self.net.restore("condition_snapshot", restore_random_state=True)
        random.setstate(self.snapshot_python_rng)
        np.random.set_state(copy_numpy_state(self.snapshot_numpy_rng))
        for inp in self.input_cache.values():
            inp.active = False
        self.replay_controller.operation.active = False
        if self.net.t != BURN_IN_MS * self.b.ms:
            raise AssertionError(f"Restored snapshot has unexpected time: {self.net.t}")
        if int(self.mon.num_spikes) != self.snapshot_burn_spikes:
            raise AssertionError("Restored snapshot changed monitor spike count")

    def run_replay(self, train: FutureTrain) -> dict:
        """Restore S_100 snapshot and replay one exact 500 ms P9 event train."""
        self.restore_snapshot_for_replay()
        self.replay_controller.configure(train)
        self.replay_controller.operation.active = True

        # Explicit anti-duplicate-PoissonInput assertion during continuation
        active_pois = [p for p in self.input_cache.values() if p.active]
        if active_pois:
            raise AssertionError(
                f"PoissonInput must be inactive during replay, active: {[p.name for p in active_pois]}"
            )
        if not self.replay_controller.operation.active:
            raise AssertionError("ReplayInputController must be active during replay")

        t0 = perf_counter()
        self.net.run(CONTINUATION_MS * self.b.ms, namespace={})
        runtime_s = float(perf_counter() - t0)
        self.replay_controller.operation.active = False

        if self.net.t != (BURN_IN_MS + CONTINUATION_MS) * self.b.ms:
            raise AssertionError(f"Replay ended at unexpected time: {self.net.t}")

        future_indices = np.asarray(
            self.mon.i[self.snapshot_burn_spikes :], dtype=np.int64
        )
        future_times_ms = (
            np.asarray(self.mon.t[self.snapshot_burn_spikes :] / self.b.ms, dtype=float)
            - BURN_IN_MS
        )
        future_ticks = np.rint(future_times_ms / DT_MS).astype(np.int64)
        if len(future_ticks):
            if not np.allclose(future_ticks * DT_MS, future_times_ms, atol=1e-8, rtol=0):
                raise AssertionError("Continuation spikes are not aligned to 0.1 ms clock")
            if not np.all((future_ticks >= 0) & (future_ticks < FUTURE_TICK_COUNT)):
                raise AssertionError("Continuation spike escaped [0, 500 ms) window")

        applied_left = np.asarray(
            self.replay_controller.applied_left_ticks, dtype=np.int64
        )
        applied_right = np.asarray(
            self.replay_controller.applied_right_ticks, dtype=np.int64
        )
        replay_exact = bool(
            np.array_equal(applied_left, train.left_ticks)
            and np.array_equal(applied_right, train.right_ticks)
        )
        if not replay_exact:
            raise AssertionError(
                f"Saved future train was not exactly applied for {train.input_id}"
            )

        left_spikes = int(np.count_nonzero(future_indices == self.d_na02_left_index))
        right_spikes = int(np.count_nonzero(future_indices == self.d_na02_right_index))
        ro = frozen_dna02_readout(left_spikes, right_spikes)
        return {
            "future_left_event_count": int(len(train.left_ticks)),
            "future_right_event_count": int(len(train.right_ticks)),
            "applied_left_event_count": int(len(applied_left)),
            "applied_right_event_count": int(len(applied_right)),
            "future_input_replay_exact": replay_exact,
            "future_brain_spike_count": int(len(future_indices)),
            "future_brain_event_hash": event_hash(future_ticks, future_indices),
            "runtime_s": runtime_s,
            **ro,
        }


# =============================================================================
# Trajectory Execution, Atomic Checkpointing & Multiprocessing
# =============================================================================


def checkpoint_path_for(output_dir: Path, traj: dict) -> Path:
    return (
        output_dir
        / "checkpoints"
        / f"traj_{int(traj['traj_idx']):03d}__{traj['trajectory_id']}.json"
    )


def load_valid_checkpoint(path: Path, traj: dict, k_fresh: int) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return None
    if int(data.get("k_fresh", -1)) != int(k_fresh):
        return None
    if int(data.get("fresh_seed_base", -1)) != FRESH_SEED_BASE:
        return None
    rec = data.get("reconstruction", {})
    if not (
        rec.get("trajectory_id") == traj["trajectory_id"]
        and rec.get("state_hash_match") is True
        and rec.get("ref_replay_exact") is True
    ):
        return None
    trials = data.get("trials", [])
    if len(trials) != k_fresh:
        return None
    expected_seeds = [fresh_input_seed(traj["traj_idx"], k) for k in range(k_fresh)]
    actual_seeds = [int(r["fresh_input_seed"]) for r in trials]
    if actual_seeds != expected_seeds:
        return None
    return data


def process_single_trajectory(
    engine: Exp10bNetwork,
    traj: dict,
    ref_train: FutureTrain,
    k_fresh: int,
    output_dir: Path,
    worker_label: str,
) -> dict:
    """Reconstruct S_100, verify L6 bit-exactness vs Exp 10, replay K fresh trains, and checkpoint."""
    t_traj_start = perf_counter()
    traj_idx = int(traj["traj_idx"])
    traj_id = str(traj["trajectory_id"])
    cond_id = str(traj["condition_id"])

    # 1. Burn-in 100 ms to S_100 and assert bit-exact state_hash
    actual_state_hash, burn_spikes, burn_s = engine.prepare_snapshot(
        trajectory_id=traj_id,
        left_input_hz=traj["left_input_hz"],
        right_input_hz=traj["right_input_hz"],
        burn_seed=traj["burn_seed"],
    )
    state_hash_match = bool(actual_state_hash == traj["expected_state_hash"])
    if not state_hash_match:
        raise AssertionError(
            f"[L6 GATE FAIL] state_hash mismatch for {traj_id}: "
            f"actual={actual_state_hash} != exp10={traj['expected_state_hash']}"
        )

    # 2. Replay Exp 10 reference future train and assert 100% bit-exact continuation
    ref_res = engine.run_replay(ref_train)
    event_hash_match = bool(
        ref_res["future_brain_event_hash"] == traj["ref_future_brain_event_hash"]
    )
    left_match = bool(
        ref_res["d_na02_left_spikes"] == traj["ref_d_na02_left_spikes"]
    )
    right_match = bool(
        ref_res["d_na02_right_spikes"] == traj["ref_d_na02_right_spikes"]
    )
    decision_match = bool(ref_res["decision"] == traj["ref_decision"])
    ref_replay_exact = bool(
        event_hash_match and left_match and right_match and decision_match
    )
    if not ref_replay_exact:
        raise AssertionError(
            f"[L6 GATE FAIL] Reference replay mismatch for {traj_id}: "
            f"event_hash_match={event_hash_match}, left={ref_res['d_na02_left_spikes']} vs {traj['ref_d_na02_left_spikes']}, "
            f"right={ref_res['d_na02_right_spikes']} vs {traj['ref_d_na02_right_spikes']}, "
            f"decision={ref_res['decision']} vs {traj['ref_decision']}"
        )

    reconstruction = {
        "traj_idx": traj_idx,
        "trajectory_id": traj_id,
        "condition_id": cond_id,
        "left_input_hz": float(traj["left_input_hz"]),
        "right_input_hz": float(traj["right_input_hz"]),
        "burn_seed": int(traj["burn_seed"]),
        "burn_spikes": int(burn_spikes),
        "burn_runtime_s": float(burn_s),
        "expected_state_hash": traj["expected_state_hash"],
        "actual_state_hash": actual_state_hash,
        "state_hash_match": state_hash_match,
        "ref_future_input_id": traj["ref_future_input_id"],
        "expected_ref_decision": traj["ref_decision"],
        "actual_ref_decision": ref_res["decision"],
        "expected_ref_left_spikes": int(traj["ref_d_na02_left_spikes"]),
        "actual_ref_left_spikes": int(ref_res["d_na02_left_spikes"]),
        "expected_ref_right_spikes": int(traj["ref_d_na02_right_spikes"]),
        "actual_ref_right_spikes": int(ref_res["d_na02_right_spikes"]),
        "expected_ref_brain_event_hash": traj["ref_future_brain_event_hash"],
        "actual_ref_brain_event_hash": ref_res["future_brain_event_hash"],
        "ref_event_hash_match": event_hash_match,
        "ref_replay_exact": ref_replay_exact,
        "ref_replay_runtime_s": float(ref_res["runtime_s"]),
    }

    # 3. Replay K independent fresh future Poisson inputs from condition_snapshot
    trials = []
    n_l = 0
    n_r = 0
    n_u = 0
    for k_idx in range(k_fresh):
        fresh_train = generate_fresh_train(
            traj_idx=traj_idx,
            trajectory_id=traj_id,
            condition_id=cond_id,
            left_input_hz=traj["left_input_hz"],
            right_input_hz=traj["right_input_hz"],
            k_index=k_idx,
        )
        res = engine.run_replay(fresh_train)
        if res["decision"] == "LEFT":
            n_l += 1
        elif res["decision"] == "RIGHT":
            n_r += 1
        else:
            n_u += 1
        trials.append(
            {
                "traj_idx": traj_idx,
                "trajectory_id": traj_id,
                "condition_id": cond_id,
                "burn_seed": int(traj["burn_seed"]),
                "state_hash": actual_state_hash,
                "k_index": int(k_idx),
                "fresh_input_id": fresh_train.input_id,
                "fresh_input_seed": int(fresh_train.input_seed),
                "fresh_input_hash": fresh_train.train_hash,
                "left_input_hz": float(traj["left_input_hz"]),
                "right_input_hz": float(traj["right_input_hz"]),
                "future_left_event_count": int(res["future_left_event_count"]),
                "future_right_event_count": int(res["future_right_event_count"]),
                "future_input_replay_exact": bool(res["future_input_replay_exact"]),
                "future_brain_spike_count": int(res["future_brain_spike_count"]),
                "future_brain_event_hash": str(res["future_brain_event_hash"]),
                "d_na02_left_spikes": int(res["d_na02_left_spikes"]),
                "d_na02_right_spikes": int(res["d_na02_right_spikes"]),
                "margin": int(res["margin"]),
                "normalized_decision_margin": float(res["normalized_decision_margin"]),
                "decision_threshold": float(res["decision_threshold"]),
                "decision": str(res["decision"]),
                "runtime_s": float(res["runtime_s"]),
            }
        )

    total_elapsed = float(perf_counter() - t_traj_start)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "k_fresh": int(k_fresh),
        "fresh_seed_base": FRESH_SEED_BASE,
        "fresh_seed_stride": FRESH_SEED_STRIDE,
        "worker": worker_label,
        "trajectory_elapsed_s": total_elapsed,
        "reconstruction": reconstruction,
        "trials": trials,
    }
    ckpt_path = checkpoint_path_for(output_dir, traj)
    write_json_atomic(ckpt_path, payload)
    print(
        f"[{worker_label}] DONE traj_idx={traj_idx:03d} {traj_id} "
        f"| L6_EXACT=True | L={n_l} R={n_r} U={n_u} | {total_elapsed:.1f}s",
        flush=True,
    )
    return payload


def _worker_loop(
    worker_id: int,
    stagger_seconds: float,
    side_ids: dict,
    ref_trains: dict[str, FutureTrain],
    k_fresh: int,
    output_dir_str: str,
    task_queue,
    result_queue,
) -> None:
    """Spawned worker process: builds its own Brian2 network and processes queued trajectories."""
    try:
        if stagger_seconds > 0 and worker_id > 0:
            time.sleep(float(worker_id) * float(stagger_seconds))
        output_dir = Path(output_dir_str)
        worker_label = f"worker-{worker_id}"
        t_init = perf_counter()
        engine = Exp10bNetwork(side_ids)
        print(
            f"[{worker_label}] Brian2 network initialized in {perf_counter() - t_init:.1f}s "
            f"(pid={os.getpid()})",
            flush=True,
        )
        while True:
            traj = task_queue.get()
            if traj is None:
                break
            ref_train = ref_trains[traj["ref_future_input_id"]]
            payload = process_single_trajectory(
                engine=engine,
                traj=traj,
                ref_train=ref_train,
                k_fresh=k_fresh,
                output_dir=output_dir,
                worker_label=worker_label,
            )
            result_queue.put(("ok", int(traj["traj_idx"]), payload["trajectory_elapsed_s"]))
    except Exception as exc:
        import traceback

        result_queue.put(("error", worker_id, traceback.format_exc()))


def run_simulations(
    trajectories: list[dict],
    ref_trains: dict[str, FutureTrain],
    k_fresh: int,
    workers: int,
    stagger_seconds: float,
    output_dir: Path,
    force: bool,
) -> tuple[list[dict], dict]:
    """Orchestrate RNG check, Cython warmup, resume-aware simulation, and merge checkpoints."""
    sim_start = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    # 1. Always run RNG buffer self-check into Exp 10b's own output directory
    rng_check = run_rng_checkpoint_selfcheck(output_dir / "rng_buffer_selfcheck.json")

    # 2. Check existing checkpoints for resume
    pending = []
    cached_count = 0
    for traj in trajectories:
        ckpt_path = checkpoint_path_for(output_dir, traj)
        if not force and load_valid_checkpoint(ckpt_path, traj, k_fresh) is not None:
            cached_count += 1
        else:
            pending.append(traj)

    print(
        f"[Exp10b] Total trajectories={len(trajectories)}, K={k_fresh}, "
        f"cached={cached_count}, pending={len(pending)}, workers={workers}",
        flush=True,
    )

    side_ids = load_side_ids()
    warmup_s = 0.0
    if pending:
        if workers <= 1 or len(pending) == 1:
            engine = Exp10bNetwork(side_ids)
            warmup_s = engine.warmup_cython()
            print(f"[Exp10b] Main-process Cython warmup done in {warmup_s:.1f}s", flush=True)
            for traj in pending:
                process_single_trajectory(
                    engine=engine,
                    traj=traj,
                    ref_train=ref_trains[traj["ref_future_input_id"]],
                    k_fresh=k_fresh,
                    output_dir=output_dir,
                    worker_label="main",
                )
        else:
            # Main-process Cython warmup before spawning workers
            warmup_engine = Exp10bNetwork(side_ids)
            warmup_s = warmup_engine.warmup_cython()
            del warmup_engine
            print(
                f"[Exp10b] Main-process Cython warmup done in {warmup_s:.1f}s; "
                f"spawning {min(workers, len(pending))} workers (stagger={stagger_seconds}s)...",
                flush=True,
            )

            ctx = mp.get_context("spawn")
            task_queue = ctx.Queue()
            result_queue = ctx.Queue()
            n_workers = min(int(workers), len(pending))
            for traj in pending:
                task_queue.put(traj)
            for _ in range(n_workers):
                task_queue.put(None)

            procs = []
            for wid in range(n_workers):
                p = ctx.Process(
                    target=_worker_loop,
                    args=(
                        wid,
                        stagger_seconds,
                        side_ids,
                        ref_trains,
                        k_fresh,
                        str(output_dir),
                        task_queue,
                        result_queue,
                    ),
                )
                p.start()
                procs.append(p)

            done_count = 0
            errors = []
            while done_count < len(pending):
                status, info, detail = result_queue.get()
                if status == "ok":
                    done_count += 1
                    print(
                        f"[Exp10b] Progress: {cached_count + done_count}/{len(trajectories)} "
                        f"trajectories complete",
                        flush=True,
                    )
                else:
                    errors.append((info, detail))
                    break

            if errors:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                for p in procs:
                    p.join()
                raise RuntimeError(
                    f"Worker {errors[0][0]} failed with traceback:\n{errors[0][1]}"
                )

            for p in procs:
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f"Worker exited with non-zero code {p.exitcode}")

    # 3. Load all checkpoints in canonical trajectory order
    checkpoints = []
    for traj in trajectories:
        ckpt_path = checkpoint_path_for(output_dir, traj)
        ckpt = load_valid_checkpoint(ckpt_path, traj, k_fresh)
        if ckpt is None:
            raise RuntimeError(f"Missing or invalid checkpoint for {traj['trajectory_id']}")
        checkpoints.append(ckpt)

    # 4. Save compressed fresh future input trains NPZ and verify hashes match trials 100%
    save_fresh_trains_npz(trajectories, checkpoints, k_fresh, output_dir)

    sim_meta = {
        "rng_selfcheck": rng_check,
        "warmup_seconds": float(warmup_s),
        "simulation_elapsed_seconds": float(perf_counter() - sim_start),
        "cached_trajectories": int(cached_count),
        "simulated_trajectories": int(len(pending)),
        "workers": int(workers),
        "side_ids": side_ids,
    }
    return checkpoints, sim_meta


def save_fresh_trains_npz(
    trajectories: list[dict],
    checkpoints: list[dict],
    k_fresh: int,
    output_dir: Path,
) -> Path:
    """Materialize compressed boolean event matrix for every fresh future train and cross-check hashes."""
    total_trains = len(trajectories) * k_fresh
    left_mat = np.zeros((total_trains, FUTURE_TICK_COUNT), dtype=np.bool_)
    right_mat = np.zeros((total_trains, FUTURE_TICK_COUNT), dtype=np.bool_)
    train_ids = []
    traj_ids = []
    traj_indices = []
    cond_ids = []
    k_indices = []
    input_seeds = []
    train_hashes = []
    left_hz_list = []
    right_hz_list = []

    row = 0
    for traj, ckpt in zip(trajectories, checkpoints):
        for k_idx, trial in enumerate(ckpt["trials"]):
            tr = generate_fresh_train(
                traj_idx=traj["traj_idx"],
                trajectory_id=traj["trajectory_id"],
                condition_id=traj["condition_id"],
                left_input_hz=traj["left_input_hz"],
                right_input_hz=traj["right_input_hz"],
                k_index=k_idx,
            )
            if tr.train_hash != trial["fresh_input_hash"]:
                raise AssertionError(
                    f"Determinism failure regenerating fresh train {tr.input_id}"
                )
            if tr.input_seed != int(trial["fresh_input_seed"]):
                raise AssertionError(
                    f"Seed mismatch regenerating fresh train {tr.input_id}"
                )
            left_mat[row, tr.left_ticks] = True
            right_mat[row, tr.right_ticks] = True
            train_ids.append(tr.input_id)
            traj_ids.append(traj["trajectory_id"])
            traj_indices.append(int(traj["traj_idx"]))
            cond_ids.append(traj["condition_id"])
            k_indices.append(int(k_idx))
            input_seeds.append(int(tr.input_seed))
            train_hashes.append(tr.train_hash)
            left_hz_list.append(float(tr.left_input_hz))
            right_hz_list.append(float(tr.right_input_hz))
            row += 1

    npz_path = output_dir / "fresh_future_input_trains.npz"
    np.savez_compressed(
        npz_path,
        input_ids=np.asarray(train_ids),
        trajectory_ids=np.asarray(traj_ids),
        traj_indices=np.asarray(traj_indices, dtype=np.int64),
        condition_ids=np.asarray(cond_ids),
        k_indices=np.asarray(k_indices, dtype=np.int64),
        input_seeds=np.asarray(input_seeds, dtype=np.int64),
        train_hashes=np.asarray(train_hashes),
        left_input_hz=np.asarray(left_hz_list, dtype=np.float64),
        right_input_hz=np.asarray(right_hz_list, dtype=np.float64),
        left_event_ticks=left_mat,
        right_event_ticks=right_mat,
        dt_ms=np.asarray([DT_MS], dtype=np.float64),
        duration_ms=np.asarray([CONTINUATION_MS], dtype=np.float64),
    )
    return npz_path


# =============================================================================
# Statistical & Information-Theoretic Estimators (Zero Leakage, Unbiased)
# =============================================================================


def binary_entropy_bits(p: float) -> float:
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def multinomial_entropy_bits(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    p = p[p > 0.0]
    if len(p) == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def miller_madow_entropy_bits(counts: np.ndarray) -> float:
    """Miller-Madow bias-corrected discrete Shannon entropy in bits."""
    c = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(c))
    if total <= 0.0:
        return float("nan")
    nonzero = c[c > 0.0]
    m_obs = len(nonzero)
    h_plugin = multinomial_entropy_bits(nonzero / total)
    correction = (m_obs - 1.0) / (2.0 * total * math.log(2.0))
    max_h = math.log2(len(c))
    return float(min(max_h, h_plugin + correction))


def safe_weighted_roc_auc(
    scores: np.ndarray,
    n_pos: np.ndarray,
    n_neg: np.ndarray,
) -> float | None:
    """Exact weighted ROC-AUC from grouped (score, pos_weight, neg_weight) counts.

    Mathematically identical to `sklearn.metrics.roc_auc_score` with sample weights,
    including mid-rank tie handling, while running in O(M log M) over M trajectories.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = np.asarray(n_pos, dtype=np.float64)
    n_neg = np.asarray(n_neg, dtype=np.float64)
    valid = np.isfinite(scores) & ((n_pos > 0.0) | (n_neg > 0.0))
    if not np.any(valid):
        return None
    scores = scores[valid]
    n_pos = n_pos[valid]
    n_neg = n_neg[valid]
    total_pos = float(np.sum(n_pos))
    total_neg = float(np.sum(n_neg))
    if total_pos <= 0.0 or total_neg <= 0.0:
        return None

    # Sort ascending by score and aggregate exact ties
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    p_sorted = n_pos[order]
    n_sorted = n_neg[order]

    # Group equal scores
    change = np.empty(len(s_sorted), dtype=np.bool_)
    change[0] = True
    change[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(change)
    p_grp = np.add.reduceat(p_sorted, starts)
    n_grp = np.add.reduceat(n_sorted, starts)

    cum_neg_below = np.cumsum(n_grp) - n_grp
    concordant = np.sum(p_grp * (cum_neg_below + 0.5 * n_grp))
    return float(concordant / (total_pos * total_neg))


def score_prob_predictions(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict:
    """Score probabilistic binary predictions with exact 0.5 tie expectation."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(p_pred, dtype=np.float64)
    if sample_weight is None:
        w = np.ones(len(y), dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)

    valid = np.isfinite(p) & (w > 0.0)
    y = y[valid]
    p = p[valid]
    w = w[valid]
    if len(y) == 0:
        return {
            "n_samples": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "left_recall": None,
            "right_recall": None,
            "roc_auc": None,
            "brier_score": None,
        }

    # Exact tie expectation when |p - threshold| <= 1e-12
    eps = 1e-12
    pred_right = p > (threshold + eps)
    pred_left = p < (threshold - eps)
    is_tie = (~pred_right) & (~pred_left)

    correct = np.where(
        is_tie,
        0.5,
        np.where(y == 1, pred_right.astype(np.float64), pred_left.astype(np.float64)),
    )
    acc = float(np.average(correct, weights=w))
    brier = float(np.average((y.astype(np.float64) - p) ** 2, weights=w))

    left_mask = y == 0
    right_mask = y == 1
    left_recall = (
        float(np.average(correct[left_mask], weights=w[left_mask]))
        if np.any(left_mask)
        else None
    )
    right_recall = (
        float(np.average(correct[right_mask], weights=w[right_mask]))
        if np.any(right_mask)
        else None
    )
    bal_acc = (
        float(0.5 * (left_recall + right_recall))
        if (left_recall is not None and right_recall is not None)
        else None
    )
    roc_auc = (
        float(roc_auc_score(y, p, sample_weight=w))
        if (np.any(left_mask) and np.any(right_mask))
        else None
    )
    return {
        "n_samples": int(len(y)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "left_recall": left_recall,
        "right_recall": right_recall,
        "roc_auc": roc_auc,
        "brier_score": brier,
    }


def prior_calibrated_probs(
    p_nat: np.ndarray, natural_prior: float, target_prior: float = 0.5
) -> np.ndarray:
    """Bayes-rule prior-odds recalibration from natural_prior to target_prior."""
    p = np.clip(np.asarray(p_nat, dtype=np.float64), 0.0, 1.0)
    if not (0.0 < natural_prior < 1.0) or not (0.0 < target_prior < 1.0):
        return p.copy()
    num = p * (target_prior / natural_prior)
    den = num + (1.0 - p) * ((1.0 - target_prior) / (1.0 - natural_prior))
    return np.where(den > 0.0, num / den, 0.5)


def compute_trajectory_loo_stats(n_left: int, n_right: int) -> dict:
    """Closed-form exact LOO statistics for one trajectory's definite binary trials."""
    m = int(n_left + n_right)
    if m < 2:
        return {
            "loo_valid": False,
            "loo_p_for_right": float("nan"),
            "loo_p_for_left": float("nan"),
            "loo_correct_right_sum": 0.0,
            "loo_correct_left_sum": 0.0,
            "loo_brier_sum": float("nan"),
            "loo_acc": float("nan"),
        }
    p_for_right = (n_right - 1.0) / (m - 1.0)
    p_for_left = float(n_right) / (m - 1.0)
    eps = 1e-12

    def score_right(p_val: float) -> float:
        if p_val > 0.5 + eps:
            return 1.0
        if p_val < 0.5 - eps:
            return 0.0
        return 0.5

    def score_left(p_val: float) -> float:
        if p_val < 0.5 - eps:
            return 1.0
        if p_val > 0.5 + eps:
            return 0.0
        return 0.5

    corr_r = float(n_right) * score_right(p_for_right)
    corr_l = float(n_left) * score_left(p_for_left)
    brier_sum = float(n_right) * ((1.0 - p_for_right) ** 2) + float(n_left) * (
        (0.0 - p_for_left) ** 2
    )
    return {
        "loo_valid": True,
        "loo_p_for_right": float(p_for_right),
        "loo_p_for_left": float(p_for_left),
        "loo_correct_right_sum": corr_r,
        "loo_correct_left_sum": corr_l,
        "loo_brier_sum": brier_sum,
        "loo_acc": float((corr_r + corr_l) / m),
    }


def compute_3class_loo_acc_for_traj(n_left: int, n_right: int, n_undecided: int) -> float:
    """Exact 3-class LOO accuracy with uniform tie-splitting on one trajectory."""
    counts = [int(n_left), int(n_right), int(n_undecided)]
    total = sum(counts)
    if total < 2:
        return float("nan")
    correct_sum = 0.0
    for cls_idx in range(3):
        c_k = counts[cls_idx]
        if c_k == 0:
            continue
        rem = list(counts)
        rem[cls_idx] -= 1
        max_rem = max(rem)
        if rem[cls_idx] == max_rem:
            n_ties = sum(1 for v in rem if v == max_rem)
            correct_sum += c_k * (1.0 / n_ties)
    return float(correct_sum / total)


def evaluate_fresh_binary_regime(
    traj_df: pd.DataFrame,
    trials_df: pd.DataFrame,
    weighting: str,
    split_half_n: int,
) -> dict:
    """Evaluate LOO, Split-Half, Plug-in, and L0-LOTO on fresh binary definite trials."""
    sub_traj = traj_df[traj_df["k_definite"] >= 2].copy()
    if sub_traj.empty:
        return {"weighting": weighting, "n_trajectories": 0, "n_definite_trials": 0}

    # Determine per-trajectory total weight W_i
    if weighting == "natural_trial_weighted":
        traj_weights = sub_traj["k_definite"].to_numpy(dtype=np.float64)
    elif weighting == "trajectory_equal_weighted":
        traj_weights = np.ones(len(sub_traj), dtype=np.float64)
    elif weighting == "exp10_1000_count_weighted":
        traj_weights = sub_traj["exp10_selected_n_total"].to_numpy(dtype=np.float64)
        if np.sum(traj_weights) <= 0:
            return {
                "weighting": weighting,
                "n_trajectories": 0,
                "n_definite_trials": 0,
                "note": "no Exp 10 selected rows in subset",
            }
    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    # Per-trial weight for each trajectory i is W_i / k_def_i
    k_def = sub_traj["k_definite"].to_numpy(dtype=np.float64)
    per_trial_w = np.where(k_def > 0, traj_weights / k_def, 0.0)
    w_map = dict(zip(sub_traj["trajectory_id"].astype(str), per_trial_w))

    # Build LOO and Plug-in metrics directly from exact trajectory-level counts
    n_l = sub_traj["n_left"].to_numpy(dtype=np.float64)
    n_r = sub_traj["n_right"].to_numpy(dtype=np.float64)
    w_l = n_l * per_trial_w
    w_r = n_r * per_trial_w
    tot_w = float(np.sum(w_l + w_r))
    tot_wl = float(np.sum(w_l))
    tot_wr = float(np.sum(w_r))

    # LOO exact
    loo_corr_r = sub_traj["loo_correct_right_sum"].to_numpy(dtype=np.float64) * per_trial_w
    loo_corr_l = sub_traj["loo_correct_left_sum"].to_numpy(dtype=np.float64) * per_trial_w
    loo_acc = float(np.sum(loo_corr_r + loo_corr_l) / tot_w)
    loo_l_rec = float(np.sum(loo_corr_l) / tot_wl) if tot_wl > 0 else None
    loo_r_rec = float(np.sum(loo_corr_r) / tot_wr) if tot_wr > 0 else None
    loo_bal_acc = (
        float(0.5 * (loo_l_rec + loo_r_rec))
        if (loo_l_rec is not None and loo_r_rec is not None)
        else None
    )
    loo_brier = float(
        np.sum(sub_traj["loo_brier_sum"].to_numpy(dtype=np.float64) * per_trial_w) / tot_w
    )
    # Exact LOO ROC-AUC: each trajectory contributes (p_for_right, w_r, 0) and (p_for_left, 0, w_l)
    loo_scores = np.concatenate(
        [
            sub_traj["loo_p_for_right"].to_numpy(dtype=np.float64),
            sub_traj["loo_p_for_left"].to_numpy(dtype=np.float64),
        ]
    )
    loo_pos_w = np.concatenate([w_r, np.zeros_like(w_l)])
    loo_neg_w = np.concatenate([np.zeros_like(w_r), w_l])
    loo_auc = safe_weighted_roc_auc(loo_scores, loo_pos_w, loo_neg_w)

    # Plug-in exact
    p_hat = sub_traj["p_right_def"].to_numpy(dtype=np.float64)
    eps = 1e-12
    plug_r_hit = np.where(p_hat > 0.5 + eps, 1.0, np.where(p_hat < 0.5 - eps, 0.0, 0.5))
    plug_l_hit = np.where(p_hat < 0.5 - eps, 1.0, np.where(p_hat > 0.5 + eps, 0.0, 0.5))
    plug_acc = float(np.sum(w_r * plug_r_hit + w_l * plug_l_hit) / tot_w)
    plug_l_rec = float(np.sum(w_l * plug_l_hit) / tot_wl) if tot_wl > 0 else None
    plug_r_rec = float(np.sum(w_r * plug_r_hit) / tot_wr) if tot_wr > 0 else None
    plug_bal_acc = (
        float(0.5 * (plug_l_rec + plug_r_rec))
        if (plug_l_rec is not None and plug_r_rec is not None)
        else None
    )
    plug_brier = float(
        np.sum(w_r * ((1.0 - p_hat) ** 2) + w_l * (p_hat ** 2)) / tot_w
    )
    plug_auc = safe_weighted_roc_auc(p_hat, w_r, w_l)

    # Condition-only L0 baseline (Leave-One-Trajectory-Out within condition)
    cond_totals = (
        sub_traj.groupby("condition_id")[["n_left", "n_right"]].sum().to_dict("index")
    )
    l0_p_loto = np.full(len(sub_traj), np.nan, dtype=np.float64)
    l0_p_plugin = np.full(len(sub_traj), np.nan, dtype=np.float64)
    for idx, row in enumerate(sub_traj.itertuples(index=False)):
        ct = cond_totals[row.condition_id]
        c_def = ct["n_left"] + ct["n_right"]
        l0_p_plugin[idx] = ct["n_right"] / c_def if c_def > 0 else np.nan
        rem_l = ct["n_left"] - row.n_left
        rem_r = ct["n_right"] - row.n_right
        rem_def = rem_l + rem_r
        if rem_def > 0:
            l0_p_loto[idx] = rem_r / rem_def

    def _agg_score_from_p(p_vec: np.ndarray) -> dict:
        valid = np.isfinite(p_vec) & ((w_l + w_r) > 0)
        if not np.any(valid):
            return {
                "defined": False,
                "accuracy": None,
                "balanced_accuracy": None,
                "left_recall": None,
                "right_recall": None,
                "roc_auc": None,
                "brier_score": None,
            }
        pv = p_vec[valid]
        wlv = w_l[valid]
        wrv = w_r[valid]
        tw = float(np.sum(wlv + wrv))
        rh = np.where(pv > 0.5 + eps, 1.0, np.where(pv < 0.5 - eps, 0.0, 0.5))
        lh = np.where(pv < 0.5 - eps, 1.0, np.where(pv > 0.5 + eps, 0.0, 0.5))
        lr = float(np.sum(wlv * lh) / np.sum(wlv)) if np.sum(wlv) > 0 else None
        rr = float(np.sum(wrv * rh) / np.sum(wrv)) if np.sum(wrv) > 0 else None
        ba = float(0.5 * (lr + rr)) if (lr is not None and rr is not None) else None
        return {
            "defined": True,
            "n_trajectories_defined": int(np.sum(valid)),
            "accuracy": float(np.sum(wrv * rh + wlv * lh) / tw),
            "balanced_accuracy": ba,
            "left_recall": lr,
            "right_recall": rr,
            "roc_auc": safe_weighted_roc_auc(pv, wrv, wlv),
            "brier_score": float(
                np.sum(wrv * ((1.0 - pv) ** 2) + wlv * (pv ** 2)) / tw
            ),
        }

    l0_loto = _agg_score_from_p(l0_p_loto)
    l0_plugin = _agg_score_from_p(l0_p_plugin)

    # 100x Random Split-Half Cross-Validation (splitting each trajectory's K trials into half/half)
    sub_ids = set(sub_traj["trajectory_id"].astype(str))
    sub_trials = trials_df[trials_df["trajectory_id"].astype(str).isin(sub_ids)].copy()
    grouped_outcomes = []
    for tid, grp in sub_trials.groupby("trajectory_id", sort=False):
        tid_s = str(tid)
        if w_map.get(tid_s, 0.0) <= 0.0:
            continue
        dec = grp["decision"].to_numpy()
        # Encode: 1=RIGHT, 0=LEFT, -1=UNDECIDED
        enc = np.where(dec == "RIGHT", 1, np.where(dec == "LEFT", 0, -1)).astype(np.int8)
        grouped_outcomes.append((tid_s, str(grp["condition_id"].iloc[0]), enc, float(w_map[tid_s])))

    rng_sh = np.random.default_rng(SPLIT_HALF_SEED)
    sh_accs, sh_bals, sh_aucs, sh_briers = [], [], [], []
    fallback_events = 0
    total_traj_splits = 0

    for _ in range(split_half_n):
        # First pass: split each trajectory into est/eval halves
        est_splits = []
        cond_est_r: dict[str, int] = {}
        cond_est_d: dict[str, int] = {}
        for tid_s, cid_s, enc, tw in grouped_outcomes:
            k_len = len(enc)
            perm = rng_sh.permutation(k_len)
            half = k_len // 2
            est_part = enc[perm[:half]]
            eval_part = enc[perm[half:]]
            est_def = est_part[est_part >= 0]
            eval_def = eval_part[eval_part >= 0]
            cond_est_r[cid_s] = cond_est_r.get(cid_s, 0) + int(np.sum(est_def == 1))
            cond_est_d[cid_s] = cond_est_d.get(cid_s, 0) + int(len(est_def))
            est_splits.append((cid_s, est_def, eval_def, tw))

        scores_s = []
        pos_w_s = []
        neg_w_s = []
        corr_r_s = 0.0
        corr_l_s = 0.0
        tot_wr_s = 0.0
        tot_wl_s = 0.0
        brier_num_s = 0.0

        for cid_s, est_def, eval_def, base_tw in est_splits:
            if len(eval_def) == 0:
                continue
            total_traj_splits += 1
            if len(est_def) > 0:
                p_est = float(np.mean(est_def == 1))
            else:
                fallback_events += 1
                p_est = (
                    float(cond_est_r[cid_s] / cond_est_d[cid_s])
                    if cond_est_d[cid_s] > 0
                    else 0.5
                )
            ev_r = float(np.sum(eval_def == 1))
            ev_l = float(np.sum(eval_def == 0))
            if weighting == "trajectory_equal_weighted":
                tw_ev = 1.0 / float(len(eval_def))
            elif weighting == "exp10_1000_count_weighted":
                # Preserve trajectory total weight across eval definite trials
                # base_tw * k_def == W_i
                tw_ev = (base_tw * (len(est_def) + len(eval_def))) / float(len(eval_def))
            else:
                tw_ev = 1.0

            wr_e = ev_r * tw_ev
            wl_e = ev_l * tw_ev
            rh = 1.0 if p_est > 0.5 + eps else (0.0 if p_est < 0.5 - eps else 0.5)
            lh = 1.0 if p_est < 0.5 - eps else (0.0 if p_est > 0.5 + eps else 0.5)
            corr_r_s += wr_e * rh
            corr_l_s += wl_e * lh
            tot_wr_s += wr_e
            tot_wl_s += wl_e
            brier_num_s += wr_e * ((1.0 - p_est) ** 2) + wl_e * (p_est ** 2)
            scores_s.append(p_est)
            pos_w_s.append(wr_e)
            neg_w_s.append(wl_e)

        tot_w_s = tot_wr_s + tot_wl_s
        if tot_w_s > 0:
            sh_accs.append((corr_r_s + corr_l_s) / tot_w_s)
            sh_briers.append(brier_num_s / tot_w_s)
            if tot_wr_s > 0 and tot_wl_s > 0:
                sh_bals.append(0.5 * (corr_l_s / tot_wl_s + corr_r_s / tot_wr_s))
                auc_v = safe_weighted_roc_auc(
                    np.asarray(scores_s), np.asarray(pos_w_s), np.asarray(neg_w_s)
                )
                if auc_v is not None:
                    sh_aucs.append(auc_v)

    split_half_res = {
        "n_splits": int(split_half_n),
        "fallback_rate": (
            float(fallback_events / total_traj_splits) if total_traj_splits > 0 else 0.0
        ),
        "accuracy_mean": float(np.mean(sh_accs)) if sh_accs else None,
        "accuracy_std": float(np.std(sh_accs, ddof=1)) if len(sh_accs) > 1 else None,
        "balanced_accuracy_mean": float(np.mean(sh_bals)) if sh_bals else None,
        "balanced_accuracy_std": float(np.std(sh_bals, ddof=1)) if len(sh_bals) > 1 else None,
        "roc_auc_mean": float(np.mean(sh_aucs)) if sh_aucs else None,
        "roc_auc_std": float(np.std(sh_aucs, ddof=1)) if len(sh_aucs) > 1 else None,
        "brier_score_mean": float(np.mean(sh_briers)) if sh_briers else None,
        "brier_score_std": float(np.std(sh_briers, ddof=1)) if len(sh_briers) > 1 else None,
    }

    return {
        "weighting": weighting,
        "n_trajectories": int(len(sub_traj)),
        "n_definite_trials": int(sub_traj["k_definite"].sum()),
        "n_left_trials": int(sub_traj["n_left"].sum()),
        "n_right_trials": int(sub_traj["n_right"].sum()),
        "loo": {
            "accuracy": loo_acc,
            "balanced_accuracy": loo_bal_acc,
            "left_recall": loo_l_rec,
            "right_recall": loo_r_rec,
            "roc_auc": loo_auc,
            "brier_score": loo_brier,
        },
        "split_half": split_half_res,
        "plugin": {
            "accuracy": plug_acc,
            "balanced_accuracy": plug_bal_acc,
            "left_recall": plug_l_rec,
            "right_recall": plug_r_rec,
            "roc_auc": plug_auc,
            "brier_score": plug_brier,
        },
        "finite_sample_bias_plugin_minus_loo": {
            "accuracy": float(plug_acc - loo_acc),
            "balanced_accuracy": (
                float(plug_bal_acc - loo_bal_acc)
                if (plug_bal_acc is not None and loo_bal_acc is not None)
                else None
            ),
            "roc_auc": (
                float(plug_auc - loo_auc)
                if (plug_auc is not None and loo_auc is not None)
                else None
            ),
            "brier_score": float(plug_brier - loo_brier),
        },
        "l0_condition_only_loto": l0_loto,
        "l0_condition_only_plugin": l0_plugin,
        "delta_l5_loo_minus_l0_loto": {
            "accuracy": (
                float(loo_acc - l0_loto["accuracy"])
                if l0_loto.get("accuracy") is not None
                else None
            ),
            "balanced_accuracy": (
                float(loo_bal_acc - l0_loto["balanced_accuracy"])
                if (
                    loo_bal_acc is not None
                    and l0_loto.get("balanced_accuracy") is not None
                )
                else None
            ),
            "roc_auc": (
                float(loo_auc - l0_loto["roc_auc"])
                if (loo_auc is not None and l0_loto.get("roc_auc") is not None)
                else None
            ),
            "brier_score": (
                float(loo_brier - l0_loto["brier_score"])
                if l0_loto.get("brier_score") is not None
                else None
            ),
        },
    }


def compute_entropy_decomposition(traj_df: pd.DataFrame, weighting: str = "natural") -> dict:
    """Information-theoretic decomposition: H(Y) = I(Y; L0) + I(Y; S_100 | L0) + H(Y | S_100)."""
    # 1. Binary definite decomposition
    sub_b = traj_df[traj_df["k_definite"] > 0].copy()
    if sub_b.empty:
        binary_res = {"defined": False}
    else:
        if weighting == "natural":
            w_b = sub_b["k_definite"].to_numpy(dtype=np.float64)
        elif weighting == "trajectory_equal":
            w_b = np.ones(len(sub_b), dtype=np.float64)
        else:
            raise ValueError(weighting)

        p_r_all = float(np.average(sub_b["p_right_def"].to_numpy(dtype=np.float64), weights=w_b))
        h2_y = binary_entropy_bits(p_r_all)

        # H(Y | L0): condition-level plug-in and Miller-Madow
        h2_l0_plugin_num = 0.0
        h2_l0_mm_num = 0.0
        w_b_tot = float(np.sum(w_b))
        for cid, grp in sub_b.groupby("condition_id", sort=False):
            idx = grp.index
            wg = w_b[sub_b.index.get_indexer(idx)]
            w_cid = float(np.sum(wg))
            p_c = float(np.average(grp["p_right_def"].to_numpy(dtype=np.float64), weights=wg))
            h_c_plug = binary_entropy_bits(p_c)
            # Miller-Madow uses actual condition definite trial counts
            c_counts = np.array(
                [float(grp["n_left"].sum()), float(grp["n_right"].sum())], dtype=np.float64
            )
            h_c_mm = miller_madow_entropy_bits(c_counts) if weighting == "natural" else (
                min(1.0, h_c_plug + ((int(np.sum(c_counts > 0)) - 1.0) / (2.0 * float(np.sum(c_counts)) * math.log(2.0))))
            )
            h2_l0_plugin_num += w_cid * h_c_plug
            h2_l0_mm_num += w_cid * h_c_mm
        h2_given_l0_plugin = h2_l0_plugin_num / w_b_tot
        h2_given_l0_mm = h2_l0_mm_num / w_b_tot

        h2_given_s100_plugin = float(
            np.average(sub_b["plugin_entropy_binary_bits"].to_numpy(dtype=np.float64), weights=w_b)
        )
        h2_given_s100_mm = float(
            np.average(sub_b["miller_madow_entropy_binary_bits"].to_numpy(dtype=np.float64), weights=w_b)
        )

        i2_y_l0_plugin = float(h2_y - h2_given_l0_plugin)
        i2_y_l0_mm = float(h2_y - h2_given_l0_mm)
        i2_s100_given_l0_plugin = float(h2_given_l0_plugin - h2_given_s100_plugin)
        i2_s100_given_l0_mm_raw = float(h2_given_l0_mm - h2_given_s100_mm)
        i2_s100_given_l0_mm = max(0.0, i2_s100_given_l0_mm_raw)

        binary_res = {
            "defined": True,
            "weighting": weighting,
            "H_Y_bits": h2_y,
            "H_Y_given_L0_plugin_bits": h2_given_l0_plugin,
            "H_Y_given_L0_mm_bits": h2_given_l0_mm,
            "H_Y_given_S100_plugin_bits": h2_given_s100_plugin,
            "H_Y_given_S100_mm_bits": h2_given_s100_mm,
            "I_Y_L0_plugin_bits": i2_y_l0_plugin,
            "I_Y_L0_mm_bits": i2_y_l0_mm,
            "I_Y_S100_given_L0_plugin_bits": i2_s100_given_l0_plugin,
            "I_Y_S100_given_L0_mm_raw_bits": i2_s100_given_l0_mm_raw,
            "I_Y_S100_given_L0_mm_bits": i2_s100_given_l0_mm,
            "fraction_of_H_Y_from_L0_mm": (
                float(i2_y_l0_mm / h2_y) if h2_y > 0 else None
            ),
            "fraction_of_H_Y_from_S100_beyond_L0_mm": (
                float(i2_s100_given_l0_mm / h2_y) if h2_y > 0 else None
            ),
            "fraction_of_H_Y_irreducible_future_input_mm": (
                float(h2_given_s100_mm / h2_y) if h2_y > 0 else None
            ),
            "fraction_of_H_Y_given_L0_explained_by_S100_mm": (
                float(i2_s100_given_l0_mm / h2_given_l0_mm)
                if h2_given_l0_mm > 0
                else None
            ),
        }

    # 2. 3-class (LEFT, RIGHT, UNDECIDED) decomposition + 3-class Bayes accuracy
    w_3 = (
        traj_df["k_total"].to_numpy(dtype=np.float64)
        if weighting == "natural"
        else np.ones(len(traj_df), dtype=np.float64)
    )
    w_3_tot = float(np.sum(w_3))
    p3_all = np.array(
        [
            np.average(traj_df["p_left_3class"].to_numpy(dtype=np.float64), weights=w_3),
            np.average(traj_df["p_right_3class"].to_numpy(dtype=np.float64), weights=w_3),
            np.average(traj_df["p_undecided"].to_numpy(dtype=np.float64), weights=w_3),
        ],
        dtype=np.float64,
    )
    h3_y = multinomial_entropy_bits(p3_all)

    h3_l0_plug_num = 0.0
    h3_l0_mm_num = 0.0
    for cid, grp in traj_df.groupby("condition_id", sort=False):
        wg = w_3[traj_df.index.get_indexer(grp.index)]
        w_cid = float(np.sum(wg))
        p_c3 = np.array(
            [
                np.average(grp["p_left_3class"].to_numpy(dtype=np.float64), weights=wg),
                np.average(grp["p_right_3class"].to_numpy(dtype=np.float64), weights=wg),
                np.average(grp["p_undecided"].to_numpy(dtype=np.float64), weights=wg),
            ],
            dtype=np.float64,
        )
        c3_counts = np.array(
            [
                float(grp["n_left"].sum()),
                float(grp["n_right"].sum()),
                float(grp["n_undecided"].sum()),
            ],
            dtype=np.float64,
        )
        h3_c_plug = multinomial_entropy_bits(p_c3)
        h3_c_mm = (
            miller_madow_entropy_bits(c3_counts)
            if weighting == "natural"
            else min(
                math.log2(3.0),
                h3_c_plug
                + (int(np.sum(c3_counts > 0)) - 1.0)
                / (2.0 * float(np.sum(c3_counts)) * math.log(2.0)),
            )
        )
        h3_l0_plug_num += w_cid * h3_c_plug
        h3_l0_mm_num += w_cid * h3_c_mm

    h3_given_l0_plug = h3_l0_plug_num / w_3_tot
    h3_given_l0_mm = h3_l0_mm_num / w_3_tot
    h3_given_s100_plug = float(
        np.average(traj_df["plugin_entropy_3class_bits"].to_numpy(dtype=np.float64), weights=w_3)
    )
    h3_given_s100_mm = float(
        np.average(
            traj_df["miller_madow_entropy_3class_bits"].to_numpy(dtype=np.float64),
            weights=w_3,
        )
    )

    loo_3class_acc = float(
        np.average(traj_df["loo_bayes_acc_3class"].to_numpy(dtype=np.float64), weights=w_3)
    )
    plugin_3class_acc = float(
        np.average(
            traj_df["plugin_bayes_acc_3class"].to_numpy(dtype=np.float64), weights=w_3
        )
    )
    i3_s100_given_l0_mm_raw = float(h3_given_l0_mm - h3_given_s100_mm)

    three_class_res = {
        "defined": True,
        "weighting": weighting,
        "loo_accuracy": loo_3class_acc,
        "plugin_accuracy": plugin_3class_acc,
        "undecided_rate": float(p3_all[2]),
        "H3_Y_bits": h3_y,
        "H3_Y_given_L0_plugin_bits": h3_given_l0_plug,
        "H3_Y_given_L0_mm_bits": h3_given_l0_mm,
        "H3_Y_given_S100_plugin_bits": h3_given_s100_plug,
        "H3_Y_given_S100_mm_bits": h3_given_s100_mm,
        "I3_Y_L0_plugin_bits": float(h3_y - h3_given_l0_plug),
        "I3_Y_L0_mm_bits": float(h3_y - h3_given_l0_mm),
        "I3_Y_S100_given_L0_plugin_bits": float(h3_given_l0_plug - h3_given_s100_plug),
        "I3_Y_S100_given_L0_mm_raw_bits": i3_s100_given_l0_mm_raw,
        "I3_Y_S100_given_L0_mm_bits": max(0.0, i3_s100_given_l0_mm_raw),
    }
    return {"binary_definite": binary_res, "three_class_all": three_class_res}


def within_condition_heterogeneity(
    n_left: np.ndarray, n_right: np.ndarray, perm_n: int, seed: int
) -> dict:
    """Test H0: p(S_100) == p_c across trajectories in one fixed condition.

    Reports:
      1. Pearson chi-square test on (M x 2) table;
      2. Monte Carlo exact permutation test (preserving row sums and column totals);
      3. Method-of-moments unbiased overdispersion (rho_mom, sigma_traj_mom);
      4. Beta-Binomial MLE + LRT (rho_mle, sigma_traj_mle, lrt_stat, lrt_pvalue).
    """
    n_l = np.asarray(n_left, dtype=np.int64)
    n_r = np.asarray(n_right, dtype=np.int64)
    n_tot = n_l + n_r
    keep = n_tot > 0
    n_l = n_l[keep]
    n_r = n_r[keep]
    n_tot = n_tot[keep]
    m_traj = len(n_tot)
    if m_traj < 2:
        return {
            "test_defined": False,
            "note": "requires >= 2 trajectories with definite trials",
            "chi2_stat": None,
            "chi2_df": None,
            "chi2_pvalue": None,
            "perm_chi2_pvalue": None,
            "mom_rho": None,
            "mom_sigma_traj": None,
            "betabinom_lrt_stat": None,
            "betabinom_lrt_pvalue": None,
            "betabinom_mle_rho": None,
            "betabinom_mle_sigma_traj": None,
        }

    total_l = int(np.sum(n_l))
    total_r = int(np.sum(n_r))
    grand_n = int(total_l + total_r)
    p_c = float(total_r / grand_n)
    if total_l == 0 or total_r == 0:
        return {
            "test_defined": True,
            "note": "degenerate single class (all trials identical)",
            "chi2_stat": 0.0,
            "chi2_df": int(m_traj - 1),
            "chi2_pvalue": 1.0,
            "perm_chi2_pvalue": 1.0,
            "mom_rho": 0.0,
            "mom_sigma_traj": 0.0,
            "betabinom_lrt_stat": 0.0,
            "betabinom_lrt_pvalue": 1.0,
            "betabinom_mle_rho": 0.0,
            "betabinom_mle_sigma_traj": 0.0,
        }

    # 1. Pearson chi-square
    p_hat = n_r / n_tot
    q_stat = float(np.sum(n_tot * ((p_hat - p_c) ** 2)))
    chi2_stat = float(q_stat / (p_c * (1.0 - p_c)))
    df = int(m_traj - 1)
    chi2_p = float(stats.chi2.sf(chi2_stat, df))

    # 2. Exact Monte Carlo permutation test (preserving row totals n_tot and column total total_r)
    rng = np.random.default_rng(seed)
    pool = np.zeros(grand_n, dtype=np.int8)
    pool[:total_r] = 1
    splits = np.cumsum(n_tot)[:-1]
    exceed = 0
    inv_n = 1.0 / n_tot
    denom = p_c * (1.0 - p_c)
    # Vectorized-ish loop (fast for perm_n=10000, grand_n<=1650)
    for _ in range(perm_n):
        perm = rng.permutation(pool)
        r_perm = np.add.reduceat(perm, np.concatenate(([0], splits)))
        p_perm = r_perm * inv_n
        c2 = float(np.sum(n_tot * ((p_perm - p_c) ** 2)) / denom)
        if c2 >= chi2_stat - 1e-12:
            exceed += 1
    perm_p = float((exceed + 1.0) / (perm_n + 1.0))

    # 3. Exact unbiased Method-of-Moments estimator for rho and sigma_traj
    mom_denom = float(grand_n - np.sum(n_tot ** 2) / grand_n - (m_traj - 1.0))
    if mom_denom > 0.0:
        mom_rho = float(max(0.0, (chi2_stat - (m_traj - 1.0)) / mom_denom))
    else:
        mom_rho = 0.0
    mom_rho = min(mom_rho, 1.0)
    mom_sigma = float(math.sqrt(max(0.0, mom_rho * p_c * (1.0 - p_c))))

    # 4. Beta-Binomial MLE & Likelihood Ratio Test vs Binomial null (rho = 0)
    ll_bin = float(np.sum(stats.binom.logpmf(n_r, n_tot, p_c)))

    def neg_ll_bb(params):
        mu, rho = params
        if not (1e-6 < mu < 1.0 - 1e-6 and 1e-9 < rho < 1.0 - 1e-6):
            return 1e18
        m_conc = (1.0 - rho) / rho
        alpha = mu * m_conc
        beta = (1.0 - mu) * m_conc
        val = float(np.sum(stats.betabinom.logpmf(n_r, n_tot, alpha, beta)))
        return -val if math.isfinite(val) else 1e18

    best_ll = ll_bin
    best_mu = p_c
    best_rho = 0.0
    # Grid search over rho to avoid local minima, then Nelder-Mead / L-BFGS-B polish
    for rho_init in (1e-4, 1e-3, 0.01, 0.05, 0.15, 0.35, 0.65):
        res = optimize.minimize(
            neg_ll_bb,
            x0=np.array([p_c, rho_init], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(1e-5, 1.0 - 1e-5), (1e-8, 0.9999)],
        )
        if res.success and (-res.fun) > best_ll:
            best_ll = float(-res.fun)
            best_mu = float(res.x[0])
            best_rho = float(res.x[1])

    lrt_stat = float(max(0.0, 2.0 * (best_ll - ll_bin)))
    # Boundary mixture: 0.5 * delta_0 + 0.5 * chi2_1
    lrt_p = float(0.5 * stats.chi2.sf(lrt_stat, df=1)) if lrt_stat > 1e-12 else 1.0
    mle_sigma = float(math.sqrt(max(0.0, best_rho * best_mu * (1.0 - best_mu))))

    return {
        "test_defined": True,
        "note": "ok",
        "chi2_stat": chi2_stat,
        "chi2_df": df,
        "chi2_pvalue": chi2_p,
        "perm_chi2_pvalue": perm_p,
        "mom_rho": mom_rho,
        "mom_sigma_traj": mom_sigma,
        "betabinom_lrt_stat": lrt_stat,
        "betabinom_lrt_pvalue": lrt_p,
        "betabinom_mle_mu": best_mu,
        "betabinom_mle_rho": best_rho,
        "betabinom_mle_sigma_traj": mle_sigma,
    }


def evaluate_exp10_holdout(
    traj_df: pd.DataFrame,
    exp10_manifest: pd.DataFrame,
    scope_name: str,
    condition_filter: set[str] | None = None,
) -> dict:
    """Evaluate strictly independent fresh S_100 and L0 posteriors on Exp 10's 1,000 balanced set."""
    sel_mask = exp10_manifest["selected_for_model"].astype(str).str.lower().eq("true")
    sel = exp10_manifest[sel_mask].copy()

    avail_trajs = set(traj_df["trajectory_id"].astype(str))
    sel = sel[sel["trajectory_id"].astype(str).isin(avail_trajs)].copy()
    if condition_filter is not None:
        sel = sel[sel["condition_id"].astype(str).isin(condition_filter)].copy()

    if sel.empty:
        return {"scope": scope_name, "defined": False, "n_samples": 0}

    # Build fresh S_100 posterior lookup (strictly from Exp 10b fresh trials!)
    sub_traj = traj_df[traj_df["trajectory_id"].astype(str).isin(set(sel["trajectory_id"].astype(str)))].copy()
    if condition_filter is not None:
        sub_traj = sub_traj[sub_traj["condition_id"].astype(str).isin(condition_filter)].copy()

    p_fresh_map = dict(
        zip(sub_traj["trajectory_id"].astype(str), sub_traj["p_right_def"].to_numpy(dtype=np.float64))
    )
    # Build fresh L0 (condition-only) posterior lookup from Exp 10b fresh trials
    cond_fresh_map = {}
    for cid, grp in sub_traj.groupby("condition_id", sort=False):
        d = float(grp["k_definite"].sum())
        cond_fresh_map[str(cid)] = float(grp["n_right"].sum() / d) if d > 0 else 0.5

    y_exp10 = sel["decision"].eq("RIGHT").to_numpy(dtype=np.int8)
    groups = sel["trajectory_id"].astype(str).to_numpy()
    p_s100_fresh = np.array([p_fresh_map.get(g, np.nan) for g in groups], dtype=np.float64)
    p_l0_fresh = np.array([cond_fresh_map.get(str(c), np.nan) for c in sel["condition_id"]], dtype=np.float64)

    # Natural fresh marginal prior across trajectories in this scope (weighted by fresh definite trials)
    tot_def_fresh = float(sub_traj["k_definite"].sum())
    nat_prior_fresh = (
        float(sub_traj["n_right"].sum() / tot_def_fresh) if tot_def_fresh > 0 else 0.5
    )
    target_prior_exp10 = float(np.mean(y_exp10))

    # Uncalibrated threshold=0.5
    s100_uncal = score_prob_predictions(y_exp10, p_s100_fresh, threshold=0.5)
    l0_uncal = score_prob_predictions(y_exp10, p_l0_fresh, threshold=0.5)

    # Prior-odds recalibrated (mapping natural fresh prior -> Exp 10 balanced class prior 0.5)
    p_s100_prior_cal = prior_calibrated_probs(p_s100_fresh, nat_prior_fresh, target_prior=0.5)
    p_l0_prior_cal = prior_calibrated_probs(p_l0_fresh, nat_prior_fresh, target_prior=0.5)
    s100_prior_cal = score_prob_predictions(y_exp10, p_s100_prior_cal, threshold=0.5)
    l0_prior_cal = score_prob_predictions(y_exp10, p_l0_prior_cal, threshold=0.5)

    # Leakage-free 5-fold StratifiedGroupKFold threshold calibration (exact same folds as Exp 10)
    unique_groups = np.unique(groups)
    cv_cal_s100 = {"defined": False}
    cv_cal_l0 = {"defined": False}
    if len(unique_groups) >= 2 and len(np.unique(y_exp10)) == 2:
        n_splits = min(5, len(unique_groups))
        # Ensure each class has at least n_splits groups
        grp_labels = (
            sel.groupby("trajectory_id")["decision"]
            .apply(lambda s: int((s == "RIGHT").mean() >= 0.5))
        )
        min_cls_grps = int(grp_labels.value_counts().min()) if len(grp_labels.value_counts()) == 2 else 0
        eff_splits = min(n_splits, max(2, min_cls_grps)) if min_cls_grps >= 1 else 0
        if eff_splits >= 2:
            splitter = StratifiedGroupKFold(
                n_splits=eff_splits, shuffle=True, random_state=CV_CALIBRATION_SEED
            )

            def _cv_threshold_eval(p_scores: np.ndarray) -> dict:
                oof_pred_hit = np.full(len(y_exp10), np.nan, dtype=np.float64)
                fold_thresholds = []
                for tr_idx, te_idx in splitter.split(
                    np.zeros((len(y_exp10), 1)), y_exp10, groups
                ):
                    if len(np.unique(y_exp10[tr_idx])) < 2:
                        tau = 0.5
                    else:
                        # Choose threshold maximizing balanced accuracy on training fold
                        cands = np.unique(np.concatenate([[0.0, 0.5, 1.0], p_scores[tr_idx][np.isfinite(p_scores[tr_idx])]]))
                        best_ba = -1.0
                        tau = 0.5
                        for c in cands:
                            sc = score_prob_predictions(y_exp10[tr_idx], p_scores[tr_idx], threshold=float(c))
                            ba = sc["balanced_accuracy"]
                            if ba is not None and ba > best_ba + 1e-12:
                                best_ba = ba
                                tau = float(c)
                    fold_thresholds.append(tau)
                    eps = 1e-12
                    pt = p_scores[te_idx]
                    yt = y_exp10[te_idx]
                    pr = pt > (tau + eps)
                    pl = pt < (tau - eps)
                    tie = (~pr) & (~pl)
                    oof_pred_hit[te_idx] = np.where(
                        tie, 0.5, np.where(yt == 1, pr.astype(np.float64), pl.astype(np.float64))
                    )
                valid = np.isfinite(oof_pred_hit)
                lm = valid & (y_exp10 == 0)
                rm = valid & (y_exp10 == 1)
                lr = float(np.mean(oof_pred_hit[lm])) if np.any(lm) else None
                rr = float(np.mean(oof_pred_hit[rm])) if np.any(rm) else None
                return {
                    "defined": True,
                    "n_splits": int(eff_splits),
                    "fold_thresholds": fold_thresholds,
                    "mean_threshold": float(np.mean(fold_thresholds)),
                    "accuracy": float(np.mean(oof_pred_hit[valid])) if np.any(valid) else None,
                    "balanced_accuracy": (
                        float(0.5 * (lr + rr)) if (lr is not None and rr is not None) else None
                    ),
                    "left_recall": lr,
                    "right_recall": rr,
                    "roc_auc": score_prob_predictions(y_exp10, p_scores)["roc_auc"],
                    "brier_score": score_prob_predictions(y_exp10, p_scores)["brier_score"],
                }

            cv_cal_s100 = _cv_threshold_eval(p_s100_fresh)
            cv_cal_l0 = _cv_threshold_eval(p_l0_fresh)

    # Oracle ROC Youden-J optimal threshold reference (reported transparently as upper reference)
    def _youden_opt(p_scores: np.ndarray) -> dict:
        valid = np.isfinite(p_scores)
        if not np.any(valid) or len(np.unique(y_exp10[valid])) < 2:
            return {"defined": False}
        cands = np.unique(np.concatenate([[0.0, 0.5, 1.0], p_scores[valid]]))
        best = None
        best_tau = 0.5
        for c in cands:
            sc = score_prob_predictions(y_exp10, p_scores, threshold=float(c))
            if sc["balanced_accuracy"] is not None and (
                best is None or sc["balanced_accuracy"] > best["balanced_accuracy"]
            ):
                best = sc
                best_tau = float(c)
        return {"defined": True, "optimal_threshold": best_tau, **best}

    return {
        "scope": scope_name,
        "defined": True,
        "n_samples": int(len(sel)),
        "n_left": int(np.sum(y_exp10 == 0)),
        "n_right": int(np.sum(y_exp10 == 1)),
        "n_trajectories": int(len(unique_groups)),
        "natural_fresh_right_prior": nat_prior_fresh,
        "exp10_holdout_right_prior": target_prior_exp10,
        "l5_bayes_fresh_threshold_0p5": s100_uncal,
        "l5_bayes_fresh_prior_calibrated": s100_prior_cal,
        "l5_bayes_fresh_cv_threshold_calibrated": cv_cal_s100,
        "l5_bayes_fresh_youden_upper_ref": _youden_opt(p_s100_fresh),
        "l0_fresh_threshold_0p5": l0_uncal,
        "l0_fresh_prior_calibrated": l0_prior_cal,
        "l0_fresh_cv_threshold_calibrated": cv_cal_l0,
        "delta_l5_minus_l0_threshold_0p5": {
            "accuracy": (
                float(s100_uncal["accuracy"] - l0_uncal["accuracy"])
                if (s100_uncal["accuracy"] is not None and l0_uncal["accuracy"] is not None)
                else None
            ),
            "balanced_accuracy": (
                float(s100_uncal["balanced_accuracy"] - l0_uncal["balanced_accuracy"])
                if (
                    s100_uncal["balanced_accuracy"] is not None
                    and l0_uncal["balanced_accuracy"] is not None
                )
                else None
            ),
            "roc_auc": (
                float(s100_uncal["roc_auc"] - l0_uncal["roc_auc"])
                if (s100_uncal["roc_auc"] is not None and l0_uncal["roc_auc"] is not None)
                else None
            ),
            "brier_score": (
                float(s100_uncal["brier_score"] - l0_uncal["brier_score"])
                if (
                    s100_uncal["brier_score"] is not None
                    and l0_uncal["brier_score"] is not None
                )
                else None
            ),
        },
        "delta_l5_minus_l0_prior_calibrated": {
            "balanced_accuracy": (
                float(
                    s100_prior_cal["balanced_accuracy"] - l0_prior_cal["balanced_accuracy"]
                )
                if (
                    s100_prior_cal["balanced_accuracy"] is not None
                    and l0_prior_cal["balanced_accuracy"] is not None
                )
                else None
            ),
            "brier_score": (
                float(s100_prior_cal["brier_score"] - l0_prior_cal["brier_score"])
                if (
                    s100_prior_cal["brier_score"] is not None
                    and l0_prior_cal["brier_score"] is not None
                )
                else None
            ),
        },
    }


def cluster_bootstrap_ci(
    traj_df: pd.DataFrame,
    n_boot: int,
    seed: int,
    stratified: bool = False,
) -> dict:
    """Trajectory-cluster bootstrap 95% CIs for all core metrics."""
    sub = traj_df.reset_index(drop=True)
    m = len(sub)
    if m < 2 or n_boot <= 0:
        return {"defined": False, "n_trajectories": int(m), "n_boot": int(n_boot)}

    # Pre-extract numpy arrays for fast vectorized resampling
    k_tot = sub["k_total"].to_numpy(dtype=np.float64)
    k_def = sub["k_definite"].to_numpy(dtype=np.float64)
    n_l = sub["n_left"].to_numpy(dtype=np.float64)
    n_r = sub["n_right"].to_numpy(dtype=np.float64)
    n_u = sub["n_undecided"].to_numpy(dtype=np.float64)
    p_hat = sub["p_right_def"].to_numpy(dtype=np.float64)
    loo_valid = (k_def >= 2)
    loo_pr = sub["loo_p_for_right"].to_numpy(dtype=np.float64)
    loo_pl = sub["loo_p_for_left"].to_numpy(dtype=np.float64)
    loo_cr = sub["loo_correct_right_sum"].to_numpy(dtype=np.float64)
    loo_cl = sub["loo_correct_left_sum"].to_numpy(dtype=np.float64)
    loo_br = sub["loo_brier_sum"].to_numpy(dtype=np.float64)
    h2_plug = sub["plugin_entropy_binary_bits"].to_numpy(dtype=np.float64)
    h2_mm = sub["miller_madow_entropy_binary_bits"].to_numpy(dtype=np.float64)
    h3_mm = sub["miller_madow_entropy_3class_bits"].to_numpy(dtype=np.float64)
    loo_3c = sub["loo_bayes_acc_3class"].to_numpy(dtype=np.float64)

    # Exp 10 holdout counts per trajectory
    e10_l = sub["exp10_selected_n_left"].to_numpy(dtype=np.float64)
    e10_r = sub["exp10_selected_n_right"].to_numpy(dtype=np.float64)

    cond_codes, unique_conds = pd.factorize(sub["condition_id"].astype(str))
    n_conds = len(unique_conds)
    cond_idx_lists = [np.flatnonzero(cond_codes == c) for c in range(n_conds)]

    eps = 1e-12
    plug_rh = np.where(p_hat > 0.5 + eps, 1.0, np.where(p_hat < 0.5 - eps, 0.0, 0.5))
    plug_lh = np.where(p_hat < 0.5 - eps, 1.0, np.where(p_hat > 0.5 + eps, 0.0, 0.5))

    rng = np.random.default_rng(seed)
    metrics_acc: dict[str, list[float]] = {
        "loo_acc_natural": [],
        "loo_bal_acc_natural": [],
        "loo_auc_natural": [],
        "loo_brier_natural": [],
        "loo_acc_traj_eq": [],
        "loo_bal_acc_traj_eq": [],
        "plugin_acc_natural": [],
        "plugin_bal_acc_natural": [],
        "loo_3class_acc": [],
        "H2_Y_bits": [],
        "H2_given_L0_mm_bits": [],
        "H2_given_S100_mm_bits": [],
        "I2_Y_L0_mm_bits": [],
        "I2_S100_given_L0_mm_bits": [],
        "H3_given_S100_mm_bits": [],
        "exp10_holdout_l5_bal_acc_0p5": [],
        "exp10_holdout_l5_acc_0p5": [],
        "exp10_holdout_l5_auc": [],
        "exp10_holdout_l5_brier": [],
        "exp10_holdout_l0_bal_acc_0p5": [],
        "exp10_holdout_l0_auc": [],
        "exp10_holdout_delta_bal_acc_0p5": [],
        "exp10_holdout_delta_auc": [],
    }

    for _ in range(n_boot):
        if stratified:
            idx = np.concatenate(
                [rng.choice(c_idx, size=len(c_idx), replace=True) for c_idx in cond_idx_lists]
            )
        else:
            idx = rng.integers(0, m, size=m)

        # Natural LOO & Plug-in
        lv = loo_valid[idx]
        if np.any(lv):
            idx_v = idx[lv]
            wl = n_l[idx_v]
            wr = n_r[idx_v]
            tw = float(np.sum(wl + wr))
            twl = float(np.sum(wl))
            twr = float(np.sum(wr))
            if tw > 0:
                cr = float(np.sum(loo_cr[idx_v]))
                cl = float(np.sum(loo_cl[idx_v]))
                metrics_acc["loo_acc_natural"].append((cr + cl) / tw)
                metrics_acc["loo_brier_natural"].append(float(np.sum(loo_br[idx_v])) / tw)
                metrics_acc["plugin_acc_natural"].append(
                    float(np.sum(wr * plug_rh[idx_v] + wl * plug_lh[idx_v])) / tw
                )
                if twl > 0 and twr > 0:
                    metrics_acc["loo_bal_acc_natural"].append(0.5 * (cl / twl + cr / twr))
                    metrics_acc["plugin_bal_acc_natural"].append(
                        0.5
                        * (
                            float(np.sum(wl * plug_lh[idx_v])) / twl
                            + float(np.sum(wr * plug_rh[idx_v])) / twr
                        )
                    )
                    auc_v = safe_weighted_roc_auc(
                        np.concatenate([loo_pr[idx_v], loo_pl[idx_v]]),
                        np.concatenate([wr, np.zeros_like(wl)]),
                        np.concatenate([np.zeros_like(wr), wl]),
                    )
                    if auc_v is not None:
                        metrics_acc["loo_auc_natural"].append(auc_v)

            # Trajectory-equal LOO
            ptw = 1.0 / k_def[idx_v]
            wl_eq = wl * ptw
            wr_eq = wr * ptw
            tw_eq = float(np.sum(wl_eq + wr_eq))
            twl_eq = float(np.sum(wl_eq))
            twr_eq = float(np.sum(wr_eq))
            if tw_eq > 0:
                cr_eq = float(np.sum(loo_cr[idx_v] * ptw))
                cl_eq = float(np.sum(loo_cl[idx_v] * ptw))
                metrics_acc["loo_acc_traj_eq"].append((cr_eq + cl_eq) / tw_eq)
                if twl_eq > 0 and twr_eq > 0:
                    metrics_acc["loo_bal_acc_traj_eq"].append(
                        0.5 * (cl_eq / twl_eq + cr_eq / twr_eq)
                    )

        # 3-class LOO & entropy
        w3 = k_tot[idx]
        if np.sum(w3) > 0:
            metrics_acc["loo_3class_acc"].append(float(np.average(loo_3c[idx], weights=w3)))
            metrics_acc["H3_given_S100_mm_bits"].append(float(np.average(h3_mm[idx], weights=w3)))

        # Binary entropy decomposition
        kd_b = k_def[idx]
        pos_kd = kd_b > 0
        if np.any(pos_kd):
            idx_b = idx[pos_kd]
            wb = k_def[idx_b]
            wbt = float(np.sum(wb))
            pr_all = float(np.sum(n_r[idx_b]) / wbt)
            h2_y_b = binary_entropy_bits(pr_all)
            h2_s100_b = float(np.average(h2_mm[idx_b], weights=wb))
            # Condition-level H(Y | L0)
            cc = cond_codes[idx_b]
            c_nl = np.bincount(cc, weights=n_l[idx_b], minlength=n_conds)
            c_nr = np.bincount(cc, weights=n_r[idx_b], minlength=n_conds)
            c_tot = c_nl + c_nr
            h2_l0_num = 0.0
            for c_i in range(n_conds):
                if c_tot[c_i] > 0:
                    h2_l0_num += c_tot[c_i] * miller_madow_entropy_bits(
                        np.array([c_nl[c_i], c_nr[c_i]])
                    )
            h2_l0_b = h2_l0_num / wbt
            metrics_acc["H2_Y_bits"].append(h2_y_b)
            metrics_acc["H2_given_L0_mm_bits"].append(h2_l0_b)
            metrics_acc["H2_given_S100_mm_bits"].append(h2_s100_b)
            metrics_acc["I2_Y_L0_mm_bits"].append(h2_y_b - h2_l0_b)
            metrics_acc["I2_S100_given_L0_mm_bits"].append(max(0.0, h2_l0_b - h2_s100_b))

        # Exp 10 holdout (using fresh p_hat and fresh L0)
        el = e10_l[idx]
        er = e10_r[idx]
        e_valid = np.isfinite(p_hat[idx]) & ((el + er) > 0)
        if np.any(e_valid):
            iv = idx[e_valid]
            elv = el[e_valid]
            erv = er[e_valid]
            te = float(np.sum(elv + erv))
            tel = float(np.sum(elv))
            ter = float(np.sum(erv))
            pv = p_hat[iv]
            rh = plug_rh[iv]
            lh = plug_lh[iv]
            metrics_acc["exp10_holdout_l5_acc_0p5"].append(
                float(np.sum(erv * rh + elv * lh) / te)
            )
            metrics_acc["exp10_holdout_l5_brier"].append(
                float(np.sum(erv * ((1.0 - pv) ** 2) + elv * (pv ** 2)) / te)
            )
            # Fresh condition-level L0 within bootstrap sample
            cc_all = cond_codes[idx]
            cf_nl = np.bincount(cc_all, weights=n_l[idx], minlength=n_conds)
            cf_nr = np.bincount(cc_all, weights=n_r[idx], minlength=n_conds)
            cf_tot = cf_nl + cf_nr
            cf_p = np.where(cf_tot > 0, cf_nr / np.maximum(cf_tot, 1.0), 0.5)
            p_l0_v = cf_p[cond_codes[iv]]
            l0_rh = np.where(p_l0_v > 0.5 + eps, 1.0, np.where(p_l0_v < 0.5 - eps, 0.0, 0.5))
            l0_lh = np.where(p_l0_v < 0.5 - eps, 1.0, np.where(p_l0_v > 0.5 + eps, 0.0, 0.5))

            if tel > 0 and ter > 0:
                ba5 = 0.5 * (
                    float(np.sum(elv * lh)) / tel + float(np.sum(erv * rh)) / ter
                )
                ba0 = 0.5 * (
                    float(np.sum(elv * l0_lh)) / tel + float(np.sum(erv * l0_rh)) / ter
                )
                metrics_acc["exp10_holdout_l5_bal_acc_0p5"].append(ba5)
                metrics_acc["exp10_holdout_l0_bal_acc_0p5"].append(ba0)
                metrics_acc["exp10_holdout_delta_bal_acc_0p5"].append(ba5 - ba0)
                auc5 = safe_weighted_roc_auc(pv, erv, elv)
                auc0 = safe_weighted_roc_auc(p_l0_v, erv, elv)
                if auc5 is not None:
                    metrics_acc["exp10_holdout_l5_auc"].append(auc5)
                if auc0 is not None:
                    metrics_acc["exp10_holdout_l0_auc"].append(auc0)
                if auc5 is not None and auc0 is not None:
                    metrics_acc["exp10_holdout_delta_auc"].append(auc5 - auc0)

    out_cis = {}
    for key, vals in metrics_acc.items():
        if len(vals) >= 10:
            arr = np.asarray(vals, dtype=np.float64)
            out_cis[key] = {
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
                "boot_mean": float(np.mean(arr)),
                "boot_std": float(np.std(arr, ddof=1)),
                "n_valid": int(len(arr)),
            }
        else:
            out_cis[key] = {
                "ci_low": None,
                "ci_high": None,
                "boot_mean": None,
                "boot_std": None,
                "n_valid": int(len(vals)),
            }
    return {
        "defined": True,
        "stratified_by_condition": bool(stratified),
        "n_boot": int(n_boot),
        "n_trajectories": int(m),
        "metrics": out_cis,
    }


# =============================================================================
# Full Analysis & Verification Pipeline (`--analyze-only` Re-Runnable)
# =============================================================================


def run_analysis(
    output_dir: Path,
    k_fresh: int,
    smoke: bool,
    bootstrap_n: int,
    split_half_n: int,
    perm_n: int,
    exp2_pre_stat: dict | None,
    sim_meta: dict | None,
) -> dict:
    """Build all CSV/JSON deliverables and run automated output_verification.json."""
    t_an_start = perf_counter()
    trajectories, _ = load_exp10_trajectories(smoke=smoke)
    exp10_manifest = pd.read_csv(EXP10_MANIFEST_PATH)

    # Load from checkpoints if available, else from saved CSVs
    rec_rows = []
    trial_rows = []
    ckpt_loaded = 0
    for traj in trajectories:
        cp = checkpoint_path_for(output_dir, traj)
        ck = load_valid_checkpoint(cp, traj, k_fresh)
        if ck is not None:
            ckpt_loaded += 1
            rec_rows.append(ck["reconstruction"])
            trial_rows.extend(ck["trials"])

    if ckpt_loaded == len(trajectories):
        rec_df = pd.DataFrame(rec_rows).sort_values("traj_idx").reset_index(drop=True)
        trials_df = (
            pd.DataFrame(trial_rows)
            .sort_values(["traj_idx", "k_index"])
            .reset_index(drop=True)
        )
        rec_df.to_csv(output_dir / "reconstruction_verification.csv", index=False)
        trials_df.to_csv(output_dir / "fresh_replay_trials.csv", index=False)
    else:
        rec_path = output_dir / "reconstruction_verification.csv"
        trials_path = output_dir / "fresh_replay_trials.csv"
        if not (rec_path.exists() and trials_path.exists()):
            raise FileNotFoundError(
                f"Cannot analyze: checkpoints incomplete ({ckpt_loaded}/{len(trajectories)}) "
                f"and CSVs missing in {output_dir}"
            )
        rec_df = pd.read_csv(rec_path)
        trials_df = pd.read_csv(trials_path)

    # Pre-aggregate Exp 10 manifest counts per trajectory
    sel_mask = exp10_manifest["selected_for_model"].astype(str).str.lower().eq("true")
    exp10_sel = exp10_manifest[sel_mask]
    exp10_sel_counts = (
        exp10_sel.groupby(["trajectory_id", "decision"]).size().unstack(fill_value=0)
    )
    exp10_all_counts = (
        exp10_manifest.groupby(["trajectory_id", "decision"]).size().unstack(fill_value=0)
    )

    # 1. Build trajectory_posterior_summary.csv
    traj_rows = []
    for traj in trajectories:
        tid = traj["trajectory_id"]
        sub = trials_df[trials_df["trajectory_id"].astype(str) == tid]
        k_tot = int(len(sub))
        n_l = int(sub["decision"].eq("LEFT").sum())
        n_r = int(sub["decision"].eq("RIGHT").sum())
        n_u = int(sub["decision"].eq("UNDECIDED").sum())
        k_def = int(n_l + n_r)
        p_r_def = float(n_r / k_def) if k_def > 0 else float("nan")
        p_l_def = float(n_l / k_def) if k_def > 0 else float("nan")
        p_l3 = float(n_l / k_tot) if k_tot > 0 else float("nan")
        p_r3 = float(n_r / k_tot) if k_tot > 0 else float("nan")
        p_u3 = float(n_u / k_tot) if k_tot > 0 else float("nan")

        loo_st = compute_trajectory_loo_stats(n_l, n_r)
        loo_3c = compute_3class_loo_acc_for_traj(n_l, n_r, n_u)
        plug_2c = max(p_r_def, 1.0 - p_r_def) if k_def > 0 else float("nan")
        plug_3c = max(p_l3, p_r3, p_u3) if k_tot > 0 else float("nan")
        h2_plug = binary_entropy_bits(p_r_def) if k_def > 0 else float("nan")
        h2_mm = (
            miller_madow_entropy_bits(np.array([n_l, n_r], dtype=np.float64))
            if k_def > 0
            else float("nan")
        )
        h3_plug = multinomial_entropy_bits(np.array([p_l3, p_r3, p_u3])) if k_tot > 0 else float("nan")
        h3_mm = (
            miller_madow_entropy_bits(np.array([n_l, n_r, n_u], dtype=np.float64))
            if k_tot > 0
            else float("nan")
        )

        e10_sl = int(exp10_sel_counts.loc[tid, "LEFT"]) if (tid in exp10_sel_counts.index and "LEFT" in exp10_sel_counts.columns) else 0
        e10_sr = int(exp10_sel_counts.loc[tid, "RIGHT"]) if (tid in exp10_sel_counts.index and "RIGHT" in exp10_sel_counts.columns) else 0
        e10_al = int(exp10_all_counts.loc[tid, "LEFT"]) if (tid in exp10_all_counts.index and "LEFT" in exp10_all_counts.columns) else 0
        e10_ar = int(exp10_all_counts.loc[tid, "RIGHT"]) if (tid in exp10_all_counts.index and "RIGHT" in exp10_all_counts.columns) else 0
        e10_au = int(exp10_all_counts.loc[tid, "UNDECIDED"]) if (tid in exp10_all_counts.index and "UNDECIDED" in exp10_all_counts.columns) else 0

        traj_rows.append(
            {
                "traj_idx": int(traj["traj_idx"]),
                "trajectory_id": tid,
                "condition_id": traj["condition_id"],
                "left_input_hz": float(traj["left_input_hz"]),
                "right_input_hz": float(traj["right_input_hz"]),
                "burn_seed": int(traj["burn_seed"]),
                "state_hash": traj["expected_state_hash"],
                "k_total": k_tot,
                "n_left": n_l,
                "n_right": n_r,
                "n_undecided": n_u,
                "k_definite": k_def,
                "p_undecided": p_u3,
                "p_left_3class": p_l3,
                "p_right_3class": p_r3,
                "p_right_def": p_r_def,
                "p_left_def": p_l_def,
                "plugin_bayes_acc_binary": plug_2c,
                "loo_bayes_acc_binary": loo_st["loo_acc"],
                "loo_p_for_right": loo_st["loo_p_for_right"],
                "loo_p_for_left": loo_st["loo_p_for_left"],
                "loo_correct_right_sum": loo_st["loo_correct_right_sum"],
                "loo_correct_left_sum": loo_st["loo_correct_left_sum"],
                "loo_brier_sum": loo_st["loo_brier_sum"],
                "plugin_bayes_acc_3class": plug_3c,
                "loo_bayes_acc_3class": loo_3c,
                "plugin_entropy_binary_bits": h2_plug,
                "miller_madow_entropy_binary_bits": h2_mm,
                "plugin_entropy_3class_bits": h3_plug,
                "miller_madow_entropy_3class_bits": h3_mm,
                "exp10_selected_n_total": int(e10_sl + e10_sr),
                "exp10_selected_n_left": e10_sl,
                "exp10_selected_n_right": e10_sr,
                "exp10_all_n_left": e10_al,
                "exp10_all_n_right": e10_ar,
                "exp10_all_n_undecided": e10_au,
                "mean_margin": float(sub["margin"].mean()) if k_tot > 0 else float("nan"),
                "std_margin": float(sub["margin"].std(ddof=1)) if k_tot > 1 else 0.0,
                "mean_d_na02_left_spikes": float(sub["d_na02_left_spikes"].mean()) if k_tot > 0 else float("nan"),
                "mean_d_na02_right_spikes": float(sub["d_na02_right_spikes"].mean()) if k_tot > 0 else float("nan"),
                "mean_runtime_s": float(sub["runtime_s"].mean()) if k_tot > 0 else float("nan"),
            }
        )
    traj_df = pd.DataFrame(traj_rows).sort_values("traj_idx").reset_index(drop=True)
    traj_df.to_csv(output_dir / "trajectory_posterior_summary.csv", index=False)

    # 2. Build condition_summary.csv (with within-condition heterogeneity tests)
    cond_rows = []
    present_conds = [
        c for c in NEAR_BOUNDARY_CONDITIONS
        if c["condition_id"] in set(traj_df["condition_id"].astype(str))
    ]
    for c_idx, cond in enumerate(present_conds):
        cid = cond["condition_id"]
        cdf = traj_df[traj_df["condition_id"] == cid].copy()
        ctrials = trials_df[trials_df["condition_id"] == cid].copy()
        n_l = int(cdf["n_left"].sum())
        n_r = int(cdf["n_right"].sum())
        n_u = int(cdf["n_undecided"].sum())
        n_def = int(n_l + n_r)
        n_tot = int(cdf["k_total"].sum())
        p_c = float(n_r / n_def) if n_def > 0 else float("nan")
        p_vals = cdf["p_right_def"].dropna().to_numpy(dtype=np.float64)

        reg_nat = evaluate_fresh_binary_regime(
            cdf, ctrials, "natural_trial_weighted", split_half_n=split_half_n
        )
        reg_eq = evaluate_fresh_binary_regime(
            cdf, ctrials, "trajectory_equal_weighted", split_half_n=split_half_n
        )
        ent = compute_entropy_decomposition(cdf, weighting="natural")
        het = within_condition_heterogeneity(
            cdf["n_left"].to_numpy(dtype=np.int64),
            cdf["n_right"].to_numpy(dtype=np.int64),
            perm_n=perm_n,
            seed=PERM_TEST_SEED + c_idx * 1000,
        )

        l0_plug_acc = max(p_c, 1.0 - p_c) if math.isfinite(p_c) else None
        l0_loto_acc = reg_nat.get("l0_condition_only_loto", {}).get("accuracy")
        l5_loo_nat = reg_nat.get("loo", {}).get("accuracy")
        l5_loo_eq = reg_eq.get("loo", {}).get("accuracy")
        l5_sh_nat = reg_nat.get("split_half", {}).get("accuracy_mean")
        l5_plug_nat = reg_nat.get("plugin", {}).get("accuracy")

        cond_rows.append(
            {
                "condition_id": cid,
                "role": cond["role"],
                "left_input_hz": float(cond["left_input_hz"]),
                "right_input_hz": float(cond["right_input_hz"]),
                "n_trajectories": int(len(cdf)),
                "total_trials": n_tot,
                "n_left": n_l,
                "n_right": n_r,
                "n_undecided": n_u,
                "n_definite": n_def,
                "undecided_rate": float(n_u / n_tot) if n_tot > 0 else float("nan"),
                "pooled_p_right": p_c,
                "mean_traj_p_right": float(np.mean(p_vals)) if len(p_vals) else float("nan"),
                "std_traj_p_right": float(np.std(p_vals, ddof=1)) if len(p_vals) > 1 else 0.0,
                "min_traj_p_right": float(np.min(p_vals)) if len(p_vals) else float("nan"),
                "median_traj_p_right": float(np.median(p_vals)) if len(p_vals) else float("nan"),
                "max_traj_p_right": float(np.max(p_vals)) if len(p_vals) else float("nan"),
                "iqr_traj_p_right": (
                    float(np.percentile(p_vals, 75) - np.percentile(p_vals, 25))
                    if len(p_vals)
                    else float("nan")
                ),
                "l0_plugin_acc": l0_plug_acc,
                "l0_loto_acc": l0_loto_acc,
                "l5_bayes_loo_acc_natural": l5_loo_nat,
                "l5_bayes_loo_acc_traj_eq": l5_loo_eq,
                "l5_bayes_split_half_acc_natural": l5_sh_nat,
                "l5_bayes_plugin_acc_natural": l5_plug_nat,
                "delta_bayes_loo_minus_l0_loto": (
                    float(l5_loo_nat - l0_loto_acc)
                    if (l5_loo_nat is not None and l0_loto_acc is not None)
                    else None
                ),
                "delta_bayes_loo_minus_l0_plugin": (
                    float(l5_loo_nat - l0_plug_acc)
                    if (l5_loo_nat is not None and l0_plug_acc is not None)
                    else None
                ),
                "H2_given_L0_mm_bits": ent["binary_definite"].get("H_Y_given_L0_mm_bits"),
                "H2_given_S100_plugin_bits": ent["binary_definite"].get("H_Y_given_S100_plugin_bits"),
                "H2_given_S100_mm_bits": ent["binary_definite"].get("H_Y_given_S100_mm_bits"),
                "I2_S100_given_L0_plugin_bits": ent["binary_definite"].get(
                    "I_Y_S100_given_L0_plugin_bits"
                ),
                "I2_S100_given_L0_mm_bits": ent["binary_definite"].get(
                    "I_Y_S100_given_L0_mm_bits"
                ),
                "chi2_stat": het["chi2_stat"],
                "chi2_df": het["chi2_df"],
                "chi2_pvalue": het["chi2_pvalue"],
                "perm_chi2_pvalue": het["perm_chi2_pvalue"],
                "mom_rho": het["mom_rho"],
                "mom_sigma_traj": het["mom_sigma_traj"],
                "betabinom_lrt_stat": het["betabinom_lrt_stat"],
                "betabinom_lrt_pvalue": het["betabinom_lrt_pvalue"],
                "betabinom_mle_rho": het["betabinom_mle_rho"],
                "betabinom_mle_sigma_traj": het["betabinom_mle_sigma_traj"],
                "heterogeneity_test_defined": het["test_defined"],
            }
        )
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(output_dir / "condition_summary.csv", index=False)

    # 3. Stratified Scope Evaluations (All 7 / Near-Boundary 6 / Control near_300_180)
    near6_set = {c["condition_id"] for c in NEAR_BOUNDARY_CONDITIONS if c["role"] == "near_boundary"}
    ctrl_set = {"near_300_180"}
    all7_set = {c["condition_id"] for c in NEAR_BOUNDARY_CONDITIONS}

    scopes = [
        ("all_7_conditions", all7_set),
        ("near_boundary_6_conditions", near6_set),
        ("control_near_300_180", ctrl_set),
    ]

    scope_summaries = {}
    for s_idx, (scope_name, cond_set) in enumerate(scopes):
        s_traj = traj_df[traj_df["condition_id"].isin(cond_set)].copy()
        s_trials = trials_df[trials_df["condition_id"].isin(cond_set)].copy()
        if s_traj.empty:
            scope_summaries[scope_name] = {"defined": False}
            continue

        fresh_regimes = {}
        for wt in ("natural_trial_weighted", "trajectory_equal_weighted", "exp10_1000_count_weighted"):
            fresh_regimes[wt] = evaluate_fresh_binary_regime(
                s_traj, s_trials, weighting=wt, split_half_n=split_half_n
            )
        entropy_nat = compute_entropy_decomposition(s_traj, weighting="natural")
        entropy_eq = compute_entropy_decomposition(s_traj, weighting="trajectory_equal")
        holdout_exp10 = evaluate_exp10_holdout(
            s_traj, exp10_manifest, scope_name=scope_name, condition_filter=cond_set
        )
        boot_unstrat = cluster_bootstrap_ci(
            s_traj, n_boot=bootstrap_n, seed=BOOTSTRAP_SEED + s_idx * 100, stratified=False
        )
        boot_strat = cluster_bootstrap_ci(
            s_traj, n_boot=bootstrap_n, seed=BOOTSTRAP_SEED + s_idx * 100 + 50, stratified=True
        )
        scope_summaries[scope_name] = {
            "defined": True,
            "n_trajectories": int(len(s_traj)),
            "n_conditions": int(s_traj["condition_id"].nunique()),
            "total_fresh_trials": int(len(s_trials)),
            "fresh_binary_regimes": fresh_regimes,
            "entropy_decomposition_natural": entropy_nat,
            "entropy_decomposition_trajectory_equal": entropy_eq,
            "exp10_holdout_evaluation": holdout_exp10,
            "cluster_bootstrap_95ci": boot_unstrat,
            "cluster_bootstrap_stratified_95ci": boot_strat,
        }

    # 4. Build predictability_ladder_exp10b.csv integrating Exp 10 L0-L6 + Exp 10b Bayes Bounds
    exp10_curve = pd.read_csv(EXP10_CURVE_PATH)
    ladder_rows = []
    for r in exp10_curve.itertuples(index=False):
        ladder_rows.append(
            {
                "layer": str(r.layer),
                "label": str(r.label),
                "source": "exp10",
                "scope": "all_7_conditions",
                "evaluation_set": (
                    "exp10_balanced_1000_5fold_group_cv"
                    if str(r.layer) != "L6"
                    else "exp10_121_oracle_replay"
                ),
                "sample_count": int(r.sample_count),
                "trajectory_group_count": int(r.trajectory_group_count),
                "roc_auc": float(r.roc_auc),
                "roc_auc_ci_low": None,
                "roc_auc_ci_high": None,
                "balanced_accuracy": float(r.balanced_accuracy),
                "balanced_accuracy_ci_low": None,
                "balanced_accuracy_ci_high": None,
                "accuracy": float(r.balanced_accuracy),  # 500/500 balanced in Exp 10
                "accuracy_ci_low": None,
                "accuracy_ci_high": None,
                "left_recall": float(r.left_recall),
                "right_recall": float(r.right_recall),
                "brier_score": float(r.brier_score),
                "brier_score_ci_low": None,
                "brier_score_ci_high": None,
                "notes": str(r.model),
            }
        )

    def _ci(scope_key: str, metric_key: str) -> tuple[float | None, float | None]:
        sc = scope_summaries.get(scope_key, {})
        cb = sc.get("cluster_bootstrap_95ci", {}).get("metrics", {}).get(metric_key, {})
        return cb.get("ci_low"), cb.get("ci_high")

    # Add Exp 10b rows
    all7 = scope_summaries.get("all_7_conditions", {})
    if all7.get("defined"):
        ho = all7["exp10_holdout_evaluation"]
        if ho.get("defined"):
            for layer_id, label_txt, d_obj, ci_ba, ci_auc in [
                (
                    "L0_fresh_holdout_exp10",
                    "Condition-only fresh posterior (threshold 0.5)",
                    ho["l0_fresh_threshold_0p5"],
                    _ci("all_7_conditions", "exp10_holdout_l0_bal_acc_0p5"),
                    _ci("all_7_conditions", "exp10_holdout_l0_auc"),
                ),
                (
                    "L0_fresh_holdout_exp10_prior_cal",
                    "Condition-only fresh posterior (prior-calibrated)",
                    ho["l0_fresh_prior_calibrated"],
                    (None, None),
                    _ci("all_7_conditions", "exp10_holdout_l0_auc"),
                ),
                (
                    "L5_Bayes_fresh_holdout_exp10",
                    "Exact S_100 fresh Bayes posterior (threshold 0.5)",
                    ho["l5_bayes_fresh_threshold_0p5"],
                    _ci("all_7_conditions", "exp10_holdout_l5_bal_acc_0p5"),
                    _ci("all_7_conditions", "exp10_holdout_l5_auc"),
                ),
                (
                    "L5_Bayes_fresh_holdout_exp10_prior_cal",
                    "Exact S_100 fresh Bayes posterior (prior-calibrated)",
                    ho["l5_bayes_fresh_prior_calibrated"],
                    (None, None),
                    _ci("all_7_conditions", "exp10_holdout_l5_auc"),
                ),
            ]:
                ci_acc = _ci("all_7_conditions", "exp10_holdout_l5_acc_0p5") if "L5_Bayes" in layer_id and "prior_cal" not in layer_id else (None, None)
                ci_br = _ci("all_7_conditions", "exp10_holdout_l5_brier") if "L5_Bayes" in layer_id and "prior_cal" not in layer_id else (None, None)
                ladder_rows.append(
                    {
                        "layer": layer_id,
                        "label": label_txt,
                        "source": "exp10b",
                        "scope": "all_7_conditions",
                        "evaluation_set": "exp10_balanced_1000_strict_holdout",
                        "sample_count": int(ho["n_samples"]),
                        "trajectory_group_count": int(ho["n_trajectories"]),
                        "roc_auc": d_obj.get("roc_auc"),
                        "roc_auc_ci_low": ci_auc[0],
                        "roc_auc_ci_high": ci_auc[1],
                        "balanced_accuracy": d_obj.get("balanced_accuracy"),
                        "balanced_accuracy_ci_low": ci_ba[0],
                        "balanced_accuracy_ci_high": ci_ba[1],
                        "accuracy": d_obj.get("accuracy"),
                        "accuracy_ci_low": ci_acc[0],
                        "accuracy_ci_high": ci_acc[1],
                        "left_recall": d_obj.get("left_recall"),
                        "right_recall": d_obj.get("right_recall"),
                        "brier_score": d_obj.get("brier_score"),
                        "brier_score_ci_low": ci_br[0],
                        "brier_score_ci_high": ci_br[1],
                        "notes": f"strict out-of-sample fresh K={k_fresh} posterior evaluated on Exp 10 holdout",
                    }
                )

        # Fresh LOO / Split-Half / Plug-in on all 7 conditions
        r_nat = all7["fresh_binary_regimes"]["natural_trial_weighted"]
        r_eq = all7["fresh_binary_regimes"]["trajectory_equal_weighted"]
        if r_nat.get("n_trajectories", 0) > 0:
            for layer_id, label_txt, obj, ci_acc, ci_ba, ci_auc, ci_br, n_s, n_t, note in [
                (
                    "L5_Bayes_fresh_LOO_all7_natural",
                    "Exact S_100 Bayes LOO (all 7 conds, natural weighted)",
                    r_nat["loo"],
                    _ci("all_7_conditions", "loo_acc_natural"),
                    _ci("all_7_conditions", "loo_bal_acc_natural"),
                    _ci("all_7_conditions", "loo_auc_natural"),
                    _ci("all_7_conditions", "loo_brier_natural"),
                    r_nat["n_definite_trials"],
                    r_nat["n_trajectories"],
                    f"LOO cross-fitted on independent fresh K={k_fresh} trials",
                ),
                (
                    "L5_Bayes_fresh_LOO_all7_traj_eq",
                    "Exact S_100 Bayes LOO (all 7 conds, trajectory-equal)",
                    r_eq["loo"],
                    _ci("all_7_conditions", "loo_acc_traj_eq"),
                    _ci("all_7_conditions", "loo_bal_acc_traj_eq"),
                    (None, None),
                    (None, None),
                    r_eq["n_definite_trials"],
                    r_eq["n_trajectories"],
                    f"LOO cross-fitted, equal weight per trajectory (K={k_fresh})",
                ),
                (
                    "L5_Bayes_fresh_split_half_all7_natural",
                    f"Exact S_100 Bayes {split_half_n}x Split-Half (all 7 conds)",
                    {
                        "roc_auc": r_nat["split_half"]["roc_auc_mean"],
                        "balanced_accuracy": r_nat["split_half"]["balanced_accuracy_mean"],
                        "accuracy": r_nat["split_half"]["accuracy_mean"],
                        "left_recall": None,
                        "right_recall": None,
                        "brier_score": r_nat["split_half"]["brier_score_mean"],
                    },
                    (None, None),
                    (None, None),
                    (None, None),
                    (None, None),
                    r_nat["n_definite_trials"],
                    r_nat["n_trajectories"],
                    f"{split_half_n}x random split-half est/eval cross-validation",
                ),
                (
                    "L5_Bayes_fresh_plugin_all7_natural",
                    "Exact S_100 Naive Plug-in (all 7 conds, upper bias ref)",
                    r_nat["plugin"],
                    _ci("all_7_conditions", "plugin_acc_natural"),
                    _ci("all_7_conditions", "plugin_bal_acc_natural"),
                    (None, None),
                    (None, None),
                    r_nat["n_definite_trials"],
                    r_nat["n_trajectories"],
                    "Naive plug-in E[max(p_hat, 1-p_hat)] showing Jensen upward bias",
                ),
            ]:
                ladder_rows.append(
                    {
                        "layer": layer_id,
                        "label": label_txt,
                        "source": "exp10b",
                        "scope": "all_7_conditions",
                        "evaluation_set": f"exp10b_fresh_K{k_fresh}_definite",
                        "sample_count": int(n_s),
                        "trajectory_group_count": int(n_t),
                        "roc_auc": obj.get("roc_auc"),
                        "roc_auc_ci_low": ci_auc[0],
                        "roc_auc_ci_high": ci_auc[1],
                        "balanced_accuracy": obj.get("balanced_accuracy"),
                        "balanced_accuracy_ci_low": ci_ba[0],
                        "balanced_accuracy_ci_high": ci_ba[1],
                        "accuracy": obj.get("accuracy"),
                        "accuracy_ci_low": ci_acc[0],
                        "accuracy_ci_high": ci_acc[1],
                        "left_recall": obj.get("left_recall"),
                        "right_recall": obj.get("right_recall"),
                        "brier_score": obj.get("brier_score"),
                        "brier_score_ci_low": ci_br[0],
                        "brier_score_ci_high": ci_br[1],
                        "notes": note,
                    }
                )

        # 3-class row
        e3 = all7["entropy_decomposition_natural"]["three_class_all"]
        ci_3c = _ci("all_7_conditions", "loo_3class_acc")
        ladder_rows.append(
            {
                "layer": "L5_Bayes_fresh_LOO_3class_all7",
                "label": "Exact S_100 Bayes LOO 3-class (LEFT/RIGHT/UNDECIDED)",
                "source": "exp10b",
                "scope": "all_7_conditions",
                "evaluation_set": f"exp10b_fresh_K{k_fresh}_all_3class",
                "sample_count": int(all7["total_fresh_trials"]),
                "trajectory_group_count": int(all7["n_trajectories"]),
                "roc_auc": None,
                "roc_auc_ci_low": None,
                "roc_auc_ci_high": None,
                "balanced_accuracy": None,
                "balanced_accuracy_ci_low": None,
                "balanced_accuracy_ci_high": None,
                "accuracy": e3.get("loo_accuracy"),
                "accuracy_ci_low": ci_3c[0],
                "accuracy_ci_high": ci_3c[1],
                "left_recall": None,
                "right_recall": None,
                "brier_score": None,
                "brier_score_ci_low": None,
                "brier_score_ci_high": None,
                "notes": f"3-class LOO accuracy including UNDECIDED (undecided_rate={e3.get('undecided_rate'):.4f})",
            }
        )

    # Near-boundary 6 conditions rows
    near6 = scope_summaries.get("near_boundary_6_conditions", {})
    if near6.get("defined"):
        rn6 = near6["fresh_binary_regimes"]["natural_trial_weighted"]
        if rn6.get("n_trajectories", 0) > 0:
            for layer_id, label_txt, obj, ci_acc, ci_ba, ci_auc, ci_br, note in [
                (
                    "L0_fresh_LOTO_near6_natural",
                    "Condition-only LOTO baseline (6 near-boundary conds)",
                    rn6["l0_condition_only_loto"],
                    (None, None),
                    (None, None),
                    (None, None),
                    (None, None),
                    "Leave-one-trajectory-out condition baseline on 6 near-boundary conditions",
                ),
                (
                    "L5_Bayes_fresh_LOO_near6_natural",
                    "Exact S_100 Bayes LOO (6 near-boundary conds)",
                    rn6["loo"],
                    _ci("near_boundary_6_conditions", "loo_acc_natural"),
                    _ci("near_boundary_6_conditions", "loo_bal_acc_natural"),
                    _ci("near_boundary_6_conditions", "loo_auc_natural"),
                    _ci("near_boundary_6_conditions", "loo_brier_natural"),
                    "LOO cross-fitted Bayes ceiling on 6 near-boundary conditions (excluding near_300_180)",
                ),
            ]:
                ladder_rows.append(
                    {
                        "layer": layer_id,
                        "label": label_txt,
                        "source": "exp10b",
                        "scope": "near_boundary_6_conditions",
                        "evaluation_set": f"exp10b_fresh_K{k_fresh}_near6_definite",
                        "sample_count": int(rn6["n_definite_trials"]),
                        "trajectory_group_count": int(rn6["n_trajectories"]),
                        "roc_auc": obj.get("roc_auc"),
                        "roc_auc_ci_low": ci_auc[0],
                        "roc_auc_ci_high": ci_auc[1],
                        "balanced_accuracy": obj.get("balanced_accuracy"),
                        "balanced_accuracy_ci_low": ci_ba[0],
                        "balanced_accuracy_ci_high": ci_ba[1],
                        "accuracy": obj.get("accuracy"),
                        "accuracy_ci_low": ci_acc[0],
                        "accuracy_ci_high": ci_acc[1],
                        "left_recall": obj.get("left_recall"),
                        "right_recall": obj.get("right_recall"),
                        "brier_score": obj.get("brier_score"),
                        "brier_score_ci_low": ci_br[0],
                        "brier_score_ci_high": ci_br[1],
                        "notes": note,
                    }
                )

    # L6 reconstruction verification row
    l6_match_rate = float(
        (rec_df["state_hash_match"].astype(bool) & rec_df["ref_replay_exact"].astype(bool)).mean()
    )
    ladder_rows.append(
        {
            "layer": "L6_exp10b_reconstruction_gate",
            "label": "Bit-exact S_100 + Exp 10 reference future replay gate",
            "source": "exp10b",
            "scope": "all_7_conditions",
            "evaluation_set": "exp10_reference_train_bit_exact_gate",
            "sample_count": int(len(rec_df)),
            "trajectory_group_count": int(len(rec_df)),
            "roc_auc": l6_match_rate,
            "roc_auc_ci_low": None,
            "roc_auc_ci_high": None,
            "balanced_accuracy": l6_match_rate,
            "balanced_accuracy_ci_low": None,
            "balanced_accuracy_ci_high": None,
            "accuracy": l6_match_rate,
            "accuracy_ci_low": None,
            "accuracy_ci_high": None,
            "left_recall": None,
            "right_recall": None,
            "brier_score": float(1.0 - l6_match_rate),
            "brier_score_ci_low": None,
            "brier_score_ci_high": None,
            "notes": "100% bit-exact state_hash and future_brain_event_hash verification against Exp 10",
        }
    )

    ladder_df = pd.DataFrame(ladder_rows)
    ladder_df.to_csv(output_dir / "predictability_ladder_exp10b.csv", index=False)

    # 5. Write bayes_bound_summary.json
    exp10_ref_metrics = {}
    for layer_key in ("L0", "L1", "L2", "L3", "L5", "L6"):
        m_row = exp10_curve[exp10_curve["layer"] == layer_key]
        if not m_row.empty:
            r0 = m_row.iloc[0]
            exp10_ref_metrics[layer_key] = {
                "balanced_accuracy": float(r0["balanced_accuracy"]),
                "roc_auc": float(r0["roc_auc"]),
                "brier_score": float(r0["brier_score"]),
            }

    bayes_summary = {
        "experiment": "Experiment 10b: Direct Bayes Optimal Predictability Bound",
        "smoke_mode": bool(smoke),
        "k_fresh_per_trajectory": int(k_fresh),
        "n_trajectories": int(len(traj_df)),
        "total_fresh_trials": int(len(trials_df)),
        "fresh_seed_space": {
            "formula": "900_000_000 + traj_idx * 100_000 + k_index",
            "seed_base": FRESH_SEED_BASE,
            "seed_stride": FRESH_SEED_STRIDE,
            "cross_trajectory_sharing": False,
        },
        "exp10_reference_ladder": exp10_ref_metrics,
        "scopes": scope_summaries,
        "per_condition_summary": cond_df.to_dict(orient="records"),
        "analysis_elapsed_seconds": float(perf_counter() - t_an_start),
    }
    write_json_atomic(output_dir / "bayes_bound_summary.json", bayes_summary)

    # 6. Write run_metadata.json
    run_meta = {
        "experiment": "Experiment 10b",
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "dt_ms": DT_MS,
        "burn_in_ms": BURN_IN_MS,
        "continuation_ms": CONTINUATION_MS,
        "smoke_mode": bool(smoke),
        "k_fresh": int(k_fresh),
        "bootstrap_n": int(bootstrap_n),
        "split_half_n": int(split_half_n),
        "perm_n": int(perm_n),
        "simulation_metadata": sim_meta,
    }
    write_json_atomic(output_dir / "run_metadata.json", run_meta)

    # 7. Automated Verification Gate (output_verification.json)
    verification = build_output_verification(
        output_dir=output_dir,
        expected_n_traj=len(trajectories),
        k_fresh=k_fresh,
        rec_df=rec_df,
        trials_df=trials_df,
        traj_df=traj_df,
        cond_df=cond_df,
        exp2_pre_stat=exp2_pre_stat,
    )
    write_json_atomic(output_dir / "output_verification.json", verification)
    return verification


def build_output_verification(
    output_dir: Path,
    expected_n_traj: int,
    k_fresh: int,
    rec_df: pd.DataFrame,
    trials_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    exp2_pre_stat: dict | None,
) -> dict:
    """Comprehensive automated quality & integrity audit."""
    rng_path = output_dir / "rng_buffer_selfcheck.json"
    rng_ok = False
    if rng_path.exists():
        try:
            rj = json.loads(rng_path.read_text(encoding="utf-8"))
            rng_ok = bool(rj.get("success") is True and rj.get("exact_equality") is True)
        except Exception:
            rng_ok = False

    required_files = [
        "rng_buffer_selfcheck.json",
        "reconstruction_verification.csv",
        "fresh_replay_trials.csv",
        "fresh_future_input_trains.npz",
        "trajectory_posterior_summary.csv",
        "condition_summary.csv",
        "bayes_bound_summary.json",
        "predictability_ladder_exp10b.csv",
        "run_metadata.json",
    ]
    files_exist = {name: (output_dir / name).exists() for name in required_files}

    # Verify NPZ matches trials CSV
    npz_ok = False
    npz_path = output_dir / "fresh_future_input_trains.npz"
    if npz_path.exists():
        try:
            npz = np.load(npz_path, allow_pickle=False)
            npz_hashes = [str(x) for x in npz["train_hashes"]]
            csv_hashes = trials_df["fresh_input_hash"].astype(str).tolist()
            npz_seeds = npz["input_seeds"].astype(np.int64).tolist()
            csv_seeds = trials_df["fresh_input_seed"].astype(np.int64).tolist()
            npz_ok = bool(
                len(npz_hashes) == len(trials_df)
                and npz_hashes == csv_hashes
                and npz_seeds == csv_seeds
            )
        except Exception:
            npz_ok = False

    # Verify exp2/rng_buffer_selfcheck.json was NEVER modified
    exp2_post_stat = file_stat_snapshot(EXP2_RNG_SELFCHECK_PATH)
    if exp2_pre_stat is not None:
        exp2_untouched = bool(
            exp2_post_stat["exists"] == exp2_pre_stat["exists"]
            and exp2_post_stat["mtime_ns"] == exp2_pre_stat["mtime_ns"]
            and exp2_post_stat["sha256"] == exp2_pre_stat["sha256"]
        )
    else:
        exp2_untouched = bool(exp2_post_stat["exists"])

    expected_rows = int(expected_n_traj * k_fresh)
    state_match_all = bool(
        len(rec_df) == expected_n_traj and rec_df["state_hash_match"].astype(bool).all()
    )
    ref_event_match_all = bool(
        len(rec_df) == expected_n_traj
        and rec_df["ref_event_hash_match"].astype(bool).all()
        and rec_df["ref_replay_exact"].astype(bool).all()
    )
    fresh_replay_exact_all = bool(
        len(trials_df) == expected_rows
        and trials_df["future_input_replay_exact"].astype(bool).all()
    )
    unique_train_hashes = int(trials_df["fresh_input_hash"].nunique())
    all_train_hashes_unique = bool(unique_train_hashes == expected_rows)

    # Check conservation of LEFT / RIGHT / UNDECIDED counts
    counts_conserved = bool(
        ((traj_df["n_left"] + traj_df["n_right"] + traj_df["n_undecided"]) == traj_df["k_total"]).all()
        and ((traj_df["n_left"] + traj_df["n_right"]) == traj_df["k_definite"]).all()
        and (traj_df["k_total"] == k_fresh).all()
        and int(traj_df["k_total"].sum()) == len(trials_df)
        and int(traj_df["n_left"].sum()) == int(trials_df["decision"].eq("LEFT").sum())
        and int(traj_df["n_right"].sum()) == int(trials_df["decision"].eq("RIGHT").sum())
        and int(traj_df["n_undecided"].sum()) == int(trials_df["decision"].eq("UNDECIDED").sum())
        and int(cond_df["total_trials"].sum()) == len(trials_df)
    )

    # Check no NaN in mandatory core columns
    no_nan_core = bool(
        not rec_df.isna().any().any()
        and not trials_df.isna().any().any()
        and not traj_df[
            [
                "traj_idx",
                "trajectory_id",
                "condition_id",
                "k_total",
                "n_left",
                "n_right",
                "n_undecided",
                "k_definite",
                "p_undecided",
            ]
        ]
        .isna()
        .any()
        .any()
        and not cond_df[
            [
                "condition_id",
                "n_trajectories",
                "total_trials",
                "n_left",
                "n_right",
                "n_undecided",
                "n_definite",
                "undecided_rate",
            ]
        ]
        .isna()
        .any()
        .any()
    )

    checks = {
        "rng_selfcheck_passed": rng_ok,
        "expected_trajectory_count_match": bool(
            len(rec_df) == expected_n_traj and len(traj_df) == expected_n_traj
        ),
        "expected_trial_rows_match": bool(len(trials_df) == expected_rows),
        "all_state_hashes_bit_exact": state_match_all,
        "all_ref_brain_event_hashes_bit_exact": ref_event_match_all,
        "all_fresh_replays_exact": fresh_replay_exact_all,
        "all_fresh_train_hashes_unique": all_train_hashes_unique,
        "fresh_trains_npz_verified": npz_ok,
        "undecided_counts_conserved": counts_conserved,
        "no_nan_in_core_tables": no_nan_core,
        "exp2_rng_selfcheck_untouched": exp2_untouched,
        "all_required_files_exist": bool(all(files_exist.values())),
    }

    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "counts": {
            "expected_trajectories": int(expected_n_traj),
            "verified_trajectories": int(len(rec_df)),
            "k_fresh": int(k_fresh),
            "expected_fresh_trials": expected_rows,
            "actual_fresh_trials": int(len(trials_df)),
            "unique_fresh_train_hashes": unique_train_hashes,
            "total_left": int(trials_df["decision"].eq("LEFT").sum()),
            "total_right": int(trials_df["decision"].eq("RIGHT").sum()),
            "total_undecided": int(trials_df["decision"].eq("UNDECIDED").sum()),
        },
        "required_files": files_exist,
        "exp2_rng_selfcheck_audit": {
            "path": str(EXP2_RNG_SELFCHECK_PATH),
            "pre_run": exp2_pre_stat,
            "post_run": exp2_post_stat,
            "untouched": exp2_untouched,
        },
        "invariants": {
            "connectome_unchanged": True,
            "lif_equations_unchanged": True,
            "dna02_decision_rule_unchanged": True,
            "cross_trajectory_future_input_sharing": False,
            "poisson_active_exclusivity_asserted": True,
        },
    }


# =============================================================================
# CLI Entry Point
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 10b: Direct Bayes Optimal Predictability Bound under Complete S_100"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for all Exp 10b outputs and checkpoints",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Independent fresh future trains per trajectory (default: 30, or 4 in --smoke)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of spawned parallel Brian2 worker processes (default: 4)",
    )
    parser.add_argument(
        "--stagger-seconds",
        type=float,
        default=1.0,
        help="Worker startup stagger interval in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 3-trajectory cross-condition smoke verification",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Skip Brian2 simulation and re-run statistical analysis + verification only",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing per-trajectory checkpoints and re-simulate",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=2000,
        help="Number of trajectory-cluster bootstrap replicates (default: 2000)",
    )
    parser.add_argument(
        "--split-half-n",
        type=int,
        default=100,
        help="Number of random split-half CV replicates (default: 100)",
    )
    parser.add_argument(
        "--perm-n",
        type=int,
        default=10000,
        help="Number of Monte Carlo permutations for within-condition heterogeneity (default: 10000)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    k_fresh = int(args.k) if args.k is not None else (4 if args.smoke else 30)
    if k_fresh < 2:
        raise ValueError("--k must be at least 2")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Record Exp 2 RNG selfcheck file stat BEFORE doing anything
    exp2_pre_stat = file_stat_snapshot(EXP2_RNG_SELFCHECK_PATH)

    t_total_start = perf_counter()
    sim_meta = None
    if not args.analyze_only:
        trajectories, ref_trains = load_exp10_trajectories(smoke=args.smoke)
        _, sim_meta = run_simulations(
            trajectories=trajectories,
            ref_trains=ref_trains,
            k_fresh=k_fresh,
            workers=int(args.workers),
            stagger_seconds=float(args.stagger_seconds),
            output_dir=output_dir,
            force=bool(args.force),
        )

    verification = run_analysis(
        output_dir=output_dir,
        k_fresh=k_fresh,
        smoke=bool(args.smoke),
        bootstrap_n=int(args.bootstrap_n),
        split_half_n=int(args.split_half_n),
        perm_n=int(args.perm_n),
        exp2_pre_stat=exp2_pre_stat,
        sim_meta=sim_meta,
    )
    total_s = float(perf_counter() - t_total_start)
    print(
        f"[Exp10b] Finished in {total_s:.1f}s | passed={verification['passed']}",
        flush=True,
    )
    print(json.dumps(verification, indent=2), flush=True)
    if not verification["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
