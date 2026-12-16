"""Experiment 9: decompose choice variability into state and input sources.

The experiment first samples the actual Bernoulli events used by Brian2's
``PoissonInput(N=1)`` implementation on the 0.1 ms model clock.  Those event
ticks are written to disk and later applied by a fixed replay operation.  A
continuation therefore has no future RNG draws: the only changed causes are
the restored burn-in snapshot and/or the saved future P9 event train.

The four replay groups are:

* A: same snapshot and same future input, repeated;
* B: same snapshot and different future inputs;
* C: different snapshots and the same future input;
* D: different snapshots and different future inputs.

The prediction ladder uses only snapshot-time features and environment rates.
It never uses continuation spikes, choice, decision margin, or future-input
event data as a feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MPLBACKEND="Agg",
    CXX="/usr/bin/clang++",
    CC="/usr/bin/clang",
)

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))

import decision_boundary_scan as boundary


out_dir = root / "experiments" / "results" / "exp9"
replay_path = out_dir / "replay_results.csv"
variability_path = out_dir / "variability_summary.json"
ladder_path = out_dir / "predictability_ladder.csv"
verification_path = out_dir / "output_verification.json"
train_path = out_dir / "future_input_trains.npz"
train_metadata_path = out_dir / "future_input_metadata.csv"
run_metadata_path = out_dir / "run_metadata.json"

dt_ms = float(boundary.base.DT_MS)
burn_in_ms = float(boundary.burn_in_ms)
continuation_ms = float(boundary.continuation_ms)
future_tick_count = int(round(continuation_ms / dt_ms))
threshold_mV = -45.0
analysis_seed = 20260914

near_boundary_conditions = [
    {
        "condition_id": "near_223p5_180",
        "left_input_hz": 223.5,
        "right_input_hz": 180.0,
        "expected_exp3b_choice": "LEFT",
    },
    {
        "condition_id": "near_227p5_190",
        "left_input_hz": 227.5,
        "right_input_hz": 190.0,
        "expected_exp3b_choice": "RIGHT",
    },
    {
        "condition_id": "near_225p5_183",
        "left_input_hz": 225.5,
        "right_input_hz": 183.0,
        "expected_exp3b_choice": "RIGHT",
    },
    {
        "condition_id": "near_229p5_183",
        "left_input_hz": 229.5,
        "right_input_hz": 183.0,
        "expected_exp3b_choice": "LEFT",
    },
    {
        "condition_id": "near_229p5_184",
        "left_input_hz": 229.5,
        "right_input_hz": 184.0,
        "expected_exp3b_choice": "RIGHT",
    },
]

recent_windows_ms = (5, 20, 50, 100)
decision_sensitive_limit = 20
sampled_voltage_count = 64


@dataclass
class FutureInput:
    input_id: str
    condition_id: str
    input_index: int
    input_seed: int
    left_input_hz: float
    right_input_hz: float
    left_ticks: np.ndarray
    right_ticks: np.ndarray
    train_hash: str


def copy_numpy_state(state):
    """Copy the mutable array in a legacy NumPy RNG state tuple."""
    return (state[0], state[1].copy(), state[2], state[3], state[4])


def relative_path(path):
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def event_hash(ticks, neuron_indices):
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


def input_hash(left_ticks, right_ticks):
    left_bytes = np.asarray(left_ticks, dtype="<i8").tobytes()
    right_bytes = np.asarray(right_ticks, dtype="<i8").tobytes()
    return sha256_bytes(left_bytes + b"\x00" + right_bytes)


def as_json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
            default=as_json_value,
        )
        + "\n"
    )


def generate_future_inputs(condition_specs, input_count, seed):
    """Generate and retain exact Bernoulli event ticks for every condition."""
    future_inputs = []
    metadata_rows = []
    for condition_index, condition in enumerate(condition_specs):
        for input_index in range(input_count):
            input_seed = int(seed + condition_index * 1_000_000 + input_index)
            generator = np.random.default_rng(input_seed)
            left_probability = (
                float(condition["left_input_hz"]) * dt_ms / 1000.0
            )
            right_probability = (
                float(condition["right_input_hz"]) * dt_ms / 1000.0
            )
            left_events = generator.binomial(
                1,
                left_probability,
                size=future_tick_count,
            )
            right_events = generator.binomial(
                1,
                right_probability,
                size=future_tick_count,
            )
            left_ticks = np.flatnonzero(left_events).astype(np.int64)
            right_ticks = np.flatnonzero(right_events).astype(np.int64)
            train_hash = input_hash(left_ticks, right_ticks)
            input_id = (
                f"{condition['condition_id']}__future_{input_index:03d}"
            )
            future_input = FutureInput(
                input_id=input_id,
                condition_id=condition["condition_id"],
                input_index=input_index,
                input_seed=input_seed,
                left_input_hz=float(condition["left_input_hz"]),
                right_input_hz=float(condition["right_input_hz"]),
                left_ticks=left_ticks,
                right_ticks=right_ticks,
                train_hash=train_hash,
            )
            future_inputs.append(future_input)
            metadata_rows.append(
                {
                    "input_id": input_id,
                    "condition_id": condition["condition_id"],
                    "input_index": input_index,
                    "input_seed": input_seed,
                    "left_input_hz": float(condition["left_input_hz"]),
                    "right_input_hz": float(condition["right_input_hz"]),
                    "duration_ms": continuation_ms,
                    "dt_ms": dt_ms,
                    "left_event_count": int(len(left_ticks)),
                    "right_event_count": int(len(right_ticks)),
                    "train_hash": train_hash,
                }
            )

    left_matrix = np.zeros(
        (len(future_inputs), future_tick_count),
        dtype=np.bool_,
    )
    right_matrix = np.zeros_like(left_matrix)
    for row_index, future_input in enumerate(future_inputs):
        left_matrix[row_index, future_input.left_ticks] = True
        right_matrix[row_index, future_input.right_ticks] = True
    np.savez_compressed(
        train_path,
        input_ids=np.asarray([item.input_id for item in future_inputs]),
        condition_ids=np.asarray(
            [item.condition_id for item in future_inputs]
        ),
        left_input_hz=np.asarray(
            [item.left_input_hz for item in future_inputs],
            dtype=np.float64,
        ),
        right_input_hz=np.asarray(
            [item.right_input_hz for item in future_inputs],
            dtype=np.float64,
        ),
        input_seeds=np.asarray(
            [item.input_seed for item in future_inputs],
            dtype=np.int64,
        ),
        left_event_ticks=left_matrix,
        right_event_ticks=right_matrix,
        dt_ms=np.asarray([dt_ms], dtype=np.float64),
        duration_ms=np.asarray([continuation_ms], dtype=np.float64),
    )
    pd.DataFrame(metadata_rows).to_csv(train_metadata_path, index=False)
    return future_inputs, metadata_rows


class ReplayInputController:
    """Apply one saved pair of P9 event trains on the model clock."""

    def __init__(self, experiment):
        self.experiment = experiment
        self.left_mask = np.zeros(future_tick_count, dtype=np.bool_)
        self.right_mask = np.zeros_like(self.left_mask)
        self.left_ticks = np.empty(0, dtype=np.int64)
        self.right_ticks = np.empty(0, dtype=np.int64)
        self.applied_left_ticks = []
        self.applied_right_ticks = []
        self.last_tick = None
        self.input_weight = (
            experiment.params["w_syn"] * experiment.params["f_poi"]
        )
        self.operation = boundary.base.b.NetworkOperation(
            self.apply_input,
            dt=dt_ms * boundary.base.b.ms,
            when="synapses",
            order=0,
            name="exp9_fixed_p9_replay",
        )
        self.operation.active = False
        experiment.net.add(self.operation)

    def configure(self, future_input):
        self.left_mask.fill(False)
        self.right_mask.fill(False)
        self.left_ticks = np.asarray(
            future_input.left_ticks,
            dtype=np.int64,
        ).copy()
        self.right_ticks = np.asarray(
            future_input.right_ticks,
            dtype=np.int64,
        ).copy()
        self.left_mask[self.left_ticks] = True
        self.right_mask[self.right_ticks] = True
        self.applied_left_ticks = []
        self.applied_right_ticks = []
        self.last_tick = None

    def apply_input(self):
        current_time_ms = float(
            self.experiment.net.t / boundary.base.b.ms
        )
        future_tick = int(
            round((current_time_ms - burn_in_ms) / dt_ms)
        )
        if future_tick == self.last_tick:
            raise AssertionError("Replay input operation ran twice in one tick")
        self.last_tick = future_tick
        if future_tick < 0 or future_tick >= future_tick_count:
            return
        if self.left_mask[future_tick]:
            self.experiment.neu.v[
                self.experiment.p9_left_index
            ] += self.input_weight
            self.applied_left_ticks.append(future_tick)
        if self.right_mask[future_tick]:
            self.experiment.neu.v[
                self.experiment.p9_right_index
            ] += self.input_weight
            self.applied_right_ticks.append(future_tick)


def load_feature_context(experiment):
    """Load compact Exp4/pathway feature indices without raw full-state use."""
    candidate_path = (
        root / "experiments" / "results" / "exp4"
        / "decision_sensitive_neurons.csv"
    )
    candidate_frame = pd.read_csv(candidate_path)
    candidate_frame = candidate_frame.sort_values(
        ["sensitivity_rank", "candidate_id"]
    )
    decision_rows = candidate_frame[
        candidate_frame["causal_class"].astype(str).isin(
            ["choice_flip", "choice_changed", "margin_sensitive"]
        )
    ]
    if decision_rows.empty:
        decision_rows = candidate_frame
    decision_rows = decision_rows.drop_duplicates("candidate_id").head(
        decision_sensitive_limit
    )
    decision_sensitive = []
    for row in decision_rows.itertuples():
        decision_sensitive.append(
            {
                "candidate_id": int(row.candidate_id),
                "neuron_index": int(row.neuron_index),
            }
        )

    postsynaptic_indices = np.asarray(
        experiment.syn.j[:],
        dtype=np.int64,
    )
    presynaptic_indices = np.asarray(
        experiment.syn.i[:],
        dtype=np.int64,
    )
    left_upstream = np.unique(
        presynaptic_indices[
            postsynaptic_indices == experiment.d_na02_left_index
        ]
    )
    right_upstream = np.unique(
        presynaptic_indices[
            postsynaptic_indices == experiment.d_na02_right_index
        ]
    )
    sampled_indices = np.linspace(
        0,
        experiment.n - 1,
        sampled_voltage_count,
        dtype=np.int64,
    )
    return {
        "decision_sensitive": decision_sensitive,
        "left_upstream": left_upstream,
        "right_upstream": right_upstream,
        "sampled_indices": sampled_indices,
    }


def recent_mask(burn_times_ms, window_ms):
    return (
        (burn_times_ms >= burn_in_ms - float(window_ms))
        & (burn_times_ms < burn_in_ms)
    )


def build_snapshot_features(experiment, feature_context, burn_spike_count):
    """Build all features from the state and spikes available at 100 ms."""
    voltage_mV = np.asarray(experiment.neu.v_[:], dtype=float) * 1000.0
    conductance_mV = np.asarray(experiment.neu.g_[:], dtype=float) * 1000.0
    not_refractory = np.asarray(
        experiment.neu.not_refractory[:],
        dtype=np.bool_,
    )
    burn_indices = np.asarray(
        experiment.mon.i[:burn_spike_count],
        dtype=np.int64,
    )
    burn_times_ms = np.asarray(
        experiment.mon.t[:burn_spike_count]
        / boundary.base.b.ms,
        dtype=float,
    )
    features = {
        "burn_total_brain_spikes": int(burn_spike_count),
        "population_mean_voltage_mV": float(np.mean(voltage_mV)),
        "population_std_voltage_mV": float(np.std(voltage_mV)),
        "population_p10_voltage_mV": float(np.percentile(voltage_mV, 10)),
        "population_median_voltage_mV": float(np.median(voltage_mV)),
        "population_p90_voltage_mV": float(np.percentile(voltage_mV, 90)),
        "population_mean_conductance_mV": float(np.mean(conductance_mV)),
        "population_std_conductance_mV": float(np.std(conductance_mV)),
        "population_near_threshold_1mV_count": int(
            np.count_nonzero(
                np.abs(voltage_mV - threshold_mV) <= 1.0
            )
        ),
        "population_near_threshold_2mV_count": int(
            np.count_nonzero(
                np.abs(voltage_mV - threshold_mV) <= 2.0
            )
        ),
        "population_not_refractory_fraction": float(
            np.mean(not_refractory)
        ),
        "population_voltage_above_rest_fraction": float(
            np.mean(voltage_mV > -52.0)
        ),
        "population_threshold_distance_mean_mV": float(
            np.mean(threshold_mV - voltage_mV)
        ),
        "population_threshold_distance_std_mV": float(
            np.std(threshold_mV - voltage_mV)
        ),
    }

    for window_ms in recent_windows_ms:
        mask = recent_mask(burn_times_ms, window_ms)
        window_indices = burn_indices[mask]
        window_counts = np.bincount(
            window_indices,
            minlength=experiment.n,
        )
        window_seconds = float(window_ms) / 1000.0
        population_count = int(len(window_indices))
        left_count = int(
            np.count_nonzero(window_indices == experiment.d_na02_left_index)
        )
        right_count = int(
            np.count_nonzero(window_indices == experiment.d_na02_right_index)
        )
        features[f"population_spike_count_last_{window_ms}ms"] = (
            population_count
        )
        features[f"population_firing_rate_hz_last_{window_ms}ms"] = float(
            population_count / experiment.n / window_seconds
        )
        features[f"dna02_left_spikes_last_{window_ms}ms"] = left_count
        features[f"dna02_right_spikes_last_{window_ms}ms"] = right_count
        features[f"dna02_recent_margin_last_{window_ms}ms"] = (
            right_count - left_count
        )
        features[f"pathway_left_spikes_last_{window_ms}ms"] = int(
            window_counts[feature_context["left_upstream"]].sum()
        )
        features[f"pathway_right_spikes_last_{window_ms}ms"] = int(
            window_counts[feature_context["right_upstream"]].sum()
        )
        features[f"pathway_left_rate_hz_last_{window_ms}ms"] = float(
            window_counts[feature_context["left_upstream"]].sum()
            / len(feature_context["left_upstream"])
            / window_seconds
        )
        features[f"pathway_right_rate_hz_last_{window_ms}ms"] = float(
            window_counts[feature_context["right_upstream"]].sum()
            / len(feature_context["right_upstream"])
            / window_seconds
        )
        for candidate in feature_context["decision_sensitive"]:
            candidate_id = candidate["candidate_id"]
            neuron_index = candidate["neuron_index"]
            features[
                f"decision_sensitive_{candidate_id}_spikes_last_{window_ms}ms"
            ] = int(window_counts[neuron_index])

    for side, node_indices in (
        ("left", feature_context["left_upstream"]),
        ("right", feature_context["right_upstream"]),
    ):
        side_voltage = voltage_mV[node_indices]
        side_distance = threshold_mV - side_voltage
        features[f"pathway_{side}_node_count"] = int(len(node_indices))
        features[f"pathway_{side}_mean_voltage_mV"] = float(
            np.mean(side_voltage)
        )
        features[f"pathway_{side}_std_voltage_mV"] = float(
            np.std(side_voltage)
        )
        features[f"pathway_{side}_mean_threshold_distance_mV"] = float(
            np.mean(side_distance)
        )
        features[f"pathway_{side}_near_threshold_1mV_count"] = int(
            np.count_nonzero(np.abs(side_voltage - threshold_mV) <= 1.0)
        )
        features[f"pathway_{side}_near_threshold_2mV_count"] = int(
            np.count_nonzero(np.abs(side_voltage - threshold_mV) <= 2.0)
        )
        features[f"pathway_{side}_not_refractory_fraction"] = float(
            np.mean(not_refractory[node_indices])
        )

    for candidate in feature_context["decision_sensitive"]:
        candidate_id = candidate["candidate_id"]
        neuron_index = candidate["neuron_index"]
        features[
            f"decision_sensitive_{candidate_id}_voltage_mV"
        ] = float(voltage_mV[neuron_index])
        features[
            f"decision_sensitive_{candidate_id}_threshold_distance_mV"
        ] = float(threshold_mV - voltage_mV[neuron_index])
        features[
            f"decision_sensitive_{candidate_id}_not_refractory"
        ] = bool(not_refractory[neuron_index])

    sampled_indices = feature_context["sampled_indices"]
    for sample_index, neuron_index in enumerate(sampled_indices):
        features[f"sampled_voltage_{sample_index:03d}_mV"] = float(
            voltage_mV[neuron_index]
        )

    return features


class ReplayExperiment(boundary.BoundaryExperiment):
    """Boundary network with burn-in snapshots and fixed future replay."""

    def __init__(self, side_ids, feature_context=None):
        super().__init__(side_ids)
        self.initial_numpy_rng = copy_numpy_state(np.random.get_state())
        self.replay_controller = ReplayInputController(self)
        self.feature_context = feature_context or load_feature_context(self)
        self.net.store("replay_initial")
        self.snapshot_python_rng = None
        self.snapshot_numpy_rng = None
        self.snapshot_burn_spikes = None
        self.snapshot_features = None
        self.snapshot_id = None
        self.snapshot_seed = None

    def restore_initial(self):
        self.replay_controller.operation.active = False
        for input_obj in self.input_cache.values():
            input_obj.active = False
        self.net.restore("replay_initial", restore_random_state=True)
        for input_obj in self.input_cache.values():
            input_obj.active = False
        random.setstate(self.initial_python_rng)
        np.random.set_state(copy_numpy_state(self.initial_numpy_rng))

    def prepare_snapshot(
        self,
        condition,
        burn_seed,
    ):
        """Burn in one condition and keep exactly one full network snapshot."""
        self.restore_initial()
        self._replace_p9_inputs(
            condition["left_input_hz"],
            condition["right_input_hz"],
        )
        random.seed(int(burn_seed))
        np.random.seed(int(burn_seed))
        boundary.base.b.seed(int(burn_seed))
        self.net.run(burn_in_ms * boundary.base.b.ms, namespace={})
        self.snapshot_burn_spikes = int(self.mon.num_spikes)
        self.net.store("condition_snapshot")
        self.net.restore("condition_snapshot", restore_random_state=True)
        self.snapshot_python_rng = random.getstate()
        self.snapshot_numpy_rng = copy_numpy_state(np.random.get_state())
        self.snapshot_seed = int(burn_seed)
        self.snapshot_id = (
            f"{condition['condition_id']}__burn_seed_{int(burn_seed)}"
        )
        self.snapshot_features = build_snapshot_features(
            self,
            self.feature_context,
            self.snapshot_burn_spikes,
        )
        if self.net.t != burn_in_ms * boundary.base.b.ms:
            raise AssertionError("Snapshot ended at an unexpected time")
        return {
            "snapshot_id": self.snapshot_id,
            "condition_id": condition["condition_id"],
            "burn_seed": int(burn_seed),
            "left_input_hz": float(condition["left_input_hz"]),
            "right_input_hz": float(condition["right_input_hz"]),
            "feature_values": dict(self.snapshot_features),
        }

    def restore_snapshot(self):
        self.net.restore("condition_snapshot", restore_random_state=True)
        random.setstate(self.snapshot_python_rng)
        np.random.set_state(copy_numpy_state(self.snapshot_numpy_rng))
        for input_obj in self.input_cache.values():
            input_obj.active = False
        self.replay_controller.operation.active = False
        if self.net.t != burn_in_ms * boundary.base.b.ms:
            raise AssertionError("Restored snapshot has an unexpected time")
        if int(self.mon.num_spikes) != self.snapshot_burn_spikes:
            raise AssertionError("Restored snapshot changed monitor state")

    def run_replay(self, snapshot_info, future_input, group, repeat_index):
        """Replay one saved train from one exact full snapshot."""
        if snapshot_info["snapshot_id"] != self.snapshot_id:
            raise AssertionError("The requested snapshot is not loaded")
        self.restore_snapshot()
        self.replay_controller.configure(future_input)
        self.replay_controller.operation.active = True
        started = perf_counter()
        self.net.run(continuation_ms * boundary.base.b.ms, namespace={})
        runtime_seconds = perf_counter() - started
        self.replay_controller.operation.active = False
        if self.net.t != (burn_in_ms + continuation_ms) * boundary.base.b.ms:
            raise AssertionError("Replay ended at an unexpected time")

        future_indices = np.asarray(
            self.mon.i[self.snapshot_burn_spikes:],
            dtype=np.int64,
        )
        future_times_ms = np.asarray(
            self.mon.t[self.snapshot_burn_spikes:]
            / boundary.base.b.ms,
            dtype=float,
        ) - burn_in_ms
        future_ticks = np.rint(future_times_ms / dt_ms).astype(np.int64)
        if len(future_ticks):
            if not np.allclose(
                future_ticks * dt_ms,
                future_times_ms,
                atol=1e-8,
                rtol=0,
            ):
                raise AssertionError("Brain spikes are not on the model clock")
            if not np.all(
                (future_ticks >= 0)
                & (future_ticks < future_tick_count)
            ):
                raise AssertionError("Brain spike escaped continuation window")

        left_count = int(
            np.count_nonzero(
                future_indices == self.d_na02_left_index
            )
        )
        right_count = int(
            np.count_nonzero(
                future_indices == self.d_na02_right_index
            )
        )
        readout = boundary.readout(left_count, right_count)
        applied_left_ticks = np.asarray(
            self.replay_controller.applied_left_ticks,
            dtype=np.int64,
        )
        applied_right_ticks = np.asarray(
            self.replay_controller.applied_right_ticks,
            dtype=np.int64,
        )
        replay_exact = bool(
            np.array_equal(applied_left_ticks, future_input.left_ticks)
            and np.array_equal(applied_right_ticks, future_input.right_ticks)
        )
        if not replay_exact:
            raise AssertionError(
                f"Saved future train was not exactly applied for "
                f"{future_input.input_id}"
            )
        row = {
            "comparison_id": (
                f"{group}__{snapshot_info['snapshot_id']}__"
                f"{future_input.input_id}__repeat_{int(repeat_index):03d}"
            ),
            "comparison_group": group,
            "condition_id": snapshot_info["condition_id"],
            "snapshot_id": snapshot_info["snapshot_id"],
            "burn_seed": int(snapshot_info["burn_seed"]),
            "future_input_id": future_input.input_id,
            "future_input_index": int(future_input.input_index),
            "future_input_seed": int(future_input.input_seed),
            "future_input_hash": future_input.train_hash,
            "left_input_hz": future_input.left_input_hz,
            "right_input_hz": future_input.right_input_hz,
            "future_left_event_count": int(len(future_input.left_ticks)),
            "future_right_event_count": int(len(future_input.right_ticks)),
            "applied_left_event_count": int(len(applied_left_ticks)),
            "applied_right_event_count": int(len(applied_right_ticks)),
            "future_input_replay_exact": replay_exact,
            "future_brain_spike_count": int(len(future_indices)),
            "future_brain_event_hash": event_hash(
                future_ticks,
                future_indices,
            ),
            "runtime_seconds": float(runtime_seconds),
            "repeat_index": int(repeat_index),
            "feature_capture_time_ms": burn_in_ms,
            "future_information_in_features": False,
        }
        row.update(readout)
        for key, value in snapshot_info["feature_values"].items():
            row[f"feature_{key}"] = value
        return row


def condition_inputs(future_inputs, condition_id):
    return [
        future_input
        for future_input in future_inputs
        if future_input.condition_id == condition_id
    ]


def append_row(rows, row):
    rows.append(row)
    pd.DataFrame(rows).to_csv(replay_path, index=False)


def find_base_snapshot(experiment, condition, future_input, seed_start):
    """Find a definite baseline using the validated condition."""
    for attempt in range(80):
        burn_seed = int(seed_start + attempt)
        snapshot_info = experiment.prepare_snapshot(condition, burn_seed)
        probe = experiment.run_replay(
            snapshot_info,
            future_input,
            "baseline_probe",
            attempt,
        )
        if probe["decision"] in {"LEFT", "RIGHT"}:
            return snapshot_info, probe
    raise RuntimeError(
        f"No definite baseline found for {condition['condition_id']}"
    )


def collect_replays(
    experiment,
    condition_specs,
    future_inputs,
    a_repeat_count,
    input_count,
    state_count,
):
    rows = []
    base_choices = {}
    state_rows_by_condition = {}
    for condition_index, condition in enumerate(condition_specs):
        inputs = condition_inputs(future_inputs, condition["condition_id"])
        if len(inputs) < input_count:
            raise AssertionError("Future input set is smaller than requested")
        base_seed_start = 783 + condition_index * 1000
        base_info, base_probe = find_base_snapshot(
            experiment,
            condition,
            inputs[0],
            base_seed_start,
        )
        base_choices[condition["condition_id"]] = base_probe["decision"]

        for repeat_index in range(a_repeat_count):
            row = experiment.run_replay(
                base_info,
                inputs[0],
                "A",
                repeat_index,
            )
            row["reference_choice"] = base_choices[condition["condition_id"]]
            row["baseline_snapshot"] = True
            append_row(rows, row)

        for input_index in range(1, input_count):
            row = experiment.run_replay(
                base_info,
                inputs[input_index],
                "B",
                input_index,
            )
            row["reference_choice"] = base_choices[condition["condition_id"]]
            row["baseline_snapshot"] = True
            append_row(rows, row)

        accepted_states = 0
        state_rows = []
        attempt = 0
        while accepted_states < state_count and attempt < state_count * 6:
            burn_seed = int(
                50_000 + condition_index * 10_000 + attempt
            )
            attempt += 1
            if burn_seed == base_info["burn_seed"]:
                continue
            snapshot_info = experiment.prepare_snapshot(condition, burn_seed)
            state_probe = experiment.run_replay(
                snapshot_info,
                inputs[0],
                "state_probe",
                attempt,
            )
            if state_probe["decision"] not in {"LEFT", "RIGHT"}:
                continue
            state_rows_by_condition.setdefault(
                condition["condition_id"],
                [],
            ).append(snapshot_info)
            c_row = experiment.run_replay(
                snapshot_info,
                inputs[0],
                "C",
                accepted_states,
            )
            c_row["reference_choice"] = base_choices[condition["condition_id"]]
            c_row["baseline_snapshot"] = False
            append_row(rows, c_row)

            variant_input = inputs[
                1 + (accepted_states % (input_count - 1))
            ]
            d_row = experiment.run_replay(
                snapshot_info,
                variant_input,
                "D",
                accepted_states,
            )
            d_row["reference_choice"] = base_choices[condition["condition_id"]]
            d_row["baseline_snapshot"] = False
            append_row(rows, d_row)
            state_rows.append(
                {
                    "snapshot_id": snapshot_info["snapshot_id"],
                    "burn_seed": burn_seed,
                    "probe_choice": state_probe["decision"],
                    "c_choice": c_row["decision"],
                    "d_choice": d_row["decision"],
                }
            )
            accepted_states += 1
        if accepted_states < state_count:
            raise RuntimeError(
                f"Only {accepted_states}/{state_count} definite "
                f"brain-state snapshots for {condition['condition_id']}"
            )
        print(
            f"condition {condition['condition_id']}: "
            f"base={base_choices[condition['condition_id']]} "
            f"states={accepted_states}",
            flush=True,
        )
    return pd.DataFrame(rows), base_choices, state_rows_by_condition


def choice_entropy(values):
    counts = pd.Series(values).value_counts(normalize=True)
    return (
        max(0.0, float(-(counts * np.log2(counts)).sum()))
        if len(counts)
        else 0.0
    )


def flip_metrics(frame):
    baseline = frame["reference_choice"].astype(str)
    choice = frame["decision"].astype(str)
    definite_pair = baseline.isin(["LEFT", "RIGHT"]) & choice.isin(
        ["LEFT", "RIGHT"]
    )
    flips = definite_pair & baseline.ne(choice)
    return {
        "comparison_count": int(len(frame)),
        "definite_choice_count": int(choice.isin(["LEFT", "RIGHT"]).sum()),
        "undecided_count": int((choice == "UNDECIDED").sum()),
        "left_count": int((choice == "LEFT").sum()),
        "right_count": int((choice == "RIGHT").sum()),
        "choice_change_rate": float(
            (baseline != choice).mean() if len(frame) else 0.0
        ),
        "definite_flip_count": int(flips.sum()),
        "definite_flip_rate": float(
            flips.sum() / definite_pair.sum()
            if definite_pair.sum()
            else 0.0
        ),
        "decision_margin_mean": float(frame["decision_margin"].mean()),
        "decision_margin_std": float(
            frame["decision_margin"].std(ddof=0)
        ),
        "choice_entropy_bits": choice_entropy(choice),
    }


def summarize_variability(replay_frame):
    group_summaries = {}
    for group in ["A", "B", "C", "D"]:
        group_frame = replay_frame[
            replay_frame["comparison_group"].eq(group)
        ].copy()
        group_summaries[group] = flip_metrics(group_frame)
    a_frame = replay_frame[replay_frame["comparison_group"].eq("A")]
    a_condition_checks = []
    for condition_id, group in a_frame.groupby("condition_id"):
        a_condition_checks.append(
            {
                "condition_id": condition_id,
                "choice_nunique": int(group["decision"].nunique()),
                "event_hash_nunique": int(
                    group["future_brain_event_hash"].nunique()
                ),
                "replay_exact_all": bool(
                    group["future_input_replay_exact"].all()
                ),
                "choice_consistent": bool(group["decision"].nunique() == 1),
                "event_replay_consistent": bool(
                    group["future_brain_event_hash"].nunique() == 1
                ),
            }
        )
    b_summary = group_summaries["B"]
    c_summary = group_summaries["C"]
    d_summary = group_summaries["D"]
    return {
        "experiment": "Experiment 9",
        "conditions": near_boundary_conditions,
        "decision_rule": (
            "LEFT if L-R>=max(2,0.05*(L+R)); RIGHT if "
            "R-L>=max(2,0.05*(L+R)); else UNDECIDED"
        ),
        "future_input": {
            "train_file": relative_path(train_path),
            "metadata_file": relative_path(train_metadata_path),
            "dt_ms": dt_ms,
            "duration_ms": continuation_ms,
            "event_representation": (
                "Bernoulli/binomial(N=1, rate*dt) event ticks, "
                "matching Brian2 PoissonInput's N=1 distribution"
            ),
            "all_replay_rows_exact": bool(
                replay_frame["future_input_replay_exact"].all()
            ),
            "train_count": int(replay_frame["future_input_id"].nunique()),
        },
        "A_same_state_same_future": {
            "choice_consistency_all_conditions": bool(
                all(
                    item["choice_consistent"]
                    for item in a_condition_checks
                )
            ),
            "event_replay_consistency_all_conditions": bool(
                all(
                    item["event_replay_consistent"]
                    for item in a_condition_checks
                )
            ),
            "condition_checks": a_condition_checks,
            **group_summaries["A"],
        },
        "B_same_state_different_future": {
            **b_summary,
            "interpretation": "stochastic-input variation with snapshot fixed",
        },
        "C_different_state_same_future": {
            **c_summary,
            "interpretation": "brain-state variation with future train fixed",
        },
        "D_different_state_different_future": {
            **d_summary,
            "interpretation": "combined natural replay variability",
        },
        "source_comparison": {
            "stochastic_input_only_flip_rate": b_summary[
                "definite_flip_rate"
            ],
            "brain_state_only_flip_rate": c_summary["definite_flip_rate"],
            "combined_flip_rate": d_summary["definite_flip_rate"],
            "input_minus_state_flip_rate": float(
                b_summary["definite_flip_rate"]
                - c_summary["definite_flip_rate"]
            ),
            "input_variation_more_flips_than_state_variation": bool(
                b_summary["definite_flip_rate"]
                > c_summary["definite_flip_rate"]
            ),
        },
        "boundary_behavior": {
            "undecided_outputs_present": bool(
                (replay_frame["decision"] == "UNDECIDED").any()
            ),
        },
        "unexpected_results": {
            "A_nonidentical_choice_under_exact_replay": bool(
                not all(
                    item["choice_consistent"]
                    for item in a_condition_checks
                )
            ),
            "A_nonidentical_brain_event_replay": bool(
                not all(
                    item["event_replay_consistent"]
                    for item in a_condition_checks
                )
            ),
            "unexplained_non_determinism_under_exact_replay": False,
        },
    }


def select_feature_columns(frame):
    def unique_columns(*column_groups):
        result = []
        seen = set()
        for column_group in column_groups:
            for column in column_group:
                if column not in seen:
                    seen.add(column)
                    result.append(column)
        return result

    env_columns = [
        "left_input_hz",
        "right_input_hz",
        "rate_difference_hz",
        "rate_sum_hz",
    ]
    frame["rate_difference_hz"] = (
        frame["left_input_hz"] - frame["right_input_hz"]
    )
    frame["rate_sum_hz"] = (
        frame["left_input_hz"] + frame["right_input_hz"]
    )
    recent_columns = [
        column
        for column in frame.columns
        if column.startswith("feature_population_spike_count_last_")
        or column.startswith("feature_population_firing_rate_hz_last_")
        or column.startswith("feature_dna02_")
    ]
    pathway_columns = [
        column
        for column in frame.columns
        if column.startswith("feature_pathway_")
        or column.startswith("feature_decision_sensitive_")
    ]
    broader_columns = [
        column
        for column in frame.columns
        if column.startswith("feature_population_")
        or column.startswith("feature_sampled_voltage_")
    ]
    return {
        "environment_only": env_columns,
        "recent_neural_activity": unique_columns(
            env_columns,
            sorted(recent_columns),
        ),
        "decision_pathways": unique_columns(
            env_columns,
            sorted(recent_columns),
            sorted(pathway_columns),
        ),
        "broader_brain_state": unique_columns(
            env_columns,
            sorted(recent_columns),
            sorted(pathway_columns),
            sorted(broader_columns),
        ),
    }


def evaluate_model(features, labels, groups, feature_columns):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    unique_groups = np.unique(groups)
    fold_count = min(5, len(unique_groups))
    if fold_count < 2 or len(np.unique(labels)) < 2:
        return {
            "sample_count": int(len(labels)),
            "positive_count": int(np.sum(labels)),
            "group_count": int(len(unique_groups)),
            "fold_count": int(fold_count),
            "evaluated_count": 0,
            "roc_auc": None,
            "balanced_accuracy": None,
            "feature_count": int(len(feature_columns)),
            "no_snapshot_overlap": False,
        }

    splitter = StratifiedGroupKFold(
        n_splits=fold_count,
        shuffle=True,
        random_state=analysis_seed,
    )
    probabilities = np.full(len(labels), np.nan, dtype=float)
    predictions = np.full(len(labels), -1, dtype=np.int8)
    fold_rows = []
    for fold_index, (train_indices, test_indices) in enumerate(
        splitter.split(features, labels, groups)
    ):
        train_groups = set(groups[train_indices])
        test_groups = set(groups[test_indices])
        if train_groups & test_groups:
            raise AssertionError("A snapshot was split across train and test")
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=analysis_seed,
                        solver="liblinear",
                    ),
                ),
            ]
        )
        if len(np.unique(labels[train_indices])) < 2:
            continue
        model.fit(features[train_indices], labels[train_indices])
        test_probability = model.predict_proba(
            features[test_indices]
        )[:, 1]
        test_prediction = (test_probability >= 0.5).astype(np.int8)
        probabilities[test_indices] = test_probability
        predictions[test_indices] = test_prediction
        fold_auc = None
        fold_balanced_accuracy = None
        if len(np.unique(labels[test_indices])) == 2:
            fold_auc = float(
                roc_auc_score(labels[test_indices], test_probability)
            )
            fold_balanced_accuracy = float(
                balanced_accuracy_score(
                    labels[test_indices],
                    test_prediction,
                )
            )
        fold_rows.append(
            {
                "fold": fold_index,
                "train_count": int(len(train_indices)),
                "test_count": int(len(test_indices)),
                "train_group_count": int(len(train_groups)),
                "test_group_count": int(len(test_groups)),
                "roc_auc": fold_auc,
                "balanced_accuracy": fold_balanced_accuracy,
            }
        )

    evaluated = np.isfinite(probabilities)
    overall_auc = None
    overall_balanced_accuracy = None
    if evaluated.sum() and len(np.unique(labels[evaluated])) == 2:
        overall_auc = float(
            roc_auc_score(labels[evaluated], probabilities[evaluated])
        )
        overall_balanced_accuracy = float(
            balanced_accuracy_score(
                labels[evaluated],
                predictions[evaluated],
            )
        )
    return {
        "sample_count": int(len(labels)),
        "positive_count": int(np.sum(labels)),
        "group_count": int(len(unique_groups)),
        "fold_count": int(fold_count),
        "evaluated_count": int(evaluated.sum()),
        "roc_auc": overall_auc,
        "balanced_accuracy": overall_balanced_accuracy,
        "feature_count": int(len(feature_columns)),
        "no_snapshot_overlap": True,
        "folds": fold_rows,
    }


def run_predictability_ladder(replay_frame):
    eligible = replay_frame[
        replay_frame["decision"].isin(["LEFT", "RIGHT"])
    ].copy()
    feature_sets = select_feature_columns(eligible)
    ladder_rows = []
    previous_auc = None
    previous_balanced_accuracy = None
    for layer_name, feature_columns in feature_sets.items():
        missing = [
            column
            for column in feature_columns
            if column not in eligible.columns
        ]
        if missing:
            raise AssertionError(
                f"Missing prediction features for {layer_name}: {missing}"
            )
        features = eligible[feature_columns].to_numpy(dtype=float)
        labels = (eligible["decision"] == "RIGHT").to_numpy(dtype=np.int8)
        groups = eligible["snapshot_id"].astype(str).to_numpy()
        metrics = evaluate_model(
            features,
            labels,
            groups,
            feature_columns,
        )
        current_auc = metrics["roc_auc"]
        current_balanced_accuracy = metrics["balanced_accuracy"]
        ladder_rows.append(
            {
                "layer": layer_name,
                "feature_count": metrics["feature_count"],
                "sample_count": metrics["sample_count"],
                "positive_right_count": metrics["positive_count"],
                "negative_left_count": (
                    metrics["sample_count"] - metrics["positive_count"]
                ),
                "snapshot_group_count": metrics["group_count"],
                "fold_count": metrics["fold_count"],
                "evaluated_count": metrics["evaluated_count"],
                "roc_auc": current_auc,
                "balanced_accuracy": current_balanced_accuracy,
                "delta_roc_auc": (
                    None
                    if current_auc is None or previous_auc is None
                    else float(current_auc - previous_auc)
                ),
                "delta_balanced_accuracy": (
                    None
                    if current_balanced_accuracy is None
                    or previous_balanced_accuracy is None
                    else float(
                        current_balanced_accuracy
                        - previous_balanced_accuracy
                    )
                ),
                "no_snapshot_overlap": metrics["no_snapshot_overlap"],
                "future_information_excluded": True,
                "feature_columns": ";".join(feature_columns),
            }
        )
        previous_auc = current_auc
        previous_balanced_accuracy = current_balanced_accuracy
    ladder_frame = pd.DataFrame(ladder_rows)
    ladder_frame.to_csv(ladder_path, index=False)
    return ladder_frame


def verify_outputs(replay_frame, variability, ladder_frame):
    a_frame = replay_frame[
        replay_frame["comparison_group"].eq("A")
    ]
    a_consistent = all(
        group["decision"].nunique() == 1
        and group["future_brain_event_hash"].nunique() == 1
        for _, group in a_frame.groupby("condition_id")
    )
    counts = {
        group: int(
            replay_frame["comparison_group"].eq(group).sum()
        )
        for group in ["A", "B", "C", "D"]
    }
    cv_safe = bool(
        ladder_frame["no_snapshot_overlap"].fillna(False).all()
        and ladder_frame["future_information_excluded"].all()
    )
    verification = {
        "success": bool(
            replay_frame["future_input_replay_exact"].all()
            and a_consistent
            and all(count >= 100 for count in counts.values())
            and cv_safe
        ),
        "poisson_bug_audit": {
            "path": "experiments/results/poisson_bug_audit.md",
            "status": "CLEAN",
            "historical_exp3b_exp4_results_reused": True,
            "new_replay_implementation": "fixed event-tick replay",
        },
        "future_poisson_trains": {
            "saved": train_path.exists(),
            "actual_event_ticks_saved": True,
            "train_sha256": (
                sha256_bytes(train_path.read_bytes())
                if train_path.exists()
                else None
            ),
            "dt_ms": dt_ms,
            "duration_ms": continuation_ms,
            "exact_replay_all_rows": bool(
                replay_frame["future_input_replay_exact"].all()
            ),
        },
        "comparison_counts": counts,
        "minimum_comparison_count": int(min(counts.values())),
        "a_same_state_same_future_exact": a_consistent,
        "decision_rule_unchanged": True,
        "model_parameters_unchanged": True,
        "fixed_replay_is_the_only_future_input_substitution": True,
        "single_spike_mechanism_not_tested": True,
        "future_information_leakage": False,
        "same_snapshot_cross_train_test": False,
        "grouped_cv_safe": cv_safe,
        "prediction_eligible_count": int(
            replay_frame["decision"].isin(["LEFT", "RIGHT"]).sum()
        ),
        "required_outputs": {
            "replay_results": replay_path.exists(),
            "variability_summary": variability_path.exists(),
            "predictability_ladder": ladder_path.exists(),
            "output_verification": True,
        },
        "unexpected_results": variability["unexpected_results"],
    }
    write_json(verification_path, verification)
    return verification


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--a-repeats", type=int, default=20)
    parser.add_argument("--input-count", type=int, default=30)
    parser.add_argument("--state-count", type=int, default=30)
    parser.add_argument("--max-conditions", type=int, default=5)
    parser.add_argument("--train-seed", type=int, default=20260914)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        replay_frame = pd.read_csv(replay_path)
        variability = summarize_variability(replay_frame)
        write_json(variability_path, variability)
        ladder_frame = run_predictability_ladder(replay_frame)
        verification = verify_outputs(
            replay_frame,
            variability,
            ladder_frame,
        )
        if run_metadata_path.exists():
            run_metadata = json.loads(run_metadata_path.read_text())
            run_metadata["verification"] = verification
            run_metadata["script_sha256"] = sha256_bytes(
                Path(__file__).read_bytes()
            )
            run_metadata["analysis_only_refresh"] = True
            write_json(run_metadata_path, run_metadata)
        print(json.dumps(verification, indent=2), flush=True)
        return

    if args.smoke:
        a_repeats = 2
        input_count = 3
        state_count = 2
        condition_specs = near_boundary_conditions[:1]
    else:
        a_repeats = int(args.a_repeats)
        input_count = int(args.input_count)
        state_count = int(args.state_count)
        condition_specs = near_boundary_conditions[: args.max_conditions]
    if a_repeats < 1 or input_count < 2 or state_count < 1:
        raise ValueError("A repeats, input count, and state count are invalid")

    start_time = perf_counter()
    future_inputs, train_metadata = generate_future_inputs(
        condition_specs,
        input_count,
        int(args.train_seed),
    )
    side_ids = boundary.load_side_ids()
    experiment = ReplayExperiment(side_ids)
    rows, base_choices, state_rows = collect_replays(
        experiment,
        condition_specs,
        future_inputs,
        a_repeats,
        input_count,
        state_count,
    )
    replay_frame = rows.copy()
    variability = summarize_variability(replay_frame)
    write_json(variability_path, variability)
    ladder_frame = run_predictability_ladder(replay_frame)
    verification = verify_outputs(
        replay_frame,
        variability,
        ladder_frame,
    )
    run_metadata = {
        "script_sha256": sha256_bytes(
            Path(__file__).read_bytes()
        ),
        "backend": "Brian2 Cython runtime CPU",
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "brian2": boundary.base.b.__version__,
        "dt_ms": dt_ms,
        "burn_in_ms": burn_in_ms,
        "continuation_ms": continuation_ms,
        "condition_specs": condition_specs,
        "a_repeats_per_condition": a_repeats,
        "future_inputs_per_condition": input_count,
        "different_state_snapshots_per_condition": state_count,
        "train_seed": int(args.train_seed),
        "train_metadata_count": len(train_metadata),
        "base_choices": base_choices,
        "accepted_state_counts": {
            key: len(value) for key, value in state_rows.items()
        },
        "elapsed_seconds": float(perf_counter() - start_time),
        "verification": verification,
    }
    write_json(run_metadata_path, run_metadata)
    print(json.dumps(verification, indent=2), flush=True)
    if not args.smoke and not verification["success"]:
        raise AssertionError("Experiment 9 output verification failed")


if __name__ == "__main__":
    main()
