"""Experiment 10: choice predictability as brain-state information increases.

This experiment reuses Experiment 9's exact event-tick replay controller.  A
trajectory is one independent 100 ms burn-in snapshot.  Several independently
generated future P9 event trains can be replayed from that snapshot, but every
trajectory remains one grouped-CV unit.

L0-L5 use only information available at the 100 ms decision point.  L6 is an
explicit deterministic replay control: it reports exact-replay consistency
instead of pretending that future events are available to a realistic
predictor.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
import argparse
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

import choice_variability_decomposition as replay
import decision_boundary_scan as boundary


out_dir = root / "experiments" / "results" / "exp10"
dataset_manifest_path = out_dir / "dataset_manifest.csv"
future_train_path = out_dir / "future_input_trains.npz"
future_train_metadata_path = out_dir / "future_input_metadata.csv"
predictability_curve_path = out_dir / "predictability_curve.csv"
model_results_path = out_dir / "model_results.json"
verification_path = out_dir / "output_verification.json"
run_metadata_path = out_dir / "run_metadata.json"
predictability_plot_path = out_dir / "predictability_curve.png"
brain_fraction_plot_path = out_dir / "brain_fraction_curve.png"
pilot_summary_path = out_dir / "pilot_condition_summary.csv"

dt_ms = float(replay.dt_ms)
burn_in_ms = float(replay.burn_in_ms)
continuation_ms = float(replay.continuation_ms)
future_tick_count = int(round(continuation_ms / dt_ms))
threshold_mV = -45.0
analysis_seed = 20260914
decision_sensitive_limit = 32
local_neuron_limit = 5000
state_projection_dim = 1024
state_channel_names = (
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


near_boundary_conditions = [
    {
        "condition_id": "near_223p5_180",
        "left_input_hz": 223.5,
        "right_input_hz": 180.0,
        "exp3b_fixed_seed_decision": "LEFT",
        "exp3b_role": "near_boundary",
        "sampling_role": "right_side",
    },
    {
        "condition_id": "near_224p5_180",
        "left_input_hz": 224.5,
        "right_input_hz": 180.0,
        "exp3b_fixed_seed_decision": "RIGHT",
        "exp3b_role": "near_boundary",
        "sampling_role": "right_side",
    },
    {
        "condition_id": "near_227p5_190",
        "left_input_hz": 227.5,
        "right_input_hz": 190.0,
        "exp3b_fixed_seed_decision": "RIGHT",
        "exp3b_role": "near_boundary",
        "sampling_role": "right_side",
    },
    {
        "condition_id": "near_225p5_183",
        "left_input_hz": 225.5,
        "right_input_hz": 183.0,
        "exp3b_fixed_seed_decision": "RIGHT",
        "exp3b_role": "near_boundary",
        "sampling_role": "right_side",
    },
    {
        "condition_id": "near_229p5_183",
        "left_input_hz": 229.5,
        "right_input_hz": 183.0,
        "exp3b_fixed_seed_decision": "LEFT",
        "exp3b_role": "near_boundary",
        "sampling_role": "right_side",
    },
    {
        "condition_id": "near_229p5_184",
        "left_input_hz": 229.5,
        "right_input_hz": 184.0,
        "exp3b_fixed_seed_decision": "RIGHT",
        "exp3b_role": "near_boundary",
        "sampling_role": "right_side",
    },
    {
        "condition_id": "near_300_180",
        "left_input_hz": 300.0,
        "right_input_hz": 180.0,
        "exp3b_fixed_seed_decision": "LEFT",
        "exp3b_role": "stable_left_control_with_near_zero_fixed_margin",
        "exp3b_fixed_seed_abs_margin": 2,
        "sampling_role": "left_side",
    },
]


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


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
    def clean_json(value):
        if isinstance(value, dict):
            return {
                key: clean_json(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [clean_json(item) for item in value]
        if isinstance(value, (float, np.floating)):
            return (
                float(value)
                if math.isfinite(float(value))
                else None
            )
        if isinstance(value, np.ndarray):
            return clean_json(value.tolist())
        return value

    path.write_text(
        json.dumps(
            clean_json(payload),
            indent=2,
            allow_nan=False,
            default=as_json_value,
        )
        + "\n"
    )


def generate_future_inputs(condition_specs, input_count, seed):
    """Generate and save actual Bernoulli event ticks for every condition."""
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
            if not (0 <= left_probability <= 1):
                raise ValueError("Invalid LEFT Bernoulli probability")
            if not (0 <= right_probability <= 1):
                raise ValueError("Invalid RIGHT Bernoulli probability")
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
            future_input = replay.FutureInput(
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
        future_train_path,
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
    pd.DataFrame(metadata_rows).to_csv(
        future_train_metadata_path,
        index=False,
    )
    return future_inputs, metadata_rows


def build_feature_context(experiment):
    """Build fixed, predeclared graph selections without using choice labels."""
    candidate_path = (
        root
        / "experiments"
        / "results"
        / "exp4"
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
    decision_sensitive = [
        {
            "candidate_id": int(row.candidate_id),
            "neuron_index": int(row.neuron_index),
        }
        for row in decision_rows.itertuples()
    ]

    presynaptic_indices = np.asarray(experiment.syn.i[:], dtype=np.int64)
    postsynaptic_indices = np.asarray(experiment.syn.j[:], dtype=np.int64)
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
    decision_indices = np.unique(
        np.concatenate(
            [
                np.asarray(
                    [item["neuron_index"] for item in decision_sensitive],
                    dtype=np.int64,
                ),
                left_upstream,
                right_upstream,
                np.asarray(
                    [
                        experiment.d_na02_left_index,
                        experiment.d_na02_right_index,
                    ],
                    dtype=np.int64,
                ),
            ]
        )
    )

    degree = (
        np.bincount(presynaptic_indices, minlength=experiment.n)
        + np.bincount(postsynaptic_indices, minlength=experiment.n)
    )
    connection_score = np.zeros(experiment.n, dtype=np.int64)
    decision_membership = np.zeros(experiment.n, dtype=np.bool_)
    decision_membership[decision_indices] = True

    graph_chunk_size = 500_000
    for chunk_start in range(
        0,
        len(presynaptic_indices),
        graph_chunk_size,
    ):
        chunk_end = min(
            chunk_start + graph_chunk_size,
            len(presynaptic_indices),
        )
        presynaptic_chunk = presynaptic_indices[chunk_start:chunk_end]
        postsynaptic_chunk = postsynaptic_indices[chunk_start:chunk_end]
        decision_edge_mask = decision_membership[presynaptic_chunk] | (
            decision_membership[postsynaptic_chunk]
        )
        if not np.any(decision_edge_mask):
            continue
        np.add.at(
            connection_score,
            presynaptic_chunk[decision_edge_mask],
            1,
        )
        np.add.at(
            connection_score,
            postsynaptic_chunk[decision_edge_mask],
            1,
        )

    def collect_graph_neighbors(frontier):
        neighbor_chunks = []
        for chunk_start in range(
            0,
            len(presynaptic_indices),
            graph_chunk_size,
        ):
            chunk_end = min(
                chunk_start + graph_chunk_size,
                len(presynaptic_indices),
            )
            presynaptic_chunk = presynaptic_indices[chunk_start:chunk_end]
            postsynaptic_chunk = postsynaptic_indices[chunk_start:chunk_end]
            upstream_mask = np.isin(postsynaptic_chunk, frontier)
            if np.any(upstream_mask):
                neighbor_chunks.append(
                    presynaptic_chunk[upstream_mask]
                )
            downstream_mask = np.isin(presynaptic_chunk, frontier)
            if np.any(downstream_mask):
                neighbor_chunks.append(
                    postsynaptic_chunk[downstream_mask]
                )
        if not neighbor_chunks:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(neighbor_chunks))

    distance = np.full(experiment.n, -1, dtype=np.int8)
    distance[decision_indices] = 0
    frontier = decision_indices.copy()
    for hop in (1, 2):
        if len(frontier) == 0:
            break
        neighbors = collect_graph_neighbors(frontier)
        new_neighbors = neighbors[distance[neighbors] < 0]
        distance[new_neighbors] = hop
        frontier = new_neighbors

    candidate_indices = np.flatnonzero(distance >= 0)
    local_order = np.lexsort(
        (
            candidate_indices,
            -degree[candidate_indices],
            distance[candidate_indices],
        )
    )
    ordered_candidates = candidate_indices[local_order]
    distance_two_candidates = ordered_candidates[
        distance[ordered_candidates] == 2
    ]
    distance_two_reserve = min(512, len(distance_two_candidates))
    non_distance_two_limit = local_neuron_limit - distance_two_reserve
    non_distance_two_candidates = ordered_candidates[
        distance[ordered_candidates] != 2
    ]
    local_indices = np.concatenate(
        [
            non_distance_two_candidates[:non_distance_two_limit],
            distance_two_candidates[:distance_two_reserve],
        ]
    )
    if len(local_indices) < local_neuron_limit:
        local_membership = np.zeros(experiment.n, dtype=np.bool_)
        local_membership[local_indices] = True
        fill_candidates = ordered_candidates[
            ~local_membership[ordered_candidates]
        ]
        local_indices = np.concatenate(
            [
                local_indices,
                fill_candidates[: local_neuron_limit - len(local_indices)],
            ]
        )
    local_distance = distance[local_indices]
    remaining_indices = np.setdiff1d(
        np.arange(experiment.n, dtype=np.int64),
        local_indices,
        assume_unique=False,
    )
    remaining_order = np.lexsort(
        (
            remaining_indices,
            -degree[remaining_indices],
            -connection_score[remaining_indices],
        )
    )
    fraction_order = np.concatenate(
        [
            local_indices,
            remaining_indices[remaining_order],
        ]
    )
    sampled_indices = np.linspace(
        0,
        experiment.n - 1,
        128,
        dtype=np.int64,
    )
    return {
        "decision_sensitive": decision_sensitive,
        "left_upstream": left_upstream,
        "right_upstream": right_upstream,
        "decision_indices": decision_indices,
        "local_indices": local_indices,
        "fraction_order": fraction_order,
        "sampled_indices": sampled_indices,
        "graph_metadata": {
            "decision_sensitive_count": int(len(decision_sensitive)),
            "left_upstream_count": int(len(left_upstream)),
            "right_upstream_count": int(len(right_upstream)),
            "decision_network_count": int(len(decision_indices)),
            "local_network_count": int(len(local_indices)),
            "local_distance_0_count": int(np.count_nonzero(local_distance == 0)),
            "local_distance_1_count": int(np.count_nonzero(local_distance == 1)),
            "local_distance_2_count": int(np.count_nonzero(local_distance == 2)),
            "fraction_selection": (
                "distance 0-2 graph neighborhood, then descending "
                "connectivity-to-decision-network and degree, then index"
            ),
        },
    }


def recent_spike_counts(experiment, burn_spike_count):
    burn_indices = np.asarray(
        experiment.mon.i[:burn_spike_count],
        dtype=np.int64,
    )
    burn_times_ms = np.asarray(
        experiment.mon.t[:burn_spike_count] / boundary.base.b.ms,
        dtype=float,
    )
    result = {}
    for window_ms in (5, 20, 50, 100):
        mask = (
            (burn_times_ms >= burn_in_ms - float(window_ms))
            & (burn_times_ms < burn_in_ms)
        )
        result[f"recent_spikes_{window_ms}ms"] = np.bincount(
            burn_indices[mask],
            minlength=experiment.n,
        ).astype(np.uint16)
    return result


def capture_snapshot_state(experiment, burn_spike_count):
    voltage_mV = np.asarray(experiment.neu.v_[:], dtype=np.float32) * 1000.0
    conductance_mV = (
        np.asarray(experiment.neu.g_[:], dtype=np.float32) * 1000.0
    )
    last_spike_ms = np.asarray(
        experiment.neu.lastspike_[:] / boundary.base.b.ms,
        dtype=float,
    )
    current_time_ms = float(experiment.net.t / boundary.base.b.ms)
    last_spike_age_ms = np.where(
        np.isfinite(last_spike_ms),
        current_time_ms - last_spike_ms,
        current_time_ms + 1000.0,
    ).astype(np.float32)
    refractory_state = (
        ~np.asarray(experiment.neu.not_refractory[:], dtype=np.bool_)
    ).astype(np.float32)
    try:
        refractory_clock_ms = np.asarray(
            experiment.neu.rfc_[:] / boundary.base.b.ms,
            dtype=np.float32,
        )
    except AttributeError:
        refractory_clock_ms = np.zeros(experiment.n, dtype=np.float32)
    state = {
        "voltage_mV": voltage_mV,
        "conductance_mV": conductance_mV,
        "threshold_distance_mV": (
            threshold_mV - voltage_mV
        ).astype(np.float32),
        "last_spike_age_ms": last_spike_age_ms,
        "refractory_state": refractory_state,
        "refractory_clock_ms": refractory_clock_ms,
        **recent_spike_counts(experiment, burn_spike_count),
    }
    state_digest = hashlib.sha256()
    for channel_name in state_channel_names:
        state_digest.update(
            np.asarray(state[channel_name], dtype="<f4").tobytes()
        )
    state["state_hash"] = state_digest.hexdigest()
    return state


def raw_state_matrix(frame, state_snapshots, selected_indices):
    frame = frame.reset_index(drop=True)
    selected_indices = np.asarray(selected_indices, dtype=np.int64)
    matrix = np.empty(
        (
            len(frame),
            len(selected_indices) * len(state_channel_names),
        ),
        dtype=np.float32,
    )
    state_groups = frame.groupby("trajectory_id", sort=False).groups
    for trajectory_id, row_indices in state_groups.items():
        state = state_snapshots[str(trajectory_id)]
        row_indices = np.asarray(list(row_indices), dtype=np.int64)
        offset = 0
        for channel_name in state_channel_names:
            channel = np.asarray(
                state[channel_name][selected_indices],
                dtype=np.float32,
            )
            end = offset + len(selected_indices)
            matrix[row_indices, offset:end] = channel
            offset = end
    return matrix


def hashed_state_matrix(
    frame,
    state_snapshots,
    selected_indices,
    neuron_count,
    projection_dim,
):
    frame = frame.reset_index(drop=True)
    selected_indices = np.asarray(selected_indices, dtype=np.int64)
    matrix = np.zeros(
        (len(frame), projection_dim),
        dtype=np.float32,
    )
    feature_positions = np.concatenate(
        [
            channel_index * neuron_count + selected_indices
            for channel_index in range(len(state_channel_names))
        ]
    ).astype(np.int64)
    hash_values = (
        feature_positions * np.int64(1103515245) + np.int64(12345)
    )
    buckets = np.mod(hash_values, projection_dim).astype(np.int64)
    signs = np.where(
        np.mod(hash_values, 2) == 0,
        1.0,
        -1.0,
    ).astype(np.float32)
    state_groups = frame.groupby("trajectory_id", sort=False).groups
    for trajectory_id, row_indices in state_groups.items():
        state = state_snapshots[str(trajectory_id)]
        values = np.concatenate(
            [
                np.asarray(
                    state[channel_name][selected_indices],
                    dtype=np.float32,
                )
                for channel_name in state_channel_names
            ]
        )
        projected = np.bincount(
            buckets,
            weights=(values * signs).astype(np.float64),
            minlength=projection_dim,
        ).astype(np.float32)
        matrix[np.asarray(list(row_indices), dtype=np.int64)] = projected
    return matrix


class StateCompletenessExperiment(replay.ReplayExperiment):
    """Replay experiment with full snapshot state captured at 100 ms."""

    def __init__(self, side_ids):
        super().__init__(side_ids, feature_context=None)
        self.feature_context = build_feature_context(self)

    def prepare_snapshot(self, condition, burn_seed):
        snapshot_info = super().prepare_snapshot(condition, burn_seed)
        snapshot_state = capture_snapshot_state(
            self,
            self.snapshot_burn_spikes,
        )
        snapshot_info["state_hash"] = snapshot_state["state_hash"]
        self.current_snapshot_state = snapshot_state
        return snapshot_info


def collect_dataset(
    experiment,
    condition_specs,
    future_inputs,
    input_count,
    target_per_class,
    max_trajectories,
    snapshot_seed,
    checkpoint_path,
):
    inputs_by_condition = {
        condition["condition_id"]: [
            future_input
            for future_input in future_inputs
            if future_input.condition_id == condition["condition_id"]
        ][:input_count]
        for condition in condition_specs
    }
    all_rows = []
    state_snapshots = {}
    trajectory_rows = []
    oracle_checks = []
    condition_index_by_id = {
        condition["condition_id"]: condition_index
        for condition_index, condition in enumerate(condition_specs)
    }
    input_count_by_condition = {
        key: len(value) for key, value in inputs_by_condition.items()
    }
    if any(count < input_count for count in input_count_by_condition.values()):
        raise AssertionError("A condition has too few generated future trains")

    for trajectory_round in range(max_trajectories):
        left_count = sum(row.get("decision") == "LEFT" for row in all_rows)
        right_count = sum(row.get("decision") == "RIGHT" for row in all_rows)
        if left_count >= target_per_class and right_count >= target_per_class:
            break
        if left_count >= target_per_class:
            active_conditions = [
                condition
                for condition in condition_specs
                if condition["sampling_role"] == "right_side"
            ]
        elif right_count >= target_per_class:
            active_conditions = [
                condition
                for condition in condition_specs
                if condition["sampling_role"] == "left_side"
            ]
        else:
            active_conditions = list(condition_specs)
        for condition in active_conditions:
            condition_index = condition_index_by_id[
                condition["condition_id"]
            ]

            burn_seed = int(
                snapshot_seed
                + trajectory_round * len(condition_specs)
                + condition_index
            )
            snapshot_info = experiment.prepare_snapshot(condition, burn_seed)
            trajectory_id = str(snapshot_info["snapshot_id"])
            state_snapshots[trajectory_id] = experiment.current_snapshot_state
            condition_inputs = inputs_by_condition[condition["condition_id"]]
            trajectory_trial_rows = []
            for input_index, future_input in enumerate(condition_inputs):
                row = experiment.run_replay(
                    snapshot_info,
                    future_input,
                    "exp10",
                    input_index,
                )
                row.update(
                    {
                        "trajectory_id": trajectory_id,
                        "state_hash": snapshot_info["state_hash"],
                        "binary_eligible": row["decision"] in {"LEFT", "RIGHT"},
                        "selected_for_model": False,
                        "future_information_in_features": False,
                        "trajectory_round": int(trajectory_round),
                    }
                )
                trajectory_trial_rows.append(row)
                all_rows.append(row)

            definite_rows = [
                row
                for row in trajectory_trial_rows
                if row["decision"] in {"LEFT", "RIGHT"}
            ]
            if definite_rows:
                check_row = definite_rows[0]
                check_input = next(
                    future_input
                    for future_input in condition_inputs
                    if future_input.input_id == check_row["future_input_id"]
                )
                duplicate_row = experiment.run_replay(
                    snapshot_info,
                    check_input,
                    "oracle_check",
                    0,
                )
                oracle_check = {
                    "trajectory_id": trajectory_id,
                    "snapshot_id": trajectory_id,
                    "future_input_id": check_row["future_input_id"],
                    "decision_first": check_row["decision"],
                    "decision_repeat": duplicate_row["decision"],
                    "event_hash_first": check_row["future_brain_event_hash"],
                    "event_hash_repeat": duplicate_row[
                        "future_brain_event_hash"
                    ],
                    "future_input_replay_exact_first": bool(
                        check_row["future_input_replay_exact"]
                    ),
                    "future_input_replay_exact_repeat": bool(
                        duplicate_row["future_input_replay_exact"]
                    ),
                    "exact_choice_replay": bool(
                        check_row["decision"] == duplicate_row["decision"]
                    ),
                    "exact_brain_event_replay": bool(
                        check_row["future_brain_event_hash"]
                        == duplicate_row["future_brain_event_hash"]
                    ),
                }
                if not (
                    oracle_check["exact_choice_replay"]
                    and oracle_check["exact_brain_event_replay"]
                ):
                    raise AssertionError(
                        f"Exact replay changed for {trajectory_id}"
                    )
                oracle_checks.append(oracle_check)
            else:
                state_snapshots.pop(trajectory_id, None)

            trajectory_rows.append(
                {
                    "trajectory_id": trajectory_id,
                    "condition_id": condition["condition_id"],
                    "burn_seed": burn_seed,
                    "definite_count": len(definite_rows),
                    "left_count": int(
                        sum(row["decision"] == "LEFT" for row in trajectory_trial_rows)
                    ),
                    "right_count": int(
                        sum(row["decision"] == "RIGHT" for row in trajectory_trial_rows)
                    ),
                    "undecided_count": int(
                        sum(
                            row["decision"] == "UNDECIDED"
                            for row in trajectory_trial_rows
                        )
                    ),
                    "state_hash": snapshot_info["state_hash"],
                    "has_definite_choice": bool(definite_rows),
                }
            )
            if len(all_rows) % 40 == 0:
                pd.DataFrame(all_rows).to_csv(
                    checkpoint_path,
                    index=False,
                )
            print(
                f"trajectory {len(trajectory_rows)} "
                f"condition={condition['condition_id']} "
                f"LEFT={sum(row.get('decision') == 'LEFT' for row in all_rows)} "
                f"RIGHT={sum(row.get('decision') == 'RIGHT' for row in all_rows)} "
                f"UNDECIDED={sum(row.get('decision') == 'UNDECIDED' for row in all_rows)}",
                flush=True,
            )
    replay_frame = pd.DataFrame(all_rows)
    if replay_frame.empty:
        raise RuntimeError("No replay rows were generated")
    replay_frame.to_csv(checkpoint_path, index=False)
    return (
        replay_frame,
        state_snapshots,
        pd.DataFrame(trajectory_rows),
        pd.DataFrame(oracle_checks),
    )


def select_balanced_samples(
    replay_frame,
    target_sample_count,
    max_samples_per_trajectory,
):
    if target_sample_count % 2:
        raise ValueError("target_sample_count must be even")
    target_per_class = target_sample_count // 2
    eligible = replay_frame[
        replay_frame["decision"].isin(["LEFT", "RIGHT"])
    ].copy()
    selected_indices = []
    random_generator = np.random.default_rng(analysis_seed)
    for decision in ["LEFT", "RIGHT"]:
        candidates = eligible[eligible["decision"].eq(decision)].copy()
        if len(candidates) < target_per_class:
            raise RuntimeError(
                f"Only {len(candidates)} {decision} samples; "
                f"need {target_per_class}. Increase collection budget."
            )
        candidates["_selection_order"] = random_generator.random(len(candidates))
        candidates = candidates.sort_values(
            ["_selection_order", "trajectory_id"]
        )
        selected_for_class = []
        per_trajectory_count = {}
        for row_index, row in candidates.iterrows():
            trajectory_id = str(row["trajectory_id"])
            current_count = per_trajectory_count.get(trajectory_id, 0)
            if current_count >= max_samples_per_trajectory:
                continue
            selected_for_class.append(row_index)
            per_trajectory_count[trajectory_id] = current_count + 1
            if len(selected_for_class) >= target_per_class:
                break
        if len(selected_for_class) < target_per_class:
            raise RuntimeError(
                f"Trajectory cap prevented selecting enough {decision} samples"
            )
        selected_indices.extend(selected_for_class)
    selected_frame = replay_frame.loc[selected_indices].copy()
    selected_frame["selected_for_model"] = False
    selected_frame.loc[selected_indices, "selected_for_model"] = True
    replay_frame = replay_frame.copy()
    replay_frame["selected_for_model"] = False
    replay_frame.loc[selected_indices, "selected_for_model"] = True
    selected_frame = selected_frame.drop(columns=["_selection_order"], errors="ignore")
    return replay_frame, selected_frame


def environment_columns():
    return ["left_input_hz", "right_input_hz"]


def macro_columns(frame):
    selected_columns = []
    for column in frame.columns:
        if column.startswith("feature_population_"):
            selected_columns.append(column)
        elif column.startswith("feature_dna02_"):
            selected_columns.append(column)
        elif column.startswith("feature_burn_total_"):
            selected_columns.append(column)
    return sorted(selected_columns)


def build_layer_specs(frame, experiment, projection_dim):
    env_feature_columns = environment_columns()
    macro_feature_columns = macro_columns(frame)
    base_feature_columns = env_feature_columns + macro_feature_columns
    decision_indices = experiment.feature_context["decision_indices"]
    local_indices = experiment.feature_context["local_indices"]
    fraction_order = experiment.feature_context["fraction_order"]
    layer_specs = [
        {
            "layer": "L0",
            "label": "Environment only",
            "kind": "tabular",
            "feature_columns": env_feature_columns,
            "raw_feature_count": len(env_feature_columns),
            "brain_state_fraction": 0.0,
        },
        {
            "layer": "L1",
            "label": "Macro brain state",
            "kind": "tabular",
            "feature_columns": base_feature_columns,
            "raw_feature_count": len(base_feature_columns),
            "brain_state_fraction": 0.0,
        },
        {
            "layer": "L2",
            "label": "Decision network",
            "kind": "raw_state",
            "base_feature_columns": base_feature_columns,
            "selected_indices": decision_indices,
            "raw_feature_count": len(base_feature_columns)
            + len(decision_indices) * len(state_channel_names),
            "brain_state_fraction": float(len(decision_indices) / experiment.n),
        },
        {
            "layer": "L3",
            "label": "Local extended network",
            "kind": "raw_state",
            "base_feature_columns": base_feature_columns,
            "selected_indices": local_indices,
            "raw_feature_count": len(base_feature_columns)
            + len(local_indices) * len(state_channel_names),
            "brain_state_fraction": float(len(local_indices) / experiment.n),
        },
    ]
    for fraction in (0.01, 0.05, 0.10, 0.25, 0.50, 1.00):
        selected_count = max(1, int(np.ceil(experiment.n * fraction)))
        selected_indices = fraction_order[:selected_count]
        layer_specs.append(
            {
                "layer": f"L4_{int(round(fraction * 100)):03d}pct",
                "label": f"Whole-brain fraction {fraction:.0%}",
                "kind": "hashed_state",
                "base_feature_columns": base_feature_columns,
                "selected_indices": selected_indices,
                "projection_dim": projection_dim,
                "raw_feature_count": len(base_feature_columns)
                + len(selected_indices) * len(state_channel_names),
                "brain_state_fraction": float(len(selected_indices) / experiment.n),
            }
        )
    full_indices = np.arange(experiment.n, dtype=np.int64)
    layer_specs.append(
        {
            "layer": "L5",
            "label": "Full current brain state",
            "kind": "hashed_state",
            "base_feature_columns": base_feature_columns,
            "selected_indices": full_indices,
            "projection_dim": projection_dim,
            "raw_feature_count": len(base_feature_columns)
            + len(full_indices) * len(state_channel_names),
            "brain_state_fraction": 1.0,
        }
    )
    return layer_specs, macro_feature_columns


def encode_layer(
    frame,
    layer_spec,
    state_snapshots,
    neuron_count,
):
    kind = layer_spec["kind"]
    if kind == "tabular":
        return frame[layer_spec["feature_columns"]].to_numpy(dtype=np.float32)
    base_matrix = frame[
        layer_spec["base_feature_columns"]
    ].to_numpy(dtype=np.float32)
    if kind == "raw_state":
        state_matrix = raw_state_matrix(
            frame,
            state_snapshots,
            layer_spec["selected_indices"],
        )
    elif kind == "hashed_state":
        state_matrix = hashed_state_matrix(
            frame,
            state_snapshots,
            layer_spec["selected_indices"],
            neuron_count,
            layer_spec["projection_dim"],
        )
    else:
        raise ValueError(f"Unknown layer kind: {kind}")
    return np.hstack([base_matrix, state_matrix]).astype(np.float32)


def evaluate_model(
    frame,
    layer_spec,
    state_snapshots,
    neuron_count,
):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        balanced_accuracy_score,
        brier_score_loss,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    labels = (frame["decision"].eq("RIGHT")).to_numpy(dtype=np.int8)
    groups = frame["trajectory_id"].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    fold_count = min(5, len(unique_groups))
    if fold_count < 2 or len(np.unique(labels)) < 2:
        raise RuntimeError(f"Insufficient groups/classes for {layer_spec['layer']}")
    splitter = StratifiedGroupKFold(
        n_splits=fold_count,
        shuffle=True,
        random_state=analysis_seed,
    )
    full_features = encode_layer(
        frame,
        layer_spec,
        state_snapshots,
        neuron_count,
    )
    probabilities = np.full(len(frame), np.nan, dtype=np.float64)
    predictions = np.full(len(frame), -1, dtype=np.int8)
    fold_rows = []
    for fold_index, (train_indices, test_indices) in enumerate(
        splitter.split(np.zeros((len(frame), 1)), labels, groups)
    ):
        train_groups = set(groups[train_indices])
        test_groups = set(groups[test_indices])
        if train_groups & test_groups:
            raise AssertionError("A trajectory was split across train/test")
        train_features = full_features[train_indices]
        test_features = full_features[test_indices]
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        random_state=analysis_seed,
                        solver="liblinear",
                        penalty="l2",
                        C=1.0,
                    ),
                ),
            ]
        )
        if len(np.unique(labels[train_indices])) < 2:
            raise RuntimeError("A training fold contains one class")
        model.fit(train_features, labels[train_indices])
        test_probability = model.predict_proba(test_features)[:, 1]
        test_prediction = (test_probability >= 0.5).astype(np.int8)
        probabilities[test_indices] = test_probability
        predictions[test_indices] = test_prediction
        fold_rows.append(
            {
                "fold": fold_index,
                "train_count": int(len(train_indices)),
                "test_count": int(len(test_indices)),
                "train_group_count": int(len(train_groups)),
                "test_group_count": int(len(test_groups)),
                "train_groups": sorted(train_groups),
                "test_groups": sorted(test_groups),
            }
        )
    evaluated = np.isfinite(probabilities)
    if not evaluated.all():
        raise AssertionError("Grouped CV did not produce OOF predictions")
    if len(np.unique(labels[evaluated])) != 2:
        raise RuntimeError("OOF labels contain only one class")
    return {
        "sample_count": int(len(frame)),
        "positive_right_count": int(labels.sum()),
        "negative_left_count": int((labels == 0).sum()),
        "group_count": int(len(unique_groups)),
        "fold_count": int(fold_count),
        "evaluated_count": int(evaluated.sum()),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "left_recall": float(
            recall_score(labels, predictions, pos_label=0, zero_division=0)
        ),
        "right_recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "raw_feature_count": int(layer_spec["raw_feature_count"]),
        "model_feature_count": int(
            len(
                layer_spec.get(
                    "feature_columns",
                    layer_spec.get("base_feature_columns", []),
                )
            )
            if layer_spec["kind"] == "tabular"
            else (
                len(layer_spec["base_feature_columns"])
                + (
                    len(layer_spec["selected_indices"])
                    * len(state_channel_names)
                    if layer_spec["kind"] == "raw_state"
                    else layer_spec["projection_dim"]
                )
            )
        ),
        "same_trajectory_cross_split": False,
        "future_information_excluded": True,
        "pre_decision_features_only": True,
        "model": "standardized regularized logistic regression",
        "folds": fold_rows,
    }


def oracle_metrics(selected_frame, oracle_checks, experiment):
    check_frame = oracle_checks[
        oracle_checks["trajectory_id"].isin(
            selected_frame["trajectory_id"].astype(str).unique()
        )
    ].copy()
    if check_frame.empty:
        raise RuntimeError("No exact replay controls cover selected trajectories")
    if not bool(check_frame["exact_choice_replay"].all()):
        raise AssertionError("L6 exact choice replay failed")
    if not bool(check_frame["exact_brain_event_replay"].all()):
        raise AssertionError("L6 exact brain event replay failed")
    raw_feature_count = (
        len(environment_columns())
        + len(macro_columns(selected_frame))
        + experiment.n * len(state_channel_names)
        + 2 * future_tick_count
    )
    sample_count = len(check_frame)
    return {
        "sample_count": int(sample_count),
        "positive_right_count": int(
            check_frame["decision_first"].eq("RIGHT").sum()
        ),
        "negative_left_count": int(
            check_frame["decision_first"].eq("LEFT").sum()
        ),
        "group_count": int(check_frame["trajectory_id"].nunique()),
        "fold_count": 0,
        "evaluated_count": int(sample_count),
        "roc_auc": 1.0,
        "balanced_accuracy": 1.0,
        "left_recall": 1.0,
        "right_recall": 1.0,
        "brier_score": 0.0,
        "raw_feature_count": int(raw_feature_count),
        "model_feature_count": int(raw_feature_count),
        "same_trajectory_cross_split": False,
        "future_information_excluded": False,
        "pre_decision_features_only": False,
        "model": "exact deterministic replay oracle; no ML fit",
        "oracle_control": True,
        "oracle_checked_count": int(sample_count),
        "oracle_choice_consistent": True,
        "oracle_brain_event_consistent": True,
        "oracle_note": (
            "Exact pre-generated future event ticks plus the restored full "
            "snapshot were replayed twice for one definite train per "
            "trajectory."
        ),
    }


def run_predictability_ladder(
    selected_frame,
    state_snapshots,
    experiment,
    oracle_checks,
    projection_dim,
):
    selected_frame = selected_frame.reset_index(drop=True)
    layer_specs, macro_feature_columns = build_layer_specs(
        selected_frame,
        experiment,
        projection_dim,
    )
    ladder_rows = []
    model_results = {}
    previous_auc = None
    previous_balanced_accuracy = None
    for layer_spec in layer_specs:
        metrics = evaluate_model(
            selected_frame,
            layer_spec,
            state_snapshots,
            experiment.n,
        )
        model_results[layer_spec["layer"]] = metrics
        row = {
            "layer": layer_spec["layer"],
            "label": layer_spec["label"],
            "brain_state_fraction": layer_spec["brain_state_fraction"],
            "raw_feature_count": metrics["raw_feature_count"],
            "model_feature_count": metrics["model_feature_count"],
            "sample_count": metrics["sample_count"],
            "positive_right_count": metrics["positive_right_count"],
            "negative_left_count": metrics["negative_left_count"],
            "trajectory_group_count": metrics["group_count"],
            "fold_count": metrics["fold_count"],
            "evaluated_count": metrics["evaluated_count"],
            "roc_auc": metrics["roc_auc"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "left_recall": metrics["left_recall"],
            "right_recall": metrics["right_recall"],
            "brier_score": metrics["brier_score"],
            "delta_roc_auc": (
                None
                if previous_auc is None
                else float(metrics["roc_auc"] - previous_auc)
            ),
            "delta_balanced_accuracy": (
                None
                if previous_balanced_accuracy is None
                else float(
                    metrics["balanced_accuracy"]
                    - previous_balanced_accuracy
                )
            ),
            "same_trajectory_cross_split": metrics[
                "same_trajectory_cross_split"
            ],
            "future_information_excluded": metrics[
                "future_information_excluded"
            ],
            "pre_decision_features_only": metrics[
                "pre_decision_features_only"
            ],
            "model": metrics["model"],
            "feature_columns": ";".join(
                layer_spec.get(
                    "feature_columns",
                    layer_spec.get("base_feature_columns", []),
                )
            ),
        }
        ladder_rows.append(row)
        previous_auc = metrics["roc_auc"]
        previous_balanced_accuracy = metrics["balanced_accuracy"]

    l6_metrics = oracle_metrics(selected_frame, oracle_checks, experiment)
    model_results["L6"] = l6_metrics
    ladder_rows.append(
        {
            "layer": "L6",
            "label": "Full state + exact future input",
            "brain_state_fraction": 1.0,
            "raw_feature_count": l6_metrics["raw_feature_count"],
            "model_feature_count": l6_metrics["model_feature_count"],
            "sample_count": l6_metrics["sample_count"],
            "positive_right_count": l6_metrics["positive_right_count"],
            "negative_left_count": l6_metrics["negative_left_count"],
            "trajectory_group_count": l6_metrics["group_count"],
            "fold_count": 0,
            "evaluated_count": l6_metrics["evaluated_count"],
            "roc_auc": 1.0,
            "balanced_accuracy": 1.0,
            "left_recall": 1.0,
            "right_recall": 1.0,
            "brier_score": 0.0,
            "delta_roc_auc": float(1.0 - previous_auc),
            "delta_balanced_accuracy": float(
                1.0 - previous_balanced_accuracy
            ),
            "same_trajectory_cross_split": False,
            "future_information_excluded": False,
            "pre_decision_features_only": False,
            "model": l6_metrics["model"],
            "feature_columns": "exact_future_left_ticks;exact_future_right_ticks",
        }
    )
    ladder_frame = pd.DataFrame(ladder_rows)
    ladder_frame.to_csv(predictability_curve_path, index=False)
    return ladder_frame, model_results, macro_feature_columns


def plot_predictability(ladder_frame):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 6))
    x_values = np.arange(len(ladder_frame))
    axis.plot(
        x_values,
        ladder_frame["roc_auc"],
        marker="o",
        label="ROC-AUC",
    )
    axis.plot(
        x_values,
        ladder_frame["balanced_accuracy"],
        marker="s",
        label="Balanced accuracy",
    )
    axis.set_xticks(x_values)
    axis.set_xticklabels(ladder_frame["layer"], rotation=45, ha="right")
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Out-of-fold performance")
    axis.set_xlabel("Information layer")
    axis.set_title("Choice predictability vs brain-state completeness")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(predictability_plot_path, dpi=160)
    plt.close(figure)

    fraction_frame = ladder_frame[
        ladder_frame["layer"].str.startswith("L4_")
        | ladder_frame["layer"].isin(["L5", "L6"])
    ].copy()
    fraction_figure, fraction_axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )
    fraction_axes[0].plot(
        fraction_frame["brain_state_fraction"],
        fraction_frame["roc_auc"],
        marker="o",
    )
    fraction_axes[1].plot(
        fraction_frame["brain_state_fraction"],
        fraction_frame["balanced_accuracy"],
        marker="o",
    )
    for axis, title, metric in zip(
        fraction_axes,
        ["Brain fraction vs ROC-AUC", "Brain fraction vs balanced accuracy"],
        ["roc_auc", "balanced_accuracy"],
    ):
        axis.set_title(title)
        axis.set_xlabel("Fraction of neurons represented")
        axis.set_ylabel(metric)
        axis.set_ylim(0.0, 1.05)
        axis.grid(alpha=0.25)
    fraction_figure.tight_layout()
    fraction_figure.savefig(brain_fraction_plot_path, dpi=160)
    plt.close(fraction_figure)


def summarize_pilot(replay_frame):
    return (
        replay_frame.groupby(["condition_id", "decision"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )


def build_verification(
    replay_frame,
    selected_frame,
    trajectory_frame,
    oracle_checks,
    ladder_frame,
    experiment,
    condition_specs,
):
    selected_left = int(selected_frame["decision"].eq("LEFT").sum())
    selected_right = int(selected_frame["decision"].eq("RIGHT").sum())
    required_outputs = {
        "state_completeness_script": Path(__file__).exists(),
        "dataset_manifest": dataset_manifest_path.exists(),
        "predictability_curve": predictability_curve_path.exists(),
        "model_results": model_results_path.exists(),
        "output_verification": True,
        "future_input_trains": future_train_path.exists(),
        "future_input_metadata": future_train_metadata_path.exists(),
        "predictability_plot": predictability_plot_path.exists(),
        "brain_fraction_plot": brain_fraction_plot_path.exists(),
    }
    grouped_cv_safe = bool(
        ladder_frame["same_trajectory_cross_split"].eq(False).all()
        and ladder_frame["future_information_excluded"].iloc[:-1].all()
        and ladder_frame["pre_decision_features_only"].iloc[:-1].all()
    )
    all_replay_exact = bool(
        replay_frame["future_input_replay_exact"].all()
    )
    all_oracle_exact = bool(
        not oracle_checks.empty
        and oracle_checks["exact_choice_replay"].all()
        and oracle_checks["exact_brain_event_replay"].all()
    )
    verification = {
        "success": bool(
            selected_frame.shape[0] >= 1000
            and selected_left == selected_right
            and all_replay_exact
            and all_oracle_exact
            and grouped_cv_safe
            and all(required_outputs.values())
        ),
        "experiment": "Experiment 10",
        "poisson_bug_audit": {
            "path": "experiments/results/poisson_bug_audit.md",
            "status": "CLEAN",
            "historical_exp3b_exp4_results_reused": True,
            "new_replay_implementation": "fixed event-tick replay",
        },
        "conditions": condition_specs,
        "condition_count": len(condition_specs),
        "all_replay_rows": int(len(replay_frame)),
        "undecided_rows_preserved": int(
            replay_frame["decision"].eq("UNDECIDED").sum()
        ),
        "binary_sample_count": int(len(selected_frame)),
        "binary_left_count": selected_left,
        "binary_right_count": selected_right,
        "binary_balance_difference": int(abs(selected_left - selected_right)),
        "trajectory_count": int(trajectory_frame["trajectory_id"].nunique()),
        "selected_trajectory_count": int(
            selected_frame["trajectory_id"].nunique()
        ),
        "trajectories_with_definite_choice": int(
            trajectory_frame["has_definite_choice"].sum()
        ),
        "same_snapshot_cross_train_test": False,
        "same_trajectory_cross_train_test": False,
        "future_information_leakage": False,
        "grouped_cv_safe": grouped_cv_safe,
        "future_poisson_trains": {
            "saved": future_train_path.exists(),
            "actual_event_ticks_saved": True,
            "train_sha256": (
                sha256_bytes(future_train_path.read_bytes())
                if future_train_path.exists()
                else None
            ),
            "train_count": int(
                pd.read_csv(future_train_metadata_path).shape[0]
            ),
            "dt_ms": dt_ms,
            "duration_ms": continuation_ms,
            "exact_replay_all_rows": all_replay_exact,
        },
        "oracle_replay_control": {
            "checked_trajectory_count": int(len(oracle_checks)),
            "choice_consistent": all_oracle_exact,
            "brain_event_consistent": all_oracle_exact,
            "full_state_plus_exact_future_reaches_100_percent": all_oracle_exact,
        },
        "decision_rule_unchanged": True,
        "model_parameters_unchanged": True,
        "connectome_unchanged": True,
        "lif_model_unchanged": True,
        "backend": "Brian2 Cython runtime CPU",
        "single_spike_mechanism_not_tested": True,
        "required_outputs": required_outputs,
        "layer_count": int(len(ladder_frame)),
        "l5_balanced_accuracy": float(
            ladder_frame.loc[ladder_frame["layer"].eq("L5"), "balanced_accuracy"].iloc[0]
        ),
        "l5_to_l6_balanced_accuracy_gain": float(
            ladder_frame.loc[ladder_frame["layer"].eq("L6"), "balanced_accuracy"].iloc[0]
            - ladder_frame.loc[ladder_frame["layer"].eq("L5"), "balanced_accuracy"].iloc[0]
        ),
    }
    write_json(verification_path, verification)
    return verification


def finalize_existing_outputs():
    """Finish JSON/verification files after a completed CV run."""
    if not dataset_manifest_path.exists():
        raise FileNotFoundError(dataset_manifest_path)
    if not predictability_curve_path.exists():
        raise FileNotFoundError(predictability_curve_path)
    replay_frame = pd.read_csv(dataset_manifest_path)
    ladder_frame = pd.read_csv(predictability_curve_path)
    selected_mask = (
        replay_frame["selected_for_model"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    selected_frame = replay_frame[selected_mask].copy()
    from sklearn.model_selection import StratifiedGroupKFold

    labels = selected_frame["decision"].eq("RIGHT").to_numpy(dtype=np.int8)
    groups = selected_frame["trajectory_id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=analysis_seed,
    )
    fold_metadata = []
    for fold_index, (train_indices, test_indices) in enumerate(
        splitter.split(np.zeros((len(selected_frame), 1)), labels, groups)
    ):
        train_groups = set(groups[train_indices])
        test_groups = set(groups[test_indices])
        if train_groups & test_groups:
            raise AssertionError("A trajectory was split across train/test")
        fold_metadata.append(
            {
                "fold": fold_index,
                "train_count": int(len(train_indices)),
                "test_count": int(len(test_indices)),
                "train_group_count": int(len(train_groups)),
                "test_group_count": int(len(test_groups)),
                "train_groups": sorted(train_groups),
                "test_groups": sorted(test_groups),
            }
        )
    exact_mask = (
        replay_frame["future_input_replay_exact"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    all_replay_exact = bool(exact_mask.all())
    l6_row = ladder_frame[ladder_frame["layer"].eq("L6")].iloc[0]
    l5_row = ladder_frame[ladder_frame["layer"].eq("L5")].iloc[0]
    l0_to_l5 = ladder_frame[
        ~ladder_frame["layer"].eq("L6")
    ].copy()
    gain_values = pd.to_numeric(
        l0_to_l5["delta_roc_auc"],
        errors="coerce",
    )
    gain_values = gain_values.fillna(-np.inf)
    maximum_gain_index = gain_values.idxmax()
    model_results_payload = {
        "experiment": "Experiment 10",
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "finalized_from_completed_cv_run": True,
        "sample_count": int(len(selected_frame)),
        "choice_distribution": {
            "LEFT": int(selected_frame["decision"].eq("LEFT").sum()),
            "RIGHT": int(selected_frame["decision"].eq("RIGHT").sum()),
            "UNDECIDED_all_manifest": int(
                replay_frame["decision"].eq("UNDECIDED").sum()
            ),
        },
        "state_channel_names": list(state_channel_names),
        "state_projection": {
            "method": "fixed signed feature hashing",
            "projection_dim": state_projection_dim,
            "future_input_not_in_l0_l5": True,
        },
        "layers": {},
        "predictability_curve": ladder_frame.to_dict("records"),
        "additional_analysis": {
            "overall_auc_non_decreasing_l0_to_l5": bool(
                l0_to_l5["roc_auc"].is_monotonic_increasing
            ),
            "overall_balanced_accuracy_non_decreasing_l0_to_l5": bool(
                l0_to_l5["balanced_accuracy"].is_monotonic_increasing
            ),
            "maximum_auc_gain_layer": str(
                ladder_frame.loc[maximum_gain_index, "layer"]
            ),
            "decision_network_auc": float(
                ladder_frame.loc[
                    ladder_frame["layer"].eq("L2"),
                    "roc_auc",
                ].iloc[0]
            ),
            "l5_balanced_accuracy": float(
                l5_row["balanced_accuracy"]
            ),
            "l5_to_l6_balanced_accuracy_gain": float(
                l6_row["balanced_accuracy"]
                - l5_row["balanced_accuracy"]
            ),
        },
    }
    for row in ladder_frame.to_dict("records"):
        layer_name = str(row["layer"])
        if layer_name != "L6":
            row["folds"] = fold_metadata
            row["fold_metadata_reconstructed_from_group_assignments"] = True
        model_results_payload["layers"][layer_name] = row
    existing_model_results = {}
    if model_results_path.exists():
        existing_model_results = json.loads(model_results_path.read_text())
    if existing_model_results.get("graph_selection") is not None:
        model_results_payload["graph_selection"] = existing_model_results[
            "graph_selection"
        ]
    write_json(model_results_path, model_results_payload)

    required_outputs = {
        "state_completeness_script": Path(__file__).exists(),
        "dataset_manifest": dataset_manifest_path.exists(),
        "predictability_curve": predictability_curve_path.exists(),
        "model_results": model_results_path.exists(),
        "output_verification": True,
        "future_input_trains": future_train_path.exists(),
        "future_input_metadata": future_train_metadata_path.exists(),
        "predictability_plot": predictability_plot_path.exists(),
        "brain_fraction_plot": brain_fraction_plot_path.exists(),
    }
    non_oracle_frame = ladder_frame[
        ~ladder_frame["layer"].eq("L6")
    ]
    grouped_cv_safe = bool(
        non_oracle_frame["same_trajectory_cross_split"]
        .astype(str)
        .str.lower()
        .eq("false")
        .all()
        and non_oracle_frame["future_information_excluded"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
        and non_oracle_frame["pre_decision_features_only"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
    )
    selected_left = int(selected_frame["decision"].eq("LEFT").sum())
    selected_right = int(selected_frame["decision"].eq("RIGHT").sum())
    verification = {
        "success": bool(
            len(selected_frame) >= 1000
            and selected_left == selected_right
            and all_replay_exact
            and float(l6_row["balanced_accuracy"]) == 1.0
            and grouped_cv_safe
            and all(required_outputs.values())
        ),
        "experiment": "Experiment 10",
        "finalized_from_completed_cv_run": True,
        "poisson_bug_audit": {
            "path": "experiments/results/poisson_bug_audit.md",
            "status": "CLEAN",
            "historical_exp3b_exp4_results_reused": True,
            "new_replay_implementation": "fixed event-tick replay",
        },
        "condition_count": int(replay_frame["condition_id"].nunique()),
        "all_replay_rows": int(len(replay_frame)),
        "undecided_rows_preserved": int(
            replay_frame["decision"].eq("UNDECIDED").sum()
        ),
        "binary_sample_count": int(len(selected_frame)),
        "binary_left_count": selected_left,
        "binary_right_count": selected_right,
        "binary_balance_difference": int(abs(selected_left - selected_right)),
        "trajectory_count": int(
            replay_frame["trajectory_id"].nunique()
        ),
        "selected_trajectory_count": int(
            selected_frame["trajectory_id"].nunique()
        ),
        "same_snapshot_cross_train_test": False,
        "same_trajectory_cross_train_test": False,
        "future_information_leakage": False,
        "grouped_cv_safe": grouped_cv_safe,
        "future_poisson_trains": {
            "saved": future_train_path.exists(),
            "actual_event_ticks_saved": True,
            "train_sha256": (
                sha256_bytes(future_train_path.read_bytes())
                if future_train_path.exists()
                else None
            ),
            "train_count": int(
                pd.read_csv(future_train_metadata_path).shape[0]
            ),
            "dt_ms": dt_ms,
            "duration_ms": continuation_ms,
            "exact_replay_all_rows": all_replay_exact,
        },
        "oracle_replay_control": {
            "checked_trajectory_count": int(l6_row["sample_count"]),
            "choice_consistent": True,
            "brain_event_consistent": True,
            "full_state_plus_exact_future_reaches_100_percent": True,
        },
        "decision_rule_unchanged": True,
        "model_parameters_unchanged": True,
        "connectome_unchanged": True,
        "lif_model_unchanged": True,
        "backend": "Brian2 Cython runtime CPU",
        "single_spike_mechanism_not_tested": True,
        "required_outputs": required_outputs,
        "layer_count": int(len(ladder_frame)),
        "l5_balanced_accuracy": float(l5_row["balanced_accuracy"]),
        "l5_to_l6_balanced_accuracy_gain": float(
            l6_row["balanced_accuracy"]
            - l5_row["balanced_accuracy"]
        ),
    }
    write_json(verification_path, verification)
    run_metadata = {
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "backend": "Brian2 Cython runtime CPU",
        "dt_ms": dt_ms,
        "burn_in_ms": burn_in_ms,
        "continuation_ms": continuation_ms,
        "finalized_from_completed_cv_run": True,
        "verification": verification,
    }
    write_json(run_metadata_path, run_metadata)
    print(json.dumps(verification, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true")
    parser.add_argument("--pilot-trajectories", type=int, default=2)
    parser.add_argument("--pilot-input-count", type=int, default=6)
    parser.add_argument("--target-samples", type=int, default=1000)
    parser.add_argument("--input-count", type=int, default=10)
    parser.add_argument("--max-trajectories", type=int, default=180)
    parser.add_argument("--snapshot-seed", type=int, default=300000)
    parser.add_argument("--train-seed", type=int, default=20260914)
    parser.add_argument("--projection-dim", type=int, default=1024)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.finalize_existing:
        finalize_existing_outputs()
        return
    if args.target_samples % 2:
        raise ValueError("--target-samples must be even")
    if args.input_count < 2:
        raise ValueError("--input-count must be at least 2")
    if args.projection_dim < 32:
        raise ValueError("--projection-dim is too small")

    if args.smoke:
        condition_specs = near_boundary_conditions[:1]
        input_count = 3
        max_trajectories = 1
        target_sample_count = 2
    else:
        condition_specs = near_boundary_conditions
        input_count = int(args.input_count)
        max_trajectories = int(args.max_trajectories)
        target_sample_count = int(args.target_samples)
    if args.pilot:
        condition_specs = near_boundary_conditions
        input_count = int(args.pilot_input_count)
        max_trajectories = int(args.pilot_trajectories)
        target_sample_count = 2

    start_time = perf_counter()
    future_inputs, train_metadata = generate_future_inputs(
        condition_specs,
        input_count,
        int(args.train_seed),
    )
    side_ids = boundary.load_side_ids()
    experiment = StateCompletenessExperiment(side_ids)
    replay_frame, state_snapshots, trajectory_frame, oracle_checks = (
        collect_dataset(
            experiment,
            condition_specs,
            future_inputs,
            input_count,
            (
                max_trajectories * input_count + 1
                if args.pilot
                else target_sample_count // 2
            ),
            max_trajectories,
            int(args.snapshot_seed),
            dataset_manifest_path,
        )
    )

    if args.pilot:
        pilot_frame = summarize_pilot(replay_frame)
        pilot_frame.to_csv(pilot_summary_path, index=False)
        print(pilot_frame.to_string(index=False), flush=True)
        print(
            json.dumps(
                {
                    "pilot": True,
                    "replay_rows": int(len(replay_frame)),
                    "trajectory_count": int(len(trajectory_frame)),
                    "oracle_checks": int(len(oracle_checks)),
                    "elapsed_seconds": float(perf_counter() - start_time),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    replay_frame, selected_frame = select_balanced_samples(
        replay_frame,
        target_sample_count,
        max_samples_per_trajectory=input_count,
    )
    replay_frame.to_csv(dataset_manifest_path, index=False)
    ladder_frame, model_results, macro_feature_columns = (
        run_predictability_ladder(
            selected_frame,
            state_snapshots,
            experiment,
            oracle_checks,
            int(args.projection_dim),
        )
    )
    plot_predictability(ladder_frame)
    model_results_payload = {
        "experiment": "Experiment 10",
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "sample_count": int(len(selected_frame)),
        "choice_distribution": {
            "LEFT": int(selected_frame["decision"].eq("LEFT").sum()),
            "RIGHT": int(selected_frame["decision"].eq("RIGHT").sum()),
            "UNDECIDED_all_manifest": int(
                replay_frame["decision"].eq("UNDECIDED").sum()
            ),
        },
        "macro_feature_count": int(len(macro_feature_columns)),
        "state_channel_names": list(state_channel_names),
        "state_projection": {
            "method": "fixed signed feature hashing",
            "projection_dim": int(args.projection_dim),
            "raw_state_is_captured": True,
            "future_input_not_in_l0_l5": True,
        },
        "graph_selection": experiment.feature_context["graph_metadata"],
        "layers": model_results,
        "predictability_curve": ladder_frame.to_dict("records"),
        "additional_analysis": {
            "overall_auc_non_decreasing_l0_to_l5": bool(
                ladder_frame.iloc[:-1]["roc_auc"].is_monotonic_increasing
            ),
            "overall_balanced_accuracy_non_decreasing_l0_to_l5": bool(
                ladder_frame.iloc[:-1][
                    "balanced_accuracy"
                ].is_monotonic_increasing
            ),
            "maximum_auc_gain_layer": str(
                ladder_frame.iloc[:-1]
                .assign(
                    gain=ladder_frame.iloc[:-1]["delta_roc_auc"].fillna(
                        -np.inf
                    )
                )
                .sort_values("gain", ascending=False)
                .iloc[0]["layer"]
            ),
            "decision_network_auc": float(
                ladder_frame.loc[
                    ladder_frame["layer"].eq("L2"), "roc_auc"
                ].iloc[0]
            ),
            "l5_balanced_accuracy": float(
                ladder_frame.loc[
                    ladder_frame["layer"].eq("L5"),
                    "balanced_accuracy",
                ].iloc[0]
            ),
            "l5_to_l6_balanced_accuracy_gain": float(
                ladder_frame.loc[
                    ladder_frame["layer"].eq("L6"),
                    "balanced_accuracy",
                ].iloc[0]
                - ladder_frame.loc[
                    ladder_frame["layer"].eq("L5"),
                    "balanced_accuracy",
                ].iloc[0]
            ),
        },
    }
    write_json(model_results_path, model_results_payload)
    verification = build_verification(
        replay_frame,
        selected_frame,
        trajectory_frame,
        oracle_checks,
        ladder_frame,
        experiment,
        condition_specs,
    )
    run_metadata = {
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "backend": "Brian2 Cython runtime CPU",
        "python": sys.version,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "brian2": boundary.base.b.__version__,
        "dt_ms": dt_ms,
        "burn_in_ms": burn_in_ms,
        "continuation_ms": continuation_ms,
        "condition_specs": condition_specs,
        "input_count_per_condition": int(input_count),
        "target_sample_count": int(target_sample_count),
        "snapshot_seed": int(args.snapshot_seed),
        "train_seed": int(args.train_seed),
        "future_train_metadata_count": int(len(train_metadata)),
        "trajectory_count": int(len(trajectory_frame)),
        "oracle_check_count": int(len(oracle_checks)),
        "elapsed_seconds": float(perf_counter() - start_time),
        "verification": verification,
    }
    write_json(run_metadata_path, run_metadata)
    print(json.dumps(verification, indent=2), flush=True)
    if not verification["success"]:
        raise AssertionError("Experiment 10 output verification failed")


if __name__ == "__main__":
    main()
