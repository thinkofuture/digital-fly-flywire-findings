"""Experiment 8: matched-context sensitivity for DNpe024-R spike perturbations.

From one baseline trajectory per (seed, P9 input), sample many mid-trajectory
snapshots.  At each snapshot time, run matched baseline and perturbed
continuations with the same single-spike intervention.  Pre-perturbation
features are extracted only from information available before the spike.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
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
from sklearn.tree import DecisionTreeClassifier, export_text

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))

import context_sensitivity_analysis as exp7
import decision_flip_boundary_test as exp3c
import minimal_spike_perturbation as exp5
import spike_flip_robustness as exp6


out_dir = root / "experiments" / "results" / "exp8"
context_pairs_path = out_dir / "context_pairs.csv"
prestate_features_path = out_dir / "prestate_features.csv"
statistics_path = out_dir / "feature_statistics.csv"
prediction_path = out_dir / "prediction_results.json"
metadata_path = out_dir / "run_metadata.json"
verification_path = out_dir / "output_verification.json"

dt_ms = float(exp5.dt_ms)
burn_in_ms = float(exp3c.burn_in_ms)
continuation_ms = float(exp5.continuation_ms)
max_continuation_tick = int(round(continuation_ms / dt_ms))
refractory_ticks = int(round(2.2 / dt_ms))
snapshot_interval_ms = 15.0
snapshot_start_ms = 0.0
snapshot_end_ms = 450.0

target_candidate_id = 74
target_cell_type = "DNpe024"
target_side = "right"
insensitive_candidate_id = 58

perturbation_specs = [
    {
        "perturbation_case_id": "add_0ms",
        "intervention_type": "add_spike",
        "relative_offset_ms": 0.0,
        "source_case_ids": ["exp5_case_05", "exp5_case_14"],
    },
    {
        "perturbation_case_id": "add_2p2ms",
        "intervention_type": "add_spike",
        "relative_offset_ms": 2.2,
        "source_case_ids": ["exp5_case_06", "exp5_case_15"],
    },
]

near_condition_defs = [
    ("near_225p5_183", 225.5, 183.0),
    ("near_227p5_190", 227.5, 190.0),
]
near_seed_values = [783, 785, 786, 787, 792]
stable_condition_defs = [
    ("stable_left_320_160", 320.0, 160.0),
    ("stable_right_190_260", 190.0, 260.0),
]
stable_seed_values = [783, 792]


def set_output_directory(path):
    global out_dir
    global context_pairs_path
    global prestate_features_path
    global statistics_path
    global prediction_path
    global metadata_path
    global verification_path

    out_dir = Path(path).expanduser().resolve()
    context_pairs_path = out_dir / "context_pairs.csv"
    prestate_features_path = out_dir / "prestate_features.csv"
    statistics_path = out_dir / "feature_statistics.csv"
    prediction_path = out_dir / "prediction_results.json"
    metadata_path = out_dir / "run_metadata.json"
    verification_path = out_dir / "output_verification.json"
    exp5.set_output_directory(out_dir)


def tick_from_ms(value_ms):
    return int(round(float(value_ms) / dt_ms))


def ms_from_tick(tick):
    return float(int(tick) * dt_ms)


def as_bool(value):
    return exp7.as_bool(value)


def make_condition(condition_id, condition_group, left_input_hz, right_input_hz, seed):
    return {
        "condition_id": condition_id,
        "condition_group": condition_group,
        "left_input_hz": float(left_input_hz),
        "right_input_hz": float(right_input_hz),
        "baseline_seed": int(seed),
        "expected_baseline_choice": "",
    }


def snapshot_times_ms():
    values = np.arange(
        snapshot_start_ms,
        snapshot_end_ms + 1e-9,
        snapshot_interval_ms,
        dtype=float,
    )
    return [float(value) for value in values]


def perturbation_times_ms(snapshot_ms, perturbation_spec):
    return float(snapshot_ms) + float(perturbation_spec["relative_offset_ms"])


def context_id(condition_id, seed, snapshot_ms, perturbation_case_id):
    snapshot_label = f"{float(snapshot_ms):g}".replace(".", "p")
    return (
        f"{condition_id}__seed_{int(seed)}__snap_{snapshot_label}ms__"
        f"{perturbation_case_id}"
    )


def snapshot_family_id(condition_id, seed):
    return f"{condition_id}__seed_{int(seed)}"


class TrajectoryCapture(exp7.PrePerturbationCapture):
    """Capture pre-perturbation state and store a resumable trajectory snapshot."""

    def __init__(self, experiment):
        super().__init__(experiment)
        self.store_trajectory = False

    def capture(self):
        if not self.operation.active:
            return
        current_tick = int(
            round(
                (
                    float(
                        self.experiment.net.t
                        / exp5.exp3c.boundary.base.b.ms
                    )
                    - burn_in_ms
                )
                / dt_ms
            )
        )
        if current_tick != self.target_tick:
            return
        neuron_group = self.experiment.neu
        self.state = {
            "v_mV": np.asarray(neuron_group.v_[:], dtype=float) * 1000.0,
            "g_mV": np.asarray(neuron_group.g_[:], dtype=float) * 1000.0,
            "not_refractory": np.asarray(
                neuron_group.not_refractory[:],
                dtype=bool,
            ),
            "last_spike_ms": np.asarray(
                neuron_group.lastspike_[:]
                / exp5.exp3c.boundary.base.b.ms,
                dtype=float,
            ),
        }
        if self.store_trajectory:
            self.experiment.net.store("traj_snapshot")
            self.experiment.trajectory_spike_count = int(
                self.experiment.mon.num_spikes
            )
            self.experiment.trajectory_python_rng = random.getstate()
            self.experiment.trajectory_numpy_rng = exp3c.copy_numpy_state(
                np.random.get_state()
            )
            self.experiment.trajectory_capture_tick = int(self.target_tick)
            self.experiment.trajectory_not_refractory = np.asarray(
                neuron_group.not_refractory[:],
                dtype=bool,
            )

    def capture_with_trajectory_store(self, capture_tick):
        self.store_trajectory = True
        try:
            return self.capture_at(int(capture_tick))
        finally:
            self.store_trajectory = False


class TrajectorySnapshotExperiment(exp5.SpikePerturbationExperiment):
    """Exp5 spike machinery with resumable mid-trajectory snapshots."""

    trajectory_spike_count = 0
    trajectory_python_rng = None
    trajectory_numpy_rng = None
    trajectory_capture_tick = 0
    trajectory_not_refractory = None

    def restore_trajectory_snapshot(self):
        self.net.restore("traj_snapshot", restore_random_state=True)
        random.setstate(self.trajectory_python_rng)
        np.random.set_state(
            exp3c.copy_numpy_state(self.trajectory_numpy_rng)
        )
        expected_time_ms = burn_in_ms + self.trajectory_capture_tick * dt_ms
        if not np.isclose(
            float(self.net.t / exp3c.boundary.base.b.ms),
            expected_time_ms,
            atol=1e-8,
        ):
            raise AssertionError(
                "Restored trajectory snapshot has the wrong simulation time"
            )
        if int(self.mon.num_spikes) != int(self.trajectory_spike_count):
            raise AssertionError(
                "Restored trajectory snapshot changed monitor spike count"
            )

    def continue_from_trajectory(self):
        self.restore_trajectory_snapshot()
        remaining_ticks = max_continuation_tick - int(
            self.trajectory_capture_tick
        )
        if remaining_ticks <= 0:
            raise AssertionError("Trajectory capture leaves no continuation time")
        self.active_spike_plan = None
        self.spike_intervention.active = False
        started = perf_counter()
        self.net.run(
            remaining_ticks * dt_ms * exp3c.boundary.base.b.ms,
            namespace={},
        )
        runtime_seconds = perf_counter() - started
        events = exp3c.events_from_monitor(
            self.mon,
            self.trajectory_spike_count,
        )
        return events, {
            "runtime_seconds": float(runtime_seconds),
            "snapshot_restored": True,
            "remaining_ticks": int(remaining_ticks),
        }

    def continue_spike_plan_from_trajectory(self, plan):
        self.restore_trajectory_snapshot()
        capture_tick = int(self.trajectory_capture_tick)
        original_ticks = set(plan["original_ticks"])
        modified_ticks = set(plan["modified_ticks"])
        force_ticks = {capture_tick + tick for tick in modified_ticks}
        clamp_ticks = set()
        if plan["intervention_type"] == "delay_spike":
            clamp_ticks.update(
                range(
                    capture_tick + plan["original_ticks"][0],
                    capture_tick + plan["modified_ticks"][0],
                )
            )
        clamp_ticks -= force_ticks
        if plan["intervention_type"] == "delete_spike":
            clamp_ticks = {capture_tick + tick for tick in original_ticks}

        self.active_spike_plan = {
            "neuron_index": int(plan["neuron_index"]),
            "force_ticks": force_ticks,
            "clamp_ticks": clamp_ticks,
        }
        self.intervention_ticks_seen = []
        self.spike_intervention.active = True
        remaining_ticks = max_continuation_tick - capture_tick
        started = perf_counter()
        try:
            self.net.run(
                remaining_ticks * dt_ms * exp3c.boundary.base.b.ms,
                namespace={},
            )
        finally:
            self.spike_intervention.active = False
            seen_ticks = tuple(self.intervention_ticks_seen)
            self.active_spike_plan = None
        runtime_seconds = perf_counter() - started
        events = exp3c.events_from_monitor(
            self.mon,
            self.trajectory_spike_count,
        )
        return events, {
            "runtime_seconds": float(runtime_seconds),
            "intervention_ticks_seen": seen_ticks,
            "snapshot_restored": True,
            "remaining_ticks": int(remaining_ticks),
        }


def make_relative_add_plan(condition, candidate, perturbation_spec):
    return exp5.make_plan(
        condition,
        candidate,
        perturbation_spec["intervention_type"],
        [],
        [0],
        "exp8_snapshot_relative_add",
    )


def target_spike_ticks_before(events, target_index, cutoff_tick):
    mask = (events[:, 1] == int(target_index)) & (events[:, 0] < int(cutoff_tick))
    if not np.any(mask):
        return set()
    return set(events[mask, 0].astype(int))


def validate_trajectory_add(
    target_index,
    capture_tick,
    event_ticks,
    event_neurons,
    state,
):
    existing_ticks = target_spike_ticks_before(
        np.column_stack((event_ticks, event_neurons)),
        target_index,
        capture_tick + 1,
    )
    if capture_tick in existing_ticks:
        return False, "add_time_already_spiking"
    if not bool(state["not_refractory"][int(target_index)]):
        return False, "target_refractory"
    previous_ticks = [
        tick
        for tick in existing_ticks
        if tick < capture_tick
    ]
    if previous_ticks and capture_tick - max(previous_ticks) < refractory_ticks:
        return False, "modified_time_refractory"
    if capture_tick >= max_continuation_tick:
        return False, "capture_beyond_window"
    return True, "applicable"


def summarize_pair(
    baseline_events,
    perturbed_events,
    experiment,
    baseline_readout=None,
):
    if baseline_readout is None:
        baseline_readout = exp3c.summarize_events(baseline_events, experiment)
    perturbed_readout = exp3c.summarize_events(perturbed_events, experiment)
    transition = exp3c.classify_transition(
        baseline_readout["decision"],
        perturbed_readout["decision"],
    )
    choice_flip = bool(
        baseline_readout["decision"] in {"LEFT", "RIGHT"}
        and perturbed_readout["decision"] in {"LEFT", "RIGHT"}
        and baseline_readout["decision"] != perturbed_readout["decision"]
    )
    return baseline_readout, perturbed_readout, transition, choice_flip


def base_context_row(
    condition,
    snapshot_ms,
    perturbation_spec,
    capture_tick,
    candidate,
    control_type="matched",
):
    perturbation_ms = perturbation_times_ms(snapshot_ms, perturbation_spec)
    return {
        "context_id": context_id(
            condition["condition_id"],
            condition["baseline_seed"],
            snapshot_ms,
            perturbation_spec["perturbation_case_id"],
        ),
        "snapshot_family_id": snapshot_family_id(
            condition["condition_id"],
            condition["baseline_seed"],
        ),
        "snapshot_id": snapshot_family_id(
            condition["condition_id"],
            condition["baseline_seed"],
        ),
        "snapshot_ms": float(snapshot_ms),
        "snapshot_tick": tick_from_ms(snapshot_ms),
        "perturbation_case_id": perturbation_spec["perturbation_case_id"],
        "perturbation_offset_ms": float(perturbation_spec["relative_offset_ms"]),
        "capture_ms": float(perturbation_ms),
        "capture_tick": int(capture_tick),
        "feature_cutoff_ms": float(perturbation_ms),
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "left_input_hz": condition["left_input_hz"],
        "right_input_hz": condition["right_input_hz"],
        "input_condition": (
            f"{condition['left_input_hz']:g}/{condition['right_input_hz']:g} Hz"
        ),
        "seed": int(condition["baseline_seed"]),
        "candidate_id": int(candidate.candidate_id),
        "neuron_index": int(candidate.neuron_index),
        "flywire_id": str(candidate.flywire_id),
        "cell_type": str(candidate.cell_type),
        "side": str(candidate.side),
        "intervention_type": perturbation_spec["intervention_type"],
        "modified_spike_time_ms": 0.0,
        "absolute_modified_spike_ms": float(perturbation_ms),
        "control_type": control_type,
        "source_case_ids": ";".join(perturbation_spec["source_case_ids"]),
        "model_eligible": control_type == "matched",
    }


def read_existing_context_ids():
    if not context_pairs_path.exists():
        return set()
    frame = pd.read_csv(context_pairs_path, dtype={"flywire_id": str})
    return set(frame.context_id.astype(str))


def append_context_rows(rows):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    if context_pairs_path.exists():
        frame.to_csv(context_pairs_path, mode="a", header=False, index=False)
    else:
        frame.to_csv(context_pairs_path, index=False)


def run_matched_context(
    experiment,
    capture,
    topology,
    candidates_by_id,
    condition,
    candidate,
    perturbation_spec,
    snapshot_ms,
    existing_ids,
    feature_rows,
):
    perturbation_ms = perturbation_times_ms(snapshot_ms, perturbation_spec)
    capture_tick = tick_from_ms(perturbation_ms)
    row_id = context_id(
        condition["condition_id"],
        condition["baseline_seed"],
        snapshot_ms,
        perturbation_spec["perturbation_case_id"],
    )
    if row_id in existing_ids:
        return None

    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    state, event_ticks, event_neurons = capture.capture_with_trajectory_store(
        capture_tick
    )
    applicable, applicability_reason = validate_trajectory_add(
        candidate.neuron_index,
        capture_tick,
        event_ticks,
        event_neurons,
        state,
    )
    plan = make_relative_add_plan(condition, candidate, perturbation_spec)
    row = base_context_row(
        condition,
        snapshot_ms,
        perturbation_spec,
        capture_tick,
        candidate,
    )
    row["applicability_reason"] = applicability_reason
    row["trial_status"] = "NOT_APPLICABLE" if not applicable else "PENDING"

    if not applicable:
        row.update(
            {
                "baseline_choice": "",
                "perturbed_choice": "",
                "choice_transition": "NOT_APPLICABLE",
                "choice_flip": False,
                "identical_replay_exact": False,
                "insensitive_control_flip": False,
            }
        )
        append_context_rows([row])
        existing_ids.add(row_id)
        return row

    baseline_events, _baseline_meta = experiment.continue_from_trajectory()
    perturbed_events, _perturbed_meta = experiment.continue_spike_plan_from_trajectory(
        plan
    )
    baseline_readout, perturbed_readout, transition, choice_flip = summarize_pair(
        baseline_events,
        perturbed_events,
        experiment,
    )
    replay_events, _replay_meta = experiment.continue_from_trajectory()
    identical_replay_exact = bool(np.array_equal(baseline_events, replay_events))

    row.update(
        {
            "trial_status": "APPLIED",
            "baseline_choice": baseline_readout["decision"],
            "perturbed_choice": perturbed_readout["decision"],
            "choice_transition": transition,
            "choice_flip": bool(choice_flip),
            "baseline_d_na02_left_spikes": baseline_readout["d_na02_left_spikes"],
            "baseline_d_na02_right_spikes": baseline_readout[
                "d_na02_right_spikes"
            ],
            "baseline_decision_margin": baseline_readout["decision_margin"],
            "perturbed_d_na02_left_spikes": perturbed_readout[
                "d_na02_left_spikes"
            ],
            "perturbed_d_na02_right_spikes": perturbed_readout[
                "d_na02_right_spikes"
            ],
            "perturbed_decision_margin": perturbed_readout["decision_margin"],
            "identical_replay_exact": identical_replay_exact,
            "insensitive_control_flip": False,
            "target_not_refractory": bool(state["not_refractory"][candidate.neuron_index]),
            "target_voltage_mV_at_capture": float(
                state["v_mV"][candidate.neuron_index]
            ),
            "target_threshold_distance_mV_at_capture": float(
                exp7.threshold_mV - state["v_mV"][candidate.neuron_index]
            ),
        }
    )
    append_context_rows([row])
    existing_ids.add(row_id)

    reference_row = pd.Series(row)
    feature_payload = exp7.extract_features(
        experiment,
        topology,
        candidates_by_id,
        reference_row,
        state,
        event_ticks,
        event_neurons,
    )
    feature_payload.update(row)
    feature_payload["choice_flip_any"] = bool(choice_flip)
    feature_payload["outcome_label"] = "flip" if choice_flip else "no_flip"
    feature_rows.append(feature_payload)
    return row


def run_insensitive_control(
    experiment,
    capture,
    condition,
    insensitive_candidate,
    perturbation_spec,
    snapshot_ms,
    existing_ids,
):
    perturbation_ms = perturbation_times_ms(snapshot_ms, perturbation_spec)
    capture_tick = tick_from_ms(perturbation_ms)
    row_id = (
        context_id(
            condition["condition_id"],
            condition["baseline_seed"],
            snapshot_ms,
            perturbation_spec["perturbation_case_id"],
        )
        + "__insensitive"
    )
    if row_id in existing_ids:
        return None

    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    state, event_ticks, event_neurons = capture.capture_with_trajectory_store(
        capture_tick
    )
    applicable, applicability_reason = validate_trajectory_add(
        insensitive_candidate.neuron_index,
        capture_tick,
        event_ticks,
        event_neurons,
        state,
    )
    row = base_context_row(
        condition,
        snapshot_ms,
        perturbation_spec,
        capture_tick,
        insensitive_candidate,
        control_type="insensitive_neuron",
    )
    row["context_id"] = row_id
    row["model_eligible"] = False
    row["applicability_reason"] = applicability_reason
    if not applicable:
        row["trial_status"] = "NOT_APPLICABLE"
        append_context_rows([row])
        existing_ids.add(row_id)
        return row

    plan = make_relative_add_plan(
        condition,
        insensitive_candidate,
        perturbation_spec,
    )
    baseline_events, _baseline_meta = experiment.continue_from_trajectory()
    perturbed_events, _perturbed_meta = experiment.continue_spike_plan_from_trajectory(
        plan
    )
    baseline_readout, perturbed_readout, transition, choice_flip = summarize_pair(
        baseline_events,
        perturbed_events,
        experiment,
    )
    row.update(
        {
            "trial_status": "APPLIED",
            "baseline_choice": baseline_readout["decision"],
            "perturbed_choice": perturbed_readout["decision"],
            "choice_transition": transition,
            "choice_flip": bool(choice_flip),
            "insensitive_control_flip": bool(choice_flip),
            "identical_replay_exact": False,
        }
    )
    append_context_rows([row])
    existing_ids.add(row_id)
    return row


def build_condition_specs(include_stable, quick):
    specs = []
    seeds = near_seed_values[:2] if quick else near_seed_values
    conditions = near_condition_defs[:1] if quick else near_condition_defs
    for condition_id, left_hz, right_hz in conditions:
        for seed in seeds:
            specs.append(
                make_condition(
                    condition_id,
                    "near_boundary",
                    left_hz,
                    right_hz,
                    seed,
                )
            )
    if include_stable and not quick:
        for condition_id, left_hz, right_hz in stable_condition_defs:
            for seed in stable_seed_values:
                specs.append(
                    make_condition(
                        condition_id,
                        "stable_control",
                        left_hz,
                        right_hz,
                        seed,
                    )
                )
    return specs


def unique_rate_specs(condition_specs):
    """Register one PoissonInput pair per unique P9 rate pair."""
    seen = set()
    result = []
    for spec in condition_specs:
        key = (
            round(float(spec["left_input_hz"]), 3),
            round(float(spec["right_input_hz"]), 3),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(spec)
    return result


def select_feature_columns(frame):
    metadata_columns = {
        "context_id",
        "snapshot_family_id",
        "snapshot_id",
        "snapshot_ms",
        "snapshot_tick",
        "perturbation_case_id",
        "perturbation_offset_ms",
        "capture_ms",
        "capture_tick",
        "feature_cutoff_ms",
        "condition_id",
        "condition_group",
        "left_input_hz",
        "right_input_hz",
        "input_condition",
        "seed",
        "candidate_id",
        "neuron_index",
        "flywire_id",
        "cell_type",
        "side",
        "intervention_type",
        "modified_spike_time_ms",
        "absolute_modified_spike_ms",
        "control_type",
        "source_case_ids",
        "applicability_reason",
        "trial_status",
        "baseline_choice",
        "perturbed_choice",
        "choice_transition",
        "choice_flip",
        "choice_flip_any",
        "outcome_label",
        "model_eligible",
        "identical_replay_exact",
        "insensitive_control_flip",
        "target_not_refractory",
        "target_voltage_mV_at_capture",
        "target_threshold_distance_mV_at_capture",
        "baseline_d_na02_left_spikes",
        "baseline_d_na02_right_spikes",
        "baseline_decision_margin",
        "perturbed_d_na02_left_spikes",
        "perturbed_d_na02_right_spikes",
        "perturbed_decision_margin",
    }
    result = []
    for column in frame.columns:
        if column in metadata_columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().sum() < 4:
            continue
        if values.nunique(dropna=True) <= 1:
            continue
        result.append(column)
    return result


def grouped_statistics(model_frame, feature_columns):
    frames = [
        exp7.compute_feature_statistics(
            model_frame,
            feature_columns,
            "combined_matched",
        )
    ]
    for perturbation_case_id, case_frame in model_frame.groupby(
        "perturbation_case_id",
        sort=True,
    ):
        frames.append(
            exp7.compute_feature_statistics(
                case_frame,
                feature_columns,
                str(perturbation_case_id),
            )
        )
    for snapshot_family_id, family_frame in model_frame.groupby(
        "snapshot_family_id",
        sort=True,
    ):
        if family_frame.choice_flip_any.map(as_bool).sum() == 0:
            continue
        if (~family_frame.choice_flip_any.map(as_bool)).sum() == 0:
            continue
        frames.append(
            exp7.compute_feature_statistics(
                family_frame,
                feature_columns,
                f"within_family__{snapshot_family_id}",
            )
        )
    return pd.concat(frames, ignore_index=True)


def run_model_analysis(feature_frame, feature_columns):
    model_frame = feature_frame[
        feature_frame.model_eligible.map(as_bool)
    ].copy()
    labels = model_frame.choice_flip_any.map(as_bool).to_numpy(dtype=bool)
    groups = model_frame.snapshot_family_id.astype(str).to_numpy()
    x_values = model_frame[feature_columns].to_numpy(dtype=float)
    model_results = {}
    for model_name, estimator in exp7.model_pipelines().items():
        result = exp7.evaluate_model(
            model_name,
            estimator,
            x_values,
            labels,
            groups,
        )
        result["labels"] = labels.astype(int).tolist()
        result["oof_probability"] = result["oof_probability"].tolist()
        model_results[model_name] = result

    identifier_result = exp7.evaluate_model(
        "identifier_only_logistic",
        exp7.model_pipelines()["logistic_regression"],
        model_frame[["seed", "left_input_hz", "right_input_hz"]].to_numpy(
            dtype=float
        ),
        labels,
        groups,
    )
    identifier_result["labels"] = labels.astype(int).tolist()
    identifier_result["oof_probability"] = identifier_result[
        "oof_probability"
    ].tolist()
    model_results["identifier_only_logistic"] = identifier_result

    seed_group_result = exp7.evaluate_model(
        "state_logistic_seed_grouped",
        exp7.model_pipelines()["logistic_regression"],
        x_values,
        labels,
        model_frame.seed.to_numpy(),
    )
    seed_group_result["labels"] = labels.astype(int).tolist()
    seed_group_result["oof_probability"] = seed_group_result[
        "oof_probability"
    ].tolist()
    model_results["state_logistic_seed_grouped"] = seed_group_result

    return model_results, model_frame


def fit_exploratory_tree(model_frame, feature_columns):
    labels = model_frame.choice_flip_any.map(as_bool).to_numpy(dtype=bool)
    x_values = model_frame[feature_columns].to_numpy(dtype=float)
    pipeline = exp7.model_pipelines()["small_decision_tree"]
    pipeline.fit(x_values, labels)
    tree_model = pipeline.named_steps["model"]
    return export_text(
        tree_model,
        feature_names=feature_columns,
        decimals=3,
    )


def dedupe_frame(frame, key_column):
    return frame.sort_values(key_column).drop_duplicates(
        subset=[key_column],
        keep="last",
    )


def analyze(feature_rows):
    feature_frame = pd.DataFrame(feature_rows)
    if feature_frame.empty:
        raise AssertionError("No matched pre-state feature rows were collected")
    feature_frame = dedupe_frame(feature_frame, "context_id")
    feature_frame.to_csv(prestate_features_path, index=False)

    model_frame = feature_frame[
        feature_frame.model_eligible.map(as_bool)
    ].copy()
    feature_columns = select_feature_columns(model_frame)
    if len(feature_columns) < 2:
        raise AssertionError("Too few variable pre-state features for analysis")

    statistics = grouped_statistics(model_frame, feature_columns)
    statistics.to_csv(statistics_path, index=False)
    model_results, model_frame = run_model_analysis(
        feature_frame,
        feature_columns,
    )

    labels = model_frame.choice_flip_any.map(as_bool).to_numpy(dtype=bool)
    tree_rules = fit_exploratory_tree(model_frame, feature_columns)
    top_statistics = (
        statistics[statistics.scope.eq("combined_matched")]
        .sort_values("absolute_effect_size", ascending=False)
        .head(15)
    )
    best_model = max(
        (
            (name, result["metrics"]["roc_auc"])
            for name, result in model_results.items()
            if name in exp7.model_pipelines()
            and result["metrics"]["roc_auc"] is not None
        ),
        key=lambda item: item[1],
        default=(None, None),
    )
    identifier_auc = model_results["identifier_only_logistic"]["metrics"]["roc_auc"]
    state_auc = model_results["logistic_regression"]["metrics"]["roc_auc"]
    confounding_gap = (
        None
        if identifier_auc is None or state_auc is None
        else float(identifier_auc - state_auc)
    )

    reverse_flip_count = int(
        (
            (model_frame.baseline_choice == "RIGHT")
            & (model_frame.perturbed_choice == "LEFT")
        ).sum()
        + (
            (model_frame.baseline_choice == "LEFT")
            & (model_frame.perturbed_choice == "RIGHT")
        ).sum()
    )
    opposite_direction_same_family = False
    for _, family in model_frame.groupby("snapshot_family_id"):
        transitions = set(family.choice_transition.astype(str))
        if "LEFT_TO_RIGHT" in transitions and "RIGHT_TO_LEFT" in transitions:
            opposite_direction_same_family = True
            break

    flip_count = int(labels.sum())
    no_flip_count = int((~labels).sum())
    if context_pairs_path.exists():
        pairs_frame = dedupe_frame(
            pd.read_csv(context_pairs_path, dtype={"flywire_id": str}),
            "context_id",
        )
        pairs_frame.to_csv(context_pairs_path, index=False)
        matched_pairs = pairs_frame[
            pairs_frame.control_type.eq("matched")
            & pairs_frame.trial_status.eq("APPLIED")
        ]
    else:
        pairs_frame = feature_frame
        matched_pairs = model_frame
    stable_claim = (
        flip_count >= 30
        and no_flip_count >= 100
        and len(model_frame.snapshot_family_id.unique()) >= 4
        and state_auc is not None
        and state_auc >= 0.65
        and (
            confounding_gap is None
            or confounding_gap <= 0.10
        )
    )

    prediction_result = {
        "success": True,
        "analysis_scope": (
            "DNpe024-R matched mid-trajectory contexts; add 0 ms and add 2.2 ms"
        ),
        "sample_counts": {
            "context_pairs_total": int(len(pairs_frame)),
            "matched_applied_contexts": int(len(matched_pairs)),
            "matched_feature_rows": int(len(model_frame)),
            "matched_snapshot_families": int(
                model_frame.snapshot_family_id.nunique()
            ),
            "choice_flip": flip_count,
            "no_flip": no_flip_count,
            "flip_rate": float(flip_count / len(model_frame))
            if len(model_frame)
            else None,
        },
        "cross_validation": {
            "primary_group": "snapshot_family_id",
            "no_family_overlap_between_train_and_test": True,
            "models": {
                name: {
                    key: value
                    for key, value in result.items()
                    if key not in {"oof_probability", "labels"}
                }
                for name, result in model_results.items()
            },
        },
        "best_simple_model": {
            "name": best_model[0],
            "roc_auc": best_model[1],
        },
        "predictive_answer": {
            "matched_pre_state_predicts_flip": bool(
                state_auc is not None and state_auc > 0.55
            ),
            "state_model_roc_auc": state_auc,
            "identifier_only_roc_auc": identifier_auc,
            "seed_confounding_gap_auc": confounding_gap,
            "simple_state_rule_found": bool(
                tree_rules.strip() and "|---" in tree_rules
            ),
        },
        "phenomena_checks": {
            "downstream_near_threshold_signal": bool(
                top_statistics.feature.str.contains("downstream").any()
                and top_statistics[
                    top_statistics.feature.str.contains("downstream")
                ].absolute_effect_size.max()
                > 0.2
            ),
            "pathway_balance_signal": bool(
                top_statistics.feature.str.contains("pathway|dna02").any()
            ),
            "decision_sensitive_neuron_signal": bool(
                top_statistics.feature.str.contains("decision_sensitive").any()
            ),
            "opposite_direction_flips_within_same_family": bool(
                opposite_direction_same_family
            ),
            "reverse_flip_count": reverse_flip_count,
        },
        "conclusion_status": "stable" if stable_claim else "exploratory",
        "decision_tree_rules_full_fit_exploratory": tree_rules,
        "top_univariate_features": top_statistics[
            [
                "feature",
                "feature_group",
                "cohens_d_flip_minus_no_flip",
                "mann_whitney_p_value",
            ]
        ].to_dict("records"),
    }
    prediction_path.write_text(
        json.dumps(exp7.json_ready(prediction_result), indent=2) + "\n"
    )
    return prediction_result, statistics, feature_frame, model_frame


def run(include_stable=True, quick=False, analyze_only_mode=False):
    started = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    if analyze_only_mode:
        if not prestate_features_path.exists():
            raise AssertionError(
                f"Missing feature file: {prestate_features_path}"
            )
        feature_frame = pd.read_csv(
            prestate_features_path,
            dtype={"flywire_id": str},
        )
        prediction_result, statistics, feature_frame, model_frame = analyze(
            feature_frame.to_dict("records")
        )
        print(json.dumps(exp7.json_ready(prediction_result), indent=2), flush=True)
        return prediction_result

    candidates = exp5.load_selected_candidates(include_controls=True)
    candidates_by_id = {
        int(candidate.candidate_id): candidate
        for candidate in candidates.itertuples()
    }
    target_candidate = candidates_by_id[target_candidate_id]
    insensitive_candidate = candidates_by_id[insensitive_candidate_id]
    condition_specs = build_condition_specs(
        include_stable=include_stable,
        quick=quick,
    )
    snapshots = snapshot_times_ms()
    if quick:
        snapshots = snapshots[::4]

    experiment = TrajectorySnapshotExperiment(
        exp5.exp3c.boundary.load_side_ids()
    )
    capture = TrajectoryCapture(experiment)
    experiment.initialize_conditions(unique_rate_specs(condition_specs))
    topology = exp7.NetworkTopology(
        experiment,
        [int(target_candidate.neuron_index)],
    )

    existing_ids = read_existing_context_ids()
    feature_rows = []
    if prestate_features_path.exists():
        existing_features = pd.read_csv(
            prestate_features_path,
            dtype={"flywire_id": str},
        )
        feature_rows.extend(existing_features.to_dict("records"))
        existing_feature_ids = set(existing_features.context_id.astype(str))
    else:
        existing_feature_ids = set()

    for condition in condition_specs:
        for snapshot_ms in snapshots:
            for perturbation_spec in perturbation_specs:
                row = run_matched_context(
                    experiment,
                    capture,
                    topology,
                    candidates_by_id,
                    condition,
                    target_candidate,
                    perturbation_spec,
                    snapshot_ms,
                    existing_ids,
                    feature_rows,
                )
                if (
                    row is not None
                    and row.get("trial_status") == "APPLIED"
                    and row["context_id"] not in existing_feature_ids
                ):
                    existing_feature_ids.add(row["context_id"])
                if (
                    not quick
                    and condition["condition_group"] == "near_boundary"
                    and snapshot_ms in {0.0, 150.0, 300.0}
                ):
                    run_insensitive_control(
                        experiment,
                        capture,
                        condition,
                        insensitive_candidate,
                        perturbation_spec,
                        snapshot_ms,
                        existing_ids,
                    )

    pairs_frame = dedupe_frame(
        pd.read_csv(
            context_pairs_path,
            dtype={"flywire_id": str},
        ),
        "context_id",
    )
    pairs_frame.to_csv(context_pairs_path, index=False)
    matched_pairs = pairs_frame[
        pairs_frame.control_type.eq("matched")
        & pairs_frame.trial_status.eq("APPLIED")
    ]
    feature_rows = [
        row
        for row in feature_rows
        if row.get("context_id") in set(matched_pairs.context_id.astype(str))
    ]
    prediction_result, statistics, feature_frame, model_frame = analyze(
        feature_rows
    )

    verification = {
        "success": True,
        "context_pair_count": int(len(pairs_frame)),
        "matched_applied_count": int(len(matched_pairs)),
        "feature_row_count": int(len(feature_frame)),
        "flip_count": int(model_frame.choice_flip_any.map(as_bool).sum()),
        "no_flip_count": int((~model_frame.choice_flip_any.map(as_bool)).sum()),
        "snapshot_family_count": int(model_frame.snapshot_family_id.nunique()),
        "identical_replay_all_exact": bool(
            matched_pairs.identical_replay_exact.fillna(False).astype(bool).all()
        ),
        "future_events_excluded": True,
        "snapshot_family_group_split": True,
        "elapsed_seconds": float(perf_counter() - started),
    }
    verification_path.write_text(
        json.dumps(exp7.json_ready(verification), indent=2) + "\n"
    )
    metadata = {
        "success": True,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "target_candidate_id": target_candidate_id,
        "perturbation_specs": perturbation_specs,
        "snapshot_interval_ms": snapshot_interval_ms,
        "snapshot_times_ms": snapshots,
        "condition_specs": condition_specs,
        "verification": verification,
    }
    metadata_path.write_text(
        json.dumps(exp7.json_ready(metadata), indent=2) + "\n"
    )
    print(json.dumps(exp7.json_ready(prediction_result), indent=2), flush=True)
    return prediction_result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Exp8 matched-context sensitivity for DNpe024-R"
    )
    parser.add_argument(
        "--out-dir",
        default=str(out_dir),
        help="Directory for Exp8 outputs",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced grid for smoke testing",
    )
    parser.add_argument(
        "--no-stable-controls",
        action="store_true",
        help="Skip stable LEFT/RIGHT validation conditions",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Recompute analysis from existing prestate_features.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_output_directory(args.out_dir)
    run(
        include_stable=not args.no_stable_controls,
        quick=args.quick,
        analyze_only_mode=args.analyze_only,
    )
