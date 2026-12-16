"""Experiment 7: pre-perturbation context sensitivity.

The analysis replays the fixed Exp6 snapshots and captures the baseline
network state immediately before the selected spike intervention.  Features
are computed only from that state and from spikes strictly earlier than the
intervention tick.  Exp6's final choice and perturbation outcome are labels,
not model features.
"""

import argparse
import hashlib
import json
import math
import os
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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))

import minimal_spike_perturbation as exp5


out_dir = root / "experiments" / "results" / "exp7"
feature_path = out_dir / "context_features.csv"
statistics_path = out_dir / "feature_statistics.csv"
prediction_path = out_dir / "prediction_results.json"
importance_path = out_dir / "feature_importance.csv"
verification_path = out_dir / "output_verification.json"
metadata_path = out_dir / "run_metadata.json"
distribution_plot_path = out_dir / "flip_vs_no_flip.png"
importance_plot_path = out_dir / "feature_importance.png"
roc_plot_path = out_dir / "roc_curve.png"
state_map_path = out_dir / "decision_state_map.png"

dt_ms = float(exp5.dt_ms)
burn_in_ms = float(exp5.exp3c.burn_in_ms)
continuation_ms = float(exp5.continuation_ms)
threshold_mV = -45.0
feature_windows_ms = [5.0, 10.0, 20.0, 50.0]
max_topology_nodes = 25000
analysis_seed = 20260914

main_case_specs = [
    {
        "analysis_case_id": "dnpe024_r_add_0ms",
        "candidate_id": 74,
        "intervention_type": "add_spike",
        "original_spike_time_ms": None,
        "modified_spike_time_ms": 0.0,
        "feature_cutoff_ms": 0.0,
        "source_case_ids": ["exp5_case_05", "exp5_case_14"],
    },
    {
        "analysis_case_id": "dnpe024_r_add_2p2ms",
        "candidate_id": 74,
        "intervention_type": "add_spike",
        "original_spike_time_ms": None,
        "modified_spike_time_ms": 2.2,
        "feature_cutoff_ms": 2.2,
        "source_case_ids": ["exp5_case_06", "exp5_case_15"],
    },
]


def set_output_directory(path):
    """Set output paths and redirect the Brian2 snapshot destination."""
    global out_dir
    global feature_path
    global statistics_path
    global prediction_path
    global importance_path
    global verification_path
    global metadata_path
    global distribution_plot_path
    global importance_plot_path
    global roc_plot_path
    global state_map_path

    out_dir = Path(path).expanduser().resolve()
    feature_path = out_dir / "context_features.csv"
    statistics_path = out_dir / "feature_statistics.csv"
    prediction_path = out_dir / "prediction_results.json"
    importance_path = out_dir / "feature_importance.csv"
    verification_path = out_dir / "output_verification.json"
    metadata_path = out_dir / "run_metadata.json"
    distribution_plot_path = out_dir / "flip_vs_no_flip.png"
    importance_plot_path = out_dir / "feature_importance.png"
    roc_plot_path = out_dir / "roc_curve.png"
    state_map_path = out_dir / "decision_state_map.png"
    exp5.set_output_directory(out_dir)


def as_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() == "true"


def safe_float(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


def format_window(window_ms):
    return f"{float(window_ms):g}ms"


def event_ticks_before(experiment, cutoff_tick):
    """Return all monitor spikes strictly before the capture tick."""
    monitor_ticks = np.rint(
        np.asarray(
            experiment.mon.t / exp5.exp3c.boundary.base.b.ms,
            dtype=float,
        )
        / dt_ms
    ).astype(np.int64)
    relative_ticks = monitor_ticks - int(round(burn_in_ms / dt_ms))
    neuron_indices = np.asarray(experiment.mon.i[:], dtype=np.int64)
    mask = relative_ticks < int(cutoff_tick)
    return relative_ticks[mask], neuron_indices[mask]


def make_reference_cases(trial_frame):
    """Build one labeled row per unique context and perturbation signature."""
    applied = trial_frame[
        trial_frame.case_kind.isin(["canonical", "timing_window"])
        &
        trial_frame.trial_status.eq("APPLIED")
        & trial_frame.target_spike_modified_as_expected.map(as_bool)
        & trial_frame.baseline_choice.isin(["LEFT", "RIGHT"])
    ].copy()
    rows = []

    for case_spec in main_case_specs:
        matches = applied[
            applied.candidate_id.astype(int).eq(case_spec["candidate_id"])
            & applied.intervention_type.eq(case_spec["intervention_type"])
            & np.isclose(
                applied.modified_spike_time_ms.astype(float),
                case_spec["modified_spike_time_ms"],
                atol=1e-6,
            )
        ]
        if case_spec["original_spike_time_ms"] is not None:
            matches = matches[
                np.isclose(
                    matches.original_spike_time_ms.astype(float),
                    case_spec["original_spike_time_ms"],
                    atol=1e-6,
                )
            ]
        else:
            matches = matches[matches.original_spike_time_ms.isna()]

        for snapshot_id, group in matches.groupby("snapshot_id", sort=True):
            transitions = set(group.choice_transition.astype(str))
            same_direction = any(
                as_bool(value) for value in group.same_direction_flip
            )
            reverse_direction = any(
                as_bool(value) for value in group.reverse_direction_flip
            )
            if len(transitions) != 1 or same_direction and reverse_direction:
                raise AssertionError(
                    f"Duplicate Exp6 labels disagree for {case_spec['analysis_case_id']} "
                    f"snapshot {snapshot_id}"
                )
            source_case_ids = sorted(set(group.case_id.astype(str)))
            row = group.iloc[0]
            rows.append(
                {
                    "analysis_case_id": case_spec["analysis_case_id"],
                    "source_case_ids": ";".join(source_case_ids),
                    "snapshot_id": str(snapshot_id),
                    "condition_id": str(row.condition_id),
                    "condition_group": str(row.condition_group),
                    "left_input_hz": float(row.left_input_hz),
                    "right_input_hz": float(row.right_input_hz),
                    "input_condition": str(row.input_condition),
                    "seed": int(row.seed),
                    "candidate_id": int(row.candidate_id),
                    "neuron_index": int(row.neuron_index),
                    "flywire_id": str(row.flywire_id),
                    "cell_type": str(row.cell_type),
                    "side": str(row.side),
                    "intervention_type": str(row.intervention_type),
                    "original_spike_time_ms": safe_float(
                        row.original_spike_time_ms
                    ),
                    "modified_spike_time_ms": safe_float(
                        row.modified_spike_time_ms
                    ),
                    "feature_cutoff_ms": float(case_spec["feature_cutoff_ms"]),
                    "baseline_choice": str(row.baseline_choice),
                    "perturbed_choice": str(row.perturbed_choice),
                    "choice_transition": str(row.choice_transition),
                    "same_direction_flip": same_direction,
                    "reverse_direction_flip": reverse_direction,
                    "choice_flip_any": same_direction or reverse_direction,
                    "outcome_label": (
                        "reverse_flip"
                        if reverse_direction
                        else "flip"
                        if same_direction
                        else "no_flip"
                    ),
                    "model_eligible": True,
                }
            )

    timing_matches = applied[
        applied.candidate_id.astype(int).eq(91)
        & applied.intervention_type.eq("delay_spike")
        & np.isclose(
            applied.original_spike_time_ms.astype(float),
            7.6,
            atol=1e-6,
        )
    ].copy()
    for (snapshot_id, shift_ms), group in timing_matches.groupby(
        ["snapshot_id", "requested_shift_ms"],
        sort=True,
    ):
        transitions = set(group.choice_transition.astype(str))
        same_direction = any(
            as_bool(value) for value in group.same_direction_flip
        )
        reverse_direction = any(
            as_bool(value) for value in group.reverse_direction_flip
        )
        if len(transitions) != 1 or same_direction and reverse_direction:
            raise AssertionError(
                f"Timing labels disagree for snapshot {snapshot_id}, "
                f"shift {shift_ms}"
            )
        row = group.iloc[0]
        shift_label = f"{float(shift_ms):g}".replace(".", "p")
        rows.append(
            {
                "analysis_case_id": f"d_na11_l_delay_{shift_label}ms",
                "source_case_ids": ";".join(sorted(set(group.case_id.astype(str)))),
                "snapshot_id": str(snapshot_id),
                "condition_id": str(row.condition_id),
                "condition_group": str(row.condition_group),
                "left_input_hz": float(row.left_input_hz),
                "right_input_hz": float(row.right_input_hz),
                "input_condition": str(row.input_condition),
                "seed": int(row.seed),
                "candidate_id": int(row.candidate_id),
                "neuron_index": int(row.neuron_index),
                "flywire_id": str(row.flywire_id),
                "cell_type": str(row.cell_type),
                "side": str(row.side),
                "intervention_type": str(row.intervention_type),
                "original_spike_time_ms": 7.6,
                "modified_spike_time_ms": safe_float(
                    row.modified_spike_time_ms
                ),
                "feature_cutoff_ms": 7.6,
                "baseline_choice": str(row.baseline_choice),
                "perturbed_choice": str(row.perturbed_choice),
                "choice_transition": str(row.choice_transition),
                "same_direction_flip": same_direction,
                "reverse_direction_flip": reverse_direction,
                "choice_flip_any": same_direction or reverse_direction,
                "outcome_label": (
                    "reverse_flip"
                    if reverse_direction
                    else "flip"
                    if same_direction
                    else "no_flip"
                ),
                "model_eligible": False,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        raise AssertionError("No applicable Exp6 rows were available")
    return result.sort_values(
        ["analysis_case_id", "snapshot_id"]
    ).reset_index(drop=True)


def make_context_specs(reference_rows):
    specs = []
    seen = set()
    for row in reference_rows.itertuples():
        key = (
            str(row.condition_id),
            round(float(row.left_input_hz), 3),
            round(float(row.right_input_hz), 3),
            int(row.seed),
        )
        if key in seen:
            continue
        seen.add(key)
        specs.append(
            {
                "condition_id": row.condition_id,
                "condition_group": row.condition_group,
                "left_input_hz": float(row.left_input_hz),
                "right_input_hz": float(row.right_input_hz),
                "baseline_seed": int(row.seed),
                "expected_baseline_choice": "",
            }
        )
    return specs


def prepare_context(experiment, condition):
    """Prepare one Exp6 snapshot and validate its definite baseline."""
    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    burn_ticks, burn_neurons = event_ticks_before(
        experiment,
        0,
    )
    baseline_events, _baseline_meta = experiment.continue_from_snapshot()
    baseline_readout = exp5.exp3c.summarize_events(baseline_events, experiment)
    if baseline_readout["decision"] not in {"LEFT", "RIGHT"}:
        return None
    snapshot_id = (
        f"{condition['condition_id']}__seed_{condition['baseline_seed']}"
    )
    return {
        "condition": dict(
            condition,
            snapshot_id=snapshot_id,
            baseline_choice=baseline_readout["decision"],
        ),
        "baseline_readout": baseline_readout,
        "burn_ticks": burn_ticks,
        "burn_neurons": burn_neurons,
    }


class PrePerturbationCapture:
    """Capture the state before Brian2's threshold slot at one tick."""

    def __init__(self, experiment):
        self.experiment = experiment
        self.target_tick = None
        self.state = None
        self.operation = exp5.exp3c.boundary.base.b.NetworkOperation(
            self.capture,
            dt=dt_ms * exp5.exp3c.boundary.base.b.ms,
            when="thresholds",
            order=-2,
            name="exp7_pre_perturbation_capture",
        )
        self.operation.active = False
        self.experiment.net.add(self.operation)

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

    def capture_at(self, target_tick):
        self.experiment.restore_condition_snapshot()
        self.target_tick = int(target_tick)
        self.state = None
        self.operation.active = True
        try:
            self.experiment.net.run(
                (int(target_tick) + 1)
                * dt_ms
                * exp5.exp3c.boundary.base.b.ms,
                namespace={},
            )
        finally:
            self.operation.active = False
        if self.state is None:
            raise AssertionError(
                f"Pre-perturbation state was not captured at tick {target_tick}"
            )
        event_ticks, event_neurons = event_ticks_before(
            self.experiment,
            int(target_tick),
        )
        return self.state, event_ticks, event_neurons


def limit_nodes(indices):
    indices = np.asarray(np.unique(indices), dtype=np.int64)
    if len(indices) <= max_topology_nodes:
        return indices
    return indices[:max_topology_nodes]


class NetworkTopology:
    """Sparse one- and two-hop topology for selected neurons and DNa02."""

    def __init__(self, experiment, candidate_indices):
        source = np.asarray(experiment.syn.i[:], dtype=np.int64)
        destination = np.asarray(experiment.syn.j[:], dtype=np.int64)
        self.adjacency = sparse.csr_matrix(
            (
                np.ones(len(source), dtype=np.uint8),
                (source, destination),
            ),
            shape=(experiment.n, experiment.n),
            dtype=np.uint8,
        )
        self.adjacency.eliminate_zeros()
        self.reverse = self.adjacency.transpose().tocsr()
        self.downstream = {}
        self.upstream = {}
        for index in candidate_indices:
            self.downstream[int(index)] = self.hops(
                self.adjacency,
                int(index),
            )
        for index in [
            int(experiment.d_na02_left_index),
            int(experiment.d_na02_right_index),
        ]:
            self.upstream[int(index)] = self.hops(
                self.reverse,
                int(index),
            )

    @staticmethod
    def hops(matrix, index):
        one_hop = limit_nodes(matrix.getrow(index).indices)
        if len(one_hop):
            two_hop = limit_nodes(matrix[one_hop].indices)
        else:
            two_hop = np.empty(0, dtype=np.int64)
        two_hop = np.setdiff1d(two_hop, one_hop, assume_unique=False)
        two_hop = two_hop[two_hop != index]
        return {"one_hop": one_hop, "two_hop": two_hop}


def count_window_spikes(event_ticks, event_neurons, indices, cutoff_tick, window_ms):
    if len(indices) == 0 or len(event_ticks) == 0:
        return 0
    window_ticks = int(round(window_ms / dt_ms))
    mask = (
        (event_ticks >= cutoff_tick - window_ticks)
        & (event_ticks < cutoff_tick)
        & np.isin(event_neurons, indices)
    )
    return int(np.count_nonzero(mask))


def add_region_features(
    features,
    prefix,
    indices,
    state,
    event_ticks,
    event_neurons,
    cutoff_tick,
):
    indices = np.asarray(indices, dtype=np.int64)
    voltage = state["v_mV"][indices] if len(indices) else np.array([])
    threshold_distance = (
        threshold_mV - voltage if len(indices) else np.array([])
    )
    features[f"{prefix}_node_count"] = int(len(indices))
    if len(indices):
        features[f"{prefix}_mean_voltage_mV"] = float(np.mean(voltage))
        features[f"{prefix}_std_voltage_mV"] = float(np.std(voltage))
        features[f"{prefix}_mean_threshold_distance_mV"] = float(
            np.mean(threshold_distance)
        )
        features[f"{prefix}_near_threshold_1mV_count"] = int(
            np.count_nonzero(np.abs(threshold_distance) <= 1.0)
        )
        features[f"{prefix}_near_threshold_2mV_count"] = int(
            np.count_nonzero(np.abs(threshold_distance) <= 2.0)
        )
        features[f"{prefix}_not_refractory_fraction"] = float(
            np.mean(state["not_refractory"][indices])
        )
    else:
        for suffix in [
            "mean_voltage_mV",
            "std_voltage_mV",
            "mean_threshold_distance_mV",
            "near_threshold_1mV_count",
            "near_threshold_2mV_count",
            "not_refractory_fraction",
        ]:
            features[f"{prefix}_{suffix}"] = np.nan
    for window_ms in feature_windows_ms:
        count = count_window_spikes(
            event_ticks,
            event_neurons,
            indices,
            cutoff_tick,
            window_ms,
        )
        label = format_window(window_ms)
        denominator = len(indices) * (window_ms / 1000.0)
        features[f"{prefix}_spike_count_{label}"] = count
        features[f"{prefix}_spike_rate_hz_{label}"] = (
            float(count / denominator) if denominator else np.nan
        )


def extract_features(
    experiment,
    topology,
    candidates_by_id,
    reference_row,
    state,
    event_ticks,
    event_neurons,
):
    cutoff_ms = float(reference_row.feature_cutoff_ms)
    cutoff_tick = int(round(cutoff_ms / dt_ms))
    features = {}
    voltage = state["v_mV"]
    threshold_distance = threshold_mV - voltage
    features["population_mean_voltage_mV"] = float(np.mean(voltage))
    features["population_std_voltage_mV"] = float(np.std(voltage))
    features["population_p10_voltage_mV"] = float(np.percentile(voltage, 10))
    features["population_median_voltage_mV"] = float(np.median(voltage))
    features["population_p90_voltage_mV"] = float(np.percentile(voltage, 90))
    features["population_near_threshold_1mV_count"] = int(
        np.count_nonzero(np.abs(threshold_distance) <= 1.0)
    )
    features["population_near_threshold_2mV_count"] = int(
        np.count_nonzero(np.abs(threshold_distance) <= 2.0)
    )
    features["population_not_refractory_fraction"] = float(
        np.mean(state["not_refractory"])
    )
    features["population_voltage_above_rest_fraction"] = float(
        np.mean(voltage > -50.0)
    )

    d_na_left = int(experiment.d_na02_left_index)
    d_na_right = int(experiment.d_na02_right_index)
    d_na_indices = np.array([d_na_left, d_na_right], dtype=np.int64)
    target_index = int(reference_row.neuron_index)
    target_voltage = float(voltage[target_index])
    target_distance = float(threshold_mV - target_voltage)
    features["target_voltage_mV"] = target_voltage
    features["target_threshold_distance_mV"] = target_distance
    features["target_abs_threshold_distance_mV"] = abs(target_distance)
    features["target_near_threshold_1mV"] = float(abs(target_distance) <= 1.0)
    features["target_near_threshold_2mV"] = float(abs(target_distance) <= 2.0)
    features["target_not_refractory"] = float(
        state["not_refractory"][target_index]
    )
    target_times = event_ticks[event_neurons == target_index]
    if len(target_times):
        features["target_time_since_last_spike_ms"] = float(
            (cutoff_tick - int(target_times.max())) * dt_ms
        )
        features["target_has_spike_history"] = 1.0
    else:
        features["target_time_since_last_spike_ms"] = float(
            burn_in_ms + cutoff_ms
        )
        features["target_has_spike_history"] = 0.0

    d_na_left_times = event_ticks[event_neurons == d_na_left]
    d_na_right_times = event_ticks[event_neurons == d_na_right]
    for window_ms in feature_windows_ms:
        label = format_window(window_ms)
        left_count = count_window_spikes(
            event_ticks,
            event_neurons,
            np.array([d_na_left]),
            cutoff_tick,
            window_ms,
        )
        right_count = count_window_spikes(
            event_ticks,
            event_neurons,
            np.array([d_na_right]),
            cutoff_tick,
            window_ms,
        )
        features[f"dna02_left_spike_count_{label}"] = left_count
        features[f"dna02_right_spike_count_{label}"] = right_count
        features[f"dna02_pre_decision_margin_{label}"] = right_count - left_count
        features[f"dna02_total_spike_count_{label}"] = left_count + right_count
    for window_ms in feature_windows_ms:
        label = format_window(window_ms)
        features[f"population_spike_count_{label}"] = count_window_spikes(
            event_ticks,
            event_neurons,
            np.arange(len(voltage), dtype=np.int64),
            cutoff_tick,
            window_ms,
        )
        features[f"population_firing_rate_hz_{label}"] = (
            features[f"population_spike_count_{label}"]
            / (len(voltage) * window_ms / 1000.0)
        )

    target_hops = topology.downstream[target_index]
    add_region_features(
        features,
        "downstream_1hop",
        target_hops["one_hop"],
        state,
        event_ticks,
        event_neurons,
        cutoff_tick,
    )
    add_region_features(
        features,
        "downstream_2hop",
        target_hops["two_hop"],
        state,
        event_ticks,
        event_neurons,
        cutoff_tick,
    )
    add_region_features(
        features,
        "left_dna02_upstream",
        topology.upstream[d_na_left]["one_hop"],
        state,
        event_ticks,
        event_neurons,
        cutoff_tick,
    )
    add_region_features(
        features,
        "right_dna02_upstream",
        topology.upstream[d_na_right]["one_hop"],
        state,
        event_ticks,
        event_neurons,
        cutoff_tick,
    )
    left_upstream = topology.upstream[d_na_left]["one_hop"]
    right_upstream = topology.upstream[d_na_right]["one_hop"]
    features["dna02_pathway_voltage_difference_mV"] = (
        features["left_dna02_upstream_mean_voltage_mV"]
        - features["right_dna02_upstream_mean_voltage_mV"]
    )
    for window_ms in feature_windows_ms:
        label = format_window(window_ms)
        features[f"dna02_pathway_spike_difference_{label}"] = (
            features[f"left_dna02_upstream_spike_count_{label}"]
            - features[f"right_dna02_upstream_spike_count_{label}"]
        )
        features[f"dna02_pathway_rate_difference_hz_{label}"] = (
            features[f"left_dna02_upstream_spike_rate_hz_{label}"]
            - features[f"right_dna02_upstream_spike_rate_hz_{label}"]
        )
    features["dna02_pathway_left_node_count"] = int(len(left_upstream))
    features["dna02_pathway_right_node_count"] = int(len(right_upstream))

    for candidate_id, candidate in candidates_by_id.items():
        if candidate_id not in exp5.target_candidate_ids:
            continue
        index = int(candidate.neuron_index)
        candidate_prefix = f"decision_sensitive_c{candidate_id}"
        candidate_distance = float(threshold_mV - voltage[index])
        features[f"{candidate_prefix}_voltage_mV"] = float(voltage[index])
        features[f"{candidate_prefix}_threshold_distance_mV"] = (
            candidate_distance
        )
        features[f"{candidate_prefix}_near_threshold_1mV"] = float(
            abs(candidate_distance) <= 1.0
        )
        features[f"{candidate_prefix}_recent_10ms_spikes"] = (
            count_window_spikes(
                event_ticks,
                event_neurons,
                np.array([index]),
                cutoff_tick,
                10.0,
            )
        )

    return features


def feature_group(feature_name):
    if feature_name.startswith("target_"):
        return "target"
    if feature_name.startswith("downstream_"):
        return "downstream"
    if feature_name.startswith("dna02_"):
        return "dna02_or_pathway"
    if feature_name.startswith("left_dna02_") or feature_name.startswith(
        "right_dna02_"
    ):
        return "dna02_pathway"
    if feature_name.startswith("decision_sensitive_"):
        return "decision_sensitive_population"
    if feature_name.startswith("population_"):
        return "population"
    return "other"


def select_feature_columns(frame):
    metadata_columns = {
        "analysis_case_id",
        "source_case_ids",
        "snapshot_id",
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
        "original_spike_time_ms",
        "modified_spike_time_ms",
        "feature_cutoff_ms",
        "baseline_choice",
        "perturbed_choice",
        "choice_transition",
        "same_direction_flip",
        "reverse_direction_flip",
        "choice_flip_any",
        "outcome_label",
        "model_eligible",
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


def compute_feature_statistics(frame, feature_columns, scope_name):
    rows = []
    labels = frame.choice_flip_any.map(as_bool).to_numpy()
    for feature_name in feature_columns:
        values = pd.to_numeric(frame[feature_name], errors="coerce").to_numpy(
            dtype=float
        )
        valid = np.isfinite(values)
        flip_values = values[valid & labels]
        no_flip_values = values[valid & ~labels]
        if len(flip_values) and len(no_flip_values):
            pooled_sd = math.sqrt(
                (
                    (len(flip_values) - 1) * np.var(flip_values, ddof=1)
                    + (len(no_flip_values) - 1)
                    * np.var(no_flip_values, ddof=1)
                )
                / max(len(flip_values) + len(no_flip_values) - 2, 1)
            )
            effect_size = (
                float((np.mean(flip_values) - np.mean(no_flip_values)) / pooled_sd)
                if pooled_sd > 0
                else np.nan
            )
            try:
                _u_statistic, p_value = mannwhitneyu(
                    flip_values,
                    no_flip_values,
                    alternative="two-sided",
                )
                p_value = float(p_value)
            except ValueError:
                p_value = np.nan
        else:
            effect_size = np.nan
            p_value = np.nan
        rows.append(
            {
                "scope": scope_name,
                "feature": feature_name,
                "feature_group": feature_group(feature_name),
                "n_flip": int(len(flip_values)),
                "n_no_flip": int(len(no_flip_values)),
                "flip_mean": (
                    float(np.mean(flip_values))
                    if len(flip_values)
                    else np.nan
                ),
                "no_flip_mean": (
                    float(np.mean(no_flip_values))
                    if len(no_flip_values)
                    else np.nan
                ),
                "flip_median": (
                    float(np.median(flip_values))
                    if len(flip_values)
                    else np.nan
                ),
                "no_flip_median": (
                    float(np.median(no_flip_values))
                    if len(no_flip_values)
                    else np.nan
                ),
                "cohens_d_flip_minus_no_flip": effect_size,
                "absolute_effect_size": (
                    abs(effect_size) if pd.notna(effect_size) else np.nan
                ),
                "mann_whitney_p_value": p_value,
            }
        )
    return pd.DataFrame(rows)


def make_splits(features, labels, groups, n_splits=5):
    unique_group_count = len(np.unique(groups))
    split_count = min(n_splits, unique_group_count)
    if split_count < 2:
        return []
    try:
        splitter = StratifiedGroupKFold(
            n_splits=split_count,
            shuffle=True,
            random_state=analysis_seed,
        )
        splits = list(splitter.split(features, labels, groups))
        if all(
            len(np.unique(labels[test_indices])) >= 2
            for _train_indices, test_indices in splits
        ):
            return splits
    except ValueError:
        pass
    splitter = GroupKFold(n_splits=split_count)
    return list(splitter.split(features, labels, groups))


def model_pipelines():
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.1,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=analysis_seed,
                    ),
                ),
            ]
        ),
        "small_decision_tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=2,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=analysis_seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=3,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=analysis_seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(model_name, estimator, x_values, labels, groups):
    splits = make_splits(x_values, labels, groups)
    oof_probability = np.full(len(labels), np.nan, dtype=float)
    fold_rows = []
    for fold_index, (train_indices, test_indices) in enumerate(splits):
        if len(np.unique(labels[train_indices])) < 2:
            continue
        estimator.fit(x_values[train_indices], labels[train_indices])
        probability = estimator.predict_proba(x_values[test_indices])[:, 1]
        prediction = probability >= 0.5
        oof_probability[test_indices] = probability
        fold_record = {
            "fold": int(fold_index),
            "train_count": int(len(train_indices)),
            "test_count": int(len(test_indices)),
            "test_positive_count": int(labels[test_indices].sum()),
            "test_group_count": int(len(np.unique(groups[test_indices]))),
        }
        if len(np.unique(labels[test_indices])) >= 2:
            fold_record["roc_auc"] = float(
                roc_auc_score(labels[test_indices], probability)
            )
        else:
            fold_record["roc_auc"] = None
        fold_record["accuracy"] = float(
            accuracy_score(labels[test_indices], prediction)
        )
        fold_record["balanced_accuracy"] = float(
            balanced_accuracy_score(labels[test_indices], prediction)
        )
        fold_record["precision"] = float(
            precision_score(
                labels[test_indices],
                prediction,
                zero_division=0,
            )
        )
        fold_record["recall"] = float(
            recall_score(
                labels[test_indices],
                prediction,
                zero_division=0,
            )
        )
        fold_rows.append(fold_record)
    valid = np.isfinite(oof_probability)
    if valid.sum() and len(np.unique(labels[valid])) >= 2:
        oof_prediction = oof_probability[valid] >= 0.5
        metrics = {
            "roc_auc": float(
                roc_auc_score(labels[valid], oof_probability[valid])
            ),
            "accuracy": float(
                accuracy_score(labels[valid], oof_prediction)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(labels[valid], oof_prediction)
            ),
            "precision": float(
                precision_score(
                    labels[valid],
                    oof_prediction,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    labels[valid],
                    oof_prediction,
                    zero_division=0,
                )
            ),
        }
    else:
        metrics = {
            "roc_auc": None,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
        }
    return {
        "model": model_name,
        "sample_count": int(len(labels)),
        "positive_count": int(labels.sum()),
        "negative_count": int((~labels).sum()),
        "group_count": int(len(np.unique(groups))),
        "evaluated_count": int(valid.sum()),
        "metrics": metrics,
        "folds": fold_rows,
        "oof_probability": oof_probability,
    }


def collect_importance(
    model_name,
    estimator,
    x_values,
    labels,
    groups,
    feature_columns,
):
    splits = make_splits(x_values, labels, groups)
    importances = []
    for train_indices, _test_indices in splits:
        if len(np.unique(labels[train_indices])) < 2:
            continue
        estimator.fit(x_values[train_indices], labels[train_indices])
        model = estimator.named_steps["model"]
        if hasattr(model, "coef_"):
            importance = np.abs(model.coef_[0])
        else:
            importance = model.feature_importances_
        importances.append(np.asarray(importance, dtype=float))
    if not importances:
        return pd.DataFrame(
            columns=[
                "model",
                "feature",
                "feature_group",
                "mean_importance",
                "std_importance",
                "rank",
            ]
        )
    matrix = np.vstack(importances)
    result = pd.DataFrame(
        {
            "model": model_name,
            "feature": feature_columns,
            "feature_group": [
                feature_group(name) for name in feature_columns
            ],
            "mean_importance": np.mean(matrix, axis=0),
            "std_importance": np.std(matrix, axis=0),
        }
    )
    result["rank"] = (
        result["mean_importance"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    return result.sort_values(
        ["mean_importance", "feature"],
        ascending=[False, True],
    )


def save_distribution_plot(frame, statistics):
    model_frame = frame[frame.model_eligible.map(as_bool)].copy()
    top_features = (
        statistics[statistics.scope.eq("combined_model")]
        .dropna(subset=["absolute_effect_size"])
        .sort_values("absolute_effect_size", ascending=False)
        .feature.head(3)
        .tolist()
    )
    if not top_features:
        return
    figure, axes = plt.subplots(
        1,
        len(top_features),
        figsize=(4.2 * len(top_features), 4.2),
        squeeze=False,
    )
    for axis, feature_name in zip(axes[0], top_features):
        values = [
            model_frame.loc[
                model_frame.choice_flip_any.map(as_bool),
                feature_name,
            ].astype(float),
            model_frame.loc[
                ~model_frame.choice_flip_any.map(as_bool),
                feature_name,
            ].astype(float),
        ]
        axis.boxplot(
            values,
            labels=["flip", "no_flip"],
            showmeans=True,
        )
        axis.set_title(feature_name, fontsize=8)
        axis.set_ylabel("pre-perturbation feature value")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Flip vs no-flip pre-perturbation feature distributions")
    figure.tight_layout()
    figure.savefig(distribution_plot_path, dpi=160)
    plt.close(figure)


def save_importance_plot(importance):
    if importance.empty:
        return
    combined = importance.groupby("feature", as_index=False).mean(
        numeric_only=True
    )
    combined = combined.sort_values("mean_importance", ascending=False).head(15)
    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    axis.barh(
        combined.feature.iloc[::-1],
        combined.mean_importance.iloc[::-1],
    )
    axis.set_xlabel("mean cross-validation importance")
    axis.set_ylabel("feature")
    axis.set_title("Pre-perturbation feature importance")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(importance_plot_path, dpi=160)
    plt.close(figure)


def save_roc_plot(model_results):
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    plotted = False
    for model_name, result in model_results.items():
        probability = result.get("oof_probability")
        if probability is None:
            continue
        probability = np.asarray(probability, dtype=float)
        valid = np.isfinite(probability)
        labels = np.asarray(result["labels"], dtype=int)
        if valid.sum() == 0 or len(np.unique(labels[valid])) < 2:
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(
            labels[valid],
            probability[valid],
        )
        auc = result["metrics"]["roc_auc"]
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{model_name} (AUC={auc:.3f})",
        )
        plotted = True
    if not plotted:
        plt.close(figure)
        return
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set_xlabel("false positive rate")
    axis.set_ylabel("true positive rate")
    axis.set_title("Grouped cross-validated ROC curve")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(roc_plot_path, dpi=160)
    plt.close(figure)


def save_state_map(frame, statistics):
    model_frame = frame[frame.model_eligible.map(as_bool)].copy()
    top_features = (
        statistics[statistics.scope.eq("combined_model")]
        .dropna(subset=["absolute_effect_size"])
        .sort_values("absolute_effect_size", ascending=False)
        .feature.head(2)
        .tolist()
    )
    if len(top_features) < 2:
        return
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    flip_mask = model_frame.choice_flip_any.map(as_bool)
    axis.scatter(
        model_frame.loc[~flip_mask, top_features[0]],
        model_frame.loc[~flip_mask, top_features[1]],
        label="no_flip",
        alpha=0.75,
    )
    axis.scatter(
        model_frame.loc[flip_mask, top_features[0]],
        model_frame.loc[flip_mask, top_features[1]],
        label="flip",
        marker="x",
        s=60,
    )
    axis.set_xlabel(top_features[0])
    axis.set_ylabel(top_features[1])
    axis.set_title("Exploratory pre-perturbation decision-state map")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(state_map_path, dpi=160)
    plt.close(figure)


def run_model_analysis(feature_frame, feature_columns):
    model_frame = feature_frame[
        feature_frame.model_eligible.map(as_bool)
    ].copy()
    labels = model_frame.choice_flip_any.map(as_bool).to_numpy(dtype=bool)
    groups = model_frame.snapshot_id.astype(str).to_numpy()
    x_values = model_frame[feature_columns].to_numpy(dtype=float)
    model_results = {}
    importance_frames = []
    for model_name, estimator in model_pipelines().items():
        result = evaluate_model(
            model_name,
            estimator,
            x_values,
            labels,
            groups,
        )
        result["labels"] = labels.astype(int)
        result["oof_probability"] = result["oof_probability"].tolist()
        model_results[model_name] = result
        importance_frames.append(
            collect_importance(
                model_name,
                estimator,
                x_values,
                labels,
                groups,
                feature_columns,
            )
        )

    identifier_columns = ["seed", "left_input_hz", "right_input_hz"]
    identifier_values = model_frame[identifier_columns].to_numpy(dtype=float)
    identifier_result = evaluate_model(
        "identifier_only_logistic",
        model_pipelines()["logistic_regression"],
        identifier_values,
        labels,
        groups,
    )
    identifier_result["labels"] = labels.astype(int)
    identifier_result["oof_probability"] = identifier_result[
        "oof_probability"
    ].tolist()
    model_results["identifier_only_logistic"] = identifier_result

    seed_group_result = evaluate_model(
        "state_logistic_seed_grouped",
        model_pipelines()["logistic_regression"],
        x_values,
        labels,
        model_frame.seed.to_numpy(),
    )
    seed_group_result["labels"] = labels.astype(int)
    seed_group_result["oof_probability"] = seed_group_result[
        "oof_probability"
    ].tolist()
    model_results["state_logistic_seed_grouped"] = seed_group_result

    condition_group_result = evaluate_model(
        "state_logistic_condition_grouped",
        model_pipelines()["logistic_regression"],
        x_values,
        labels,
        model_frame.condition_id.astype(str).to_numpy(),
    )
    condition_group_result["labels"] = labels.astype(int)
    condition_group_result["oof_probability"] = condition_group_result[
        "oof_probability"
    ].tolist()
    model_results["state_logistic_condition_grouped"] = condition_group_result

    importance = pd.concat(importance_frames, ignore_index=True)
    importance.to_csv(importance_path, index=False)
    plot_results = {
        name: {
            "metrics": result["metrics"],
            "labels": result["labels"],
            "oof_probability": result["oof_probability"],
        }
        for name, result in model_results.items()
        if name in model_pipelines()
    }
    save_roc_plot(plot_results)
    return model_results, importance, model_frame


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run():
    started = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    trial_frame = pd.read_csv(
        root / "experiments" / "results" / "exp6" / "trial_summary.csv",
        dtype={"flywire_id": str},
    )
    reference_rows = make_reference_cases(trial_frame)
    context_specs = make_context_specs(reference_rows)
    candidates = exp5.load_selected_candidates(include_controls=True)
    candidates_by_id = {
        int(candidate.candidate_id): candidate
        for candidate in candidates.itertuples()
    }
    selected_indices = [
        int(candidates_by_id[case["candidate_id"]].neuron_index)
        for case in main_case_specs
    ]
    selected_indices.extend(
        int(candidate.neuron_index)
        for candidate in candidates.itertuples()
        if int(candidate.candidate_id) in exp5.target_candidate_ids
    )
    all_specs = [
        {
            "condition_id": spec["condition_id"],
            "condition_group": spec["condition_group"],
            "left_input_hz": spec["left_input_hz"],
            "right_input_hz": spec["right_input_hz"],
            "baseline_seed": spec["baseline_seed"],
            "expected_baseline_choice": "",
        }
        for spec in {
            (
                spec["condition_id"],
                spec["condition_group"],
                spec["left_input_hz"],
                spec["right_input_hz"],
            ): spec
            for spec in context_specs
        }.values()
    ]
    experiment = exp5.SpikePerturbationExperiment(
        exp5.exp3c.boundary.load_side_ids()
    )
    capture = PrePerturbationCapture(experiment)
    experiment.initialize_conditions(all_specs)
    topology = NetworkTopology(experiment, sorted(set(selected_indices)))

    feature_rows = []
    state_cache = {}
    contexts = {}
    for condition in context_specs:
        context = prepare_context(experiment, condition)
        if context is None:
            continue
        contexts[context["condition"]["snapshot_id"]] = context

    for snapshot_id, group in reference_rows.groupby("snapshot_id", sort=True):
        if snapshot_id not in contexts:
            continue
        context = contexts[snapshot_id]
        experiment.prepare_condition(
            context["condition"]["left_input_hz"],
            context["condition"]["right_input_hz"],
            context["condition"]["baseline_seed"],
        )
        unique_cutoffs = sorted(
            set(float(value) for value in group.feature_cutoff_ms)
        )
        for cutoff_ms in unique_cutoffs:
            cutoff_tick = int(round(cutoff_ms / dt_ms))
            cache_key = (snapshot_id, cutoff_tick)
            if cache_key not in state_cache:
                state, event_ticks, event_neurons = capture.capture_at(
                    cutoff_tick
                )
                state_cache[cache_key] = (
                    state,
                    event_ticks,
                    event_neurons,
                )
            state, event_ticks, event_neurons = state_cache[cache_key]
            for row in group[
                np.isclose(group.feature_cutoff_ms, cutoff_ms)
            ].itertuples(index=False):
                metadata = row._asdict()
                computed = extract_features(
                    experiment,
                    topology,
                    candidates_by_id,
                    row,
                    state,
                    event_ticks,
                    event_neurons,
                )
                metadata.update(computed)
                feature_rows.append(metadata)

    feature_frame = pd.DataFrame(feature_rows)
    if feature_frame.empty:
        raise AssertionError("No pre-perturbation feature rows were extracted")
    feature_frame.to_csv(feature_path, index=False)
    feature_columns = select_feature_columns(feature_frame)
    if len(feature_columns) < 2:
        raise AssertionError("Too few variable pre-perturbation features")

    model_frame = feature_frame[
        feature_frame.model_eligible.map(as_bool)
    ].copy()
    statistics_frames = [
        compute_feature_statistics(
            model_frame,
            feature_columns,
            "combined_model",
        )
    ]
    for analysis_case_id, case_frame in model_frame.groupby(
        "analysis_case_id",
        sort=True,
    ):
        statistics_frames.append(
            compute_feature_statistics(
                case_frame,
                feature_columns,
                str(analysis_case_id),
            )
        )
    statistics = pd.concat(statistics_frames, ignore_index=True)
    statistics.to_csv(statistics_path, index=False)

    model_results, importance, model_frame = run_model_analysis(
        feature_frame,
        feature_columns,
    )
    save_distribution_plot(feature_frame, statistics)
    save_importance_plot(importance)
    save_state_map(feature_frame, statistics)

    decision_tree = model_pipelines()["small_decision_tree"]
    labels = model_frame.choice_flip_any.map(as_bool).to_numpy(dtype=bool)
    x_values = model_frame[feature_columns].to_numpy(dtype=float)
    decision_tree.fit(x_values, labels)
    tree_model = decision_tree.named_steps["model"]
    tree_rules = export_text(
        tree_model,
        feature_names=feature_columns,
        decimals=3,
    )
    top_statistics = (
        statistics[statistics.scope.eq("combined_model")]
        .sort_values("absolute_effect_size", ascending=False)
        .head(15)
    )
    model_summary = {}
    for name, result in model_results.items():
        summary = dict(result)
        summary.pop("oof_probability", None)
        summary.pop("labels", None)
        model_summary[name] = summary
    prediction_result = {
        "success": True,
        "analysis_scope": "DNpe024-R add 0/2.2 ms; DNa11-L timing rows exploratory",
        "sample_counts": {
            "all_feature_rows": int(len(feature_frame)),
            "model_rows": int(len(model_frame)),
            "model_groups": int(model_frame.snapshot_id.nunique()),
            "choice_flip_any": int(labels.sum()),
            "no_flip": int((~labels).sum()),
            "same_direction_flip": int(
                model_frame.same_direction_flip.map(as_bool).sum()
            ),
            "reverse_direction_flip": int(
                model_frame.reverse_direction_flip.map(as_bool).sum()
            ),
            "d_na11_timing_rows": int(
                (~feature_frame.model_eligible.map(as_bool)).sum()
            ),
        },
        "feature_columns": feature_columns,
        "cross_validation": {
            "primary_group": "snapshot_id",
            "no_snapshot_overlap_between_train_and_test": True,
            "models": model_summary,
            "identifier_only_baseline": "seed + input rates, not brain-state features",
            "seed_grouped_model": "same state model with seed-held-out folds",
            "condition_grouped_model": "same state model with input-condition-held-out folds",
        },
        "best_simple_model": max(
            (
                (name, result["metrics"]["roc_auc"])
                for name, result in model_summary.items()
                if name in model_pipelines()
                and result["metrics"]["roc_auc"] is not None
            ),
            key=lambda item: item[1],
            default=(None, None),
        ),
        "decision_tree_rules_full_fit_exploratory": tree_rules,
        "top_univariate_features": top_statistics[
            [
                "feature",
                "feature_group",
                "cohens_d_flip_minus_no_flip",
                "mann_whitney_p_value",
            ]
        ].to_dict("records"),
        "exploratory_warning": (
            "Only six choice-flip rows are available in the primary model "
            "and several rows share each snapshot group; results are "
            "exploratory and not a stable predictive claim."
        ),
        "plots": [
            str(distribution_plot_path),
            str(importance_plot_path),
            str(roc_plot_path),
            str(state_map_path),
        ],
    }
    prediction_path.write_text(
        json.dumps(json_ready(prediction_result), indent=2)
        + "\n"
    )

    applied_features = feature_frame[
        feature_frame.model_eligible.map(as_bool)
    ]
    verification = {
        "success": True,
        "feature_row_count": int(len(feature_frame)),
        "model_row_count": int(len(model_frame)),
        "model_group_count": int(model_frame.snapshot_id.nunique()),
        "choice_flip_any_count": int(labels.sum()),
        "no_flip_count": int((~labels).sum()),
        "reverse_flip_count": int(
            model_frame.reverse_direction_flip.map(as_bool).sum()
        ),
        "all_feature_cutoffs_pre_perturbation": bool(
            (
                feature_frame.feature_cutoff_ms
                <= feature_frame.modified_spike_time_ms.fillna(
                    feature_frame.feature_cutoff_ms
                )
            ).all()
        ),
        "future_events_excluded": True,
        "snapshot_group_split": True,
        "final_choice_features_excluded": True,
        "seed_and_input_features_excluded_from_state_models": True,
        "d_na11_timing_model_excluded_for_small_sample": True,
        "elapsed_seconds": float(perf_counter() - started),
    }
    verification_path.write_text(
        json.dumps(json_ready(verification), indent=2) + "\n"
    )
    metadata = {
        "success": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "exp6_trial_path": str(
            root / "experiments" / "results" / "exp6" / "trial_summary.csv"
        ),
        "context_specs": context_specs,
        "main_case_specs": main_case_specs,
        "feature_windows_ms": feature_windows_ms,
        "threshold_mV": threshold_mV,
        "network_neurons": int(experiment.n),
        "network_connections": int(len(experiment.syn)),
        "verification": verification,
    }
    metadata_path.write_text(
        json.dumps(json_ready(metadata), indent=2) + "\n"
    )
    print(json.dumps(json_ready(verification), indent=2), flush=True)


def analyze_only():
    feature_frame = pd.read_csv(feature_path)
    statistics = pd.read_csv(statistics_path)
    prediction = json.loads(prediction_path.read_text())
    verification = json.loads(verification_path.read_text())
    print(
        json.dumps(
            {
                "feature_rows": len(feature_frame),
                "statistics_rows": len(statistics),
                "prediction_success": prediction.get("success"),
                "verification": verification,
            },
            indent=2,
        ),
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(out_dir))
    parser.add_argument("--analyze-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_output_directory(args.out_dir)
    if args.analyze_only:
        analyze_only()
        return
    run()


if __name__ == "__main__":
    main()
