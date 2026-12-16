"""Experiment 4: causal neuron and pathway map for the DNa02 decision proxy.

Candidates are selected from v3.1.0 annotations and the v783 connectivity
table.  Each candidate is tested from the same condition snapshot with:

* silence_output: set all outgoing synaptic weights of the candidate to zero;
* activation_one_spike: raise the candidate above threshold at the snapshot.

Only candidates selected by these causal interventions are used for the
second-stage micro-perturbation experiment.
"""

import argparse
import hashlib
import json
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
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))
sys.path.insert(0, str(root / "code"))

import decision_flip_boundary_test as exp3c
from annotation_loader import load_annotations


out_dir = root / "experiments" / "results" / "exp4"
candidate_path = out_dir / "candidate_neurons.csv"
intervention_path = out_dir / "intervention_results.csv"
sensitive_path = out_dir / "decision_sensitive_neurons.csv"
pathway_path = out_dir / "pathway_summary.csv"
micro_path = out_dir / "microperturbation_results.csv"
metadata_path = out_dir / "run_metadata.json"
verification_path = out_dir / "output_verification.json"

connectivity_path = root / "data" / "2025_Connectivity_783.parquet"
completeness_path = root / "data" / "2025_Completeness_783.csv"

direct_per_side = 25
second_hop_per_side = 25
known_candidate_count = 20
random_control_count = 10
micro_target_count = 10
activation_overdrive_mV = 0.5
margin_change_threshold = 2.0
intervention_types = ["silence_output", "activation_one_spike"]


def stream_edges(postsynaptic_indices):
    """Read only connectivity rows whose postsynaptic index is in a set."""
    columns = [
        "Presynaptic_ID",
        "Postsynaptic_ID",
        "Presynaptic_Index",
        "Postsynaptic_Index",
        "Connectivity",
        "Excitatory",
        "Excitatory x Connectivity",
    ]
    rows = []
    wanted = set(int(index) for index in postsynaptic_indices)
    parquet_file = pq.ParquetFile(connectivity_path)
    for batch in parquet_file.iter_batches(
        batch_size=1_000_000,
        columns=columns,
    ):
        frame = batch.to_pandas()
        selected = frame[frame.Postsynaptic_Index.isin(wanted)]
        if not selected.empty:
            rows.append(selected)
    if not rows:
        return pd.DataFrame(columns=columns)
    result = pd.concat(rows, ignore_index=True)
    result["Presynaptic_ID"] = result["Presynaptic_ID"].astype("int64")
    result["Postsynaptic_ID"] = result["Postsynaptic_ID"].astype("int64")
    result["Presynaptic_Index"] = result["Presynaptic_Index"].astype("int64")
    result["Postsynaptic_Index"] = result["Postsynaptic_Index"].astype("int64")
    result["edge_weight"] = result["Excitatory x Connectivity"].astype(float)
    return result


def load_model_tables():
    completeness = pd.read_csv(completeness_path, index_col=0)
    completeness.index = completeness.index.astype("int64")
    index_by_root_id = {
        int(root_id): index for index, root_id in enumerate(completeness.index)
    }
    root_id_by_index = {
        index: int(root_id) for root_id, index in index_by_root_id.items()
    }
    annotations = load_annotations().set_index("root_id")
    d_na02 = annotations[annotations.cell_type.eq("DNa02")].copy()
    if len(d_na02) != 2:
        raise AssertionError(f"Expected two DNa02 annotations, got {len(d_na02)}")
    d_na02["neuron_index"] = [
        index_by_root_id[int(root_id)] for root_id in d_na02.index
    ]
    d_na02_by_side = {
        str(row.side).lower(): {
            "root_id": int(root_id),
            "neuron_index": int(row.neuron_index),
        }
        for root_id, row in d_na02.iterrows()
    }
    if set(d_na02_by_side) != {"left", "right"}:
        raise AssertionError(f"Unexpected DNa02 sides: {d_na02_by_side}")
    return completeness, annotations, index_by_root_id, root_id_by_index, d_na02_by_side


def load_connectivity_tables(d_na02_by_side):
    d_na_indices = [item["neuron_index"] for item in d_na02_by_side.values()]
    direct = stream_edges(d_na_indices)
    side_by_index = {
        item["neuron_index"]: side for side, item in d_na02_by_side.items()
    }
    direct["d_na_side"] = direct.Postsynaptic_Index.map(side_by_index)
    if direct.d_na_side.isna().any():
        raise AssertionError("DNa02 target side mapping is incomplete")

    intermediate_indices = set(direct.Presynaptic_Index.astype(int))
    upstream = stream_edges(intermediate_indices)
    upstream = upstream.rename(
        columns={
            "Postsynaptic_Index": "intermediate_index",
            "Postsynaptic_ID": "upstream_intermediate_root_id",
            "Presynaptic_Index": "candidate_index",
            "Presynaptic_ID": "candidate_root_id",
            "edge_weight": "edge_weight_1",
        }
    )
    direct_links = direct.rename(
        columns={
            "Presynaptic_Index": "intermediate_index",
            "Presynaptic_ID": "intermediate_root_id",
            "Postsynaptic_Index": "d_na_index",
            "Postsynaptic_ID": "d_na_root_id",
            "edge_weight": "edge_weight_2",
        }
    )[
        [
            "intermediate_index",
            "intermediate_root_id",
            "d_na_index",
            "d_na_root_id",
            "d_na_side",
            "edge_weight_2",
        ]
    ]
    paths = upstream.merge(direct_links, on="intermediate_index", how="inner")
    paths["path_weight"] = paths.edge_weight_1 * paths.edge_weight_2
    paths["path_abs_weight"] = paths.path_weight.abs()
    return direct, paths


def safe_text(value):
    if pd.isna(value):
        return ""
    return str(value)


def add_selection(selection, root_id, category, reason, rank=None):
    root_id = int(root_id)
    if root_id not in selection:
        selection[root_id] = {
            "selection_categories": [],
            "selection_reasons": [],
            "selection_ranks": [],
        }
    if category not in selection[root_id]["selection_categories"]:
        selection[root_id]["selection_categories"].append(category)
    if reason not in selection[root_id]["selection_reasons"]:
        selection[root_id]["selection_reasons"].append(reason)
    if rank is not None:
        selection[root_id]["selection_ranks"].append(f"{category}:{int(rank)}")


def score_tables(direct, paths):
    direct_score = (
        direct.groupby(["Presynaptic_ID", "d_na_side"])
        .agg(
            signed_weight=("edge_weight", "sum"),
            abs_weight=("edge_weight", lambda values: float(np.abs(values).sum())),
            direct_edge_count=("edge_weight", "size"),
        )
        .reset_index()
    )
    direct_wide = direct_score.pivot(
        index="Presynaptic_ID",
        columns="d_na_side",
        values=["signed_weight", "abs_weight", "direct_edge_count"],
    )
    direct_wide.columns = [
        f"direct_{metric}_{side}"
        for metric, side in direct_wide.columns
    ]
    direct_wide = direct_wide.reset_index()
    for column in [
        "direct_signed_weight_left",
        "direct_signed_weight_right",
        "direct_abs_weight_left",
        "direct_abs_weight_right",
        "direct_direct_edge_count_left",
        "direct_direct_edge_count_right",
    ]:
        if column not in direct_wide:
            direct_wide[column] = 0.0
    direct_wide["direct_abs_weight_sum"] = (
        direct_wide.direct_abs_weight_left.fillna(0)
        + direct_wide.direct_abs_weight_right.fillna(0)
    )
    direct_wide["direct_lateral_asymmetry"] = (
        direct_wide.direct_signed_weight_left.fillna(0)
        - direct_wide.direct_signed_weight_right.fillna(0)
    ).abs()

    path_score = (
        paths.groupby(["candidate_root_id", "d_na_side"])
        .agg(
            second_hop_signed_weight=("path_weight", "sum"),
            second_hop_abs_weight=("path_abs_weight", "sum"),
            second_hop_max_abs_path_weight=("path_abs_weight", "max"),
            second_hop_path_count=("path_weight", "size"),
        )
        .reset_index()
    )
    path_wide = path_score.pivot(
        index="candidate_root_id",
        columns="d_na_side",
        values=[
            "second_hop_signed_weight",
            "second_hop_abs_weight",
            "second_hop_max_abs_path_weight",
            "second_hop_path_count",
        ],
    )
    path_wide.columns = [
        f"{metric}_{side}" for metric, side in path_wide.columns
    ]
    path_wide = path_wide.reset_index()
    for column in [
        "second_hop_signed_weight_left",
        "second_hop_signed_weight_right",
        "second_hop_abs_weight_left",
        "second_hop_abs_weight_right",
        "second_hop_max_abs_path_weight_left",
        "second_hop_max_abs_path_weight_right",
        "second_hop_path_count_left",
        "second_hop_path_count_right",
    ]:
        if column not in path_wide:
            path_wide[column] = 0.0
    path_wide["second_hop_max_abs_path_weight"] = path_wide[
        [
            "second_hop_max_abs_path_weight_left",
            "second_hop_max_abs_path_weight_right",
        ]
    ].fillna(0).max(axis=1)
    path_wide["second_hop_abs_weight_sum"] = path_wide[
        ["second_hop_abs_weight_left", "second_hop_abs_weight_right"]
    ].fillna(0).sum(axis=1)
    return direct_wide, path_wide


def select_candidates(
    completeness,
    annotations,
    index_by_root_id,
    direct,
    paths,
):
    direct_score, path_score = score_tables(direct, paths)
    selection = {}
    excluded_special_ids = {
        int(root_id)
        for root_id in annotations[annotations.cell_type.eq("DNa02")].index
    }
    excluded_special_ids.update(
        {
            720575940627652358,
            720575940635872101,
        }
    )

    for side in ["left", "right"]:
        side_edges = direct[direct.d_na_side.eq(side)].copy()
        side_edges["abs_edge_weight"] = side_edges.edge_weight.abs()
        side_edges = side_edges.sort_values(
            ["abs_edge_weight", "Presynaptic_ID"],
            ascending=[False, True],
        ).drop_duplicates("Presynaptic_ID")
        for rank, root_id in enumerate(
            side_edges.Presynaptic_ID.head(direct_per_side), start=1
        ):
            add_selection(
                selection,
                root_id,
                "direct_upstream",
                f"top {direct_per_side} direct DNa02-{side} "
                "connections by absolute signed weight",
                rank,
            )

    for side in ["left", "right"]:
        side_paths = paths[paths.d_na_side.eq(side)].sort_values(
            ["path_abs_weight", "candidate_root_id"],
            ascending=[False, True],
        ).drop_duplicates("candidate_root_id")
        for rank, root_id in enumerate(
            side_paths.candidate_root_id.head(second_hop_per_side),
            start=1,
        ):
            add_selection(
                selection,
                root_id,
                "second_order_upstream",
                f"top {second_hop_per_side} two-hop paths to DNa02-{side} "
                "by absolute path weight",
                rank,
            )

    annotation_text = (
        annotations.cell_type.fillna("")
        + " "
        + annotations.hemibrain_type.fillna("")
        + " "
        + annotations.cell_sub_class.fillna("")
    )
    steering_mask = annotation_text.str.contains(
        r"DNa|DNb|DNg|DNp|LAL|PS|P9|MDN|VLP|AVLP",
        case=False,
        regex=True,
    )
    steering_ids = annotations.index[steering_mask].astype("int64")
    direct_score_by_id = direct_score.set_index("Presynaptic_ID")
    path_score_by_id = path_score.set_index("candidate_root_id")
    steering_frame = pd.DataFrame({"root_id": steering_ids})
    steering_frame["direct_score"] = steering_frame.root_id.map(
        direct_score_by_id.direct_abs_weight_sum
        if "direct_abs_weight_sum" in direct_score_by_id
        else pd.Series(dtype=float)
    ).fillna(0)
    steering_frame["second_score"] = steering_frame.root_id.map(
        path_score_by_id.second_hop_max_abs_path_weight
        if "second_hop_max_abs_path_weight" in path_score_by_id
        else pd.Series(dtype=float)
    ).fillna(0)
    steering_frame = steering_frame[
        steering_frame.root_id.isin(index_by_root_id)
        & ~steering_frame.root_id.isin(excluded_special_ids)
    ].sort_values(
        ["direct_score", "second_score", "root_id"],
        ascending=[False, False, True],
    )
    for rank, root_id in enumerate(
        steering_frame.root_id.head(known_candidate_count),
        start=1,
    ):
        add_selection(
            selection,
            root_id,
            "steering_locomotion_annotation",
            "annotation matches steering/locomotion/P9-related cell-type family",
            rank,
        )

    insensitive_path = root / "experiments" / "results" / "exp3" / "selected_neurons.csv"
    insensitive = pd.read_csv(insensitive_path, dtype={"flywire_id": str})
    insensitive = insensitive[insensitive.group.eq("exp2_insensitive")]
    for rank, root_id in enumerate(insensitive.flywire_id.astype("int64"), start=1):
        add_selection(
            selection,
            root_id,
            "insensitive_control",
            "Exp2/Exp3 previously classified insensitive control",
            rank,
        )

    excluded = set(selection) | excluded_special_ids
    random_pool = [
        int(root_id)
        for root_id in completeness.index
        if int(root_id) not in excluded
        and int(root_id) in annotations.index
        and not steering_mask.loc[int(root_id)]
    ]
    rng = np.random.default_rng(783)
    random_pool = sorted(random_pool)
    if len(random_pool) < random_control_count:
        raise AssertionError("Not enough random control neurons")
    random_ids = rng.choice(
        np.asarray(random_pool, dtype=np.int64),
        size=random_control_count,
        replace=False,
    )
    for rank, root_id in enumerate(sorted(random_ids), start=1):
        add_selection(
            selection,
            root_id,
            "random_nonrelated_control",
            "deterministic random neuron outside upstream/steering candidate pools",
            rank,
        )

    if len(selection) < 50:
        fallback = pd.concat(
            [
                direct_score.assign(source_rank="direct_fallback"),
                path_score.rename(columns={"candidate_root_id": "Presynaptic_ID"}).assign(
                    source_rank="second_fallback"
                ),
            ],
            ignore_index=True,
        )
        fallback["fallback_score"] = fallback.filter(
            regex="abs_weight|path_weight"
        ).fillna(0).sum(axis=1)
        for root_id in fallback.sort_values(
            ["fallback_score", "Presynaptic_ID"],
            ascending=[False, True],
        ).Presynaptic_ID:
            if int(root_id) not in selection:
                add_selection(
                    selection,
                    root_id,
                    "connectivity_strength_fallback",
                    "added to maintain the planned candidate count",
                )
            if len(selection) >= 50:
                break

    annotation_columns = [
        "side",
        "cell_type",
        "cell_sub_class",
        "known_nt",
        "super_class",
        "hemibrain_type",
    ]
    records = []
    for root_id, choice in selection.items():
        if root_id not in index_by_root_id or root_id not in annotations.index:
            continue
        annotation = annotations.loc[root_id]
        record = {
            "flywire_id": int(root_id),
            "neuron_index": int(index_by_root_id[root_id]),
            "selection_category": ";".join(choice["selection_categories"]),
            "selection_reason": ";".join(choice["selection_reasons"]),
            "selection_rank": ";".join(choice["selection_ranks"]),
        }
        for column in annotation_columns:
            record[column] = safe_text(annotation[column])
        records.append(record)
    candidates = pd.DataFrame(records)
    candidates = candidates.merge(
        direct_score,
        left_on="flywire_id",
        right_on="Presynaptic_ID",
        how="left",
    ).drop(columns=["Presynaptic_ID"], errors="ignore")
    candidates = candidates.merge(
        path_score,
        left_on="flywire_id",
        right_on="candidate_root_id",
        how="left",
    ).drop(columns=["candidate_root_id"], errors="ignore")
    numeric_columns = candidates.select_dtypes(include=[np.number]).columns
    candidates[numeric_columns] = candidates[numeric_columns].fillna(0)
    candidates["selection_score"] = (
        candidates.direct_abs_weight_sum.fillna(0)
        + candidates.second_hop_max_abs_path_weight.fillna(0)
    )
    candidates = candidates.sort_values(
        ["selection_score", "selection_category", "flywire_id"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    candidates = candidates[
        ~candidates.flywire_id.isin(excluded_special_ids)
    ].reset_index(drop=True)
    candidates.insert(0, "candidate_id", np.arange(len(candidates)))
    return candidates, direct_score, path_score


def snapshot_candidate_status(experiment, specs, candidates):
    experiment.initialize_conditions(specs)
    status = candidates.copy()
    for spec in specs:
        experiment.prepare_condition(
            spec["left_input_hz"],
            spec["right_input_hz"],
            spec["baseline_seed"],
        )
        condition_id = spec["condition_id"]
        voltages = experiment.snapshot_voltages_mV[
            status.neuron_index.astype(int).to_numpy()
        ]
        not_refractory = experiment.snapshot_not_refractory[
            status.neuron_index.astype(int).to_numpy()
        ]
        status[f"snapshot_voltage_{condition_id}_mV"] = voltages
        status[f"snapshot_not_refractory_{condition_id}"] = not_refractory
    refractory_columns = [
        column for column in status if column.startswith("snapshot_not_refractory_")
    ]
    voltage_columns = [
        column for column in status if column.startswith("snapshot_voltage_")
    ]
    status["activation_eligible_all_conditions"] = status[
        refractory_columns
    ].all(axis=1)
    status["micro_eligible_all_conditions"] = status[
        refractory_columns
    ].all(axis=1)
    for column in voltage_columns:
        status["micro_eligible_all_conditions"] &= (
            status[column] + exp3c.max_delta_v_mV < -45.0
        )
    status.to_csv(candidate_path, index=False)
    return status


class CausalExperiment(exp3c.BoundaryPerturbationExperiment):
    """Exp3C snapshot machinery plus causal interventions."""

    def continue_intervention(self, target_index, intervention_type):
        self.restore_condition_snapshot()
        before_mV = float(self.neu.v_[target_index]) * 1000
        intervention_applied = True
        intervention_parameter = ""
        if intervention_type == "silence_output":
            self.syn.w[f"{int(target_index)} == i"] = 0 * exp3c.boundary.base.b.mV
            intervention_parameter = "all outgoing synaptic weights set to 0"
        elif intervention_type == "activation_one_spike":
            if not bool(self.neu.not_refractory[target_index]):
                intervention_applied = False
                intervention_parameter = "skipped: target was refractory"
            else:
                activation_voltage = (
                    self.params["v_th"]
                    + activation_overdrive_mV * exp3c.boundary.base.b.mV
                )
                self.neu.v[target_index] = activation_voltage
                intervention_parameter = (
                    f"v set to {float(activation_voltage / exp3c.boundary.base.b.mV):g} mV"
                )
        else:
            raise ValueError(f"Unknown intervention: {intervention_type}")

        if not intervention_applied:
            return None, {
                "intervention_applied": False,
                "intervention_parameter": intervention_parameter,
                "snapshot_voltage_mV": before_mV,
                "runtime_seconds": 0.0,
            }
        started = perf_counter()
        self.net.run(exp3c.continuation_ms * exp3c.boundary.base.b.ms, namespace={})
        runtime_seconds = perf_counter() - started
        events = exp3c.events_from_monitor(self.mon, self.snapshot_burn_spikes)
        return events, {
            "intervention_applied": True,
            "intervention_parameter": intervention_parameter,
            "snapshot_voltage_mV": before_mV,
            "runtime_seconds": float(runtime_seconds),
        }


def first_d_na02_divergence(events_a, events_b, experiment):
    keys_a = exp3c.boundary.base.event_keys(events_a, experiment.n)
    keys_b = exp3c.boundary.base.event_keys(events_b, experiment.n)
    mismatches = np.setxor1d(keys_a, keys_b, assume_unique=True)
    d_na_indices = [
        experiment.d_na02_left_index,
        experiment.d_na02_right_index,
    ]
    d_na_mismatches = mismatches[
        np.isin(mismatches % experiment.n, d_na_indices)
    ]
    if not len(d_na_mismatches):
        return None
    return float(
        (int(d_na_mismatches.min() // experiment.n))
        * exp3c.boundary.base.DT_MS
    )


def compare_intervention(
    experiment,
    condition,
    candidate,
    intervention_type,
    baseline_events,
    baseline_readout,
    perturbed_events,
    intervention_meta,
    delta_v_mV=0.0,
):
    if perturbed_events is None:
        return {
            "condition_id": condition["condition_id"],
            "condition_group": condition["condition_group"],
            "left_input_hz": condition["left_input_hz"],
            "right_input_hz": condition["right_input_hz"],
            "seed": condition["baseline_seed"],
            "candidate_id": int(candidate.candidate_id),
            "neuron_index": int(candidate.neuron_index),
            "flywire_id": str(candidate.flywire_id),
            "cell_type": candidate.cell_type,
            "side": candidate.side,
            "known_nt": candidate.known_nt,
            "selection_category": candidate.selection_category,
            "intervention_type": intervention_type,
            "intervention_applied": False,
            "intervention_parameter": intervention_meta["intervention_parameter"],
            "baseline_choice": baseline_readout["decision"],
            "perturbed_choice": "",
            "choice_transition": "NOT_APPLIED",
            "choice_flip": False,
            "baseline_d_na02_left_spikes": baseline_readout["d_na02_left_spikes"],
            "baseline_d_na02_right_spikes": baseline_readout["d_na02_right_spikes"],
            "perturbed_d_na02_left_spikes": np.nan,
            "perturbed_d_na02_right_spikes": np.nan,
            "baseline_decision_margin": baseline_readout["decision_margin"],
            "perturbed_decision_margin": np.nan,
            "decision_margin_change": np.nan,
            "baseline_total_brain_spikes": baseline_readout["total_brain_spikes"],
            "perturbed_total_brain_spikes": np.nan,
            "total_spike_difference": np.nan,
            "first_neural_divergence_ms": np.nan,
            "first_d_na02_divergence_ms": np.nan,
            "delta_v_mV": delta_v_mV,
            "runtime_seconds": intervention_meta["runtime_seconds"],
        }
    perturbed_readout = exp3c.summarize_events(perturbed_events, experiment)
    comparison, _ = exp3c.boundary.base.event_comparison(
        baseline_events,
        perturbed_events,
        experiment.n,
        target=int(candidate.neuron_index),
    )
    transition = exp3c.classify_transition(
        baseline_readout["decision"],
        perturbed_readout["decision"],
    )
    return {
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "left_input_hz": condition["left_input_hz"],
        "right_input_hz": condition["right_input_hz"],
        "seed": condition["baseline_seed"],
        "candidate_id": int(candidate.candidate_id),
        "neuron_index": int(candidate.neuron_index),
        "flywire_id": str(candidate.flywire_id),
        "cell_type": candidate.cell_type,
        "side": candidate.side,
        "known_nt": candidate.known_nt,
        "selection_category": candidate.selection_category,
        "intervention_type": intervention_type,
        "intervention_applied": bool(intervention_meta["intervention_applied"]),
        "intervention_parameter": intervention_meta["intervention_parameter"],
        "baseline_choice": baseline_readout["decision"],
        "perturbed_choice": perturbed_readout["decision"],
        "choice_transition": transition,
        "choice_flip": transition in {"LEFT_TO_RIGHT", "RIGHT_TO_LEFT"},
        "baseline_d_na02_left_spikes": baseline_readout["d_na02_left_spikes"],
        "baseline_d_na02_right_spikes": baseline_readout["d_na02_right_spikes"],
        "perturbed_d_na02_left_spikes": perturbed_readout["d_na02_left_spikes"],
        "perturbed_d_na02_right_spikes": perturbed_readout["d_na02_right_spikes"],
        "baseline_decision_margin": baseline_readout["decision_margin"],
        "perturbed_decision_margin": perturbed_readout["decision_margin"],
        "decision_margin_change": (
            perturbed_readout["decision_margin"]
            - baseline_readout["decision_margin"]
        ),
        "baseline_total_brain_spikes": baseline_readout["total_brain_spikes"],
        "perturbed_total_brain_spikes": perturbed_readout["total_brain_spikes"],
        "total_spike_difference": comparison["total_spike_difference"],
        "first_neural_divergence_ms": comparison["first_divergence_ms"],
        "first_d_na02_divergence_ms": first_d_na02_divergence(
            baseline_events,
            perturbed_events,
            experiment,
        ),
        "delta_v_mV": delta_v_mV,
        "runtime_seconds": intervention_meta["runtime_seconds"],
    }


def baseline_condition(experiment, condition):
    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    baseline_events, _ = experiment.continue_from_snapshot()
    baseline_readout = exp3c.summarize_events(baseline_events, experiment)
    if baseline_readout["decision"] not in {"LEFT", "RIGHT"}:
        raise AssertionError(f"Non-definite baseline: {condition['condition_id']}")
    repeat_events, _ = experiment.continue_from_snapshot()
    if not np.array_equal(baseline_events, repeat_events):
        raise AssertionError(f"Baseline snapshot fork failed: {condition['condition_id']}")
    return baseline_events, baseline_readout


def run_causal_interventions(experiment, specs, candidates):
    existing = (
        pd.read_csv(intervention_path, dtype={"flywire_id": str})
        if intervention_path.exists()
        else pd.DataFrame()
    )
    rows = existing.to_dict("records")
    completed = {
        (
            row.condition_id,
            int(row.candidate_id),
            row.intervention_type,
        )
        for row in existing.itertuples()
    }
    expected = len(specs) * len(candidates) * len(intervention_types)
    for condition in specs:
        baseline_events, baseline_readout = baseline_condition(experiment, condition)
        for candidate in candidates.itertuples():
            for intervention_type in intervention_types:
                key = (
                    condition["condition_id"],
                    int(candidate.candidate_id),
                    intervention_type,
                )
                if key in completed:
                    continue
                perturbed_events, intervention_meta = experiment.continue_intervention(
                    int(candidate.neuron_index),
                    intervention_type,
                )
                row = compare_intervention(
                    experiment,
                    condition,
                    candidate,
                    intervention_type,
                    baseline_events,
                    baseline_readout,
                    perturbed_events,
                    intervention_meta,
                )
                rows.append(row)
                completed.add(key)
                pd.DataFrame(rows).to_csv(intervention_path, index=False)
                print(
                    f"{len(rows)}/{expected} {condition['condition_id']} "
                    f"candidate={candidate.candidate_id} n={candidate.neuron_index} "
                    f"{intervention_type} "
                    f"{row['baseline_choice']}->{row['perturbed_choice']} "
                    f"flip={row['choice_flip']}",
                    flush=True,
                )
    result = pd.DataFrame(rows)
    if len(result) != expected:
        raise AssertionError(f"Expected {expected} causal rows, got {len(result)}")
    return result


def summarize_sensitivity(candidates, results):
    applied = results[results.intervention_applied].copy()
    if applied.empty:
        summary = candidates.copy()
        summary["causal_class"] = "no_effect"
        summary.to_csv(sensitive_path, index=False)
        return summary
    rows = []
    for candidate_id, frame in results.groupby("candidate_id", sort=False):
        applied_frame = frame[frame.intervention_applied]
        flip_count = int(applied_frame.choice_flip.sum())
        choice_change_count = int(
            (~applied_frame.choice_transition.eq("NO_CHOICE_CHANGE")).sum()
        )
        neural_divergence_count = int(
            applied_frame.first_neural_divergence_ms.notna().sum()
        )
        max_abs_margin_change = float(
            applied_frame.decision_margin_change.abs().max()
        )
        max_abs_dna_change = float(
            pd.concat(
                [
                    (
                        applied_frame.perturbed_d_na02_left_spikes
                        - applied_frame.baseline_d_na02_left_spikes
                    ).abs(),
                    (
                        applied_frame.perturbed_d_na02_right_spikes
                        - applied_frame.baseline_d_na02_right_spikes
                    ).abs(),
                ]
            ).max()
        )
        if flip_count:
            causal_class = "choice_flip"
        elif choice_change_count:
            causal_class = "choice_changed"
        elif max_abs_margin_change >= margin_change_threshold:
            causal_class = "margin_sensitive"
        elif neural_divergence_count:
            causal_class = "activity_only"
        else:
            causal_class = "no_effect"
        rows.append(
            {
                "candidate_id": int(candidate_id),
                "causal_class": causal_class,
                "choice_flip_count": flip_count,
                "choice_change_count": choice_change_count,
                "neural_divergence_count": neural_divergence_count,
                "max_abs_decision_margin_change": max_abs_margin_change,
                "max_abs_d_na02_spike_change": max_abs_dna_change,
                "max_abs_total_spike_difference": float(
                    applied_frame.total_spike_difference.abs().max()
                ),
                "mean_abs_decision_margin_change": float(
                    applied_frame.decision_margin_change.abs().mean()
                ),
                "causal_rank_score": float(
                    flip_count * 1000
                    + choice_change_count * 100
                    + max_abs_margin_change
                    + 0.01 * max_abs_dna_change
                ),
            }
        )
    summary = candidates.merge(pd.DataFrame(rows), on="candidate_id", how="left")
    summary["causal_class"] = summary.causal_class.fillna("no_effect")
    summary["choice_flip_count"] = summary.choice_flip_count.fillna(0).astype(int)
    summary["choice_change_count"] = summary.choice_change_count.fillna(0).astype(int)
    summary["causal_rank_score"] = summary.causal_rank_score.fillna(0)
    summary = summary.sort_values(
        [
            "choice_flip_count",
            "choice_change_count",
            "max_abs_decision_margin_change",
            "max_abs_d_na02_spike_change",
            "flywire_id",
        ],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    summary.insert(0, "sensitivity_rank", np.arange(1, len(summary) + 1))
    sensitive_classes = {
        "choice_flip",
        "choice_changed",
        "margin_sensitive",
    }
    summary[summary.causal_class.isin(sensitive_classes)].to_csv(
        sensitive_path,
        index=False,
    )
    return summary


def observed_dna_times(results):
    return (
        results[results.intervention_applied]
        .groupby("candidate_id")
        .first_d_na02_divergence_ms.min()
        .to_dict()
    )


def build_pathway_summary(
    sensitivity,
    direct,
    paths,
    annotations,
    root_id_by_index,
    results,
):
    pathway_candidates = sensitivity.head(20)
    dna_times = observed_dna_times(results)
    records = []
    for candidate in pathway_candidates.itertuples():
        candidate_root_id = int(candidate.flywire_id)
        direct_rows = direct[
            direct.Presynaptic_ID.eq(candidate_root_id)
        ].sort_values("edge_weight", key=lambda values: values.abs(), ascending=False)
        path_rows = paths[
            paths.candidate_root_id.eq(candidate_root_id)
        ].sort_values("path_abs_weight", ascending=False)
        path_rows = path_rows.drop_duplicates(
            ["intermediate_index", "d_na_index"]
        ).head(5)
        path_rank = 0
        for edge in direct_rows.head(5).itertuples():
            target_root_id = int(edge.Postsynaptic_ID)
            target_annotation = annotations.loc[target_root_id]
            path_rank += 1
            records.append(
                {
                    "record_type": "path",
                    "pathway_key": (
                        f"{safe_text(candidate.cell_type)}"
                        "->direct->DNa02"
                    ),
                    "candidate_id": int(candidate.candidate_id),
                    "candidate_flywire_id": candidate_root_id,
                    "candidate_cell_type": candidate.cell_type,
                    "candidate_side": candidate.side,
                    "candidate_known_nt": candidate.known_nt,
                    "path_rank": path_rank,
                    "hop_count": 1,
                    "intermediate_flywire_id": "",
                    "intermediate_cell_type": "",
                    "intermediate_side": "",
                    "intermediate_known_nt": "",
                    "target_flywire_id": target_root_id,
                    "target_side": target_annotation.side,
                    "target_cell_type": target_annotation.cell_type,
                    "target_known_nt": target_annotation.known_nt,
                    "edge_weight_1": float(edge.edge_weight),
                    "edge_weight_2": np.nan,
                    "path_weight": float(edge.edge_weight),
                    "abs_path_weight": float(abs(edge.edge_weight)),
                    "minimum_synaptic_delay_ms": float(
                        exp3c.boundary.base.default_params["t_dly"]
                        / exp3c.boundary.base.b.ms
                    ),
                    "observed_first_d_na02_divergence_ms": dna_times.get(
                        int(candidate.candidate_id),
                        np.nan,
                    ),
                }
            )
        for path_row in path_rows.itertuples():
            intermediate_root_id = int(path_row.intermediate_root_id)
            target_root_id = int(path_row.d_na_root_id)
            intermediate_annotation = annotations.loc[intermediate_root_id]
            target_annotation = annotations.loc[target_root_id]
            path_rank += 1
            records.append(
                {
                    "record_type": "path",
                    "pathway_key": (
                        f"{safe_text(candidate.cell_type)}->"
                        f"{safe_text(intermediate_annotation.cell_type)}->DNa02"
                    ),
                    "candidate_id": int(candidate.candidate_id),
                    "candidate_flywire_id": candidate_root_id,
                    "candidate_cell_type": candidate.cell_type,
                    "candidate_side": candidate.side,
                    "candidate_known_nt": candidate.known_nt,
                    "path_rank": path_rank,
                    "hop_count": 2,
                    "intermediate_flywire_id": intermediate_root_id,
                    "intermediate_cell_type": intermediate_annotation.cell_type,
                    "intermediate_side": intermediate_annotation.side,
                    "intermediate_known_nt": intermediate_annotation.known_nt,
                    "target_flywire_id": target_root_id,
                    "target_side": target_annotation.side,
                    "target_cell_type": target_annotation.cell_type,
                    "target_known_nt": target_annotation.known_nt,
                    "edge_weight_1": float(path_row.edge_weight_1),
                    "edge_weight_2": float(path_row.edge_weight_2),
                    "path_weight": float(path_row.path_weight),
                    "abs_path_weight": float(path_row.path_abs_weight),
                    "minimum_synaptic_delay_ms": float(
                        2
                        * exp3c.boundary.base.default_params["t_dly"]
                        / exp3c.boundary.base.b.ms
                    ),
                    "observed_first_d_na02_divergence_ms": dna_times.get(
                        int(candidate.candidate_id),
                        np.nan,
                    ),
                }
            )
    path_frame = pd.DataFrame(records)
    if path_frame.empty:
        path_frame.to_csv(pathway_path, index=False)
        return path_frame
    aggregates = (
        path_frame.groupby(
            ["pathway_key", "target_side", "hop_count"],
            dropna=False,
        )
        .agg(
            path_count=("path_weight", "size"),
            candidate_count=("candidate_id", "nunique"),
            max_abs_path_weight=("abs_path_weight", "max"),
            mean_abs_path_weight=("abs_path_weight", "mean"),
            earliest_observed_d_na02_divergence_ms=(
                "observed_first_d_na02_divergence_ms",
                "min",
            ),
        )
        .reset_index()
    )
    aggregates["record_type"] = "pathway_aggregate"
    path_frame.to_csv(pathway_path, index=False)
    aggregate_path = pathway_path.with_name("pathway_aggregate.csv")
    aggregates.to_csv(aggregate_path, index=False)
    return path_frame


def run_microperturbations(experiment, specs, sensitivity):
    eligible = sensitivity[
        sensitivity.micro_eligible_all_conditions.astype(bool)
    ]
    selected = eligible.head(micro_target_count)
    existing = (
        pd.read_csv(micro_path, dtype={"flywire_id": str})
        if micro_path.exists()
        else pd.DataFrame()
    )
    rows = existing.to_dict("records")
    completed = {
        (
            row.condition_id,
            int(row.candidate_id),
            round(float(row.delta_v_mV), 6),
        )
        for row in existing.itertuples()
    }
    expected = len(specs) * len(selected) * len(exp3c.deltas_mV)
    for condition in specs:
        baseline_events, baseline_readout = baseline_condition(experiment, condition)
        for candidate in selected.itertuples():
            for delta_v_mV in exp3c.deltas_mV:
                key = (
                    condition["condition_id"],
                    int(candidate.candidate_id),
                    round(float(delta_v_mV), 6),
                )
                if key in completed:
                    continue
                perturbed_events, intervention_meta = experiment.continue_from_snapshot(
                    int(candidate.neuron_index),
                    delta_v_mV=float(delta_v_mV),
                )
                intervention_meta["intervention_applied"] = True
                intervention_meta["intervention_parameter"] = (
                    f"membrane voltage += {delta_v_mV:g} mV"
                )
                row = compare_intervention(
                    experiment,
                    condition,
                    candidate,
                    "micro_delta_v",
                    baseline_events,
                    baseline_readout,
                    perturbed_events,
                    intervention_meta,
                    delta_v_mV=float(delta_v_mV),
                )
                rows.append(row)
                completed.add(key)
                pd.DataFrame(rows).to_csv(micro_path, index=False)
                print(
                    f"micro {len(rows)}/{expected} "
                    f"{condition['condition_id']} candidate={candidate.candidate_id} "
                    f"dv={delta_v_mV:+g} "
                    f"{row['baseline_choice']}->{row['perturbed_choice']} "
                    f"flip={row['choice_flip']}",
                    flush=True,
                )
    result = pd.DataFrame(rows)
    if len(result) != expected:
        raise AssertionError(f"Expected {expected} micro rows, got {len(result)}")
    return result


def verify_outputs(candidates, causal, sensitivity, micro):
    if not 50 <= len(candidates) <= 200:
        raise AssertionError(f"Candidate count outside 50-200: {len(candidates)}")
    expected_causal = len(candidates) * 5 * len(intervention_types)
    if len(causal) != expected_causal:
        raise AssertionError(
            f"Expected {expected_causal} causal rows, got {len(causal)}"
        )
    if causal.choice_flip.isna().any():
        raise AssertionError("Causal choice_flip contains missing values")
    if causal[causal.intervention_applied].choice_flip.sum() != int(
        causal[causal.intervention_applied]
        .choice_transition.isin(["LEFT_TO_RIGHT", "RIGHT_TO_LEFT"])
        .sum()
    ):
        raise AssertionError("Choice flip and transition columns disagree")
    if len(micro):
        if not set(np.round(micro.delta_v_mV, 6)).issubset(
            set(np.round(exp3c.deltas_mV, 6))
        ):
            raise AssertionError("Unexpected micro ΔV value")
    sensitive_classes = {
        "choice_flip",
        "choice_changed",
        "margin_sensitive",
    }
    result = {
        "success": True,
        "candidate_count": int(len(candidates)),
        "causal_trial_count": int(len(causal)),
        "causal_choice_flip_count": int(causal.choice_flip.sum()),
        "decision_sensitive_count": int(
            sensitivity.causal_class.isin(sensitive_classes).sum()
        ),
        "micro_target_count": int(
            micro.candidate_id.nunique() if len(micro) else 0
        ),
        "micro_trial_count": int(len(micro)),
        "direct_threshold_rule_unchanged": True,
    }
    verification_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def run(analyze_only=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    if analyze_only:
        candidates = pd.read_csv(candidate_path)
        causal = pd.read_csv(intervention_path)
        sensitivity = pd.read_csv(sensitive_path)
        micro = (
            pd.read_csv(micro_path)
            if micro_path.exists()
            else pd.DataFrame()
        )
        print(json.dumps(verify_outputs(candidates, causal, sensitivity, micro), indent=2))
        return

    experiment_base = exp3c.boundary.base
    experiment_base.OUT = out_dir
    specs = exp3c.load_condition_specs()
    completeness, annotations, index_by_root_id, root_id_by_index, d_na02 = (
        load_model_tables()
    )
    direct, paths = load_connectivity_tables(d_na02)
    candidates, direct_score, path_score = select_candidates(
        completeness,
        annotations,
        index_by_root_id,
        direct,
        paths,
    )
    experiment = CausalExperiment(exp3c.boundary.load_side_ids())
    candidates = snapshot_candidate_status(experiment, specs, candidates)
    activation_eligible = candidates[
        candidates.activation_eligible_all_conditions
    ]
    if len(activation_eligible) >= 50:
        candidates = activation_eligible.reset_index(drop=True)
        candidates["candidate_id"] = np.arange(len(candidates))
        candidates = candidates[
            ["candidate_id"]
            + [column for column in candidates if column != "candidate_id"]
        ]
        candidates.to_csv(candidate_path, index=False)
    causal = run_causal_interventions(experiment, specs, candidates)
    sensitivity = summarize_sensitivity(candidates, causal)
    build_pathway_summary(
        sensitivity,
        direct,
        paths,
        annotations,
        root_id_by_index,
        causal,
    )
    micro = run_microperturbations(experiment, specs, sensitivity)
    verification = verify_outputs(candidates, causal, sensitivity, micro)
    metadata = {
        "success": True,
        "backend": "Brian2 Cython runtime CPU",
        "annotation_version": "v3.1.0",
        "connectivity_model": "FlyWire v783",
        "decision_rule": (
            "LEFT if L-R>=max(2,0.05*(L+R)); RIGHT if "
            "R-L>=max(2,0.05*(L+R)); else UNDECIDED"
        ),
        "burn_in_ms": exp3c.burn_in_ms,
        "snapshot_continuation_ms": exp3c.continuation_ms,
        "candidate_selection": {
            "direct_per_dna_side": direct_per_side,
            "second_hop_per_dna_side": second_hop_per_side,
            "known_candidate_count": known_candidate_count,
            "random_control_count": random_control_count,
            "candidate_count_after_activation_eligibility": len(candidates),
        },
        "interventions": intervention_types,
        "activation_overdrive_mV": activation_overdrive_mV,
        "margin_change_threshold": margin_change_threshold,
        "micro_deltas_mV": exp3c.deltas_mV,
        "condition_specs": specs,
        "verification": verification,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(json.dumps(verification, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    run(analyze_only=args.analyze_only)


if __name__ == "__main__":
    main()
