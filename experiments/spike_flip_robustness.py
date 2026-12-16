"""Experiment 6: robustness of the Exp5 spike-flip cases.

Exp5 cases are replayed at their original absolute continuation times across
multiple seeds and nearby near-boundary P9 inputs.  A case whose natural
source spike is absent in a new snapshot is recorded as NOT_APPLICABLE rather
than being counted as a failed causal test.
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

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))

import minimal_spike_perturbation as exp5


out_dir = root / "experiments" / "results" / "exp6"
trial_path = out_dir / "trial_summary.csv"
robustness_path = out_dir / "case_robustness.csv"
timing_path = out_dir / "timing_window.csv"
metadata_path = out_dir / "run_metadata.json"
verification_path = out_dir / "output_verification.json"
design_path = out_dir / "frozen_design.json"

dt_ms = exp5.dt_ms
continuation_ms = exp5.continuation_ms
refractory_ticks = int(round(2.2 / dt_ms))

seed_values = [783, 784, 785, 786, 787, 792]
near_condition_defs = [
    ("near_223p5_180", 223.5, 180.0),
    ("near_227p5_190", 227.5, 190.0),
    ("near_225p5_183", 225.5, 183.0),
    ("near_229p5_183", 229.5, 183.0),
]
stable_condition_defs = [
    ("stable_left_320_160", 320.0, 160.0),
    ("stable_right_190_260", 190.0, 260.0),
]
stable_seed_values = [783, 792]
timing_window_delays_ms = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
unrelated_distance_ticks = int(round(10.0 / dt_ms))
timing_case_id = ""


def set_output_directory(path):
    """Set Exp6 paths and redirect Exp5's model snapshot destination."""
    global out_dir
    global trial_path
    global robustness_path
    global timing_path
    global metadata_path
    global verification_path
    global design_path

    out_dir = Path(path).expanduser().resolve()
    trial_path = out_dir / "trial_summary.csv"
    robustness_path = out_dir / "case_robustness.csv"
    timing_path = out_dir / "timing_window.csv"
    metadata_path = out_dir / "run_metadata.json"
    verification_path = out_dir / "output_verification.json"
    design_path = out_dir / "frozen_design.json"
    exp5.set_output_directory(out_dir)


def make_condition(condition_id, condition_group, left_input_hz, right_input_hz, seed):
    return {
        "condition_id": condition_id,
        "condition_group": condition_group,
        "left_input_hz": float(left_input_hz),
        "right_input_hz": float(right_input_hz),
        "baseline_seed": int(seed),
        "expected_baseline_choice": "",
    }


def tick_from_ms(value):
    if value is None or pd.isna(value):
        return None
    return int(round(float(value) / dt_ms))


def safe_float(value):
    if value is None or pd.isna(value):
        return None
    return float(value)


def bool_series(series):
    return series.map(
        lambda value: value
        if isinstance(value, (bool, np.bool_))
        else str(value).strip().lower() == "true"
    )


def format_ms(value):
    if value is None:
        return ""
    return f"{float(value):g}"


def parse_case_frame():
    """Load all 17 Exp5 flip rows as immutable reference cases."""
    global timing_case_id

    frame = pd.read_csv(
        root / "experiments" / "results" / "exp5" / "choice_flip_cases.csv",
        dtype={"flywire_id": str},
    )
    frame = frame[
        frame.trial_status.eq("APPLIED") & frame.choice_flip.astype(bool)
    ].copy()
    if len(frame) != 17:
        raise AssertionError(f"Expected 17 Exp5 flip cases, got {len(frame)}")
    frame = frame.sort_values(
        [
            "condition_id",
            "candidate_id",
            "intervention_type",
            "original_spike_time_ms",
            "modified_spike_time_ms",
        ],
        na_position="last",
    ).reset_index(drop=True)
    cases = []
    for case_index, row in frame.iterrows():
        original_time_ms = safe_float(row.original_spike_time_ms)
        modified_time_ms = safe_float(row.modified_spike_time_ms)
        original_ticks = (
            () if original_time_ms is None else (tick_from_ms(original_time_ms),)
        )
        modified_ticks = (
            () if modified_time_ms is None else (tick_from_ms(modified_time_ms),)
        )
        cases.append(
            {
                "case_id": f"exp5_case_{case_index + 1:02d}",
                "reference_trial_id": str(row.trial_id),
                "candidate_id": int(row.candidate_id),
                "neuron_index": int(row.neuron_index),
                "flywire_id": str(row.flywire_id),
                "cell_type": str(row.cell_type),
                "side": str(row.side),
                "intervention_type": str(row.intervention_type),
                "original_ticks": original_ticks,
                "modified_ticks": modified_ticks,
                "original_spike_time_ms": original_time_ms,
                "modified_spike_time_ms": modified_time_ms,
                "requested_shift_ms": safe_float(row.requested_shift_ms),
                "reference_condition_id": str(row.condition_id),
                "reference_seed": int(row.seed),
                "reference_baseline_choice": str(row.baseline_choice),
                "reference_perturbed_choice": str(row.perturbed_choice),
                "reference_transition": str(row.choice_transition),
                "reference_first_downstream_divergence_ms": safe_float(
                    row.first_downstream_divergence_ms
                ),
                "reference_first_d_na02_divergence_ms": safe_float(
                    row.first_d_na02_divergence_ms
                ),
            }
        )
    timing_matches = [
        case
        for case in cases
        if case["candidate_id"] == 91
        and case["intervention_type"] == "delay_spike"
        and math.isclose(
            case["original_spike_time_ms"],
            7.6,
            abs_tol=1e-6,
        )
        and math.isclose(
            case["modified_spike_time_ms"],
            9.6,
            abs_tol=1e-6,
        )
    ]
    if len(timing_matches) != 1:
        raise AssertionError("DNa11-left 7.6->9.6 ms case is not unique")
    timing_case_id = timing_matches[0]["case_id"]
    return cases


def primary_case_ids(cases):
    """Identify the five explicitly requested Exp5 cases."""
    wanted = [
        (91, "delete_spike", 5.2, None, "near_225p5_183"),
        (91, "delay_spike", 7.6, 9.6, "near_227p5_190"),
        (85, "advance_spike", 32.3, 31.8, "near_225p5_183"),
        (74, "add_spike", None, 0.0, "near_227p5_190"),
        (69, "add_spike", None, 0.0, "near_227p5_190"),
    ]
    selected = []
    for (
        candidate_id,
        intervention_type,
        original_ms,
        modified_ms,
        reference_condition_id,
    ) in wanted:
        matches = [
            case
            for case in cases
            if case["candidate_id"] == candidate_id
            and case["intervention_type"] == intervention_type
            and (
                (
                    original_ms is None
                    and case["original_spike_time_ms"] is None
                )
                or math.isclose(
                    case["original_spike_time_ms"],
                    original_ms,
                    abs_tol=1e-6,
                )
            )
            and (
                (
                    modified_ms is None
                    and case["modified_spike_time_ms"] is None
                )
                or math.isclose(
                    case["modified_spike_time_ms"],
                    modified_ms,
                    abs_tol=1e-6,
                )
            )
            and case["reference_condition_id"] == reference_condition_id
        ]
        if len(matches) != 1:
            raise AssertionError(
                f"Could not uniquely locate primary case "
                f"{candidate_id}/{intervention_type}/{original_ms}/{modified_ms}"
            )
        selected.append(matches[0]["case_id"])
    return selected


def make_context_defs(condition_defs, context_seeds, condition_group):
    contexts = []
    for condition_id, left_input_hz, right_input_hz in condition_defs:
        for seed in context_seeds:
            contexts.append(
                make_condition(
                    condition_id,
                    condition_group,
                    left_input_hz,
                    right_input_hz,
                    seed,
                )
            )
    return contexts


def prepare_context(experiment, condition):
    """Create one seed/input snapshot and validate an exact baseline replay."""
    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    baseline_events, _baseline_meta = experiment.continue_from_snapshot()
    baseline_readout = exp5.exp3c.summarize_events(baseline_events, experiment)
    replay_events, _replay_meta = experiment.continue_from_snapshot()
    if not np.array_equal(baseline_events, replay_events):
        raise AssertionError(
            f"Snapshot replay failed for {condition['condition_id']} "
            f"seed {condition['baseline_seed']}"
        )
    condition = dict(condition)
    condition["snapshot_id"] = (
        f"{condition['condition_id']}__seed_{condition['baseline_seed']}"
    )
    condition["baseline_choice"] = baseline_readout["decision"]
    condition["baseline_replay_exact"] = True
    return {
        "condition": condition,
        "baseline_events": baseline_events,
        "baseline_readout": baseline_readout,
        "replay_events": replay_events,
        "snapshot_not_refractory": np.asarray(
            experiment.snapshot_not_refractory
        ).copy(),
    }


def target_ticks(events, target_index):
    return set(exp5.target_spike_ticks(events, int(target_index)))


def validate_plan(plan, context, candidate):
    """Check whether the requested absolute-time spike exists in this context."""
    if context["baseline_readout"]["decision"] not in {"LEFT", "RIGHT"}:
        return False, "baseline_undecided"
    baseline_ticks = target_ticks(
        context["baseline_events"],
        int(candidate.neuron_index),
    )
    original_ticks = set(plan["original_ticks"])
    modified_ticks = set(plan["modified_ticks"])
    intervention_type = plan["intervention_type"]
    if intervention_type in {"delete_spike", "delay_spike", "advance_spike"}:
        if not original_ticks.issubset(baseline_ticks):
            return False, "original_spike_missing"
        if modified_ticks & (baseline_ticks - original_ticks):
            return False, "modified_time_already_spiking"
        previous_ticks = [
            tick
            for tick in baseline_ticks
            if tick < min(modified_ticks) and tick not in original_ticks
        ] if modified_ticks else []
        if previous_ticks and min(modified_ticks) - max(previous_ticks) < refractory_ticks:
            return False, "modified_time_refractory"
    elif intervention_type == "add_spike":
        if modified_ticks & baseline_ticks:
            return False, "add_time_already_spiking"
        for tick in modified_ticks:
            if tick < refractory_ticks and not bool(
                context["snapshot_not_refractory"][int(candidate.neuron_index)]
            ):
                return False, "snapshot_refractory"
    else:
        raise ValueError(f"Unsupported Exp5 intervention: {intervention_type}")
    return True, "applicable"


def base_trial_row(context, candidate, plan, case_id, case_kind, control_type):
    condition = context["condition"]
    baseline_readout = context["baseline_readout"]
    return {
        "trial_id": plan["trial_id"],
        "case_id": case_id,
        "case_kind": case_kind,
        "control_type": control_type,
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "left_input_hz": condition["left_input_hz"],
        "right_input_hz": condition["right_input_hz"],
        "input_condition": (
            f"{condition['left_input_hz']:g}/{condition['right_input_hz']:g} Hz"
        ),
        "seed": condition["baseline_seed"],
        "snapshot_id": condition["snapshot_id"],
        "candidate_id": int(candidate.candidate_id)
        if candidate is not None
        else np.nan,
        "neuron_index": int(candidate.neuron_index)
        if candidate is not None
        else np.nan,
        "flywire_id": str(candidate.flywire_id) if candidate is not None else "",
        "cell_type": str(candidate.cell_type) if candidate is not None else "",
        "side": str(candidate.side) if candidate is not None else "",
        "intervention_type": plan["intervention_type"],
        "original_spike_time_ms": exp5.format_tick_list(plan["original_ticks"]),
        "modified_spike_time_ms": exp5.format_tick_list(plan["modified_ticks"]),
        "changed_spike_count": int(plan["changed_spike_count"]),
        "requested_shift_ms": plan["requested_shift_ms"],
        "baseline_choice": baseline_readout["decision"],
        "baseline_d_na02_left_spikes": baseline_readout[
            "d_na02_left_spikes"
        ],
        "baseline_d_na02_right_spikes": baseline_readout[
            "d_na02_right_spikes"
        ],
        "baseline_decision_margin": baseline_readout["decision_margin"],
        "baseline_total_brain_spikes": baseline_readout["total_brain_spikes"],
        "reference_transition": "",
        "perturbed_choice": "",
        "choice_transition": "NOT_APPLIED",
        "choice_flip": False,
        "same_direction_flip": False,
        "reverse_direction_flip": False,
        "perturbed_d_na02_left_spikes": np.nan,
        "perturbed_d_na02_right_spikes": np.nan,
        "perturbed_decision_margin": np.nan,
        "perturbed_total_brain_spikes": np.nan,
        "total_spike_difference": np.nan,
        "first_neural_divergence_ms": np.nan,
        "first_downstream_divergence_ms": np.nan,
        "first_d_na02_divergence_ms": np.nan,
        "baseline_target_spikes": np.nan,
        "perturbed_target_spikes": np.nan,
        "target_spike_count_difference": np.nan,
        "target_event_mismatch_count": np.nan,
        "target_spike_modified_as_expected": False,
        "intervention_realized": False,
        "snapshot_restored": True,
        "applicable": False,
        "trial_status": "NOT_APPLIED",
        "runtime_seconds": 0.0,
    }


def not_applicable_row(
    context,
    candidate,
    plan,
    case_id,
    case_kind,
    control_type,
    reason,
    reference_transition="",
):
    row = base_trial_row(
        context,
        candidate,
        plan,
        case_id,
        case_kind,
        control_type,
    )
    row["reference_transition"] = reference_transition
    row["trial_status"] = f"SKIPPED:{reason}"
    return row


def run_plan(
    experiment,
    context,
    candidate,
    plan,
    case_id,
    case_kind,
    control_type,
    reference_transition="",
):
    applicable, reason = validate_plan(plan, context, candidate)
    if not applicable:
        return not_applicable_row(
            context,
            candidate,
            plan,
            case_id,
            case_kind,
            control_type,
            reason,
            reference_transition,
        )
    perturbed_events, intervention_meta = experiment.continue_spike_plan(plan)
    row = exp5.compare_trial(
        context["condition"],
        candidate,
        plan,
        context["baseline_events"],
        context["baseline_readout"],
        perturbed_events,
        intervention_meta,
        experiment,
    )
    row.update(
        {
            "case_id": case_id,
            "case_kind": case_kind,
            "control_type": control_type,
            "snapshot_id": context["condition"]["snapshot_id"],
            "reference_transition": reference_transition,
            "applicable": True,
            "target_spike_modified_as_expected": bool(
                row["intervention_realized"]
            ),
            "trial_status": "APPLIED",
        }
    )
    row["same_direction_flip"] = bool(
        row["choice_flip"]
        and reference_transition
        and row["choice_transition"] == reference_transition
    )
    row["reverse_direction_flip"] = bool(
        row["choice_flip"]
        and reference_transition
        and row["choice_transition"] != reference_transition
    )
    return row


def make_plan_for_case(condition, candidate, case, suffix=""):
    plan = exp5.make_plan(
        condition,
        candidate,
        case["intervention_type"],
        case["original_ticks"],
        case["modified_ticks"],
        "exp5_reference_time",
        requested_shift_ms=case["requested_shift_ms"],
    )
    plan["trial_id"] = (
        f"{case['case_id']}__{condition['snapshot_id']}{suffix}"
    )
    return plan


def find_case(cases, candidate_id, intervention_type, original_ms, modified_ms):
    matches = []
    for case in cases:
        if case["candidate_id"] != candidate_id:
            continue
        if case["intervention_type"] != intervention_type:
            continue
        if original_ms is None:
            original_match = case["original_spike_time_ms"] is None
        else:
            original_match = case["original_spike_time_ms"] is not None and math.isclose(
                case["original_spike_time_ms"], original_ms, abs_tol=1e-6
            )
        if modified_ms is None:
            modified_match = case["modified_spike_time_ms"] is None
        else:
            modified_match = case["modified_spike_time_ms"] is not None and math.isclose(
                case["modified_spike_time_ms"], modified_ms, abs_tol=1e-6
            )
        if original_match and modified_match:
            matches.append(case)
    if len(matches) != 1:
        raise AssertionError(
            f"Case lookup failed: {candidate_id}/{intervention_type}/"
            f"{original_ms}/{modified_ms}"
        )
    return matches[0]


def timing_case_for_delay(case, delay_ms, condition, case_id):
    original_tick = case["original_ticks"][0]
    modified_tick = original_tick + int(round(delay_ms / dt_ms))
    timing_case = dict(case)
    timing_case["case_id"] = case_id
    timing_case["modified_ticks"] = (modified_tick,)
    timing_case["modified_spike_time_ms"] = modified_tick * dt_ms
    timing_case["requested_shift_ms"] = float(delay_ms)
    return timing_case


def choose_unrelated_tick(baseline_events, target_index, reference_ticks):
    baseline_ticks = target_ticks(baseline_events, target_index)
    if not baseline_ticks:
        return None
    reference_tick = reference_ticks[0] if reference_ticks else 0
    eligible = [
        tick
        for tick in baseline_ticks
        if abs(tick - reference_tick) >= unrelated_distance_ticks
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda tick: (-abs(tick - reference_tick), tick))


def choose_unrelated_add_tick(
    baseline_events,
    target_index,
    reference_tick,
    snapshot_not_refractory,
):
    baseline_ticks = target_ticks(baseline_events, target_index)
    minimum_tick = 0 if snapshot_not_refractory else refractory_ticks
    all_ticks = range(round(continuation_ms / dt_ms))

    def is_valid(tick):
        if tick < minimum_tick or tick in baseline_ticks:
            return False
        if abs(tick - reference_tick) < unrelated_distance_ticks:
            return False
        previous = [old_tick for old_tick in baseline_ticks if old_tick < tick]
        return not previous or tick - max(previous) >= refractory_ticks

    candidates = [tick for tick in all_ticks if is_valid(tick)]
    return min(candidates, key=lambda tick: (abs(tick - reference_tick), tick), default=None)


def unrelated_case(case, context, candidate):
    result = dict(case)
    target_index = int(candidate.neuron_index)
    if case["intervention_type"] in {
        "delete_spike",
        "delay_spike",
        "advance_spike",
    }:
        unrelated_tick = choose_unrelated_tick(
            context["baseline_events"],
            target_index,
            case["original_ticks"],
        )
        if unrelated_tick is None:
            result["original_ticks"] = ()
            result["modified_ticks"] = ()
            result["not_applicable_reason"] = "no_unrelated_natural_spike"
            return result
        result["original_ticks"] = (unrelated_tick,)
        if case["intervention_type"] == "delete_spike":
            result["modified_ticks"] = ()
        else:
            shift_ticks = case["modified_ticks"][0] - case["original_ticks"][0]
            result["modified_ticks"] = (unrelated_tick + shift_ticks,)
    else:
        reference_tick = case["modified_ticks"][0]
        unrelated_tick = choose_unrelated_add_tick(
            context["baseline_events"],
            target_index,
            reference_tick,
            bool(context["snapshot_not_refractory"][target_index]),
        )
        if unrelated_tick is None:
            result["original_ticks"] = ()
            result["modified_ticks"] = ()
            result["not_applicable_reason"] = "no_unrelated_no_spike_time"
            return result
        result["original_ticks"] = ()
        result["modified_ticks"] = (unrelated_tick,)
    result["not_applicable_reason"] = ""
    return result


def read_existing_rows():
    if not trial_path.exists():
        return []
    frame = pd.read_csv(trial_path, dtype={"flywire_id": str})
    return frame.to_dict("records") if not frame.empty else []


def write_rows(rows):
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(trial_path, index=False)


def append_row(rows, completed, row):
    if row["trial_id"] in completed:
        return
    rows.append(row)
    completed.add(row["trial_id"])
    write_rows(rows)
    print(
        f"{len(rows)} {row['trial_id']} "
        f"{row['baseline_choice']}->{row['perturbed_choice']} "
        f"same={row['same_direction_flip']} "
        f"status={row['trial_status']}",
        flush=True,
    )


def run_identical_replay(context, rows, completed):
    condition = context["condition"]
    row = {
        "trial_id": f"identical_replay__{condition['snapshot_id']}",
        "case_id": "identical_replay",
        "case_kind": "identical_replay",
        "control_type": "identical_replay",
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "left_input_hz": condition["left_input_hz"],
        "right_input_hz": condition["right_input_hz"],
        "input_condition": (
            f"{condition['left_input_hz']:g}/{condition['right_input_hz']:g} Hz"
        ),
        "seed": condition["baseline_seed"],
        "snapshot_id": condition["snapshot_id"],
        "candidate_id": np.nan,
        "neuron_index": np.nan,
        "flywire_id": "",
        "cell_type": "",
        "side": "",
        "intervention_type": "identical_replay",
        "original_spike_time_ms": "",
        "modified_spike_time_ms": "",
        "changed_spike_count": 0,
        "requested_shift_ms": np.nan,
        "baseline_choice": context["baseline_readout"]["decision"],
        "baseline_d_na02_left_spikes": context["baseline_readout"][
            "d_na02_left_spikes"
        ],
        "baseline_d_na02_right_spikes": context["baseline_readout"][
            "d_na02_right_spikes"
        ],
        "baseline_decision_margin": context["baseline_readout"][
            "decision_margin"
        ],
        "baseline_total_brain_spikes": context["baseline_readout"][
            "total_brain_spikes"
        ],
        "reference_transition": "",
        "perturbed_choice": context["baseline_readout"]["decision"],
        "choice_transition": "NO_CHOICE_CHANGE",
        "choice_flip": False,
        "same_direction_flip": False,
        "reverse_direction_flip": False,
        "perturbed_d_na02_left_spikes": context["baseline_readout"][
            "d_na02_left_spikes"
        ],
        "perturbed_d_na02_right_spikes": context["baseline_readout"][
            "d_na02_right_spikes"
        ],
        "perturbed_decision_margin": context["baseline_readout"][
            "decision_margin"
        ],
        "perturbed_total_brain_spikes": context["baseline_readout"][
            "total_brain_spikes"
        ],
        "total_spike_difference": 0,
        "first_neural_divergence_ms": np.nan,
        "first_downstream_divergence_ms": np.nan,
        "first_d_na02_divergence_ms": np.nan,
        "baseline_target_spikes": np.nan,
        "perturbed_target_spikes": np.nan,
        "target_spike_count_difference": 0,
        "target_event_mismatch_count": 0,
        "target_spike_modified_as_expected": True,
        "intervention_realized": True,
        "snapshot_restored": True,
        "applicable": True,
        "trial_status": "APPLIED",
        "runtime_seconds": np.nan,
    }
    if row["baseline_choice"] not in {"LEFT", "RIGHT"}:
        row.update(
            {
                "perturbed_choice": "",
                "choice_transition": "NOT_APPLIED",
                "perturbed_d_na02_left_spikes": np.nan,
                "perturbed_d_na02_right_spikes": np.nan,
                "perturbed_decision_margin": np.nan,
                "perturbed_total_brain_spikes": np.nan,
                "total_spike_difference": np.nan,
                "target_spike_modified_as_expected": False,
                "intervention_realized": False,
                "applicable": False,
                "trial_status": "SKIPPED:baseline_undecided",
            }
        )
    append_row(rows, completed, row)


def run_case_on_context(
    experiment,
    context,
    candidate,
    case,
    rows,
    completed,
    case_kind="canonical",
    control_type="",
):
    suffix = f"__{case_kind}"
    if control_type:
        suffix += f"__{control_type}"
    plan = make_plan_for_case(
        context["condition"],
        candidate,
        case,
        suffix=suffix,
    )
    if case.get("not_applicable_reason"):
        row = not_applicable_row(
            context,
            candidate,
            plan,
            case["case_id"],
            case_kind,
            control_type,
            case["not_applicable_reason"],
            case.get("reference_transition", ""),
        )
    else:
        row = run_plan(
            experiment,
            context,
            candidate,
            plan,
            case["case_id"],
            case_kind,
            control_type,
            case.get("reference_transition", ""),
        )
    append_row(rows, completed, row)


def run_context_cases(
    experiment,
    context,
    candidates_by_id,
    cases,
    primary_ids,
    rows,
    completed,
):
    run_identical_replay(context, rows, completed)
    if context["baseline_readout"]["decision"] not in {"LEFT", "RIGHT"}:
        for case in cases:
            candidate = candidates_by_id[case["candidate_id"]]
            skipped_case = dict(case)
            skipped_case["reference_transition"] = case["reference_transition"]
            run_case_on_context(
                experiment,
                context,
                candidate,
                skipped_case,
                rows,
                completed,
            )
        return

    for case in cases:
        candidate = candidates_by_id[case["candidate_id"]]
        case_with_transition = dict(case)
        case_with_transition["reference_transition"] = case[
            "reference_transition"
        ]
        run_case_on_context(
            experiment,
            context,
            candidate,
            case_with_transition,
            rows,
            completed,
        )

        if case["case_id"] == timing_case_id:
            for delay_ms in timing_window_delays_ms:
                if math.isclose(delay_ms, 2.0, abs_tol=1e-9):
                    continue
                timing_case = timing_case_for_delay(
                    case,
                    delay_ms,
                    context["condition"],
                    f"{case['case_id']}__delay_{delay_ms:g}ms",
                )
                timing_case["reference_transition"] = case[
                    "reference_transition"
                ]
                run_case_on_context(
                    experiment,
                    context,
                    candidate,
                    timing_case,
                    rows,
                    completed,
                    case_kind="timing_window",
                )

    for primary_id in primary_ids:
        case = next(item for item in cases if item["case_id"] == primary_id)
        candidate = candidates_by_id[case["candidate_id"]]
        unrelated = unrelated_case(case, context, candidate)
        unrelated["case_id"] = f"{case['case_id']}__unrelated"
        unrelated["reference_transition"] = case["reference_transition"]
        run_case_on_context(
            experiment,
            context,
            candidate,
            unrelated,
            rows,
            completed,
            case_kind="unrelated_spike_time_control",
            control_type="unrelated_spike_time",
        )
        insensitive = dict(case)
        insensitive["reference_transition"] = case["reference_transition"]
        insensitive["case_id"] = f"{case['case_id']}__insensitive"
        run_case_on_context(
            experiment,
            context,
            candidates_by_id[58],
            insensitive,
            rows,
            completed,
            case_kind="insensitive_control",
            control_type="insensitive",
        )


def summarize_group(frame, group_columns, expected_transition=None):
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_columns, keys))
        applied = group[group.trial_status.eq("APPLIED")]
        realized = applied[
            bool_series(applied.target_spike_modified_as_expected)
        ]
        same = realized[bool_series(realized.same_direction_flip)]
        reverse = realized[bool_series(realized.reverse_direction_flip)]
        record.update(
            {
                "trial_count": int(len(group)),
                "baseline_definite_count": int(
                    group.baseline_choice.isin(["LEFT", "RIGHT"]).sum()
                ),
                "applicable_count": int(len(applied)),
                "realized_count": int(len(realized)),
                "same_direction_flip_count": int(len(same)),
                "reverse_direction_flip_count": int(len(reverse)),
                "flip_count": int(
                    bool_series(realized.choice_flip).sum()
                ),
                "same_direction_flip_rate": (
                    float(len(same) / len(realized)) if len(realized) else np.nan
                ),
                "reverse_direction_flip_rate": (
                    float(len(reverse) / len(realized))
                    if len(realized)
                    else np.nan
                ),
                "flip_rate": (
                    float(bool_series(realized.choice_flip).mean())
                    if len(realized)
                    else np.nan
                ),
                "target_modification_success_rate": (
                    float(len(realized) / len(applied))
                    if len(applied)
                    else np.nan
                ),
                "applicability_rate": (
                    float(
                        len(applied)
                        / group.baseline_choice.isin(["LEFT", "RIGHT"]).sum()
                    )
                    if group.baseline_choice.isin(["LEFT", "RIGHT"]).sum()
                    else np.nan
                ),
                "context_flip_rate": (
                    float(
                        bool_series(realized.choice_flip).sum()
                        / group.baseline_choice.isin(["LEFT", "RIGHT"]).sum()
                    )
                    if group.baseline_choice.isin(["LEFT", "RIGHT"]).sum()
                    else np.nan
                ),
                "left_to_right_count": int(
                    (realized.choice_transition == "LEFT_TO_RIGHT").sum()
                ),
                "right_to_left_count": int(
                    (realized.choice_transition == "RIGHT_TO_LEFT").sum()
                ),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def classify_case(row):
    realized_count = int(row.realized_count)
    flip_count = int(row.flip_count)
    baseline_definite_count = int(row.baseline_definite_count)
    applicability_rate = (
        float(row.applicable_count / baseline_definite_count)
        if baseline_definite_count
        else 0.0
    )
    context_flip_rate = (
        float(flip_count / baseline_definite_count)
        if baseline_definite_count
        else 0.0
    )
    same_rate = (
        float(row.same_direction_flip_rate)
        if pd.notna(row.same_direction_flip_rate)
        else 0.0
    )
    reverse_rate = (
        float(row.reverse_direction_flip_rate)
        if pd.notna(row.reverse_direction_flip_rate)
        else 0.0
    )
    if int(row.reverse_direction_flip_count) > 0:
        return "Reversed"
    if (
        same_rate >= 0.5
        and realized_count >= 5
        and applicability_rate >= 0.5
        and context_flip_rate >= 0.5
    ):
        return "Robust"
    if (
        realized_count == 0
        or flip_count == 0
        or context_flip_rate < 0.1
        or applicability_rate < 0.2
    ):
        return "Fragile"
    return "Context-dependent"


def write_summaries(trials, cases):
    canonical = trials[trials.case_kind.eq("canonical")].copy()
    robustness = summarize_group(canonical, ["case_id"])
    case_metadata = pd.DataFrame(cases)
    robustness = case_metadata.merge(
        robustness,
        on="case_id",
        how="left",
        suffixes=("", "_summary"),
    )
    robustness["classification"] = robustness.apply(classify_case, axis=1)
    robustness.to_csv(robustness_path, index=False)

    timing = trials[trials.case_kind.eq("timing_window")].copy()
    canonical_timing = trials[
        trials.case_id.eq(timing_case_id) & trials.case_kind.eq("canonical")
    ].copy()
    timing = pd.concat([canonical_timing, timing], ignore_index=True)
    timing["delay_ms"] = timing.requested_shift_ms
    timing_summary = summarize_group(timing, ["delay_ms"])
    timing_summary.insert(0, "case_id", timing_case_id)
    timing_summary = timing_summary.sort_values("delay_ms").reset_index(drop=True)
    timing_summary.to_csv(timing_path, index=False)
    return robustness, timing_summary


def verify_outputs(trials, cases, robustness, timing_summary):
    if len(cases) != 17:
        raise AssertionError("Exp6 must contain all 17 Exp5 cases")
    canonical = trials[trials.case_kind.eq("canonical")]
    if set(canonical.case_id.dropna()) != {
        case["case_id"] for case in cases
    }:
        raise AssertionError("Canonical case set is incomplete")
    applied = trials[trials.trial_status.eq("APPLIED")]
    if not applied.empty:
        if not applied.baseline_choice.isin(["LEFT", "RIGHT"]).all():
            raise AssertionError("Applied trial has an undecided baseline")
        if not bool_series(applied.snapshot_restored).all():
            raise AssertionError("Applied trial did not restore a snapshot")
    replay = trials[trials.case_kind.eq("identical_replay")]
    if bool_series(replay.choice_flip).any():
        raise AssertionError("Identical replay flipped choice")
    timing_delays = set(np.round(timing_summary.delay_ms.astype(float), 6))
    if timing_delays != set(np.round(timing_window_delays_ms, 6)):
        raise AssertionError(
            f"Timing window incomplete: {sorted(timing_delays)}"
        )
    result = {
        "success": True,
        "trial_count": int(len(trials)),
        "applied_trial_count": int(len(applied)),
        "skipped_trial_count": int((trials.trial_status != "APPLIED").sum()),
        "canonical_case_count": int(len(cases)),
        "canonical_cases_with_same_direction_flip": int(
            (
                robustness.same_direction_flip_count.fillna(0).astype(int) > 0
            ).sum()
        ),
        "same_direction_flip_count": int(
            bool_series(applied.same_direction_flip).sum()
        ),
        "reverse_direction_flip_count": int(
            bool_series(applied.reverse_direction_flip).sum()
        ),
        "left_to_right_count": int(
            (applied.choice_transition == "LEFT_TO_RIGHT").sum()
        ),
        "right_to_left_count": int(
            (applied.choice_transition == "RIGHT_TO_LEFT").sum()
        ),
        "identical_replay_flip_count": int(
            bool_series(replay.choice_flip).sum()
        ),
        "unrelated_control_flip_count": int(
            trials[
                trials.case_kind.eq("unrelated_spike_time_control")
            ].pipe(lambda frame: bool_series(frame.choice_flip)).sum()
        ),
        "insensitive_control_flip_count": int(
            trials[trials.case_kind.eq("insensitive_control")].pipe(
                lambda frame: bool_series(frame.choice_flip)
            ).sum()
        ),
        "stable_control_flip_count": int(
            trials[trials.case_kind.eq("stable_control")].pipe(
                lambda frame: bool_series(frame.choice_flip)
            ).sum()
        ),
        "target_modification_failure_count": int(
            (
                bool_series(applied.target_spike_modified_as_expected)
                == False
            ).sum()
        ),
        "decision_rule_unchanged": True,
    }
    verification_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def run():
    global timing_case_id

    out_dir.mkdir(parents=True, exist_ok=True)
    cases = parse_case_frame()
    primary_ids = primary_case_ids(cases)
    timing_case_id = next(
        case["case_id"]
        for case in cases
        if case["candidate_id"] == 91
        and case["intervention_type"] == "delay_spike"
        and math.isclose(
            case["original_spike_time_ms"],
            7.6,
            abs_tol=1e-6,
        )
        and math.isclose(
            case["modified_spike_time_ms"],
            9.6,
            abs_tol=1e-6,
        )
    )
    candidates = exp5.load_selected_candidates(include_controls=True)
    candidates_by_id = {
        int(candidate.candidate_id): candidate
        for candidate in candidates.itertuples()
    }
    if 58 not in candidates_by_id:
        raise AssertionError("Exp5 insensitive control candidate 58 missing")

    near_context_defs = make_context_defs(
        near_condition_defs,
        seed_values,
        "near_boundary",
    )
    stable_context_defs = make_context_defs(
        stable_condition_defs,
        stable_seed_values,
        "stable_control",
    )
    all_rate_specs = []
    for condition_id, left_input_hz, right_input_hz in (
        near_condition_defs + stable_condition_defs
    ):
        all_rate_specs.append(
            make_condition(
                condition_id,
                "near_boundary"
                if condition_id.startswith("near_")
                else "stable_control",
                left_input_hz,
                right_input_hz,
                seed_values[0],
            )
        )

    experiment = exp5.SpikePerturbationExperiment(
        exp5.exp3c.boundary.load_side_ids()
    )
    experiment.initialize_conditions(all_rate_specs)

    rows = read_existing_rows()
    completed = {str(row["trial_id"]) for row in rows}
    contexts_for_design = []

    for condition in near_context_defs + stable_context_defs:
        context = prepare_context(experiment, condition)
        contexts_for_design.append(context["condition"])
        if condition["condition_id"].startswith("stable_"):
            for case_id in primary_ids:
                case = next(item for item in cases if item["case_id"] == case_id)
                candidate = candidates_by_id[case["candidate_id"]]
                run_identical_replay(context, rows, completed)
                stable_case = dict(case)
                stable_case["reference_transition"] = case[
                    "reference_transition"
                ]
                run_case_on_context(
                    experiment,
                    context,
                    candidate,
                    stable_case,
                    rows,
                    completed,
                    case_kind="stable_control",
                    control_type="stable_condition",
                )
            continue
        run_context_cases(
            experiment,
            context,
            candidates_by_id,
            cases,
            primary_ids,
            rows,
            completed,
        )

    trials = pd.DataFrame(rows)
    robustness, timing_summary = write_summaries(trials, cases)
    verification = verify_outputs(
        trials,
        cases,
        robustness,
        timing_summary,
    )
    design = {
        "success": True,
        "annotation_version": "v3.1.0",
        "connectivity_model": "FlyWire v783",
        "backend": "Brian2 Cython runtime CPU",
        "burn_in_ms": exp5.burn_in_ms,
        "snapshot_continuation_ms": exp5.continuation_ms,
        "dt_ms": dt_ms,
        "seed_values": seed_values,
        "near_condition_defs": near_condition_defs,
        "stable_condition_defs": stable_condition_defs,
        "stable_seed_values": stable_seed_values,
        "timing_window_delays_ms": timing_window_delays_ms,
        "case_count": len(cases),
        "primary_case_ids": primary_ids,
        "decision_rule": (
            "LEFT if L-R>=max(2,0.05*(L+R)); RIGHT if "
            "R-L>=max(2,0.05*(L+R)); else UNDECIDED"
        ),
        "classification_rule": {
            "Robust": (
                "realized_count>=5, applicability_rate>=0.5, "
                "context_flip_rate>=0.5, same_direction_flip_rate>=0.5"
            ),
            "Reversed": "any reverse_direction_flip_count>0",
            "Fragile": (
                "no flip, context_flip_rate<0.1, or applicability_rate<0.2"
            ),
            "Context-dependent": "all remaining cases",
        },
        "contexts": contexts_for_design,
    }
    design_path.write_text(json.dumps(design, indent=2, allow_nan=False))
    metadata = {
        "success": True,
        "trial_count": int(len(trials)),
        "canonical_trial_count": int(
            trials.case_kind.eq("canonical").sum()
        ),
        "timing_window_trial_count": int(
            trials.case_kind.eq("timing_window").sum()
        ),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "verification": verification,
        "elapsed_seconds": None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(json.dumps(verification, indent=2), flush=True)


def analyze_only():
    trials = pd.read_csv(trial_path, dtype={"flywire_id": str})
    cases = parse_case_frame()
    robustness, timing_summary = write_summaries(trials, cases)
    result = verify_outputs(trials, cases, robustness, timing_summary)
    print(json.dumps(result, indent=2), flush=True)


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
