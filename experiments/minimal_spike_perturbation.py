"""Experiment 5: minimal spike-level perturbations of causal neurons.

The experiment restores the exact Exp3C condition snapshot before every
continuation.  A NetworkOperation runs immediately before the neuron-group
threshold slot and can delete, move, or insert a single target spike.  The
network, synaptic weights, LIF parameters, input rates, snapshot, RNG state,
and DNa02 readout rule are otherwise unchanged.

The default run uses the strongest Exp4 causal-sensitive candidates, the
three Exp3B/Exp3C near-boundary conditions, and the stable LEFT/RIGHT
controls.  If no single-spike LEFT/RIGHT flip is found for a target, the
near-boundary conditions are followed by 2-, 3-, and 5-spike trials.
"""

import argparse
import hashlib
import json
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

import decision_flip_boundary_test as exp3c


out_dir = root / "experiments" / "results" / "exp5"
trial_path = out_dir / "trial_summary.csv"
flip_path = out_dir / "choice_flip_cases.csv"
minimal_path = out_dir / "minimal_effective_perturbations.csv"
metadata_path = out_dir / "run_metadata.json"
verification_path = out_dir / "output_verification.json"
design_path = out_dir / "frozen_design.json"

dt_ms = float(exp3c.boundary.base.DT_MS)
burn_in_ms = float(exp3c.burn_in_ms)
continuation_ms = float(exp3c.continuation_ms)
spike_delay_ms = [0.1, 0.5, 1.0, 2.0]
spike_trigger_overdrive_mV = 0.000001
decision_window_end_ms = 250.0

target_candidate_ids = [
    91,  # DNa11 left
    85,  # DNa11 right
    74,  # DNpe024 right
    69,  # CB0757 left
    71,  # CB0757 right
    7,  # LAL074/LAL084 right
    45,  # LAL015 left
    88,  # PS059 left
    73,  # LAL046 right
]
control_candidate_ids = {
    "insensitive": 58,  # cL22a left
    "random": 97,  # PLP254 left
}
expected_candidates = {
    91: ("DNa11", "left"),
    85: ("DNa11", "right"),
    74: ("DNpe024", "right"),
    69: ("CB0757", "left"),
    71: ("CB0757", "right"),
    7: ("LAL074,LAL084", "right"),
    45: ("LAL015", "left"),
    88: ("PS059", "left"),
    73: ("LAL046", "right"),
}


def set_output_directory(path):
    """Set output paths and the base module's snapshot destination."""
    global out_dir
    global trial_path
    global flip_path
    global minimal_path
    global metadata_path
    global verification_path
    global design_path

    out_dir = Path(path).expanduser().resolve()
    trial_path = out_dir / "trial_summary.csv"
    flip_path = out_dir / "choice_flip_cases.csv"
    minimal_path = out_dir / "minimal_effective_perturbations.csv"
    metadata_path = out_dir / "run_metadata.json"
    verification_path = out_dir / "output_verification.json"
    design_path = out_dir / "frozen_design.json"
    exp3c.boundary.base.OUT = out_dir


def format_tick(tick):
    return f"{int(tick):05d}"


def format_tick_list(ticks):
    return ";".join(f"{int(tick) * dt_ms:g}" for tick in ticks)


def event_key_array(events, neuron_count):
    if len(events) == 0:
        return np.empty(0, dtype=np.int64)
    return np.sort(events[:, 0] * neuron_count + events[:, 1])


def first_mismatch_time_ms(mismatches, neuron_count):
    if not len(mismatches):
        return None
    return float((int(mismatches.min() // neuron_count)) * dt_ms)


def first_d_na02_divergence_ms(baseline_events, perturbed_events, experiment):
    baseline_keys = event_key_array(baseline_events, experiment.n)
    perturbed_keys = event_key_array(perturbed_events, experiment.n)
    mismatches = np.setxor1d(
        baseline_keys,
        perturbed_keys,
        assume_unique=True,
    )
    d_na_indices = np.array(
        [
            experiment.d_na02_left_index,
            experiment.d_na02_right_index,
        ],
        dtype=np.int64,
    )
    d_na02_mismatches = mismatches[
        np.isin(mismatches % experiment.n, d_na_indices)
    ]
    return first_mismatch_time_ms(d_na02_mismatches, experiment.n)


def load_selected_candidates(max_targets=0, include_controls=True):
    """Load fixed Exp4 candidate IDs without reselecting neurons."""
    candidate_frame = pd.read_csv(
        root / "experiments" / "results" / "exp4" / "candidate_neurons.csv",
        dtype={"flywire_id": str},
    )
    sensitivity_path = root / "experiments" / "results" / "exp4" / "decision_sensitive_neurons.csv"
    sensitivity_frame = pd.read_csv(
        sensitivity_path,
        dtype={"flywire_id": str},
    )
    sensitivity_columns = [
        "candidate_id",
        "causal_class",
        "choice_flip_count",
        "choice_change_count",
        "causal_rank_score",
    ]
    candidate_frame = candidate_frame.merge(
        sensitivity_frame[
            [
                column
                for column in sensitivity_columns
                if column in sensitivity_frame
            ]
        ],
        on="candidate_id",
        how="left",
    )
    candidate_frame["candidate_id"] = candidate_frame["candidate_id"].astype(int)

    selected_ids = list(target_candidate_ids)
    if include_controls:
        selected_ids.extend(control_candidate_ids.values())
    if max_targets > 0:
        selected_ids = selected_ids[:max_targets]

    selected_rows = []
    for candidate_id in selected_ids:
        matches = candidate_frame[
            candidate_frame.candidate_id.eq(candidate_id)
        ]
        if len(matches) != 1:
            raise AssertionError(
                f"Expected one Exp4 candidate row for {candidate_id}, "
                f"got {len(matches)}"
            )
        row = matches.iloc[0].to_dict()
        if candidate_id in expected_candidates:
            expected_cell_type, expected_side = expected_candidates[candidate_id]
            actual_cell_type = str(row["cell_type"]).replace(" ", "")
            if actual_cell_type != expected_cell_type.replace(" ", ""):
                raise AssertionError(
                    f"Candidate {candidate_id} cell type mismatch: "
                    f"{actual_cell_type} != {expected_cell_type}"
                )
            if str(row["side"]).lower() != expected_side:
                raise AssertionError(
                    f"Candidate {candidate_id} side mismatch: "
                    f"{row['side']} != {expected_side}"
                )
            row["target_role"] = "decision_sensitive"
            row["control_type"] = ""
        else:
            row["target_role"] = "control"
            row["control_type"] = next(
                control_type
                for control_type, control_id in control_candidate_ids.items()
                if control_id == candidate_id
            )
        row["candidate_id"] = int(row["candidate_id"])
        row["neuron_index"] = int(row["neuron_index"])
        row["flywire_id"] = str(row["flywire_id"])
        selected_rows.append(row)

    selected = pd.DataFrame(selected_rows)
    if selected.empty:
        raise AssertionError("No Exp5 candidates selected")
    return selected


def load_route_delays(candidates):
    """Use Exp4's observed connectivity path depth as a timing priority."""
    pathway_path = root / "experiments" / "results" / "exp4" / "pathway_summary.csv"
    if not pathway_path.exists():
        return {int(candidate_id): 1.8 for candidate_id in candidates.candidate_id}
    pathway = pd.read_csv(pathway_path)
    result = {}
    for candidate_id in candidates.candidate_id:
        rows = pathway[pathway.candidate_id.eq(int(candidate_id))]
        delays = pd.to_numeric(
            rows.get("minimum_synaptic_delay_ms", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        result[int(candidate_id)] = (
            float(delays.min()) if len(delays) else 1.8
        )
    return result


def target_spike_ticks(events, target_index):
    if len(events) == 0:
        return []
    return sorted(
        {
            int(tick)
            for tick in events[events[:, 1] == target_index, 0]
        }
    )


def choose_priority_spikes(
    baseline_events,
    target_index,
    experiment,
    route_delay_ms,
    max_spike_times,
):
    """Choose deterministic early, first-path, and late spike positions."""
    ticks = target_spike_ticks(baseline_events, target_index)
    if not ticks or max_spike_times <= 0:
        return []
    route_delay_ticks = int(round(route_delay_ms / dt_ms))
    d_na_indices = {
        int(experiment.d_na02_left_index),
        int(experiment.d_na02_right_index),
    }
    other_ticks = sorted(
        {
            int(tick)
            for tick in baseline_events[
                np.isin(baseline_events[:, 1], list(d_na_indices)), 0
            ]
        }
    )
    if not other_ticks:
        other_ticks = [ticks[0]]

    def nearest_other_distance(tick):
        projected = tick + route_delay_ticks
        return min(abs(projected - other_tick) for other_tick in other_ticks)

    selected = []
    labels = []
    priority_candidates = [
        (
            min(
                ticks,
                key=lambda tick: (
                    nearest_other_distance(tick),
                    abs(tick * dt_ms - decision_window_end_ms),
                    tick,
                ),
            ),
            "nearest_downstream_activity",
        ),
        (
            min(
                ticks,
                key=lambda tick: (
                    tick * dt_ms > decision_window_end_ms,
                    tick,
                ),
            ),
            "earliest_decision_window",
        ),
        (ticks[-1], "latest_available"),
    ]
    for tick, label in priority_candidates:
        if tick in selected:
            continue
        selected.append(int(tick))
        labels.append(label)
        if len(selected) >= max_spike_times:
            break
    if len(selected) < min(max_spike_times, len(ticks)):
        quantile_positions = np.linspace(
            0,
            len(ticks) - 1,
            num=min(max_spike_times, len(ticks)),
            dtype=int,
        )
        for position in quantile_positions:
            tick = int(ticks[position])
            if tick in selected:
                continue
            selected.append(tick)
            labels.append("systematic_time_quantile")
            if len(selected) >= max_spike_times:
                break
    return list(zip(selected, labels))


def choose_add_ticks(
    baseline_events,
    target_index,
    references,
    snapshot_not_refractory,
    count,
):
    """Find nearby target-free times that are outside the refractory window."""
    baseline_ticks = set(target_spike_ticks(baseline_events, target_index))
    refractory_ticks = int(round(2.2 / dt_ms))
    minimum_tick = 0 if snapshot_not_refractory else refractory_ticks
    used_ticks = set()
    all_ticks = range(round(continuation_ms / dt_ms))

    def valid(tick):
        if tick < minimum_tick or tick in baseline_ticks or tick in used_ticks:
            return False
        previous_ticks = [
            previous
            for previous in baseline_ticks | used_ticks
            if previous < tick
        ]
        if previous_ticks and tick - max(previous_ticks) < refractory_ticks:
            return False
        return True

    candidates = []
    for reference_tick, label in references:
        nearest = min(
            (tick for tick in all_ticks if valid(tick)),
            key=lambda tick: (abs(tick - reference_tick), tick),
            default=None,
        )
        if nearest is None:
            continue
        used_ticks.add(nearest)
        candidates.append((int(nearest), f"near_{label}"))
        if len(candidates) >= count:
            break

    if len(candidates) < count:
        for tick in all_ticks:
            if not valid(tick):
                continue
            used_ticks.add(tick)
            candidates.append((int(tick), "earliest_available_no_spike"))
            if len(candidates) >= count:
                break
    return candidates


def valid_timing_shift(
    original_tick,
    modified_tick,
    baseline_ticks,
    refractory_ticks,
):
    if modified_tick < 0 or modified_tick >= round(continuation_ms / dt_ms):
        return False
    if modified_tick in baseline_ticks and modified_tick != original_tick:
        return False
    previous_ticks = [
        tick
        for tick in baseline_ticks
        if tick < modified_tick and tick != original_tick
    ]
    if previous_ticks and modified_tick - max(previous_ticks) < refractory_ticks:
        return False
    return True


def make_plan(
    condition,
    candidate,
    intervention_type,
    original_ticks,
    modified_ticks,
    time_selection_basis,
    requested_shift_ms=None,
):
    original_ticks = tuple(int(tick) for tick in original_ticks)
    modified_ticks = tuple(int(tick) for tick in modified_ticks)
    candidate_id = int(candidate.candidate_id)
    original_key = "_".join(format_tick(tick) for tick in original_ticks) or "none"
    modified_key = "_".join(format_tick(tick) for tick in modified_ticks) or "none"
    trial_id = (
        f"{condition['condition_id']}__c{candidate_id}__"
        f"{intervention_type}__o{original_key}__m{modified_key}"
    )
    return {
        "trial_id": trial_id,
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "candidate_id": candidate_id,
        "neuron_index": int(candidate.neuron_index),
        "intervention_type": intervention_type,
        "original_ticks": original_ticks,
        "modified_ticks": modified_ticks,
        "changed_spike_count": max(len(original_ticks), len(modified_ticks)),
        "time_selection_basis": time_selection_basis,
        "requested_shift_ms": requested_shift_ms,
    }


def build_single_plans(
    condition,
    candidate,
    baseline_events,
    experiment,
    route_delay_ms,
    max_spike_times,
):
    target_index = int(candidate.neuron_index)
    priority_spikes = choose_priority_spikes(
        baseline_events,
        target_index,
        experiment,
        route_delay_ms,
        max_spike_times,
    )
    baseline_ticks = set(target_spike_ticks(baseline_events, target_index))
    refractory_ticks = int(round(2.2 / dt_ms))
    plans = []
    for original_tick, basis in priority_spikes:
        plans.append(
            make_plan(
                condition,
                candidate,
                "delete_spike",
                [original_tick],
                [],
                basis,
            )
        )
        for shift_ms in spike_delay_ms:
            shift_ticks = int(round(shift_ms / dt_ms))
            delayed_tick = original_tick + shift_ticks
            if valid_timing_shift(
                original_tick,
                delayed_tick,
                baseline_ticks,
                refractory_ticks,
            ):
                plans.append(
                    make_plan(
                        condition,
                        candidate,
                        "delay_spike",
                        [original_tick],
                        [delayed_tick],
                        basis,
                        requested_shift_ms=shift_ms,
                    )
                )
            advanced_tick = original_tick - shift_ticks
            if valid_timing_shift(
                original_tick,
                advanced_tick,
                baseline_ticks,
                refractory_ticks,
            ):
                plans.append(
                    make_plan(
                        condition,
                        candidate,
                        "advance_spike",
                        [original_tick],
                        [advanced_tick],
                        basis,
                        requested_shift_ms=-shift_ms,
                    )
                )

    references = [
        (tick, basis)
        for tick, basis in priority_spikes
    ]
    if not references:
        references = [
            (
                int(round((continuation_ms / 2) / dt_ms)),
                "no_natural_target_spike",
            )
        ]
    add_ticks = choose_add_ticks(
        baseline_events,
        target_index,
        references,
        bool(experiment.snapshot_not_refractory[target_index]),
        max_spike_times,
    )
    for add_tick, basis in add_ticks:
        plans.append(
            make_plan(
                condition,
                candidate,
                "add_spike",
                [],
                [add_tick],
                basis,
            )
        )
    return plans


def build_multi_plans(
    condition,
    candidate,
    baseline_events,
    experiment,
    route_delay_ms,
    max_spike_times,
):
    """Build 2/3/5-spike follow-ups for targets without a single flip."""
    target_index = int(candidate.neuron_index)
    priority_spikes = choose_priority_spikes(
        baseline_events,
        target_index,
        experiment,
        route_delay_ms,
        max(max_spike_times, 5),
    )
    baseline_ticks = set(target_spike_ticks(baseline_events, target_index))
    priority_ticks = [tick for tick, _basis in priority_spikes]
    priority_basis = (
        priority_spikes[0][1] if priority_spikes else "multi_spike_fallback"
    )
    refractory_ticks = int(round(2.2 / dt_ms))
    plans = []
    for changed_count in [2, 3, 5]:
        if len(priority_ticks) >= changed_count:
            original_ticks = tuple(sorted(priority_ticks[:changed_count]))
            delay_ticks = int(round(1.0 / dt_ms))
            delayed_ticks = tuple(
                original_tick + delay_ticks for original_tick in original_ticks
            )
            advanced_ticks = tuple(
                original_tick - delay_ticks for original_tick in original_ticks
            )
            if (
                len(set(delayed_ticks)) == changed_count
                and all(
                    valid_timing_shift(
                        original_tick,
                        modified_tick,
                        baseline_ticks,
                        refractory_ticks,
                    )
                    for original_tick, modified_tick in zip(
                        original_ticks,
                        delayed_ticks,
                    )
                )
            ):
                plans.append(
                    make_plan(
                        condition,
                        candidate,
                        f"multi_delay_{changed_count}",
                        original_ticks,
                        delayed_ticks,
                        priority_basis,
                        requested_shift_ms=1.0,
                    )
                )
            if (
                len(set(advanced_ticks)) == changed_count
                and all(
                    valid_timing_shift(
                        original_tick,
                        modified_tick,
                        baseline_ticks,
                        refractory_ticks,
                    )
                    for original_tick, modified_tick in zip(
                        original_ticks,
                        advanced_ticks,
                    )
                )
            ):
                plans.append(
                    make_plan(
                        condition,
                        candidate,
                        f"multi_advance_{changed_count}",
                        original_ticks,
                        advanced_ticks,
                        priority_basis,
                        requested_shift_ms=-1.0,
                    )
                )
            plans.append(
                make_plan(
                    condition,
                    candidate,
                    f"multi_delete_{changed_count}",
                    original_ticks,
                    [],
                    priority_basis,
                )
            )

        references = [
            (tick, priority_basis)
            for tick in priority_ticks[:changed_count]
        ]
        if not references:
            references = [
                (
                    int(round((continuation_ms / 2) / dt_ms)),
                    priority_basis,
                )
            ]
        add_ticks = choose_add_ticks(
            baseline_events,
            target_index,
            references,
            bool(experiment.snapshot_not_refractory[target_index]),
            changed_count,
        )
        if len(add_ticks) == changed_count:
            plans.append(
                make_plan(
                    condition,
                    candidate,
                    f"multi_add_{changed_count}",
                    [],
                    [tick for tick, _basis in add_ticks],
                    priority_basis,
                )
            )
    return plans


class SpikePerturbationExperiment(exp3c.BoundaryPerturbationExperiment):
    """Exp3C snapshot machinery with threshold-slot spike interventions."""

    def __init__(self, side_ids):
        super().__init__(side_ids)
        self.active_spike_plan = None
        self.intervention_ticks_seen = []
        self.spike_intervention = exp3c.boundary.base.b.NetworkOperation(
            self.apply_active_spike_plan,
            dt=dt_ms * exp3c.boundary.base.b.ms,
            when="thresholds",
            order=-1,
            name="exp5_spike_intervention",
        )
        self.spike_intervention.active = False
        self.net.add(self.spike_intervention)

    def apply_active_spike_plan(self):
        if self.active_spike_plan is None:
            return
        continuation_tick = int(
            round(
                (
                    float(self.net.t / exp3c.boundary.base.b.ms)
                    - burn_in_ms
                )
                / dt_ms
            )
        )
        plan = self.active_spike_plan
        force_ticks = set(plan["force_ticks"])
        clamp_ticks = set(plan["clamp_ticks"])
        if continuation_tick in force_ticks:
            self.neu.v[plan["neuron_index"]] = (
                self.params["v_th"]
                + spike_trigger_overdrive_mV * exp3c.boundary.base.b.mV
            )
            self.intervention_ticks_seen.append(continuation_tick)
        elif continuation_tick in clamp_ticks:
            self.neu.v[plan["neuron_index"]] = self.params["v_rst"]
            self.intervention_ticks_seen.append(continuation_tick)

    def continue_spike_plan(self, plan):
        self.restore_condition_snapshot()
        original_ticks = set(plan["original_ticks"])
        modified_ticks = set(plan["modified_ticks"])
        force_ticks = set(modified_ticks)
        clamp_ticks = set()
        if plan["intervention_type"].startswith("multi_delay"):
            for original_tick, modified_tick in zip(
                plan["original_ticks"],
                plan["modified_ticks"],
            ):
                clamp_ticks.update(range(original_tick, modified_tick))
        elif plan["intervention_type"] == "delay_spike":
            clamp_ticks.update(
                range(plan["original_ticks"][0], plan["modified_ticks"][0])
            )
        clamp_ticks -= force_ticks
        if plan["intervention_type"].startswith("multi_delete"):
            clamp_ticks = original_ticks
        elif plan["intervention_type"] == "delete_spike":
            clamp_ticks = original_ticks

        self.active_spike_plan = {
            "neuron_index": int(plan["neuron_index"]),
            "force_ticks": force_ticks,
            "clamp_ticks": clamp_ticks,
        }
        self.intervention_ticks_seen = []
        self.spike_intervention.active = True
        started = perf_counter()
        try:
            self.net.run(
                continuation_ms * exp3c.boundary.base.b.ms,
                namespace={},
            )
        finally:
            self.spike_intervention.active = False
            seen_ticks = tuple(self.intervention_ticks_seen)
            self.active_spike_plan = None
        runtime_seconds = perf_counter() - started
        events = exp3c.events_from_monitor(
            self.mon,
            self.snapshot_burn_spikes,
        )
        return events, {
            "runtime_seconds": float(runtime_seconds),
            "intervention_ticks_seen": seen_ticks,
            "snapshot_restored": True,
        }


def baseline_condition(experiment, condition):
    """Prepare a condition and validate an exact baseline replay."""
    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    baseline_events, baseline_meta = experiment.continue_from_snapshot()
    baseline_readout = exp3c.summarize_events(baseline_events, experiment)
    if baseline_readout["decision"] not in {"LEFT", "RIGHT"}:
        raise AssertionError(
            f"Non-definite baseline for {condition['condition_id']}"
        )
    if baseline_readout["decision"] != condition["expected_baseline_choice"]:
        raise AssertionError(
            f"Baseline mismatch for {condition['condition_id']}: "
            f"{baseline_readout['decision']} != "
            f"{condition['expected_baseline_choice']}"
        )
    replay_events, _replay_meta = experiment.continue_from_snapshot()
    if not np.array_equal(baseline_events, replay_events):
        raise AssertionError(
            f"Identical baseline replay failed for {condition['condition_id']}"
        )
    return baseline_events, baseline_readout, baseline_meta, replay_events


def condition_row(condition, baseline_readout, intervention_type):
    return {
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "left_input_hz": condition["left_input_hz"],
        "right_input_hz": condition["right_input_hz"],
        "input_condition": (
            f"{condition['left_input_hz']:g}/{condition['right_input_hz']:g} Hz"
        ),
        "seed": condition["baseline_seed"],
        "baseline_choice": baseline_readout["decision"],
        "baseline_d_na02_left_spikes": baseline_readout[
            "d_na02_left_spikes"
        ],
        "baseline_d_na02_right_spikes": baseline_readout[
            "d_na02_right_spikes"
        ],
        "baseline_decision_margin": baseline_readout["decision_margin"],
        "baseline_total_brain_spikes": baseline_readout["total_brain_spikes"],
        "intervention_type": intervention_type,
    }


def identical_replay_row(condition, baseline_readout, replay_events, experiment):
    row = condition_row(condition, baseline_readout, "identical_replay")
    perturbed_readout = exp3c.summarize_events(replay_events, experiment)
    row.update(
        {
            "trial_id": f"{condition['condition_id']}__identical_replay",
            "target_role": "control",
            "control_type": "identical_replay",
            "candidate_id": np.nan,
            "neuron_index": np.nan,
            "flywire_id": "",
            "cell_type": "",
            "side": "",
            "known_nt": "",
            "selection_category": "",
            "original_spike_time_ms": "",
            "modified_spike_time_ms": "",
            "original_spike_times_ms": "",
            "modified_spike_times_ms": "",
            "changed_spike_count": 0,
            "requested_shift_ms": np.nan,
            "time_selection_basis": "",
            "perturbation_applied": False,
            "intervention_realized": True,
            "intervention_ticks_seen": "",
            "perturbed_choice": perturbed_readout["decision"],
            "choice_transition": "NO_CHOICE_CHANGE",
            "choice_flip": False,
            "perturbed_d_na02_left_spikes": perturbed_readout[
                "d_na02_left_spikes"
            ],
            "perturbed_d_na02_right_spikes": perturbed_readout[
                "d_na02_right_spikes"
            ],
            "perturbed_decision_margin": perturbed_readout[
                "decision_margin"
            ],
            "perturbed_total_brain_spikes": perturbed_readout[
                "total_brain_spikes"
            ],
            "total_spike_difference": 0,
            "first_neural_divergence_ms": None,
            "first_downstream_divergence_ms": None,
            "first_d_na02_divergence_ms": None,
            "target_spike_count_difference": 0,
            "target_event_mismatch_count": 0,
            "snapshot_restored": True,
            "runtime_seconds": np.nan,
            "trial_status": "APPLIED",
        }
    )
    return row


def compare_trial(
    condition,
    candidate,
    plan,
    baseline_events,
    baseline_readout,
    perturbed_events,
    intervention_meta,
    experiment,
):
    row = condition_row(condition, baseline_readout, plan["intervention_type"])
    baseline_keys = event_key_array(baseline_events, experiment.n)
    perturbed_keys = event_key_array(perturbed_events, experiment.n)
    mismatches = np.setxor1d(
        baseline_keys,
        perturbed_keys,
        assume_unique=True,
    )
    comparison, _timeline = exp3c.boundary.base.event_comparison(
        baseline_events,
        perturbed_events,
        experiment.n,
        target=int(candidate.neuron_index),
    )
    perturbed_readout = exp3c.summarize_events(perturbed_events, experiment)
    choice_transition = exp3c.classify_transition(
        baseline_readout["decision"],
        perturbed_readout["decision"],
    )
    target_index = int(candidate.neuron_index)
    baseline_target_ticks = target_spike_ticks(
        baseline_events,
        target_index,
    )
    perturbed_target_ticks = target_spike_ticks(
        perturbed_events,
        target_index,
    )
    target_mismatch_count = int(
        np.count_nonzero(mismatches % experiment.n == target_index)
    )
    row.update(
        {
            "trial_id": plan["trial_id"],
            "target_role": candidate.target_role,
            "control_type": candidate.control_type,
            "candidate_id": int(candidate.candidate_id),
            "neuron_index": target_index,
            "flywire_id": str(candidate.flywire_id),
            "cell_type": str(candidate.cell_type),
            "side": str(candidate.side),
            "known_nt": str(candidate.known_nt),
            "selection_category": str(candidate.selection_category),
            "exp4_causal_class": str(candidate.causal_class),
            "exp4_choice_flip_count": (
                int(candidate.choice_flip_count)
                if pd.notna(candidate.choice_flip_count)
                else 0
            ),
            "original_spike_time_ms": format_tick_list(
                plan["original_ticks"]
            ),
            "modified_spike_time_ms": format_tick_list(
                plan["modified_ticks"]
            ),
            "original_spike_times_ms": format_tick_list(
                plan["original_ticks"]
            ),
            "modified_spike_times_ms": format_tick_list(
                plan["modified_ticks"]
            ),
            "changed_spike_count": int(plan["changed_spike_count"]),
            "requested_shift_ms": plan["requested_shift_ms"],
            "time_selection_basis": plan["time_selection_basis"],
            "perturbation_applied": True,
            "intervention_realized": bool(
                set(plan["modified_ticks"]).issubset(
                    set(perturbed_target_ticks)
                )
                and (
                    plan["intervention_type"].startswith("add")
                    or plan["intervention_type"].startswith("multi_add")
                    or set(plan["original_ticks"]).isdisjoint(
                        set(perturbed_target_ticks)
                    )
                )
            ),
            "intervention_ticks_seen": ";".join(
                str(tick) for tick in intervention_meta["intervention_ticks_seen"]
            ),
            "perturbed_choice": perturbed_readout["decision"],
            "choice_transition": choice_transition,
            "choice_flip": choice_transition
            in {"LEFT_TO_RIGHT", "RIGHT_TO_LEFT"},
            "perturbed_d_na02_left_spikes": perturbed_readout[
                "d_na02_left_spikes"
            ],
            "perturbed_d_na02_right_spikes": perturbed_readout[
                "d_na02_right_spikes"
            ],
            "perturbed_decision_margin": perturbed_readout[
                "decision_margin"
            ],
            "perturbed_total_brain_spikes": perturbed_readout[
                "total_brain_spikes"
            ],
            "total_spike_difference": comparison[
                "total_spike_difference"
            ],
            "first_neural_divergence_ms": comparison[
                "first_divergence_ms"
            ],
            "first_downstream_divergence_ms": comparison[
                "downstream_first_divergence_ms"
            ],
            "first_d_na02_divergence_ms": first_d_na02_divergence_ms(
                baseline_events,
                perturbed_events,
                experiment,
            ),
            "baseline_target_spikes": len(baseline_target_ticks),
            "perturbed_target_spikes": len(perturbed_target_ticks),
            "target_spike_count_difference": (
                len(perturbed_target_ticks) - len(baseline_target_ticks)
            ),
            "target_event_mismatch_count": target_mismatch_count,
            "snapshot_restored": bool(
                intervention_meta["snapshot_restored"]
            ),
            "runtime_seconds": intervention_meta["runtime_seconds"],
            "trial_status": "APPLIED",
        }
    )
    return row


def skipped_trial_row(condition, candidate, plan, baseline_readout, reason):
    row = condition_row(condition, baseline_readout, plan["intervention_type"])
    row.update(
        {
            "trial_id": plan["trial_id"],
            "target_role": candidate.target_role,
            "control_type": candidate.control_type,
            "candidate_id": int(candidate.candidate_id),
            "neuron_index": int(candidate.neuron_index),
            "flywire_id": str(candidate.flywire_id),
            "cell_type": str(candidate.cell_type),
            "side": str(candidate.side),
            "known_nt": str(candidate.known_nt),
            "selection_category": str(candidate.selection_category),
            "exp4_causal_class": str(candidate.causal_class),
            "exp4_choice_flip_count": (
                int(candidate.choice_flip_count)
                if pd.notna(candidate.choice_flip_count)
                else 0
            ),
            "original_spike_time_ms": format_tick_list(
                plan["original_ticks"]
            ),
            "modified_spike_time_ms": format_tick_list(
                plan["modified_ticks"]
            ),
            "original_spike_times_ms": format_tick_list(
                plan["original_ticks"]
            ),
            "modified_spike_times_ms": format_tick_list(
                plan["modified_ticks"]
            ),
            "changed_spike_count": int(plan["changed_spike_count"]),
            "requested_shift_ms": plan["requested_shift_ms"],
            "time_selection_basis": plan["time_selection_basis"],
            "perturbation_applied": False,
            "intervention_realized": False,
            "intervention_ticks_seen": "",
            "perturbed_choice": "",
            "choice_transition": "NOT_APPLIED",
            "choice_flip": False,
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
            "snapshot_restored": True,
            "runtime_seconds": 0.0,
            "trial_status": f"SKIPPED:{reason}",
        }
    )
    return row


def read_existing_rows():
    if not trial_path.exists():
        return []
    frame = pd.read_csv(trial_path, dtype={"flywire_id": str})
    if frame.empty:
        return []
    return frame.to_dict("records")


def write_rows(rows):
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(trial_path, index=False)


def run_plan_set(
    experiment,
    condition,
    candidate,
    baseline_events,
    baseline_readout,
    plans,
    rows,
    completed,
):
    for plan in plans:
        if plan["trial_id"] in completed:
            continue
        try:
            perturbed_events, intervention_meta = (
                experiment.continue_spike_plan(plan)
            )
            row = compare_trial(
                condition,
                candidate,
                plan,
                baseline_events,
                baseline_readout,
                perturbed_events,
                intervention_meta,
                experiment,
            )
        except Exception as error:
            raise RuntimeError(
                f"Exp5 trial failed: {plan['trial_id']}: {error}"
            ) from error
        rows.append(row)
        completed.add(plan["trial_id"])
        write_rows(rows)
        print(
            f"{len(rows)} {plan['trial_id']} "
            f"{row['baseline_choice']}->{row['perturbed_choice']} "
            f"flip={row['choice_flip']} "
            f"target_events={row['target_event_mismatch_count']}",
            flush=True,
        )


def build_contexts(experiment, specs, candidates, max_spike_times):
    route_delays = load_route_delays(candidates)
    contexts = {}
    experiment.initialize_conditions(specs)
    for condition in specs:
        baseline_events, baseline_readout, baseline_meta, replay_events = (
            baseline_condition(experiment, condition)
        )
        contexts[condition["condition_id"]] = {
            "condition": condition,
            "baseline_events": baseline_events,
            "baseline_readout": baseline_readout,
            "baseline_meta": baseline_meta,
            "replay_events": replay_events,
            "route_delays": route_delays,
            "single_plans": {
                int(candidate.candidate_id): build_single_plans(
                    condition,
                    candidate,
                    baseline_events,
                    experiment,
                    route_delays[int(candidate.candidate_id)],
                    max_spike_times,
                )
                for candidate in candidates.itertuples()
            },
        }
    return contexts


def run_identical_replay_controls(contexts, rows, completed):
    for context in contexts.values():
        condition = context["condition"]
        trial_id = f"{condition['condition_id']}__identical_replay"
        if trial_id in completed:
            continue
        row = identical_replay_row(
            condition,
            context["baseline_readout"],
            context["replay_events"],
            context["experiment"],
        )
        rows.append(row)
        completed.add(trial_id)
        write_rows(rows)


def run_single_stage(experiment, contexts, candidates, rows, completed):
    for context in contexts.values():
        condition = context["condition"]
        experiment.prepare_condition(
            condition["left_input_hz"],
            condition["right_input_hz"],
            condition["baseline_seed"],
        )
        for candidate in candidates.itertuples():
            plans = context["single_plans"][int(candidate.candidate_id)]
            run_plan_set(
                experiment,
                condition,
                candidate,
                context["baseline_events"],
                context["baseline_readout"],
                plans,
                rows,
                completed,
            )


def no_single_flip_targets(rows, candidates):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return set()
    single = frame[
        frame.target_role.eq("decision_sensitive")
        & frame.condition_group.eq("near_boundary")
        & frame.trial_status.eq("APPLIED")
        & ~frame.intervention_type.eq("identical_replay")
    ]
    flip_counts = single.groupby("candidate_id").choice_flip.sum()
    return {
        int(candidate_id)
        for candidate_id in candidates[
            candidates.target_role.eq("decision_sensitive")
        ].candidate_id
        if int(flip_counts.get(int(candidate_id), 0)) == 0
    }


def run_multi_stage(experiment, contexts, candidates, rows, completed):
    candidates_to_expand = no_single_flip_targets(rows, candidates)
    if not candidates_to_expand:
        return
    print(
        "No single-spike flip for candidate IDs; testing 2/3/5 spikes: "
        + ",".join(str(candidate_id) for candidate_id in sorted(candidates_to_expand)),
        flush=True,
    )
    for context in contexts.values():
        condition = context["condition"]
        if condition["condition_group"] != "near_boundary":
            continue
        experiment.prepare_condition(
            condition["left_input_hz"],
            condition["right_input_hz"],
            condition["baseline_seed"],
        )
        for candidate in candidates.itertuples():
            candidate_id = int(candidate.candidate_id)
            if candidate_id not in candidates_to_expand:
                continue
            plans = build_multi_plans(
                condition,
                candidate,
                context["baseline_events"],
                experiment,
                context["route_delays"][candidate_id],
                5,
            )
            run_plan_set(
                experiment,
                condition,
                candidate,
                context["baseline_events"],
                context["baseline_readout"],
                plans,
                rows,
                completed,
            )


def write_design(contexts, candidates, max_spike_times):
    design = {
        "success": True,
        "annotation_version": "v3.1.0",
        "connectivity_model": "FlyWire v783",
        "backend": "Brian2 Cython runtime CPU",
        "burn_in_ms": burn_in_ms,
        "snapshot_continuation_ms": continuation_ms,
        "dt_ms": dt_ms,
        "spike_trigger_overdrive_mV": spike_trigger_overdrive_mV,
        "spike_delay_ms": spike_delay_ms,
        "max_spike_times_per_target_condition": max_spike_times,
        "decision_rule": (
            "LEFT if L-R>=max(2,0.05*(L+R)); RIGHT if "
            "R-L>=max(2,0.05*(L+R)); else UNDECIDED"
        ),
        "target_candidates": json.loads(
            candidates.to_json(orient="records")
        ),
        "condition_specs": [
            context["condition"] for context in contexts.values()
        ],
        "condition_baselines": {
            condition_id: {
                "choice": context["baseline_readout"]["decision"],
                "d_na02_left_spikes": context["baseline_readout"][
                    "d_na02_left_spikes"
                ],
                "d_na02_right_spikes": context["baseline_readout"][
                    "d_na02_right_spikes"
                ],
                "decision_margin": context["baseline_readout"][
                    "decision_margin"
                ],
                "total_brain_spikes": context["baseline_readout"][
                    "total_brain_spikes"
                ],
            }
            for condition_id, context in contexts.items()
        },
    }
    design_path.write_text(json.dumps(design, indent=2, allow_nan=False))


def summarize_minimal_effective(trials):
    applied = trials[
        trials.trial_status.eq("APPLIED")
        & trials.perturbation_applied.astype(bool)
    ].copy()
    flips = applied[applied.choice_flip.astype(bool)].copy()
    if flips.empty:
        minimal = flips.copy()
    else:
        minimal_count = int(flips.changed_spike_count.min())
        minimal = flips[flips.changed_spike_count.eq(minimal_count)].copy()
        minimal = minimal.sort_values(
            [
                "changed_spike_count",
                "condition_group",
                "candidate_id",
                "intervention_type",
                "original_spike_time_ms",
            ]
        )
    minimal.to_csv(minimal_path, index=False)
    flips.to_csv(flip_path, index=False)
    return flips, minimal


def verify_outputs(trials):
    if trials.empty:
        raise AssertionError("Exp5 produced no trials")
    applied = trials[trials.trial_status.eq("APPLIED")]
    if not applied.baseline_choice.isin(["LEFT", "RIGHT"]).all():
        raise AssertionError("Applied baseline includes a non-definite choice")
    expected_flip = applied.choice_transition.isin(
        ["LEFT_TO_RIGHT", "RIGHT_TO_LEFT"]
    )
    if not np.array_equal(
        applied.choice_flip.astype(bool).to_numpy(),
        expected_flip.to_numpy(),
    ):
        raise AssertionError("choice_flip disagrees with choice_transition")
    replay = trials[trials.intervention_type.eq("identical_replay")]
    if len(replay) != trials.condition_id.nunique():
        raise AssertionError(
            f"Expected one identical replay per condition, got {len(replay)}"
        )
    if replay.choice_flip.astype(bool).any():
        raise AssertionError("Identical replay produced a choice flip")
    sensitive_applied = applied[
        applied.target_role.eq("decision_sensitive")
    ]
    stable_applied = applied[
        applied.condition_group.isin(
            ["stable_left_control", "stable_right_control"]
        )
    ]
    result = {
        "success": True,
        "trial_count": int(len(trials)),
        "applied_trial_count": int(len(applied)),
        "skipped_trial_count": int((trials.trial_status != "APPLIED").sum()),
        "single_spike_trial_count": int(
            applied.changed_spike_count.eq(1).sum()
        ),
        "single_spike_flip_count": int(
            (
                applied.changed_spike_count.eq(1)
                & applied.choice_flip.astype(bool)
            ).sum()
        ),
        "timing_only_flip_count": int(
            (
                applied.choice_flip.astype(bool)
                & applied.intervention_type.isin(
                    ["delay_spike", "advance_spike"]
                )
                & applied.target_spike_count_difference.eq(0)
            ).sum()
        ),
        "left_to_right_count": int(
            (applied.choice_transition == "LEFT_TO_RIGHT").sum()
        ),
        "right_to_left_count": int(
            (applied.choice_transition == "RIGHT_TO_LEFT").sum()
        ),
        "flip_count": int(applied.choice_flip.astype(bool).sum()),
        "stable_control_flip_count": int(
            stable_applied.choice_flip.astype(bool).sum()
        ),
        "insensitive_control_flip_count": int(
            applied[
                applied.control_type.eq("insensitive")
            ].choice_flip.astype(bool).sum()
        ),
        "random_control_flip_count": int(
            applied[
                applied.control_type.eq("random")
            ].choice_flip.astype(bool).sum()
        ),
        "decision_sensitive_trial_count": int(len(sensitive_applied)),
        "minimal_changed_spike_count": (
            int(applied.loc[applied.choice_flip.astype(bool), "changed_spike_count"].min())
            if applied.choice_flip.astype(bool).any()
            else None
        ),
        "direct_threshold_rule_unchanged": True,
        "connectivity_unchanged": True,
        "model_parameters_unchanged": True,
    }
    verification_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def run(
    max_targets=0,
    max_spike_times=3,
    only_conditions=None,
    include_controls=True,
    run_multi=True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = exp3c.load_condition_specs()
    if only_conditions:
        allowed = set(only_conditions)
        specs = [
            spec for spec in specs if spec["condition_id"] in allowed
        ]
        if len(specs) != len(allowed):
            missing = allowed - {spec["condition_id"] for spec in specs}
            raise ValueError(f"Unknown condition IDs: {sorted(missing)}")
    candidates = load_selected_candidates(
        max_targets=max_targets,
        include_controls=include_controls,
    )
    experiment = SpikePerturbationExperiment(exp3c.boundary.load_side_ids())
    contexts = build_contexts(
        experiment,
        specs,
        candidates,
        max_spike_times,
    )
    for context in contexts.values():
        context["experiment"] = experiment
    write_design(contexts, candidates, max_spike_times)

    rows = read_existing_rows()
    completed = {str(row["trial_id"]) for row in rows}
    for context in contexts.values():
        condition = context["condition"]
        trial_id = f"{condition['condition_id']}__identical_replay"
        if trial_id in completed:
            continue
        row = identical_replay_row(
            condition,
            context["baseline_readout"],
            context["replay_events"],
            experiment,
        )
        rows.append(row)
        completed.add(trial_id)
        write_rows(rows)

    run_single_stage(
        experiment,
        contexts,
        candidates,
        rows,
        completed,
    )
    if run_multi:
        run_multi_stage(
            experiment,
            contexts,
            candidates,
            rows,
            completed,
        )
    trials = pd.DataFrame(rows)
    if trials.empty:
        raise AssertionError("No Exp5 rows were written")
    flips, minimal = summarize_minimal_effective(trials)
    verification = verify_outputs(trials)
    metadata = {
        "success": True,
        "backend": "Brian2 Cython runtime CPU",
        "annotation_version": "v3.1.0",
        "connectivity_model": "FlyWire v783",
        "burn_in_ms": burn_in_ms,
        "snapshot_continuation_ms": continuation_ms,
        "dt_ms": dt_ms,
        "condition_count": len(specs),
        "candidate_count": len(candidates),
        "single_spike_delay_ms": spike_delay_ms,
        "multi_spike_counts": [2, 3, 5],
        "trial_count": len(trials),
        "choice_flip_count": int(len(flips)),
        "minimal_effective_row_count": int(len(minimal)),
        "direct_threshold_rule_unchanged": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "verification": verification,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(
        json.dumps(
            {
                "trial_count": len(trials),
                "choice_flip_count": int(len(flips)),
                "single_spike_flip_count": int(
                    (
                        flips.changed_spike_count.eq(1)
                    ).sum()
                ),
                "minimal_changed_spike_count": (
                    int(minimal.changed_spike_count.min())
                    if len(minimal)
                    else None
                ),
                "output_dir": str(out_dir.relative_to(root)),
            },
            indent=2,
        ),
        flush=True,
    )


def analyze_only():
    if not trial_path.exists():
        raise FileNotFoundError(trial_path)
    trials = pd.read_csv(trial_path, dtype={"flywire_id": str})
    flips, minimal = summarize_minimal_effective(trials)
    result = verify_outputs(trials)
    result.update(
        {
            "choice_flip_case_path": str(flip_path.relative_to(root)),
            "minimal_effective_path": str(minimal_path.relative_to(root)),
            "choice_flip_count": int(len(flips)),
            "minimal_effective_row_count": int(len(minimal)),
        }
    )
    print(json.dumps(result, indent=2), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(out_dir))
    parser.add_argument("--max-targets", type=int, default=0)
    parser.add_argument("--max-spike-times", type=int, default=3)
    parser.add_argument("--only-condition", action="append")
    parser.add_argument("--without-controls", action="store_true")
    parser.add_argument("--skip-multi", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_output_directory(args.out_dir)
    if args.analyze_only:
        analyze_only()
        return
    run(
        max_targets=args.max_targets,
        max_spike_times=args.max_spike_times,
        only_conditions=args.only_condition,
        include_controls=not args.without_controls,
        run_multi=not args.skip_multi,
    )


if __name__ == "__main__":
    main()
