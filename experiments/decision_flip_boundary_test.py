"""Experiment 3C: subthreshold single-neuron perturbations at the Exp3B boundary.

The P9 input conditions are read from the completed Exp3B scan.  Each
condition gets one fixed baseline seed, a full 100 ms burn-in, and an
in-memory snapshot.  Baseline and perturbed continuations restore that same
snapshot and therefore differ only by one membrane-voltage offset.
"""

import argparse
import gc
import hashlib
import json
import os
import pickle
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

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))

import decision_boundary_scan as boundary


out_dir = root / "experiments" / "results" / "exp3c"
trial_path = out_dir / "trial_summary.csv"
flip_path = out_dir / "choice_flip_cases.csv"
control_path = out_dir / "control_summary.csv"
target_path = out_dir / "selected_neurons.csv"
metadata_path = out_dir / "run_metadata.json"

burn_in_ms = boundary.burn_in_ms
continuation_ms = boundary.continuation_ms
fixed_seed = boundary.fixed_seed
max_delta_v_mV = 0.1
deltas_mV = [-0.1, 0.1, -0.01, 0.01, -0.001, 0.001, -0.0001, 0.0001]
seed_only_seed_pool = list(range(783, 796))
target_voltage_limit_mV = -45.0


def copy_numpy_state(state):
    """Copy the mutable array inside a legacy NumPy RNG state tuple."""
    return (state[0], state[1].copy(), state[2], state[3], state[4])


def first_spike_tick(events, neuron_index):
    ticks = events[events[:, 1] == neuron_index, 0]
    return int(ticks.min()) if len(ticks) else None


def tick_to_ms(tick):
    return float(tick * boundary.base.DT_MS) if tick is not None else None


def events_from_monitor(monitor, start_spike_count):
    neuron_indices = np.asarray(monitor.i[start_spike_count:], dtype=np.int64)
    raw_times_ms = (
        np.asarray(monitor.t[start_spike_count:] / boundary.base.b.ms)
        - burn_in_ms
    )
    if len(neuron_indices) == 0:
        return np.empty((0, 2), dtype=np.int64)
    ticks = np.rint(raw_times_ms / boundary.base.DT_MS).astype(np.int64)
    if not np.allclose(
        ticks * boundary.base.DT_MS,
        raw_times_ms,
        atol=1e-8,
        rtol=0,
    ):
        raise AssertionError("Spike time was not aligned to the 0.1 ms clock")
    if not np.all((ticks >= 0) & (ticks < round(continuation_ms / boundary.base.DT_MS))):
        raise AssertionError("Continuation spike escaped the 500 ms window")
    return np.column_stack((ticks, neuron_indices))


def classify_transition(baseline_choice, perturbed_choice):
    if baseline_choice == "LEFT" and perturbed_choice == "RIGHT":
        return "LEFT_TO_RIGHT"
    if baseline_choice == "RIGHT" and perturbed_choice == "LEFT":
        return "RIGHT_TO_LEFT"
    if baseline_choice in {"LEFT", "RIGHT"} and perturbed_choice == "UNDECIDED":
        return f"{baseline_choice}_TO_UNDECIDED"
    if baseline_choice == "UNDECIDED" and perturbed_choice in {"LEFT", "RIGHT"}:
        return f"UNDECIDED_TO_{perturbed_choice}"
    if baseline_choice != perturbed_choice:
        return "OTHER_CHOICE_CHANGE"
    return "NO_CHOICE_CHANGE"


class BoundaryPerturbationExperiment(boundary.BoundaryExperiment):
    """Exp3B network with exact condition snapshots and ΔV continuations."""

    def __init__(self, side_ids):
        super().__init__(side_ids)
        self.initial_numpy_rng = copy_numpy_state(np.random.get_state())
        self.condition_initialized = False
        self.condition_inputs = {}
        self.condition_initial_python_rng = None
        self.condition_initial_numpy_rng = None
        self.condition_left_input_hz = None
        self.condition_right_input_hz = None
        self.snapshot_python_rng = None
        self.snapshot_numpy_rng = None
        self.snapshot_seed = None
        self.snapshot_left_input_hz = None
        self.snapshot_right_input_hz = None
        self.snapshot_burn_spikes = None
        self.snapshot_voltages_mV = None
        self.snapshot_not_refractory = None

    def initialize_conditions(self, specs):
        """Create every tested P9 input pair before the first simulation."""
        if self.condition_initialized:
            return
        self.net.remove(*self.initial_inputs)
        self.active_inputs = []
        input_weight = self.params["w_syn"] * self.params["f_poi"]
        for spec in specs:
            condition_key = (
                round(float(spec["left_input_hz"]), 3),
                round(float(spec["right_input_hz"]), 3),
            )
            left_input = boundary.PoissonInput(
                target=self.neu[self.p9_left_index],
                target_var="v",
                N=1,
                rate=spec["left_input_hz"] * boundary.Hz,
                weight=input_weight,
            )
            right_input = boundary.PoissonInput(
                target=self.neu[self.p9_right_index],
                target_var="v",
                N=1,
                rate=spec["right_input_hz"] * boundary.Hz,
                weight=input_weight,
            )
            self.condition_inputs[condition_key] = [left_input, right_input]
            self.net.add(left_input, right_input)
        for input_pair in self.condition_inputs.values():
            for input_obj in input_pair:
                input_obj.active = False
        self.condition_initial_python_rng = random.getstate()
        self.condition_initial_numpy_rng = copy_numpy_state(
            np.random.get_state()
        )
        self.net.store("condition_initial")
        self.condition_initialized = True

    def prepare_condition(self, left_input_hz, right_input_hz, seed):
        """Burn in one condition and retain its exact continuation snapshot."""
        condition_key = (
            round(float(left_input_hz), 3),
            round(float(right_input_hz), 3),
        )
        if not self.condition_initialized or condition_key not in self.condition_inputs:
            raise AssertionError(
                "P9 condition inputs must be initialized before running"
            )

        self.net.restore("condition_initial", restore_random_state=True)
        for input_pair in self.condition_inputs.values():
            for input_obj in input_pair:
                input_obj.active = False
        self.active_inputs = list(self.condition_inputs[condition_key])
        for input_obj in self.active_inputs:
            input_obj.active = True
        random.setstate(self.condition_initial_python_rng)
        np.random.set_state(copy_numpy_state(self.condition_initial_numpy_rng))
        random.seed(seed)
        np.random.seed(seed)
        boundary.base.b.seed(seed)

        self.net.run(burn_in_ms * boundary.base.b.ms, namespace={})
        self.snapshot_burn_spikes = int(self.mon.num_spikes)
        self.net.store("condition_snapshot")
        self.net.restore("condition_snapshot", restore_random_state=True)
        self.snapshot_python_rng = random.getstate()
        self.snapshot_numpy_rng = copy_numpy_state(np.random.get_state())
        self.snapshot_seed = int(seed)
        self.snapshot_left_input_hz = float(left_input_hz)
        self.snapshot_right_input_hz = float(right_input_hz)
        self.snapshot_voltages_mV = np.asarray(self.neu.v_[:]).copy() * 1000
        self.snapshot_not_refractory = np.asarray(self.neu.not_refractory[:]).copy()
        if self.net.t != burn_in_ms * boundary.base.b.ms:
            raise AssertionError("Condition snapshot has the wrong simulation time")
        return {
            "burn_total_brain_spikes": self.snapshot_burn_spikes,
            "snapshot_voltages_mV": self.snapshot_voltages_mV.copy(),
            "snapshot_not_refractory": self.snapshot_not_refractory.copy(),
        }

    def restore_condition_snapshot(self):
        """Restore neuron, synapse, monitor, queue, and Brian2 RNG state."""
        self.net.restore("condition_snapshot", restore_random_state=True)
        random.setstate(self.snapshot_python_rng)
        np.random.set_state(copy_numpy_state(self.snapshot_numpy_rng))
        if self.net.t != burn_in_ms * boundary.base.b.ms:
            raise AssertionError("Restored snapshot has the wrong simulation time")
        if int(self.mon.num_spikes) != self.snapshot_burn_spikes:
            raise AssertionError("Restored snapshot changed burn-in monitor state")

    def continue_from_snapshot(self, target_index=-1, delta_v_mV=0.0):
        """Continue once, optionally applying one subthreshold voltage offset."""
        self.restore_condition_snapshot()
        before_mV = (
            float(self.neu.v_[target_index]) * 1000 if target_index >= 0 else None
        )
        after_mV = before_mV
        direct_threshold_crossing = False
        if target_index >= 0:
            after_mV = before_mV + float(delta_v_mV)
            direct_threshold_crossing = bool(after_mV > target_voltage_limit_mV)
            if direct_threshold_crossing:
                raise AssertionError(
                    f"Subthreshold guard failed for neuron {target_index}: "
                    f"{before_mV} + {delta_v_mV} mV"
                )
            self.neu.v[target_index] += delta_v_mV * boundary.base.b.mV
            actual_delta_v_mV = float(self.neu.v_[target_index]) * 1000 - before_mV
            if not np.isclose(actual_delta_v_mV, delta_v_mV, rtol=0, atol=1e-10):
                raise AssertionError("Applied ΔV differs from requested ΔV")
        else:
            actual_delta_v_mV = 0.0

        continuation_started = perf_counter()
        self.net.run(continuation_ms * boundary.base.b.ms, namespace={})
        runtime_seconds = perf_counter() - continuation_started
        if self.net.t != (burn_in_ms + continuation_ms) * boundary.base.b.ms:
            raise AssertionError("Continuation ended at an unexpected simulation time")
        events = events_from_monitor(self.mon, self.snapshot_burn_spikes)
        return events, {
            "snapshot_voltage_mV": before_mV,
            "after_delta_voltage_mV": after_mV,
            "actual_delta_v_mV": actual_delta_v_mV,
            "direct_threshold_crossing": direct_threshold_crossing,
            "runtime_seconds": float(runtime_seconds),
        }


def load_condition_specs():
    """Use only already completed Exp3B rows; do not rescan input space."""
    boundary_frame = pd.read_csv(
        root / "experiments" / "results" / "exp3b" / "boundary_scan.csv"
    )
    stability_frame = pd.read_csv(
        root / "experiments" / "results" / "exp3b" / "seed_stability.csv"
    )
    requested = [
        ("near_223p5_180", "near_boundary", 223.5, 180.0),
        ("near_227p5_190", "near_boundary", 227.5, 190.0),
        ("near_225p5_183", "near_boundary", 225.5, 183.0),
        ("stable_left_320_160", "stable_left_control", 320.0, 160.0),
        ("stable_right_190_260", "stable_right_control", 190.0, 260.0),
    ]
    preferred_baseline_seeds = {
        # In the isolated Exp3C input-object order, 783 is UNDECIDED here;
        # 792 is a definite LEFT baseline and remains a fixed seed thereafter.
        "near_223p5_180": 792,
        "near_227p5_190": 783,
        "near_225p5_183": 783,
        "stable_left_320_160": 783,
        "stable_right_190_260": 783,
    }
    preferred_baseline_choices = {
        "near_223p5_180": "LEFT",
        "near_227p5_190": "RIGHT",
        "near_225p5_183": "RIGHT",
        "stable_left_320_160": "LEFT",
        "stable_right_190_260": "RIGHT",
    }
    specs = []
    for condition_id, condition_group, left_input_hz, right_input_hz in requested:
        all_matches = boundary_frame[
            np.isclose(boundary_frame.left_input_hz, left_input_hz)
            & np.isclose(boundary_frame.right_input_hz, right_input_hz)
        ]
        if all_matches.empty:
            raise FileNotFoundError(
                f"Exp3B condition row missing for {left_input_hz}/{right_input_hz}"
            )
        selected_seed = preferred_baseline_seeds[condition_id]
        matches = all_matches[all_matches.seed == selected_seed]
        if matches.empty:
            matches = stability_frame[
                np.isclose(stability_frame.left_input_hz, left_input_hz)
                & np.isclose(stability_frame.right_input_hz, right_input_hz)
                & (stability_frame.seed == selected_seed)
            ]
        if matches.empty:
            raise FileNotFoundError(
                f"Exp3B seed row missing for {left_input_hz}/{right_input_hz}, "
                f"seed {selected_seed}"
            )
        row = matches.iloc[0]
        specs.append(
            {
                "condition_id": condition_id,
                "condition_group": condition_group,
                "left_input_hz": float(left_input_hz),
                "right_input_hz": float(right_input_hz),
                "baseline_seed": int(selected_seed),
                "expected_baseline_choice": preferred_baseline_choices[condition_id],
                "exp3b_fixed_margin": int(
                    all_matches[
                        all_matches.seed == fixed_seed
                    ].iloc[0].decision_margin
                ),
            }
        )
    if any(
        spec["expected_baseline_choice"] not in {"LEFT", "RIGHT"} for spec in specs
    ):
        raise AssertionError("Every Exp3C baseline must be a definite choice")
    return specs


def load_target_candidates(experiment):
    candidates = pd.read_csv(
        root / "experiments" / "results" / "exp3" / "selected_neurons.csv",
        dtype={"flywire_id": str},
    )
    mapping = {
        int(flywire_id): index
        for index, flywire_id in enumerate(experiment.comp.index)
    }
    forbidden = {
        experiment.p9_left_index,
        experiment.p9_right_index,
        experiment.d_na02_left_index,
        experiment.d_na02_right_index,
    }
    candidates["neuron_index"] = candidates["neuron_index"].astype(int)
    candidates = candidates[candidates.neuron_index.isin(mapping.values())].copy()
    candidates = candidates[~candidates.neuron_index.isin(forbidden)].copy()
    candidates["flywire_id"] = candidates["flywire_id"].astype(str)
    return candidates


def collect_condition_snapshots(experiment, specs):
    """Measure common target eligibility from the fixed input objects."""
    experiment.initialize_conditions(specs)
    snapshots = {}
    for spec in specs:
        snapshot = experiment.prepare_condition(
            spec["left_input_hz"],
            spec["right_input_hz"],
            spec["baseline_seed"],
        )
        snapshots[spec["condition_id"]] = snapshot
    return snapshots


def select_targets(specs, candidates, snapshots):
    """Select a common, subthreshold target set valid in every condition."""

    eligible_rows = []
    for candidate in candidates.to_dict("records"):
        neuron_index = int(candidate["neuron_index"])
        voltages = {}
        margins = []
        eligible = True
        for spec in specs:
            snapshot = snapshots[spec["condition_id"]]
            voltage_mV = float(snapshot["snapshot_voltages_mV"][neuron_index])
            not_refractory = bool(snapshot["snapshot_not_refractory"][neuron_index])
            voltage_margin_mV = target_voltage_limit_mV - (
                voltage_mV + max_delta_v_mV
            )
            voltages[spec["condition_id"]] = voltage_mV
            margins.append(voltage_margin_mV)
            eligible = eligible and not_refractory and voltage_margin_mV > 1e-9
        if not eligible:
            continue
        candidate["min_subthreshold_margin_mV"] = float(min(margins))
        candidate["min_snapshot_voltage_mV"] = float(
            min(voltages.values())
        )
        for condition_id, voltage_mV in voltages.items():
            candidate[f"snapshot_voltage_{condition_id}_mV"] = voltage_mV
        eligible_rows.append(candidate)

    eligible_frame = pd.DataFrame(eligible_rows)
    if len(eligible_frame) < 30:
        raise AssertionError(
            f"Only {len(eligible_frame)} common subthreshold targets are available"
        )

    group_order = {
        "exp2_sensitive": 0,
        "exp2_insensitive": 1,
        "current_input_active": 2,
    }
    eligible_frame["group_order"] = eligible_frame.group.map(group_order).fillna(99)
    eligible_frame["sensitivity_rank"] = eligible_frame[
        "exp2_max_event_mismatches"
    ].fillna(-1)
    eligible_frame = eligible_frame.sort_values(
        by=["group_order", "sensitivity_rank", "neuron_index"],
        ascending=[True, False, True],
    ).drop(columns=["group_order", "sensitivity_rank"])
    eligible_frame.to_csv(target_path, index=False)
    return eligible_frame


def summarize_events(events, experiment):
    left_spikes = int(
        np.count_nonzero(events[:, 1] == experiment.d_na02_left_index)
    )
    right_spikes = int(
        np.count_nonzero(events[:, 1] == experiment.d_na02_right_index)
    )
    result = boundary.readout(left_spikes, right_spikes)
    result["total_brain_spikes"] = int(len(events))
    return result


def compare_continuations(
    experiment,
    condition,
    target,
    delta_v_mV,
    baseline_events,
    baseline_readout,
    perturbed_events,
    perturbed_meta,
):
    target_index = int(target["neuron_index"]) if target is not None else -1
    comparison, _ = boundary.base.event_comparison(
        baseline_events,
        perturbed_events,
        experiment.n,
        target=target_index,
    )
    mismatch_keys = np.setxor1d(
        boundary.base.event_keys(baseline_events, experiment.n),
        boundary.base.event_keys(perturbed_events, experiment.n),
        assume_unique=True,
    )
    d_na02_indices = [
        experiment.d_na02_left_index,
        experiment.d_na02_right_index,
    ]
    d_na02_mismatch = mismatch_keys[
        np.isin(mismatch_keys % experiment.n, d_na02_indices)
    ]
    first_d_na02_divergence_ms = (
        tick_to_ms(int(d_na02_mismatch.min() // experiment.n))
        if len(d_na02_mismatch)
        else None
    )

    baseline_target_tick = (
        first_spike_tick(baseline_events, target_index)
        if target_index >= 0
        else None
    )
    perturbed_target_tick = (
        first_spike_tick(perturbed_events, target_index)
        if target_index >= 0
        else None
    )
    target_first_spike_changed = baseline_target_tick != perturbed_target_tick
    perturbed_readout = summarize_events(perturbed_events, experiment)
    baseline_target_spikes = (
        int(np.count_nonzero(baseline_events[:, 1] == target_index))
        if target_index >= 0
        else None
    )
    perturbed_target_spikes = (
        int(np.count_nonzero(perturbed_events[:, 1] == target_index))
        if target_index >= 0
        else None
    )
    baseline_choice = baseline_readout["decision"]
    perturbed_choice = perturbed_readout["decision"]
    choice_transition = classify_transition(baseline_choice, perturbed_choice)
    choice_flip = choice_transition in {"LEFT_TO_RIGHT", "RIGHT_TO_LEFT"}
    target_spike_count_difference = (
        perturbed_target_spikes - baseline_target_spikes
        if target_index >= 0
        else None
    )
    delayed_subthreshold_flip = bool(
        choice_flip
        and target_index >= 0
        and target_spike_count_difference == 0
        and (
            comparison["target_first_spike_divergence_ms"] is None
            or comparison["target_first_spike_divergence_ms"] >= 10
        )
        and first_d_na02_divergence_ms is not None
        and first_d_na02_divergence_ms >= 20
        and not perturbed_meta["direct_threshold_crossing"]
    )

    row = {
        "condition_id": condition["condition_id"],
        "condition_group": condition["condition_group"],
        "left_input_hz": condition["left_input_hz"],
        "right_input_hz": condition["right_input_hz"],
        "seed": condition["baseline_seed"],
        "input_condition": (
            f"{condition['left_input_hz']:g}/{condition['right_input_hz']:g} Hz"
        ),
        "neuron_index": target_index,
        "flywire_id": (
            str(target["flywire_id"]) if target is not None else ""
        ),
        "target_group": target["group"] if target is not None else "seed_only",
        "exp2_max_event_mismatches": (
            target["exp2_max_event_mismatches"]
            if target is not None
            else np.nan
        ),
        "delta_v_mV": float(delta_v_mV),
        "actual_delta_v_mV": float(perturbed_meta["actual_delta_v_mV"]),
        "baseline_choice": baseline_choice,
        "perturbed_choice": perturbed_choice,
        "choice_transition": choice_transition,
        "choice_flip": bool(choice_flip),
        "baseline_d_na02_left_spikes": baseline_readout["d_na02_left_spikes"],
        "baseline_d_na02_right_spikes": baseline_readout["d_na02_right_spikes"],
        "perturbed_d_na02_left_spikes": perturbed_readout[
            "d_na02_left_spikes"
        ],
        "perturbed_d_na02_right_spikes": perturbed_readout[
            "d_na02_right_spikes"
        ],
        "baseline_decision_margin": baseline_readout["decision_margin"],
        "perturbed_decision_margin": perturbed_readout["decision_margin"],
        "baseline_total_brain_spikes": baseline_readout["total_brain_spikes"],
        "perturbed_total_brain_spikes": perturbed_readout[
            "total_brain_spikes"
        ],
        "total_spike_difference": comparison["total_spike_difference"],
        "first_neural_divergence_ms": comparison["first_divergence_ms"],
        "first_d_na02_divergence_ms": first_d_na02_divergence_ms,
        "target_first_spike_divergence_ms": comparison[
            "target_first_spike_divergence_ms"
        ],
        "baseline_target_first_spike_ms": tick_to_ms(baseline_target_tick),
        "perturbed_target_first_spike_ms": tick_to_ms(perturbed_target_tick),
        "target_first_spike_changed": bool(target_first_spike_changed),
        "baseline_target_spikes": baseline_target_spikes,
        "perturbed_target_spikes": perturbed_target_spikes,
        "target_spike_count_difference": target_spike_count_difference,
        "direct_threshold_crossing": bool(
            perturbed_meta["direct_threshold_crossing"]
        ),
        "snapshot_voltage_mV": perturbed_meta["snapshot_voltage_mV"],
        "after_delta_voltage_mV": perturbed_meta["after_delta_voltage_mV"],
        "simulation_ms": continuation_ms,
        "snapshot_restored": True,
        "event_mismatch_count": comparison["event_mismatch_count"],
        "affected_neurons": comparison["affected_neurons"],
        "delayed_subthreshold_flip": delayed_subthreshold_flip,
        "runtime_seconds": perturbed_meta["runtime_seconds"],
    }
    return row


def baseline_condition(experiment, condition):
    """Prepare a condition and validate two exact baseline snapshot forks."""
    experiment.prepare_condition(
        condition["left_input_hz"],
        condition["right_input_hz"],
        condition["baseline_seed"],
    )
    baseline_events, baseline_meta = experiment.continue_from_snapshot()
    baseline_readout = summarize_events(baseline_events, experiment)
    if baseline_readout["decision"] not in {"LEFT", "RIGHT"}:
        raise AssertionError(
            f"Baseline became UNDECIDED for {condition['condition_id']}"
        )
    repeat_events, _ = experiment.continue_from_snapshot()
    if not np.array_equal(baseline_events, repeat_events):
        raise AssertionError(
            f"Snapshot fork is not exact for {condition['condition_id']}"
        )
    if baseline_readout["decision"] != condition["expected_baseline_choice"]:
        raise AssertionError(
            f"Exp3B baseline mismatch for {condition['condition_id']}: "
            f"{baseline_readout['decision']} vs "
            f"{condition['expected_baseline_choice']}"
        )
    return baseline_events, baseline_readout, baseline_meta


def existing_trial_keys(frame):
    if frame.empty:
        return set()
    return {
        (
            row.condition_id,
            int(row.neuron_index),
            round(float(row.delta_v_mV), 6),
        )
        for row in frame.itertuples()
    }


def run_perturbation_trials(experiment, specs, targets):
    existing = (
        pd.read_csv(trial_path, dtype={"flywire_id": str})
        if trial_path.exists()
        else pd.DataFrame()
    )
    rows = existing.to_dict("records")
    completed = existing_trial_keys(existing)
    expected_count = len(specs) * len(targets) * len(deltas_mV)
    for condition in specs:
        baseline_events, baseline_readout, _ = baseline_condition(
            experiment, condition
        )
        for target in targets.to_dict("records"):
            target_index = int(target["neuron_index"])
            for delta_v_mV in deltas_mV:
                key = (
                    condition["condition_id"],
                    target_index,
                    round(delta_v_mV, 6),
                )
                if key in completed:
                    continue
                perturbed_events, perturbed_meta = experiment.continue_from_snapshot(
                    target_index=target_index,
                    delta_v_mV=delta_v_mV,
                )
                row = compare_continuations(
                    experiment,
                    condition,
                    target,
                    delta_v_mV,
                    baseline_events,
                    baseline_readout,
                    perturbed_events,
                    perturbed_meta,
                )
                rows.append(row)
                completed.add(key)
                pd.DataFrame(rows).to_csv(trial_path, index=False)
                flips = int(sum(bool(item["choice_flip"]) for item in rows))
                print(
                    f"{len(rows)}/{expected_count} "
                    f"{condition['condition_id']} n={target_index} "
                    f"dv={delta_v_mV:+g} "
                    f"{row['baseline_choice']}->{row['perturbed_choice']} "
                    f"flip={row['choice_flip']} total_flips={flips}",
                    flush=True,
                )
    result = pd.DataFrame(rows)
    if len(result) != expected_count:
        raise AssertionError(f"Expected {expected_count} trials, got {len(result)}")
    return result


def run_seed_only_controls(experiment, specs):
    """Change only the seed for each near-boundary condition."""
    near_specs = [spec for spec in specs if spec["condition_group"] == "near_boundary"]
    existing = (
        pd.read_csv(control_path)
        if control_path.exists()
        else pd.DataFrame()
    )
    existing_seed_rows = (
        existing[existing.summary_type.eq("seed_only_trial")]
        if not existing.empty and "summary_type" in existing
        else pd.DataFrame()
    )
    rows = existing_seed_rows.to_dict("records")
    completed = {
        (row.condition_id, int(row.seed))
        for row in rows
    }

    for condition in near_specs:
        baseline_events, baseline_readout, _ = baseline_condition(
            experiment, condition
        )
        condition_seed_only_seeds = [
            seed
            for seed in seed_only_seed_pool
            if seed != condition["baseline_seed"]
        ]
        for seed in condition_seed_only_seeds:
            if (condition["condition_id"], seed) in completed:
                continue
            experiment.prepare_condition(
                condition["left_input_hz"],
                condition["right_input_hz"],
                seed,
            )
            seed_events, seed_meta = experiment.continue_from_snapshot()
            comparison = compare_continuations(
                experiment,
                condition,
                None,
                0.0,
                baseline_events,
                baseline_readout,
                seed_events,
                seed_meta,
            )
            comparison.update(
                {
                    "summary_type": "seed_only_trial",
                    "control_type": "seed_only",
                    "seed": int(seed),
                    "baseline_seed": condition["baseline_seed"],
                    "target_group": "seed_only",
                }
            )
            rows.append(comparison)
            completed.add((condition["condition_id"], seed))
            print(
                f"seed-only {condition['condition_id']} seed={seed} "
                f"{comparison['baseline_choice']}->{comparison['perturbed_choice']} "
                f"flip={comparison['choice_flip']}",
                flush=True,
            )
            write_control_rows(rows)
    return pd.DataFrame(rows)


def aggregate_row(
    summary_type,
    condition_group,
    condition_id,
    frame,
    delta_v_mV=np.nan,
):
    if frame.empty:
        return {
            "summary_type": summary_type,
            "condition_group": condition_group,
            "condition_id": condition_id,
            "delta_v_mV": delta_v_mV,
            "trial_count": 0,
            "choice_flip_count": 0,
            "choice_flip_rate": np.nan,
        }
    return {
        "summary_type": summary_type,
        "condition_group": condition_group,
        "condition_id": condition_id,
        "delta_v_mV": delta_v_mV,
        "trial_count": int(len(frame)),
        "choice_flip_count": int(frame.choice_flip.sum()),
        "choice_flip_rate": float(frame.choice_flip.mean()),
        "left_to_right_count": int(
            (frame.choice_transition == "LEFT_TO_RIGHT").sum()
        ),
        "right_to_left_count": int(
            (frame.choice_transition == "RIGHT_TO_LEFT").sum()
        ),
        "to_undecided_count": int(
            frame.choice_transition.str.endswith("TO_UNDECIDED").sum()
        ),
        "delayed_subthreshold_flip_count": int(
            frame.delayed_subthreshold_flip.sum()
        ),
        "min_abs_delta_flip_mV": (
            float(frame.loc[frame.choice_flip, "delta_v_mV"].abs().min())
            if frame.choice_flip.any()
            else np.nan
        ),
    }


def write_control_rows(rows):
    pd.DataFrame(rows).to_csv(control_path, index=False)


def build_control_summary(trials, seed_only_trials):
    rows = []
    for condition_group in [
        "near_boundary",
        "stable_left_control",
        "stable_right_control",
    ]:
        group_frame = trials[trials.condition_group.eq(condition_group)]
        rows.append(
            aggregate_row(
                "perturbation_group",
                condition_group,
                "ALL",
                group_frame,
            )
        )
    stable_frame = trials[
        trials.condition_group.isin(["stable_left_control", "stable_right_control"])
    ]
    rows.append(
        aggregate_row(
            "perturbation_group",
            "stable_controls",
            "ALL",
            stable_frame,
        )
    )
    for (condition_group, condition_id), condition_frame in trials.groupby(
        ["condition_group", "condition_id"], sort=False
    ):
        rows.append(
            aggregate_row(
                "perturbation_condition",
                condition_group,
                condition_id,
                condition_frame,
            )
        )
        for delta_v_mV, delta_frame in condition_frame.groupby(
            "delta_v_mV", sort=False
        ):
            rows.append(
                aggregate_row(
                    "perturbation_delta",
                    condition_group,
                    condition_id,
                    delta_frame,
                    delta_v_mV=float(delta_v_mV),
                )
            )

    for condition_id, condition_frame in seed_only_trials.groupby(
        "condition_id", sort=False
    ):
        rows.append(
            {
                "summary_type": "seed_only_condition",
                "condition_group": "near_boundary",
                "condition_id": condition_id,
                "seed_count": int(len(condition_frame)),
                "seed_only_flip_count": int(condition_frame.choice_flip.sum()),
                "seed_only_flip_rate": float(condition_frame.choice_flip.mean()),
                "seed_only_choice_changed_count": int(
                    (
                        condition_frame.choice_transition
                        != "NO_CHOICE_CHANGE"
                    ).sum()
                ),
                "seed_only_left_to_right_count": int(
                    (condition_frame.choice_transition == "LEFT_TO_RIGHT").sum()
                ),
                "seed_only_right_to_left_count": int(
                    (condition_frame.choice_transition == "RIGHT_TO_LEFT").sum()
                ),
            }
        )
    rows.append(
        {
            "summary_type": "seed_only_all_near",
            "condition_group": "near_boundary",
            "condition_id": "ALL",
            "seed_count": int(len(seed_only_trials)),
            "seed_only_flip_count": int(seed_only_trials.choice_flip.sum()),
            "seed_only_flip_rate": float(seed_only_trials.choice_flip.mean()),
            "seed_only_choice_changed_count": int(
                (seed_only_trials.choice_transition != "NO_CHOICE_CHANGE").sum()
            ),
            "seed_only_left_to_right_count": int(
                (seed_only_trials.choice_transition == "LEFT_TO_RIGHT").sum()
            ),
            "seed_only_right_to_left_count": int(
                (seed_only_trials.choice_transition == "RIGHT_TO_LEFT").sum()
            ),
        }
    )

    for (condition_group, neuron_index, flywire_id, target_group), frame in trials.groupby(
        ["condition_group", "neuron_index", "flywire_id", "target_group"],
        sort=False,
    ):
        rows.append(
            {
                "summary_type": "neuron",
                "condition_group": condition_group,
                "condition_id": "ALL",
                "neuron_index": int(neuron_index),
                "flywire_id": str(flywire_id),
                "target_group": target_group,
                "trial_count": int(len(frame)),
                "choice_flip_count": int(frame.choice_flip.sum()),
                "choice_flip_rate": float(frame.choice_flip.mean()),
                "min_abs_delta_flip_mV": (
                    float(frame.loc[frame.choice_flip, "delta_v_mV"].abs().min())
                    if frame.choice_flip.any()
                    else np.nan
                ),
                "delayed_subthreshold_flip_count": int(
                    frame.delayed_subthreshold_flip.sum()
                ),
            }
        )
    write_control_rows(rows)
    return pd.DataFrame(rows)


def finalize_outputs(trials, controls, specs, targets):
    trials = trials.sort_values(
        ["condition_group", "condition_id", "neuron_index", "delta_v_mV"]
    ).reset_index(drop=True)
    trials.to_csv(trial_path, index=False)
    trials[trials.choice_flip].to_csv(flip_path, index=False)
    controls.to_csv(control_path, index=False)
    metadata = {
        "success": True,
        "backend": "Brian2 Cython runtime CPU",
        "annotation_version": "v3.1.0",
        "connectivity_unchanged": True,
        "lif_model_unchanged": True,
        "burn_in_ms": burn_in_ms,
        "snapshot_continuation_ms": continuation_ms,
        "baseline_seed_conditions": specs,
        "seed_only_seed_pool": seed_only_seed_pool,
        "deltas_mV": deltas_mV,
        "target_count": int(len(targets)),
        "target_group_counts": {
            str(group): int(count)
            for group, count in targets.group.value_counts().items()
        },
        "trial_count": int(len(trials)),
        "choice_flip_count": int(trials.choice_flip.sum()),
        "choice_flip_rate": float(trials.choice_flip.mean()),
        "direct_threshold_crossing_count": int(
            trials.direct_threshold_crossing.sum()
        ),
        "delayed_subthreshold_flip_count": int(
            trials.delayed_subthreshold_flip.sum()
        ),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False))


def verify_outputs():
    """Verify trial identity, subthreshold guards, and aggregate controls."""
    trials = pd.read_csv(trial_path, dtype={"flywire_id": str})
    flips = pd.read_csv(flip_path, dtype={"flywire_id": str})
    controls = pd.read_csv(control_path)
    targets = pd.read_csv(target_path, dtype={"flywire_id": str})
    specs = load_condition_specs()
    expected_count = len(specs) * len(targets) * len(deltas_mV)
    required_keys = {
        (
            row.condition_id,
            int(row.neuron_index),
            round(float(row.delta_v_mV), 6),
        )
        for row in trials.itertuples()
    }
    assert len(trials) == expected_count
    assert len(required_keys) == expected_count
    assert len(targets) >= 30
    assert set(np.round(trials.delta_v_mV, 6)) == set(
        np.round(deltas_mV, 6)
    )
    assert not trials.direct_threshold_crossing.any()
    assert np.allclose(trials.actual_delta_v_mV, trials.delta_v_mV, atol=1e-9)
    assert trials.baseline_choice.isin(["LEFT", "RIGHT"]).all()
    assert (
        trials.choice_flip
        == trials.choice_transition.isin(["LEFT_TO_RIGHT", "RIGHT_TO_LEFT"])
    ).all()
    expected_flips = trials[trials.choice_flip].reset_index(drop=True)
    assert len(flips) == len(expected_flips)
    if len(flips):
        pd.testing.assert_frame_equal(
            flips,
            expected_flips,
            check_dtype=False,
            check_index_type=False,
        )
    group_counts = trials.groupby("condition_group").size().to_dict()
    assert group_counts["near_boundary"] == 3 * len(targets) * len(deltas_mV)
    assert group_counts["stable_left_control"] == len(targets) * len(deltas_mV)
    assert group_counts["stable_right_control"] == len(targets) * len(deltas_mV)
    group_rows = controls[
        controls.summary_type.eq("perturbation_group")
        & controls.condition_id.eq("ALL")
    ]
    assert {
        "near_boundary",
        "stable_controls",
        "stable_left_control",
        "stable_right_control",
    }.issubset(set(group_rows.condition_group))
    seed_all = controls[
        controls.summary_type.eq("seed_only_all_near")
        & controls.condition_id.eq("ALL")
    ]
    assert len(seed_all) == 1
    assert int(seed_all.iloc[0].seed_count) == 36
    result = {
        "success": True,
        "trial_count": int(len(trials)),
        "target_count": int(len(targets)),
        "choice_flip_cases": int(len(flips)),
        "direct_threshold_crossing_count": int(
            trials.direct_threshold_crossing.sum()
        ),
        "seed_only_trials": int(seed_all.iloc[0].seed_count),
        "seed_only_flip_count": int(seed_all.iloc[0].seed_only_flip_count),
        "group_counts": {str(key): int(value) for key, value in group_counts.items()},
    }
    (out_dir / "output_verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    return result


def run(analyze_only=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = load_condition_specs()
    if analyze_only:
        result = verify_outputs()
        print(
            json.dumps(result, indent=2),
            flush=True,
        )
        return

    boundary.base.OUT = out_dir
    side_ids = boundary.load_side_ids()
    experiment = BoundaryPerturbationExperiment(side_ids)
    experiment.initialize_conditions(specs)
    candidates = load_target_candidates(experiment)
    snapshots = collect_condition_snapshots(experiment, specs)
    targets = select_targets(specs, candidates, snapshots)
    trials = run_perturbation_trials(experiment, specs, targets)
    seed_only_trials = run_seed_only_controls(experiment, specs)
    controls = build_control_summary(trials, seed_only_trials)
    finalize_outputs(trials, controls, specs, targets)
    verify_outputs()

    expected_trials = len(specs) * len(targets) * len(deltas_mV)
    if len(trials) != expected_trials:
        raise AssertionError("Final perturbation trial count is incomplete")
    if trials.direct_threshold_crossing.any():
        raise AssertionError("At least one trial crossed threshold directly")
    if len(seed_only_trials) != (len(seed_only_seed_pool) - 1) * 3:
        raise AssertionError("Seed-only control count is incomplete")
    print(
        json.dumps(
            {
                "trial_count": len(trials),
                "target_count": len(targets),
                "choice_flip_count": int(trials.choice_flip.sum()),
                "choice_flip_rate": float(trials.choice_flip.mean()),
                "seed_only_trial_count": len(seed_only_trials),
                "seed_only_flip_count": int(seed_only_trials.choice_flip.sum()),
                "seed_only_flip_rate": float(seed_only_trials.choice_flip.mean()),
                "delayed_subthreshold_flip_count": int(
                    trials.delayed_subthreshold_flip.sum()
                ),
                "output_dir": str(out_dir.relative_to(root)),
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    run(analyze_only=args.analyze_only)


if __name__ == "__main__":
    main()
