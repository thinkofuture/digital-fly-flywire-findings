"""Scan bilateral P9 input rates for a DNa02 LEFT/RIGHT boundary.

Each input condition starts from the same unrun Brian2 network, runs a
condition-specific 100 ms burn-in, stores that state as the snapshot, and
continues for 500 ms.  No neuron state is perturbed in this experiment.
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

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code"))

import initial_state_sensitivity as base
from annotation_loader import load_annotations
from brian2 import Hz, PoissonInput, ms
from benchmark import get_experiment as get_benchmark_experiment


out_dir = root / "experiments" / "results" / "exp3b"
boundary_path = out_dir / "boundary_scan.csv"
stability_path = out_dir / "seed_stability.csv"
selection_path = out_dir / "selected_boundary_conditions.json"

fixed_seed = 783
burn_in_ms = 100
continuation_ms = 500
coarse_start_hz = 180.0
coarse_end_hz = 260.0
coarse_step_hz = 5.0
fine_step_hz = 1.0
half_step_hz = 0.5
stability_seed_start = 784
stability_seed_count = 12
near_condition_count = 12
control_candidate_count = 3


def load_side_ids():
    """Resolve the four named neurons against the configured annotation."""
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
        raise ValueError(f"Expected one annotated P9 neuron per side: {p9_by_side}")

    d_na02_rows = annotations[
        annotations["cell_type"].eq("DNa02")
        & annotations["side"].str.lower().isin(["left", "right"])
    ].copy()
    d_na02_rows["side"] = d_na02_rows["side"].str.lower()
    d_na02_by_side = {
        side: int(rows.iloc[0]["root_id"])
        for side, rows in d_na02_rows.groupby("side")
        if len(rows) == 1
    }
    if set(d_na02_by_side) != {"left", "right"}:
        raise ValueError(
            f"Expected one annotated DNa02 neuron per side: {d_na02_by_side}"
        )
    return {
        "p9_left": p9_by_side["left"],
        "p9_right": p9_by_side["right"],
        "d_na02_left": d_na02_by_side["left"],
        "d_na02_right": d_na02_by_side["right"],
        "annotation_version": annotations.attrs["annotation_version"],
    }


def readout(left_spikes, right_spikes):
    """Apply the frozen DNa02 readout rule without changing its thresholds."""
    total_spikes = left_spikes + right_spikes
    decision_margin = right_spikes - left_spikes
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
        "decision_margin": int(decision_margin),
        "normalized_decision_margin": (
            float(decision_margin / total_spikes) if total_spikes else 0.0
        ),
        "decision_threshold": float(threshold),
    }


def rate_grid(start_hz, end_hz, step_hz):
    """Create an inclusive, rounded grid so half-Hz keys are stable."""
    count = int(round((end_hz - start_hz) / step_hz))
    return [round(start_hz + index * step_hz, 3) for index in range(count + 1)]


def unique_conditions(conditions):
    """Remove duplicate rate pairs while preserving scan order."""
    result = []
    seen = set()
    for left_rate_hz, right_rate_hz in conditions:
        key = (round(float(left_rate_hz), 3), round(float(right_rate_hz), 3))
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def format_rate(rate_hz):
    return f"{float(rate_hz):g}"


def input_condition_id(left_rate_hz, right_rate_hz):
    return f"p9_left_{format_rate(left_rate_hz)}_right_{format_rate(right_rate_hz)}"


class BoundaryExperiment(base.Experiment):
    """Reusable full-brain network with condition-specific Poisson inputs."""

    def __init__(self, side_ids):
        original_get_experiment = base.get_experiment

        def p9_experiment(_name):
            return {
                "neu_exc": [side_ids["p9_left"], side_ids["p9_right"]],
                "stim_rate": 220.0,
            }

        base.get_experiment = p9_experiment
        try:
            super().__init__()
        finally:
            base.get_experiment = original_get_experiment

        mapping = {int(flywire_id): index for index, flywire_id in enumerate(self.comp.index)}
        self.p9_left_index = mapping[side_ids["p9_left"]]
        self.p9_right_index = mapping[side_ids["p9_right"]]
        self.d_na02_left_index = mapping[side_ids["d_na02_left"]]
        self.d_na02_right_index = mapping[side_ids["d_na02_right"]]
        self.initial_inputs = list(self.pois)
        self.active_inputs = list(self.initial_inputs)
        self.input_cache = {
            ("left", 220.0): self.initial_inputs[0],
            ("right", 220.0): self.initial_inputs[1],
        }
        self.initial_python_rng = random.getstate()
        self.net.store("initial")

    def _cached_p9_input(self, side, rate_hz):
        rate_key = (side, round(float(rate_hz), 3))
        if rate_key not in self.input_cache:
            target_index = (
                self.p9_left_index if side == "left" else self.p9_right_index
            )
            input_weight = self.params["w_syn"] * self.params["f_poi"]
            self.input_cache[rate_key] = PoissonInput(
                target=self.neu[target_index],
                target_var="v",
                N=1,
                rate=rate_hz * Hz,
                weight=input_weight,
            )
        return self.input_cache[rate_key]

    def _replace_p9_inputs(self, left_rate_hz, right_rate_hz):
        self.active_inputs = [
            self._cached_p9_input("left", left_rate_hz),
            self._cached_p9_input("right", right_rate_hz),
        ]
        for input_obj in self.active_inputs:
            if input_obj not in self.net.objects:
                self.net.add(input_obj)
            input_obj.active = True

    def run_condition(self, left_rate_hz, right_rate_hz, seed):
        """Run burn-in, snapshot continuation, and return one scan record."""
        for input_obj in self.input_cache.values():
            input_obj.active = False
        self.net.restore("initial", restore_random_state=True)
        random.setstate(self.initial_python_rng)
        self._replace_p9_inputs(left_rate_hz, right_rate_hz)
        random.seed(seed)
        np.random.seed(seed)
        base.b.seed(seed)

        run_started = perf_counter()
        self.net.run(burn_in_ms * ms, namespace={})
        burn_spike_count = int(self.mon.num_spikes)
        self.net.store("condition_snapshot")
        self.net.restore("condition_snapshot", restore_random_state=True)
        snapshot_spike_count = int(self.mon.num_spikes)
        if snapshot_spike_count != burn_spike_count:
            raise AssertionError("Snapshot restore changed burn-in spike count")

        continuation_started = perf_counter()
        self.net.run(continuation_ms * ms, namespace={})
        continuation_seconds = perf_counter() - continuation_started
        if self.net.t != (burn_in_ms + continuation_ms) * ms:
            raise AssertionError("Continuation ended at an unexpected simulation time")

        neuron_indices = np.asarray(self.mon.i[burn_spike_count:], dtype=np.int64)
        left_spikes = int(np.count_nonzero(neuron_indices == self.d_na02_left_index))
        right_spikes = int(np.count_nonzero(neuron_indices == self.d_na02_right_index))
        result = {
            "left_input_hz": float(left_rate_hz),
            "right_input_hz": float(right_rate_hz),
            "seed": int(seed),
            "burn_total_brain_spikes": burn_spike_count,
            "total_brain_spikes": int(len(neuron_indices)),
            "burn_in_ms": burn_in_ms,
            "snapshot_continuation_ms": continuation_ms,
            "runtime_seconds": float(perf_counter() - run_started),
            "continuation_runtime_seconds": float(continuation_seconds),
            "snapshot_restored": True,
        }
        result.update(readout(left_spikes, right_spikes))
        return result


def direct_flip_pairs(frame, step_hz):
    """Find horizontal/vertical neighboring conditions with LEFT/RIGHT flips."""
    if frame.empty:
        return []
    lookup = {
        (round(float(row.left_input_hz), 3), round(float(row.right_input_hz), 3)): row
        for row in frame.itertuples()
    }
    pairs = []
    for key, row in lookup.items():
        left_rate_hz, right_rate_hz = key
        for axis, neighbor_key in [
            ("left_input_hz", (round(left_rate_hz + step_hz, 3), right_rate_hz)),
            ("right_input_hz", (left_rate_hz, round(right_rate_hz + step_hz, 3))),
        ]:
            neighbor = lookup.get(neighbor_key)
            if neighbor is None:
                continue
            if {row.decision, neighbor.decision} != {"LEFT", "RIGHT"}:
                continue
            pairs.append(
                {
                    "axis": axis,
                    "left_input_hz_1": left_rate_hz,
                    "right_input_hz_1": right_rate_hz,
                    "decision_1": row.decision,
                    "decision_margin_1": int(row.decision_margin),
                    "left_input_hz_2": neighbor_key[0],
                    "right_input_hz_2": neighbor_key[1],
                    "decision_2": neighbor.decision,
                    "decision_margin_2": int(neighbor.decision_margin),
                    "input_change_hz": float(step_hz),
                    "pair_score": float(
                        abs(row.decision_margin) + abs(neighbor.decision_margin)
                    ),
                }
            )
    pairs.sort(key=lambda pair: (pair["pair_score"], pair["input_change_hz"]))
    return pairs


def select_anchors(coarse_frame):
    """Select separated coarse boundary anchors for local fine scans."""
    pairs = direct_flip_pairs(coarse_frame, coarse_step_hz)
    anchors = []
    for pair in pairs:
        center = (
            (pair["left_input_hz_1"] + pair["left_input_hz_2"]) / 2,
            (pair["right_input_hz_1"] + pair["right_input_hz_2"]) / 2,
        )
        if all(
            max(abs(center[0] - old[0]), abs(center[1] - old[1])) > 8
            for old in anchors
        ):
            anchors.append(center)
        if len(anchors) == 3:
            break

    if not anchors:
        candidates = coarse_frame.sort_values(
            by=["abs_decision_margin", "total_brain_spikes"]
        ).head(3)
        anchors = [
            (float(row.left_input_hz), float(row.right_input_hz))
            for row in candidates.itertuples()
        ]
    if not anchors:
        anchors = [(220.0, 220.0)]
    return anchors, pairs


def make_windows(anchors, half_width_hz, minimum_hz, maximum_hz):
    """Make bounded square windows around selected anchor points."""
    windows = []
    for left_center_hz, right_center_hz in anchors:
        windows.append(
            {
                "left_min_hz": max(minimum_hz, left_center_hz - half_width_hz),
                "left_max_hz": min(maximum_hz, left_center_hz + half_width_hz),
                "right_min_hz": max(minimum_hz, right_center_hz - half_width_hz),
                "right_max_hz": min(maximum_hz, right_center_hz + half_width_hz),
                "anchor_left_hz": left_center_hz,
                "anchor_right_hz": right_center_hz,
            }
        )
    return windows


def conditions_from_windows(windows, step_hz):
    conditions = []
    for window in windows:
        left_values = rate_grid(
            window["left_min_hz"], window["left_max_hz"], step_hz
        )
        right_values = rate_grid(
            window["right_min_hz"], window["right_max_hz"], step_hz
        )
        conditions.extend(
            (left_rate_hz, right_rate_hz)
            for right_rate_hz in right_values
            for left_rate_hz in left_values
        )
    return unique_conditions(conditions)


def write_boundary_rows(rows):
    pd.DataFrame(rows).to_csv(boundary_path, index=False)


def run_scan(experiment, rows, conditions, scan_phase):
    """Run one fixed-seed scan phase and checkpoint its CSV after each row."""
    existing = {
        (
            row["scan_phase"],
            round(float(row["left_input_hz"]), 3),
            round(float(row["right_input_hz"]), 3),
            int(row["seed"]),
        )
        for row in rows
    }
    for index, (left_rate_hz, right_rate_hz) in enumerate(conditions, start=1):
        key = (scan_phase, left_rate_hz, right_rate_hz, fixed_seed)
        if key in existing:
            continue
        result = experiment.run_condition(left_rate_hz, right_rate_hz, fixed_seed)
        result.update(
            {
                "scan_phase": scan_phase,
                "input_condition_id": input_condition_id(
                    left_rate_hz, right_rate_hz
                ),
            }
        )
        rows.append(result)
        write_boundary_rows(rows)
        print(
            f"{scan_phase} {index}/{len(conditions)} "
            f"L={left_rate_hz:g} R={right_rate_hz:g} "
            f"{result['decision']} margin={result['decision_margin']} "
            f"brain_spikes={result['total_brain_spikes']}",
            flush=True,
        )


def phase_rank(phase):
    return {"coarse": 0, "fine": 1, "half_hz": 2}.get(phase, -1)


def highest_resolution_frame(frame):
    selected = frame.copy()
    selected["resolution_rank"] = selected["scan_phase"].map(phase_rank)
    selected = selected.sort_values(
        by=["left_input_hz", "right_input_hz", "resolution_rank"],
        ascending=[True, True, False],
    )
    return selected.drop_duplicates(["left_input_hz", "right_input_hz"]).copy()


def add_boundary_metrics(frame):
    """Add nearest opposite-choice distances and boundary endpoint labels."""
    result = frame.copy()
    result["abs_decision_margin"] = result["decision_margin"].abs()
    result["boundary_endpoint"] = False
    result["nearest_opposite_axis_change_hz"] = np.nan
    result["nearest_opposite_l1_change_hz"] = np.nan

    for scan_phase, phase_frame in result.groupby("scan_phase"):
        step_hz = {
            "coarse": coarse_step_hz,
            "fine": fine_step_hz,
            "half_hz": half_step_hz,
        }.get(scan_phase)
        if step_hz is None:
            continue
        phase_indices = phase_frame.index
        pairs = direct_flip_pairs(phase_frame, step_hz)
        endpoint_keys = set()
        for pair in pairs:
            endpoint_keys.add(
                (
                    pair["left_input_hz_1"],
                    pair["right_input_hz_1"],
                )
            )
            endpoint_keys.add(
                (
                    pair["left_input_hz_2"],
                    pair["right_input_hz_2"],
                )
            )

        opposite_by_decision = {
            "LEFT": "RIGHT",
            "RIGHT": "LEFT",
        }
        for index in phase_indices:
            row = result.loc[index]
            key = (float(row.left_input_hz), float(row.right_input_hz))
            result.loc[index, "boundary_endpoint"] = key in endpoint_keys
            opposite_decision = opposite_by_decision.get(row.decision)
            if opposite_decision is None:
                continue
            opposite = phase_frame[phase_frame.decision.eq(opposite_decision)]
            if opposite.empty:
                continue
            same_right = opposite[
                np.isclose(opposite.right_input_hz, row.right_input_hz)
            ]
            same_left = opposite[
                np.isclose(opposite.left_input_hz, row.left_input_hz)
            ]
            axis_distances = []
            if not same_right.empty:
                axis_distances.append(
                    float((same_right.left_input_hz - row.left_input_hz).abs().min())
                )
            if not same_left.empty:
                axis_distances.append(
                    float((same_left.right_input_hz - row.right_input_hz).abs().min())
                )
            if axis_distances:
                result.loc[index, "nearest_opposite_axis_change_hz"] = min(
                    axis_distances
                )
            l1_distance = (
                (opposite.left_input_hz - row.left_input_hz).abs()
                + (opposite.right_input_hz - row.right_input_hz).abs()
            )
            result.loc[index, "nearest_opposite_l1_change_hz"] = float(
                l1_distance.min()
            )
    return result


def candidate_conditions(frame, anchors):
    """Return near-boundary and control conditions for seed stability tests."""
    boundary_phases = {"coarse", "fine", "half_hz"}
    scored = highest_resolution_frame(
        frame[frame.scan_phase.isin(boundary_phases)].copy()
    )
    scored = add_boundary_metrics(scored)
    scored["axis_rank"] = scored["nearest_opposite_axis_change_hz"].fillna(1e9)
    scored["l1_rank"] = scored["nearest_opposite_l1_change_hz"].fillna(1e9)
    scored = scored.sort_values(
        by=[
            "boundary_endpoint",
            "axis_rank",
            "l1_rank",
            "abs_decision_margin",
            "total_brain_spikes",
        ],
        ascending=[False, True, True, True, True],
    )
    near = scored.head(near_condition_count).copy()
    near_keys = {
        (round(float(row.left_input_hz), 3), round(float(row.right_input_hz), 3))
        for row in near.itertuples()
    }

    controls = []
    for decision in ["LEFT", "RIGHT"]:
        decision_rows = scored[scored.decision.eq(decision)].copy()
        decision_rows = decision_rows.sort_values(
            by=["abs_decision_margin", "total_brain_spikes"],
            ascending=[False, False],
        )
        for row in decision_rows.itertuples():
            key = (round(float(row.left_input_hz), 3), round(float(row.right_input_hz), 3))
            if key in near_keys or key in {
                (old[0], old[1]) for old in controls
            }:
                continue
            controls.append((key[0], key[1], f"stable_{decision.lower()}_control"))
            if sum(old[2] == f"stable_{decision.lower()}_control" for old in controls) >= control_candidate_count:
                break

    stability_conditions = []
    roles = {}
    for row in near.itertuples():
        key = (round(float(row.left_input_hz), 3), round(float(row.right_input_hz), 3))
        stability_conditions.append(key)
        roles[key] = "near_boundary"
    for left_rate_hz, right_rate_hz, role in controls:
        key = (left_rate_hz, right_rate_hz)
        stability_conditions.append(key)
        roles[key] = role
    return unique_conditions(stability_conditions), roles, scored


def classify_stability(left_fraction, right_fraction, undecided_fraction):
    if left_fraction >= 0.9:
        return "stable_left"
    if right_fraction >= 0.9:
        return "stable_right"
    if left_fraction > 0 and right_fraction > 0:
        return "stochastic_left_right"
    if undecided_fraction >= 0.9:
        return "stable_undecided"
    return "mixed_with_undecided"


def run_seed_stability(experiment, frame, conditions, roles, seeds):
    """Run alternate seeds and attach per-condition distribution summaries."""
    fixed_frame = highest_resolution_frame(frame).set_index(
        ["left_input_hz", "right_input_hz"]
    )
    records = (
        pd.read_csv(stability_path).to_dict("records")
        if stability_path.exists()
        else []
    )
    seed_set = {int(seed) for seed in seeds}
    existing_conditions = set()
    if records:
        existing_frame = pd.DataFrame(records)
        for key, group in existing_frame.groupby(
            ["left_input_hz", "right_input_hz"], sort=False
        ):
            if set(group["seed"].astype(int)) == seed_set:
                existing_conditions.add(
                    (round(float(key[0]), 3), round(float(key[1]), 3))
                )
    for condition_index, (left_rate_hz, right_rate_hz) in enumerate(
        conditions, start=1
    ):
        condition_key = (round(left_rate_hz, 3), round(right_rate_hz, 3))
        if condition_key in existing_conditions:
            continue
        fixed_row = fixed_frame.loc[(left_rate_hz, right_rate_hz)]
        trial_rows = []
        for seed_index, seed in enumerate(seeds, start=1):
            result = experiment.run_condition(left_rate_hz, right_rate_hz, seed)
            trial_rows.append(result)
            print(
                f"stability {condition_index}/{len(conditions)} "
                f"seed {seed_index}/{len(seeds)} "
                f"L={left_rate_hz:g} R={right_rate_hz:g} "
                f"{result['decision']} margin={result['decision_margin']}",
                flush=True,
            )
        trial_frame = pd.DataFrame(trial_rows)
        left_fraction = float((trial_frame.decision == "LEFT").mean())
        right_fraction = float((trial_frame.decision == "RIGHT").mean())
        undecided_fraction = float((trial_frame.decision == "UNDECIDED").mean())
        stability_label = classify_stability(
            left_fraction, right_fraction, undecided_fraction
        )
        summary = {
            "stability_seed_count": len(seeds),
            "left_count": int((trial_frame.decision == "LEFT").sum()),
            "right_count": int((trial_frame.decision == "RIGHT").sum()),
            "undecided_count": int((trial_frame.decision == "UNDECIDED").sum()),
            "left_fraction": left_fraction,
            "right_fraction": right_fraction,
            "undecided_fraction": undecided_fraction,
            "margin_mean": float(trial_frame.decision_margin.mean()),
            "margin_std": float(trial_frame.decision_margin.std(ddof=0)),
            "margin_min": int(trial_frame.decision_margin.min()),
            "margin_max": int(trial_frame.decision_margin.max()),
            "stability_label": stability_label,
        }
        for trial_row in trial_rows:
            trial_row.update(
                {
                    "input_condition_id": input_condition_id(
                        left_rate_hz, right_rate_hz
                    ),
                    "condition_role": roles[(left_rate_hz, right_rate_hz)],
                    "fixed_seed": fixed_seed,
                    "fixed_seed_decision": fixed_row.decision,
                    "fixed_seed_margin": int(fixed_row.decision_margin),
                    **summary,
                }
            )
            records.append(trial_row)
        pd.DataFrame(records).to_csv(stability_path, index=False)
    return pd.DataFrame(records)


def choose_minimum_margin(frame):
    candidates = frame.sort_values(
        by=["abs_decision_margin", "total_brain_spikes", "resolution_rank"]
    )
    if candidates.empty:
        return None
    row = candidates.iloc[0]
    return {
        "left_input_hz": float(row.left_input_hz),
        "right_input_hz": float(row.right_input_hz),
        "decision": row.decision,
        "decision_margin": int(row.decision_margin),
        "abs_decision_margin": int(row.abs_decision_margin),
        "total_brain_spikes": int(row.total_brain_spikes),
        "scan_phase": row.scan_phase,
    }


def choose_flip(frame):
    """Return the closest direct LEFT/RIGHT neighbor pair across scan phases."""
    all_pairs = []
    for scan_phase, step_hz in [
        ("coarse", coarse_step_hz),
        ("fine", fine_step_hz),
        ("half_hz", half_step_hz),
    ]:
        phase_frame = frame[frame.scan_phase.eq(scan_phase)]
        for pair in direct_flip_pairs(phase_frame, step_hz):
            pair["scan_phase"] = scan_phase
            all_pairs.append(pair)
    if not all_pairs:
        return None
    all_pairs.sort(
        key=lambda pair: (
            pair["input_change_hz"],
            pair["pair_score"],
        )
    )
    return all_pairs[0]


def summarize_stability(stability_frame):
    if stability_frame.empty:
        return []
    grouped = stability_frame.groupby(
        ["left_input_hz", "right_input_hz", "condition_role"], sort=False
    )
    summaries = []
    for (left_rate_hz, right_rate_hz, role), group in grouped:
        first = group.iloc[0]
        summaries.append(
            {
                "left_input_hz": float(left_rate_hz),
                "right_input_hz": float(right_rate_hz),
                "condition_role": role,
                "fixed_seed_decision": first.fixed_seed_decision,
                "fixed_seed_margin": int(first.fixed_seed_margin),
                "left_fraction": float(first.left_fraction),
                "right_fraction": float(first.right_fraction),
                "undecided_fraction": float(first.undecided_fraction),
                "margin_mean": float(first.margin_mean),
                "margin_std": float(first.margin_std),
                "margin_min": int(first.margin_min),
                "margin_max": int(first.margin_max),
                "stability_label": first.stability_label,
            }
        )
    return summaries


def save_plots(boundary_frame, selected_frame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm

    coarse_frame = boundary_frame[boundary_frame.scan_phase.eq("coarse")].copy()
    left_values = sorted(coarse_frame.left_input_hz.unique())
    right_values = sorted(coarse_frame.right_input_hz.unique())
    decision_codes = {"LEFT": -1, "UNDECIDED": 0, "RIGHT": 1}
    decision_matrix = (
        coarse_frame.assign(
            decision_code=coarse_frame.decision.map(decision_codes)
        )
        .pivot(index="right_input_hz", columns="left_input_hz", values="decision_code")
        .reindex(index=right_values, columns=left_values)
    )
    decision_cmap = ListedColormap(["#4c78a8", "#bdbdbd", "#e45756"])
    decision_norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], decision_cmap.N)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(
        decision_matrix.to_numpy(),
        origin="lower",
        aspect="equal",
        extent=[
            min(left_values) - coarse_step_hz / 2,
            max(left_values) + coarse_step_hz / 2,
            min(right_values) - coarse_step_hz / 2,
            max(right_values) + coarse_step_hz / 2,
        ],
        cmap=decision_cmap,
        norm=decision_norm,
    )
    colorbar = fig.colorbar(image, ax=ax, ticks=[-1, 0, 1])
    colorbar.ax.set_yticklabels(["LEFT", "UNDECIDED", "RIGHT"])
    ax.set(
        xlabel="P9 LEFT input (Hz; v3.1.0 annotation side)",
        ylabel="P9 RIGHT input (Hz; v3.1.0 annotation side)",
        title="DNa02 decision map · fixed seed 783 · coarse 5 Hz grid",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "decision_map.png", dpi=180)
    plt.close(fig)

    margin_matrix = (
        coarse_frame.pivot(
            index="right_input_hz",
            columns="left_input_hz",
            values="decision_margin",
        )
        .reindex(index=right_values, columns=left_values)
    )
    margin_values = margin_matrix.to_numpy(dtype=float)
    margin_limit = max(1.0, float(np.nanmax(np.abs(margin_values))))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(
        margin_values,
        origin="lower",
        aspect="equal",
        extent=[
            min(left_values) - coarse_step_hz / 2,
            max(left_values) + coarse_step_hz / 2,
            min(right_values) - coarse_step_hz / 2,
            max(right_values) + coarse_step_hz / 2,
        ],
        cmap="coolwarm",
        norm=TwoSlopeNorm(vmin=-margin_limit, vcenter=0, vmax=margin_limit),
    )
    fig.colorbar(image, ax=ax, label="Decision margin = RIGHT spikes − LEFT spikes")
    ax.set(
        xlabel="P9 LEFT input (Hz; v3.1.0 annotation side)",
        ylabel="P9 RIGHT input (Hz; v3.1.0 annotation side)",
        title="DNa02 decision-margin heatmap · fixed seed 783",
    )
    ax.set_xticks(left_values)
    ax.set_yticks(right_values)
    fig.tight_layout()
    fig.savefig(out_dir / "decision_margin_heatmap.png", dpi=180)
    plt.close(fig)

    zoom_frame = boundary_frame[boundary_frame.scan_phase.isin(["fine", "half_hz"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    if not zoom_frame.empty:
        zoom_margin_limit = max(
            1.0, float(zoom_frame.decision_margin.abs().max())
        )
        for decision, color in [
            ("LEFT", "#4c78a8"),
            ("UNDECIDED", "#8f8f8f"),
            ("RIGHT", "#e45756"),
        ]:
            subset = zoom_frame[zoom_frame.decision.eq(decision)]
            if not subset.empty:
                axes[0].scatter(
                    subset.left_input_hz,
                    subset.right_input_hz,
                    s=42,
                    color=color,
                    label=decision,
                )
        axes[1].scatter(
            zoom_frame.left_input_hz,
            zoom_frame.right_input_hz,
            c=zoom_frame.decision_margin,
            cmap="coolwarm",
            norm=TwoSlopeNorm(
                vmin=-zoom_margin_limit,
                vcenter=0,
                vmax=zoom_margin_limit,
            ),
            s=42,
        )
        for _, row in selected_frame.iterrows():
            if row.condition_role != "near_boundary":
                continue
            axes[0].annotate(
                "N",
                (row.left_input_hz, row.right_input_hz),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=8,
                color="black",
            )
        x_min = float(zoom_frame.left_input_hz.min()) - 1
        x_max = float(zoom_frame.left_input_hz.max()) + 1
        y_min = float(zoom_frame.right_input_hz.min()) - 1
        y_max = float(zoom_frame.right_input_hz.max()) + 1
        for ax in axes:
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set(
                xlabel="P9 LEFT input (Hz)",
                ylabel="P9 RIGHT input (Hz)",
            )
        axes[0].set_title("Fine decision labels (N = selected near-boundary)")
        axes[0].legend(title="DNa02 decision")
        axes[1].set_title("Fine decision margin (RIGHT − LEFT spikes)")
        fig.suptitle("Near-boundary zoom · 1 Hz / optional 0.5 Hz scans")
    else:
        axes[0].set_title("No fine-scan points")
        axes[1].set_visible(False)
    fig.savefig(out_dir / "near_boundary_zoom.png", dpi=180)
    plt.close(fig)


def analyze_and_write(boundary_frame, stability_frame, side_ids, protocol):
    scored = add_boundary_metrics(boundary_frame)
    scored.to_csv(boundary_path, index=False)
    high_resolution = highest_resolution_frame(scored)
    minimum_margin = choose_minimum_margin(high_resolution)
    minimum_flip = choose_flip(boundary_frame)
    stability_summaries = summarize_stability(stability_frame)

    near_boundary = [
        item
        for item in stability_summaries
        if item["condition_role"] == "near_boundary"
    ]
    near_boundary.sort(
        key=lambda item: (
            -(
                min(item["left_fraction"], item["right_fraction"])
                if item["left_fraction"] > 0 and item["right_fraction"] > 0
                else 0.0
            ),
            abs(item["fixed_seed_margin"]),
            item["left_input_hz"],
            item["right_input_hz"],
        )
    )
    near_boundary = near_boundary[:5]

    stable_left_candidates = [
        item
        for item in stability_summaries
        if item["condition_role"] == "stable_left_control"
    ]
    stable_right_candidates = [
        item
        for item in stability_summaries
        if item["condition_role"] == "stable_right_control"
    ]
    stable_left_candidates.sort(
        key=lambda item: (item["left_fraction"], abs(item["fixed_seed_margin"])),
        reverse=True,
    )
    stable_right_candidates.sort(
        key=lambda item: (item["right_fraction"], abs(item["fixed_seed_margin"])),
        reverse=True,
    )
    stable_left = stable_left_candidates[0] if stable_left_candidates else None
    stable_right = stable_right_candidates[0] if stable_right_candidates else None

    selected_frame = pd.DataFrame(stability_summaries)
    if selected_frame.empty:
        selected_frame = pd.DataFrame(
            columns=["left_input_hz", "right_input_hz", "condition_role"]
        )
    save_plots(boundary_frame, selected_frame)

    flip_found = minimum_flip is not None
    selection = {
        "success": True,
        "boundary_found": flip_found,
        "annotation_version": side_ids["annotation_version"],
        "annotation_side_mapping": {
            "p9_left": side_ids["p9_left"],
            "p9_right": side_ids["p9_right"],
            "d_na02_left": side_ids["d_na02_left"],
            "d_na02_right": side_ids["d_na02_right"],
        },
        "protocol": protocol,
        "coarse_scan": {
            "left_min_hz": coarse_start_hz,
            "left_max_hz": coarse_end_hz,
            "right_min_hz": coarse_start_hz,
            "right_max_hz": coarse_end_hz,
            "step_hz": coarse_step_hz,
            "condition_count": int(
                len(boundary_frame[boundary_frame.scan_phase.eq("coarse")])
            ),
        },
        "fine_scan": {
            "condition_count": int(
                len(boundary_frame[boundary_frame.scan_phase.eq("fine")])
            ),
            "half_hz_condition_count": int(
                len(boundary_frame[boundary_frame.scan_phase.eq("half_hz")])
            ),
        },
        "control_scan": {
            "condition_count": int(
                len(boundary_frame[boundary_frame.scan_phase.eq("control")])
            ),
            "purpose": "input-only extension for seed-stable LEFT control",
        },
        "minimum_abs_decision_margin": minimum_margin,
        "minimum_input_change_for_left_right_flip": minimum_flip,
        "stable_left_control": stable_left,
        "stable_right_control": stable_right,
        "near_boundary_conditions": near_boundary,
        "seed_stability_condition_count": int(
            stability_frame[["left_input_hz", "right_input_hz"]]
            .drop_duplicates()
            .shape[0]
            if not stability_frame.empty
            else 0
        ),
        "files": {
            "boundary_scan_csv": str(boundary_path.relative_to(root)),
            "seed_stability_csv": str(stability_path.relative_to(root)),
            "decision_map_png": str((out_dir / "decision_map.png").relative_to(root)),
            "decision_margin_heatmap_png": str(
                (out_dir / "decision_margin_heatmap.png").relative_to(root)
            ),
            "near_boundary_zoom_png": str(
                (out_dir / "near_boundary_zoom.png").relative_to(root)
            ),
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    selection_path.write_text(json.dumps(selection, indent=2, allow_nan=False))
    return selection


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coarse-start-hz", type=float, default=coarse_start_hz)
    parser.add_argument("--coarse-end-hz", type=float, default=coarse_end_hz)
    parser.add_argument("--coarse-step-hz", type=float, default=coarse_step_hz)
    parser.add_argument("--stability-seed-count", type=int, default=stability_seed_count)
    parser.add_argument("--near-condition-count", type=int, default=near_condition_count)
    parser.add_argument("--skip-stability", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    return parser.parse_args()


def main():
    global coarse_start_hz, coarse_end_hz, coarse_step_hz
    global stability_seed_count, near_condition_count

    args = parse_args()
    coarse_start_hz = args.coarse_start_hz
    coarse_end_hz = args.coarse_end_hz
    coarse_step_hz = args.coarse_step_hz
    stability_seed_count = args.stability_seed_count
    near_condition_count = args.near_condition_count
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        boundary_frame = pd.read_csv(boundary_path)
        stability_frame = (
            pd.read_csv(stability_path) if stability_path.exists() else pd.DataFrame()
        )
        side_ids = load_side_ids()
        protocol = {
            "burn_in_ms": burn_in_ms,
            "snapshot_continuation_ms": continuation_ms,
            "fixed_seed": fixed_seed,
            "decision_rule": (
                "LEFT if L-R>=max(2,0.05*(L+R)); "
                "RIGHT if R-L>=max(2,0.05*(L+R)); else UNDECIDED"
            ),
            "decision_margin": "right_spikes - left_spikes",
            "neuron_perturbation": False,
        }
        selection = analyze_and_write(
            boundary_frame, stability_frame, side_ids, protocol
        )
        print(json.dumps(selection, indent=2), flush=True)
        return

    side_ids = load_side_ids()
    base.OUT = out_dir
    boundary_rows = []
    if boundary_path.exists():
        boundary_rows = pd.read_csv(boundary_path).to_dict("records")

    experiment = BoundaryExperiment(side_ids)
    coarse_values = rate_grid(coarse_start_hz, coarse_end_hz, coarse_step_hz)
    coarse_conditions = [
        (left_rate_hz, right_rate_hz)
        for right_rate_hz in coarse_values
        for left_rate_hz in coarse_values
    ]
    run_scan(experiment, boundary_rows, coarse_conditions, "coarse")

    coarse_frame = pd.DataFrame(boundary_rows)
    coarse_frame = coarse_frame[coarse_frame.scan_phase.eq("coarse")].copy()
    coarse_frame = add_boundary_metrics(coarse_frame)
    anchors, coarse_pairs = select_anchors(coarse_frame)
    fine_windows = make_windows(
        anchors,
        half_width_hz=5.0,
        minimum_hz=coarse_start_hz,
        maximum_hz=coarse_end_hz,
    )
    fine_conditions = conditions_from_windows(fine_windows, fine_step_hz)
    run_scan(experiment, boundary_rows, fine_conditions, "fine")

    current_frame = pd.DataFrame(boundary_rows)
    fine_frame = current_frame[current_frame.scan_phase.eq("fine")].copy()
    fine_pairs = direct_flip_pairs(fine_frame, fine_step_hz)
    half_windows = []
    half_conditions = []
    if not fine_pairs:
        fine_scored = add_boundary_metrics(fine_frame)
        half_anchors = [
            (float(row.left_input_hz), float(row.right_input_hz))
            for row in fine_scored.sort_values("abs_decision_margin").head(3).itertuples()
        ]
        half_windows = make_windows(
            half_anchors or anchors[:1],
            half_width_hz=2.0,
            minimum_hz=coarse_start_hz,
            maximum_hz=coarse_end_hz,
        )
        half_conditions = conditions_from_windows(half_windows, half_step_hz)
        run_scan(experiment, boundary_rows, half_conditions, "half_hz")

    # The main boundary scan is intentionally limited to 180–260 Hz.  Add a
    # small input-only extension so a truly seed-stable LEFT control can be
    # reported even if the main square contains only stochastic LEFT cases.
    control_conditions = unique_conditions(
        [
            (280.0, 160.0),
            (300.0, 160.0),
            (320.0, 160.0),
            (300.0, 180.0),
            (320.0, 180.0),
        ]
    )
    run_scan(experiment, boundary_rows, control_conditions, "control")

    boundary_frame = pd.DataFrame(boundary_rows)
    stability_conditions, roles, _scored = candidate_conditions(
        boundary_frame, anchors
    )
    for condition in control_conditions:
        roles[condition] = "stable_left_control"
        stability_conditions.append(condition)
    stability_conditions = unique_conditions(stability_conditions)
    stability_seeds = list(
        range(stability_seed_start, stability_seed_start + stability_seed_count)
    )
    if args.skip_stability:
        stability_frame = pd.DataFrame()
        stability_path.unlink(missing_ok=True)
    else:
        stability_frame = run_seed_stability(
            experiment,
            boundary_frame,
            stability_conditions,
            roles,
            stability_seeds,
        )

    protocol = {
        "backend": "Brian2 Cython runtime CPU",
        "connectivity_unchanged": True,
        "lif_model_unchanged": True,
        "burn_in_ms": burn_in_ms,
        "snapshot_continuation_ms": continuation_ms,
        "fixed_seed": fixed_seed,
        "stability_seeds": stability_seeds,
        "dt_ms": 0.1,
        "decision_rule": (
            "LEFT if L-R>=max(2,0.05*(L+R)); "
            "RIGHT if R-L>=max(2,0.05*(L+R)); else UNDECIDED"
        ),
        "decision_margin": "right_spikes - left_spikes",
        "neuron_perturbation": False,
        "coarse_pairs_found": len(coarse_pairs),
        "coarse_anchors": [
            {"left_input_hz": left, "right_input_hz": right}
            for left, right in anchors
        ],
        "fine_windows": fine_windows,
        "half_hz_windows": half_windows,
        "control_conditions": [
            {"left_input_hz": left, "right_input_hz": right}
            for left, right in control_conditions
        ],
    }
    selection = analyze_and_write(boundary_frame, stability_frame, side_ids, protocol)
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == "__main__":
    main()
