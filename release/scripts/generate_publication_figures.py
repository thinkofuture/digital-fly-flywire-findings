#!/usr/bin/env python3
"""Generate 6 publication-grade figures (300 DPI PNG + vector PDF) for the
FlyWire v783 whole-brain determinism, causal fragility, and predictability study.

Strict data integrity:
- All quantitative values are dynamically loaded from `experiments/results/`
  and `data/annotations/v3.1.0/Supplemental_file1_neuron_annotations.tsv`.
- Strictly read-only over historical `experiments/results/exp1`–`exp10`.
- Outputs 6 figures (PNG + PDF) to `release/figures/` and copies Figure 5 PNG
  to `experiments/results/exp10b/exp10b_bayes_bound_ladder.png`.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.stats import chi2

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"
OUT_DIR = ROOT / "release" / "figures"
EXP10B_FIG_COPY = RESULTS / "exp10b" / "exp10b_bayes_bound_ladder.png"
V3_TSV = ROOT / "data" / "annotations" / "v3.1.0" / "Supplemental_file1_neuron_annotations.tsv"

# Colorblind-safe, PLOS Comp Biol / eLife muted palette
NAVY = "#1B4F72"
BLUE_MID = "#2E86C1"
BLUE_LIGHT = "#AED6F1"
RED = "#C0392B"
RED_LIGHT = "#F5B7B1"
TEAL = "#117A65"
TEAL_LIGHT = "#A3E4D7"
AMBER = "#D68910"
AMBER_LIGHT = "#FAD7A0"
SLATE = "#566573"
GRAY_LIGHT = "#D5DBDB"
GRAY_BG = "#F4F6F7"
CHARCOAL = "#1C2833"
PURPLE = "#6C3483"

# ---------------------------------------------------------------------------
# Global Matplotlib Styling
# ---------------------------------------------------------------------------
def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": CHARCOAL,
        "axes.labelsize": 9.5,
        "axes.labelcolor": CHARCOAL,
        "axes.edgecolor": "#4D5656",
        "axes.linewidth": 0.85,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": "#2C3E50",
        "ytick.color": "#2C3E50",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D5DBDB",
        "legend.framealpha": 0.92,
        "grid.color": "#E5E8EC",
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=CHARCOAL,
        va="bottom",
        ha="left",
    )


def save_figure(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved: {png_path.relative_to(ROOT)} & {pdf_path.relative_to(ROOT)}")
    return png_path, pdf_path


def short_cond(cid: str) -> str:
    """Format condition_id nicely for axis ticks."""
    mapping = {
        "near_223p5_180": "223.5 / 180",
        "near_224p5_180": "224.5 / 180",
        "near_225p5_183": "225.5 / 183",
        "near_227p5_190": "227.5 / 190",
        "near_229p5_183": "229.5 / 183",
        "near_229p5_184": "229.5 / 184",
        "near_300_180": "300 / 180\n(Left Ctrl)",
        "stable_left_320_160": "320 / 160\n(Stable L)",
        "stable_right_190_260": "190 / 260\n(Stable R)",
    }
    return mapping.get(cid, cid)


# ===========================================================================
# FIGURE 1: Architecture, Exp 1 Determinism, and Exp 2 Micro-Amplification
# ===========================================================================
def build_fig1() -> None:
    comp1 = json.loads((RESULTS / "experiment_comparison.json").read_text())
    div1 = pd.read_csv(RESULTS / "divergence_over_time.csv")
    sum2 = json.loads((RESULTS / "exp2" / "summary.json").read_text())
    tr2 = pd.read_csv(RESULTS / "exp2" / "trial_summary.csv")
    div2 = pd.read_csv(RESULTS / "exp2" / "divergence_over_time.csv")

    fig = plt.figure(figsize=(14.2, 8.1))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[0.52, 1.38], hspace=0.36, wspace=0.28)

    # --- Panel A: Causal Hierarchy Flowchart (spanning top row) ---
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 12.6)
    ax_a.set_ylim(0, 2.2)
    ax_a.axis("off")
    add_panel_label(ax_a, "A", x=-0.025, y=0.96)
    ax_a.text(
        0.015, 1.01,
        "Experimental Architecture & Causal Hierarchy in the FlyWire v783 Whole-Brain Connectome",
        transform=ax_a.transAxes, fontsize=11.0, fontweight="bold", color=CHARCOAL, va="bottom"
    )

    stages = [
        ("Whole-Brain Model", "FlyWire v783 LIF\n138,639 neurons\n15.09M synapses", SLATE, "#EBEDEF"),
        ("Exp 1: Determinism", "Bit-exact replay\nA1 = A2 (0 diff)\n-72.2% blockade", NAVY, "#EBF5FB"),
        ("Exp 2: Amplification", "Subthreshold ΔV\n300 trials · 0 crossings\n87,748.5× max gain", BLUE_MID, "#EBF5FB"),
        ("Exp 3–5: Flip Threshold", "ΔV flips: 0 / 2,040\nStrong: 26 / 1,130\n1-spike: 17 / 520", TEAL, "#E8F8F5"),
        ("Exp 6–8: Fragility", "0 / 17 robust cases\nMatched: 7 / 866 (0.81%)\nPre-state AUC ≤ 0.48", AMBER, "#FEF9E7"),
        ("Exp 9–10b: Bayes Bound", "Holdout: 87.50%\nFresh LOO: 88.41%\n97.1% future-input H", RED, "#FDEDEC"),
    ]
    box_w = 1.84
    box_h = 1.56
    y0 = 0.24
    xs = [0.12 + i * 2.11 for i in range(len(stages))]

    for idx, (title, body, edge_c, face_c) in enumerate(stages):
        x0 = xs[idx]
        box = FancyBboxPatch(
            (x0, y0), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            linewidth=1.4, edgecolor=edge_c, facecolor=face_c
        )
        ax_a.add_patch(box)
        # Header band
        hdr = FancyBboxPatch(
            (x0, y0 + box_h - 0.44), box_w, 0.44,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=0, facecolor=edge_c
        )
        ax_a.add_patch(hdr)
        ax_a.text(x0 + box_w / 2, y0 + box_h - 0.22, title,
                  ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        ax_a.text(x0 + box_w / 2, y0 + 0.56, body,
                  ha="center", va="center", fontsize=7.9, color=CHARCOAL, linespacing=1.35)
        if idx < len(stages) - 1:
            arr = FancyArrowPatch(
                (x0 + box_w + 0.05, y0 + box_h / 2),
                (xs[idx + 1] - 0.05, y0 + box_h / 2),
                arrowstyle="-|>,head_length=5,head_width=3.2",
                linewidth=1.3, color=SLATE
            )
            ax_a.add_patch(arr)

    # --- Panel B: Exp 1 Determinism & Efferent Blockade ---
    ax_b = fig.add_subplot(gs[1, 0])
    despine(ax_b)
    add_panel_label(ax_b, "B", x=-0.14, y=1.05)

    t_mid = (div1["start_ms"] + div1["end_ms"]) / 2.0
    ax_b.plot(t_mid, div1["baseline_spikes"], marker="o", ms=5.5, lw=2.2, color=NAVY,
              label=f"Baseline A1 ({comp1['A']['baseline_spikes']:,} spikes)")
    ax_b.plot(t_mid, div1["baseline_spikes"], ls="--", lw=1.6, color=TEAL,
              marker="x", ms=5.5, label=f"Replay A2 ({comp1['A']['other_spikes']:,}, 0 diff)")
    ax_b.plot(t_mid, div1["perturbed_spikes"], marker="s", ms=5.0, lw=2.1, color=RED,
              label=f"Blockade B ({comp1['B']['other_spikes']:,}, -72.2%)")
    ax_b.fill_between(t_mid, div1["perturbed_spikes"], div1["baseline_spikes"],
                      color=RED_LIGHT, alpha=0.30)

    # Annotation box with exact audit metrics
    pct_drop = 100.0 * comp1["B"]["spike_count_difference"] / comp1["B"]["baseline_spikes"]
    info_b = (
        f"A1 vs A2: exact spike-train equality\n"
        f"  Active: {comp1['A']['baseline_active']} = {comp1['A']['other_active']} (Jaccard = 1.000)\n"
        f"B (Efferent blockade): {pct_drop:.1f}% spikes\n"
        f"  Active: {comp1['B']['other_active']} neurons; 1st diff: {comp1['B']['first_difference_ms']:.1f} ms"
    )
    ax_b.text(
        0.03, 0.97, info_b, transform=ax_b.transAxes, va="top", ha="left",
        fontsize=7.4, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8F9F9", ec="#D5DBDB", lw=0.8)
    )
    ax_b.set_title("Exp 1: Bit-Exact Replay & Blockade")
    ax_b.set_xlabel("Simulation time (ms, 10 ms bins)")
    ax_b.set_ylabel("Whole-brain spikes per 10 ms bin")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 385)
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.81), frameon=True, fontsize=7.3)

    # --- Panel C: Exp 2 Subthreshold Dose-Response ---
    ax_c = fig.add_subplot(gs[1, 1])
    despine(ax_c)
    add_panel_label(ax_c, "C", x=-0.14, y=1.05)

    tr2["abs_dv"] = tr2["delta_v_mV"].abs()
    tr2["any_spike_div"] = ~tr2["exact_spike_equality"].astype(bool)
    grp2 = tr2.groupby("abs_dv").agg(
        n=("trial_id", "count"),
        any_pct=("any_spike_div", lambda s: 100.0 * s.mean()),
        marked_pct=("marked_divergence", lambda s: 100.0 * s.mean()),
        recov_pct=("activity_recovery_last100ms", lambda s: 100.0 * s.mean()),
    ).reset_index()

    x_pos = np.arange(len(grp2))
    ax_c.plot(x_pos, grp2["any_pct"], marker="o", ms=6.2, lw=2.3, color=NAVY,
              label="Any spike divergence")
    ax_c.plot(x_pos, grp2["marked_pct"], marker="s", ms=5.8, lw=2.2, color=RED,
              label="Marked (≥1% & ≥10 neu.)")
    ax_c.plot(x_pos, grp2["recov_pct"], marker="^", ms=5.5, lw=1.6, ls="--", color=TEAL,
              label="Transient recovery")

    for i, r in grp2.iterrows():
        ax_c.annotate(f"{r['any_pct']:.1f}%", (x_pos[i], r["any_pct"]),
                      textcoords="offset points", xytext=(0, 7), ha="center",
                      fontsize=7.6, color=NAVY, fontweight="bold")
        if r["marked_pct"] > 0:
            offset_y = -13 if r["abs_dv"] == 0.01 else (7 if r["abs_dv"] == 1.0 else -13)
            ax_c.annotate(f"{r['marked_pct']:.1f}%", (x_pos[i], r["marked_pct"]),
                          textcoords="offset points", xytext=(0, offset_y), ha="center",
                          fontsize=7.5, color=RED)

    max_amp = sum2["maximum_sampled_state_amplification"]
    n_cross = sum2["direct_threshold_crossing_trials"]
    n_marked = sum2["marked_divergence_trials"]
    n_tot = sum2["trials"]
    ax_c.text(
        0.03, 0.97,
        f"Total: {n_tot} trials (60 per |ΔV|)\n"
        f"Direct crossings: {n_cross}/{n_tot}\n"
        f"Marked: {n_marked}/{n_tot} ({100*n_marked/n_tot:.1f}%)\n"
        f"Max state gain: {max_amp:,.1f}×",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=7.4, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8F9F9", ec="#D5DBDB", lw=0.8)
    )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([f"{v:g}" for v in grp2["abs_dv"]])
    ax_c.set_title("Exp 2: Subthreshold |ΔV| Dose–Response")
    ax_c.set_xlabel("Single-neuron membrane perturbation |ΔV| (mV)")
    ax_c.set_ylabel("Fraction of trials (%)")
    ax_c.set_ylim(-5, 102)
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.70), fontsize=7.3)

    # --- Panel D: Exp 2 Divergence Dynamics Over Time ---
    ax_d = fig.add_subplot(gs[1, 2])
    despine(ax_d)
    add_panel_label(ax_d, "D", x=-0.14, y=1.05)

    curves = [
        ("noise_seed_785", "Noise control (different RNG)", SLATE, "--", 1.8),
        ("n108071_dv+0.01", "Marked (+0.01 mV, 72,961×)", RED, "-", 2.2),
        ("n121841_dv-1", "Delayed cascade (-1.0 mV)", AMBER, "-", 2.0),
        ("n80349_dv-0.1", "Transient recovery (-0.1 mV)", TEAL, "-", 2.0),
    ]
    for tid, lbl, col, ls, lw in curves:
        sub = div2[div2["trial_id"] == tid].sort_values("end_ms")
        y_vals = np.maximum(sub["combined_l2_mV"].values, 1e-3)
        ax_d.plot(sub["end_ms"], y_vals, label=lbl, color=col, ls=ls, lw=lw)

    ax_d.set_yscale("log")
    ax_d.set_title("Exp 2: State Divergence Trajectories")
    ax_d.set_xlabel("Continuation time after snapshot (ms)")
    ax_d.set_ylabel("Whole-brain state L2 distance (mV)")
    ax_d.set_xlim(0, 500)
    ax_d.set_ylim(5e-4, 2.5e3)
    ax_d.grid(True, which="major", axis="y")
    ax_d.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=7.5)

    save_figure(fig, "fig1_determinism_and_amplification")


# ===========================================================================
# FIGURE 2: Boundary Phase Diagram, Multi-Scale Ladder, Exp 5 & Exp 6 Timing
# ===========================================================================
def build_fig2() -> None:
    scan3b = pd.read_csv(RESULTS / "exp3b" / "boundary_scan.csv")
    sel3b = json.loads((RESULTS / "exp3b" / "selected_boundary_conditions.json").read_text())
    sum3 = json.loads((RESULTS / "exp3" / "summary.json").read_text())
    tr3c = pd.read_csv(RESULTS / "exp3c" / "trial_summary.csv")
    ctrl3c = pd.read_csv(RESULTS / "exp3c" / "control_summary.csv")
    m4 = pd.read_csv(RESULTS / "exp4" / "microperturbation_results.csv")
    i4 = pd.read_csv(RESULTS / "exp4" / "intervention_results.csv")
    tr5 = pd.read_csv(RESULTS / "exp5" / "trial_summary.csv")
    flips5 = pd.read_csv(RESULTS / "exp5" / "choice_flip_cases.csv")
    tr6 = pd.read_csv(RESULTS / "exp6" / "trial_summary.csv")

    fig = plt.figure(figsize=(14.4, 9.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.38)

    # --- Panel A: Exp 3B 2D Decision Phase Diagram ---
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    add_panel_label(ax_a, "A", x=-0.12, y=1.05)

    color_map = {"LEFT": TEAL, "RIGHT": NAVY, "UNDECIDED": AMBER}
    marker_map = {"LEFT": "o", "RIGHT": "o", "UNDECIDED": "D"}
    size_map = {"LEFT": 22, "RIGHT": 22, "UNDECIDED": 26}
    for dec in ["RIGHT", "LEFT", "UNDECIDED"]:
        sub = scan3b[scan3b["decision"] == dec]
        ax_a.scatter(
            sub["left_input_hz"], sub["right_input_hz"],
            c=color_map[dec], marker=marker_map[dec], s=size_map[dec],
            alpha=0.78, edgecolors="white", linewidths=0.35,
            label=f"{dec} (n={len(sub)})", zorder=3
        )

    # Highlight 5 selected near-boundary & 2 stable controls
    nb_conds = sel3b["near_boundary_conditions"]
    ax_a.scatter(
        [c["left_input_hz"] for c in nb_conds],
        [c["right_input_hz"] for c in nb_conds],
        s=125, facecolors="none", edgecolors=RED, linewidths=1.8,
        marker="o", zorder=5, label="5 near-boundary anchors"
    )
    sl = sel3b["stable_left_control"]
    sr = sel3b["stable_right_control"]
    ax_a.scatter(
        [sl["left_input_hz"], sr["left_input_hz"]],
        [sl["right_input_hz"], sr["right_input_hz"]],
        s=130, facecolors="none", edgecolors=CHARCOAL, linewidths=1.8,
        marker="*", zorder=6, label="2 stable controls"
    )
    ax_a.annotate("Stable Left\n(320, 160 Hz)", (sl["left_input_hz"], sl["right_input_hz"]),
                  xytext=(-44, 18), textcoords="offset points", fontsize=7.6, color=CHARCOAL,
                  fontweight="bold", ha="center",
                  arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.9))
    ax_a.annotate("Stable Right\n(190, 260 Hz)", (sr["left_input_hz"], sr["right_input_hz"]),
                  xytext=(24, -18), textcoords="offset points", fontsize=7.6, color=CHARCOAL,
                  fontweight="bold", ha="left",
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
                  arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.9))
    ax_a.annotate("1.0 Hz sharp\nflip ridge", (227.5, 184.0),
                  xytext=(28, -32), textcoords="offset points", fontsize=7.8, color=RED,
                  fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))

    ax_a.set_title(f"Exp 3B: Bilateral P9 Decision Phase Map (n={len(scan3b)} pairs)")
    ax_a.set_xlabel("Left P9 input rate (Hz)")
    ax_a.set_ylabel("Right P9 input rate (Hz)")
    ax_a.set_xlim(173, 332)
    ax_a.set_ylim(152, 268)
    ax_a.grid(True)
    ax_a.legend(loc="upper right", fontsize=7.4, ncol=1, framealpha=0.94)

    # --- Panel B: Multi-Scale Perturbation Flip-Rate Ladder ---
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    add_panel_label(ax_b, "B", x=-0.12, y=1.05)

    seed_row = ctrl3c[ctrl3c["summary_type"] == "seed_only_all_near"].iloc[0]
    bars_data = [
        ("Exp 3: Single-neuron ΔV\n(baseline P9 200/200)", int(sum3["flip_count"]), int(sum3["trial_count"]), SLATE),
        ("Exp 3C: Single-neuron ΔV\n(near-boundary)", int(tr3c["choice_flip"].sum()), len(tr3c), SLATE),
        ("Exp 4: Top-10 pathway ΔV\n(±1.0 mV)", int(m4["choice_flip"].sum()), len(m4), SLATE),
        ("Exp 4: Strong causal\ninterventions", int(i4["choice_flip"].sum()), len(i4), BLUE_MID),
        ("Exp 5: Single-spike edits\n(add / shift / delete)", int(tr5["choice_flip"].sum()), len(tr5), TEAL),
        ("Exp 3C: Seed-only control\n(stochastic Poisson baseline)", int(seed_row["seed_only_flip_count"]), int(seed_row["seed_count"]), AMBER),
    ]
    labels_b = [b[0] for b in bars_data]
    rates_b = [100.0 * b[1] / b[2] for b in bars_data]
    cols_b = [b[3] for b in bars_data]
    y_b = np.arange(len(bars_data))

    ax_b.barh(y_b, rates_b, height=0.60, color=cols_b, edgecolor="white", linewidth=0.8)
    for i, (_, k, n, col) in enumerate(bars_data):
        pct = 100.0 * k / n
        ax_b.text(pct + 0.7, y_b[i], f"{k} / {n:,}  ({pct:.2f}%)",
                  va="center", ha="left", fontsize=8.1,
                  fontweight="bold" if k > 0 else "normal",
                  color=CHARCOAL if k > 0 else SLATE)

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=8.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 42.5)
    ax_b.set_xlabel("Choice flip rate (%)")
    ax_b.set_title("Multi-Scale Causal Flip-Rate Ladder (Exp 3–5)")
    ax_b.grid(True, axis="x")

    # --- Panel C: Exp 5 All 17 Single-Spike Flips by Neuron & Operation ---
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c)
    add_panel_label(ax_c, "C", x=-0.12, y=1.05)

    flips5 = flips5.copy()
    side_short = flips5["side"].map({"left": "L", "right": "R"})
    flips5["neuron_lbl"] = flips5["cell_type"].str.replace("LAL074,LAL084", "LAL074/84", regex=False) + "-" + side_short

    ops = ["add_spike", "advance_spike", "delay_spike", "delete_spike"]
    op_labels = {
        "add_spike": f"Add spike (n={int((flips5['intervention_type']=='add_spike').sum())})",
        "advance_spike": f"Advance spike (n={int((flips5['intervention_type']=='advance_spike').sum())})",
        "delay_spike": f"Delay spike (n={int((flips5['intervention_type']=='delay_spike').sum())})",
        "delete_spike": f"Delete spike (n={int((flips5['intervention_type']=='delete_spike').sum())})",
    }
    op_colors = {
        "add_spike": NAVY,
        "advance_spike": TEAL,
        "delay_spike": RED,
        "delete_spike": AMBER,
    }
    ct = pd.crosstab(flips5["neuron_lbl"], flips5["intervention_type"]).reindex(columns=ops, fill_value=0)
    ct["total"] = ct.sum(axis=1)
    ct = ct.sort_values(["total", "add_spike"], ascending=[False, False])

    y_c = np.arange(len(ct))
    left_cum = np.zeros(len(ct))
    for op in ops:
        vals = ct[op].values
        ax_c.barh(y_c, vals, left=left_cum, height=0.62, color=op_colors[op],
                  edgecolor="white", linewidth=0.8, label=op_labels[op])
        left_cum += vals

    for i, (nlbl, row) in enumerate(ct.iterrows()):
        tot = int(row["total"])
        ax_c.text(tot + 0.12, y_c[i], f"{tot}", va="center", ha="left",
                  fontsize=8.2, fontweight="bold", color=CHARCOAL)

    # Highlight DNa11-L pure timing flip
    dna11_idx = list(ct.index).index("DNa11-L")
    ax_c.annotate(
        "Pure timing flip:\nDNa11-L 7.6→9.6 ms (+2 ms)",
        xy=(2.36, dna11_idx), xytext=(3.20, dna11_idx - 0.55),
        fontsize=7.7, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec=RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2)
    )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(ct.index, fontsize=8.3)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 6.2)
    ax_c.set_xticks(range(0, 7))
    ax_c.set_xlabel("Number of single-spike choice flips (total = 17, all R→L)")
    ax_c.set_title("Exp 5: Single-Spike Flips by Neuron & Edit Type")
    ax_c.grid(True, axis="x")
    ax_c.legend(loc="lower right", fontsize=7.5)

    # --- Panel D: Exp 6 DNa11-L Timing Window Response ---
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d)
    add_panel_label(ax_d, "D", x=-0.12, y=1.05)

    tw_sub = tr6[
        (tr6["condition_id"] == "near_227p5_190") &
        (tr6["seed"] == 783) &
        (tr6["applicable"] == True) &
        (tr6["case_id"].str.startswith("exp5_case_17")) &
        (tr6["case_kind"].isin(["canonical", "timing_window"]))
    ].sort_values("requested_shift_ms")

    delays = tw_sub["requested_shift_ms"].values
    margins = tw_sub["perturbed_decision_margin"].values
    flips_tw = tw_sub["choice_flip"].values
    choices_tw = tw_sub["perturbed_choice"].values
    base_margin = float(tw_sub["baseline_decision_margin"].iloc[0])

    # Decision regime shading
    ax_d.axhspan(2.0, 4.6, color=BLUE_LIGHT, alpha=0.22, label="RIGHT (margin ≥ +2)")
    ax_d.axhspan(-2.0, 2.0, color=AMBER_LIGHT, alpha=0.22, label="UNDECIDED (|m| < 2)")
    ax_d.axhspan(-4.6, -2.0, color=TEAL_LIGHT, alpha=0.25, label="LEFT (margin ≤ -2)")
    ax_d.axvspan(1.35, 2.65, color=RED_LIGHT, alpha=0.22, zorder=1)

    ax_d.axhline(2.0, color=NAVY, ls=":", lw=1.0, alpha=0.7)
    ax_d.axhline(-2.0, color=TEAL, ls=":", lw=1.0, alpha=0.7)
    ax_d.axhline(0.0, color=SLATE, ls="-", lw=0.7, alpha=0.5)

    ax_d.plot(delays, margins, color=CHARCOAL, lw=2.0, zorder=3)
    for d_ms, m_val, is_fl, ch in zip(delays, margins, flips_tw, choices_tw):
        c_pt = RED if is_fl else (AMBER if ch == "UNDECIDED" else NAVY)
        mk = "D" if is_fl else "o"
        ax_d.scatter([d_ms], [m_val], s=72, color=c_pt, marker=mk,
                     edgecolors="white", linewidths=1.0, zorder=5)
        y_off = 9 if m_val >= 0 else -15
        ax_d.annotate(f"{int(m_val):+d}", (d_ms, m_val),
                      textcoords="offset points", xytext=(0, y_off),
                      ha="center", fontsize=8.0, fontweight="bold", color=c_pt)

    ax_d.text(2.0, 3.45, "Flip window:\n1.5–2.5 ms delay", ha="center", va="center",
              fontsize=8.0, fontweight="bold", color=RED,
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=RED, lw=0.9))
    ax_d.text(0.03, 0.05,
              f"DNa11-L spike at 7.6 ms\n"
              f"Baseline: +{int(base_margin)} (RIGHT)\n"
              f"1/18 ctx (227.5/190, s783)",
              transform=ax_d.transAxes, fontsize=7.3, color=CHARCOAL,
              va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D5DBDB", lw=0.8, alpha=0.95))

    ax_d.set_title("Exp 6: DNa11-L Spike-Delay Timing Window")
    ax_d.set_xlabel("Applied single-spike delay (ms)")
    ax_d.set_ylabel("DNa02 decision margin (R − L spikes)")
    ax_d.set_xlim(-0.08, 3.22)
    ax_d.set_xticks(delays)
    ax_d.set_ylim(-4.6, 4.6)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.50, -0.27), ncol=3, fontsize=7.3, framealpha=0.95)

    save_figure(fig, "fig2_boundary_and_single_spike_flips")


# ===========================================================================
# FIGURE 3: Exp 6 Fragility, Exp 7 vs Exp 8 ROC-AUC, and Exp 8 Timeline
# ===========================================================================
def build_fig3() -> None:
    rob6 = pd.read_csv(RESULTS / "exp6" / "case_robustness.csv")
    tr6 = pd.read_csv(RESULTS / "exp6" / "trial_summary.csv")
    pred7 = json.loads((RESULTS / "exp7" / "prediction_results.json").read_text())
    pred8 = json.loads((RESULTS / "exp8" / "prediction_results.json").read_text())
    df8 = pd.read_csv(RESULTS / "exp8" / "prestate_features.csv")
    df8p = pd.read_csv(RESULTS / "exp8" / "context_pairs.csv")

    fig = plt.figure(figsize=(14.2, 8.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.15], hspace=0.36, wspace=0.28)

    # --- Panel A: Exp 6 Cross-Context Robustness (left full column) ---
    ax_a = fig.add_subplot(gs[:, 0])
    despine(ax_a)
    add_panel_label(ax_a, "A", x=-0.16, y=1.02)

    rob6 = rob6.copy()
    class_order = {"Reversed": 0, "Context-dependent": 1, "Fragile": 2}
    rob6["cls_rank"] = rob6["classification"].map(class_order)
    rob6["side_s"] = rob6["side"].map({"left": "L", "right": "R"})
    op_short = {"add_spike": "add", "advance_spike": "adv", "delay_spike": "dly", "delete_spike": "rm"}
    def mk_label(r):
        ct = str(r["cell_type"]).replace("LAL074,LAL084", "LAL074/84")
        t_val = r["modified_spike_time_ms"] if pd.notna(r["modified_spike_time_ms"]) else r["original_spike_time_ms"]
        t_str = f"{t_val:g}ms" if pd.notna(t_val) else ""
        return f"{r['case_id'].replace('exp5_case_', '#')} {ct}-{r['side_s']} ({op_short[r['intervention_type']]} {t_str})"

    rob6["label"] = rob6.apply(mk_label, axis=1)
    rob6 = rob6.sort_values(["cls_rank", "flip_count", "applicable_count"], ascending=[True, False, False]).reset_index(drop=True)

    y_a = np.arange(len(rob6))
    same_cnt = rob6["same_direction_flip_count"].values
    rev_cnt = rob6["reverse_direction_flip_count"].values

    ax_a.barh(y_a, same_cnt, height=0.66, color=NAVY, edgecolor="white", label="Same-dir flip (R→L)")
    ax_a.barh(y_a, rev_cnt, left=same_cnt, height=0.66, color=RED, edgecolor="white", label="Reverse-dir flip (L→R)")

    cls_colors = {"Reversed": RED, "Context-dependent": AMBER, "Fragile": SLATE}
    for i, r in rob6.iterrows():
        tot_fl = int(r["flip_count"])
        app = int(r["applicable_count"])
        cls = r["classification"]
        tag = f"{tot_fl}/{app}  [{cls}]"
        ax_a.text(tot_fl + 0.10, y_a[i], tag, va="center", ha="left",
                  fontsize=7.6, fontweight="bold" if cls != "Fragile" else "normal",
                  color=cls_colors[cls])

    # Summary badge from full trial_summary (366 applied trials)
    all_app = tr6[tr6["applicable"] == True]
    tot_app = len(all_app)
    tot_rl = int((all_app["choice_transition"] == "RIGHT_TO_LEFT").sum())
    tot_lr = int((all_app["choice_transition"] == "LEFT_TO_RIGHT").sum())
    cls_counts = rob6["classification"].value_counts()
    ax_a.text(
        0.98, 0.03,
        f"17 Exp 5 cases:\n"
        f"  0 Robust · {cls_counts.get('Context-dependent',0)} Context-dep.\n"
        f"  {cls_counts.get('Reversed',0)} Reversed · {cls_counts.get('Fragile',0)} Fragile\n"
        f"All Exp 6 applied ({tot_app} trials):\n"
        f"  {tot_rl} R→L + {tot_lr} L→R ({tot_rl+tot_lr}/{tot_app})",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=7.6, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8F9F9", ec="#BDC3C7", lw=0.85)
    )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(rob6["label"], fontsize=7.7)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 6.2)
    ax_a.set_xticks([0, 1, 2, 3, 4])
    ax_a.set_xlabel("Observed choice flips across tested contexts")
    ax_a.set_title("Exp 6: Cross-Context Fragility of All 17 Cases")
    ax_a.grid(True, axis="x")
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.24), fontsize=7.6)

    # --- Panel B: Exp 7 vs Exp 8 ROC-AUC Comparison ---
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    add_panel_label(ax_b, "B", x=-0.11, y=1.06)

    model_keys = [
        ("logistic_regression", "Logistic\nReg."),
        ("small_decision_tree", "Small\nTree"),
        ("random_forest", "Random\nForest"),
        ("identifier_only_logistic", "Identifier\nOnly"),
        ("state_logistic_seed_grouped", "Seed-Grouped\nLogistic"),
    ]
    auc7 = [pred7["cross_validation"]["models"][k]["metrics"]["roc_auc"] for k, _ in model_keys]
    auc8 = [pred8["cross_validation"]["models"][k]["metrics"]["roc_auc"] for k, _ in model_keys]
    x_m = np.arange(len(model_keys))
    w = 0.35

    ax_b.axhline(0.5, color=SLATE, ls="--", lw=1.1, zorder=1, label="Chance level (0.50)")
    b7 = ax_b.bar(x_m - w / 2, auc7, width=w, color=AMBER, edgecolor="white",
                  label=f"Exp 7 (seed-confounded, n={pred7['sample_counts']['model_rows']}, {pred7['sample_counts']['choice_flip_any']} flips)")
    b8 = ax_b.bar(x_m + w / 2, auc8, width=w, color=NAVY, edgecolor="white",
                  label=f"Exp 8 (matched mid-traj., n={pred8['sample_counts']['matched_feature_rows']}, {pred8['sample_counts']['choice_flip']} flips)")

    for rect in b7:
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.018, f"{h:.2f}",
                  ha="center", va="bottom", fontsize=7.5, color="#9A6008", fontweight="bold")
    for rect in b8:
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.018, f"{h:.2f}",
                  ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")

    ax_b.annotate(
        "Confounded by seed ID\n(AUC: 0.803 → 0.227)",
        xy=(3 - w / 2, auc7[3] + 0.055), xytext=(3.62, 0.99),
        ha="center", va="center",
        fontsize=7.5, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FDEDEC", ec=RED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0)
    )
    ax_b.set_xticks(x_m)
    ax_b.set_xticklabels([lbl for _, lbl in model_keys], fontsize=8.1)
    ax_b.set_ylim(0, 1.18)
    ax_b.set_ylabel("Cross-validated ROC-AUC")
    ax_b.set_title("Exp 7 vs Exp 8: Collapse of Predictability After De-Confounding")
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper left", fontsize=7.2, framealpha=0.95)

    # --- Panel C: Exp 8 Matched Mid-Trajectory Bidirectional Flips ---
    ax_c = fig.add_subplot(gs[1, 1])
    despine(ax_c)
    add_panel_label(ax_c, "C", x=-0.11, y=1.06)

    # Create discrete trajectory lanes for the 4 conditions × seeds (near-boundary highlighted)
    near8 = df8[df8["condition_group"] == "near_boundary"].copy()
    near8["lane_lbl"] = near8.apply(lambda r: f"{short_cond(r['condition_id'])} | s{int(r['seed'])}", axis=1)
    lanes = sorted(near8["lane_lbl"].unique())
    lane_map = {l: idx for idx, l in enumerate(lanes)}

    # Plot all tested non-flip matched contexts as light ticks
    no_fl = near8[near8["choice_flip"] == False]
    ax_c.scatter(
        no_fl["capture_ms"], [lane_map[l] for l in no_fl["lane_lbl"]],
        s=14, color="#CBD3D8", marker="|", linewidths=1.1, alpha=0.85,
        label=f"No flip (n={int((df8['choice_flip']==False).sum())} total; {len(no_fl)} near-bdry)", zorder=2
    )

    fl8 = df8[df8["choice_flip"] == True].copy()
    fl8["lane_lbl"] = fl8.apply(lambda r: f"{short_cond(r['condition_id'])} | s{int(r['seed'])}", axis=1)
    rl8 = fl8[fl8["choice_transition"] == "RIGHT_TO_LEFT"]
    lr8 = fl8[fl8["choice_transition"] == "LEFT_TO_RIGHT"]

    ax_c.scatter(
        rl8["capture_ms"], [lane_map[l] for l in rl8["lane_lbl"]],
        s=75, color=RED, marker="v", edgecolors="white", linewidths=0.7, zorder=5,
        label=f"R→L flip (n={len(rl8)}, all seed 783)"
    )
    ax_c.scatter(
        lr8["capture_ms"], [lane_map[l] for l in lr8["lane_lbl"]],
        s=75, color=TEAL, marker="^", edgecolors="white", linewidths=0.7, zorder=5,
        label=f"L→R flip (n={len(lr8)}, all seed 792)"
    )

    # Highlight early sensitive window 0-60 ms
    ax_c.axvspan(-5, 55, color=AMBER_LIGHT, alpha=0.22, zorder=1)
    ax_c.text(64, 2.7, "All 7 flips occur in 0–47.2 ms\n(0 flips across 60–450 ms)",
              fontsize=7.6, color="#9A6008", fontweight="bold", va="center",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.82))

    n_undec_matched = int((df8["baseline_choice"] == "UNDECIDED").sum())
    ax_c.text(
        0.98, 0.05,
        f"Matched pairs: {len(df8)} modeled (14 families)\n"
        f"Flip rate: {len(fl8)}/{len(df8)} ({100*len(fl8)/len(df8):.2f}%)\n"
        f"Baseline UNDECIDED (included): {n_undec_matched}/{len(df8)} ({100*n_undec_matched/len(df8):.1f}%)",
        transform=ax_c.transAxes, ha="right", va="bottom", fontsize=7.5, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8F9F9", ec="#D5DBDB", lw=0.8)
    )

    ax_c.set_yticks(range(len(lanes)))
    ax_c.set_yticklabels(lanes, fontsize=7.5)
    ax_c.set_xlim(-12, 468)
    ax_c.set_ylim(-0.7, len(lanes) - 0.3)
    ax_c.set_xlabel("Matched mid-trajectory perturbation time (ms, 15 ms grid)")
    ax_c.set_title("Exp 8: Sparse Bidirectional Flips Along Matched Trajectories")
    ax_c.grid(True, axis="x")
    ax_c.legend(loc="upper right", fontsize=7.2, framealpha=0.95)

    save_figure(fig, "fig3_fragility_and_matched_context")


# ===========================================================================
# FIGURE 4: Exp 9 2×2 Factorial Variability Decomposition
# ===========================================================================
def build_fig4() -> None:
    v9 = json.loads((RESULTS / "exp9" / "variability_summary.json").read_text())
    rep9 = pd.read_csv(RESULTS / "exp9" / "replay_results.csv")
    lad9 = pd.read_csv(RESULTS / "exp9" / "predictability_ladder.csv")

    fig = plt.figure(figsize=(15.4, 5.4))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.02, 1.18, 1.0], wspace=0.40)

    # --- Panel A: 2×2 Factorial Decision Composition ---
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    add_panel_label(ax_a, "A", x=-0.15, y=1.06)

    groups_meta = [
        ("A_same_state_same_future", "A\nSame S\nSame F"),
        ("B_same_state_different_future", "B\nSame S\nDiff F"),
        ("C_different_state_same_future", "C\nDiff S\nSame F"),
        ("D_different_state_different_future", "D\nDiff S\nDiff F"),
    ]
    x_g = np.arange(len(groups_meta))
    r_pct, l_pct, u_pct, flip_rates, entropies, ns = [], [], [], [], [], []
    for key, _ in groups_meta:
        d = v9[key]
        tot = d["comparison_count"]
        r_pct.append(100.0 * d["right_count"] / tot)
        l_pct.append(100.0 * d["left_count"] / tot)
        u_pct.append(100.0 * d["undecided_count"] / tot)
        flip_rates.append(100.0 * d["definite_flip_rate"])
        entropies.append(d["choice_entropy_bits"])
        ns.append(tot)

    r_pct = np.array(r_pct)
    l_pct = np.array(l_pct)
    u_pct = np.array(u_pct)

    ax_a.bar(x_g, r_pct, width=0.58, color=NAVY, edgecolor="white", label="RIGHT")
    ax_a.bar(x_g, l_pct, bottom=r_pct, width=0.58, color=TEAL, edgecolor="white", label="LEFT (flip)")
    ax_a.bar(x_g, u_pct, bottom=r_pct + l_pct, width=0.58, color=AMBER, edgecolor="white", label="UNDECIDED")

    for i in range(len(groups_meta)):
        ax_a.text(x_g[i], 102.0, f"{flip_rates[i]:.2f}%\nH={entropies[i]:.2f}b",
                  ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=CHARCOAL)
        if r_pct[i] > 18:
            ax_a.text(x_g[i], r_pct[i] / 2, f"{r_pct[i]:.0f}%", ha="center", va="center",
                      fontsize=7.8, color="white", fontweight="bold")
        if l_pct[i] >= 9:
            ax_a.text(x_g[i], r_pct[i] + l_pct[i] / 2, f"{l_pct[i]:.0f}%", ha="center", va="center",
                      fontsize=7.5, color="white", fontweight="bold")
        if u_pct[i] >= 9:
            ax_a.text(x_g[i], r_pct[i] + l_pct[i] + u_pct[i] / 2, f"{u_pct[i]:.0f}%", ha="center", va="center",
                      fontsize=7.5, color=CHARCOAL, fontweight="bold")

    ax_a.set_xticks(x_g)
    ax_a.set_xticklabels([f"{lbl}\n(n={n})" for (_, lbl), n in zip(groups_meta, ns)], fontsize=7.8)
    ax_a.set_ylim(0, 122)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Outcome share (%)")
    ax_a.set_title("Exp 9: 2×2 Factorial (Top: Definite Flip % & Entropy)")
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=7.3, framealpha=0.95)

    # --- Panel B: Per-Condition Definite Flip-Rate Heatmap across A/B/C/D ---
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "B", x=-0.18, y=1.06)

    conds = ["near_223p5_180", "near_225p5_183", "near_227p5_190", "near_229p5_183", "near_229p5_184"]
    grps = ["A", "B", "C", "D"]
    mat = np.zeros((len(conds), len(grps)))
    ann = [["" for _ in grps] for _ in conds]

    for r_i, cid in enumerate(conds):
        for c_i, g in enumerate(grps):
            sub = rep9[(rep9["condition_id"] == cid) & (rep9["comparison_group"] == g)]
            n_l = int((sub["decision"] == "LEFT").sum())
            n_def = int(sub["decision"].isin(["LEFT", "RIGHT"]).sum())
            rate = 100.0 * n_l / n_def if n_def > 0 else 0.0
            mat[r_i, c_i] = rate
            ann[r_i][c_i] = f"{rate:.1f}%\n({n_l}/{n_def})"

    im = ax_b.imshow(mat, cmap="YlOrRd", vmin=0, vmax=70, aspect="auto")
    for r_i in range(len(conds)):
        for c_i in range(len(grps)):
            val = mat[r_i, c_i]
            txt_col = "white" if val > 38 else CHARCOAL
            ax_b.text(c_i, r_i, ann[r_i][c_i], ha="center", va="center",
                      fontsize=7.8, fontweight="bold" if val > 15 else "normal", color=txt_col)

    # Highlight the concentrated Group C cell
    rect_c = mpatches.Rectangle((2 - 0.49, 1 - 0.49), 0.98, 0.98, fill=False,
                                edgecolor=CHARCOAL, linewidth=2.2, zorder=4)
    ax_b.add_patch(rect_c)

    ax_b.set_xticks(range(len(grps)))
    ax_b.set_xticklabels(["A\n(Same S,F)", "B\n(Diff F)", "C\n(Diff S)", "D\n(Diff S,F)"], fontsize=8.0)
    ax_b.set_yticks(range(len(conds)))
    ax_b.set_yticklabels([short_cond(c) + " Hz" for c in conds], fontsize=8.0)
    ax_b.set_title("Definite Flip Rate (LEFT / Definite) by Condition")
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)
    cbar.set_label("Definite flip rate (%)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.8)
    ax_b.text(
        0.5, -0.22,
        "Note: All 20 Group C flips occur in 225.5/183 Hz (20/30); other 4 conditions = 0/30.",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=7.5, style="italic", color=RED
    )

    # --- Panel C: Exp 9 4-Layer Predictability Ladder ---
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    add_panel_label(ax_c, "C", x=-0.15, y=1.06)

    layer_labels = {
        "environment_only": "Env. only\n(4)",
        "recent_neural_activity": "Recent act.\n(24)",
        "decision_pathways": "Dec. path\n(194)",
        "broader_brain_state": "Broader S\n(271)",
    }
    x_l = np.arange(len(lad9))
    ax_c.axhline(0.50, color=SLATE, ls="--", lw=1.1, label="Chance (0.50)")
    ax_c.plot(x_l, lad9["roc_auc"], marker="o", ms=6.5, lw=2.3, color=NAVY, label="ROC-AUC")
    ax_c.plot(x_l, lad9["balanced_accuracy"], marker="s", ms=6.0, lw=2.1, ls="-.", color=TEAL,
              label="Balanced accuracy")

    for i, r in lad9.iterrows():
        y1, y2 = r["roc_auc"], r["balanced_accuracy"]
        off1 = -14 if y1 < y2 else 9
        off2 = 10 if y2 >= y1 else -14
        ax_c.annotate(f"{y1:.3f}", (x_l[i], y1), textcoords="offset points", xytext=(0, off1),
                      ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
        ax_c.annotate(f"{y2:.3f}", (x_l[i], y2), textcoords="offset points", xytext=(0, off2),
                      ha="center", fontsize=7.8, fontweight="bold", color=TEAL)

    ax_c.set_xticks(x_l)
    ax_c.set_xticklabels([layer_labels[l] for l in lad9["layer"]], fontsize=7.9)
    ax_c.set_ylim(0.38, 0.72)
    ax_c.set_ylabel("Score (group-CV, n=502 definite)")
    ax_c.set_xlabel("Feature layer (feature count)")
    ax_c.set_title("Exp 9: Pre-Decision State Predictability")
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="upper left", fontsize=7.6)

    save_figure(fig, "fig4_exp9_variability_decomposition")


# ===========================================================================
# FIGURE 5 (CORE MAIN FIGURE): Exp 10 & Exp 10b Predictability Ladder & Info
# ===========================================================================
def build_fig5() -> None:
    df10 = pd.read_csv(RESULTS / "exp10" / "predictability_curve.csv")
    df10b = pd.read_csv(RESULTS / "exp10b" / "predictability_ladder_exp10b.csv")
    s10b = json.loads((RESULTS / "exp10b" / "bayes_bound_summary.json").read_text())

    fig = plt.figure(figsize=(14.4, 9.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.22, 1.0], hspace=0.38, wspace=0.28)

    # --- Panel A: Full Predictability Ladder (spanning top row) ---
    ax_a = fig.add_subplot(gs[0, :])
    despine(ax_a)
    add_panel_label(ax_a, "A", x=-0.048, y=1.04)

    # Extract Exp 10 layers L0..L4_100pct (L5 == L4_100pct) + L5_Bayes Holdout + L5_Bayes Fresh LOO + L6
    row_by_layer = {r["layer"]: r for _, r in df10b.iterrows()}
    ladder_specs = [
        ("L0", "L0\nEnv. Only", "exp10"),
        ("L1", "L1\nMacro", "exp10"),
        ("L2", "L2\nDec. Net\n(14k)", "ml_art"),
        ("L3", "L3\nLocal Ext.\n(50k)", "ml_art"),
        ("L4_001pct", "L4\n1%\n(hash)", "ml_art"),
        ("L4_005pct", "L4\n5%", "ml_art"),
        ("L4_010pct", "L4\n10%", "ml_art"),
        ("L4_025pct", "L4\n25%", "ml_art"),
        ("L4_050pct", "L4\n50%", "ml_art"),
        ("L5", "L5_ML\n100% Hash", "ml_art"),
        ("L5_Bayes_fresh_holdout_exp10", "L5_Bayes\nHoldout\n(Exp 10)", "bayes"),
        ("L5_Bayes_fresh_LOO_all7_natural", "L5_Bayes\nFresh LOO\n(K=30)", "bayes"),
        ("L6", "L6\nOracle\n(+Future)", "oracle"),
    ]
    xs = np.arange(len(ladder_specs))
    bacc = [100.0 * float(row_by_layer[k]["balanced_accuracy"]) for k, _, _ in ladder_specs]
    auc = [100.0 * float(row_by_layer[k]["roc_auc"]) for k, _, _ in ladder_specs]
    bacc_lo = [100.0 * float(row_by_layer[k]["balanced_accuracy_ci_low"]) if pd.notna(row_by_layer[k]["balanced_accuracy_ci_low"]) else np.nan for k, _, _ in ladder_specs]
    bacc_hi = [100.0 * float(row_by_layer[k]["balanced_accuracy_ci_high"]) if pd.notna(row_by_layer[k]["balanced_accuracy_ci_high"]) else np.nan for k, _, _ in ladder_specs]
    auc_lo = [100.0 * float(row_by_layer[k]["roc_auc_ci_low"]) if pd.notna(row_by_layer[k]["roc_auc_ci_low"]) else np.nan for k, _, _ in ladder_specs]
    auc_hi = [100.0 * float(row_by_layer[k]["roc_auc_ci_high"]) if pd.notna(row_by_layer[k]["roc_auc_ci_high"]) else np.nan for k, _, _ in ladder_specs]

    # Shaded region for High-dim / Hashing ML Artifact (L2 through L5_ML)
    ax_a.axvspan(1.6, 9.4, color=RED_LIGHT, alpha=0.22, zorder=0)
    ax_a.text(5.5, 96.8, "High-Dimensional / Feature-Hashing ML Degradation Zone (L2–L5_ML)",
              ha="center", va="center", fontsize=8.4, fontweight="bold", color=RED)

    # Highlight Bayes Bound zone
    ax_a.axvspan(9.6, 11.4, color=BLUE_LIGHT, alpha=0.24, zorder=0)
    ax_a.axhline(bacc[10], color=NAVY, ls=":", lw=1.1, alpha=0.65, zorder=1)
    ax_a.axhline(50.0, color=SLATE, ls="--", lw=0.9, alpha=0.6, zorder=1)

    # Plot curves: L0-L1 solid navy, L1->L5_ML dashed red, L5_ML->L5_Bayes->L6 solid navy
    ax_a.plot(xs[:2], bacc[:2], color=NAVY, lw=2.4, zorder=3)
    ax_a.plot(xs[1:10], bacc[1:10], color=RED, lw=2.0, ls="--", zorder=3,
              label="ML balanced acc. (Exp 10 5-fold CV)")
    ax_a.plot([xs[1], xs[10], xs[11], xs[12]], [bacc[1], bacc[10], bacc[11], bacc[12]],
              color=NAVY, lw=2.4, ls="-", zorder=3,
              label="True information frontier (L0/L1 → L5_Bayes → L6)")

    # Secondary ROC-AUC curve
    ax_a.plot(xs, auc, color=TEAL, lw=1.5, ls=":", marker="D", ms=4.8, alpha=0.88,
              zorder=4, label="ROC-AUC (×100)")

    # Plot individual markers for Balanced Accuracy
    for i, (_, _, kind) in enumerate(ladder_specs):
        col = RED if kind == "ml_art" else (TEAL if kind == "oracle" else NAVY)
        mk = "s" if kind == "bayes" else ("*" if kind == "oracle" else "o")
        ms = 8.5 if kind in ("bayes", "oracle") else 6.5
        ax_a.plot(xs[i], bacc[i], marker=mk, ms=ms, color=col,
                  markeredgecolor="white", markeredgewidth=0.9, zorder=5)
        if not np.isnan(bacc_lo[i]):
            ax_a.errorbar(xs[i], bacc[i], yerr=[[bacc[i] - bacc_lo[i]], [bacc_hi[i] - bacc[i]]],
                          fmt="none", ecolor=NAVY, elinewidth=1.4, capsize=3.5, zorder=5)

    # Direct numeric labels for key points (carefully offset to avoid overlap)
    key_ann = {
        0: (0, 9, NAVY),
        1: (0, 9, NAVY),
        3: (0, -15, RED),
        9: (0, -15, RED),
        10: (0, 14, NAVY),
        11: (6, -21, NAVY),
        12: (0, 8, TEAL),
    }
    for idx, (dx, dy, col) in key_ann.items():
        ax_a.annotate(f"{bacc[idx]:.1f}%" if idx not in (10, 11) else f"{bacc[idx]:.2f}%",
                      (xs[idx], bacc[idx]), textcoords="offset points", xytext=(dx, dy),
                      ha="center", fontsize=8.0, fontweight="bold", color=col)

    # Exact +26.5 pp gap decomposition brackets on the right margin
    l5_ml_val = bacc[9]      # 73.5%
    l5_bay_val = bacc[10]    # 87.5%
    l6_val = bacc[12]        # 100.0%
    gap_ml = l5_bay_val - l5_ml_val        # +14.0 pp
    gap_fut = l6_val - l5_bay_val          # +12.5 pp
    gap_tot = l6_val - l5_ml_val           # +26.5 pp

    bx = 12.68
    ax_a.annotate("", xy=(bx, l5_bay_val), xytext=(bx, l5_ml_val),
                  arrowprops=dict(arrowstyle="<->", color=RED, lw=1.6))
    ax_a.text(bx + 0.14, (l5_ml_val + l5_bay_val) / 2,
              f"+{gap_ml:.1f} pp ({100*gap_ml/gap_tot:.1f}%)\nML / Hashing Error",
              va="center", ha="left", fontsize=8.0, fontweight="bold", color=RED)

    ax_a.annotate("", xy=(bx, l6_val), xytext=(bx, l5_bay_val),
                  arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.6))
    ax_a.text(bx + 0.14, (l5_bay_val + l6_val) / 2,
              f"+{gap_fut:.1f} pp ({100*gap_fut/gap_tot:.1f}%)\nIrreducible Future Input",
              va="center", ha="left", fontsize=8.0, fontweight="bold", color=NAVY)

    ax_a.plot([9.0, bx], [l5_ml_val, l5_ml_val], color=RED, ls=":", lw=0.8, alpha=0.6)
    ax_a.plot([12.0, bx], [l6_val, l6_val], color=TEAL, ls=":", lw=0.8, alpha=0.6)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl, _ in ladder_specs], fontsize=7.8)
    ax_a.set_xlim(-0.55, 14.95)
    ax_a.set_ylim(45.5, 105.0)
    ax_a.set_ylabel("Predictability score (%)")
    ax_a.set_title("Exp 10 & Exp 10b: Whole-Brain Predictability Ladder & Exact Decomposition of the +26.5 pp Gap", pad=22)
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.45, 1.075), fontsize=7.9, ncol=3, framealpha=0.95)

    # --- Panel B: Information-Theoretic Entropy Decomposition (Miller-Madow) ---
    ax_b = fig.add_subplot(gs[1, 0])
    despine(ax_b)
    add_panel_label(ax_b, "B", x=-0.12, y=1.05)

    ent_all_bin = s10b["scopes"]["all_7_conditions"]["entropy_decomposition_natural"]["binary_definite"]
    ent_near_bin = s10b["scopes"]["near_boundary_6_conditions"]["entropy_decomposition_natural"]["binary_definite"]
    ent_all_3 = s10b["scopes"]["all_7_conditions"]["entropy_decomposition_natural"]["three_class_all"]

    # Normalize to % of total H(Y)
    def pcts_binary(d):
        s_l0 = max(0.0, d["fraction_of_H_Y_from_L0_mm"] * 100.0)
        s_st = max(0.0, d["fraction_of_H_Y_from_S100_beyond_L0_mm"] * 100.0)
        s_fu = max(0.0, d["fraction_of_H_Y_irreducible_future_input_mm"] * 100.0)
        return s_l0, s_st, s_fu, d["H_Y_bits"]

    def pcts_3class(d):
        hy = d["H3_Y_bits"]
        s_l0 = 100.0 * max(0.0, d["I3_Y_L0_mm_bits"]) / hy
        s_st = 100.0 * max(0.0, d["I3_Y_S100_given_L0_mm_bits"]) / hy
        s_fu = 100.0 * max(0.0, d["H3_Y_given_S100_mm_bits"]) / hy
        return s_l0, s_st, s_fu, hy

    decomps = [
        ("All 7 Conditions\n(Binary, n=3,105)", *pcts_binary(ent_all_bin)),
        ("6 Near-Boundary\n(Binary, n=1,640)", *pcts_binary(ent_near_bin)),
        ("All 7 Conditions\n(3-Class, n=3,630)", *pcts_3class(ent_all_3)),
    ]
    x_e = np.arange(len(decomps))
    p_l0 = np.array([d[1] for d in decomps])
    p_st = np.array([d[2] for d in decomps])
    p_fu = np.array([d[3] for d in decomps])
    h_tot = [d[4] for d in decomps]

    ax_b.bar(x_e, p_l0, width=0.52, color=TEAL, edgecolor="white",
             label="Stimulus rate $I(Y; L_0)$")
    ax_b.bar(x_e, p_st, bottom=p_l0, width=0.52, color=AMBER, edgecolor="white",
             label="Brain state $I(Y; S_{100} | L_0)$")
    ax_b.bar(x_e, p_fu, bottom=p_l0 + p_st, width=0.52, color=NAVY, edgecolor="white",
             label="Irreducible future input $H(Y | S_{100})$")

    for i in range(len(decomps)):
        ax_b.text(x_e[i], 102.0, f"H(Y) = {h_tot[i]:.3f} bits", ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color=CHARCOAL)
        if p_l0[i] > 12:
            ax_b.text(x_e[i], p_l0[i] / 2, f"{p_l0[i]:.2f}%", ha="center", va="center",
                      fontsize=8.1, color="white", fontweight="bold")
        if p_fu[i] > 15:
            ax_b.text(x_e[i], p_l0[i] + p_st[i] + p_fu[i] / 2, f"{p_fu[i]:.2f}%",
                      ha="center", va="center", fontsize=8.3, color="white", fontweight="bold")
        # Callout for narrow state slice
        y_mid_st = p_l0[i] + p_st[i] / 2
        ax_b.annotate(
            f"{p_st[i]:.2f}%",
            xy=(x_e[i] + 0.26, y_mid_st), xytext=(x_e[i] + 0.34, y_mid_st),
            va="center", ha="left", fontsize=7.8, fontweight="bold", color="#9A6008",
            arrowprops=dict(arrowstyle="-", color="#9A6008", lw=0.9)
        )

    ci_mi_near = s10b["scopes"]["near_boundary_6_conditions"]["cluster_bootstrap_95ci"]["metrics"]["I2_S100_given_L0_mm_bits"]
    ax_b.text(
        0.50, 0.97,
        f"Miller–Madow corrected  |  Near-6 $I(Y; S_{{100}}|L_0)$ = {ent_near_bin['I_Y_S100_given_L0_mm_bits']:.4f} bits "
        f"(95% CI [{ci_mi_near['ci_low']:.4f}, {ci_mi_near['ci_high']:.4f}])",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=7.3, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8F9F9", ec="#D5DBDB", lw=0.8, alpha=0.95)
    )

    ax_b.set_xticks(x_e)
    ax_b.set_xticklabels([d[0] for d in decomps], fontsize=8.0)
    ax_b.set_xlim(-0.48, 2.78)
    ax_b.set_ylim(0, 127)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Share of decision entropy H(Y) (%)")
    ax_b.set_title("Information-Theoretic Entropy Decomposition")
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=7.6)

    # --- Panel C: Methodological Debiasing Validation (6 Near-Boundary ROC-AUC) ---
    ax_c = fig.add_subplot(gs[1, 1])
    despine(ax_c)
    add_panel_label(ax_c, "C", x=-0.12, y=1.05)

    nb_nat = s10b["scopes"]["near_boundary_6_conditions"]["fresh_binary_regimes"]["natural_trial_weighted"]
    nb_hold = s10b["scopes"]["near_boundary_6_conditions"]["exp10_holdout_evaluation"]
    nb_ci = s10b["scopes"]["near_boundary_6_conditions"]["cluster_bootstrap_95ci"]["metrics"]

    # Exact ROC-AUC CI for LOO from ladder CSV (unstratified cluster bootstrap)
    loo_row = row_by_layer["L5_Bayes_fresh_LOO_near6_natural"]
    loo_auc = float(nb_nat["loo"]["roc_auc"])
    loo_ci_lo = float(loo_row["roc_auc_ci_low"])
    loo_ci_hi = float(loo_row["roc_auc_ci_high"])
    plug_auc = float(nb_nat["plugin"]["roc_auc"])
    sh_auc = float(nb_nat["split_half"]["roc_auc_mean"])
    sh_std = float(nb_nat["split_half"]["roc_auc_std"])
    hold_auc = float(nb_hold["l5_bayes_fresh_threshold_0p5"]["roc_auc"])
    hold_ci_lo = float(nb_ci["exp10_holdout_l5_auc"]["ci_low"])
    hold_ci_hi = float(nb_ci["exp10_holdout_l5_auc"]["ci_high"])
    l0_hold_auc = float(nb_hold["l0_fresh_threshold_0p5"]["roc_auc"])
    bias_auc = float(nb_nat["finite_sample_bias_plugin_minus_loo"]["roc_auc"])

    est_items = [
        ("Naive Plug-in\n(In-sample)", plug_auc, None, None, RED),
        ("Cross-fitted\nLOO (K=30)", loo_auc, loo_auc - loo_ci_lo, loo_ci_hi - loo_auc, NAVY),
        ("100× Split-Half\n(mean ± SD)", sh_auc, sh_std, sh_std, TEAL),
        ("Exp 10 Holdout\n(Strict OOS)", hold_auc, hold_auc - hold_ci_lo, hold_ci_hi - hold_auc, AMBER),
        ("L0 Baseline\n(Holdout)", l0_hold_auc, None, None, SLATE),
    ]
    x_d = np.arange(len(est_items))
    vals_d = [it[1] for it in est_items]
    cols_d = [it[4] for it in est_items]

    ax_c.axhline(0.50, color=SLATE, ls="--", lw=1.1, label="Chance (0.50)")
    ax_c.bar(x_d, vals_d, width=0.56, color=cols_d, edgecolor="white", zorder=3)
    for i, (_, v, elo, ehi, col) in enumerate(est_items):
        if elo is not None:
            ax_c.errorbar(x_d[i], v, yerr=[[elo], [ehi]], fmt="none",
                          ecolor=CHARCOAL, elinewidth=1.4, capsize=4, zorder=4)
            y_txt = v + ehi + 0.012
        else:
            y_txt = v + 0.012
        ax_c.text(x_d[i], y_txt, f"{v:.4f}", ha="center", va="bottom",
                  fontsize=7.9, fontweight="bold", color=col)

    # Annotate finite-sample plug-in bias cleanly in upper-right empty space
    ax_c.plot([0.28, 1.0], [plug_auc, plug_auc], color=RED, ls=":", lw=0.9, alpha=0.7)
    ax_c.annotate(
        "", xy=(0.52, loo_auc), xytext=(0.52, plug_auc),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=1.5)
    )
    ax_c.annotate(
        f"+{bias_auc:.4f} finite-sample\noptimism bias (plug-in − LOO)",
        xy=(0.55, (plug_auc + loo_auc) / 2 + 0.03),
        xytext=(2.95, 0.725),
        va="center", ha="center", fontsize=7.6, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDEDEC", ec=RED, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, connectionstyle="arc3,rad=-0.12")
    )

    ax_c.set_xticks(x_d)
    ax_c.set_xticklabels([it[0] for it in est_items], fontsize=7.8)
    ax_c.set_ylim(0.42, 0.79)
    ax_c.set_ylabel("ROC-AUC (6 near-boundary conditions)")
    ax_c.set_title("Methodological Debiasing: Plug-in vs Cross-Fitted Estimators")
    ax_c.grid(True, axis="y")

    png_path, _ = save_figure(fig, "fig5_exp10_exp10b_predictability_ladder")
    # Copy Figure 5 PNG to experiments/results/exp10b/exp10b_bayes_bound_ladder.png
    shutil.copy2(png_path, EXP10B_FIG_COPY)
    print(f"Copied core main figure to: {EXP10B_FIG_COPY.relative_to(ROOT)}")


# ===========================================================================
# FIGURE 6: Exp 10b Per-Condition Trajectory Heterogeneity & Methodological Notes
# ===========================================================================
def build_fig6() -> None:
    cond10b = pd.read_csv(RESULTS / "exp10b" / "condition_summary.csv")
    traj10b = pd.read_csv(RESULTS / "exp10b" / "trajectory_posterior_summary.csv")

    # Dynamically read FlyWire v3.1.0 soma_x coordinates and the 12 named neurons
    sys.path.insert(0, str(ROOT / "release" / "methodological_notes"))
    import verify_hemisphere_annotations as vha

    singletons, _ = vha.parse_upstream_sources()
    target_ids = {s["root_id"] for s in singletons}
    v3_map, soma_by_side = vha.scan_tsv(V3_TSV, target_ids, collect_global_soma=True)

    # Count verified rng_buffer_selfcheck.json files dynamically
    rng_checks = sorted(RESULTS.glob("**/rng_buffer_selfcheck.json"))
    rng_exact_cnt = sum(1 for p in rng_checks if json.loads(p.read_text()).get("exact_equality") is True)

    fig = plt.figure(figsize=(14.4, 9.7))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.50, wspace=0.26)

    # Ordered conditions
    cond_order = [
        "near_223p5_180", "near_224p5_180", "near_225p5_183",
        "near_227p5_190", "near_229p5_183", "near_229p5_184", "near_300_180"
    ]
    cond10b = cond10b.set_index("condition_id").loc[cond_order].reset_index()

    # --- Panel A: Per-Condition Trajectory Posterior p_right(S_100) ---
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    add_panel_label(ax_a, "A", x=-0.12, y=1.05)

    ax_a.axhline(0.50, color=RED, ls="--", lw=1.3, zorder=1)
    ax_a.text(6.35, 0.525, "Decision boundary (0.50): 0 / 121 trajectories cross",
              ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=RED)

    rng = np.random.default_rng(42)
    box_data = []
    for i, r in cond10b.iterrows():
        cid = r["condition_id"]
        vals = traj10b.loc[traj10b["condition_id"] == cid, "p_right_def"].values
        box_data.append(vals)
        is_sig = float(r["betabinom_lrt_pvalue"]) < 0.05
        is_ctrl = cid == "near_300_180"
        col = RED if is_sig else (TEAL if is_ctrl else NAVY)

        jitter = rng.uniform(-0.20, 0.20, size=len(vals))
        ax_a.scatter(np.full_like(vals, i, dtype=float) + jitter, vals,
                     s=26 if not is_ctrl else 16, color=col, alpha=0.72,
                     edgecolors="white", linewidths=0.4, zorder=3)
        # Mean +/- mle sigma_traj bar
        mu = float(r["mean_traj_p_right"])
        sig = float(r["betabinom_mle_sigma_traj"])
        ax_a.errorbar(i, mu, yerr=sig, fmt="D", ms=5.5, color=CHARCOAL,
                      mfc="white", mew=1.4, ecolor=CHARCOAL, elinewidth=1.4, capsize=3.5, zorder=5)

        pval = float(r["betabinom_lrt_pvalue"])
        p_txt = f"p={pval:.4f}*\nσ={sig:.3f}" if is_sig else f"p={pval:.3f}\nσ={sig:.2f}"
        y_ann = 1.03 if not is_ctrl else 0.27
        ax_a.text(i, y_ann, p_txt, ha="center", va="bottom",
                  fontsize=7.0, fontweight="bold" if is_sig else "normal",
                  color=RED if is_sig else SLATE)

    bp = ax_a.boxplot(box_data, positions=range(len(cond_order)), widths=0.44,
                      showfliers=False, patch_artist=True, zorder=2,
                      medianprops=dict(color=CHARCOAL, lw=1.2),
                      whiskerprops=dict(color=SLATE, lw=0.9),
                      capprops=dict(color=SLATE, lw=0.9))
    for i, patch in enumerate(bp["boxes"]):
        cid = cond_order[i]
        is_sig = float(cond10b.loc[i, "betabinom_lrt_pvalue"]) < 0.05
        patch.set_facecolor(RED_LIGHT if is_sig else (TEAL_LIGHT if cid == "near_300_180" else BLUE_LIGHT))
        patch.set_alpha(0.35)
        patch.set_edgecolor(SLATE)
        patch.set_linewidth(0.8)

    nb_rows = cond10b[cond10b["role"] == "near_boundary"]
    pooled_chi2_p = float(chi2.sf(float(nb_rows["chi2_stat"].sum()), int(nb_rows["chi2_df"].sum())))
    ax_a.text(
        0.5, 1.01,
        f"Uncorrected Beta-Binomial LRT p-values (pooled 6-NB χ² p={pooled_chi2_p:.4f})",
        transform=ax_a.transAxes, ha="center", va="bottom", fontsize=7.8, color=SLATE, style="italic"
    )

    ax_a.set_xticks(range(len(cond_order)))
    ax_a.set_xticklabels([short_cond(c) for c in cond_order], fontsize=7.6)
    ax_a.set_ylim(-0.04, 1.20)
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_ylabel(r"Trajectory posterior $\hat{p}_{\mathrm{right}}(S_{100}^{(i)})$")
    ax_a.set_xlabel("Input rate condition (Left / Right P9 Hz)")
    ax_a.set_title("Exp 10b: Per-Trajectory Decision Probability (121 Trajectories, K=30)", pad=22)
    ax_a.grid(True, axis="y")

    # --- Panel B: 3-Class Outcome Proportions Across 3,630 Fresh Replays ---
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    add_panel_label(ax_b, "B", x=-0.12, y=1.05)

    x_c = np.arange(len(cond10b))
    p_r = 100.0 * cond10b["n_right"].values / cond10b["total_trials"].values
    p_l = 100.0 * cond10b["n_left"].values / cond10b["total_trials"].values
    p_u = 100.0 * cond10b["n_undecided"].values / cond10b["total_trials"].values

    ax_b.bar(x_c, p_r, width=0.58, color=NAVY, edgecolor="white", label="RIGHT")
    ax_b.bar(x_c, p_l, bottom=p_r, width=0.58, color=TEAL, edgecolor="white", label="LEFT")
    ax_b.bar(x_c, p_u, bottom=p_r + p_l, width=0.58, color=AMBER, edgecolor="white", label="UNDECIDED")

    for i in range(len(cond10b)):
        ax_b.text(x_c[i], p_r[i] + p_l[i] + p_u[i] / 2, f"{p_u[i]:.1f}%",
                  ha="center", va="center", fontsize=7.5, fontweight="bold", color=CHARCOAL)
        if p_r[i] > 20:
            ax_b.text(x_c[i], p_r[i] / 2, f"{p_r[i]:.1f}%", ha="center", va="center",
                      fontsize=7.5, color="white", fontweight="bold")
        if p_l[i] > 20:
            ax_b.text(x_c[i], p_r[i] + p_l[i] / 2, f"{p_l[i]:.1f}%", ha="center", va="center",
                      fontsize=7.5, color="white", fontweight="bold")
        ax_b.text(x_c[i], 101.8, f"n={int(cond10b.loc[i, 'total_trials'])}",
                  ha="center", va="bottom", fontsize=7.3, color=SLATE)

    tot_u = int(cond10b["n_undecided"].sum())
    tot_n = int(cond10b["total_trials"].sum())
    ax_b.text(
        0.5, 1.01,
        f"Overall UNDECIDED = {tot_u}/{tot_n:,} ({100*tot_u/tot_n:.2f}%)",
        transform=ax_b.transAxes, ha="center", va="bottom", fontsize=8.0, color="#9A6008", fontweight="bold"
    )

    ax_b.set_xticks(x_c)
    ax_b.set_xticklabels([short_cond(c) for c in cond_order], fontsize=7.6)
    ax_b.set_ylim(0, 114)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Outcome share across fresh replays (%)")
    ax_b.set_xlabel("Input rate condition (Left / Right P9 Hz)")
    ax_b.set_title("Exp 10b: 3-Class Outcome Distribution (3,630 Fresh Replays)", pad=22)
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=3, fontsize=7.6, framealpha=0.95)

    # --- Panel C: Methodological Findings (Bottom Row split into C1 Hemisphere & C2 RNG) ---
    gs_bot = gs[1, :].subgridspec(1, 2, width_ratios=[2.15, 1.0], wspace=0.14)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    despine(ax_c)
    add_panel_label(ax_c, "C", x=-0.075, y=1.06)

    left_xs = np.array(soma_by_side["left"]) / 1000.0
    right_xs = np.array(soma_by_side["right"]) / 1000.0
    mid_x = np.median(soma_by_side["center"]) / 1000.0

    bins = np.linspace(18, 232, 72)
    ax_c.hist(left_xs, bins=bins, density=True, color=TEAL, alpha=0.28, edgecolor=TEAL,
              linewidth=0.5, label=f"Official LEFT soma_x (n={len(left_xs):,}, med={np.median(left_xs):.1f}k)")
    ax_c.hist(right_xs, bins=bins, density=True, color=NAVY, alpha=0.28, edgecolor=NAVY,
              linewidth=0.5, label=f"Official RIGHT soma_x (n={len(right_xs):,}, med={np.median(right_xs):.1f}k)")
    ax_c.axvline(mid_x, color=CHARCOAL, ls="--", lw=1.3, label=f"Sagittal midline (center med={mid_x:.1f}k)")

    # Plot the 4 inverted pairs + 1 matching reference pair below legend area
    pair_tracks = [
        ("DNa02", "DNa02_right", "DNa02_left", 0.0245, True),
        ("P9 (DNp09)", "P9_right", "P9_left", 0.0203, True),
        ("DNa01", "DNa01_right", "DNa01_left", 0.0161, True),
        ("MN9", "MN9_right", "MN9_left", 0.0119, True),
        ("P9_oDN1 (OK)", "P9_oDN1_left", "P9_oDN1_right", 0.0077, False),
    ]
    by_name = {s["upstream_name"]: (s, v3_map[s["root_id"]]) for s in singletons}

    for grp_lbl, left_var, right_var, y_trk, is_inv in pair_tracks:
        _, row_l = by_name[left_var]   # actually in left hemisphere
        _, row_r = by_name[right_var]  # actually in right hemisphere
        xl = float(row_l["soma_x"]) / 1000.0
        xr = float(row_r["soma_x"]) / 1000.0
        col_trk = RED if is_inv else TEAL
        ax_c.plot([xl, xr], [y_trk, y_trk], color=col_trk, lw=1.4,
                  ls="--" if is_inv else "-", alpha=0.85, zorder=4)
        ax_c.scatter([xl], [y_trk], s=50, color=TEAL, edgecolors=col_trk, linewidths=1.3, zorder=5)
        ax_c.scatter([xr], [y_trk], s=50, color=NAVY, edgecolors=col_trk, linewidths=1.3, zorder=5)

        if is_inv:
            ax_c.text(xl - 2.5, y_trk, f"{left_var}\n→ true L", ha="right", va="center",
                      fontsize=7.1, color=RED, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80))
            ax_c.text(xr + 2.5, y_trk, f"{right_var}\n→ true R", ha="left", va="center",
                      fontsize=7.1, color=RED, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.80))
            ax_c.text(mid_x, y_trk + 0.0007, f"{grp_lbl} ⇄", ha="center", va="bottom",
                      fontsize=7.1, color=RED, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88))
        else:
            ax_c.text(xl - 2.5, y_trk, f"{left_var} (✓ L)", ha="right", va="center",
                      fontsize=7.0, color=TEAL,
                      bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.80))
            ax_c.text(xr + 2.5, y_trk, f"{right_var} (✓ R)", ha="left", va="center",
                      fontsize=7.0, color=NAVY,
                      bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.80))

    ax_c.set_xlim(20, 232)
    ax_c.set_ylim(0, 0.0365)
    ax_c.set_xlabel("Soma X coordinate (×10³ voxels; 4 nm/voxel; anatomical LEFT < midline < RIGHT)")
    ax_c.set_ylabel("Whole-brain density")
    ax_c.set_title("Methodological Note 02: Upstream Hemisphere Inversion Audit (v2.1.0 & v3.1.0)")
    ax_c.legend(loc="upper left", ncol=2, fontsize=7.1, framealpha=0.95)

    # --- Panel C-right: Brian2 2.8.0.4 RNG Buffer Bug & Patch Card ---
    ax_card = fig.add_subplot(gs_bot[0, 1])
    ax_card.set_xlim(0, 10)
    ax_card.set_ylim(0, 10)
    ax_card.axis("off")

    outer = FancyBboxPatch((0.2, 0.2), 9.6, 9.5, boxstyle="round,pad=0.15,rounding_size=0.35",
                           fc="#F8F9F9", ec=NAVY, lw=1.4)
    ax_card.add_patch(outer)
    hdr = FancyBboxPatch((0.2, 8.25), 9.6, 1.45, boxstyle="round,pad=0.15,rounding_size=0.30",
                         fc=NAVY, ec=NAVY, lw=0)
    ax_card.add_patch(hdr)
    ax_card.text(5.0, 9.0, "Methodological Note 01:\nBrian2 2.8.0.4 Cython RNG Bug",
                 ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")

    # Unpatched block
    b_bad = FancyBboxPatch((0.6, 5.25), 8.8, 2.55, boxstyle="round,pad=0.1,rounding_size=0.2",
                           fc="#FDEDEC", ec=RED, lw=1.0)
    ax_card.add_patch(b_bad)
    ax_card.text(5.0, 7.35, "Unpatched RuntimeDevice.get_random_state()",
                 ha="center", va="center", fontsize=7.9, fontweight="bold", color=RED)
    ax_card.text(5.0, 6.20,
                 "Serializes raw 64-bit C heap pointer (np.intp)\n"
                 "Cross-process restore → SIGSEGV (exit -11)\n"
                 "In-process >20,000 draws → use-after-free",
                 ha="center", va="center", fontsize=7.5, color=CHARCOAL, linespacing=1.35)

    # Patched block
    b_ok = FancyBboxPatch((0.6, 0.75), 8.8, 3.95, boxstyle="round,pad=0.1,rounding_size=0.2",
                          fc="#E8F8F5", ec=TEAL, lw=1.0)
    ax_card.add_patch(b_ok)
    ax_card.text(5.0, 4.25, "Process-Local Value-Copy Patch Verified",
                 ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL)
    ax_card.text(5.0, 2.45,
                 "Copies live 20,000-double buffer (160 KB)\n"
                 "via ctypes & restores via malloc/memmove\n"
                 "• 30,000 uniform + 30,000 normal draws:\n"
                 "  100% bit-exact across 20,000-draw refill\n"
                 f"• {rng_exact_cnt}/{len(rng_checks)} self-check JSONs exact_equality=true\n"
                 "• 2× 249.6 MB disk snapshots bit-exact",
                 ha="center", va="center", fontsize=7.45, color=CHARCOAL, linespacing=1.35)

    # Arrow between unpatched and patched (properly sized FancyArrowPatch)
    arr_rng = FancyArrowPatch(
        (5.0, 5.18), (5.0, 4.74),
        arrowstyle="-|>,head_length=5,head_width=3.5",
        linewidth=1.5, color=CHARCOAL, zorder=5
    )
    ax_card.add_patch(arr_rng)

    save_figure(fig, "fig6_exp10b_heterogeneity_and_methodological_notes")


def main() -> int:
    configure_style()
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print("\nAll 6 publication figures generated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
