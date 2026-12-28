"""Generate publication-quality figures for the QuantumHomoNet paper.

Produces both PNG (300 dpi) and vector PDF outputs in ``../paper/figures/``.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(REPO_ROOT, "paper", "figures")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

# Muted, colorblind-safe academic palette matching our LaTeX style
COLORS = {
    "GL+linear": "#b84747",   # muted crimson
    "SO+linear": "#2a8c73",   # deep teal
    "SO+born":   "#6d9f43",   # olive green
    "U+linear":  "#2d5f8b",   # steel blue
    "U+born":    "#6b5b95",   # muted violet
    "GrokTrans": "#444444",   # charcoal
}

GROUP_TITLES = {
    "z11_add": r"A. $\mathbb{Z}_{11}$ (Abelian, order 11)",
    "d6_comp": r"B. $D_6$ (Non-Abelian, order 12)",
    "s4_comp": r"C. $S_4$ (Non-Abelian, order 24)",
}


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })


def plot_fig1_dimension_sweep(ablation: dict):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35), sharey=True)
    dims = ablation["meta"]["dims"]
    variants = ["GL+linear", "SO+linear", "U+linear", "U+born"]
    markers = {"GL+linear": "s", "SO+linear": "o", "U+linear": "^", "U+born": "D"}

    for ax, g in zip(axes, ["z11_add", "d6_comp", "s4_comp"]):
        rows = ablation["groups"][g]
        for v in variants:
            gtype, readout = v.split("+")
            sub = sorted(
                [r for r in rows if r["group_type"] == gtype and r["readout"] == readout],
                key=lambda r: r["d"],
            )
            xs = [r["d"] for r in sub]
            ys = np.array([r["test_mean"] for r in sub])
            es = np.array([r["test_std"] for r in sub])
            ax.plot(
                xs, ys, marker=markers[v], linewidth=1.8, markersize=4.8,
                color=COLORS[v], label=v, zorder=3,
            )
            ax.fill_between(
                xs, np.maximum(0, ys - es), np.minimum(100, ys + es),
                color=COLORS[v], alpha=0.09, linewidth=0, zorder=2,
            )
        ax.set_title(GROUP_TITLES[g], pad=8)
        ax.set_xlabel(r"Representation dimension $d$")
        ax.set_xticks(dims)
        ax.set_ylim(-3, 106)
        ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)

    axes[0].set_ylabel("Held-out Test Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 1.04), handlelength=2.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig1_dimension_sweep.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig1_dimension_sweep.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig2_overparam_law(ablation: dict):
    fig, ax = plt.subplots(figsize=(6.8, 3.45))
    groups = ["z11_add", "d6_comp", "s4_comp"]
    labels = [r"$\mathbb{Z}_{11}$ (Abelian)", r"$D_6$ (Non-Abelian)", r"$S_4$ (Non-Abelian)"]
    variants = ["GL+linear", "SO+linear", "U+linear"]
    x = np.arange(len(groups))
    width = 0.24

    for idx, v in enumerate(variants):
        gtype, readout = v.split("+")
        means, stds = [], []
        for g in groups:
            r = [
                row for row in ablation["groups"][g]
                if row["d"] == 8 and row["group_type"] == gtype and row["readout"] == readout
            ][0]
            means.append(r["test_mean"])
            stds.append(r["test_std"])
        bars = ax.bar(
            x + (idx - 1) * width, means, width, yerr=stds, capsize=3,
            color=COLORS[v], label=v, alpha=0.92, edgecolor="white",
            linewidth=0.6, error_kw={"linewidth": 0.9, "ecolor": "#222222"}, zorder=3,
        )
        for b, m, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2, m + s + 2.2, f"{m:.1f}%",
                ha="center", va="bottom", fontsize=7.5, color="#222222",
            )

    ax.set_title(r"Over-Parameterization Robustness Law ($d = 8 \gg d_{\min}$, 5 seeds)", pad=8)
    ax.set_ylabel("Held-out Test Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_overparam_law.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig2_overparam_law.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig3_length_gen(length_data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65), sharey=True)
    lengths = [2, 3, 4, 5]

    for ax, g in zip(axes, ["z11_add", "d6_comp", "s4_comp"]):
        rows = length_data["groups"][g]
        for r in rows:
            is_over = r["d"] == 8
            ls = "--" if is_over else "-"
            mk = "s" if is_over else "o"
            label = f"{r['model']} ($d={r['d']}$)"
            ys = [r["L2_mean"], r["L3_mean"], r["L4_mean"], r["L5_mean"]]
            ax.plot(
                lengths, ys, linestyle=ls, marker=mk, linewidth=1.75, markersize=4.5,
                color=COLORS[r["model"]], label=label, zorder=3,
            )
        ax.set_title(GROUP_TITLES[g], pad=8)
        ax.set_xlabel(r"Composition length $L$ (trained on $L=2$ only)")
        ax.set_xticks(lengths)
        ax.set_ylim(-3, 106)
        ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
        ax.axvline(2.5, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
        ax.legend(
            frameon=False, fontsize=7.0, loc="upper center",
            bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.0,
        )

    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout(rect=[0, 0.09, 1, 1.0])
    fig.savefig(os.path.join(OUT_DIR, "fig3_length_gen.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig3_length_gen.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig4_a5(val_data: dict):
    a5_low = val_data["part_b_a5"]["tf_0.25"]
    a5_half = val_data["part_b_a5"]["tf_0.50"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.55), sharey=True)

    # Panel A: A_5 low-data (train_frac=0.25)
    ax = axes[0]
    labels = [f"{r['model']}\n($d={r['d']}$)" for r in a5_low]
    means = [r["L2_mean"] for r in a5_low]
    stds = [r["L2_std"] for r in a5_low]
    colors = [COLORS[r["model"]] for r in a5_low]
    x = np.arange(len(a5_low))
    bars = ax.bar(
        x, means, yerr=stds, capsize=2.8, color=colors, alpha=0.92,
        edgecolor="white", linewidth=0.6, error_kw={"linewidth": 0.9, "ecolor": "#222222"}, zorder=3,
    )
    for b, m, s in zip(bars, means, stds):
        ax.text(
            b.get_x() + b.get_width() / 2, m + s + 2.0, f"{m:.1f}%",
            ha="center", va="bottom", fontsize=7.0, color="#222222",
        )
    ax.set_title(r"A. $A_5$ Low-Data ($25\%$ train, 2,700 test)", pad=8)
    ax.set_ylabel("Held-out Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 122)
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)

    # Panel B: A_5 half-split (d=8) OOD length retention
    ax = axes[1]
    lengths = [2, 3, 4, 5]
    markers = {"GL+linear": "s", "SO+linear": "o", "U+linear": "^"}
    for r in a5_half:
        if r["d"] == 8:
            ys = [r["L2_mean"], r["L3_mean"], r["L4_mean"], r["L5_mean"]]
            ax.plot(
                lengths, ys, marker=markers[r["model"]], linewidth=1.9, markersize=5.0,
                color=COLORS[r["model"]], label=f"{r['model']} ($d=8$)", zorder=3,
            )
    ax.set_title(r"B. $A_5$ Half-Split ($d=8$): OOD Length Retention", pad=8)
    ax.set_xlabel(r"Composition length $L$ (trained on $L=2$ only)")
    ax.set_xticks(lengths)
    ax.set_ylim(0, 122)
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    ax.axvline(2.5, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8, zorder=2)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_a5.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig4_a5.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig5_vs_grokking(val_data: dict):
    """Parameter count (log scale) vs held-out test accuracy against Grokking Transformer."""
    grok = val_data["part_c_grokking"]
    fig, ax = plt.subplots(figsize=(6.8, 3.65))

    points = [
        # (params, acc, label, color, marker)
        (93,    100.0, r"$\mathbb{Z}_{11}$: U+born ($d=2$, 20/20 exact)", COLORS["U+born"], "D"),
        (112,    53.4, r"$D_6$: SO+linear ($d=3$, 5/20 exact)", COLORS["SO+linear"], "o"),
        (439,    74.2, r"$S_4$: U+born ($d=3$, 12/20 exact)", COLORS["U+born"], "D"),
        (1087,   91.0, r"$A_5$ (25% tr): U+born ($d=3$, 4/5 exact)", COLORS["U+born"], "^"),
        (grok["z11_add"]["params"], grok["z11_add"]["final_mean"], r"$\mathbb{Z}_{11}$: Transformer (10k ep)", COLORS["GrokTrans"], "X"),
        (grok["d6_comp"]["params"], grok["d6_comp"]["final_mean"], r"$D_6$: Transformer (10k ep)", COLORS["GrokTrans"], "X"),
        (grok["s4_comp"]["params"], grok["s4_comp"]["final_mean"], r"$S_4$: Transformer (10k ep)", COLORS["GrokTrans"], "X"),
    ]

    offsets = [
        (10, -10), (10, 4), (10, -10), (10, 4),
        (-10, 6), (-10, 6), (-10, 6),
    ]
    ha_list = ["left", "left", "left", "left", "right", "right", "right"]

    for (p, acc, lbl, col, mk), (dx, dy), ha in zip(points, offsets, ha_list):
        ax.scatter(p, acc, s=68, color=col, marker=mk, edgecolor="white", linewidth=0.7, zorder=4)
        ax.annotate(
            lbl, (p, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color="#222222", ha=ha, va="center",
        )

    # Subtle shaded zone showing 100x-550x parameter efficiency
    ax.axvspan(50, 1500, color="#6b5b95", alpha=0.05, zorder=1)
    ax.text(280, 12, "Compact unitary\nregime (<1.5k params)", fontsize=7.5, color="#554477", ha="center")

    ax.set_xscale("log")
    ax.set_xlim(45, 110000)
    ax.set_ylim(-4, 112)
    ax.set_xlabel("Trainable Parameters (log scale)")
    ax.set_ylabel("Held-out Test Accuracy (%)")
    ax.set_title("Accuracy vs. Parameter Count: Norm-Preserving Models vs. Grokking Transformer", pad=8)
    ax.grid(True, which="major", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_vs_grokking.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig5_vs_grokking.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "ablation_step12.json")) as f:
        ablation = json.load(f)
    plot_fig1_dimension_sweep(ablation)
    plot_fig2_overparam_law(ablation)

    with open(os.path.join(RESULTS_DIR, "length_gen.json")) as f:
        length_data = json.load(f)
    plot_fig3_length_gen(length_data)

    with open(os.path.join(RESULTS_DIR, "paper_validation_rest.json")) as f:
        val_data = json.load(f)
    plot_fig4_a5(val_data)
    plot_fig5_vs_grokking(val_data)
    print(f"Generated all 5 figures (PNG + PDF) in {OUT_DIR}")


if __name__ == "__main__":
    main()
