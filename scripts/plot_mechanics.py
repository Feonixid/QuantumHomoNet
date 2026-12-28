"""Generate publication-quality figures for the three novel experiments (Exp A, B, C)."""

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
DATA_PATH = os.path.join(REPO_ROOT, "results", "novel_experiments.json")

COLORS = {
    "GL+linear": "#b84747",
    "SO+linear": "#2a8c73",
    "U+linear":  "#2d5f8b",
    "U+born":    "#6b5b95",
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


def plot_fig6_barren_plateau(data: dict):
    rows = data["exp_b_barren_plateaus"]
    nq = [r["n_qubits"] for r in rows]
    v_qhn = [r["var_qhn"] for r in rows]
    v_hea = [r["var_hea"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.55))
    ax.semilogy(nq, v_qhn, marker="o", linewidth=2.1, markersize=5.5, color=COLORS["U+born"],
                label="Shallow QuantumHomoNet ansatz", zorder=3)
    ax.semilogy(nq, v_hea, marker="s", linewidth=2.1, markersize=5.5, color=COLORS["GL+linear"],
                linestyle="--", label="Deep hardware-efficient ansatz (HEA)", zorder=3)

    # Annotate the 8-qubit gap
    ax.annotate(
        r"$1{,}440\times$ larger" + "\ngradient variance",
        xy=(8, v_qhn[-1]), xytext=(6.85, 5.0e-4),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        fontsize=7.8, color="#222222", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
    )
    ax.plot([8, 8], [v_hea[-1], v_qhn[-1]], color="#666666", linestyle=":", linewidth=1.0, zorder=2)

    ax.set_title("Initial Gradient Variance Scaling (1–8 Qubits, 12 Seeds)", pad=8)
    ax.set_xlabel("Number of qubits $n$")
    ax.set_ylabel(r"$\mathrm{Var}[\partial_\theta \mathcal{L}]$ (log scale)")
    ax.set_xticks(nq)
    ax.set_ylim(1e-6, 3e-1)
    ax.grid(True, which="major", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig6_barren_plateau.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig6_barren_plateau.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig7_sample_and_noise(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.45))

    # Panel A: S_4 Sample Complexity (d=3, 10 seeds)
    ax = axes[0]
    sc = data["exp_c1_sample_complexity"]
    fracs = [r["train_frac"] * 100 for r in sc]
    for m, mk in [("GL+linear", "s"), ("SO+linear", "o"), ("U+born", "D")]:
        ys = [r[m]["mean"] for r in sc]
        ax.plot(fracs, ys, marker=mk, linewidth=1.85, markersize=4.8, color=COLORS[m], label=m, zorder=3)
    ax.set_title(r"A. $S_4$ Sample Complexity ($d=3$)", pad=8)
    ax.set_xlabel("Training pairs (%)")
    ax.set_ylabel("Held-out Test Accuracy (%)")
    ax.set_ylim(-2, 95)
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)

    # Panel B: Z_11 Label Noise (d=2, 5 seeds)
    ax = axes[1]
    nz = data["exp_c2_label_noise"]["z11_add_d2"]
    xs = [r["noise_rate"] * 100 for r in nz]
    for m, mk in [("GL+linear", "s"), ("SO+linear", "o"), ("U+born", "D")]:
        ys = [r[m]["mean"] for r in nz]
        ax.plot(xs, ys, marker=mk, linewidth=1.85, markersize=4.8, color=COLORS[m], label=m, zorder=3)
    ax.set_title(r"B. $\mathbb{Z}_{11}$ Label Noise ($d=2$)", pad=8)
    ax.set_xlabel("Corrupted training labels (%)")
    ax.set_ylim(-2, 108)
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)

    # Panel C: S_4 Over-parameterized Label Noise (d=8, 5 seeds)
    ax = axes[2]
    ns = data["exp_c2_label_noise"]["s4_comp_d8"]
    xs = [r["noise_rate"] * 100 for r in ns]
    for m, mk in [("GL+linear", "s"), ("SO+linear", "o"), ("U+linear", "^")]:
        ys = [r[m]["mean"] for r in ns]
        ax.plot(xs, ys, marker=mk, linewidth=1.85, markersize=4.8, color=COLORS[m], label=m, zorder=3)
    ax.set_title(r"C. $S_4$ Label Noise ($d=8 \gg d_{\min}$)", pad=8)
    ax.set_xlabel("Corrupted training labels (%)")
    ax.set_ylim(-2, 95)
    ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig7_sample_noise.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig7_sample_noise.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig8_homomorphism(data: dict):
    rows = data["exp_a_homomorphism"]
    # Compare exact minimal-dim homomorphism error: Z_11 (d=2) and S_4 (d=3)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.35), sharey=True)

    for ax, g, d_sel, title in [
        (axes[0], "z11_add", 2, r"A. $\mathbb{Z}_{11}$ ($d=2$): Homomorphism Error"),
        (axes[1], "s4_comp", 3, r"B. $S_4$ ($d=3$): Homomorphism Error"),
    ]:
        sub = [r for r in rows if r["group"] == g and r["d"] == d_sel]
        labels = [r["model"] for r in sub]
        means = [r["hom_err_mean"] for r in sub]
        stds = [r["hom_err_std"] for r in sub]
        colors = [COLORS[r["model"]] for r in sub]
        x = np.arange(len(sub))
        bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.92,
                      edgecolor="white", linewidth=0.6, error_kw={"linewidth": 0.9, "ecolor": "#222222"}, zorder=3)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.03, f"{m:.3f}",
                    ha="center", va="bottom", fontsize=7.6, color="#222222")
        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.85)
        ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)

    axes[0].set_ylabel(r"Homomorphism Error $\frac{\|M_a M_b - M_{ab}\|_F}{\sqrt{d}}$ ($\downarrow$)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig8_homomorphism.png"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, "fig8_homomorphism.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(DATA_PATH) as f:
        data = json.load(f)
    plot_fig6_barren_plateau(data)
    plot_fig7_sample_and_noise(data)
    plot_fig8_homomorphism(data)
    print(f"Generated fig6, fig7, fig8 (PNG + PDF) in {OUT_DIR}")


if __name__ == "__main__":
    main()
