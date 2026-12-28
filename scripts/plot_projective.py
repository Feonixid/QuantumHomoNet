"""Generate publication-quality figure for projective representation discovery
and long-horizon stability (L = 2 -> 100) from results/projective_scale.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "projective_scale.json"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Index by (group, model)
    by_key = {(item["group"], item["model"]): item for item in data}
    lengths = [3, 5, 10, 20, 30, 50, 75, 100]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # --- Panel A: OOD Length Stability (L = 3 -> 100) ---
    ax = axes[0]
    colors = {
        "s4_comp": "#1f77b4",
        "a5_comp": "#2ca02c",
        "a6_comp": "#d62728",
    }
    labels = {
        "s4_comp": r"$S_4$ ($d=2$, $2O$)",
        "a5_comp": r"$A_5$ ($d=2$, $2I$)",
        "a6_comp": r"$A_6$ ($d=3$, $3.A_6$)",
    }
    for g in ("s4_comp", "a5_comp", "a6_comp"):
        ub = by_key[(g, "U+born")]
        gc = by_key[(g, "GL_C+born")]
        y_ub = [ub["ood_ref_mean"][f"L{L}"] for L in lengths]
        y_gc = [gc["ood_ref_mean"][f"L{L}"] for L in lengths]
        ax.plot(lengths, y_ub, "-o", color=colors[g], linewidth=2.2, markersize=4.5,
                label=f"{labels[g]} — U+born")
        ax.plot(lengths, y_gc, "--s", color=colors[g], linewidth=1.6, markersize=3.8,
                alpha=0.72, label=f"{labels[g]} — GL$_C$+born")

    # Add reference flat line for linear control mean
    ax.plot(lengths, [by_key[("s4_comp", "U+linear")]["ood_ref_mean"][f"L{L}"] for L in lengths],
            ":", color="#555555", linewidth=1.6, label=r"Linear control ($S_4$ U+lin)")

    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 50, 100])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Composition Length $L$ (trained only on $L=2$)")
    ax.set_ylabel("Zero-Shot OOD Accuracy (%)")
    ax.set_title("A. Long-Horizon Stability (Exact Seeds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1, fontsize=7.6)

    # --- Panel B: Gauge-Invariant Commutator Spectrum ---
    ax = axes[1]
    groups = ["s4_comp", "a5_comp", "a6_comp"]
    g_names = [
        "$S_4$ ($d=2$)\n$H^2=\\mathbb{Z}_2$",
        "$A_5$ ($d=2$)\n$H^2=\\mathbb{Z}_2$",
        "$A_6$ ($d=3$)\n$H^2=\\mathbb{Z}_6$",
    ]
    x = np.arange(len(groups))
    w = 0.34

    ub_p1 = [by_key[(g, "U+born")]["comm_plus1_ref"] for g in groups]
    ub_m1 = [by_key[(g, "U+born")]["comm_minus1_ref"] for g in groups]
    ub_w3 = [by_key[(g, "U+born")]["comm_order3_ref"] for g in groups]

    ul_m1 = [by_key[(g, "U+linear")]["comm_minus1_ref"] for g in groups]
    ul_w3 = [by_key[(g, "U+linear")]["comm_order3_ref"] for g in groups]

    ax.bar(x - w / 2, ub_m1, w, color="#1f77b4", label=r"U+born: $\gamma = -1$")
    ax.bar(x - w / 2, ub_w3, w, bottom=ub_m1, color="#d62728", label=r"U+born: $\gamma = e^{\pm 2\pi i/3}$")
    ax.bar(x + w / 2, np.array(ul_m1) + np.array(ul_w3), w, color="#999999",
           label=r"U+linear: non-trivial $\gamma$")

    for i in range(len(groups)):
        val = ub_m1[i] + ub_w3[i]
        ax.text(x[i] - w / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold")
        lv = ul_m1[i] + ul_w3[i]
        ax.text(x[i] + w / 2, lv + 0.012, f"{lv:.3f}", ha="center", va="bottom",
                fontsize=8.0, color="#444444")

    ax.set_xticks(x)
    ax.set_xticklabels(g_names)
    ax.set_ylim(0, 0.34)
    ax.set_ylabel("Fraction of Commuting Pairs")
    ax.set_title(r"B. Non-Trivial Cocycle $\gamma(a,b) \neq +1$")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # --- Panel C: Projective vs Linear Error (Log Scale) ---
    ax = axes[2]
    proj_ub = [by_key[(g, "U+born")]["proj_err_ref"] for g in groups]
    lin_ub = [by_key[(g, "U+born")]["lin_err_ref"] for g in groups]
    proj_gc = [by_key[(g, "GL_C+born")]["proj_err_ref"] for g in groups]

    bw = 0.25
    ax.bar(x - bw, proj_ub, bw, color="#2ca02c", label=r"U+born $\epsilon_{\mathrm{proj}}$")
    ax.bar(x, proj_gc, bw, color="#ff7f0e", label=r"GL$_C$+born $\epsilon_{\mathrm{proj}}$")
    ax.bar(x + bw, lin_ub, bw, color="#555555", label=r"U+born $\epsilon_{\mathrm{lin}}$")

    for i in range(len(groups)):
        ax.text(x[i] - bw, proj_ub[i] * 1.18, f"{proj_ub[i]:.4f}" if proj_ub[i] < 0.01 else f"{proj_ub[i]:.3f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1b6e1b")
        ax.text(x[i], proj_gc[i] * 1.18, f"{proj_gc[i]:.2f}",
                ha="center", va="bottom", fontsize=7.0, color="#a85000")
        ax.text(x[i] + bw, lin_ub[i] * 1.18, f"{lin_ub[i]:.2f}",
                ha="center", va="bottom", fontsize=7.0, color="#333333")

    ax.set_yscale("log")
    ax.set_ylim(5e-4, 4.0)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$S_4$ ($d=2$)", r"$A_5$ ($d=2$)", r"$A_6$ ($d=3$)"])
    ax.set_ylabel(r"Operator Error ($\downarrow$, log scale)")
    ax.set_title("C. Projective vs. Linear Error (Exact Seeds)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    plt.tight_layout()
    png_path = OUT_DIR / "fig10_projective_discovery.png"
    pdf_path = OUT_DIR / "fig10_projective_discovery.pdf"
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
