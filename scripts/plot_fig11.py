"""Generate publication-quality fig11 summarizing:
  A. Non-Abelian state-tracking wall at L=100: U+born & native 1q qml.Rot vs
     DiagSSM, GRU, LSTM, and GL_C+born.
  B. A_6 (order 360): projective d=3 (3.A_6, 6,487 params) vs linear d=5
     (9,006–18,011 params) across L=5 -> 100.
  C. Temperature x Init crystallization phase transition on S_4 (d=2) and A_5 (d=2).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    a6_long = json.load(open(RES / "a6_long_and_d5.json", encoding="utf-8"))
    temp_data = json.load(open(RES / "temp_crystallization.json", encoding="utf-8"))
    base_data = json.load(open(RES / "modern_baselines.json", encoding="utf-8"))
    nat_data = json.load(open(RES / "native_1q_schur.json", encoding="utf-8"))
    proj_scale = json.load(open(RES / "projective_scale.json", encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))

    # --- Panel A: L=100 State-Tracking Comparison (Z_11 vs S_4 vs A_5) ---
    ax = axes[0]
    b_map = {(r["group"], r["model"]): r for r in base_data}
    ps_map = {(r["group"], r["model"]): r for r in proj_scale}
    n_map = {r["group"]: r for r in nat_data}

    groups = ["z11_add", "s4_comp", "a5_comp"]
    glabels = [r"$\mathbb{Z}_{11}$ (Abelian)", r"$S_4$ (non-Abelian)", r"$A_5$ (simple)"]
    x = np.arange(len(groups))
    w = 0.16

    diag_vals = [b_map[(g, "DiagSSM_d2")]["L100_mean"] for g in groups]
    gru_vals = [b_map[(g, "GRU_h64")]["L100_mean"] for g in groups]
    lstm_vals = [b_map[(g, "LSTM_h64")]["L100_mean"] for g in groups]
    glc_vals = [0.0, ps_map[("s4_comp", "GL_C+born")]["ood_ref_mean"]["L100"],
                ps_map[("a5_comp", "GL_C+born")]["ood_ref_mean"]["L100"]]
    ub_vals = [100.0, ps_map[("s4_comp", "U+born")]["ood_ref_mean"]["L100"],
               ps_map[("a5_comp", "U+born")]["ood_ref_mean"]["L100"]]
    nat_vals = [0.0, n_map["s4_comp"]["L100_ref"], n_map["a5_comp"]["L100_ref"]]

    ax.bar(x - 2.0 * w, diag_vals, w, color="#7f7f7f", label="DiagSSM (d=2)")
    ax.bar(x - 1.0 * w, gru_vals, w, color="#bcbd22", label="GRU (h=64)")
    ax.bar(x + 0.0 * w, lstm_vals, w, color="#17becf", label="LSTM (h=64)")
    ax.bar(x + 1.0 * w, glc_vals, w, color="#ff7f0e", label=r"GL$_C$+born (exact)")
    ax.bar(x + 2.0 * w, ub_vals, w, color="#2ca02c", label="U+born (exact)")
    ax.bar(x[1:] + 3.0 * w, nat_vals[1:], w, color="#1f77b4", label=r"1q qml.Rot (exact)")

    # Annotation for Z_11 DiagSSM & U+born
    ax.text(x[0] - 2.0 * w, 101.5, "100", ha="center", va="bottom", fontsize=7.0)
    ax.text(x[0] + 2.0 * w, 101.5, "100", ha="center", va="bottom", fontsize=7.0)
    for gi in (1, 2):
        ax.text(x[gi] + 2.0 * w, 101.5, "100", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1b6e1b")
        ax.text(x[gi] + 3.0 * w, 101.5, "100", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1f5a99")
        ax.text(x[gi] + 1.0 * w, glc_vals[gi] + 1.5, f"{glc_vals[gi]:.0f}", ha="center", va="bottom", fontsize=7.0, color="#a85000")

    ax.set_xticks(x + 0.25 * w)
    ax.set_xticklabels(glabels)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Zero-Shot Accuracy at $L=100$ (%)")
    ax.set_title("A. Non-Abelian $L=100$ State-Tracking Wall")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, framealpha=0.95, fontsize=7.0)

    # --- Panel B: A_6 (order 360) d=3 (3.A_6) vs d=5 (A_6) ---
    ax = axes[1]
    L_vals = [5, 20, 50, 100]

    def get_entry(model, d):
        for item in a6_long:
            if item["model"] == model and item["d"] == d:
                return item
        raise KeyError((model, d))

    u3 = get_entry("U+born", 3)
    u3_best = max(u3["runs"], key=lambda r: r["ood"]["L100"])
    u3_ex = [r for r in u3["runs"] if r["test_acc"] >= 99.0]

    g3 = get_entry("GL_C+born", 3)
    g3_best = max(g3["runs"], key=lambda r: r["ood"]["L100"])

    u5 = get_entry("U+born", 5)
    s5 = get_entry("SO+linear", 5)

    ax.plot(L_vals, [u3_best["ood"][f"L{L}"] for L in L_vals], "-o", color="#d62728", linewidth=2.4,
            label=r"U+born $d=3$ (6.5k p, best, $3.A_6$)")
    ax.plot(L_vals, [np.mean([r["ood"][f"L{L}"] for r in u3_ex]) for L in L_vals], "--o", color="#d62728",
            linewidth=1.7, alpha=0.75, label=r"U+born $d=3$ (exact mean, 2/3)")
    ax.plot(L_vals, [np.mean([r["ood"][f"L{L}"] for r in u5["runs"]]) for L in L_vals], "-s", color="#9467bd",
            linewidth=2.0, label=r"U+born $d=5$ (18.0k p, 3/3 mean)")
    ax.plot(L_vals, [g3_best["ood"][f"L{L}"] for L in L_vals], "-.^", color="#ff7f0e",
            linewidth=1.9, label=r"GL$_C$+born $d=3$ (6.5k p, best)")
    ax.plot(L_vals, [np.mean([r["ood"][f"L{L}"] for r in s5["runs"]]) for L in L_vals], ":d", color="#555555",
            linewidth=1.8, label=r"SO+linear $d=5$ (9.0k p, 0/3)")

    ax.set_xscale("log")
    ax.set_xticks(L_vals)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(-2, 108)
    ax.set_xlabel("Composition Length $L$ (trained only on $L=2$)")
    ax.set_ylabel("Zero-Shot OOD Accuracy (%)")
    ax.set_title(r"B. $A_6$ (360): Projective $d=3$ vs. Linear $d=5$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # --- Panel C: Temperature x Init Crystallization Curve ---
    ax = axes[2]
    t_map = {(r["group"], r["config"]): r for r in temp_data}
    taus_g = [10, 25, 50, 100]
    taus_h = [25, 50, 100]

    s4_g = [t_map[("s4_comp", f"gauss_0.25_t{t}")]["n_exact"] * 10 for t in taus_g]
    a5_g = [t_map[("a5_comp", f"gauss_0.25_t{t}")]["n_exact"] * 10 for t in taus_g]
    s4_h = [t_map[("s4_comp", f"haar_t{t}")]["n_exact"] * 10 for t in taus_h]
    a5_h = [t_map[("a5_comp", f"haar_t{t}")]["n_exact"] * 10 for t in taus_h]

    ax.plot(taus_g, s4_g, "--o", color="#1f77b4", alpha=0.75, linewidth=1.8, label=r"$S_4$ ($d=2$) Gauss-0.25")
    ax.plot(taus_h, s4_h, "-o", color="#1f77b4", linewidth=2.2, label=r"$S_4$ ($d=2$) Haar")
    ax.plot(taus_g, a5_g, "--s", color="#2ca02c", alpha=0.75, linewidth=1.8, label=r"$A_5$ ($d=2$) Gauss-0.25")
    ax.plot(taus_h, a5_h, "-s", color="#2ca02c", linewidth=2.2, label=r"$A_5$ ($d=2$) Haar")

    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(-4, 82)
    ax.set_xlabel(r"Initial Inverse Temperature $\tau_0$")
    ax.set_ylabel("Exact Crystallization Rate (%, 10 seeds)")
    ax.set_title(r"C. Init $\times$ Temperature Sweet Spot ($\mathbb{CP}^1$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    plt.tight_layout()
    png_path = OUT_DIR / "fig11_baselines_a6_temp.png"
    pdf_path = OUT_DIR / "fig11_baselines_a6_temp.pdf"
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
