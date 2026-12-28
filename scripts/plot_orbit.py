"""Generate fig9_orbit_proof (PNG + PDF): OpErr vs OrbitErr directly proving orbit equivariance."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(REPO_ROOT, "paper", "figures")
DATA_PATH = os.path.join(REPO_ROOT, "results", "final_polish.json")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
})

with open(DATA_PATH) as f:
    data = json.load(f)

rows = data["orbit_vs_op"]
sel = [
    ("z11_add", "SO+linear", 2, r"$\mathbb{Z}_{11}$" + "\nSO (d=2)"),
    ("z11_add", "U+born", 2, r"$\mathbb{Z}_{11}$" + "\nU+born (d=2)"),
    ("s4_comp", "U+born", 3, r"$S_4$" + "\nU+born (d=3)"),
    ("a5_comp", "SO+linear", 8, r"$A_5$" + "\nSO (d=8)"),
    ("a5_comp", "U+linear", 8, r"$A_5$" + "\nU (d=8)"),
    ("a5_comp", "GL+linear", 8, r"$A_5$" + "\nGL (d=8)"),
]

op_means, orb_means, labels = [], [], []
for g, m, d, lbl in sel:
    r = [x for x in rows if x["group"] == g and x["model"] == m and x["d"] == d][0]
    op_means.append(r["op_err_mean"])
    orb_means.append(r["orbit_err_mean"])
    labels.append(lbl)

x = np.arange(len(labels))
w = 0.36
fig, ax = plt.subplots(figsize=(8.6, 3.55))
b1 = ax.bar(x - w / 2, op_means, w, color="#2d5f8b", alpha=0.92, edgecolor="white",
            label=r"Full operator error $\frac{\|M_a M_b - M_{ab}\|_F}{\sqrt{d}}$", zorder=3)
b2 = ax.bar(x + w / 2, orb_means, w, color="#2a8c73", alpha=0.92, edgecolor="white",
            label=r"Orbit error $\|M_a M_b v_0 - M_{ab} v_0\|_2$", zorder=3)

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.0, color="#222222")

ax.set_title(r"Full Operator Error vs. Orbit-Equivariance Error (5 Seeds)", pad=8)
ax.set_ylabel(r"Mean Error ($\downarrow$)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.0)
ax.set_ylim(0, 1.56)
ax.grid(axis="y", color="#cccccc", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)
ax.legend(frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig9_orbit_proof.png"), bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "fig9_orbit_proof.pdf"), bbox_inches="tight")
plt.close(fig)
print("Generated fig9_orbit_proof (PNG + PDF)")
