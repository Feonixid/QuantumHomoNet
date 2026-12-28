"""Three High-Impact Novel Experiments for QuantumHomoNet (Strong arXiv Version)

Experiment A — Exact Representation-Theory & Character Recovery:
  Measures whether trained models discover the TRUE mathematical group homomorphism
  (not merely a predictive table) by computing:
    1. Homomorphism error:  E_{a,b}[ ||U_a U_b - U_{a o b}||_F / sqrt(d) ]
       (phase-aligned for U(d) since projective reps satisfy U_a U_b = e^{i phi} U_{ab})
    2. Conjugacy-class trace variance (character invariance)
    3. Orthogonality / unitarity defect on learned GL(d) operators (does GL(d)
       *spontaneously* discover near-orthogonal/unitary representations?)

Experiment B — Barren-Plateau Gradient Variance Scaling (1 to 8 qubits):
  Compares initial gradient variance Var[dL/dtheta] of QuantumHomoNet's shallow
  group-composition ansatz against a standard deep hardware-efficient QNN ansatz
  across n = 1, 2, 3, 4, 5, 6, 8 qubits (10 random seeds each).

Experiment C — Label-Noise Robustness & Sample-Complexity Phase Transition:
  C1. S_4 sample-complexity curve across train_frac in {0.10, 0.15, 0.20, 0.25, 0.35, 0.50}
      comparing GL+linear, SO+linear, and U+born (d=3, 10 seeds).
  C2. Label-noise robustness on Z_11 (d=2) and S_4 (d=3, d=8) with
      corrupted training label rates in {0%, 5%, 10%, 20%, 30%} (5 seeds).
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from src.quantum_homonet import GroupRepNet, get_group_ops, make_pairs


# ---------------------------------------------------------------------------
# Experiment A: Exact Representation-Theory & Character Recovery
# ---------------------------------------------------------------------------

def get_conjugacy_classes(order: int, mul) -> list[list[int]]:
    """Compute exact conjugacy classes of any finite group from its mul table."""
    # Precompute inverses
    inv = [0] * order
    # Identity is element e with mul(e, a) == a for all a
    e = next(x for x in range(order) if all(mul(x, a) == a for a in range(order)))
    for a in range(order):
        inv[a] = next(b for b in range(order) if mul(a, b) == e)
    seen = set()
    classes = []
    for a in range(order):
        if a in seen:
            continue
        cls = sorted({mul(mul(g, a), inv[g]) for g in range(order)})
        seen.update(cls)
        classes.append(cls)
    return classes


def measure_homomorphism_metrics(M: np.ndarray, order: int, mul, group_type: str):
    """Compute exact projective homomorphism error, conjugacy-class trace variance,
    and spontaneous orthogonality defect (for GL)."""
    d = M.shape[1]
    errs = []
    for a in range(order):
        for b in range(order):
            c = mul(a, b)
            prod = M[a] @ M[b]
            target = M[c]
            if group_type == "U":
                # Optimal global phase alignment for projective unitary rep
                ov = np.vdot(target, prod)
                phase = ov / max(abs(ov), 1e-12)
                diff = np.linalg.norm(prod - phase * target, ord="fro") / np.sqrt(d)
            else:
                diff = np.linalg.norm(prod - target, ord="fro") / np.sqrt(d)
            errs.append(float(diff))

    # Conjugacy-class character (|Tr(M_g)|) within-class std
    classes = get_conjugacy_classes(order, mul)
    traces = np.array([abs(np.trace(M[g])) for g in range(order)])
    cls_stds = [float(np.std(traces[cls])) for cls in classes if len(cls) > 1]

    # Spontaneous orthogonality/unitarity defect: E_g[ ||M_g^H M_g - I||_F / sqrt(d) ]
    I = np.eye(d, dtype=M.dtype)
    orth_defects = [float(np.linalg.norm(M[g].conj().T @ M[g] - I, ord="fro") / np.sqrt(d)) for g in range(order)]

    return {
        "hom_error_mean": float(np.mean(errs)),
        "hom_error_max": float(np.max(errs)),
        "conj_trace_std_mean": float(np.mean(cls_stds)) if cls_stds else 0.0,
        "orth_defect_mean": float(np.mean(orth_defects)),
    }


def run_exp_a(device: str, n_seeds: int = 5, epochs: int = 1500):
    print("\n================ EXP A: Character & Homomorphism Recovery ================", flush=True)
    specs = [
        ("z11_add", "GL", "linear", 2),
        ("z11_add", "SO", "linear", 2),
        ("z11_add", "U", "born", 2),
        ("s4_comp", "GL", "linear", 3),
        ("s4_comp", "SO", "linear", 3),
        ("s4_comp", "U", "born", 3),
        ("s4_comp", "GL", "linear", 8),
        ("s4_comp", "SO", "linear", 8),
        ("s4_comp", "U", "linear", 8),
        ("a5_comp", "SO", "linear", 8),
        ("a5_comp", "GL", "linear", 8),
    ]
    print(f"{'Group':<8} {'Model':<11} {'d':>2} {'Test%':>7} {'HomErr':>9} {'ConjTrStd':>10} {'OrthDef':>9}", flush=True)
    print("-" * 64, flush=True)
    rows = []
    for g, gtype, readout, d in specs:
        order, mul = get_group_ops(g)
        X_all, y_all = make_pairs(order, mul)
        n_tr = int(len(X_all) * 0.50)
        lr = 0.03 if gtype == "GL" else 0.05
        wd = 0.02 if gtype == "GL" else 0.0
        te_list, hom_list, conj_list, orth_list = [], [], [], []
        for s in range(n_seeds):
            torch.manual_seed(s)
            perm = np.random.default_rng(s).permutation(len(X_all))
            X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
            y_tr = torch.tensor(y_all[perm[:n_tr]], device=device)
            X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
            y_te = torch.tensor(y_all[perm[n_tr:]], device=device)
            model = GroupRepNet(order, d, gtype, readout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            for _ in range(epochs):
                opt.zero_grad()
                F.cross_entropy(model(X_tr), y_tr).backward()
                opt.step()
            with torch.no_grad():
                te = (model(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0
                M, _ = model.get_operators_and_state()
                metrics = measure_homomorphism_metrics(M.cpu().numpy(), order, mul, gtype)
            te_list.append(te)
            hom_list.append(metrics["hom_error_mean"])
            conj_list.append(metrics["conj_trace_std_mean"])
            orth_list.append(metrics["orth_defect_mean"])
        tag = f"{gtype}+{readout}"
        print(
            f"{g:<8} {tag:<11} {d:>2} {np.mean(te_list):>6.1f}% "
            f"{np.mean(hom_list):>9.4f} {np.mean(conj_list):>10.4f} {np.mean(orth_list):>9.4f}",
            flush=True,
        )
        rows.append({
            "group": g, "model": tag, "d": d,
            "test_mean": float(np.mean(te_list)), "test_std": float(np.std(te_list)),
            "hom_err_mean": float(np.mean(hom_list)), "hom_err_std": float(np.std(hom_list)),
            "conj_tr_std_mean": float(np.mean(conj_list)),
            "orth_defect_mean": float(np.mean(orth_list)),
            "all_test": [float(v) for v in te_list],
            "all_hom_err": [float(v) for v in hom_list],
        })
    return rows


# ---------------------------------------------------------------------------
# Experiment B: Barren-Plateau Gradient Variance Scaling (1 to 8 qubits)
# ---------------------------------------------------------------------------

def apply_ry_gate(state: torch.Tensor, theta: torch.Tensor, wire: int, n_q: int) -> torch.Tensor:
    """Fast vectorized single-qubit RY gate on a statevector of shape (2^n_q,)."""
    c = torch.cos(theta / 2.0)
    s = torch.sin(theta / 2.0)
    sv = state.view(*([2] * n_q))
    idx0 = [slice(None)] * n_q
    idx1 = [slice(None)] * n_q
    idx0[wire] = 0
    idx1[wire] = 1
    a = sv[tuple(idx0)]
    b = sv[tuple(idx1)]
    new0 = c * a - s * b
    new1 = s * a + c * b
    out = torch.empty_like(sv)
    out[tuple(idx0)] = new0
    out[tuple(idx1)] = new1
    return out.view(-1)


def apply_rz_gate(state: torch.Tensor, theta: torch.Tensor, wire: int, n_q: int) -> torch.Tensor:
    p0 = torch.exp(-0.5j * theta)
    p1 = torch.exp(0.5j * theta)
    sv = state.view(*([2] * n_q))
    idx0 = [slice(None)] * n_q
    idx1 = [slice(None)] * n_q
    idx0[wire] = 0
    idx1[wire] = 1
    out = torch.empty_like(sv)
    out[tuple(idx0)] = p0 * sv[tuple(idx0)]
    out[tuple(idx1)] = p1 * sv[tuple(idx1)]
    return out.view(-1)


def apply_cnot_gate(state: torch.Tensor, ctrl: int, tgt: int, n_q: int) -> torch.Tensor:
    sv = state.view(*([2] * n_q))
    out = sv.clone()
    i0 = [slice(None)] * n_q; i0[ctrl] = 1; i0[tgt] = 0
    i1 = [slice(None)] * n_q; i1[ctrl] = 1; i1[tgt] = 1
    out[tuple(i0)] = sv[tuple(i1)]
    out[tuple(i1)] = sv[tuple(i0)]
    return out.view(-1)


def run_exp_b_barren(device: str, n_seeds: int = 12):
    print("\n================ EXP B: Barren-Plateau Gradient Variance (1–8 qubits) ================", flush=True)
    print(f"{'n_q':>4} {'Shallow QHN Var':>18} {'Deep HEA Var':>18} {'Ratio (QHN/HEA)':>16}", flush=True)
    print("-" * 62, flush=True)
    rows = []
    for n_q in [1, 2, 3, 4, 5, 6, 8]:
        d = 2 ** n_q
        g_qhn, g_hea = [], []
        for s in range(n_seeds):
            torch.manual_seed(s + 100 * n_q)

            # 1. Shallow QuantumHomoNet token ansatz (depth=1 per token, global overlap loss)
            th_q = nn.Parameter(torch.randn(3, n_q, 2, device=device) * 0.5)
            psi0 = torch.zeros(d, dtype=torch.complex64, device=device)
            psi0[0] = 1.0

            def apply_block(st, p):
                for w in range(n_q):
                    st = apply_ry_gate(st, p[w, 0], w, n_q)
                    st = apply_rz_gate(st, p[w, 1], w, n_q)
                for w in range(n_q - 1):
                    st = apply_cnot_gate(st, w, w + 1, n_q)
                return st

            st_ab = apply_block(apply_block(psi0, th_q[0]), th_q[1])
            st_c = apply_block(psi0, th_q[2])
            ov = torch.vdot(st_c, st_ab)
            loss_q = 1.0 - (ov.real ** 2 + ov.imag ** 2)
            loss_q.backward()
            g_qhn.append(float(th_q.grad[0, 0, 0].item()))

            # 2. Deep Hardware-Efficient Random Ansatz (depth = 4*n_q, standard global Z0...Zn cost)
            depth = max(4, 3 * n_q)
            th_h = nn.Parameter(torch.rand(depth, n_q, 2, device=device) * (2.0 * np.pi) - np.pi)
            st_h = torch.zeros(d, dtype=torch.complex64, device=device)
            st_h[0] = 1.0
            for l in range(depth):
                st_h = apply_block(st_h, th_h[l])
            # Global projector cost |<0|psi>|^2 (standard McClean et al. global cost)
            p0 = st_h[0].real ** 2 + st_h[0].imag ** 2
            loss_h = 1.0 - p0
            loss_h.backward()
            g_hea.append(float(th_h.grad[0, 0, 0].item()))

        v_qhn = float(np.var(g_qhn))
        v_hea = float(np.var(g_hea))
        ratio = v_qhn / max(v_hea, 1e-18)
        print(f"{n_q:>4} {v_qhn:>18.3e} {v_hea:>18.3e} {ratio:>15.1f}x", flush=True)
        rows.append({"n_qubits": n_q, "var_qhn": v_qhn, "var_hea": v_hea, "ratio": ratio})
    return rows


# ---------------------------------------------------------------------------
# Experiment C1: S_4 Sample-Complexity Phase Transition
# ---------------------------------------------------------------------------

def run_exp_c1_sample_complexity(device: str, n_seeds: int = 10, epochs: int = 1500):
    print("\n================ EXP C1: S_4 Sample-Complexity Curve (d=3, 10 seeds) ================", flush=True)
    order, mul = get_group_ops("s4_comp")
    X_all, y_all = make_pairs(order, mul)
    fracs = [0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
    models = [("GL", "linear", 3), ("SO", "linear", 3), ("U", "born", 3)]
    print(f"{'Frac':>6} {'GL+linear':>16} {'SO+linear':>16} {'U+born':>16}", flush=True)
    print("-" * 58, flush=True)
    rows = []
    for tf in fracs:
        n_tr = int(len(X_all) * tf)
        entry = {"train_frac": tf, "n_train": n_tr}
        line = [f"{tf:>5.2f} "]
        for gtype, readout, d in models:
            lr = 0.03 if gtype == "GL" else 0.05
            wd = 0.02 if gtype == "GL" else 0.0
            tes = []
            for s in range(n_seeds):
                torch.manual_seed(s)
                perm = np.random.default_rng(s).permutation(len(X_all))
                X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
                y_tr = torch.tensor(y_all[perm[:n_tr]], device=device)
                X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
                y_te = torch.tensor(y_all[perm[n_tr:]], device=device)
                m = GroupRepNet(order, d, gtype, readout).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
                for _ in range(epochs):
                    opt.zero_grad()
                    F.cross_entropy(m(X_tr), y_tr).backward()
                    opt.step()
                with torch.no_grad():
                    tes.append((m(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0)
            tag = f"{gtype}+{readout}"
            exact = int(sum(1 for v in tes if v >= 99.0))
            entry[tag] = {"mean": float(np.mean(tes)), "std": float(np.std(tes)), "exact": exact}
            line.append(f"{np.mean(tes):>6.1f}% ({exact:>2}/{n_seeds:<2}) ")
        print(" ".join(line), flush=True)
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# Experiment C2: Label-Noise Robustness
# ---------------------------------------------------------------------------

def run_exp_c2_noise(device: str, n_seeds: int = 5, epochs: int = 1200):
    print("\n================ EXP C2: Label-Noise Robustness (clean test set) ================", flush=True)
    noise_rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    suites = [
        ("z11_add", 2, [("GL", "linear"), ("SO", "linear"), ("U", "born")]),
        ("s4_comp", 3, [("GL", "linear"), ("SO", "linear"), ("U", "born")]),
        ("s4_comp", 8, [("GL", "linear"), ("SO", "linear"), ("U", "linear")]),
    ]
    out = {}
    for g, d, mlist in suites:
        key = f"{g}_d{d}"
        out[key] = []
        order, mul = get_group_ops(g)
        X_all, y_all = make_pairs(order, mul)
        n_tr = int(len(X_all) * 0.50)
        print(f"\n--- {g} (d={d}, 50% train, clean held-out test, {n_seeds} seeds) ---", flush=True)
        header = f"{'Noise':>6} " + " ".join(f"{gt+'+'+ro:>15}" for gt, ro in mlist)
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for nr in noise_rates:
            entry = {"noise_rate": nr}
            cols = [f"{int(nr*100):>5}% "]
            for gtype, readout in mlist:
                lr = 0.03 if gtype == "GL" else 0.05
                wd = 0.02 if gtype == "GL" else 0.0
                tes = []
                for s in range(n_seeds):
                    torch.manual_seed(s)
                    rng = np.random.default_rng(s)
                    perm = rng.permutation(len(X_all))
                    y_tr_np = y_all[perm[:n_tr]].copy()
                    if nr > 0:
                        n_corrupt = int(len(y_tr_np) * nr)
                        c_idx = rng.choice(len(y_tr_np), size=n_corrupt, replace=False)
                        for idx in c_idx:
                            y_tr_np[idx] = (y_tr_np[idx] + rng.integers(1, order)) % order
                    X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
                    y_tr = torch.tensor(y_tr_np, device=device)
                    X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
                    y_te = torch.tensor(y_all[perm[n_tr:]], device=device)
                    m = GroupRepNet(order, d, gtype, readout).to(device)
                    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
                    for _ in range(epochs):
                        opt.zero_grad()
                        F.cross_entropy(m(X_tr), y_tr).backward()
                        opt.step()
                    with torch.no_grad():
                        tes.append((m(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0)
                tag = f"{gtype}+{readout}"
                entry[tag] = {"mean": float(np.mean(tes)), "std": float(np.std(tes))}
                cols.append(f"{np.mean(tes):>7.1f}±{np.std(tes):>4.1f}% ")
            print(" ".join(cols), flush=True)
            out[key].append(entry)
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    t0 = time.time()
    results = {
        "exp_a_homomorphism": run_exp_a(device, n_seeds=5, epochs=1500),
        "exp_b_barren_plateaus": run_exp_b_barren(device, n_seeds=12),
        "exp_c1_sample_complexity": run_exp_c1_sample_complexity(device, n_seeds=10, epochs=1500),
        "exp_c2_label_noise": run_exp_c2_noise(device, n_seeds=5, epochs=1200),
    }
    out_path = os.path.join(REPO_ROOT, "results", "novel_experiments.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll novel experiments completed in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
