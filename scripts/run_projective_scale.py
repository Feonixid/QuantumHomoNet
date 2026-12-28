"""10-seed projective representation discovery, full convergence, and
ultra-long-horizon OOD stability (L = 2 -> 100) across:
  - S_4 (order 24,  H^2 = Z_2, d_min^lin = 3 -> d = 2, binary octahedral 2O)
  - A_5 (order 60,  H^2 = Z_2, d_min^lin = 3 -> d = 2, binary icosahedral 2I)
  - A_6 (order 360, H^2 = Z_6, d_min^lin = 5 -> d = 3, Valentiner 3.A_6)

Also tests Theorem 2 (Long-Horizon Stability):
  - Tracks operator condition number kappa(M_k) = sigma_max / sigma_min.
  - Unitary U(d) maintains kappa == 1.000 identically, giving flat OOD accuracy
    up to L = 100 once proj_op_err is small.
  - Non-unitary GL_C(d) has kappa > 1, causing drift and OOD decay at large L.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quantum_homonet import get_group_ops, make_pairs, sample_length_k
from run_a6_valentiner import get_a6
from run_projective_discovery import FlexibleGroupRepNet

OOD_LENGTHS = (3, 5, 10, 20, 30, 50, 75, 100)


def get_group(name: str):
    if name == "a6_comp":
        return get_a6()
    return get_group_ops(name)


@torch.no_grad()
def build_tables(order: int, mul, device: torch.device):
    mul_tab = torch.empty((order, order), dtype=torch.long, device=device)
    comm_a = []
    comm_b = []
    for a in range(order):
        for b in range(order):
            ab = mul(a, b)
            mul_tab[a, b] = ab
            if a < b and ab == mul(b, a):
                comm_a.append(a)
                comm_b.append(b)
    return (
        mul_tab,
        torch.tensor(comm_a, dtype=torch.long, device=device),
        torch.tensor(comm_b, dtype=torch.long, device=device),
    )


@torch.no_grad()
def analyze_gpu(
    model: FlexibleGroupRepNet,
    mul_tab: torch.Tensor,
    comm_a: torch.Tensor,
    comm_b: torch.Tensor,
) -> dict:
    """Fast GPU-vectorized projective homomorphism & cocycle diagnostics."""
    M, v0 = model.get_operators_and_state()
    M_c = M.to(torch.complex128)
    v0_c = v0.to(torch.complex128)
    order, d, _ = M_c.shape

    # Condition numbers sigma_max / sigma_min
    sv = torch.linalg.svdvals(M_c)
    kappa = sv[:, 0] / sv[:, -1].clamp(min=1e-12)
    kappa_mean = float(kappa.mean().item())
    kappa_max = float(kappa.max().item())

    # Full pairwise products M_a M_b vs M_{ab}
    # Chunk over a to keep memory small even for order=360
    lin_sum = 0.0
    proj_sum = 0.0
    total = order * order
    sqrt_d = float(np.sqrt(d))
    for a_start in range(0, order, 60):
        a_end = min(a_start + 60, order)
        Ma = M_c[a_start:a_end]  # (ca, d, d)
        prod = torch.einsum("aij,bjk->abik", Ma, M_c)  # (ca, G, d, d)
        Mab = M_c[mul_tab[a_start:a_end]]  # (ca, G, d, d)

        lin_err = torch.linalg.matrix_norm(prod - Mab, ord="fro") / sqrt_d
        lin_sum += float(lin_err.sum().item())

        inner = (Mab.conj() * prod).sum(dim=(-2, -1))
        phase = inner / inner.abs().clamp(min=1e-12)
        proj_err = torch.linalg.matrix_norm(prod - phase.unsqueeze(-1).unsqueeze(-1) * Mab, ord="fro") / sqrt_d
        proj_sum += float(proj_err.sum().item())

    # Gauge-invariant commutator gamma(a, b) = (1/d) Tr(M_a M_b M_a^{-1} M_b^{-1})
    if len(comm_a) > 0:
        M_inv = torch.linalg.pinv(M_c)
        Ma_c = M_c[comm_a]
        Mb_c = M_c[comm_b]
        Ma_inv = M_inv[comm_a]
        Mb_inv = M_inv[comm_b]
        C = Ma_c @ Mb_c @ Ma_inv @ Mb_inv
        gamma = torch.diagonal(C, dim1=-2, dim2=-1).sum(dim=-1) / d

        w3 = torch.tensor(np.exp(2j * np.pi / 3.0), dtype=torch.complex128, device=gamma.device)
        w3c = w3.conj()
        frac_p1 = float(((gamma - 1.0).abs() < 0.25).float().mean().item())
        frac_m1 = float(((gamma + 1.0).abs() < 0.25).float().mean().item())
        frac_w3 = float((((gamma - w3).abs() < 0.25) | ((gamma - w3c).abs() < 0.25)).float().mean().item())
        min_re = float(gamma.real.min().item())
    else:
        frac_p1 = frac_m1 = frac_w3 = 0.0
        min_re = 1.0

    # Ray separation in CP^{d-1}
    rays = torch.einsum("gij,j->gi", M_c, v0_c)
    rays = rays / rays.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    fid = (rays @ rays.conj().T).abs() ** 2
    fid.fill_diagonal_(0.0)
    max_offdiag_fid = float(fid.max().item())

    return {
        "lin_op_err": lin_sum / total,
        "proj_op_err": proj_sum / total,
        "kappa_mean": kappa_mean,
        "kappa_max": kappa_max,
        "frac_comm_plus1": frac_p1,
        "frac_comm_minus1": frac_m1,
        "frac_comm_order3": frac_w3,
        "min_real_comm": min_re,
        "max_offdiag_ray_fid": max_offdiag_fid,
    }


def train_one(
    group_name: str,
    order: int,
    mul,
    mul_tab: torch.Tensor,
    comm_a: torch.Tensor,
    comm_b: torch.Tensor,
    group_type: str,
    readout: str,
    d: int,
    seed: int,
    train_frac: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
    max_temp: float = 500.0,
) -> dict:
    X_all, y_all = make_pairs(order, mul)
    rng = np.random.default_rng(3000 + seed)
    perm = rng.permutation(len(X_all))
    n_tr = int(round(train_frac * len(X_all)))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    X_tr = torch.tensor(X_all[tr_idx], dtype=torch.long, device=device)
    y_tr = torch.tensor(y_all[tr_idx], dtype=torch.long, device=device)
    X_te = torch.tensor(X_all[te_idx], dtype=torch.long, device=device)
    y_te = torch.tensor(y_all[te_idx], dtype=torch.long, device=device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FlexibleGroupRepNet(order, d, group_type, readout, max_temp=max_temp).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if group_type in ("SO", "U"):
        lr0, wd = 0.05, 0.0
    else:
        lr0, wd = 0.03, 0.02
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr0 * 0.05)

    ce = nn.CrossEntropyLoss()
    n = len(X_tr)
    t0 = time.time()
    for _ in range(epochs):
        if batch_size >= n:
            opt.zero_grad()
            loss = ce(model(X_tr), y_tr)
            loss.backward()
            opt.step()
        else:
            order_idx = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                bi = order_idx[start : start + batch_size]
                opt.zero_grad()
                loss = ce(model(X_tr[bi]), y_tr[bi])
                loss.backward()
                opt.step()
        sched.step()
    elapsed = time.time() - t0

    with torch.no_grad():
        te_correct = 0
        for start in range(0, len(X_te), 8192):
            te_correct += int((model(X_te[start : start + 8192]).argmax(dim=-1) == y_te[start : start + 8192]).sum().item())
        te_acc = 100.0 * te_correct / len(X_te)

        ood = {}
        for L in OOD_LENGTHS:
            Xl, yl = sample_length_k(order, mul, L, 400, seed=7000 + 41 * L + seed)
            Xl_t = torch.tensor(Xl, dtype=torch.long, device=device)
            yl_t = torch.tensor(yl, dtype=torch.long, device=device)
            ood[f"L{L}"] = float((model(Xl_t).argmax(dim=-1) == yl_t).float().mean().item() * 100.0)

    diag = analyze_gpu(model, mul_tab, comm_a, comm_b)
    return {
        "seed": seed,
        "params": n_params,
        "test_acc": te_acc,
        "ood": ood,
        "diag": diag,
        "time_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "projective_scale.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | OOD lengths: {OOD_LENGTHS}", flush=True)

    # (group_name, d, train_frac, epochs, batch_size)
    specs = [
        ("s4_comp", 2, 0.50, 2500, 999999),
        ("a5_comp", 2, 0.50, 2500, 999999),
        ("a6_comp", 3, 0.25, 600, 4096),
    ]
    # (group_type, readout, n_seeds)
    model_specs = [
        ("U", "born", 10),
        ("GL_C", "born", 10),
        ("U", "linear", 5),
        ("SO", "linear", 5),
    ]

    all_results = []
    t_all = time.time()
    for group_name, d, train_frac, epochs, bs in specs:
        order, mul = get_group(group_name)
        mul_tab, comm_a, comm_b = build_tables(order, mul, device)
        print(f"\n=== {group_name} (order={order}) | d={d} | train_frac={train_frac} | epochs={epochs} ===", flush=True)

        for gt, ro, n_seeds in model_specs:
            runs = []
            for s in range(n_seeds):
                r = train_one(
                    group_name, order, mul, mul_tab, comm_a, comm_b,
                    gt, ro, d, s, train_frac, epochs, bs, device,
                )
                runs.append(r)

            te = np.array([r["test_acc"] for r in runs])
            exact_runs = [r for r in runs if r["test_acc"] >= 99.0]
            n_exact = len(exact_runs)
            ref_runs = exact_runs if n_exact > 0 else runs

            ood_exact = {
                f"L{L}": float(np.mean([r["ood"][f"L{L}"] for r in ref_runs]))
                for L in OOD_LENGTHS
            }
            proj_ref = float(np.mean([r["diag"]["proj_op_err"] for r in ref_runs]))
            lin_ref = float(np.mean([r["diag"]["lin_op_err"] for r in ref_runs]))
            kappa_ref = float(np.mean([r["diag"]["kappa_mean"] for r in ref_runs]))
            cm1_ref = float(np.mean([r["diag"]["frac_comm_minus1"] for r in ref_runs]))
            cw3_ref = float(np.mean([r["diag"]["frac_comm_order3"] for r in ref_runs]))
            cp1_ref = float(np.mean([r["diag"]["frac_comm_plus1"] for r in ref_runs]))

            summary = {
                "group": group_name,
                "order": order,
                "d": d,
                "train_frac": train_frac,
                "epochs": epochs,
                "model": f"{gt}+{ro}",
                "params": runs[0]["params"],
                "n_seeds": n_seeds,
                "n_exact": n_exact,
                "test_mean": float(te.mean()),
                "test_std": float(te.std()),
                "test_max": float(te.max()),
                "ood_ref_mean": ood_exact,
                "proj_err_ref": proj_ref,
                "lin_err_ref": lin_ref,
                "kappa_mean_ref": kappa_ref,
                "comm_minus1_ref": cm1_ref,
                "comm_order3_ref": cw3_ref,
                "comm_plus1_ref": cp1_ref,
                "runs": runs,
            }
            all_results.append(summary)

            tag = "EXACT" if n_exact > 0 else "ALL  "
            print(
                f"  {gt:4s}+{ro:6s} | {n_exact:2d}/{n_seeds:2d} exact | "
                f"test={te.mean():5.1f}±{te.std():4.1f}% (max {te.max():5.1f}%) | "
                f"[{tag}] proj={proj_ref:.4f} lin={lin_ref:.3f} κ={kappa_ref:.3f} | "
                f"L20={ood_exact['L20']:5.1f}% L50={ood_exact['L50']:5.1f}% L100={ood_exact['L100']:5.1f}% | "
                f"m1={cm1_ref:.3f} w3={cw3_ref:.3f} p1={cp1_ref:.3f}",
                flush=True,
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {args.out} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
