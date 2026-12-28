"""Two decisive follow-up checks on A_6 (order 360, 129,600 pairs, 25% train / 97,200 test):
  1. d=3, epochs=1200 (U+born vs GL_C+born): check whether U+born drops
     proj_op_err from 0.05 -> <0.005 and hits ~100% at L=100.
  2. d=5 (= d_min^{lin}, SO+linear vs U+born): compare minimal projective
     dimension (d=3, 3.A_6) against minimal linear dimension (d=5, A_6).
"""

from __future__ import annotations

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

from quantum_homonet import make_pairs, sample_length_k
from run_a6_valentiner import get_a6
from run_projective_discovery import FlexibleGroupRepNet
from run_projective_scale import analyze_gpu, build_tables

OOD_LENGTHS = (5, 20, 50, 100)


def train_a6_run(order, mul, mul_tab, comm_a, comm_b, gt, ro, d, seed, epochs, bs, device):
    X_all, y_all = make_pairs(order, mul)
    rng = np.random.default_rng(3000 + seed)
    perm = rng.permutation(len(X_all))
    n_tr = int(round(0.25 * len(X_all)))
    X_tr = torch.tensor(X_all[perm[:n_tr]], dtype=torch.long, device=device)
    y_tr = torch.tensor(y_all[perm[:n_tr]], dtype=torch.long, device=device)
    X_te = torch.tensor(X_all[perm[n_tr:]], dtype=torch.long, device=device)
    y_te = torch.tensor(y_all[perm[n_tr:]], dtype=torch.long, device=device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FlexibleGroupRepNet(order, d, gt, ro, max_temp=500.0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    lr0, wd = (0.05, 0.0) if gt in ("SO", "U") else (0.03, 0.02)
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr0 * 0.02)
    ce = nn.CrossEntropyLoss()

    n = len(X_tr)
    t0 = time.time()
    for _ in range(epochs):
        order_idx = torch.randperm(n, device=device)
        for start in range(0, n, bs):
            bi = order_idx[start : start + bs]
            opt.zero_grad()
            loss = ce(model(X_tr[bi]), y_tr[bi])
            loss.backward()
            opt.step()
        sched.step()
    elapsed = time.time() - t0

    with torch.no_grad():
        te_c = 0
        for start in range(0, len(X_te), 8192):
            te_c += int((model(X_te[start : start + 8192]).argmax(dim=-1) == y_te[start : start + 8192]).sum().item())
        te_acc = 100.0 * te_c / len(X_te)

        ood = {}
        for L in OOD_LENGTHS:
            Xl, yl = sample_length_k(order, mul, L, 400, seed=7000 + 41 * L + seed)
            ood[f"L{L}"] = float(
                (model(torch.tensor(Xl, dtype=torch.long, device=device)).argmax(dim=-1)
                 == torch.tensor(yl, dtype=torch.long, device=device)).float().mean().item() * 100.0
            )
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order, mul = get_a6()
    mul_tab, comm_a, comm_b = build_tables(order, mul, device)

    # Test seed=1 (which crystallized at 600ep) plus seeds 0, 2 for 1200ep on d=3,
    # and seeds 0, 1, 2 for 600ep on d=5 (= d_min^lin)
    plan = [
        ("U", "born", 3, 1200, [0, 1, 2]),
        ("GL_C", "born", 3, 1200, [0, 1, 2]),
        ("SO", "linear", 5, 600, [0, 1, 2]),
        ("U", "born", 5, 600, [0, 1, 2]),
    ]

    results = []
    t_all = time.time()
    for gt, ro, d, epochs, seeds in plan:
        print(f"\n=== A_6 | {gt}+{ro} | d={d} | epochs={epochs} ===", flush=True)
        runs = []
        for s in seeds:
            r = train_a6_run(order, mul, mul_tab, comm_a, comm_b, gt, ro, d, s, epochs, 4096, device)
            runs.append(r)
            dg = r["diag"]
            print(
                f"  s={s} | p={r['params']:5d} | test={r['test_acc']:6.2f}% | "
                f"L5={r['ood']['L5']:5.1f}% L20={r['ood']['L20']:5.1f}% "
                f"L50={r['ood']['L50']:5.1f}% L100={r['ood']['L100']:5.1f}% | "
                f"proj={dg['proj_op_err']:.4f} lin={dg['lin_op_err']:.3f} κ={dg['kappa_mean']:.3f} | "
                f"w3={dg['frac_comm_order3']:.3f} p1={dg['frac_comm_plus1']:.3f} ({r['time_s']:.1f}s)",
                flush=True,
            )
        results.append({"model": f"{gt}+{ro}", "d": d, "epochs": epochs, "runs": runs})

    out_path = ROOT / "results" / "a6_long_and_d5.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
