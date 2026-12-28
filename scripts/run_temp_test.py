"""Fast, focused test of the inverse-temperature hypothesis for killing the
bimodal failure rate on U+born at d = d_min^proj < d_min^lin.

Hypothesis:
  On CP^{d-1}, |G| distinct group elements (24 for S_4, 60 for A_5) have
  nearest-neighbor fidelities |<v_i, v_j>|^2 near 0.88-0.96. At low initial
  temperature (tau = 10), softmax differences between neighbors are tiny,
  blurring gradients and trapping ~50% of seeds in folded basins.
  Raising initial tau (25, 50, 100) sharpens the CP^{d-1} separation gradients.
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

from quantum_homonet import get_group_ops, make_pairs, sample_length_k
from run_fix_bimodal import InitControlledUBorn
from run_projective_scale import analyze_gpu, build_tables


def run_temp_sweep(group_name: str, d: int, epochs: int, n_seeds: int, device: torch.device):
    order, mul = get_group_ops(group_name)
    X_all, y_all = make_pairs(order, mul)
    mul_tab, comm_a, comm_b = build_tables(order, mul, device)

    configs = [
        ("gauss_0.25_t10",  "gauss", 0.25,  10.0, 0.05),
        ("gauss_0.25_t25",  "gauss", 0.25,  25.0, 0.05),
        ("gauss_0.25_t50",  "gauss", 0.25,  50.0, 0.05),
        ("gauss_0.25_t100", "gauss", 0.25, 100.0, 0.05),
        ("haar_t25",        "haar",  1.00,  25.0, 0.05),
        ("haar_t50",        "haar",  1.00,  50.0, 0.05),
        ("haar_t100",       "haar",  1.00, 100.0, 0.05),
    ]

    print(f"\n=== {group_name} (order={order}) | d={d} | seeds={n_seeds} | epochs={epochs} ===", flush=True)
    out = []
    for name, mode, scale, temp, lr in configs:
        accs, proj_errs, l100s = [], [], []
        n_exact = 0
        for s in range(n_seeds):
            rng = np.random.default_rng(3000 + s)
            perm = rng.permutation(len(X_all))
            n_tr = int(round(0.50 * len(X_all)))
            X_tr = torch.tensor(X_all[perm[:n_tr]], dtype=torch.long, device=device)
            y_tr = torch.tensor(y_all[perm[:n_tr]], dtype=torch.long, device=device)
            X_te = torch.tensor(X_all[perm[n_tr:]], dtype=torch.long, device=device)
            y_te = torch.tensor(y_all[perm[n_tr:]], dtype=torch.long, device=device)

            torch.manual_seed(s)
            np.random.seed(s)
            model = InitControlledUBorn(order, d, mode, scale, temp).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
            ce = nn.CrossEntropyLoss()
            for _ in range(epochs):
                opt.zero_grad()
                loss = ce(model(X_tr), y_tr)
                loss.backward()
                opt.step()
                sched.step()

            with torch.no_grad():
                te = float((model(X_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0)
                Xl, yl = sample_length_k(order, mul, 100, 300, seed=9100 + s)
                l100 = float(
                    (model(torch.tensor(Xl, dtype=torch.long, device=device)).argmax(dim=-1)
                     == torch.tensor(yl, dtype=torch.long, device=device)).float().mean().item() * 100.0
                )
            diag = analyze_gpu(model, mul_tab, comm_a, comm_b)
            accs.append(te)
            proj_errs.append(diag["proj_op_err"])
            l100s.append(l100)
            if te >= 99.0:
                n_exact += 1

        row = {
            "group": group_name,
            "d": d,
            "config": name,
            "n_exact": n_exact,
            "n_seeds": n_seeds,
            "test_mean": float(np.mean(accs)),
            "test_std": float(np.std(accs)),
            "proj_mean": float(np.mean(proj_errs)),
            "l100_mean": float(np.mean(l100s)),
            "all_test": [float(a) for a in accs],
        }
        out.append(row)
        print(
            f"  {name:16s} | {n_exact:2d}/{n_seeds:2d} exact | "
            f"test={np.mean(accs):5.1f}±{np.std(accs):4.1f}% | "
            f"proj={np.mean(proj_errs):.4f} | L100={np.mean(l100s):5.1f}%",
            flush=True,
        )
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    all_out = []
    all_out.extend(run_temp_sweep("s4_comp", 2, epochs=2000, n_seeds=10, device=device))
    all_out.extend(run_temp_sweep("a5_comp", 2, epochs=2000, n_seeds=10, device=device))
    out_path = ROOT / "results" / "temp_crystallization.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
