"""Test whether a hardware-native 1-qubit gate ansatz (RY-RZ-RY, zero matrix_exp)
discovers the non-trivial projective double covers:
  - S_4 -> binary octahedral group 2O <= SU(2) (~75 params, 1 qubit!)
  - A_5 -> binary icosahedral group 2I <= SU(2) (~183 params, 1 qubit!)
using Born-rule overlap readout |<psi_0 | U_c^dag U_a U_b | psi_0>|^2.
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
from run_projective_scale import analyze_gpu, build_tables


def ry_batch(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2.0)
    s = torch.sin(theta / 2.0)
    zero = torch.zeros_like(c)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(torch.complex64)


def rz_batch(phi: torch.Tensor) -> torch.Tensor:
    half = 0.5 * phi
    e_neg = torch.complex(torch.cos(half), -torch.sin(half))
    e_pos = torch.complex(torch.cos(half), torch.sin(half))
    zero = torch.zeros_like(e_neg)
    row0 = torch.stack([e_neg, zero], dim=-1)
    row1 = torch.stack([zero, e_pos], dim=-1)
    return torch.stack([row0, row1], dim=-2)


class Native1QubitHomoNet(nn.Module):
    """Exact Euler-angle ZYZ / Rot gate per token on 1 qubit (no matrix_exp)."""

    def __init__(self, n_vocab: int, init_temp: float = 25.0, max_temp: float = 500.0):
        super().__init__()
        # 3 Euler angles per token: Rz(a) Ry(b) Rz(c) == qml.Rot(c, b, a)
        self.angles = nn.Parameter(torch.randn(n_vocab, 3) * 1.0)
        # Initial state |psi0> = Ry(theta0) Rz(phi0) |0>
        self.psi_angles = nn.Parameter(torch.randn(2) * 0.5)
        self.log_temp = nn.Parameter(torch.tensor(np.log(init_temp), dtype=torch.float32))
        self.max_temp = max_temp

    def get_operators_and_state(self):
        U = rz_batch(self.angles[:, 0]) @ ry_batch(self.angles[:, 1]) @ rz_batch(self.angles[:, 2])
        th = self.psi_angles[0]
        ph = self.psi_angles[1]
        v0 = torch.stack([
            torch.cos(th / 2.0).to(torch.complex64),
            torch.sin(th / 2.0) * torch.complex(torch.cos(ph), torch.sin(ph)),
        ])
        return U, v0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, v0 = self.get_operators_and_state()
        B, L = x.shape
        v = v0.unsqueeze(0).expand(B, -1)
        for pos in range(L - 1, -1, -1):
            v = torch.einsum("bij,bj->bi", M[x[:, pos]], v)
        v_c = torch.einsum("cij,j->ci", M, v0)
        ov = v @ v_c.conj().T
        temp = self.log_temp.exp().clamp(max=self.max_temp)
        return temp * (ov.real ** 2 + ov.imag ** 2)


def run_group(group_name: str, n_seeds: int = 10, epochs: int = 2500, init_temp: float = 25.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order, mul = get_group_ops(group_name)
    X_all, y_all = make_pairs(order, mul)
    mul_tab, comm_a, comm_b = build_tables(order, mul, device)

    print(f"\n=== Native 1-Qubit PQC (no matrix_exp): {group_name} (order={order}) | tau0={init_temp} ===", flush=True)
    runs = []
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
        model = Native1QubitHomoNet(order, init_temp=init_temp).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0025)
        ce = nn.CrossEntropyLoss()

        for _ in range(epochs):
            opt.zero_grad()
            loss = ce(model(X_tr), y_tr)
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            te = float((model(X_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0)
            ood = {}
            for L in (5, 20, 50, 100):
                Xl, yl = sample_length_k(order, mul, L, 400, seed=7000 + 41 * L + s)
                ood[f"L{L}"] = float(
                    (model(torch.tensor(Xl, dtype=torch.long, device=device)).argmax(dim=-1)
                     == torch.tensor(yl, dtype=torch.long, device=device)).float().mean().item() * 100.0
                )
        diag = analyze_gpu(model, mul_tab, comm_a, comm_b)
        runs.append({"seed": s, "params": n_params, "test_acc": te, "ood": ood, "diag": diag})

    te_all = np.array([r["test_acc"] for r in runs])
    exact_runs = [r for r in runs if r["test_acc"] >= 99.0]
    ref = exact_runs if exact_runs else runs
    print(
        f"  1q qml.Rot | p={runs[0]['params']:3d} | {len(exact_runs):2d}/{n_seeds} exact | "
        f"test={te_all.mean():5.1f}±{te_all.std():4.1f}% | "
        f"proj={np.mean([r['diag']['proj_op_err'] for r in ref]):.4f} | "
        f"L100={np.mean([r['ood']['L100'] for r in ref]):5.1f}% | "
        f"m1={np.mean([r['diag']['frac_comm_minus1'] for r in ref]):.3f} "
        f"p1={np.mean([r['diag']['frac_comm_plus1'] for r in ref]):.3f}",
        flush=True,
    )
    return {
        "group": group_name,
        "order": order,
        "params": runs[0]["params"],
        "n_exact": len(exact_runs),
        "n_seeds": n_seeds,
        "test_mean": float(te_all.mean()),
        "test_std": float(te_all.std()),
        "proj_err_ref": float(np.mean([r["diag"]["proj_op_err"] for r in ref])),
        "L100_ref": float(np.mean([r["ood"]["L100"] for r in ref])),
        "comm_minus1_ref": float(np.mean([r["diag"]["frac_comm_minus1"] for r in ref])),
        "comm_plus1_ref": float(np.mean([r["diag"]["frac_comm_plus1"] for r in ref])),
        "runs": runs,
    }


def main():
    t0 = time.time()
    out = [
        run_group("s4_comp", n_seeds=10, epochs=2500, init_temp=25.0),
        run_group("a5_comp", n_seeds=10, epochs=2500, init_temp=25.0),
    ]
    out_path = ROOT / "results" / "native_1q_schur.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
