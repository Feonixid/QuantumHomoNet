"""Diagnose and fix the bimodal seed failure (~40-50% exact) on U+born
at d = d_min^proj < d_min^lin (S_4 d=2 and A_5 d=2).

Hypothesis:
  Initializing Hermitian generators H_k ~ N(0, 0.25^2) clusters all initial
  unitaries U_k = exp(i H_k) in a small ball near the identity I_d on SU(d).
  Tokens must push apart around the whole Bloch sphere / projective space,
  trapping ~50% of seeds in folded/collapsed local minima.
  Larger generator scale (approaching Haar-uniform on U(d)) spreads initial
  operators globally while remaining 100% zero-leakage random.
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


class InitControlledUBorn(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        d: int,
        init_mode: str = "gauss",
        gen_scale: float = 0.25,
        init_temp: float = 10.0,
        max_temp: float = 500.0,
    ):
        super().__init__()
        self.d = d
        self.max_temp = max_temp

        if init_mode == "gauss":
            re = torch.randn(n_vocab, d, d) * gen_scale
            im = torch.randn(n_vocab, d, d) * gen_scale
        elif init_mode == "haar":
            # Random Haar unitary U = exp(iH) -> recover H via eigendecomposition
            # (still 100% unstructured random, zero group information)
            re_list, im_list = [], []
            for _ in range(n_vocab):
                Z = (torch.randn(d, d) + 1j * torch.randn(d, d)) / np.sqrt(2.0)
                Q, R = torch.linalg.qr(Z)
                diag = torch.diagonal(R)
                ph = diag / diag.abs().clamp(min=1e-12)
                U = Q * ph.unsqueeze(0)
                evals, evecs = torch.linalg.eig(U)
                angles = torch.angle(evals)
                H = evecs @ torch.diag(angles.to(torch.complex64)) @ evecs.conj().T
                H = 0.5 * (H + H.conj().T)
                re_list.append(H.real)
                im_list.append(H.imag)
            re = torch.stack(re_list, dim=0)
            im = torch.stack(im_list, dim=0)
        else:
            raise ValueError(init_mode)

        self.real_gen = nn.Parameter(re)
        self.imag_gen = nn.Parameter(im)
        self.v0_re = nn.Parameter(torch.randn(d))
        self.v0_im = nn.Parameter(torch.randn(d))
        self.log_temp = nn.Parameter(torch.tensor(np.log(init_temp), dtype=torch.float32))

    def get_operators_and_state(self):
        H_re = 0.5 * (self.real_gen + self.real_gen.transpose(-1, -2))
        H_im = 0.5 * (self.imag_gen - self.imag_gen.transpose(-1, -2))
        v0 = torch.complex(self.v0_re, self.v0_im)
        return torch.matrix_exp(1j * torch.complex(H_re, H_im)), v0 / v0.norm().clamp(min=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, v0 = self.get_operators_and_state()
        B, L = x.shape
        v = v0.unsqueeze(0).expand(B, -1)
        for pos in range(L - 1, -1, -1):
            v = torch.einsum("bij,bj->bi", M[x[:, pos]], v)
        v_c = torch.einsum("cij,j->ci", M, v0)
        temp = self.log_temp.exp().clamp(max=self.max_temp)
        ov = v @ v_c.conj().T
        return temp * (ov.real ** 2 + ov.imag ** 2)


def run_sweep(group_name: str, d: int, epochs: int, n_seeds: int, device: torch.device):
    order, mul = get_group_ops(group_name)
    X_all, y_all = make_pairs(order, mul)
    mul_tab, comm_a, comm_b = build_tables(order, mul, device)

    configs = [
        ("gauss_0.25_t10", "gauss", 0.25, 10.0, 0.05),
        ("gauss_1.00_t10", "gauss", 1.00, 10.0, 0.05),
        ("gauss_2.00_t10", "gauss", 2.00, 10.0, 0.05),
        ("haar_t10",       "haar",  1.00, 10.0, 0.05),
        ("haar_t25",       "haar",  1.00, 25.0, 0.05),
        ("haar_t10_lr02",  "haar",  1.00, 10.0, 0.02),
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
    all_out.extend(run_sweep("s4_comp", 2, epochs=2500, n_seeds=10, device=device))
    all_out.extend(run_sweep("a5_comp", 2, epochs=2500, n_seeds=10, device=device))
    out_path = ROOT / "results" / "bimodal_fix.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
