"""Test whether Born-rule readout discovers non-trivial projective
representations PU(d) = U(d)/U(1) and breaks the linear dimension barrier
d_min^{proj} < d_min^{lin}.

Key theoretical predictions:
  - S_4 (order 24, H^2 = Z_2): d_min^{lin} = 3, d_min^{proj} = 2 (binary octahedral 2O <= SU(2)).
  - A_5 (order 60, H^2 = Z_2): d_min^{lin} = 3, d_min^{proj} = 2 (binary icosahedral 2I <= SU(2)).

Gauge-invariant cocycle proof:
  For any commuting pair (a, b) with ab = ba,
      gamma(a, b) = (1/d) Tr(U_a U_b U_a^dag U_b^dag)
  is invariant under BOTH basis changes U_g -> P U_g P^dag and phase
  redefinitions U_g -> lambda(g) U_g.
    - Linear (or coboundary-trivial projective) rep: gamma(a, b) = +1 for all ab = ba.
    - Non-trivial projective rep in SU(2) (2O, 2I): gamma(a, b) = -1 on V_4 involution pairs.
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

from quantum_homonet import get_group_ops, make_pairs, sample_length_k


class FlexibleGroupRepNet(nn.Module):
    """Extends GroupRepNet to include complex GL_C(d) and higher max temperature."""

    def __init__(self, n_vocab: int, d: int, group_type: str, readout: str, max_temp: float = 500.0):
        super().__init__()
        self.n_vocab = n_vocab
        self.d = d
        self.group_type = group_type
        self.readout = readout
        self.max_temp = max_temp

        if group_type == "GL":
            self.mats = nn.Parameter(
                torch.randn(n_vocab, d, d) * (0.3 / np.sqrt(d)) + torch.eye(d).unsqueeze(0)
            )
            self.v0 = nn.Parameter(torch.randn(d))
            self.log_temp = nn.Parameter(torch.tensor(np.log(5.0), dtype=torch.float32))
        elif group_type == "GL_C":
            self.mats_re = nn.Parameter(
                torch.randn(n_vocab, d, d) * (0.3 / np.sqrt(d)) + torch.eye(d).unsqueeze(0)
            )
            self.mats_im = nn.Parameter(torch.randn(n_vocab, d, d) * (0.3 / np.sqrt(d)))
            self.v0_re = nn.Parameter(torch.randn(d))
            self.v0_im = nn.Parameter(torch.randn(d))
            self.log_temp = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        elif group_type == "SO":
            self.gen = nn.Parameter(torch.randn(n_vocab, d, d) * 0.25)
            self.v0 = nn.Parameter(torch.randn(d))
            self.log_temp = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        elif group_type == "U":
            self.real_gen = nn.Parameter(torch.randn(n_vocab, d, d) * 0.25)
            self.imag_gen = nn.Parameter(torch.randn(n_vocab, d, d) * 0.25)
            self.v0_re = nn.Parameter(torch.randn(d))
            self.v0_im = nn.Parameter(torch.randn(d))
            self.log_temp = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
        else:
            raise ValueError(f"Unknown group_type: {group_type}")

    @property
    def is_complex(self) -> bool:
        return self.group_type in ("U", "GL_C")

    def get_operators_and_state(self):
        if self.group_type == "GL":
            return self.mats, self.v0 / self.v0.norm().clamp(min=1e-6)
        if self.group_type == "GL_C":
            M = torch.complex(self.mats_re, self.mats_im)
            v0 = torch.complex(self.v0_re, self.v0_im)
            return M, v0 / v0.norm().clamp(min=1e-6)
        if self.group_type == "SO":
            K = 0.5 * (self.gen - self.gen.transpose(-1, -2))
            return torch.matrix_exp(K), self.v0 / self.v0.norm().clamp(min=1e-6)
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

        if self.is_complex:
            ov = v @ v_c.conj().T
            scores = (ov.real ** 2 + ov.imag ** 2) if self.readout == "born" else ov.real
        else:
            ov = v @ v_c.T
            scores = (ov ** 2) if self.readout == "born" else ov
        return temp * scores


@torch.no_grad()
def analyze_projective(model: FlexibleGroupRepNet, order: int, mul) -> dict:
    """Measure linear vs projective homomorphism error and gauge-invariant commutators."""
    M, v0 = model.get_operators_and_state()
    M_np = M.detach().cpu().numpy().astype(np.complex128)
    v0_np = v0.detach().cpu().numpy().astype(np.complex128)
    d = M_np.shape[-1]

    # Pairwise homomorphism error: linear vs phase-aligned projective
    lin_errs = []
    proj_errs = []
    orbit_lin_errs = []
    orbit_proj_errs = []
    cocycle_phases = []

    for a in range(order):
        Ma = M_np[a]
        for b in range(order):
            ab = mul(a, b)
            Mab = M_np[ab]
            prod = Ma @ M_np[b]

            # Linear operator error
            lin_errs.append(np.linalg.norm(prod - Mab, "fro") / np.sqrt(d))

            # Projective (phase-aligned) operator error
            inner = np.vdot(Mab, prod)  # Tr(Mab^dag prod)
            phase = inner / abs(inner) if abs(inner) > 1e-12 else 1.0
            proj_errs.append(np.linalg.norm(prod - phase * Mab, "fro") / np.sqrt(d))
            cocycle_phases.append(float(np.angle(phase)))

            # Orbit errors
            v_prod = prod @ v0_np
            v_ab = Mab @ v0_np
            orbit_lin_errs.append(np.linalg.norm(v_prod - v_ab))
            ov = np.vdot(v_ab, v_prod)
            ph_v = ov / abs(ov) if abs(ov) > 1e-12 else 1.0
            orbit_proj_errs.append(np.linalg.norm(v_prod - ph_v * v_ab))

    # Gauge-invariant commutator on commuting pairs (ab == ba, a != b)
    comm_vals = []
    comm_angles = []
    for a in range(order):
        Ma = M_np[a]
        try:
            Ma_inv = np.linalg.inv(Ma)
        except np.linalg.LinAlgError:
            Ma_inv = np.linalg.pinv(Ma)
        for b in range(a + 1, order):
            if mul(a, b) == mul(b, a):
                Mb = M_np[b]
                try:
                    Mb_inv = np.linalg.inv(Mb)
                except np.linalg.LinAlgError:
                    Mb_inv = np.linalg.pinv(Mb)
                C = Ma @ Mb @ Ma_inv @ Mb_inv
                g = np.trace(C) / d
                comm_vals.append(g)
                comm_angles.append(float(np.angle(g)))

    # Fraction of commuting pairs with commutator near -1 (phase ~ pi) vs +1 (phase ~ 0)
    comm_vals_arr = np.array(comm_vals)
    frac_minus_one = float(np.mean(np.abs(comm_vals_arr + 1.0) < 0.25)) if len(comm_vals) else 0.0
    frac_plus_one = float(np.mean(np.abs(comm_vals_arr - 1.0) < 0.25)) if len(comm_vals) else 0.0
    min_real_comm = float(np.min(comm_vals_arr.real)) if len(comm_vals) else 1.0

    # Also check for order-3 phases (for A_6 triple cover later!)
    w3 = np.exp(2j * np.pi / 3.0)
    w3c = np.exp(-2j * np.pi / 3.0)
    frac_order3 = float(
        np.mean((np.abs(comm_vals_arr - w3) < 0.25) | (np.abs(comm_vals_arr - w3c) < 0.25))
    ) if len(comm_vals) else 0.0

    # Distinct projective rays count (how many unique [M_c v0] in CP^{d-1})
    rays = np.stack([M_np[c] @ v0_np for c in range(order)], axis=0)
    rays = rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    fid = np.abs(rays @ rays.conj().T) ** 2
    np.fill_diagonal(fid, 0.0)
    max_offdiag_fid = float(np.max(fid))

    return {
        "lin_op_err": float(np.mean(lin_errs)),
        "proj_op_err": float(np.mean(proj_errs)),
        "orbit_lin_err": float(np.mean(orbit_lin_errs)),
        "orbit_proj_err": float(np.mean(orbit_proj_errs)),
        "n_comm_pairs": len(comm_vals),
        "frac_comm_minus1": frac_minus_one,
        "frac_comm_plus1": frac_plus_one,
        "frac_comm_order3": frac_order3,
        "min_real_comm": min_real_comm,
        "max_offdiag_ray_fid": max_offdiag_fid,
    }


def train_one(
    group_name: str,
    group_type: str,
    readout: str,
    d: int,
    seed: int,
    train_frac: float,
    epochs: int,
    device: torch.device,
    max_temp: float = 500.0,
) -> dict:
    order, mul = get_group_ops(group_name)
    X_all, y_all = make_pairs(order, mul)

    rng = np.random.default_rng(1000 + seed)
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
        opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.02)

    ce = nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ce(model(X_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = float((model(X_tr).argmax(dim=-1) == y_tr).float().mean().item() * 100.0)
        te_acc = float((model(X_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0)

        ood = {}
        for L in (3, 4, 5, 10, 20):
            Xl, yl = sample_length_k(order, mul, L, 400, seed=5000 + 31 * L + seed)
            Xl_t = torch.tensor(Xl, dtype=torch.long, device=device)
            yl_t = torch.tensor(yl, dtype=torch.long, device=device)
            ood[f"L{L}"] = float((model(Xl_t).argmax(dim=-1) == yl_t).float().mean().item() * 100.0)

    diag = analyze_projective(model, order, mul)
    return {
        "seed": seed,
        "params": n_params,
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "ood": ood,
        "diag": diag,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--train-frac", type=float, default=0.50)
    parser.add_argument("--max-temp", type=float, default=500.0)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "projective_discovery.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | seeds={args.seeds} | epochs={args.epochs} | train_frac={args.train_frac}")

    # Test strict linear dimension barrier d=2 on S_4 and A_5 (both d_min^lin=3, d_min^proj=2)
    configs = [
        ("s4_comp", 2),
        ("a5_comp", 2),
    ]
    models = [
        ("SO", "linear"),
        ("GL", "linear"),
        ("GL", "born"),
        ("GL_C", "born"),
        ("U", "linear"),
        ("U", "born"),
    ]

    all_results = []
    t0 = time.time()
    for group_name, d in configs:
        print(f"\n=== {group_name} | d={d} ===")
        for gt, ro in models:
            runs = []
            for s in range(args.seeds):
                r = train_one(
                    group_name, gt, ro, d, s, args.train_frac, args.epochs, device, args.max_temp
                )
                runs.append(r)

            te = [r["test_acc"] for r in runs]
            exact = sum(1 for x in te if x >= 99.0)
            l5 = [r["ood"]["L5"] for r in runs]
            l20 = [r["ood"]["L20"] for r in runs]
            lin_err = np.mean([r["diag"]["lin_op_err"] for r in runs])
            proj_err = np.mean([r["diag"]["proj_op_err"] for r in runs])
            fm1 = np.mean([r["diag"]["frac_comm_minus1"] for r in runs])
            fp1 = np.mean([r["diag"]["frac_comm_plus1"] for r in runs])
            min_rc = np.min([r["diag"]["min_real_comm"] for r in runs])
            max_fid = np.mean([r["diag"]["max_offdiag_ray_fid"] for r in runs])

            summary = {
                "group": group_name,
                "d": d,
                "model": f"{gt}+{ro}",
                "params": runs[0]["params"],
                "test_mean": float(np.mean(te)),
                "test_std": float(np.std(te)),
                "test_max": float(np.max(te)),
                "exact": exact,
                "n_seeds": args.seeds,
                "L5_mean": float(np.mean(l5)),
                "L20_mean": float(np.mean(l20)),
                "lin_op_err": float(lin_err),
                "proj_op_err": float(proj_err),
                "frac_comm_minus1": float(fm1),
                "frac_comm_plus1": float(fp1),
                "min_real_comm": float(min_rc),
                "max_offdiag_ray_fid": float(max_fid),
                "runs": runs,
            }
            all_results.append(summary)
            print(
                f"  {gt:4s}+{ro:6s} | p={runs[0]['params']:4d} | "
                f"test={np.mean(te):5.1f}±{np.std(te):4.1f}% (max {np.max(te):5.1f}%, {exact}/{args.seeds} exact) | "
                f"L5={np.mean(l5):5.1f}% L20={np.mean(l20):5.1f}% | "
                f"lin={lin_err:.3f} proj={proj_err:.3f} | "
                f"comm(-1)={fm1:.2f} comm(+1)={fp1:.2f} minRe={min_rc:+.2f}"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
