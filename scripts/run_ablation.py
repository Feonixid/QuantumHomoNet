"""
Step 1 + Step 2: Mechanism Ablation & Dimension Sweep (10 seeds)

Isolates the exact source of QuantumHomoNet's generalization advantage:
  1. GL(d) + linear   : unconstrained real matrices, Re<v_c, v_ab>
  2. SO(d) + linear   : real orthogonal exp(A - A^T), <v_c, v_ab>
  3. SO(d) + Born     : real orthogonal exp(A - A^T), |<v_c, v_ab>|^2
  4. U(d)  + linear   : complex unitary exp(i H),     Re<psi_c | psi_ab>
  5. U(d)  + Born     : complex unitary exp(i H),     |<psi_c | psi_ab>|^2  (QuantumHomoNet)

Sweeps Hilbert/representation dimension d in {2, 3, 4, 6, 8} across:
  - z11_add (Abelian,     |G|=11)
  - d6_comp (non-Abelian, |G|=12)
  - s4_comp (non-Abelian, |G|=24)

Saves structured JSON to results/ablation_step12.json for plotting & LaTeX tables.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def make_z11():
    p = 11
    X = [(a, b) for a in range(p) for b in range(p)]
    y = [(a + b) % p for a, b in X]
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), p


def make_d6():
    elems = [(k, m) for m in range(2) for k in range(6)]
    idx = {e: i for i, e in enumerate(elems)}
    X, y = [], []
    for i, (k1, m1) in enumerate(elems):
        for j, (k2, m2) in enumerate(elems):
            k_new = (k1 + (k2 if m1 == 0 else -k2)) % 6
            m_new = m1 ^ m2
            X.append((i, j))
            y.append(idx[(k_new, m_new)])
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), 12


def make_s4():
    perms = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(perms)}
    X, y = [], []
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            prod = tuple(a[b[k]] for k in range(4))
            X.append((i, j))
            y.append(idx[prod])
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), 24


def load_group(name: str):
    if name == "z11_add":
        return make_z11()
    if name == "d6_comp":
        return make_d6()
    if name == "s4_comp":
        return make_s4()
    raise ValueError(f"Unknown group: {name}")


# ---------------------------------------------------------------------------
# Unified Weight-Tied Composition Model
# ---------------------------------------------------------------------------

class GroupRepNet(nn.Module):
    def __init__(self, n_vocab: int, d: int, group_type: str, readout: str):
        super().__init__()
        self.n_vocab = n_vocab
        self.d = d
        self.group_type = group_type  # "GL", "SO", "U"
        self.readout = readout        # "linear", "born"

        if group_type == "GL":
            self.mats = nn.Parameter(
                torch.randn(n_vocab, d, d) * (0.3 / np.sqrt(d)) + torch.eye(d).unsqueeze(0)
            )
            self.v0 = nn.Parameter(torch.randn(d))
            self.log_temp = nn.Parameter(torch.tensor(np.log(5.0), dtype=torch.float32))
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

    def _get_mats_and_state(self):
        if self.group_type == "GL":
            v0 = self.v0 / self.v0.norm().clamp(min=1e-6)
            return self.mats, v0
        if self.group_type == "SO":
            K = 0.5 * (self.gen - self.gen.transpose(-1, -2))  # skew-symmetric
            M = torch.matrix_exp(K)  # exact orthogonal in SO(d)
            v0 = self.v0 / self.v0.norm().clamp(min=1e-6)
            return M, v0
        H_re = 0.5 * (self.real_gen + self.real_gen.transpose(-1, -2))
        H_im = 0.5 * (self.imag_gen - self.imag_gen.transpose(-1, -2))
        H = torch.complex(H_re, H_im)
        M = torch.matrix_exp(1j * H)  # exact unitary in U(d)
        v0 = torch.complex(self.v0_re, self.v0_im)
        v0 = v0 / v0.norm().clamp(min=1e-6)
        return M, v0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, v0 = self._get_mats_and_state()
        M_a = M[x[:, 0]]
        M_b = M[x[:, 1]]
        v_b = torch.einsum("bij,j->bi", M_b, v0)
        v_ab = torch.einsum("bij,bj->bi", M_a, v_b)
        v_c = torch.einsum("cij,j->ci", M, v0)
        temp = self.log_temp.exp().clamp(max=100.0)

        if self.group_type == "U":
            overlaps = v_ab @ v_c.conj().T
            if self.readout == "born":
                scores = overlaps.real ** 2 + overlaps.imag ** 2
            else:
                scores = overlaps.real
        else:
            overlaps = v_ab @ v_c.T
            if self.readout == "born":
                scores = overlaps ** 2
            else:
                scores = overlaps
        return temp * scores


def train_and_eval(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int,
    lr: float,
    wd: float,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X_tr), y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tr = (model(X_tr).argmax(dim=1) == y_tr).float().mean().item()
        te = (model(X_te).argmax(dim=1) == y_te).float().mean().item()
    return tr * 100.0, te * 100.0


def run_config(X, y, n_vocab, d, group_type, readout, train_frac, seeds, epochs, device):
    lr = 0.03 if group_type == "GL" else 0.05
    wd = 0.02 if group_type == "GL" else 0.0
    n_tr = int(len(X) * train_frac)
    trs, tes = [], []
    n_params = 0
    t0 = time.time()
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        perm = np.random.default_rng(s).permutation(len(X))
        X_tr = torch.tensor(X[perm[:n_tr]], device=device)
        y_tr = torch.tensor(y[perm[:n_tr]], device=device)
        X_te = torch.tensor(X[perm[n_tr:]], device=device)
        y_te = torch.tensor(y[perm[n_tr:]], device=device)
        model = GroupRepNet(n_vocab, d, group_type, readout).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        tr, te = train_and_eval(model, X_tr, y_tr, X_te, y_te, epochs, lr, wd)
        trs.append(tr)
        tes.append(te)
    elapsed = time.time() - t0
    exact = int(sum(1 for v in tes if v >= 99.5))
    return {
        "group_type": group_type,
        "readout": readout,
        "d": d,
        "params": n_params,
        "train_mean": float(np.mean(trs)),
        "test_mean": float(np.mean(tes)),
        "test_std": float(np.std(tes)),
        "test_max": float(np.max(tes)),
        "exact_count": exact,
        "n_seeds": len(seeds),
        "all_test": [float(v) for v in tes],
        "time_s": float(elapsed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["z11_add", "d6_comp", "s4_comp"])
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 3, 4, 6, 8])
    parser.add_argument("--train-frac", type=float, default=0.50)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--out", type=str, default="/mnt/c/Users/User/Desktop/QNN/results/ablation_step12.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = list(range(args.seeds))
    variants = [
        ("GL", "linear"),
        ("SO", "linear"),
        ("SO", "born"),
        ("U", "linear"),
        ("U", "born"),
    ]

    all_results = {
        "meta": {
            "device": device,
            "train_frac": args.train_frac,
            "n_seeds": args.seeds,
            "epochs": args.epochs,
            "dims": args.dims,
        },
        "groups": {},
    }

    print(f"Device: {device} | train_frac={args.train_frac} | seeds={args.seeds} | epochs={args.epochs}", flush=True)

    for g in args.groups:
        X, y, n_vocab = load_group(g)
        all_results["groups"][g] = []
        print(f"\n=== Group: {g} | n={len(X)} | classes={n_vocab} | chance={100/n_vocab:.1f}% ===", flush=True)
        print(f"{'Variant':<16} {'d':>3} {'Params':>7} {'Train%':>8} {'Test% (mean±std)':>19} {'Max%':>7} {'Exact':>6} {'Time':>6}", flush=True)
        print("-" * 82, flush=True)

        for d in args.dims:
            for gtype, readout in variants:
                res = run_config(X, y, n_vocab, d, gtype, readout, args.train_frac, seeds, args.epochs, device)
                all_results["groups"][g].append(res)
                tag = f"{gtype}+{readout}"
                print(
                    f"{tag:<16} {d:>3} {res['params']:>7} {res['train_mean']:>7.1f}% "
                    f"{res['test_mean']:>9.1f}% ± {res['test_std']:>4.1f}% {res['test_max']:>6.1f}% "
                    f"{res['exact_count']:>2}/{res['n_seeds']} {res['time_s']:>5.1f}s",
                    flush=True,
                )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
