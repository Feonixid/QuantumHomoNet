"""
OOD Length Generalization Benchmark (Train ONLY on L=2, Test on L=2, 3, 4)

A decisive test of true algebraic discovery AND norm-preservation:
  - Every model is trained ONLY on 50% of length-2 pairs (a, b) -> a o b.
  - It NEVER sees a single triple (L=3) or quadruple (L=4) during training.
  - At test time we compose the learned operators sequentially:
        v_{a_1 ... a_L} = M_{a_1} M_{a_2} ... M_{a_L} v_0
    and compare against M_c v_0.

Because U(d) and SO(d) are strictly norm-preserving, multi-step compositions
remain stable on the unit sphere, whereas unconstrained GL(d) suffers
exponential norm drift as L grows.
"""

from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Group Definitions & Multi-Length Samplers
# ---------------------------------------------------------------------------

def get_group_ops(name: str):
    if name == "z11_add":
        n = 11
        mul = lambda a, b: (a + b) % n
        return n, mul
    if name == "d6_comp":
        elems = [(k, m) for m in range(2) for k in range(6)]
        idx = {e: i for i, e in enumerate(elems)}
        def mul(a, b):
            k1, m1 = elems[a]
            k2, m2 = elems[b]
            return idx[((k1 + (k2 if m1 == 0 else -k2)) % 6, m1 ^ m2)]
        return 12, mul
    if name == "s4_comp":
        perms = list(itertools.permutations(range(4)))
        idx = {p: i for i, p in enumerate(perms)}
        def mul(a, b):
            pa, pb = perms[a], perms[b]
            return idx[tuple(pa[pb[k]] for k in range(4))]
        return 24, mul
    raise ValueError(f"Unknown group: {name}")


def make_pairs(n: int, mul):
    X = [(a, b) for a in range(n) for b in range(n)]
    y = [mul(a, b) for a, b in X]
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64)


def sample_length_k(n: int, mul, length: int, n_samples: int, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, n, size=(n_samples, length), dtype=np.int64)
    y = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        # Right-to-left composition matching M_{a_0} M_{a_1} ... M_{a_{L-1}} v_0
        acc = int(X[i, -1])
        for pos in range(length - 2, -1, -1):
            acc = mul(int(X[i, pos]), acc)
        y[i] = acc
    return X, y


# ---------------------------------------------------------------------------
# Unified Weight-Tied Composition Model (arbitrary sequence length L)
# ---------------------------------------------------------------------------

class GroupRepNet(nn.Module):
    def __init__(self, n_vocab: int, d: int, group_type: str, readout: str):
        super().__init__()
        self.n_vocab = n_vocab
        self.d = d
        self.group_type = group_type
        self.readout = readout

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
            raise ValueError(group_type)

    def _get_mats_and_state(self):
        if self.group_type == "GL":
            v0 = self.v0 / self.v0.norm().clamp(min=1e-6)
            return self.mats, v0
        if self.group_type == "SO":
            K = 0.5 * (self.gen - self.gen.transpose(-1, -2))
            M = torch.matrix_exp(K)
            v0 = self.v0 / self.v0.norm().clamp(min=1e-6)
            return M, v0
        H_re = 0.5 * (self.real_gen + self.real_gen.transpose(-1, -2))
        H_im = 0.5 * (self.imag_gen - self.imag_gen.transpose(-1, -2))
        M = torch.matrix_exp(1j * torch.complex(H_re, H_im))
        v0 = torch.complex(self.v0_re, self.v0_im)
        v0 = v0 / v0.norm().clamp(min=1e-6)
        return M, v0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, v0 = self._get_mats_and_state()
        B, L = x.shape
        v = v0.unsqueeze(0).expand(B, -1)
        # Right-to-left application: M_{x[:,0]} ... M_{x[:,L-1]} v0
        for pos in range(L - 1, -1, -1):
            M_pos = M[x[:, pos]]
            v = torch.einsum("bij,bj->bi", M_pos, v)
        v_c = torch.einsum("cij,j->ci", M, v0)
        temp = self.log_temp.exp().clamp(max=100.0)

        if self.group_type == "U":
            overlaps = v @ v_c.conj().T
            scores = (overlaps.real ** 2 + overlaps.imag ** 2) if self.readout == "born" else overlaps.real
        else:
            overlaps = v @ v_c.T
            scores = (overlaps ** 2) if self.readout == "born" else overlaps
        return temp * scores


def run_eval(group: str, configs: list[tuple[str, str, int]], seeds: list[int], epochs: int, device: str):
    n_vocab, mul = get_group_ops(group)
    X_all, y_all = make_pairs(n_vocab, mul)
    X3, y3 = sample_length_k(n_vocab, mul, 3, 400, seed=101)
    X4, y4 = sample_length_k(n_vocab, mul, 4, 400, seed=202)
    X5, y5 = sample_length_k(n_vocab, mul, 5, 400, seed=303)

    X3_t = torch.tensor(X3, device=device)
    y3_t = torch.tensor(y3, device=device)
    X4_t = torch.tensor(X4, device=device)
    y4_t = torch.tensor(y4, device=device)
    X5_t = torch.tensor(X5, device=device)
    y5_t = torch.tensor(y5, device=device)

    n_tr = int(len(X_all) * 0.50)
    print(f"\n=== OOD Length Gen: {group} | L=2 train={n_tr} | L=3,4,5 n=400 each ===", flush=True)
    print(f"{'Model':<18} {'d':>2} {'L=2 test%':>12} {'L=3 OOD%':>12} {'L=4 OOD%':>12} {'L=5 OOD%':>12} {'Time':>6}", flush=True)
    print("-" * 80, flush=True)

    rows = []
    for gtype, readout, d in configs:
        t0 = time.time()
        lr = 0.03 if gtype == "GL" else 0.05
        wd = 0.02 if gtype == "GL" else 0.0
        a2, a3, a4, a5 = [], [], [], []

        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            perm = np.random.default_rng(s).permutation(len(X_all))
            X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
            y_tr = torch.tensor(y_all[perm[:n_tr]], device=device)
            X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
            y_te = torch.tensor(y_all[perm[n_tr:]], device=device)

            model = GroupRepNet(n_vocab, d, gtype, readout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            for _ in range(epochs):
                opt.zero_grad()
                F.cross_entropy(model(X_tr), y_tr).backward()
                opt.step()

            with torch.no_grad():
                a2.append((model(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0)
                a3.append((model(X3_t).argmax(dim=1) == y3_t).float().mean().item() * 100.0)
                a4.append((model(X4_t).argmax(dim=1) == y4_t).float().mean().item() * 100.0)
                a5.append((model(X5_t).argmax(dim=1) == y5_t).float().mean().item() * 100.0)

        elapsed = time.time() - t0
        tag = f"{gtype}+{readout}"
        print(
            f"{tag:<18} {d:>2} {np.mean(a2):>7.1f}±{np.std(a2):>4.1f} "
            f"{np.mean(a3):>7.1f}±{np.std(a3):>4.1f} "
            f"{np.mean(a4):>7.1f}±{np.std(a4):>4.1f} "
            f"{np.mean(a5):>7.1f}±{np.std(a5):>4.1f} {elapsed:>5.1f}s",
            flush=True,
        )
        rows.append({
            "model": tag,
            "group_type": gtype,
            "readout": readout,
            "d": d,
            "L2_mean": float(np.mean(a2)), "L2_std": float(np.std(a2)),
            "L3_mean": float(np.mean(a3)), "L3_std": float(np.std(a3)),
            "L4_mean": float(np.mean(a4)), "L4_std": float(np.std(a4)),
            "L5_mean": float(np.mean(a5)), "L5_std": float(np.std(a5)),
        })
    return rows


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = list(range(5))
    epochs = 1200

    # Test best compact dims AND over-parameterized d=8
    configs_by_group = {
        "z11_add": [("GL", "linear", 2), ("SO", "linear", 2), ("U", "born", 2),
                    ("GL", "linear", 8), ("SO", "linear", 8), ("U", "linear", 8)],
        "d6_comp": [("GL", "linear", 3), ("SO", "linear", 3), ("U", "linear", 3),
                    ("GL", "linear", 8), ("SO", "linear", 8), ("U", "linear", 8)],
        "s4_comp": [("GL", "linear", 3), ("SO", "linear", 3), ("U", "born", 3),
                    ("GL", "linear", 8), ("SO", "linear", 8), ("U", "linear", 8)],
    }

    out = {"meta": {"device": device, "n_seeds": len(seeds), "epochs": epochs}, "groups": {}}
    for g, cfgs in configs_by_group.items():
        out["groups"][g] = run_eval(g, cfgs, seeds, epochs, device)

    os.makedirs("/mnt/c/Users/User/Desktop/QNN/results", exist_ok=True)
    out_path = "/mnt/c/Users/User/Desktop/QNN/results/length_gen.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved length generalization results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
