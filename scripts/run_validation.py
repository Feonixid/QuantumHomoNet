"""
Paper Validation Suite:
  Part A: 20-seed Crystallization Rates & Tight Error Bars (Z_11, D_6, S_4)
          + OOD L=5 length generalization
  Part B: Larger Simple Non-Abelian Group A_5 (order 60, 3,600 pairs, chance=1.67%)
          (exact minimal faithful irrep is 3D icosahedral rotations in SO(3)!)
          at train_frac=0.25 and 0.50 (10 seeds) + OOD L=3,4,5
  Part C: Strong Grokking Transformer Baseline (Power et al. 2022 style:
          d_model=64, 4 heads, weight_decay=1.0, 10,000 epochs, 3 seeds)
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
# Group Definitions
# ---------------------------------------------------------------------------

def _perm_parity(p: tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv % 2


def get_group_ops(name: str):
    if name == "z11_add":
        n = 11
        return n, lambda a, b: (a + b) % n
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
    if name == "a5_comp":
        perms = [p for p in itertools.permutations(range(5)) if _perm_parity(p) == 0]
        assert len(perms) == 60
        idx = {p: i for i, p in enumerate(perms)}
        def mul(a, b):
            pa, pb = perms[a], perms[b]
            return idx[tuple(pa[pb[k]] for k in range(5))]
        return 60, mul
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
        acc = int(X[i, -1])
        for pos in range(length - 2, -1, -1):
            acc = mul(int(X[i, pos]), acc)
        y[i] = acc
    return X, y


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class GroupRepNet(nn.Module):
    def __init__(self, n_vocab: int, d: int, group_type: str, readout: str):
        super().__init__()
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
            return self.mats, self.v0 / self.v0.norm().clamp(min=1e-6)
        if self.group_type == "SO":
            K = 0.5 * (self.gen - self.gen.transpose(-1, -2))
            return torch.matrix_exp(K), self.v0 / self.v0.norm().clamp(min=1e-6)
        H_re = 0.5 * (self.real_gen + self.real_gen.transpose(-1, -2))
        H_im = 0.5 * (self.imag_gen - self.imag_gen.transpose(-1, -2))
        v0 = torch.complex(self.v0_re, self.v0_im)
        return torch.matrix_exp(1j * torch.complex(H_re, H_im)), v0 / v0.norm().clamp(min=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, v0 = self._get_mats_and_state()
        B, L = x.shape
        v = v0.unsqueeze(0).expand(B, -1)
        for pos in range(L - 1, -1, -1):
            v = torch.einsum("bij,bj->bi", M[x[:, pos]], v)
        v_c = torch.einsum("cij,j->ci", M, v0)
        temp = self.log_temp.exp().clamp(max=100.0)
        if self.group_type == "U":
            ov = v @ v_c.conj().T
            scores = (ov.real ** 2 + ov.imag ** 2) if self.readout == "born" else ov.real
        else:
            ov = v @ v_c.T
            scores = (ov ** 2) if self.readout == "born" else ov
        return temp * scores


class GrokkingTransformer(nn.Module):
    """Power et al. (2022) style decoder/encoder transformer for binary group ops."""
    def __init__(self, n_vocab: int, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(n_vocab + 1, d_model)  # +1 for '=' token
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, n_vocab, bias=False)
        self.eq_token = n_vocab

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eq = torch.full((x.shape[0], 1), self.eq_token, dtype=torch.long, device=x.device)
        seq = torch.cat([x, eq], dim=1)  # [a, b, =]
        h = self.tok_emb(seq) + self.pos_emb
        h = self.enc(h)
        return self.head(h[:, 2, :])


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_part_a(device: str, n_seeds: int = 20, epochs: int = 1500):
    print("\n================ PART A: 20-Seed Crystallization Study ================", flush=True)
    specs = {
        "z11_add": [("GL", "linear", 2), ("SO", "linear", 2), ("U", "born", 2),
                    ("GL", "linear", 8), ("U", "linear", 8)],
        "d6_comp": [("GL", "linear", 3), ("SO", "linear", 3), ("U", "linear", 3),
                    ("GL", "linear", 8), ("U", "linear", 8)],
        "s4_comp": [("GL", "linear", 3), ("SO", "linear", 3), ("U", "born", 3),
                    ("GL", "linear", 8), ("SO", "linear", 8), ("U", "linear", 8)],
    }
    results = {}
    for g, cfgs in specs.items():
        n_vocab, mul = get_group_ops(g)
        X_all, y_all = make_pairs(n_vocab, mul)
        X5, y5 = sample_length_k(n_vocab, mul, 5, 400, seed=303)
        X5_t, y5_t = torch.tensor(X5, device=device), torch.tensor(y5, device=device)
        n_tr = int(len(X_all) * 0.50)

        print(f"\n--- {g} (n={len(X_all)}, train={n_tr}, seeds={n_seeds}, epochs={epochs}) ---", flush=True)
        print(f"{'Model':<14} {'d':>2} {'Params':>6} {'Test% (mean±std)':>18} {'Med%':>6} {'Exact≥99%':>10} {'L=5 OOD%':>10} {'Time':>6}", flush=True)
        print("-" * 82, flush=True)
        results[g] = []
        for gtype, readout, d in cfgs:
            t0 = time.time()
            lr = 0.03 if gtype == "GL" else 0.05
            wd = 0.02 if gtype == "GL" else 0.0
            a2, a5 = [], []
            n_params = 0
            for s in range(n_seeds):
                torch.manual_seed(s)
                perm = np.random.default_rng(s).permutation(len(X_all))
                X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
                y_tr = torch.tensor(y_all[perm[:n_tr]], device=device)
                X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
                y_te = torch.tensor(y_all[perm[n_tr:]], device=device)
                model = GroupRepNet(n_vocab, d, gtype, readout).to(device)
                n_params = sum(p.numel() for p in model.parameters())
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                for _ in range(epochs):
                    opt.zero_grad()
                    F.cross_entropy(model(X_tr), y_tr).backward()
                    opt.step()
                with torch.no_grad():
                    a2.append((model(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0)
                    a5.append((model(X5_t).argmax(dim=1) == y5_t).float().mean().item() * 100.0)
            exact = int(sum(1 for v in a2 if v >= 99.0))
            tag = f"{gtype}+{readout}"
            elapsed = time.time() - t0
            print(
                f"{tag:<14} {d:>2} {n_params:>6} {np.mean(a2):>8.1f}% ± {np.std(a2):>4.1f}% "
                f"{np.median(a2):>5.1f}% {exact:>6}/{n_seeds:<3} {np.mean(a5):>8.1f}% {elapsed:>5.1f}s",
                flush=True,
            )
            results[g].append({
                "model": tag, "group_type": gtype, "readout": readout, "d": d, "params": n_params,
                "test_mean": float(np.mean(a2)), "test_std": float(np.std(a2)),
                "test_median": float(np.median(a2)), "exact_count": exact, "n_seeds": n_seeds,
                "L5_mean": float(np.mean(a5)), "L5_std": float(np.std(a5)),
                "all_test": [float(v) for v in a2],
            })
    return results


def run_part_b_a5(device: str, n_seeds: int = 10, epochs: int = 1200):
    print("\n================ PART B: Simple Non-Abelian Group A_5 (order 60, 3600 pairs) ================", flush=True)
    n_vocab, mul = get_group_ops("a5_comp")
    X_all, y_all = make_pairs(n_vocab, mul)
    X3, y3 = sample_length_k(n_vocab, mul, 3, 500, seed=11)
    X4, y4 = sample_length_k(n_vocab, mul, 4, 500, seed=22)
    X5, y5 = sample_length_k(n_vocab, mul, 5, 500, seed=33)
    X3_t, y3_t = torch.tensor(X3, device=device), torch.tensor(y3, device=device)
    X4_t, y4_t = torch.tensor(X4, device=device), torch.tensor(y4, device=device)
    X5_t, y5_t = torch.tensor(X5, device=device), torch.tensor(y5, device=device)

    cfgs = [
        ("GL", "linear", 3), ("SO", "linear", 3), ("U", "linear", 3), ("U", "born", 3),
        ("GL", "linear", 8), ("SO", "linear", 8), ("U", "linear", 8),
    ]
    results = {}
    for tf in [0.25, 0.50]:
        n_tr = int(len(X_all) * tf)
        print(f"\n--- A_5 train_frac={tf:.2f} (train={n_tr}, test={len(X_all)-n_tr}, chance=1.7%, seeds={n_seeds}) ---", flush=True)
        print(f"{'Model':<14} {'d':>2} {'Params':>6} {'L=2 test%':>15} {'Exact≥99%':>10} {'L=3%':>7} {'L=4%':>7} {'L=5%':>7} {'Time':>6}", flush=True)
        print("-" * 82, flush=True)
        key = f"tf_{tf:.2f}"
        results[key] = []
        for gtype, readout, d in cfgs:
            t0 = time.time()
            lr = 0.03 if gtype == "GL" else 0.05
            wd = 0.02 if gtype == "GL" else 0.0
            a2, a3, a4, a5 = [], [], [], []
            n_params = 0
            for s in range(n_seeds):
                torch.manual_seed(s)
                perm = np.random.default_rng(s).permutation(len(X_all))
                X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
                y_tr = torch.tensor(y_all[perm[:n_tr]], device=device)
                X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
                y_te = torch.tensor(y_all[perm[n_tr:]], device=device)
                model = GroupRepNet(n_vocab, d, gtype, readout).to(device)
                n_params = sum(p.numel() for p in model.parameters())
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
            exact = int(sum(1 for v in a2 if v >= 99.0))
            tag = f"{gtype}+{readout}"
            elapsed = time.time() - t0
            print(
                f"{tag:<14} {d:>2} {n_params:>6} {np.mean(a2):>7.1f}±{np.std(a2):>4.1f}% "
                f"{exact:>6}/{n_seeds:<3} {np.mean(a3):>6.1f}% {np.mean(a4):>6.1f}% {np.mean(a5):>6.1f}% {elapsed:>5.1f}s",
                flush=True,
            )
            results[key].append({
                "model": tag, "group_type": gtype, "readout": readout, "d": d, "params": n_params,
                "L2_mean": float(np.mean(a2)), "L2_std": float(np.std(a2)),
                "L3_mean": float(np.mean(a3)), "L4_mean": float(np.mean(a4)), "L5_mean": float(np.mean(a5)),
                "exact_count": exact, "n_seeds": n_seeds, "all_L2": [float(v) for v in a2],
            })
    return results


def run_part_c_grokking(device: str, n_seeds: int = 3, epochs: int = 10000):
    print("\n================ PART C: Strong Grokking Transformer Baseline (wd=1.0, 10k epochs) ================", flush=True)
    print(f"{'Group':<10} {'Params':>7} {'Final Test%':>14} {'Peak Test%':>12} {'Ep@95%':>10} {'Time':>7}", flush=True)
    print("-" * 68, flush=True)
    results = {}
    for g in ["z11_add", "d6_comp", "s4_comp"]:
        n_vocab, mul = get_group_ops(g)
        X_all, y_all = make_pairs(n_vocab, mul)
        n_tr = int(len(X_all) * 0.50)
        finals, peaks, ep95 = [], [], []
        n_params = 0
        t0 = time.time()
        for s in range(n_seeds):
            torch.manual_seed(s)
            perm = np.random.default_rng(s).permutation(len(X_all))
            X_tr = torch.tensor(X_all[perm[:n_tr]], device=device)
            y_tr = torch.tensor(y_all[perm[:n_tr]], device=device)
            X_te = torch.tensor(X_all[perm[n_tr:]], device=device)
            y_te = torch.tensor(y_all[perm[n_tr:]], device=device)
            model = GrokkingTransformer(n_vocab, d_model=64, n_heads=4).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
            peak = 0.0
            first95 = None
            for ep in range(1, epochs + 1):
                opt.zero_grad()
                F.cross_entropy(model(X_tr), y_tr).backward()
                opt.step()
                if ep % 250 == 0 or ep == epochs:
                    with torch.no_grad():
                        te = (model(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0
                    peak = max(peak, te)
                    if first95 is None and te >= 95.0:
                        first95 = ep
            finals.append(te)
            peaks.append(peak)
            ep95.append(first95 if first95 is not None else -1)
        elapsed = time.time() - t0
        ep_str = ",".join(str(e) if e > 0 else "never" for e in ep95)
        print(f"{g:<10} {n_params:>7} {np.mean(finals):>6.1f}±{np.std(finals):>4.1f}% {np.mean(peaks):>9.1f}% {ep_str:>10} {elapsed:>6.1f}s", flush=True)
        results[g] = {
            "params": n_params, "final_mean": float(np.mean(finals)), "final_std": float(np.std(finals)),
            "peak_mean": float(np.mean(peaks)), "ep95": ep95, "all_final": [float(v) for v in finals],
        }
    return results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    out = {
        "part_a_20seed": run_part_a(device, n_seeds=20, epochs=1500),
        "part_b_a5": run_part_b_a5(device, n_seeds=10, epochs=1200),
        "part_c_grokking": run_part_c_grokking(device, n_seeds=3, epochs=10000),
    }
    os.makedirs("/mnt/c/Users/User/Desktop/QNN/results", exist_ok=True)
    path = "/mnt/c/Users/User/Desktop/QNN/results/paper_validation.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved validation suite results to {path}", flush=True)


if __name__ == "__main__":
    main()
