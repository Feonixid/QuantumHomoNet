"""Compare QuantumHomoNet (U+born) against modern sequence/state-tracking
baselines on Abelian Z_11 vs non-Abelian S_4 and A_5, evaluating zero-shot
OOD length generalization from L = 2 up to L = 100.

Baselines:
  1. DiagComplexSSM: S4D/Mamba-style diagonal complex recurrence
       h_t = diag(exp(i * theta_{x_t})) * h_{t-1}
     With Born-rule readout. Exact for Abelian Z_11, mathematically incapable
     of representing non-Abelian groups (since diagonal matrices commute!).
  2. GRU: Gated Recurrent Unit (standard nonlinear state tracker).
  3. LSTM: Long Short-Term Memory network.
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

from quantum_homonet import get_group_ops, make_pairs, sample_length_k

OOD_LENGTHS = (3, 5, 10, 20, 50, 100)


class DiagComplexSSM(nn.Module):
    """Commutative diagonal unitary state-space recurrence (S4D-like)."""

    def __init__(self, n_vocab: int, d: int):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(n_vocab, d) * 1.0)
        self.v0_re = nn.Parameter(torch.randn(d))
        self.v0_im = nn.Parameter(torch.randn(d))
        self.log_temp = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diag_u = torch.exp(1j * self.theta)  # (V, d)
        v0 = torch.complex(self.v0_re, self.v0_im)
        v0 = v0 / v0.norm().clamp(min=1e-6)
        B, L = x.shape
        v = v0.unsqueeze(0).expand(B, -1)
        for pos in range(L - 1, -1, -1):
            v = diag_u[x[:, pos]] * v
        v_c = diag_u * v0.unsqueeze(0)
        ov = v @ v_c.conj().T
        temp = self.log_temp.exp().clamp(max=500.0)
        return temp * (ov.real ** 2 + ov.imag ** 2)


class SeqRNNClassifier(nn.Module):
    """GRU or LSTM state-tracking classifier."""

    def __init__(self, n_vocab: int, kind: str = "GRU", hidden: int = 64, n_layers: int = 1):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, hidden)
        if kind == "GRU":
            self.rnn = nn.GRU(hidden, hidden, num_layers=n_layers, batch_first=True)
        elif kind == "LSTM":
            self.rnn = nn.LSTM(hidden, hidden, num_layers=n_layers, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, n_vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Process right-to-left to match composition convention
        xr = torch.flip(x, dims=[1])
        h, _ = self.rnn(self.emb(xr))
        return self.head(h[:, -1, :])


def run_baseline(group_name: str, model_name: str, seed: int, epochs: int, device: torch.device) -> dict:
    order, mul = get_group_ops(group_name)
    X_all, y_all = make_pairs(order, mul)
    rng = np.random.default_rng(3000 + seed)
    perm = rng.permutation(len(X_all))
    n_tr = int(round(0.50 * len(X_all)))
    X_tr = torch.tensor(X_all[perm[:n_tr]], dtype=torch.long, device=device)
    y_tr = torch.tensor(y_all[perm[:n_tr]], dtype=torch.long, device=device)
    X_te = torch.tensor(X_all[perm[n_tr:]], dtype=torch.long, device=device)
    y_te = torch.tensor(y_all[perm[n_tr:]], dtype=torch.long, device=device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if model_name == "DiagSSM_d2":
        model = DiagComplexSSM(order, d=2).to(device)
        lr, wd = 0.05, 0.0
    elif model_name == "DiagSSM_d16":
        model = DiagComplexSSM(order, d=16).to(device)
        lr, wd = 0.05, 0.0
    elif model_name == "GRU_h64":
        model = SeqRNNClassifier(order, "GRU", hidden=64).to(device)
        lr, wd = 0.005, 0.01
    elif model_name == "LSTM_h64":
        model = SeqRNNClassifier(order, "LSTM", hidden=64).to(device)
        lr, wd = 0.005, 0.01
    else:
        raise ValueError(model_name)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    ce = nn.CrossEntropyLoss()

    for _ in range(epochs):
        opt.zero_grad()
        loss = ce(model(X_tr), y_tr)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        tr_acc = float((model(X_tr).argmax(dim=-1) == y_tr).float().mean().item() * 100.0)
        te_acc = float((model(X_te).argmax(dim=-1) == y_te).float().mean().item() * 100.0)
        ood = {}
        for L in OOD_LENGTHS:
            Xl, yl = sample_length_k(order, mul, L, 400, seed=7000 + 41 * L + seed)
            ood[f"L{L}"] = float(
                (model(torch.tensor(Xl, dtype=torch.long, device=device)).argmax(dim=-1)
                 == torch.tensor(yl, dtype=torch.long, device=device)).float().mean().item() * 100.0
            )

    return {"seed": seed, "params": n_params, "train_acc": tr_acc, "test_acc": te_acc, "ood": ood}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    n_seeds = 5
    epochs = 2000

    models = ["DiagSSM_d2", "DiagSSM_d16", "GRU_h64", "LSTM_h64"]
    groups = ["z11_add", "s4_comp", "a5_comp"]
    results = []

    for g in groups:
        print(f"\n=== {g} (modern baselines, seeds={n_seeds}, epochs={epochs}) ===", flush=True)
        for m in models:
            runs = [run_baseline(g, m, s, epochs, device) for s in range(n_seeds)]
            te = [r["test_acc"] for r in runs]
            exact = sum(1 for x in te if x >= 99.0)
            l5 = float(np.mean([r["ood"]["L5"] for r in runs]))
            l20 = float(np.mean([r["ood"]["L20"] for r in runs]))
            l100 = float(np.mean([r["ood"]["L100"] for r in runs]))
            row = {
                "group": g,
                "model": m,
                "params": runs[0]["params"],
                "n_exact": exact,
                "n_seeds": n_seeds,
                "test_mean": float(np.mean(te)),
                "test_std": float(np.std(te)),
                "L5_mean": l5,
                "L20_mean": l20,
                "L100_mean": l100,
                "runs": runs,
            }
            results.append(row)
            print(
                f"  {m:12s} | p={runs[0]['params']:6d} | {exact}/{n_seeds} exact | "
                f"test={np.mean(te):5.1f}±{np.std(te):4.1f}% | "
                f"L5={l5:5.1f}% L20={l20:5.1f}% L100={l100:5.1f}%",
                flush=True,
            )

    out_path = ROOT / "results" / "modern_baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
