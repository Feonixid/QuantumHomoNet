"""Test whether Born-rule readout discovers the Valentiner triple cover
3.A_6 <= SU(3) from zero-leakage random matrices on A_6 (order 360,
129,600 pairs, chance = 0.28%) at d = 3.

Mathematical facts for A_6:
  - Order |A_6| = 360 (129,600 ordered pairs; random chance = 0.278%).
  - Schur multiplier H^2(A_6, U(1)) ~= Z_6.
  - Smallest faithful LINEAR representation: d_min^{lin} = 5.
  - Smallest faithful PROJECTIVE representation: d_min^{proj} = 3
    (the Valentiner group 3.A_6 <= SU(3), a triple cover!).
  - Fingerprint of 3.A_6: for commuting pairs in the Sylow 3-subgroup
    Z_3 x Z_3 <= A_6, the gauge-invariant commutator
        gamma(a, b) = (1/3) Tr(U_a U_b U_a^dag U_b^dag)
    hits non-trivial 3rd roots of unity: exp(+/- 2*pi*i/3)!
"""

from __future__ import annotations

import argparse
import itertools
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

from quantum_homonet import _perm_parity, make_pairs, sample_length_k
from run_projective_discovery import FlexibleGroupRepNet, analyze_projective


def get_a6():
    perms = [p for p in itertools.permutations(range(6)) if _perm_parity(p) == 0]
    assert len(perms) == 360
    idx = {p: i for i, p in enumerate(perms)}

    def mul(a: int, b: int) -> int:
        pa, pb = perms[a], perms[b]
        return idx[tuple(pa[pb[k]] for k in range(6))]

    return 360, mul


def train_one_a6(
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
    order, mul = get_a6()
    X_all, y_all = make_pairs(order, mul)

    rng = np.random.default_rng(2000 + seed)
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
    t0 = time.time()
    n = len(X_tr)
    for ep in range(epochs):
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

    elapsed = time.time() - t0
    with torch.no_grad():
        # Batched eval to stay light on VRAM
        tr_correct = 0
        for start in range(0, len(X_tr), 8192):
            tr_correct += int((model(X_tr[start : start + 8192]).argmax(dim=-1) == y_tr[start : start + 8192]).sum().item())
        tr_acc = 100.0 * tr_correct / len(X_tr)

        te_correct = 0
        for start in range(0, len(X_te), 8192):
            te_correct += int((model(X_te[start : start + 8192]).argmax(dim=-1) == y_te[start : start + 8192]).sum().item())
        te_acc = 100.0 * te_correct / len(X_te)

        ood = {}
        for L in (3, 4, 5, 10, 20, 50):
            Xl, yl = sample_length_k(order, mul, L, 500, seed=9000 + 37 * L + seed)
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
        "time_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--train-frac", type=float, default=0.25)
    parser.add_argument("--max-temp", type=float, default=500.0)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "a6_valentiner.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"A_6 (order 360, 129,600 pairs) | d={args.d} | train_frac={args.train_frac} "
        f"| seeds={args.seeds} | epochs={args.epochs} | bs={args.batch_size} | device={device}",
        flush=True,
    )

    models = [
        ("SO", "linear"),
        ("GL", "linear"),
        ("U", "linear"),
        ("GL_C", "born"),
        ("U", "born"),
    ]

    results = []
    t_all = time.time()
    for gt, ro in models:
        runs = []
        for s in range(args.seeds):
            r = train_one_a6(
                gt, ro, args.d, s, args.train_frac, args.epochs, args.batch_size, device, args.max_temp
            )
            runs.append(r)
            dg = r["diag"]
            print(
                f"  [{gt:4s}+{ro:6s} s={s}] test={r['test_acc']:6.2f}% (tr={r['train_acc']:5.1f}%) | "
                f"L5={r['ood']['L5']:5.1f}% L20={r['ood']['L20']:5.1f}% L50={r['ood']['L50']:5.1f}% | "
                f"lin={dg['lin_op_err']:.3f} proj={dg['proj_op_err']:.3f} | "
                f"w3={dg['frac_comm_order3']:.3f} m1={dg['frac_comm_minus1']:.3f} p1={dg['frac_comm_plus1']:.3f} "
                f"({r['time_s']:.1f}s)",
                flush=True,
            )

        te = [r["test_acc"] for r in runs]
        exact = sum(1 for x in te if x >= 99.0)
        summary = {
            "group": "a6_comp",
            "d": args.d,
            "model": f"{gt}+{ro}",
            "params": runs[0]["params"],
            "test_mean": float(np.mean(te)),
            "test_std": float(np.std(te)),
            "exact": exact,
            "n_seeds": args.seeds,
            "runs": runs,
        }
        results.append(summary)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.out} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
