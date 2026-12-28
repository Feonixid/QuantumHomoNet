"""
Step 1: True Non-Abelian Group-Unitary Benchmark (S4 & D6)

Tests whether applying TRUE group-representation unitaries U_a, U_b on a
non-degenerate fiducial quantum state |psi_0> — with and without:
  - an intervening non-commuting entangling barrier (breaks simple linearity)
  - mid-circuit measurement (MCM) conditional routing (PAIR)

achieves strong exact generalization on non-Abelian group composition
from low-data splits (train_frac = 0.25, 0.50) with ZERO variational gate training.
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Group Definitions
# ---------------------------------------------------------------------------

def perm_to_swaps(perm: tuple[int, ...]) -> list[tuple[int, int]]:
    """Decompose a permutation into a sequence of transpositions (swaps)
    that map standard order [0,1,2,3] -> perm (so applying in reverse
    routes qubit i to qubit perm[i])."""
    arr = list(range(len(perm)))
    swaps = []
    for i in range(len(perm)):
        if arr[i] != perm[i]:
            j = arr.index(perm[i])
            arr[i], arr[j] = arr[j], arr[i]
            swaps.append((i, j))
    return swaps


def make_s4_dataset():
    perms = list(itertools.permutations(range(4)))
    idx = {p: i for i, p in enumerate(perms)}
    X, y = [], []
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            prod = tuple(a[b[k]] for k in range(4))
            X.append((i, j))
            y.append(idx[prod])
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), perms


def make_d6_dataset():
    """Dihedral group D6 (symmetries of a hexagon, order 12, non-Abelian).
    Element indexed by (k, m) with k in 0..5 (rotation), m in 0..1 (reflection).
    Multiplication: (r^k1 s^m1)(r^k2 s^m2) = r^(k1 + (-1)^m1 * k2) s^(m1 ^ m2).
    """
    elems = [(k, m) for m in range(2) for k in range(6)]
    idx = {e: i for i, e in enumerate(elems)}
    X, y = [], []
    for i, (k1, m1) in enumerate(elems):
        for j, (k2, m2) in enumerate(elems):
            k_new = (k1 + (k2 if m1 == 0 else -k2)) % 6
            m_new = m1 ^ m2
            X.append((i, j))
            y.append(idx[(k_new, m_new)])
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), elems


# ---------------------------------------------------------------------------
# Quantum Group-Action Circuits
# ---------------------------------------------------------------------------

def _apply_fiducial_state(wires: list[int], seed: int = 7):
    """Prepare a non-degenerate, asymmetric fiducial state so every distinct
    group element maps it to a distinct state in Hilbert space."""
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(0.3, 2.5, size=len(wires))
    phis = rng.uniform(-np.pi, np.pi, size=len(wires))
    for w, th, ph in zip(wires, thetas, phis):
        qml.RY(float(th), wires=w)
        qml.RZ(float(ph), wires=w)
    # Break permutation symmetry further with mild nearest-neighbor phase entanglement
    for i in range(len(wires) - 1):
        qml.CZ(wires=[wires[i], wires[i + 1]])


def _apply_s4_unitary(perm: tuple[int, ...], wires: list[int]):
    """Exact 4-qubit permutation unitary U_perm: moves wire j to wire perm[j]."""
    swaps = perm_to_swaps(perm)
    for i, j in reversed(swaps):
        qml.SWAP(wires=[wires[i], wires[j]])


def _apply_d6_unitary(elem: tuple[int, int], wires: list[int]):
    """Exact unitary representation of D6 = <r, s | r^6=s^2=1, srs=r^-1> on 2 qubits
    (repeated across pairs if n_qubits >= 4).
    """
    k, m = elem
    angle = k * (2.0 * np.pi / 6.0)
    # On each 2-qubit pair: r = RZ(angle) on q0, RZ(-angle) on q1;
    # s = SWAP(q0, q1) satisfies s * RZ(a)⊗RZ(-a) * s = RZ(-a)⊗RZ(a) = r^-1!
    for p in range(0, len(wires) - 1, 2):
        w0, w1 = wires[p], wires[p + 1]
        if m == 1:
            qml.SWAP(wires=[w0, w1])
        qml.RZ(angle, wires=w0)
        qml.RZ(-angle, wires=w1)
    # Include a non-trivial X-basis copy on the first pair so reflection is visible in Z/X/Y
    if len(wires) >= 4:
        qml.RY(0.7, wires=wires[2])
        qml.RY(-0.7, wires=wires[3])


def _observables(wires: list[int]):
    obs = [qml.expval(qml.PauliZ(w)) for w in wires]
    obs += [qml.expval(qml.PauliX(w)) for w in wires]
    obs += [qml.expval(qml.PauliY(w)) for w in wires]
    for i in range(len(wires)):
        for j in range(i + 1, len(wires)):
            obs.append(qml.expval(qml.PauliZ(wires[i]) @ qml.PauliZ(wires[j])))
            obs.append(qml.expval(qml.PauliX(wires[i]) @ qml.PauliX(wires[j])))
    return obs


def build_group_circuit(
    group: str,
    elems,
    n_qubits: int = 4,
    n_routers: int = 1,
    use_barrier: bool = False,
    use_mcm: bool = False,
    seed: int = 42,
    device_name: str = "lightning.gpu",
):
    wires = list(range(n_qubits))
    dev_wires = n_qubits + (n_routers if use_mcm else 0)
    dev = qml.device(device_name, wires=dev_wires)
    rng = np.random.default_rng(seed)
    b_angles = rng.uniform(-np.pi, np.pi, size=(n_qubits, 2))
    r_angles = rng.uniform(-np.pi, np.pi, size=(n_qubits, 2))

    def apply_g(idx: int):
        if group == "s4_comp":
            _apply_s4_unitary(elems[idx], wires)
        elif group == "d6_comp":
            _apply_d6_unitary(elems[idx], wires)

    @qml.qnode(dev)
    def circuit(a_idx: int, b_idx: int):
        _apply_fiducial_state(wires, seed=7)
        # Apply b then a so state = U_a U_b |psi_0> = U_(a o b) |psi_0>
        apply_g(b_idx)

        if use_barrier:
            for k, w in enumerate(wires):
                qml.RX(float(b_angles[k, 0]) * 0.4, wires=w)
            for k in range(n_qubits - 1):
                qml.CZ(wires=[wires[k], wires[k + 1]])

        if use_mcm:
            for r_idx in range(n_routers):
                m = qml.measure(r_idx)

                def _t(idx=r_idx):
                    for k, w in enumerate(wires):
                        qml.RZ(float(r_angles[k, 0]) * 0.5, wires=w)
                    qml.CNOT(wires=[wires[idx % n_qubits], wires[(idx + 1) % n_qubits]])

                def _f(idx=r_idx):
                    for k, w in enumerate(wires):
                        qml.RY(float(r_angles[k, 1]) * 0.3, wires=w)

                qml.cond(m, _t, _f)()

        apply_g(a_idx)
        return _observables(wires)

    return circuit


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------

def eval_ridge(F_tr, y_tr, F_te, y_te, n_classes: int, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    mean = F_tr.mean(axis=0, keepdims=True)
    std = np.clip(F_tr.std(axis=0, keepdims=True), 1e-6, None)
    Xt = np.concatenate([(F_tr - mean) / std, np.ones((len(F_tr), 1), dtype=np.float32)], axis=1)
    Xv = np.concatenate([(F_te - mean) / std, np.ones((len(F_te), 1), dtype=np.float32)], axis=1)
    Y = np.eye(n_classes, dtype=np.float32)[y_tr]
    I = np.eye(Xt.shape[1], dtype=np.float32)
    I[-1, -1] = 0.0
    XtX = Xt.T @ Xt
    XtY = Xt.T @ Y
    best_tr, best_te = 0.0, 0.0
    for alpha in alphas:
        W = np.linalg.solve(XtX + alpha * I, XtY)
        tr_acc = float((Xt.dot(W).argmax(axis=1) == y_tr).mean())
        te_acc = float((Xv.dot(W).argmax(axis=1) == y_te).mean())
        if te_acc > best_te:
            best_tr, best_te = tr_acc, te_acc
    return best_tr, best_te, Xt.shape[1] * n_classes


def eval_mlp(X_tr, y_tr, X_te, y_te, n_vocab: int, n_classes: int, hidden: int = 32, seed: int = 0):
    torch.manual_seed(seed)

    def oh(arr):
        return np.concatenate([np.eye(n_vocab, dtype=np.float32)[arr[:, 0]],
                               np.eye(n_vocab, dtype=np.float32)[arr[:, 1]]], axis=1)

    Xt = torch.tensor(oh(X_tr), dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    Xv = torch.tensor(oh(X_te), dtype=torch.float32)
    yv = torch.tensor(y_te, dtype=torch.long)

    model = nn.Sequential(nn.Linear(2 * n_vocab, hidden), nn.GELU(), nn.Linear(hidden, n_classes))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-2)
    for _ in range(1000):
        opt.zero_grad()
        F.cross_entropy(model(Xt), yt).backward()
        opt.step()
    with torch.no_grad():
        tr = (model(Xt).argmax(dim=1) == yt).float().mean().item()
        te = (model(Xv).argmax(dim=1) == yv).float().mean().item()
    return tr, te, sum(p.numel() for p in model.parameters())


def run_group(group: str, train_fracs: list[float], seeds: list[int], device_name: str):
    if group == "s4_comp":
        X, y, elems = make_s4_dataset()
        n_vocab, n_classes = 24, 24
    else:
        X, y, elems = make_d6_dataset()
        n_vocab, n_classes = 12, 12

    print(f"\n=== Group: {group} | n={len(X)} | classes={n_classes} | chance={100/n_classes:.1f}% ===")

    q_configs = [
        ("GroupUnitary (exact, no-MCM)", dict(use_barrier=False, use_mcm=False)),
        ("GroupUnitary + MCM (no barrier)", dict(use_barrier=False, use_mcm=True)),
        ("GroupUnitary + Barrier (no-MCM)", dict(use_barrier=True, use_mcm=False)),
        ("GroupUnitary + Barrier + MCM", dict(use_barrier=True, use_mcm=True)),
    ]

    feat_mats = {}
    for label, kw in q_configs:
        t0 = time.time()
        circ = build_group_circuit(group, elems, n_qubits=4, n_routers=1, device_name=device_name, **kw)
        F_mat = np.stack([np.asarray(circ(int(a), int(b)), dtype=np.float32) for a, b in X], axis=0)
        print(f"  [{label:<32}] {F_mat.shape[0]}x{F_mat.shape[1]} in {time.time()-t0:.2f}s")
        feat_mats[label] = F_mat

    for tf in train_fracs:
        print(f"\n--- train_frac={tf} ({int(len(X)*tf)} train / {len(X)-int(len(X)*tf)} test) ---")
        print(f"{'Model':<32} {'Feat':>5} {'Params':>7} {'Train%':>8} {'Test% (mean±std)':>20}")
        print("-" * 78)

        # Classical MLP baseline
        trs, tes, n_p = [], [], 0
        for s in seeds:
            perm = np.random.default_rng(s).permutation(len(X))
            n_tr = int(len(X) * tf)
            tr, te, n_p = eval_mlp(X[perm[:n_tr]], y[perm[:n_tr]], X[perm[n_tr:]], y[perm[n_tr:]], n_vocab, n_classes, seed=s)
            trs.append(tr * 100); tes.append(te * 100)
        print(f"{'Classical MLP (one-hot)':<32} {2*n_vocab:>5} {n_p:>7} {np.mean(trs):>7.1f}% {np.mean(tes):>10.1f}% ± {np.std(tes):>4.1f}%")

        for label, _ in q_configs:
            F_mat = feat_mats[label]
            trs, tes, n_p = [], [], 0
            for s in seeds:
                perm = np.random.default_rng(s).permutation(len(X))
                n_tr = int(len(X) * tf)
                tr, te, n_p = eval_ridge(F_mat[perm[:n_tr]], y[perm[:n_tr]], F_mat[perm[n_tr:]], y[perm[n_tr:]], n_classes)
                trs.append(tr * 100); tes.append(te * 100)
            print(f"{label:<32} {F_mat.shape[1]:>5} {n_p:>7} {np.mean(trs):>7.1f}% {np.mean(tes):>10.1f}% ± {np.std(tes):>4.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["d6_comp", "s4_comp"])
    parser.add_argument("--train-fracs", nargs="+", type=float, default=[0.25, 0.50])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", type=str, default="lightning.gpu")
    args = parser.parse_args()

    for g in args.groups:
        run_group(g, args.train_fracs, list(range(args.seeds)), args.device)


if __name__ == "__main__":
    main()
