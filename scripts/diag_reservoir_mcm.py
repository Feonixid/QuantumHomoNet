"""
PAIR: Post-Variational Adaptive-Interference Reservoir Benchmark

Clean, falsifiable ablation testing whether combining:
  1. Geometric phase encoding (SU(2) / phase-native input embedding)
  2. Fixed high-entanglement interference fabric (no deep variational gradients -> no barren plateaus)
  3. Mid-circuit measurement (MCM) conditional routing (non-unitary adaptive branching)
  4. Lightweight classical readout (logistic / ridge head)

improves algorithmic/algebraic generalization over:
  - Classical MLP baseline
  - Classical Trigonometric/Fourier baseline (honest sanity check)
  - Static Unitary Reservoir (EXACT same encoding, scrambling, and readout dim — NO MCM)
  - PAIR-NoPhase (RY amplitude encoding + MCM routing, to isolate geometric phase contribution)

Tasks:
  - z11_add:  (a + b) mod 11          (121 samples, 11 classes, Abelian)
  - z11_quad: (a^2 + a*b + b) mod 11  (121 samples, 11 classes, nonlinear modular)
  - s4_comp:  permutation a * b in S4 (576 samples, 24 classes, NON-Abelian)
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import dataclass

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def make_z11_add(p: int = 11):
    X, y = [], []
    for a in range(p):
        for b in range(p):
            X.append((a, b))
            y.append((a + b) % p)
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), p, p


def make_z11_quad(p: int = 11):
    X, y = [], []
    for a in range(p):
        for b in range(p):
            X.append((a, b))
            y.append((a * a + a * b + b) % p)
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), p, p


def make_s4_comp():
    perms = list(itertools.permutations(range(4)))
    perm_to_idx = {perm: i for i, perm in enumerate(perms)}
    X, y = [], []
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            # Composition: (a o b)(k) = a[b[k]] (non-Abelian!)
            prod = tuple(a[b[k]] for k in range(4))
            X.append((i, j))
            y.append(perm_to_idx[prod])
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64), 24, 24


def load_task(name: str):
    if name == "z11_add":
        return make_z11_add(11)
    if name == "z11_quad":
        return make_z11_quad(11)
    if name == "s4_comp":
        return make_s4_comp()
    raise ValueError(f"Unknown task: {name}")


# ---------------------------------------------------------------------------
# Quantum Feature Extractors (fixed reservoirs -> zero barren plateaus)
# ---------------------------------------------------------------------------

def _fixed_params(seed: int, n_qubits: int, n_layers: int):
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 3))


def _encode_geometric_phase(a_norm: float, b_norm: float, wires: list[int], freq_scale: float = 1.0):
    """SU(2) geometric phase embedding: multi-frequency phase interference."""
    n = len(wires)
    half = n // 2
    for i, w in enumerate(wires):
        qml.Hadamard(wires=w)
        freq = (i % half) + 1
        # Mix a and b across registers with distinct harmonic frequencies
        if i < half:
            qml.RZ(freq_scale * freq * a_norm, wires=w)
            qml.RY(0.5 * freq_scale * b_norm, wires=w)
            qml.RZ(-0.5 * freq_scale * freq * b_norm, wires=w)
        else:
            qml.RZ(freq_scale * freq * b_norm, wires=w)
            qml.RY(0.5 * freq_scale * a_norm, wires=w)
            qml.RZ(-0.5 * freq_scale * freq * a_norm, wires=w)


def _encode_ry_only(a_norm: float, b_norm: float, wires: list[int]):
    """Simple angle encoding (no geometric phase harmonics) for ablation."""
    half = len(wires) // 2
    for i, w in enumerate(wires):
        val = a_norm if i < half else b_norm
        qml.RY(val, wires=w)


def _scrambling_layer(params_layer: np.ndarray, wires: list[int], reverse: bool = False):
    n = len(wires)
    for i, w in enumerate(wires):
        p = params_layer[i]
        qml.Rot(p[0], p[1], p[2], wires=w)
    indices = range(n - 1, -1, -1) if reverse else range(n)
    for i in indices:
        w1 = wires[i]
        w2 = wires[(i + 1) % n]
        qml.CZ(wires=[w1, w2])


def _observables(wires: list[int]):
    obs = [qml.expval(qml.PauliZ(w)) for w in wires]
    obs += [qml.expval(qml.PauliX(w)) for w in wires]
    obs += [qml.expval(qml.PauliY(w)) for w in wires]
    for i in range(len(wires)):
        for j in range(i + 1, len(wires)):
            obs.append(qml.expval(qml.PauliZ(wires[i]) @ qml.PauliZ(wires[j])))
    return obs


def build_quantum_extractor(
    n_qubits: int = 6,
    n_routers: int = 2,
    use_mcm: bool = False,
    use_geom_phase: bool = True,
    seed: int = 42,
    device_name: str = "lightning.gpu",
):
    data_wires = list(range(n_qubits))
    dev_wires = n_qubits + (n_routers if use_mcm else 0)
    dev = qml.device(device_name, wires=dev_wires)

    p_pre = _fixed_params(seed, n_qubits, 2)
    p_branch1 = _fixed_params(seed + 100, n_qubits, 2)
    p_branch0 = _fixed_params(seed + 200, n_qubits, 1)
    p_post = _fixed_params(seed + 300, n_qubits, 1)

    @qml.qnode(dev)
    def circuit(a_norm: float, b_norm: float):
        # 1. Input encoding
        if use_geom_phase:
            _encode_geometric_phase(a_norm, b_norm, data_wires)
        else:
            _encode_ry_only(a_norm, b_norm, data_wires)

        # 2. First fixed scrambling / interference block
        _scrambling_layer(p_pre[0], data_wires)
        _scrambling_layer(p_pre[1], data_wires, reverse=True)

        # 3. Optional mid-circuit measurement (MCM) adaptive routing
        if use_mcm:
            for r_idx in range(n_routers):
                m = qml.measure(r_idx)
                # Conditional interference branch (non-unitary measurement-induced routing)
                def _branch_true(idx=r_idx):
                    for k, w in enumerate(data_wires):
                        qml.RZ(p_branch1[idx % len(p_branch1), k, 0], wires=w)
                        qml.RY(p_branch1[idx % len(p_branch1), k, 1], wires=w)
                    for k in range(n_qubits - 1):
                        qml.CNOT(wires=[data_wires[k], data_wires[(k + 1) % n_qubits]])

                def _branch_false(idx=r_idx):
                    for k, w in enumerate(data_wires):
                        qml.RX(p_branch0[0, k, 0] * 0.5, wires=w)
                    qml.CZ(wires=[data_wires[idx % n_qubits], data_wires[(idx + 2) % n_qubits]])

                qml.cond(m, _branch_true, _branch_false)()
        else:
            # Static unitary baseline: apply a comparable fixed block with NO measurement
            _scrambling_layer(p_branch1[0], data_wires)
            _scrambling_layer(p_branch0[0], data_wires, reverse=True)

        # 4. Final mixing / interference block
        _scrambling_layer(p_post[0], data_wires)

        # 5. Identical readout observables for apples-to-apples comparison
        return _observables(data_wires)

    return circuit


def extract_quantum_features(
    X: np.ndarray,
    n_vocab: int,
    circuit,
    label: str,
) -> tuple[np.ndarray, float]:
    t0 = time.time()
    feats = []
    scale = 2.0 * np.pi / n_vocab
    for a, b in X:
        a_norm = float(a) * scale
        b_norm = float(b) * scale
        feats.append(np.asarray(circuit(a_norm, b_norm), dtype=np.float32))
    elapsed = time.time() - t0
    F_mat = np.stack(feats, axis=0)
    print(f"  [{label}] extracted {F_mat.shape[0]}x{F_mat.shape[1]} features in {elapsed:.2f}s")
    return F_mat, elapsed


# ---------------------------------------------------------------------------
# Classical Feature Extractor (honest Trig/Fourier baseline)
# ---------------------------------------------------------------------------

def extract_trig_features(X: np.ndarray, n_vocab: int, max_freq: int = 3) -> np.ndarray:
    scale = 2.0 * np.pi / n_vocab
    a = X[:, 0].astype(np.float32) * scale
    b = X[:, 1].astype(np.float32) * scale
    cols = []
    for k in range(1, max_freq + 1):
        ca, sa = np.cos(k * a), np.sin(k * a)
        cb, sb = np.cos(k * b), np.sin(k * b)
        cols.extend([ca, sa, cb, sb, ca * cb, ca * sb, sa * cb, sa * sb])
    return np.stack(cols, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Training & Evaluation Helpers
# ---------------------------------------------------------------------------

def train_linear_head(
    F_train: np.ndarray,
    y_train: np.ndarray,
    F_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    epochs: int = 1200,
    lr: float = 0.05,
    weight_decay: float = 1e-2,
    seed: int = 0,
    device: str = "cpu",
):
    torch.manual_seed(seed)
    Xt = torch.tensor(F_train, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.long, device=device)
    Xv = torch.tensor(F_test, dtype=torch.float32, device=device)
    yv = torch.tensor(y_test, dtype=torch.long, device=device)

    # Standardize using train stats only
    mean = Xt.mean(dim=0, keepdim=True)
    std = Xt.std(dim=0, keepdim=True).clamp(min=1e-6)
    Xt = (Xt - mean) / std
    Xv = (Xv - mean) / std

    model = nn.Linear(Xt.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(Xt), yt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = (model(Xt).argmax(dim=1) == yt).float().mean().item()
        te_acc = (model(Xv).argmax(dim=1) == yv).float().mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    return tr_acc, te_acc, n_params


def train_classical_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_vocab: int,
    n_classes: int,
    hidden: int = 32,
    epochs: int = 1200,
    lr: float = 0.01,
    weight_decay: float = 1e-2,
    seed: int = 0,
    device: str = "cpu",
):
    torch.manual_seed(seed)

    def one_hot(X_arr):
        oh_a = np.eye(n_vocab, dtype=np.float32)[X_arr[:, 0]]
        oh_b = np.eye(n_vocab, dtype=np.float32)[X_arr[:, 1]]
        return np.concatenate([oh_a, oh_b], axis=1)

    Xt = torch.tensor(one_hot(X_train), dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.long, device=device)
    Xv = torch.tensor(one_hot(X_test), dtype=torch.float32, device=device)
    yv = torch.tensor(y_test, dtype=torch.long, device=device)

    model = nn.Sequential(
        nn.Linear(2 * n_vocab, hidden),
        nn.GELU(),
        nn.Linear(hidden, n_classes),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(Xt), yt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = (model(Xt).argmax(dim=1) == yt).float().mean().item()
        te_acc = (model(Xv).argmax(dim=1) == yv).float().mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    return tr_acc, te_acc, n_params


@dataclass
class Summary:
    name: str
    feat_dim: int
    n_params: int
    train_mean: float
    test_mean: float
    test_std: float


def run_task(task: str, train_frac: float, n_qubits: int, n_routers: int, seeds: list[int], device_name: str):
    X, y, n_vocab, n_classes = load_task(task)
    print(f"\n=== Task: {task} | samples={len(X)} | vocab={n_vocab} | classes={n_classes} | train_frac={train_frac} | qubits={n_qubits} ===")

    # Precompute fixed feature matrices once per task (reservoir weights are frozen!)
    F_trig = extract_trig_features(X, n_vocab, max_freq=3)

    c_static = build_quantum_extractor(
        n_qubits=n_qubits, n_routers=n_routers, use_mcm=False, use_geom_phase=True, seed=42, device_name=device_name
    )
    c_pair = build_quantum_extractor(
        n_qubits=n_qubits, n_routers=n_routers, use_mcm=True, use_geom_phase=True, seed=42, device_name=device_name
    )
    c_pair_nophase = build_quantum_extractor(
        n_qubits=n_qubits, n_routers=n_routers, use_mcm=True, use_geom_phase=False, seed=42, device_name=device_name
    )

    F_static, _ = extract_quantum_features(X, n_vocab, c_static, "Static Unitary (GeomPhase)")
    F_pair, _ = extract_quantum_features(X, n_vocab, c_pair, "PAIR (GeomPhase + MCM)")
    F_nophase, _ = extract_quantum_features(X, n_vocab, c_pair_nophase, "PAIR-NoPhase (RY + MCM)")

    results: dict[str, list[tuple[float, float, int]]] = {
        "Classical MLP": [],
        "Classical Trig/Fourier": [],
        "Static Unitary (GeomPhase)": [],
        "PAIR-NoPhase (RY + MCM)": [],
        "PAIR (GeomPhase + MCM)": [],
    }
    feat_dims = {
        "Classical MLP": 2 * n_vocab,
        "Classical Trig/Fourier": F_trig.shape[1],
        "Static Unitary (GeomPhase)": F_static.shape[1],
        "PAIR-NoPhase (RY + MCM)": F_nophase.shape[1],
        "PAIR (GeomPhase + MCM)": F_pair.shape[1],
    }

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        n_tr = int(len(X) * train_frac)
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

        results["Classical MLP"].append(
            train_classical_mlp(X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], n_vocab, n_classes, seed=seed)
        )
        results["Classical Trig/Fourier"].append(
            train_linear_head(F_trig[tr_idx], y[tr_idx], F_trig[te_idx], y[te_idx], n_classes, seed=seed)
        )
        results["Static Unitary (GeomPhase)"].append(
            train_linear_head(F_static[tr_idx], y[tr_idx], F_static[te_idx], y[te_idx], n_classes, seed=seed)
        )
        results["PAIR-NoPhase (RY + MCM)"].append(
            train_linear_head(F_nophase[tr_idx], y[tr_idx], F_nophase[te_idx], y[te_idx], n_classes, seed=seed)
        )
        results["PAIR (GeomPhase + MCM)"].append(
            train_linear_head(F_pair[tr_idx], y[tr_idx], F_pair[te_idx], y[te_idx], n_classes, seed=seed)
        )

    print(f"\n{'Model':<28} {'Feat':>5} {'Params':>7} {'Train%':>8} {'Test% (mean±std)':>20}")
    print("-" * 74)
    for name, vals in results.items():
        tr_arr = np.array([v[0] for v in vals]) * 100.0
        te_arr = np.array([v[1] for v in vals]) * 100.0
        n_params = vals[0][2]
        print(f"{name:<28} {feat_dims[name]:>5} {n_params:>7} {tr_arr.mean():>7.1f}% {te_arr.mean():>10.1f}% ± {te_arr.std():>4.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["z11_add", "z11_quad", "s4_comp"])
    parser.add_argument("--train-frac", type=float, default=0.5)
    parser.add_argument("--qubits", type=int, default=6)
    parser.add_argument("--routers", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", type=str, default="lightning.gpu")
    args = parser.parse_args()

    seeds = list(range(args.seeds))
    for task in args.tasks:
        run_task(task, args.train_frac, args.qubits, args.routers, seeds, args.device)


if __name__ == "__main__":
    main()
