"""
Zero-Leakage Learned Quantum Homomorphism Benchmark (Direction 1)

NO hard-coded group structure, NO SWAP decompositions, NO Fourier frequencies.
Every model starts from RANDOM token parameters and sees only raw integer
pairs (a, b) -> c from an unknown finite group:
  - z11_add: Z_11  (Abelian,     |G|=11, 121 pairs)
  - d6_comp: D_6   (non-Abelian, |G|=12, 144 pairs)
  - s4_comp: S_4   (non-Abelian, |G|=24, 576 pairs)

Models compared (all trained end-to-end with AdamW on CUDA):
  1. Classical MLP         (one-hot -> GELU -> logits)
  2. Classical Transformer (learned emb + 1-layer self-attention + FFN)
  3. Non-Unitary MatrixNet (M_a M_b v_0 matched against M_c v_0 — NO unitarity, NO Born rule)
  4. QuantumHomoNet        (U_k = exp(i H_k) in U(2^n); logit_c = tau * |<psi0| U_c^dag U_a U_b |psi0>|^2)

After training on S4, verifies exact agreement by running the learned
unitaries inside PennyLane `lightning.gpu` via `qml.QubitUnitary`.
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
# Group Datasets (raw integer IDs only!)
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
# Models
# ---------------------------------------------------------------------------

class ClassicalMLP(nn.Module):
    def __init__(self, n_vocab: int, hidden: int = 32):
        super().__init__()
        self.n_vocab = n_vocab
        self.net = nn.Sequential(
            nn.Linear(2 * n_vocab, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_vocab),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = F.one_hot(x[:, 0], self.n_vocab).float()
        b = F.one_hot(x[:, 1], self.n_vocab).float()
        return self.net(torch.cat([a, b], dim=-1))


class MiniTransformer(nn.Module):
    def __init__(self, n_vocab: int, d_model: int = 16, n_heads: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(n_vocab, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, n_vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x) + self.pos_emb
        h = self.enc(h)
        # Pool second token (standard binary composition readout)
        return self.head(h[:, 1, :])


class NonUnitaryMatrixNet(nn.Module):
    """Exact architectural twin of QuantumHomoNet, but using unconstrained
    real matrices M_k in R^{d x d} and dot-product readout (NO unitarity, NO Born rule)."""

    def __init__(self, n_vocab: int, d: int = 4):
        super().__init__()
        self.mats = nn.Parameter(torch.randn(n_vocab, d, d) * (0.5 / np.sqrt(d)) + torch.eye(d).unsqueeze(0))
        psi0 = torch.randn(d)
        self.psi0 = nn.Parameter(psi0 / psi0.norm())
        self.log_temp = nn.Parameter(torch.tensor(np.log(5.0), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M_a = self.mats[x[:, 0]]  # (B, d, d)
        M_b = self.mats[x[:, 1]]  # (B, d, d)
        v_b = torch.einsum("bij,j->bi", M_b, self.psi0)
        v_ab = torch.einsum("bij,bj->bi", M_a, v_b)
        v_c = torch.einsum("cij,j->ci", self.mats, self.psi0)  # (V, d)
        temp = self.log_temp.exp().clamp(max=50.0)
        return temp * (v_ab @ v_c.T)


class QuantumHomoNet(nn.Module):
    """Zero-leakage quantum homomorphism network.
    Each token k has a learnable Hermitian generator H_k (d = 2^n_qubits),
    yielding a STRICT unitary gate U_k = exp(i H_k) in U(2^n_qubits).
    Readout is pure Born-rule transition probability:
        P(c | a, b) = |<psi_0 | U_c^dag U_a U_b | psi_0>|^2
    """

    def __init__(self, n_vocab: int, n_qubits: int = 2):
        super().__init__()
        self.n_vocab = n_vocab
        self.n_qubits = n_qubits
        self.d = 2 ** n_qubits
        # Parameterize Hermitian matrix H_k using real symmetric + i * skew-symmetric
        self.real_gen = nn.Parameter(torch.randn(n_vocab, self.d, self.d) * 0.25)
        self.imag_gen = nn.Parameter(torch.randn(n_vocab, self.d, self.d) * 0.25)
        # Learnable fiducial state (normalized)
        p_re = torch.randn(self.d)
        p_im = torch.randn(self.d)
        self.psi0_re = nn.Parameter(p_re)
        self.psi0_im = nn.Parameter(p_im)
        self.log_temp = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def get_unitaries(self) -> torch.Tensor:
        A = self.real_gen
        B = self.imag_gen
        H_re = 0.5 * (A + A.transpose(-1, -2))
        H_im = 0.5 * (B - B.transpose(-1, -2))
        H = torch.complex(H_re, H_im)
        return torch.matrix_exp(1j * H)  # (V, d, d) exact unitary in U(2^n)

    def get_psi0(self) -> torch.Tensor:
        psi = torch.complex(self.psi0_re, self.psi0_im)
        return psi / psi.norm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        U = self.get_unitaries()
        psi0 = self.get_psi0()
        U_a = U[x[:, 0]]
        U_b = U[x[:, 1]]
        psi_b = torch.einsum("bij,j->bi", U_b, psi0)
        psi_ab = torch.einsum("bij,bj->bi", U_a, psi_b)
        psi_c = torch.einsum("cij,j->ci", U, psi0)  # (V, d)
        # Complex inner product <psi_c | psi_ab>
        overlaps = psi_ab @ psi_c.conj().T  # (B, V)
        probs = (overlaps.real ** 2 + overlaps.imag ** 2)  # exact Born-rule fidelity!
        temp = self.log_temp.exp().clamp(max=100.0)
        return temp * probs


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_model(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int = 1500,
    lr: float = 0.02,
    weight_decay: float = 0.01,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X_tr), y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tr_acc = (model(X_tr).argmax(dim=1) == y_tr).float().mean().item()
        te_acc = (model(X_te).argmax(dim=1) == y_te).float().mean().item()
    return tr_acc, te_acc


def count_real_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def verify_on_pennylane(model: QuantumHomoNet, X_te: np.ndarray, y_te: np.ndarray, n_check: int = 60):
    """Compile the learned PyTorch unitaries into real `qml.QubitUnitary` gates
    on PennyLane `lightning.gpu` and confirm exact Born-rule fidelity agreement."""
    with torch.no_grad():
        U_np = model.get_unitaries().detach().cpu().numpy()
        psi0_np = model.get_psi0().detach().cpu().numpy()
        n_q = model.n_qubits
        dev = qml.device("lightning.gpu", wires=n_q)

        @qml.qnode(dev)
        def eval_state(a_idx: int, b_idx: int, c_idx: int):
            qml.StatePrep(psi0_np, wires=range(n_q))
            qml.QubitUnitary(U_np[b_idx], wires=range(n_q))
            qml.QubitUnitary(U_np[a_idx], wires=range(n_q))
            qml.adjoint(qml.QubitUnitary)(U_np[c_idx], wires=range(n_q))
            return qml.state()

        # Fast check on first 10 test points against PyTorch Born-rule probabilities
        pt_logits = model(torch.tensor(X_te[:n_check], device=next(model.parameters()).device))
        pt_preds = pt_logits.argmax(dim=1).cpu().numpy()
        temp = float(model.log_temp.exp().clamp(max=100.0).item())
        max_diff = 0.0
        for idx in range(min(10, n_check)):
            a, b = int(X_te[idx, 0]), int(X_te[idx, 1])
            c = int(pt_preds[idx])
            st = np.asarray(eval_state(a, b, c))
            pl_prob = float(np.abs(np.vdot(psi0_np, st)) ** 2)
            pt_prob = float(pt_logits[idx, c].cpu().item()) / temp
            max_diff = max(max_diff, abs(pl_prob - pt_prob))
        print(f"  [PennyLane lightning.gpu check] max |P_PL - P_PyTorch| = {max_diff:.2e} across 10 samples (n_qubits={n_q})")


def run_group(group: str, train_fracs: list[float], seeds: list[int], epochs: int, device: str):
    X, y, n_vocab = load_group(group)
    print(f"\n=== Group: {group} | n={len(X)} | classes={n_vocab} | chance={100/n_vocab:.1f}% ===")

    # Choose Hilbert dimension: n_qubits=2 (d=4) is compact; n_qubits=3 (d=8) has richer unitary capacity
    model_specs = [
        ("Classical MLP (h=32)", lambda: ClassicalMLP(n_vocab, hidden=32), 0.01, 0.01),
        ("Mini-Transformer (d=16, h=2)", lambda: MiniTransformer(n_vocab, d_model=16, n_heads=2), 0.01, 0.05),
        ("Non-Unitary MatrixNet (d=4)", lambda: NonUnitaryMatrixNet(n_vocab, d=4), 0.02, 0.02),
        ("Non-Unitary MatrixNet (d=8)", lambda: NonUnitaryMatrixNet(n_vocab, d=8), 0.02, 0.02),
        ("QuantumHomoNet (2q, d=4)", lambda: QuantumHomoNet(n_vocab, n_qubits=2), 0.05, 0.0),
        ("QuantumHomoNet (3q, d=8)", lambda: QuantumHomoNet(n_vocab, n_qubits=3), 0.05, 0.0),
    ]

    for tf in train_fracs:
        n_tr = int(len(X) * tf)
        print(f"\n--- train_frac={tf:.2f} ({n_tr} train / {len(X)-n_tr} test, {len(seeds)} seeds, {epochs} epochs) ---")
        print(f"{'Model':<30} {'Params':>7} {'Train%':>8} {'Test% (mean±std)':>20} {'Exact?':>7} {'Time':>6}")
        print("-" * 84)

        best_q_model = None
        best_q_split = None
        for label, ctor, lr, wd in model_specs:
            t0 = time.time()
            trs, tes = [], []
            n_params = 0
            for s in seeds:
                torch.manual_seed(s)
                np.random.seed(s)
                perm = np.random.default_rng(s).permutation(len(X))
                tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
                X_tr = torch.tensor(X[tr_idx], device=device)
                y_tr = torch.tensor(y[tr_idx], device=device)
                X_te = torch.tensor(X[te_idx], device=device)
                y_te = torch.tensor(y[te_idx], device=device)

                model = ctor().to(device)
                n_params = count_real_params(model)
                tr_acc, te_acc = train_model(model, X_tr, y_tr, X_te, y_te, epochs=epochs, lr=lr, weight_decay=wd)
                trs.append(tr_acc * 100.0)
                tes.append(te_acc * 100.0)
                if label == "QuantumHomoNet (3q, d=8)" and s == seeds[0]:
                    best_q_model = model
                    best_q_split = (X[te_idx], y[te_idx])
            n_exact = sum(1 for v in tes if v >= 99.5)
            elapsed = time.time() - t0
            print(f"{label:<30} {n_params:>7} {np.mean(trs):>7.1f}% {np.mean(tes):>10.1f}% ± {np.std(tes):>4.1f}% {n_exact:>3}/{len(seeds)} {elapsed:>5.1f}s")

        if group == "s4_comp" and tf == train_fracs[-1] and best_q_model is not None:
            verify_on_pennylane(best_q_model, best_q_split[0], best_q_split[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["z11_add", "d6_comp", "s4_comp"])
    parser.add_argument("--train-fracs", nargs="+", type=float, default=[0.25, 0.35, 0.50])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=1500)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    for g in args.groups:
        run_group(g, args.train_fracs, list(range(args.seeds)), args.epochs, device)


if __name__ == "__main__":
    main()
