"""Core models and finite-group datasets for QuantumHomoNet.

This module provides reusable, zero-leakage implementations of:
  - Finite groups: Z_11 (Abelian, order 11), D_6 (non-Abelian, order 12),
    S_4 (non-Abelian, order 24), and A_5 (simple non-Abelian, order 60).
  - GroupRepNet: unified weight-tied composition network supporting
    GL(d), SO(d), and U(d) parameterizations with linear or Born-rule readout.
  - Classical baselines: ClassicalMLP and GrokkingTransformer.
"""

from __future__ import annotations

import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _perm_parity(p: tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv % 2


def get_group_ops(name: str):
    """Return ``(order, mul_fn)`` for a finite group benchmark."""
    if name == "z11_add":
        n = 11
        return n, lambda a, b: (a + b) % n
    if name == "d6_comp":
        elems = [(k, m) for m in range(2) for k in range(6)]
        idx = {e: i for i, e in enumerate(elems)}

        def mul(a: int, b: int) -> int:
            k1, m1 = elems[a]
            k2, m2 = elems[b]
            return idx[((k1 + (k2 if m1 == 0 else -k2)) % 6, m1 ^ m2)]

        return 12, mul
    if name == "s4_comp":
        perms = list(itertools.permutations(range(4)))
        idx = {p: i for i, p in enumerate(perms)}

        def mul(a: int, b: int) -> int:
            pa, pb = perms[a], perms[b]
            return idx[tuple(pa[pb[k]] for k in range(4))]

        return 24, mul
    if name == "a5_comp":
        perms = [p for p in itertools.permutations(range(5)) if _perm_parity(p) == 0]
        assert len(perms) == 60
        idx = {p: i for i, p in enumerate(perms)}

        def mul(a: int, b: int) -> int:
            pa, pb = perms[a], perms[b]
            return idx[tuple(pa[pb[k]] for k in range(5))]

        return 60, mul
    raise ValueError(f"Unknown group: {name}")


def make_pairs(order: int, mul) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all ordered pairs (a, b) -> mul(a, b)."""
    X = [(a, b) for a in range(order) for b in range(order)]
    y = [mul(a, b) for a, b in X]
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64)


def sample_length_k(order: int, mul, length: int, n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample random composition sequences of length ``L`` (right-to-left)."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, order, size=(n_samples, length), dtype=np.int64)
    y = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        acc = int(X[i, -1])
        for pos in range(length - 2, -1, -1):
            acc = mul(int(X[i, pos]), acc)
        y[i] = acc
    return X, y


class GroupRepNet(nn.Module):
    """Weight-tied matrix composition network over GL(d), SO(d), or U(d).

    All token representations start from random initializations with zero
    hard-coded group structure. For a sequence (a_1, ..., a_L):
        v = M_{a_1} ... M_{a_L} v_0
    and class logits are scaled inner-product (linear) or squared-overlap (Born)
    scores against M_c v_0.
    """

    def __init__(self, n_vocab: int, d: int, group_type: str = "U", readout: str = "born"):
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
            raise ValueError(f"Unknown group_type: {group_type}")

    def get_operators_and_state(self):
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
        M, v0 = self.get_operators_and_state()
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


class GrokkingTransformer(nn.Module):
    """Power et al. (2022) style single-block Transformer for binary group ops."""

    def __init__(self, n_vocab: int, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(n_vocab + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, n_vocab, bias=False)
        self.eq_token = n_vocab

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eq = torch.full((x.shape[0], 1), self.eq_token, dtype=torch.long, device=x.device)
        seq = torch.cat([x, eq], dim=1)
        h = self.tok_emb(seq) + self.pos_emb
        h = self.enc(h)
        return self.head(h[:, 2, :])
