# QuantumHomoNet

**Born-Rule Projective Representation Discovery and Long-Horizon Stability for Finite Group Composition**

Code, raw experimental logs, figures, lab notes, and the LaTeX manuscript for the paper by **Laerti Shabani** (December 2026).

---

## Headline Discovery: Breaking the Linear Dimension Barrier ($PU(d)$)

Because the Born-rule overlap $|\langle \psi_c, \psi \rangle|^2$ is strictly invariant to global complex phase $e^{i\phi}$, `U+born` lifts zero-leakage learning from linear representations $U(d)$ to **projective representations $PU(d) = U(d)/U(1)$** (Schur multiplier $H^2(G, U(1))$). From pure random matrices, it discovers classic Schur covers **strictly below $d_{\min}^{\text{lin}}$** — while every linear-readout model (`U+linear`, `SO+linear`) scores **`0/5` exact**:

| Group ($|G|$, Pairs, $H^2$) | $d_{\min}^{\text{lin}} \to d$ | Schur Cover | `U+born` Exact | $\epsilon_{\text{proj}}$ ($\kappa=1$) | `L=100` (`U+born` / `GL_C+born`) | Exact Commutator $\gamma$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$S_4$** (24, 576, $\mathbb{Z}_2$) | $3 \to 2$ (1q) | **$2O \subset SU(2)$** | **4/10** (1q `Rot`: **6/10**, 75 p) | **0.0077** (`0.0032`) | **`100.0%`** / `11.7%` | `0.250` at $-1$, `0.750` at $+1$ |
| **$A_5$** (60, 3,600, $\mathbb{Z}_2$) | $3 \to 2$ (1q) | **$2I \subset SU(2)$** | **5/10** (1q `Rot`: **3/10**, 183 p) | **0.0017** (`0.0010`) | **`100.0%`** / `17.5%` | `0.125` at $-1$, `0.875` at $+1$ |
| **$A_6$** (360, 129,600, $\mathbb{Z}_6$) | $5 \to 3$ (25% tr) | **$3.A_6 \subset SU(3)$** | **5/10** (1200ep best: **`96.7%` L100**) | **0.0495** (`0.0210`) | **`48.3%`** (`96.7%` best) / `2.3%` | `0.222` at $e^{\pm 2\pi i/3}$, `0.778` at $+1$ |

- **$A_6$ projective $d=3$ beats linear $d=5$:** `U+born (d=3, 6,487 params, 3.A_6)` hits **`96.7%` at $L=100$** vs `13.7%` mean for `U+born (d=5, 18,011 params, w3=0.000)` and `0/3` exact for `SO+linear (d=5, 9,006 params)`.
- **Modern sequence baselines walled at $L=100$:** `DiagSSM`, `GRU`, and `LSTM` solve Abelian $\mathbb{Z}_{11}$ (`DiagSSM_d2`: `100%`) yet stay at chance (`1.4–4.8%`) on non-Abelian $S_4$ and $A_5$.
- **Init × temperature sweet spot ($\mathbb{CP}^1$):** `haar_t25` avoids the identity collapse suffered by `gauss_0.25` on $A_5$ (`0/10` for $\tau_0 \ge 25$), hitting **`6/10` exact** on $S_4$ and **`5/10` exact** on $A_5$.

---

## Core Benchmark Findings (All Retained)

All token representations start from **random initializations** with zero hard-coded `SWAP` gates, group generators, or Fourier frequencies.

| Group (Order, Chance) | Best Norm-Preserving Model | Params | Held-out $L=2$ % (Exact) | $L=5$ OOD % | Grokking Transformer (10k ep) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $\mathbb{Z}_{11}$ (11, 9.1%) | `U+born` ($d=2$) | **93** | **100.0 ± 0.0** (**20/20**) | **99.1** | 51.9 ± 21.3 (51,648 params, 0/3 @ 95%) |
| $D_6$ (12, 8.3%) | `SO+linear` ($d=3$) | **112** | **53.4 ± 33.7** (**5/20**) | **48.1** | 14.4 ± 3.3 (51,776 params, 0/3 @ 95%) |
| $S_4$ (24, 4.2%) | `U+born` ($d=3$) | **439** | **74.2 ± 34.2** (**12/20**) | **67.3** | 4.2 ± 1.7 (53,312 params, 0/3 @ 95%) |
| $A_5$ (60, 1.7%, 25% tr) | `U+born` ($d=3$) | **1,087** | **91.0 ± 17.1** (**4/5**) | **81.2** | — |
| $A_5$ (60, 1.7%, 50% tr) | `SO+linear` ($d=8$) | **3,849** | **100.0 ± 0.0** (**5/5**) | **96.1** | — |

- **Over-Parameterization Robustness Law ($d=8 \gg d_{\min}$):** Unconstrained `GL(d)` collapses to memorization while `U(d)` / `SO(d)` remain **1.9×–13.4×** more accurate across $\mathbb{Z}_{11}$, $D_6$, $S_4$, and $A_5$.
- **PennyLane `lightning.gpu` parity:** Learned PyTorch unitaries match `qml.QubitUnitary` Born-rule probabilities to **`8.33e-17`**.
- **Homomorphism & orbit-equivariance recovery:** `SO(d)` / `U(d)` cut true Frobenius homomorphism error by **8.9×–23×** on $\mathbb{Z}_{11}$ and tighten conjugacy-class character invariance on $S_4$ — while at $d=8 \gg d_{\min}$ on $A_5$ models reach 100% test accuracy via *orbit-equivariant* representations ($M_a M_b v_0 = M_{ab} v_0$).
- **Barren-plateau scaling (1 → 8 qubits):** At 8 qubits, the shallow `QuantumHomoNet` ansatz retains **`1,440×` larger** initial gradient variance than a deep hardware-efficient ansatz (`5.01e-3` vs `3.48e-6`).
- **Label-noise robustness:** Norm-preserving models outperform `GL(d)` at every noise rate (5%–30%); e.g., **99.0% vs 54.8%** on $\mathbb{Z}_{11}$ (`d=2`, 5% noise) and **62.7% vs 19.9%** on $S_4$ (`d=8`, 5% noise).
- **Native PQC (5 seeds each, no `matrix_exp`):** 1-qubit $\mathbb{Z}_{11}$ (**34 params**): **`100.0% ± 0.0%` (`5/5` exact)**; 2-qubit $S_4$ (**433 params**): **`56.7% ± 33.1%` (`1/5` exact)**; 2-qubit $D_6$ (**145 params**): `26.9% ± 8.5%` — all with healthy initial gradient norms (`0.587–0.956`).
- **Direct orbit-equivariance proof ($A_5$, $d=8$, 100% test acc):** `SO(8)` achieves orbit error **`0.233`** (`4.0×` lower than full operator error `0.938`), while `GL(8)` inflates orbit error to **`1.321`** (`5.7×` worse than `SO`).

---

## Repository Structure

```text
QNN/
├── src/
│   ├── __init__.py
│   └── quantum_homonet.py        # Core models & finite-group datasets
├── scripts/
│   ├── run_ablation.py           # GL/SO/U x linear/born x d={2,3,4,8} ablation
│   ├── run_length_gen.py         # Zero-shot OOD length generalization (L=2 -> 3,4,5)
│   ├── run_validation.py         # 20-seed study, A_5, and 10k-ep Grokking Transformer
│   ├── run_mechanics.py          # Homomorphism error, barren plateau, sample/noise tests
│   ├── run_orbit_and_pqc.py      # Orbit-equivariance proof & multi-seed native PQC
│   ├── run_pennylane_pqc.py      # PennyLane default.qubit gate-ansatz verification
│   ├── verify_pennylane.py       # Exact lightning.gpu parity check (8.33e-17)
│   ├── plot_paper.py             # Generates fig1–fig5 (PNG + PDF)
│   ├── plot_mechanics.py         # Generates fig6–fig8 (PNG + PDF)
│   ├── plot_orbit.py             # Generates fig9 (PNG + PDF)
│   ├── run_projective_discovery.py # d=2 projective cover discovery (2O, 2I)
│   ├── run_a6_valentiner.py        # A_6 (order 360) Valentiner 3.A_6 discovery
│   ├── run_projective_scale.py     # 10-seed Schur covers & L=2->100 stability
│   ├── run_a6_long.py              # A_6 d=3 (1200ep) vs linear d=5 comparison
│   ├── run_ssm_baselines.py        # DiagSSM, GRU, LSTM baselines (L=2->100)
│   ├── run_native_1q_schur.py      # 1-qubit qml.Rot Schur covers (no matrix_exp)
│   ├── run_fix_bimodal.py          # Haar vs Gaussian init sweep
│   ├── run_temp_test.py            # Init x temperature crystallization curve
│   ├── plot_projective.py          # Generates fig10 (PNG + PDF)
│   ├── plot_fig11.py               # Generates fig11 (PNG + PDF)
│   ├── run_prototype.py            # Initial zero-leakage prototype benchmark
│   ├── diag_reservoir_mcm.py       # Diagnostic: random scrambled reservoir (negative)
│   ├── diag_covphase_mcm.py        # Diagnostic: CovPhase vs scrambled vs MCM
│   └── diag_swap_control.py        # Diagnostic: circular SWAP control & MCM break
├── results/                      # Raw JSON logs for all reported runs
├── paper/
│   ├── main.tex                  # Complete LaTeX manuscript (inline refs + full Appendix)
│   ├── main.pdf                  # Compiled PDF
│   └── figures/                  # fig1–fig11 in PNG (300 dpi) and vector PDF
├── requirements.txt
└── .gitignore
```

---

## Quickstart

```bash
python3 -m venv qml_env
source qml_env/bin/activate
pip install -r requirements.txt

# Verify exact PennyLane lightning.gpu parity
python scripts/verify_pennylane.py

# Regenerate all paper figures from saved JSON logs
python scripts/plot_paper.py
python scripts/plot_mechanics.py
python scripts/plot_orbit.py
python scripts/plot_projective.py
python scripts/plot_fig11.py

# Re-run projective discovery & scaling experiments
python scripts/run_projective_discovery.py
python scripts/run_a6_valentiner.py
python scripts/run_projective_scale.py
python scripts/run_a6_long.py
python scripts/run_ssm_baselines.py
python scripts/run_native_1q_schur.py
python scripts/run_temp_test.py

# Re-run core experiments
python scripts/run_ablation.py --groups z11_add d6_comp s4_comp --dims 2 3 4 8 --seeds 5 --epochs 1200
python scripts/run_length_gen.py
python scripts/run_validation.py
python scripts/run_mechanics.py
python scripts/run_orbit_and_pqc.py
python scripts/run_pennylane_pqc.py
```

## Zenodo

Paper-DOI → [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25729502-blue)](https://doi.org/10.5281/zenodo.25729502)

Software-DOI → [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25729141-blue)](https://doi.org/10.5281/zenodo.25729141)

## Citation

If you find this paper or codebase useful in your research, please cite the paper:

```bibtex
@article{shabani2026quantumhomonet,
  title={QuantumHomoNet: Born-Rule Projective Representation Discovery and Long-Horizon Stability for Finite Group Composition},
  author={Shabani, Laerti},
  journal={Zenodo},
  year={2026},
  doi={10.5281/zenodo.25729502},
  url={https://doi.org/10.5281/zenodo.25729502}
}
```

## License

MIT License.
