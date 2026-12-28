import numpy as np
import pennylane as qml
import torch

torch.manual_seed(0)
n_q = 3
d = 2 ** n_q

def rand_unitary():
    A = torch.randn(d, d)
    B = torch.randn(d, d)
    H = torch.complex(0.5 * (A + A.T), 0.5 * (B - B.T))
    return torch.matrix_exp(1j * H).numpy().astype(np.complex128)

Ua, Ub, Uc = rand_unitary(), rand_unitary(), rand_unitary()
psi0 = (torch.randn(d) + 1j * torch.randn(d)).numpy().astype(np.complex128)
psi0 /= np.linalg.norm(psi0)

# PyTorch-style Born-rule overlap: |<psi0 | Uc^dag Ua Ub | psi0>|^2
psi_ab = Ua @ (Ub @ psi0)
psi_c = Uc @ psi0
p_ref = float(np.abs(np.vdot(psi_c, psi_ab)) ** 2)

# PennyLane lightning.gpu
dev = qml.device("lightning.gpu", wires=n_q)

@qml.qnode(dev)
def circ_state():
    qml.StatePrep(psi0, wires=range(n_q))
    qml.QubitUnitary(Ub, wires=range(n_q))
    qml.QubitUnitary(Ua, wires=range(n_q))
    qml.adjoint(qml.QubitUnitary)(Uc, wires=range(n_q))
    return qml.state()

st_pl = np.asarray(circ_state())
p_pl = float(np.abs(np.vdot(psi0, st_pl)) ** 2)

print(f"p_ref = {p_ref:.10f}")
print(f"p_pl  = {p_pl:.10f}")
print(f"diff  = {abs(p_ref - p_pl):.2e}")
print(f"max|Uc^dag Ua Ub psi0 - st_pl| = {np.max(np.abs(Uc.conj().T @ psi_ab - st_pl)):.2e}")
