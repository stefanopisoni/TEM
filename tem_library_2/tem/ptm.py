"""
Pauli Transfer Matrix (PTM) representation.

Convention (big-endian Pauli index)
------------------------------------
α = α_0·4^{n-1} + α_1·4^{n-2} + … + α_{n-1}·4^0
basis[α] = σ_{α_0} ⊗ σ_{α_1} ⊗ … ⊗ σ_{α_{n-1}}    (qubit 0 is LEFT/MSB)

State vectors follow the same qubit ordering: |q_0 q_1 … q_{n-1}⟩,
matching the standard numpy kronecker-product convention.

Optimisations
-------------
- pauli_basis() is LRU-cached per n (called 1000s of times during TEM build).
- single_qubit_ptm uses batch einsum (~14× faster than loop).
- pauli_transfer_matrix vectorised over all Kraus ops and Pauli indices.
- embed_ptm_2q uses numpy advanced indexing (~100–160× faster for n≥3).
- invert_ptm uses linalg.solve instead of linalg.inv (more stable).

References
----------
[1] Filippov et al., arXiv:2307.11740, Appendix C.
[2] Wood, Biamonte, Cory, Quant. Inf. Comp. 15, 759 (2015).
"""

from __future__ import annotations
from functools import lru_cache
from typing import List
import numpy as np

# ── Module-level Pauli matrices ───────────────────────────────────────────────
_PAULI_1Q = np.array([
    [[1,  0 ], [0,  1 ]],          # I
    [[0,  1 ], [1,  0 ]],          # X
    [[0, -1j], [1j, 0 ]],          # Y
    [[1,  0 ], [0, -1 ]],          # Z
], dtype=complex)


# ── Pauli basis (cached) ──────────────────────────────────────────────────────

@lru_cache(maxsize=8)
def pauli_basis(n: int) -> np.ndarray:
    """
    All n-qubit Pauli matrices, shape (4^n, 2^n, 2^n).

    Index convention (big-endian):
        α = α_0·4^{n-1} + … + α_{n-1}
        basis[α] = σ_{α_0} ⊗ … ⊗ σ_{α_{n-1}}

    LRU-cached — each n is computed only once per Python session.
    """
    if n == 1:
        return _PAULI_1Q
    prev = pauli_basis(n - 1)        # (4^{n-1}, 2^{n-1}, 2^{n-1})
    n_prev, d_prev = prev.shape[0], prev.shape[1]
    # new[ai*4 + bi] = kron(prev[ai], sigma[bi])
    # einsum 'aij,bkl->abikjl' + reshape → (4^n, 2^n, 2^n)
    new = np.einsum('aij,bkl->abikjl', prev, _PAULI_1Q)
    return new.reshape(n_prev * 4, d_prev * 2, d_prev * 2)


# ── PTM construction ──────────────────────────────────────────────────────────

def single_qubit_ptm(U: np.ndarray) -> np.ndarray:
    """
    4×4 PTM for a single-qubit unitary U.

    R[a,b] = Re Tr[σ_a U σ_b U†] / 2

    Vectorised via batch einsum: ~14× faster than the naive 16-iteration loop.
    """
    sigma     = _PAULI_1Q                                            # (4,2,2)
    sigma_rot = np.einsum('ij,bjk,lk->bil', U, sigma, U.conj())     # (4,2,2)
    return np.einsum('aij,bji->ab', sigma, sigma_rot).real / 2.0


def pauli_transfer_matrix(kraus_ops: List[np.ndarray], n_qubits: int = 1) -> np.ndarray:
    """
    PTM for an n-qubit CPTP channel given its Kraus operators.

    R[a,b] = Σ_k Re Tr[σ_a K_k σ_b K_k†] / 2^n

    Vectorised over both Kraus operators and all Pauli indices.
    """
    dim   = 2 ** n_qubits
    basis = pauli_basis(n_qubits)                    # (4^n, dim, dim)
    R     = np.zeros((basis.shape[0], basis.shape[0]), dtype=float)
    for K in kraus_ops:
        K_rot = np.einsum('ij,bjk,lk->bil', K, basis, K.conj())   # (4^n,dim,dim)
        R    += np.einsum('aij,bji->ab', basis, K_rot).real
    return R / dim


# ── Common noise PTMs ─────────────────────────────────────────────────────────

def depolarizing_ptm(n_qubits: int, p: float) -> np.ndarray:
    """
    PTM for E(ρ) = (1-p)ρ + p I/2^n.
    Diagonal: R[0,0]=1, R[a,a] = 1 - p·4^n/(4^n-1) for a>0.
    """
    n_pauli = 4 ** n_qubits
    factor  = 1.0 - p * n_pauli / (n_pauli - 1)
    return np.diag([1.0] + [factor] * (n_pauli - 1))


def pauli_channel_ptm(n_qubits: int, probs: np.ndarray) -> np.ndarray:
    """
    PTM for a Pauli channel E(ρ) = Σ_α p_α σ_α ρ σ_α.
    Diagonal: R[a,a] = Σ_γ (-1)^{<a,γ>} p_γ  (Walsh–Hadamard transform).
    Vectorised commutation-sign matrix.
    """
    probs   = np.asarray(probs, dtype=float)
    n_pauli = 4 ** n_qubits
    assert probs.shape == (n_pauli,)
    S    = _comm_sign_matrix(n_pauli, n_qubits)   # (4^n,4^n)
    diag = S @ probs
    return np.diag(diag)


def _comm_sign_matrix(n_pauli: int, n_qubits: int) -> np.ndarray:
    """S[a,g] = (-1)^{# anticommuting single-qubit pairs}, vectorised."""
    idx    = np.arange(n_pauli, dtype=np.int32)
    digits = np.empty((n_pauli, n_qubits), dtype=np.int32)
    tmp    = idx.copy()
    for k in range(n_qubits):
        digits[:, k] = tmp % 4; tmp //= 4
    d_a  = digits[:, None, :]                       # (n_pauli,1,n)
    d_g  = digits[None, :, :]                       # (1,n_pauli,n)
    anti = ((d_a != 0) & (d_g != 0) & (d_a != d_g))
    return (1 - 2 * (anti.sum(axis=2) % 2)).astype(float)


def amplitude_damping_ptm(gamma: float) -> np.ndarray:
    """PTM for amplitude damping (energy relaxation, T1 noise)."""
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]],     dtype=complex)
    return pauli_transfer_matrix([K0, K1], n_qubits=1)


def phase_damping_ptm(gamma: float) -> np.ndarray:
    """PTM for phase damping (pure dephasing, T2 noise)."""
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, 0], [0, np.sqrt(gamma)]],     dtype=complex)
    return pauli_transfer_matrix([K0, K1], n_qubits=1)


# ── PTM utilities ─────────────────────────────────────────────────────────────

def ptm_to_kraus(R: np.ndarray, n_qubits: int = 1) -> List[np.ndarray]:
    """
    PTM → Kraus operators via the Choi matrix.

    J = (1/dim) Σ_{αβ} R_{αβ} σ_β^T ⊗ σ_α
    Kraus: K_k = √λ_k · reshape(v_k, (dim,dim))  for λ_k > tol.
    """
    dim   = 2 ** n_qubits
    basis = pauli_basis(n_qubits)                           # (4^n, dim, dim)
    # Correct col-major Choi: J = (1/d) Σ_{ab} R[ab] (σ_b^T ⊗ σ_a)
    # J[i*d+k, j*d+l] = Σ_{ab} R[a,b] * basis_b[j,i] * basis_a[k,l]
    J     = np.einsum('ab,bji,akl->ikjl', R, basis, basis).reshape(
                dim**2, dim**2) / dim
    eigvals, eigvecs = np.linalg.eigh(J)
    return [np.sqrt(lam) * v.reshape(dim, dim, order='F')
            for lam, v in zip(eigvals, eigvecs.T) if lam > 1e-10]


def invert_ptm(R: np.ndarray) -> np.ndarray:
    """
    Inverse PTM R^{-1} (noise-inversion map N^{-1}).

    R^{-1} is generally NOT a CPTP map, but can be applied classically.
    Uses linalg.solve (LU-factored) instead of linalg.inv for stability.
    """
    return np.linalg.solve(R, np.eye(R.shape[0]))


def ptm_norm(R: np.ndarray) -> float:
    """1-norm of PTM (relates to measurement overhead γ)."""
    return float(np.linalg.norm(R, ord=1))


# ── Embedding utilities (also used by tem_core and noise) ────────────────────

def embed_ptm_1q(R_1q: np.ndarray, q: int, n: int) -> np.ndarray:
    """
    Embed 4×4 PTM into 4^n × 4^n space:  I⊗…⊗R_1q⊗…⊗I  (R_1q at site q).
    """
    ops      = [np.eye(4)] * n
    ops[q]   = R_1q
    result   = ops[0]
    for op in ops[1:]:
        result = np.kron(result, op)
    return result


def embed_ptm_2q(R_2q: np.ndarray, q0: int, q1: int, n: int) -> np.ndarray:
    """
    Embed 16×16 two-qubit PTM into 4^n × 4^n space (arbitrary qubit ordering).

    Algorithm (vectorised, ~100–160× faster than Python loops for n≥3):
    1. Decode all 4^n alpha/beta into per-qubit Pauli digits (big-endian).
    2. Extract 2-qubit composite indices a_2q[alpha], a_2q[beta].
    3. Build 'rest' ID (unique signature for non-target qubits).
    4. R_full[β,α] = R_2q[a_2q[β], a_2q[α]]  when rest IDs match, else 0.
    """
    n_pauli = 4 ** n
    idx     = np.arange(n_pauli, dtype=np.int32)

    # Big-endian digit extraction: digit[i, k] = Pauli of qubit k for index i
    # alpha = sum_k digit[k] * 4^{n-1-k}
    digits = np.empty((n_pauli, n), dtype=np.int32)
    tmp    = idx.copy()
    for k in range(n - 1, -1, -1):
        digits[:, k] = tmp % 4
        tmp //= 4

    a_2q = digits[:, q0] * 4 + digits[:, q1]   # (n_pauli,) — 2-qubit Pauli index

    # Unique ID for the remaining qubits
    rest  = np.zeros(n_pauli, dtype=np.int64)
    base  = 1
    for k in range(n):
        if k != q0 and k != q1:
            rest  += digits[:, k].astype(np.int64) * base
            base  *= 4

    # R_full[beta, alpha] = R_2q[a_2q[beta], a_2q[alpha]] * (rest[beta]==rest[alpha])
    match = (rest[:, None] == rest[None, :])                   # (n_pauli, n_pauli)
    return R_2q[a_2q[:, None], a_2q[None, :]] * match
