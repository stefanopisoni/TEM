"""
Matrix Product Operator (MPO) for TEM.

Represents an n-qubit PTM channel as a product of local tensors:
    R[α_0...α_{n-1}, β_0...β_{n-1}] =
      Σ_a A[0][a0,α0,β0] · A[1][a0,a1,α1,β1] · ... · A[n-1][a_{n-2},α_{n-1},β_{n-1}]

Shapes:  A[0] (χr,d,d)  |  A[m] (χl,χr,d,d)  |  A[n-1] (χl,d,d)
d=4 (Pauli PTM basis).

References: Filippov et al. arXiv:2307.11740 Appendix G.
"""
from __future__ import annotations
from typing import List, Optional
import numpy as np

_D_PHYS = 4


# ─── MPO SVD decomposition ───────────────────────────────────────────────────

def mpo_svd_decompose(ptm: np.ndarray, n: int, d: int,
                      chi_max: Optional[int] = None,
                      tol: float = 1e-12) -> List[np.ndarray]:
    """
    Left-to-right SVD decomposition of a (d^n, d^n) PTM.

    Algorithm
    ---------
    1. Reshape PTM → tensor T[α0,β0, α1,β1, ..., α_{n-1},β_{n-1}]  (per-site)
    2. Flatten first site: M = T.reshape(d², (d²)^{n-1})
    3. For each site:  SVD  M = U S Vt,  truncate,  save tensor from U,
       carry  M_next = diag(S) @ Vt  into next iteration.
    4. At site 0:  tensor = U^T.reshape(rank, d, d)          shape (χr, d, d)
       At site m:  tensor = U.reshape(χl, d, d, rank)        shape (χl, χr, d, d)
                             .transpose(0,3,1,2)
       At site n-1: tensor = M.reshape(χl, d, d)             shape (χl, d, d)
    """
    d2 = d * d

    # Reshape PTM to interleaved per-site tensor
    # ptm[Σ αk d^k, Σ βk d^k] → T[α0, α1, ..., β0, β1, ...]
    # → interleave → T[α0,β0, α1,β1, ...] using perm [0,n,1,n+1,...]
    T = ptm.reshape([d] * (2 * n))
    perm = []
    for k in range(n):
        perm.extend([k, n + k])
    T = T.transpose(perm)  # shape: (d,d)×n  i.e. 2n axes each of size d

    tensors = []
    chi_left = 1
    # Initial working matrix: first site on rows, rest on cols
    M = T.reshape(d2, d2 ** (n - 1))

    for site in range(n):
        remaining = n - 1 - site

        if remaining == 0:
            # Last site: absorb into a (χl, d, d) tensor
            tensor = M.reshape(chi_left, d, d)
            tensors.append(tensor)
            break

        rows = chi_left * d2
        cols = d2 ** remaining
        M_mat = M.reshape(rows, cols)

        U, s, Vh = np.linalg.svd(M_mat, full_matrices=False)

        # Truncate rank
        rank = len(s)
        if chi_max is not None:
            rank = min(rank, chi_max)
        if tol > 0 and s[0] > 0:
            n_sig = int(np.sum(s > tol * s[0]))
            if n_sig > 0:
                rank = min(rank, n_sig)
        rank = max(rank, 1)

        U = U[:, :rank]      # (chi_left*d2, rank)
        s_tr = s[:rank]
        Vh = Vh[:rank, :]    # (rank, cols)

        if site == 0:
            # U shape: (d2, rank) → tensor (rank, d, d)
            # Index: U[i*d+j, r] = T[..i, ..j.. → first site index pair]
            # We want A[r, i, j] = U[i*d+j, r]  i.e. A = U.T reshaped
            tensor = U.T.reshape(rank, d, d)
        else:
            # U shape: (chi_left * d2, rank)
            # Reshape to (chi_left, d, d, rank) then transpose to (chi_left, rank, d, d)
            tensor = U.reshape(chi_left, d, d, rank).transpose(0, 3, 1, 2)
        tensors.append(tensor)

        chi_left = rank
        M = (s_tr[:, None]) * Vh   # (rank, cols) — carry to next site

    return tensors


def mpo_contract(tensors: List[np.ndarray], n: int, d: int) -> np.ndarray:
    """
    Contract MPO tensors → full (d^n, d^n) matrix.

    shapes:  A[0] (χr,d,d)  |  A[m] (χl,χr,d,d)  |  A[n-1] (χl,d,d)
    """
    if n == 1:
        t = tensors[0]
        return t[0] if len(t.shape) == 3 else t   # drop trivial bond

    # Running accumulator C[χ, D_out, D_in]
    # Start: C = A[0]  shape (χr, d, d)
    C = tensors[0]   # (χr, d, d)

    for m in range(1, n):
        tm = tensors[m]
        if m == n - 1:
            # tm: (χl, d, d)
            # Σ_a C[a, I, J] * tm[a, K, L]  →  result[I*K, J*L]
            res = np.einsum('aij,akl->ikjl', C, tm)
            result = res.reshape(C.shape[1] * tm.shape[1],
                                 C.shape[2] * tm.shape[2])
        else:
            # tm: (χl, χr, d, d)
            # Σ_a C[a, I, J] * tm[a, b, K, L]  →  C_new[b, I*K, J*L]
            res = np.einsum('aij,abkl->bikjl', C, tm)
            chi_r = tm.shape[1]
            C = res.reshape(chi_r,
                            C.shape[1] * tm.shape[2],
                            C.shape[2] * tm.shape[3])

    return result


# Aliases used in tests
_svd_decompose_ptm = mpo_svd_decompose
_contract_mpo_full = mpo_contract


# ─── MPOLayer (convenience wrapper) ──────────────────────────────────────────

class MPOLayer:
    """Single-layer MPO: a PTM channel stored as MPO tensors."""

    def __init__(self, tensors, n_qubits, d_phys=_D_PHYS):
        self.tensors = tensors
        self.n_qubits = n_qubits
        self.d_phys = d_phys

    @property
    def max_bond_dim(self):
        dims = []
        for t in self.tensors:
            dims.extend(t.shape[:2] if len(t.shape) == 4 else [t.shape[0]])
        return max(dims) if dims else 1

    @classmethod
    def from_full_ptm(cls, ptm, n_qubits, chi_max=None, tol=1e-12):
        tensors = mpo_svd_decompose(ptm, n_qubits, _D_PHYS,
                                    chi_max=chi_max, tol=tol)
        return cls(tensors, n_qubits, _D_PHYS)

    @classmethod
    def identity(cls, n_qubits):
        d = _D_PHYS
        eye = np.eye(d)
        tensors = []
        for m in range(n_qubits):
            if m == 0:
                tensors.append(eye.reshape(1, d, d))
            elif m == n_qubits - 1:
                tensors.append(eye.reshape(1, d, d))
            else:
                tensors.append(eye.reshape(1, 1, d, d))
        return cls(tensors, n_qubits, d)

    def to_full_ptm(self):
        return mpo_contract(self.tensors, self.n_qubits, self.d_phys)

    def __repr__(self):
        return (f"MPOLayer(n_qubits={self.n_qubits}, "
                f"max_bond_dim={self.max_bond_dim})")


# ─── MPO (TEM mitigation map) ────────────────────────────────────────────────

class MPO:
    """
    MPO for the TEM mitigation map M.

    Stores the full (4^n × 4^n) PTM internally (exact for small n)
    and supports layer-by-layer composition with optional SVD compression.

    Parameters
    ----------
    n_qubits : int
    chi_max : int
        Maximum bond dimension. Larger → more accurate, slower.
    tol : float
        SVD truncation tolerance.
    """

    def __init__(self, n_qubits, chi_max=16, tol=1e-10):
        self.n_qubits = n_qubits
        self.chi_max = chi_max
        self.tol = tol
        self._matrix = None
        self._tensors = None

    @classmethod
    def identity(cls, n_qubits, chi_max=16):
        mpo = cls(n_qubits, chi_max)
        mpo._matrix = np.eye(4 ** n_qubits)
        return mpo

    def compose_left(self, ptm):
        """M ← ptm ∘ M"""
        self._matrix = ptm @ self.to_full_matrix()
        self._tensors = None
        return self

    def compose_right(self, ptm):
        """M ← M ∘ ptm"""
        self._matrix = self.to_full_matrix() @ ptm
        self._tensors = None
        return self

    def compress(self):
        """Truncate internal representation to chi_max bond dimension."""
        self._tensors = mpo_svd_decompose(
            self.to_full_matrix(), self.n_qubits, _D_PHYS,
            chi_max=self.chi_max, tol=self.tol)
        return self

    def to_full_matrix(self):
        if self._matrix is not None:
            return self._matrix
        if self._tensors is not None:
            self._matrix = mpo_contract(self._tensors, self.n_qubits, _D_PHYS)
            return self._matrix
        return np.eye(4 ** self.n_qubits)

    def apply_to_observable(self, O_vec):
        """M†(O) = R_M^T @ O_vec"""
        return self.to_full_matrix().T @ O_vec

    def singular_values(self):
        """Singular values at each bond (normalised to first)."""
        full = self.to_full_matrix()
        n, d2 = self.n_qubits, _D_PHYS ** 2
        svs = []
        M = full.reshape([d2] * n)
        for site in range(n - 1):
            left = d2 ** (site + 1)
            right = d2 ** (n - site - 1)
            sv = np.linalg.svd(M.reshape(left, right), compute_uv=False)
            svs.append(sv / sv[0] if sv[0] > 0 else sv)
        return svs

    def __repr__(self):
        return f"MPO(n_qubits={self.n_qubits}, chi_max={self.chi_max})"
