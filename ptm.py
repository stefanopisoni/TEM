"""Pauli-transfer-matrix (PTM) basis for the TEM pipeline.

The pipeline can carry operators in either of two bases on its phys-4 legs:

  "vec"  the Liouville basis {|a><b|}, index alpha = 2a + b, superoperators
         U(.)U^dag -> kron(U, U*).  What the code originally used.

  "ptm"  the Pauli basis {I, X, Y, Z}.  An operator is stored by its
         coefficients b_P in B = sum_P b_P P, i.e. b_P = Tr[P B] / 2^n.

The change of basis is site-local, so it leaves every bond structure and every
MPS/MPO algorithm untouched -- only the tensors that *enter* the pipeline
change.  What PTM buys:

  * The SPL noise becomes diagonal.  Lambda_k multiplies a Pauli string by 1
    if it commutes with P_k and by exp(-2 lambda) if it anticommutes; the
    inverse is the same with exp(+2 lambda).  No mixing, only amplification --
    which is exactly the split that makes the overhead analysis legible.
  * Everything is real.  Unitary PTMs are real orthogonal, the SPL diagonals
    are real, and every operator in the pipeline is Hermitian.
  * The inverse noise MPO stops needing complex numbers.  The vec builder
    splits w.I(x)I + (1-w).P(x)P symmetrically as sqrt(w), sqrt(1-w), and for
    the inverse 1 - w_inv < 0 makes that square root imaginary.  Splitting
    asymmetrically instead -- both scalars on the left site, ones on the
    right -- reproduces the same MPO with no square root at all.

Conventions, fixed here once:

  ket      operators are coefficient vectors, b_a = Tr[sigma_a M] / 2 per site.
           This is exactly pauli_weight.PAULI_W, so the Pauli-weight analysis
           applies to a PTM object with no rescaling.
  covector trace functionals are m_a = Tr[sigma_a M] per site -- a factor 2
           larger.  Pairing a covector against a ket gives Tr[M N] with no
           leftover constant, which is how the per-site factor 2^n from
           Tr[sigma_a sigma_a] = 2 is accounted for.
  traces   where both sides are kets (expect_B_rho_tn), the 2^n is explicit.
"""

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA = np.stack([I2, X, Y, Z])
LABELS = ("I", "X", "Y", "Z")

# vec(sigma_a) in the alpha = 2a + b convention
PAULI_VEC = np.array([
    [1,   0,   0,   1],
    [0,   1,   1,   0],
    [0, -1j,  1j,   0],
    [1,   0,   0,  -1],
], dtype=complex)

S_TO_PTM = PAULI_VEC.conj() / 2.0      # vec coefficients -> Pauli coefficients
S_TO_VEC = PAULI_VEC.T.copy()          # its inverse

_ATOL = 1e-12


def _real(a, what):
    """Drop an imaginary part that must be zero, loudly if it is not."""
    a = np.asarray(a)
    im = float(np.abs(a.imag).max()) if np.iscomplexobj(a) else 0.0
    if im > _ATOL:
        raise ValueError(f"{what} is not real (max |Im| = {im:.2e}); "
                         "a PTM convention is wrong")
    return np.ascontiguousarray(a.real, dtype=float)


# --- vectors ---------------------------------------------------------------
def ket(M):
    """Operator -> PTM coefficients b_a = Tr[sigma_a M] / 2."""
    return _real([np.trace(SIGMA[a] @ M) / 2.0 for a in range(4)], "ket")


def covector(M):
    """Operator -> trace functional m_a = Tr[sigma_a M].  Pairs with a ket to
    give Tr[M N] directly, absorbing the per-site factor 2."""
    return _real([np.trace(SIGMA[a] @ M) for a in range(4)], "covector")


# --- superoperators --------------------------------------------------------
def super_1q(U):
    """1-qubit unitary conjugation as a PTM: R[a, b] = Tr[sigma_a U sigma_b U^dag] / 2.

    Real and orthogonal, since conjugation preserves the Hilbert-Schmidt inner
    product and maps Hermitian operators to Hermitian operators.
    """
    R = np.empty((4, 4), dtype=complex)
    for b in range(4):
        img = U @ SIGMA[b] @ U.conj().T
        for a in range(4):
            R[a, b] = np.trace(SIGMA[a] @ img) / 2.0
    return _real(R, "1q PTM")


def super_2q(U2):
    """2-qubit unitary conjugation as a PTM, returned in the per-site index
    layout the MPS uses: G[a0', a1', a0, a1], shape (4, 4, 4, 4)."""
    G = np.empty((4, 4, 4, 4), dtype=complex)
    for b0 in range(4):
        for b1 in range(4):
            img = U2 @ np.kron(SIGMA[b0], SIGMA[b1]) @ U2.conj().T
            for a0 in range(4):
                for a1 in range(4):
                    G[a0, a1, b0, b1] = np.trace(
                        np.kron(SIGMA[a0], SIGMA[a1]) @ img) / 4.0
    return _real(G, "2q PTM")


def from_vec_super(M_vec, n_sites=1):
    """Transform a vec-basis superoperator to PTM by similarity.

    Independent route to super_1q / super_2q: agreement between the two is
    what makes a convention error visible rather than silent.
    """
    S, Si = S_TO_PTM, S_TO_VEC
    for _ in range(n_sites - 1):
        S, Si = np.kron(S, S_TO_PTM), np.kron(Si, S_TO_VEC)
    return _real(S @ M_vec @ Si, "similarity-transformed PTM")


# --- sparse Pauli-Lindblad noise, diagonal in this basis --------------------
def commutation_signs(p):
    """s[a] = +1 if sigma_a commutes with sigma_p, -1 if it anticommutes.

    Two Paulis commute iff either is the identity or they are equal.
    """
    s = -np.ones(4)
    s[0] = 1.0
    s[p] = 1.0
    return s


def spl_diagonal(p, w):
    """Diagonal of a single-site SPL factor: d[a] = w + (1 - w) s[a].

    Gives 1 on Paulis commuting with sigma_p and 2w - 1 on those that do not,
    which is exp(-2 lambda) forward and exp(+2 lambda) for the inverse.  The
    inverse needs no special casing here: w_inv > 1 makes 1 - w_inv negative,
    but nothing takes a square root of it.
    """
    return w + (1.0 - w) * commutation_signs(p)
