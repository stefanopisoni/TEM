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


def numpy_blas_name():
    """Return the NumPy BLAS implementation used by this environment."""
    config = getattr(np.__config__, "CONFIG", {})
    return str(config.get("Build Dependencies", {}).get("blas", {}).get(
        "name", "unknown"
    )).lower()


BLAS_NAME = numpy_blas_name()


def production_ptm_dtype(blas_name=BLAS_NAME):
    """Select the safe dtype for randomized-SVD PTM compression.

    Real PTMs keep Quimb's randomized trial subspace real and therefore
    preserve Hermiticity.  The one exception is NumPy linked against Apple
    Accelerate: its float64 path is known to diverge at n=10, chi=400, so that
    backend remains complex128 for cheap validation and is rejected by the
    full Figure 3 runner.
    """
    name = str(blas_name).lower()
    if name == "unknown" or "accelerate" in name:
        return np.complex128
    return np.float64

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA = np.stack([I2, X, Y, Z])
LABELS = ("I", "X", "Y", "Z")

#: Single-qubit Pauli matrices by label.
PAULI_MATRICES = {L: SIGMA[i] for i, L in enumerate(LABELS)}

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


# ---------------------------------------------------------------------------
# Representation: the basis carried on the phys-4 legs, as an explicit object
# ---------------------------------------------------------------------------
# The production script selects the basis with a module-level ``REPRESENTATION``
# global that a dozen functions branch on.  That works for a script driven by
# editing its own header, but it makes the basis invisible at every call site
# and impossible to vary within one process -- which is exactly what the
# vec-vs-ptm cross-check needs to do.  Here the basis is a value.
#
# Every primitive whose *tensors* depend on the basis lives on this object.
# Everything else -- the MPS/MPO algebra, the recursion, the sampler -- does
# not depend on it at all, which is the whole point of the change of basis
# being site-local.

import quimb.tensor as qtn                                    # noqa: E402


class Representation:
    """A basis for the phys-4 legs, plus the primitives that depend on it.

    Parameters
    ----------
    name : {"ptm", "vec"}
        ``"ptm"`` stores an operator by its Pauli coefficients; ``"vec"`` by
        its Liouville amplitudes in the {|a><b|} basis, alpha = 2a + b.
    dtype : numpy dtype
        Working dtype.  Every PTM object is mathematically real, but the
        The module-level :data:`PTM` selects float64 on known non-Accelerate
        BLAS implementations.  With Apple Accelerate it stays complex128 for
        cheap validation, while the full randomized-SVD runner is blocked.
    """

    __slots__ = ("name", "dtype")

    def __init__(self, name="ptm", dtype=np.complex128):
        if name not in ("ptm", "vec"):
            raise ValueError(f"unknown representation {name!r}")
        self.name = name
        self.dtype = np.dtype(dtype) if name == "ptm" else np.dtype(complex)

    def __repr__(self):
        return f"Representation({self.name!r}, dtype={self.dtype})"

    def __eq__(self, other):
        return (isinstance(other, Representation)
                and (self.name, self.dtype) == (other.name, other.dtype))

    def __hash__(self):
        return hash((self.name, self.dtype))

    @property
    def is_ptm(self):
        return self.name == "ptm"

    # -- states and functionals ---------------------------------------------
    def zero_state(self, n):
        """|0><0|^{otimes n} as a phys-4 product MPS, bond 1 everywhere.

        In the vec basis that is the coefficient of |0><0|; in PTM it is
        (I + Z)/2, i.e. coefficients (1/2, 0, 0, 1/2).
        """
        site = (np.array([0.5, 0, 0, 0.5], dtype=self.dtype) if self.is_ptm
                else np.array([1, 0, 0, 0], dtype=complex))
        return self._product_mps(site, n)

    def identity_functional(self, n):
        """The functional whose pairing with a state MPS gives Tr[rho].

        vec(I) = (1, 0, 0, 1) per site in the vec basis; in PTM the identity
        carries a single Pauli coefficient, (1, 0, 0, 0).
        """
        site = (np.array([1.0, 0, 0, 0], dtype=self.dtype) if self.is_ptm
                else np.array([1, 0, 0, 1], dtype=complex))
        return self._product_mps(site, n)

    @staticmethod
    def _product_mps(site, n):
        return qtn.MatrixProductState(
            [site.reshape(1, 4)] + [site.reshape(1, 1, 4)] * (n - 2)
            + [site.reshape(1, 4)], shape="lrp")

    def observable(self, pauli_terms, n):
        """A = sum_i c_i P_i as a phys-4 MPS; bond = number of terms.

        ``pauli_terms`` is a list of (coefficient, length-n 'I/X/Y/Z' string).
        In PTM a Pauli string *is* a basis vector, so its coefficient tensor
        is the indicator of its own label and no change of basis applies.
        """
        k = len(pauli_terms)
        if self.is_ptm:
            table = {L: np.eye(4)[i] for i, L in enumerate(LABELS)}
            dt = self.dtype
        else:
            table, dt = _PAULI_VEC_TABLE, complex
        arrays = []
        for q in range(n):
            if q == 0:
                arr = np.zeros((1, k, 4), dtype=dt)
                for i, (c, ps) in enumerate(pauli_terms):
                    arr[0, i, :] = c * table[ps[q]]
            elif q == n - 1:
                arr = np.zeros((k, 1, 4), dtype=dt)
                for i, (_c, ps) in enumerate(pauli_terms):
                    arr[i, 0, :] = table[ps[q]]
            else:
                arr = np.zeros((k, k, 4), dtype=dt)
                for i, (_c, ps) in enumerate(pauli_terms):
                    arr[i, i, :] = table[ps[q]]
            arrays.append(arr)
        return qtn.MatrixProductState(arrays, shape="lrp")

    # -- gate superoperators ------------------------------------------------
    def gate_1q(self, U):
        """1-qubit unitary conjugation as a phys-4 superoperator, 4x4."""
        if self.is_ptm:
            return super_1q(U).astype(self.dtype)
        return np.kron(U, U.conj()).astype(complex)

    def gate_2q(self, U2):
        """2-qubit conjugation as G[a0', a1', a0, a1], shape (4, 4, 4, 4).

        In the vec basis the kron formula groups indices as
        ((a0,a1),(b0,b1)) while the MPS phys legs use alpha_q = 2 a_q + b_q,
        i.e. ((a0,b0),(a1,b1)) -- hence the explicit einsum rather than a kron.
        """
        if self.is_ptm:
            return super_2q(U2).astype(self.dtype)
        U4 = U2.reshape(2, 2, 2, 2)
        G = np.einsum('abcd,efgh->aebfcgdh', U4, U4.conj())
        return G.reshape(4, 4, 4, 4)

    # -- operators as MPOs --------------------------------------------------
    def eye4(self):
        return np.eye(4, dtype=self.dtype if self.is_ptm else complex)

    def identity_mpo(self, n):
        """Identity superoperator, bond 1.

        Basis independent (S I S^-1 = I), but built in this representation's
        dtype so it does not promote a real pipeline to complex.
        """
        I4 = self.eye4()
        return qtn.MatrixProductOperator(
            [I4.reshape(1, 4, 4) if q in (0, n - 1) else I4.reshape(1, 1, 4, 4)
             for q in range(n)], shape="lrud")

    def gate_1q_mpo(self, U, q, n):
        """A 1q gate on site q, identity elsewhere.  Bond 1."""
        S = self.gate_1q(U)
        I4 = np.eye(4, dtype=S.dtype)
        arrays = []
        for site in range(n):
            T = S if site == q else I4
            arrays.append(T.reshape(1, 4, 4) if site in (0, n - 1)
                          else T.reshape(1, 1, 4, 4))
        return qtn.MatrixProductOperator(arrays, shape="lrud")

    def gate_2q_mpo(self, U2, q, n):
        """A 2q gate on (q, q+1) split across the bond.  Bond <= 4."""
        G = self.gate_2q(U2)
        I4 = self.eye4()
        G_re = G.transpose(0, 2, 1, 3).reshape(16, 16)
        Uu, s, Vh = np.linalg.svd(G_re, full_matrices=False)
        chi = int((s > 1e-12).sum())
        Uu, s, Vh = Uu[:, :chi], s[:chi], Vh[:chi, :]
        sqrt_s = np.sqrt(s)
        A_site = (Uu * sqrt_s).reshape(4, 4, chi)
        B_site = (sqrt_s[:, None] * Vh).reshape(chi, 4, 4)
        A_lrud = A_site.transpose(2, 0, 1)
        arrays = []
        for site in range(n):
            if site == q:
                arrays.append(A_lrud if q == 0 else A_lrud[None, :, :, :])
            elif site == q + 1:
                arrays.append(B_site if site == n - 1
                              else B_site[:, None, :, :])
            else:
                arrays.append(I4.reshape(1, 4, 4) if site in (0, n - 1)
                              else I4.reshape(1, 1, 4, 4))
        return qtn.MatrixProductOperator(arrays, shape="lrud")

    def trace_covector(self):
        """Per-site functional whose pairing with a state gives Tr[.].

        This is the *covector* normalisation -- a factor 2 larger than the
        coefficient vector in PTM -- so that contracting it against a state
        MPS leaves no residual 2^n.  It is what the sampler marginalises with.
        """
        return (covector(np.eye(2, dtype=complex)).astype(complex)
                if self.is_ptm
                else np.array([1.0, 0.0, 0.0, 1.0], dtype=complex))

    def operator_functional(self, M):
        """A 2x2 operator as the per-site functional that pairs with a state.

        ptm: Tr[sigma_a M], twice the PTM coefficient, absorbing the per-site
             factor 2 -- and no transpose, the Pauli basis being self-dual.
        vec: vec(M)^*, since Tr[M^dag rho] = Tr[M rho] for Hermitian M.
        """
        if self.is_ptm:
            return covector(M).astype(complex)
        return np.asarray(M, dtype=complex).ravel().conj()

    # -- pairing ------------------------------------------------------------
    def expect(self, B, rho, n):
        """Tr[B rho] by TN contraction; nothing of size 2^n is materialised.

        vec: Tr[B rho] = sum_alpha vec(B^T)[alpha] vec(rho)[alpha], and the
        per-site transpose B -> B^T is the leg permutation [0, 2, 1, 3].
        ptm: both operands are coefficient vectors and the Pauli basis is its
        own dual up to Tr[sigma_a sigma_a] = 2 per site, hence the 2^n.
        """
        b = B.copy()
        if not self.is_ptm:
            perm = [0, 2, 1, 3]
            for site in range(n):
                t = b[site]
                ax = t.inds.index(b.site_ind(site))
                t.modify(data=np.take(t.data, perm, axis=ax))
        site_inds = {b.site_ind(i) for i in range(n)}
        inner = [ix for ix in b.ind_map.keys() if ix not in site_inds]
        b.reindex_({ix: ix + "_btr" for ix in inner})
        res = (b | rho.copy()) ^ all
        val = complex(res.data if isinstance(res, qtn.Tensor) else res)
        return val * (2.0 ** n) if self.is_ptm else val


#: vec(sigma_a) per label, for the vec-basis observable builder.
_PAULI_VEC_TABLE = {L: PAULI_VEC[i] for i, L in enumerate(LABELS)}

#: The two representations, ready to use.
PTM = Representation("ptm", dtype=production_ptm_dtype())
VEC = Representation("vec")
