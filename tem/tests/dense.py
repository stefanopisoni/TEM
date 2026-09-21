"""A dense, first-principles reference implementation of the whole pipeline.

Every other test in this package compares one tensor network against another.
That catches refactoring mistakes but cannot catch a shared misconception: if
the convention is wrong in ``tem.basis`` it is wrong in whatever the result is
compared against, and both sides agree on the wrong answer.  This module is the
independent leg.  It

  * imports nothing from ``tem`` -- deliberately, so that no convention can
    leak across;
  * carries states as honest ``2^n x 2^n`` density matrices and observables as
    ``2^n x 2^n`` Hermitian matrices, never as coefficient vectors;
  * applies noise by its definition, ``rho -> w rho + (1 - w) P rho P``, one
    generator at a time;
  * enumerates the POVM outcome space in full, all ``K^n`` of it, so the
    shadow moments are sums rather than contractions.

It is exponential in ``n`` by construction and is meant to be.  Density-matrix
routines are usable to ``n ~ 6``; anything that builds a ``4^n x 4^n``
superoperator is capped at ``n = 4`` by :data:`MAX_SUPEROP_N`.

Conventions matched to the package, and each one checked rather than assumed:

    coefficients   c[a_1..a_n] = Tr[(sigma_a1 (x) ... (x) sigma_an) M] / 2^n
    pairing        Tr[B rho]   = 2^n sum_a B_a rho_a
    superoperator  S[a, b] such that S(sigma_b) = sum_a S[a, b] sigma_a
    adjoint        the Pauli basis is orthogonal, so S^dagger is S^T

Nothing here is optimised.  Clarity is the point: this file is the thing the
fast code is checked against, so it has to be obviously right.
"""

import itertools

import numpy as np

#: Building a 4^n x 4^n superoperator densely is O(16^n); refuse beyond this.
MAX_SUPEROP_N = 4

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA = np.stack([I2, X, Y, Z])
LABELS = ("I", "X", "Y", "Z")
INDEX = {L: i for i, L in enumerate(LABELS)}


# --- Pauli algebra ----------------------------------------------------------
def kron_all(mats):
    """Kronecker product of a sequence, left index most significant."""
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def pauli_matrix(string):
    """A Pauli string such as ``"XZI"`` as a dense 2^n x 2^n matrix."""
    return kron_all([SIGMA[INDEX[c]] for c in string])


def pauli_basis(n):
    """All 4^n Pauli strings as an array of shape (4^n, 2^n, 2^n).

    Ordered so that the flat index is ``sum_q a_q 4^(n-1-q)``, which is the
    order ``quimb``'s ``to_dense`` produces for a phys-4 MPS.
    """
    out = np.empty((4 ** n, 2 ** n, 2 ** n), dtype=complex)
    for i, idx in enumerate(itertools.product(range(4), repeat=n)):
        out[i] = kron_all([SIGMA[a] for a in idx])
    return out


def coeffs(M, n, basis=None):
    """Pauli coefficients c_a = Tr[sigma_a M] / 2^n, flat, length 4^n.

    This is the package's convention for *both* states and observables:
    ``M = sum_a c_a sigma_a`` exactly, with no extra normalisation.
    """
    P = pauli_basis(n) if basis is None else basis
    return np.einsum('aij,ji->a', P, np.asarray(M, dtype=complex)) / 2 ** n


def from_coeffs(c, n, basis=None):
    """Inverse of :func:`coeffs`: rebuild the operator from its coefficients."""
    P = pauli_basis(n) if basis is None else basis
    return np.einsum('a,aij->ij', np.asarray(c, dtype=complex), P)


def expect(B, rho):
    """Tr[B rho], computed on the matrices themselves."""
    return complex(np.trace(np.asarray(B) @ np.asarray(rho)))


# --- states and observables -------------------------------------------------
def zero_density(n):
    """|0><0|^{otimes n}."""
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1.0
    return rho


def observable_matrix(pauli_terms, n):
    """``sum_i c_i P_i`` from the package's (coefficient, string) term list."""
    M = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for c, s in pauli_terms:
        if len(s) != n:
            raise ValueError(f"term {s!r} is not {n} characters")
        M = M + c * pauli_matrix(s)
    return M


def embed(U, sites, n):
    """Place a 2^k x 2^k operator on ``sites`` of an n-qubit register.

    ``sites`` is ordered: ``sites[0]`` is the most significant index of ``U``.
    """
    k = len(sites)
    rest = [q for q in range(n) if q not in sites]
    M = np.kron(np.asarray(U, dtype=complex), np.eye(2 ** (n - k), dtype=complex))
    M = M.reshape([2] * n + [2] * n)
    order = list(sites) + rest
    perm = list(np.argsort(order))
    return M.transpose(perm + [n + p for p in perm]).reshape(2 ** n, 2 ** n)


# --- circuits ---------------------------------------------------------------
def layer_unitary(ops, n, inverse=False):
    """The layer's unitary block as one 2^n x 2^n matrix.

    Ops apply left to right, so the matrix product accumulates on the left.
    ``inverse`` reverses the order and daggers each gate, matching
    ``tem.map.apply_ops(inverse=True)``.
    """
    U = np.eye(2 ** n, dtype=complex)
    seq = list(reversed(ops)) if inverse else list(ops)
    for op in seq:
        if op[0] == "1q":
            _, q, G = op
            sites = (q,)
        elif op[0] == "2q":
            _, q0, q1, G = op
            sites = (q0, q1)
        else:
            raise ValueError(f"unknown op kind {op[0]!r}")
        G = np.asarray(G, dtype=complex)
        U = embed(G.conj().T if inverse else G, sites, n) @ U
    return U


# --- sparse Pauli-Lindblad noise --------------------------------------------
def spl_w(rate, inverse=False):
    """``w = (1 + e^{-2 lambda}) / 2``; the inverse is the same with -lambda."""
    lam = -float(rate) if inverse else float(rate)
    return 0.5 * (1.0 + np.exp(-2.0 * lam))


def apply_generator(rho, paulis, sites, n, w):
    """One SPL generator by its definition: ``w rho + (1 - w) P rho P``."""
    P = embed(kron_all([SIGMA[INDEX[c]] for c in paulis]), tuple(sites), n)
    return w * rho + (1.0 - w) * (P @ rho @ P)


def apply_channel(rho, gens, n, inverse=False):
    """Apply a whole SPL channel, one generator at a time.

    ``gens`` is a list of ``(paulis, sites, rate)`` -- plain data, so this
    routine never touches a package type.
    """
    for paulis, sites, rate in gens:
        rho = apply_generator(rho, paulis, sites, n, spl_w(rate, inverse))
    return rho


def anticommutes(string, paulis, sites):
    """Does the Pauli string anticommute with the generator's Pauli?

    Two Paulis anticommute iff both are non-identity and different; the strings
    anticommute iff the number of anticommuting sites is odd.
    """
    k = sum(1 for c, q in zip(paulis, sites)
            if string[q] != "I" and string[q] != c)
    return k % 2 == 1


def channel_diagonal(gens, n, inverse=False):
    """The channel's PTM diagonal, length 4^n, indexed as :func:`pauli_basis`.

    An SPL generator is diagonal in the Pauli basis with eigenvalue 1 on the
    commutant and ``2w - 1 = e^{-/+ 2 lambda}`` off it.  Derived here from the
    commutation structure alone; :func:`channel_superoperator` recomputes the
    same object by brute force, and the two are compared in the tests.
    """
    d = np.ones(4 ** n)
    strings = ["".join(LABELS[a] for a in idx)
               for idx in itertools.product(range(4), repeat=n)]
    for paulis, sites, rate in gens:
        w = spl_w(rate, inverse)
        eig = 2.0 * w - 1.0
        for i, s in enumerate(strings):
            if anticommutes(s, paulis, sites):
                d[i] *= eig
    return d


def gamma_pec(gens):
    """``exp(2 sum_k lambda_k)``, the PEC sampling overhead."""
    return float(np.exp(2.0 * sum(float(r) for _p, _s, r in gens)))


# --- superoperators in the Pauli basis --------------------------------------
def _check_n(n):
    if n > MAX_SUPEROP_N:
        raise ValueError(f"dense superoperators are capped at n = "
                         f"{MAX_SUPEROP_N}; got {n}")


def superoperator(apply_map, n, basis=None):
    """PTM matrix of an arbitrary map, column by column.

    ``S[a, b] = Tr[sigma_a Phi(sigma_b)] / 2^n``, so that coefficient vectors
    transform as ``c -> S c``.  This is the definition, applied literally: the
    map is evaluated on each of the 4^n basis operators in turn.
    """
    _check_n(n)
    P = pauli_basis(n) if basis is None else basis
    images = np.stack([apply_map(P[b]) for b in range(4 ** n)])
    return np.einsum('aij,bji->ab', P, images) / 2 ** n


def unitary_superoperator(U, n, basis=None):
    """PTM of ``rho -> U rho U^dag``.  Real and orthogonal."""
    U = np.asarray(U, dtype=complex)
    return superoperator(lambda M: U @ M @ U.conj().T, n, basis)


def channel_superoperator(gens, n, inverse=False, basis=None):
    """PTM of an SPL channel, by brute force rather than by the diagonal rule."""
    return superoperator(
        lambda M: apply_channel(M, gens, n, inverse), n, basis)


def mitigation_map(layers, n, basis=None):
    """The dense TEM map ``M`` in the Pauli basis, by the paper's recursion.

        M_l = V_l M_{l-1} V_l^{-1} Lambda_l^{-1},    M_0 = Id

    ``layers`` is a list of ``(ops, gens)``.  The adjoint used on the
    observable side is the transpose, the Pauli basis being orthogonal:
    ``Tr[A M(rho)] = Tr[M^T(A) rho]``.
    """
    _check_n(n)
    P = pauli_basis(n) if basis is None else basis
    M = np.eye(4 ** n)
    for ops, gens in layers:
        U = layer_unitary(ops, n)
        V = unitary_superoperator(U, n, P)
        V_inv = unitary_superoperator(U.conj().T, n, P)
        L_inv = channel_diagonal(gens, n, inverse=True)
        M = V @ M @ V_inv @ np.diag(L_inv)
    return M


def evolve(layers, n, noiseless=False):
    """Forward evolution of ``|0><0|^n`` through the layers, as a density matrix."""
    rho = zero_density(n)
    for ops, gens in layers:
        U = layer_unitary(ops, n)
        rho = U @ rho @ U.conj().T
        if not noiseless:
            rho = apply_channel(rho, gens, n)
    return rho


# --- IC-POVM frames ---------------------------------------------------------
def pauli_frame(probs):
    """Randomised Pauli frame.

    Outcome ordering matches the package: basis ``a`` in (X, Y, Z) occupies
    rows ``2a`` and ``2a + 1``, for the ``+`` and ``-`` eigenvectors.
    """
    px, py, pz = probs
    if not np.isclose(px + py + pz, 1.0) or min(probs) <= 0:
        raise ValueError("basis probabilities must be positive and sum to 1")
    effects, duals = [], []
    for sigma, pa in zip((X, Y, Z), probs):
        for sgn in (+1.0, -1.0):
            proj = 0.5 * (I2 + sgn * sigma)          # eigenprojector of sigma
            effects.append(pa * proj)
            duals.append(0.5 * (I2 + sgn * sigma / pa))
    return np.array(effects), np.array(duals)


def sic_frame():
    """Tetrahedral SIC-POVM: four effects, symmetric in every direction."""
    dirs = np.array([
        [0, 0, 1],
        [2 * np.sqrt(2) / 3, 0, -1 / 3],
        [-np.sqrt(2) / 3, np.sqrt(6) / 3, -1 / 3],
        [-np.sqrt(2) / 3, -np.sqrt(6) / 3, -1 / 3],
    ])
    effects = np.array([(I2 + v[0] * X + v[1] * Y + v[2] * Z) / 4 for v in dirs])
    return effects, np.array([6 * Pk - I2 for Pk in effects])


def tensor_outcomes(site_ops, n):
    """All ``K^n`` product operators, flat index ``sum_q k_q K^(n-1-q)``."""
    out = np.asarray(site_ops, dtype=complex)
    for _ in range(n - 1):
        K1, d1 = out.shape[0], out.shape[1]
        K2, d2 = site_ops.shape[0], site_ops.shape[1]
        out = np.einsum('aij,bkl->abikjl', out, site_ops).reshape(
            K1 * K2, d1 * d2, d1 * d2)
    return out


def shadow_moments(rho, B, effects, duals, n):
    """``E[xi]`` and ``E[xi^2]`` by enumerating every outcome.

    No factorisation, no contraction: the full ``K^n`` outcome space is built,
    each ``p_k = Tr[rho Pi_k]`` and ``xi_k = Tr[B D_k]`` evaluated, and the
    sums taken.  This is the independent check on ``tem.estimator.exact_moments``.
    """
    p, xi = outcome_weights(rho, B, effects, duals, n)
    return float(p @ xi), float(p @ xi ** 2)


def outcome_weights(rho, B, effects, duals, n):
    """``(p, xi)`` over the full flat outcome space."""
    PI = tensor_outcomes(effects, n)
    D = tensor_outcomes(duals, n)
    p = np.einsum('aij,ji->a', PI, np.asarray(rho, dtype=complex)).real
    xi = np.einsum('aij,ji->a', D, np.asarray(B, dtype=complex)).real
    return p, xi


def flat_outcome_index(ks, n_outcomes):
    """Shot outcomes (S, n) -> flat indices into the enumerated outcome space."""
    ks = np.asarray(ks)
    weights = n_outcomes ** np.arange(ks.shape[1] - 1, -1, -1)
    return ks @ weights


def conditional_moments(rho, B, effects, duals, cfg, n):
    """``(E[xi|cfg], E[xi^2|cfg], P(cfg))`` for one fixed basis configuration.

    A configuration fixes each site's measurement basis; the outcomes still
    free are the two signs, rows ``2a`` and ``2a + 1``.  Restricting the
    enumerated sum to those rows is the definition Eq. (B.3) conditions on.
    """
    p, xi = outcome_weights(rho, B, effects, duals, n)
    keep = np.zeros(len(p), dtype=bool)
    K = len(effects)
    for signs in itertools.product(range(2), repeat=n):
        idx = 0
        for a, s in zip(cfg, signs):
            idx = idx * K + (2 * int(a) + s)
        keep[idx] = True
    p_cfg = p[keep].sum()
    w = p[keep] / p_cfg
    return float(w @ xi[keep]), float(w @ xi[keep] ** 2), float(p_cfg)


# --- the Liouville (vec) basis, for the change-of-basis checks --------------
def vec_super_1q(U):
    """``rho -> U rho U^dag`` in the row-major vec basis: ``kron(U, U*)``."""
    U = np.asarray(U, dtype=complex)
    return np.kron(U, U.conj())


def vec_pauli_super(P):
    """``rho -> P rho P`` in the vec basis, for Hermitian ``P``."""
    P = np.asarray(P, dtype=complex)
    return np.kron(P, P.conj())


def vec_super_2q(U2):
    """Two-site vec superoperator in the per-site leg layout, (4, 4, 4, 4).

    Built by regrouping ``kron(U2, U2*)``, whose indices come out as
    ``((a0,a1),(b0,b1))``, into the ``((a0,b0),(a1,b1))`` order the phys-4 MPS
    needs.  That regrouping is the trap the package documents; deriving it a
    second way here is the point.
    """
    U2 = np.asarray(U2, dtype=complex)
    G = np.kron(U2, U2.conj()).reshape([2] * 8)
    return G.transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(4, 4, 4, 4)
