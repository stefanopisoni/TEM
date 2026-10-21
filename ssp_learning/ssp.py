"""Support-sector-preserving (SSP) noise channels as MPOs.

An N-qubit channel E is *support-sector preserving* when its Pauli transfer
matrix connects only Pauli strings with the **same support**:

    E_ab = 0   unless   supp(a) = supp(b),        supp(a) = {q : a_q != 0}

so the PTM is block diagonal with one block per subset S of the qubits, of
size 3^|S| x 3^|S|.  Summing 9^|S| over all subsets gives 10^N parameters --
exponentially many, of which two-body marginals probe only the |S| <= 2
blocks, i.e. 1 + 9N + 81 binom(N,2) ~ 40 N^2 of them.

This module is the substrate for testing whether an MPO ansatz can supply the
missing ones.  Three facts make SSP the right class to try it on, and all
three are checked in `selftest()`:

  1. **Sector preservation is strictly local in an MPO.**  It needs no bond
     quantum number, unlike Pauli-weight preservation: it is enough that every
     core vanishes unless (a_q = 0) <-> (b_q = 0), i.e. that each core is block
     diagonal in the 1 (+) 3 splitting "site is identity / site is not".  A
     bond-chi SSP MPO therefore has exactly 10 chi^2 parameters per site, and
     at chi = 1 it reproduces the product SSP channels.

  2. **Marginalising = projecting the other legs onto (I, I).**  The channel
     obtained by preparing the complement maximally mixed and tracing it out,
     E_S = Tr_Sbar . E . (. (x) I/2^(N-|S|)), has PTM equal to the principal
     submatrix of E on strings supported inside S.  In MPO language that is
     the transfer matrix T_q = A_q[0, 0] on every site outside S.

  3. **Marginalising commutes with inversion.**  A block-diagonal matrix
     inverts blockwise, and the marginal collects whole blocks, so
     (E_S)^-1 = (E^-1)_S *exactly*.  Learning the inverse from locally
     inverted two-body data is therefore unbiased -- the property that makes
     sparse-Pauli-Lindblad learning work, here extended past diagonal PTMs.
     It also means E and E^-1 pose the *same* learning problem, so a failure
     is a failure of the ansatz, never of the inversion.

Conventions.  Orthonormal PTM, E_ab = tr[sigma_a E(sigma_b)] / 2^N, so channel
composition is matrix multiplication and the identity channel is the identity
matrix.  Everything is real: SSP channels are unital and Hermiticity
preserving.

Representation.  A channel is a list of cores, `cores[q]` of shape
(D_left, 4, 4, D_right) indexed [l, a_out, a_in, r], with D_left = 1 on the
first site and D_right = 1 on the last.  Plain numpy: at the bond dimensions
where identifiability is decided (chi <~ 10) the cores are tiny and an
explicit list is faster and far clearer than a tensor-network object.
`to_quimb` / `from_quimb` bridge to `quimb.tensor` for the downstream steps
(compression, DMRG, exp of a generator) where that stops being true.
"""

import numpy as np

# --- conventions -----------------------------------------------------------

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA = np.stack([I2, X, Y, Z])
LABELS = ("I", "X", "Y", "Z")

#: SSP_MASK[a, b] = 1 iff a Pauli-index pair keeps the site inside its sector.
#: Ten nonzeros: the (I, I) entry plus the 3x3 non-identity block.
SSP_MASK = np.array([[float((a == 0) == (b == 0)) for b in range(4)]
                     for a in range(4)])

N_SSP = int(SSP_MASK.sum())          # 10, per (left, right) bond pair


def support(index, n):
    """Sites carrying a non-identity Pauli in the base-4 string `index`."""
    return tuple(q for q in range(n)
                 if (index // 4 ** (n - 1 - q)) % 4 != 0)


# --- building channels -----------------------------------------------------

def identity_cores(n):
    """The identity channel: bond 1, core = delta_{ab}."""
    return [np.eye(4).reshape(1, 4, 4, 1).copy() for _ in range(n)]


def random_ssp_cores(n, chi, rng, scale=1.0):
    """A random bond-`chi` SSP MPO, cores masked and normalised.

    Not a channel on its own -- it is the *perturbation* fed to
    `random_ssp_channel`.  Cores are scaled by 1/sqrt(chi) so that the
    represented map has an N-independent magnitude.
    """
    cores = []
    for q in range(n):
        dl = 1 if q == 0 else chi
        dr = 1 if q == n - 1 else chi
        A = rng.normal(size=(dl, 4, 4, dr)) * SSP_MASK[None, :, :, None]
        cores.append(A * (scale / np.sqrt(dl * dr)))
    return cores


def add(c1, c2):
    """Direct-sum two MPOs: bond dimensions add, entries add."""
    n = len(c1)
    out = []
    for q, (A, B) in enumerate(zip(c1, c2)):
        dl = A.shape[0] if q == 0 else A.shape[0] + B.shape[0]
        dr = A.shape[3] if q == n - 1 else A.shape[3] + B.shape[3]
        C = np.zeros((dl, 4, 4, dr))
        if q == 0:
            C[:, :, :, :A.shape[3]] = A
            C[:, :, :, A.shape[3]:] = B
        elif q == n - 1:
            C[:A.shape[0]] = A
            C[A.shape[0]:] = B
        else:
            C[:A.shape[0], :, :, :A.shape[3]] = A
            C[A.shape[0]:, :, :, A.shape[3]:] = B
        out.append(C)
    return out


def random_ssp_channel(n, chi, rng, eps=0.15):
    """E = Id + eps * R, with R a random bond-(chi - 1) SSP MPO.

    Bond dimension is exactly `chi`, sector preservation is exact, and for
    small `eps` the map is invertible and near the identity -- the
    well-conditioned regime the 18 June plan asks for.  Trace preservation is
    imposed exactly by rescaling so that E_00 = 1; under SSP that is the whole
    of the TP constraint, because E_0b = E_a0 = 0 already holds for a, b != 0.
    (SSP channels are automatically unital for the same reason.)
    """
    if chi == 1:
        # product SSP: one 10-parameter map per site, no bond at all
        cores = [c + p for c, p in zip(identity_cores(n),
                                       random_ssp_cores(n, 1, rng, scale=eps))]
    else:
        cores = add(identity_cores(n),
                    random_ssp_cores(n, chi - 1, rng, scale=eps))
    return normalise_tp(cores)


def normalise_tp(cores):
    """Rescale the first core so that E_00 = 1 (trace preservation)."""
    e00 = float(np.linalg.multi_dot([A[:, 0, 0, :] for A in cores]).reshape(()))
    out = [A.copy() for A in cores]
    out[0] /= e00
    return out


# --- exact (dense) oracle, for n <~ 7 --------------------------------------

def dense(cores):
    """Contract to the full 4^n x 4^n PTM.  Only for cross-checks."""
    acc = np.ones((1, 1, 1))
    for A in cores:
        acc = np.einsum('rcl,labs->racbs', acc, A)
        acc = acc.reshape(acc.shape[0] * 4, acc.shape[2] * 4, acc.shape[4])
    return acc[:, :, 0]


# --- marginals -------------------------------------------------------------

def transfer(cores):
    """T_q = A_q[I, I], the matrix that a marginalised-out site contributes."""
    return [A[:, 0, 0, :] for A in cores]


def marginal(cores, sites):
    """PTM of the marginal channel on `sites`, as a 4^k x 4^k matrix.

    Equal to the principal submatrix of `dense(cores)` on strings supported
    inside `sites` -- and, because the marginal collects whole sector blocks
    of a block-diagonal matrix, its inverse is the same marginal of E^-1.
    """
    sites = tuple(sorted(sites))
    acc = np.ones((1, 1, 1))
    for q, A in enumerate(cores):
        if q in sites:
            acc = np.einsum('rcl,labs->racbs', acc, A)
            acc = acc.reshape(acc.shape[0] * 4, acc.shape[2] * 4, acc.shape[4])
        else:
            acc = np.einsum('rcl,ls->rcs', acc, A[:, 0, 0, :])
    return acc[:, :, 0]


def sector_block(cores, sites):
    """The |S|-body sector block of the PTM: a 3^|S| x 3^|S| matrix.

    Restricting the physical indices on `sites` to {X, Y, Z} and projecting
    every other site onto (I, I) picks out exactly the block that a |S|-body
    marginal experiment measures.  Generic in |S|, so the order-3 probes reuse
    it; `local_blocks` is the same thing specialised and made fast for |S| = 2.
    """
    sites = tuple(sorted(sites))
    acc = np.ones((1, 1, 1))
    for q, A in enumerate(cores):
        if q in sites:
            acc = np.einsum('rcl,labs->racbs', acc, A[:, 1:, 1:, :])
            acc = acc.reshape(acc.shape[0] * 3, acc.shape[2] * 3, acc.shape[4])
        else:
            acc = np.einsum('rcl,ls->rcs', acc, A[:, 0, 0, :])
    return acc[:, :, 0]


def environments(cores):
    """Prefix and suffix products of the transfer matrices T_q.

    pre[q] = L T_0 ... T_(q-1)   (row vector, dim D_(q-1))
    suf[q] = T_(q+1) ... T_(n-1) R  (column vector, dim D_q)

    These make every one- and two-body marginal a couple of small products,
    which is what keeps the Jacobian and ALS sweeps cheap.
    """
    n = len(cores)
    T = transfer(cores)
    pre = [np.ones(1)]
    for q in range(n):
        pre.append(pre[-1] @ T[q])
    suf = [np.ones(1)] * (n + 1)
    for q in range(n - 1, -1, -1):
        suf[q] = T[q] @ suf[q + 1]
    return pre, suf


def local_blocks(cores, pairs=None):
    """The two-body data an experiment can actually measure.

    ``pairs`` (a list of (i, j), i < j) restricts the pair blocks to those
    pairs, in that order; None means every pair, in lexicographic order.

    Returns (e00, one, two):
      e00     scalar, the empty-sector block (= 1 for a TP map)
      one[i]  3x3, the {i} sector block, entries a, b in {X, Y, Z}
      two[i, j] (i < j)  9x9, the {i, j} sector block, index (a_i, a_j)

    Together these are the 1 + 9N + 81 binom(N, 2) numbers that pair-wise
    cycle benchmarking reaches; the {i} and {j} sub-blocks of the 16x16
    two-qubit marginal are already in `one`, so nothing is double counted.
    """
    n = len(cores)
    pre, suf = environments(cores)
    e00 = float(pre[n][0])

    one = {}
    for i in range(n):
        one[i] = np.einsum('l,labr,r->ab', pre[i], cores[i][:, 1:, 1:, :],
                           suf[i + 1])

    # X[i] = pre[i] . A_i[a, b] lives on bond i; Y[j] = A_j[c, d] . suf[j+1]
    # on bond j-1.  The pair block is X[i] (prod of T in between) Y[j].
    Xs = [np.einsum('l,labr->abr', pre[i], cores[i][:, 1:, 1:, :])
          for i in range(n)]
    Ys = [np.einsum('labr,r->abl', cores[j][:, 1:, 1:, :], suf[j + 1])
          for j in range(n)]
    T = transfer(cores)

    two = {}
    if pairs is None:
        for i in range(n - 1):
            P = np.eye(Xs[i].shape[-1])
            for j in range(i + 1, n):
                block = np.einsum('abr,rs,cds->acbd', Xs[i], P, Ys[j])
                two[(i, j)] = block.reshape(9, 9)
                P = P @ T[j]
        return e00, one, two
    for i, j in pairs:
        P = np.eye(Xs[i].shape[-1])
        for k in range(i + 1, j):
            P = P @ T[k]
        two[(i, j)] = np.einsum('abr,rs,cds->acbd', Xs[i], P, Ys[j]).reshape(9, 9)
    return e00, one, two


def local_vector(cores, order=2, pairs=None):
    """Every sector block up to `order` bodies, flattened -- the learning data.

    order=2 is what pairwise cycle benchmarking reaches (1 + 9N + 81 C(N,2)
    numbers); order=3 adds the 729 C(N,3) triple blocks.  ``pairs`` restricts
    the order-2 pair blocks to a list of pairs, in that order (e.g. nearest
    neighbours only: 1 + 9N + 81 (N - 1) numbers).  The two are
    generated by different code paths (fast environments vs the generic
    `sector_block`), which `selftest` cross-checks against each other.
    """
    from itertools import combinations
    n = len(cores)
    if order == 2:
        e00, one, two = local_blocks(cores, pairs)
        parts = [np.array([e00])]
        parts += [one[i].ravel() for i in sorted(one)]
        parts += [two[p].ravel() for p in (sorted(two) if pairs is None else pairs)]
        return np.concatenate(parts)
    parts = [np.array([sector_block(cores, ()).reshape(())])]
    for k in range(1, order + 1):
        for S in combinations(range(n), k):
            parts.append(sector_block(cores, S).ravel())
    return np.concatenate(parts)


# --- distances -------------------------------------------------------------

def overlap(c1, c2):
    """<E1, E2> = sum_ab (E1)_ab (E2)_ab, by transfer matrix.  Real."""
    E = np.ones((1, 1))
    for A, B in zip(c1, c2):
        E = np.einsum('ij,iabk,jabl->kl', E, A, B)
    return float(E[0, 0])


def rel_frobenius(c_est, c_true):
    """||E_est - E_true||_F / ||E_true||_F, contracted, never densified."""
    aa, bb, ab = overlap(c_est, c_est), overlap(c_true, c_true), overlap(c_est, c_true)
    return float(np.sqrt(max(aa - 2 * ab + bb, 0.0)) / np.sqrt(bb))


def max_bond(n, k):
    """Largest bond dimension a cut after site k can carry: 10^min(k, n-k).

    The local active operator space has dimension 10, so the matricisation of
    the coefficient tensor across that cut is at most 10^k by 10^(n-k).  Any
    nominal bond above this is pure over-parametrisation -- the manifold it
    describes is the one the capped bond already covers.  Forgetting this makes
    a perfectly identifiable model look rank deficient.
    """
    return N_SSP ** min(k, n - k)


def n_parameters(cores):
    """(raw core entries, MPO gauge dimension, effective parameters).

    Gauge: A_q -> g_(q-1)^-1 A_q g_q for g_k in GL(D_k) on the n-1 internal
    bonds.  The action is free for generic cores -- g_k = lambda_k Id acts
    trivially only if all lambda_k agree, and the trivial boundary bonds pin
    them to 1 -- so it removes the full sum_k D_k^2 directions.  (Subtracting
    a further n-1 for a "telescoping scalar" stabiliser is wrong; there isn't
    one, and the error is exactly what made three-body data look deficient.)
    """
    n = len(cores)
    bonds = [min(cores[q].shape[3], max_bond(n, q + 1)) for q in range(n - 1)]
    dims = [1] + bonds + [1]
    raw = sum(N_SSP * dims[q] * dims[q + 1] for q in range(n))
    gauge = sum(d * d for d in bonds)
    return raw, gauge, raw - gauge


# --- quimb bridge ----------------------------------------------------------

def to_quimb(cores):
    """As a `quimb.tensor.MatrixProductOperator` (shape 'lrud')."""
    import quimb.tensor as qtn
    arrays = []
    for q, A in enumerate(cores):
        B = A.transpose(0, 3, 1, 2)          # l, r, up(out), down(in)
        if q == 0:
            B = B[0]
        elif q == len(cores) - 1:
            B = B[:, 0]
        arrays.append(B)
    return qtn.MatrixProductOperator(arrays, shape='lrud')


def from_quimb(mpo):
    """Back to a core list, undoing `to_quimb`'s boundary squeeze."""
    out = []
    n = mpo.L
    arrays = [mpo[q].data for q in range(n)]
    for q, B in enumerate(arrays):
        if q == 0:
            B = B[None]
        elif q == n - 1:
            B = B[:, None]
        out.append(np.ascontiguousarray(B.transpose(0, 2, 3, 1)))
    return out


# --- MPO algebra -----------------------------------------------------------
#
# Everything below stays inside the SSP class: the mask is closed under
# products (a = 0 <-> c = 0 <-> b = 0), so composition preserves it, and
# compression works in the 10-dimensional local space of allowed (a, b)
# pairs, so truncated MPOs are SSP by construction.

MASK_PAIRS = [(a, b) for a in range(4) for b in range(4) if SSP_MASK[a, b]]
_ROWS = np.array([a for a, _ in MASK_PAIRS])
_COLS = np.array([b for _, b in MASK_PAIRS])
_ALL_ROWS, _ALL_COLS = np.divmod(np.arange(16), 4)


def is_ssp(cores, tol=1e-13):
    """True if no core has an entry outside the SSP mask larger than `tol`
    times its largest entry (SVDs leave round-off there)."""
    off = (1.0 - SSP_MASK)[None, :, :, None]
    return all(np.abs(A * off).max() <= tol * np.abs(A).max() for A in cores)


def ssp_projection(cores):
    """The SSP part of a general channel: every core masked with SSP_MASK.
    The SSP condition is a product of one condition per site, so masking the
    cores is the orthogonal projection of the whole PTM onto SSP maps."""
    return [A * SSP_MASK[None, :, :, None] for A in cores]


def scale(cores, s):
    """s * E, by rescaling the first core."""
    out = [A.copy() for A in cores]
    out[0] = out[0] * s
    return out


def compose(c1, c2):
    """PTM product E1 E2 (E2 acts first).  Bond dimensions multiply."""
    out = []
    for A, B in zip(c1, c2):
        C = np.einsum('lacr,mcbs->lmabrs', A, B)
        out.append(C.reshape(A.shape[0] * B.shape[0], 4, 4,
                             A.shape[3] * B.shape[3]))
    return out


def to_local(cores):
    """Cores as (D_left, 10, D_right) tensors over the allowed (a, b) pairs."""
    return [A[:, _ROWS, _COLS, :] for A in cores]


def from_local(vs):
    out = []
    for V in vs:
        A = np.zeros((V.shape[0], 4, 4, V.shape[2]), dtype=V.dtype)
        A[:, _ROWS, _COLS, :] = V
        out.append(A)
    return out


def compress(cores, max_bond=None, tol=1e-13):
    """Optimal (Frobenius) truncation of every bond, in the SSP local space
    (10 entries per site), or in the full 16-entry space if some core has
    entries outside the SSP mask (non-SSP channels, used to test the SSP
    assumption).

    Left-canonicalise by QR, then sweep right to left with SVDs; singular
    values below `tol` times the largest at that bond are dropped, and at most
    `max_bond` are kept.  With the defaults this only removes redundancy.
    """
    rows, cols = (_ROWS, _COLS) if is_ssp(cores) else (_ALL_ROWS, _ALL_COLS)
    V = [A[:, rows, cols, :] for A in cores]
    n = len(V)
    for q in range(n - 1):
        dl, d, dr = V[q].shape
        Q, R = np.linalg.qr(V[q].reshape(dl * d, dr))
        V[q] = Q.reshape(dl, d, -1)
        V[q + 1] = np.einsum('ij,jkl->ikl', R, V[q + 1])
    for q in range(n - 1, 0, -1):
        dl, d, dr = V[q].shape
        U, s, Wt = np.linalg.svd(V[q].reshape(dl, d * dr), full_matrices=False)
        k = int((s > tol * s[0]).sum()) if s[0] > 0 else 1
        if tol == 0.0:
            k = len(s)
        k = max(k, 1)
        if max_bond is not None:
            k = min(k, max_bond)
        V[q] = Wt[:k].reshape(k, d, dr)
        V[q - 1] = np.einsum('ijk,kl->ijl', V[q - 1], U[:, :k] * s[:k])
    out = []
    for W in V:
        A = np.zeros((W.shape[0], 4, 4, W.shape[2]), dtype=W.dtype)
        A[:, rows, cols, :] = W
        out.append(A)
    return out


def bond_dims(cores):
    return [A.shape[3] for A in cores[:-1]]


def frobenius(cores):
    return float(np.sqrt(max(overlap(cores, cores), 0.0)))


def distance(c1, c2):
    """||E1 - E2||_F without cancellation.

    Squaring first (<E1,E1> - 2<E1,E2> + <E2,E2>) loses half the digits: for
    channels near the identity the terms are ~4^N and the difference can be
    ~1e-12 of that.  Instead the difference MPO is brought to right-canonical
    form by orthogonal transformations, after which its norm is the norm of
    the first core, accurate to round-off relative to ||E1|| + ||E2||.
    """
    D = compress(add(c1, scale(c2, -1.0)), tol=0.0)
    return float(np.linalg.norm(D[0]))


def newton_schulz_inverse(cores, tol=1e-12, max_bond=None, iters=60, cap=20):
    """E^-1 as an MPO, by X <- X (2 I - E X) from X = I, compressing each step.

    The residual I - E X is squared at every iteration, so for a channel near
    the identity a handful of iterations reach machine precision.  `tol` is
    the relative singular-value cut used in the intermediate compressions;
    `max_bond`, if given, truncates the result at the end.  Returns None if
    the iteration diverges (E far from the identity in some sector).
    """
    n = len(cores)
    idn = identity_cores(n)
    ref = max(distance(cores, idn), 1e-300)
    X = idn
    last, worse = np.inf, 0
    try:
        for _ in range(iters):
            EX = compress(compose(cores, X), tol=tol, max_bond=cap)
            R = compress(add(scale(idn, 2.0), scale(EX, -1.0)), tol=tol, max_bond=cap)
            X = compress(compose(X, R), tol=tol, max_bond=cap)
            res = distance(compress(compose(X, cores), tol=tol, max_bond=cap), idn) / ref
            if not np.isfinite(res) or res > 1e6:
                return None
            worse = worse + 1 if res > 0.999 * last else 0
            last = min(last, res)
            if res < 1e-13 or worse >= 6:
                break
    except np.linalg.LinAlgError:
        return None
    if res > 1e-8:
        return None
    if max_bond is not None:
        X = compress(X, max_bond=max_bond)
    return X


def inverse(cores, max_bond=None):
    """E^-1 as an MPO: Newton-Schulz, or a dense inverse for n <= 6 when
    Newton-Schulz diverges.  None if neither is available."""
    X = newton_schulz_inverse(cores)
    if X is None and len(cores) <= 6:
        X = from_dense(np.linalg.inv(dense(cores)), len(cores))
    if X is not None and max_bond is not None:
        X = compress(X, max_bond=max_bond)
    return X


def from_dense(E, n, tol=1e-13):
    """Exact SSP MPO of a dense SSP PTM, by sequential SVD in the local
    10-dimensional space.  Only for cross-checks at small n."""
    T = E.reshape([4] * n + [4] * n)
    # pair (a_q, b_q) site by site, then keep only the allowed pairs
    perm = [x for q in range(n) for x in (q, n + q)]
    T = T.transpose(perm).reshape([16] * n)
    flat = _ROWS * 4 + _COLS
    C = T[np.ix_(*([flat] * n))]
    vs, left = [], 1
    for q in range(n - 1):
        M = C.reshape(left * N_SSP, -1)
        U, s, Wt = np.linalg.svd(M, full_matrices=False)
        k = max(1, int((s > tol * s[0]).sum()))
        vs.append(U[:, :k].reshape(left, N_SSP, k))
        C = (s[:k, None] * Wt[:k])
        left = k
    vs.append(C.reshape(left, N_SSP, 1))
    return from_local(vs)


# --- self test -------------------------------------------------------------

def _generic_order2(cores):
    """Order-2 data through the generic `sector_block` path, for the
    cross-check in `selftest` -- same numbers, different code."""
    from itertools import combinations
    n = len(cores)
    parts = [np.array([sector_block(cores, ()).reshape(())])]
    parts += [sector_block(cores, (i,)).ravel() for i in range(n)]
    parts += [sector_block(cores, S).ravel()
              for S in combinations(range(n), 2)]
    return np.concatenate(parts)


def selftest(n=5, chi=4, seed=0, verbose=True):
    """Check every structural claim the module rests on, against dense linear
    algebra.  Cheap enough to run at the top of any experiment."""
    rng = np.random.default_rng(seed)
    cores = random_ssp_channel(n, chi, rng, eps=0.2)
    E = dense(cores)
    checks = {}

    checks['sector preservation'] = max(
        abs(E[a, b]) for a in range(4 ** n) for b in range(4 ** n)
        if support(a, n) != support(b, n))
    checks['trace preservation'] = abs(E[0, 0] - 1.0)
    checks['unitality'] = max(abs(E[a, 0]) + abs(E[0, a])
                              for a in range(1, 4 ** n))

    S = (1, n - 1)
    keep = [a for a in range(4 ** n) if set(support(a, n)) <= set(S)]
    checks['marginal = principal submatrix'] = np.abs(
        marginal(cores, S) - E[np.ix_(keep, keep)]).max()

    Ei = np.linalg.inv(E)
    checks['marginal of inverse = inverse of marginal'] = np.abs(
        np.linalg.inv(marginal(cores, S)) - Ei[np.ix_(keep, keep)]).max()

    checks['inverse is SSP too'] = max(
        abs(Ei[a, b]) for a in range(4 ** n) for b in range(4 ** n)
        if support(a, n) != support(b, n))

    e00, one, two = local_blocks(cores)
    i, j = 0, 2
    ii = [a for a in range(4 ** n) if support(a, n) == (i, j)]
    checks['pair block from environments'] = np.abs(
        two[(i, j)] - E[np.ix_(ii, ii)]).max()

    checks['generic vs fast order-2 data'] = np.abs(
        local_vector(cores, 2) - _generic_order2(cores)).max()
    checks['chi=1 product channel is SSP'] = max(
        abs(v) for v in [0.0] + [
            abs(dense(random_ssp_channel(4, 1, np.random.default_rng(7)))[a, b])
            for a in range(4 ** 4) for b in range(4 ** 4)
            if support(a, 4) != support(b, 4)])

    other = random_ssp_channel(n, 2, rng, eps=0.2)
    EO = dense(other)
    checks['compose = matrix product'] = np.abs(dense(compose(cores, other)) - E @ EO).max()
    checks['compress is exact without truncation'] = np.abs(
        dense(compress(compose(cores, other))) - E @ EO).max()
    checks['from_dense round trip'] = np.abs(dense(from_dense(E, n)) - E).max()
    weak = random_ssp_channel(n, chi, rng, eps=0.05)
    X = newton_schulz_inverse(weak)
    checks['Newton-Schulz inverse'] = (np.inf if X is None else
                                       np.abs(dense(X) @ dense(weak) - np.eye(4 ** n)).max())
    checks['distance = dense Frobenius'] = abs(
        distance(cores, other) - np.linalg.norm(E - EO)) / np.linalg.norm(E - EO)
    # non-SSP cores (for tests of the SSP assumption): full local space
    gen = [A + 0.05 * rng.normal(size=A.shape) * (1 - SSP_MASK)[None, :, :, None]
           for A in cores]
    EG = dense(gen)
    checks['compress, non-SSP cores'] = np.abs(dense(compress(gen)) - EG).max()
    checks['distance, non-SSP cores'] = abs(
        distance(gen, other) - np.linalg.norm(EG - EO)) / np.linalg.norm(EG - EO)
    checks['SSP projection'] = np.abs(
        dense(ssp_projection(gen)) - EG * np.array(
            [[support(a, n) == support(b, n) for b in range(4 ** n)]
             for a in range(4 ** n)])).max()

    try:
        checks['quimb round trip'] = max(
            np.abs(a - b).max() for a, b in zip(from_quimb(to_quimb(cores)), cores))
    except ImportError:
        checks['quimb round trip'] = float('nan')

    if verbose:
        print(f"selftest  n={n} chi={chi}")
        for k, v in checks.items():
            print(f"  {'OK ' if not (v > 1e-10) else 'FAIL'} {k:<42s} {v:.2e}")
    return checks


if __name__ == '__main__':
    selftest()
