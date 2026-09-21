"""Pauli-basis readout for phys-4 (Liouville) MPS objects.

The rest of the pipeline carries an operator B as a vec-MPS whose per-site
physical index is alpha = 2a + b (row-major), i.e. vec(B)[alpha] = B[a, b].
Nothing in that representation exposes *where* B keeps its weight, which is
exactly what governs the shadow variance under a randomised-Pauli frame.

Changing the physical basis from {|a><b|} to {I, X, Y, Z} turns the same MPS
into the coefficient tensor of

    B = sum_P c_P P,      P = tensor product of single-qubit Paulis,

with c_P = Tr[P B] / 2^n.  Because the Paulis are orthogonal under the
Hilbert-Schmidt product and the change of basis is site-local, this is a
per-site 4x4 contraction that leaves the bond structure untouched -- the
c_P tensor is the *same* MPS, read in a different basis.

Why it matters.  For the randomised-Pauli IC-POVM of the paper
(Pi_{a,s} = p_a |a,s><a,s|, D_{a,s} = (I + s sigma_a / p_a)/2) the per-shot
scalar is xi_k = Tr[B D_k] and

    E[xi^2] = sum_P |c_P|^2 prod_{q in supp(P)} 1/p_{P_q}          (diagonal)
              + rho-dependent cross terms.

The diagonal part is the standard shadow norm: it depends only on B and the
frame, not on the state, and it is the term that explodes when M^dag pushes
weight of A onto x/y-heavy strings.  Comparing it against the exact variance
(which includes the cross terms) separates a structural blow-up from a
state-specific one.

All functions here take/return plain numpy `lrp` arrays -- shape (l, r, 4)
per site -- so the module has no quimb dependency and can be unit tested on
brute-force dense operators.
"""

import numpy as np

# vec(sigma_a) in the alpha = 2a+b convention used throughout the pipeline.
PAULI_VEC = np.array([
    [1,   0,   0,   1],     # I
    [0,   1,   1,   0],     # X
    [0, -1j,  1j,   0],     # Y
    [1,   0,   0,  -1],     # Z
], dtype=complex)

PAULI_LABELS = ("I", "X", "Y", "Z")

# W[a, alpha] = conj(vec(sigma_a)[alpha]) / 2, so that contracting a site's
# physical leg with W turns the amplitude into the Pauli coefficient:
#   c_P = (1/2^n) sum_alpha conj(vec(P)[alpha]) vec(B)[alpha]
# and the 1/2 per site supplies the 1/2^n.  (Tr[P^dag B] = Tr[P B] since the
# Paulis are Hermitian, so this really is the Pauli coefficient and not its
# conjugate.)
PAULI_W = PAULI_VEC.conj() / 2.0


def to_pauli_arrays(lrp_arrays):
    """Re-express phys-4 vec-MPS site arrays in the Pauli basis.

    Input  : list of (l, r, 4) arrays, physical index alpha = 2a+b.
    Output : list of (l, r, 4) arrays, physical index in {I, X, Y, Z}, whose
             amplitude is the Pauli coefficient c_P of B = sum_P c_P P.
    """
    return [np.einsum("lrp,ap->lra", A, PAULI_W) for A in lrp_arrays]


def _transfer(cP, metric=None, counter=None, conj=True):
    """Left-to-right double-layer sweep over the c_P MPS.

    metric  : optional length-4 (or per-site (n,4)) non-negative weight g[a];
              contributes prod_q g[P_q] to each |c_P|^2.
    counter : optional length-4 (or per-site (n,4)) integer increment inc[a];
              if given, the result is resolved by w = sum_q inc[P_q].
    conj    : True contracts the second layer conjugated (sum_P |c_P|^2);
              False leaves it bare (sum_P c_P^2).  The two agree iff B is
              Hermitian -- see `hermiticity_defect`.

    Returns E of shape (W, r, r); callers take [.., 0, 0].
    """
    n = len(cP)

    def _per_site(x, default):
        if x is None:
            return [np.asarray(default, dtype=float)] * n
        x = np.asarray(x)
        return [x] * n if x.ndim == 1 else list(x)

    g = _per_site(metric, [1.0, 1.0, 1.0, 1.0])
    inc = None
    if counter is not None:
        inc = [np.asarray(c, dtype=int) for c in _per_site(counter, [0, 0, 0, 0])]
        n_w = int(sum(c.max() for c in inc)) + 1
        E = np.zeros((n_w, 1, 1), dtype=complex)
        E[0, 0, 0] = 1.0
    else:
        E = np.ones((1, 1, 1), dtype=complex)

    for q in range(n):
        C = cP[q]                                   # (l, r, 4)
        out = np.zeros((E.shape[0], C.shape[1], C.shape[1]), dtype=complex)
        for a in range(4):
            if g[q][a] == 0.0:
                continue
            Ca = C[:, :, a]                         # (l, r)
            # E[w, l1, l2] -> (w, l2, r1) -> (w, r1, r2), as two GEMMs.
            t = np.tensordot(E, Ca, axes=([1], [0]))       # (w, l2, r1)
            t = np.tensordot(t, Ca.conj() if conj else Ca,
                             axes=([1], [0]))               # (w, r1, r2)
            shift = 0 if inc is None else int(inc[q][a])
            if shift:
                out[shift:] += g[q][a] * t[: E.shape[0] - shift]
            else:
                out += g[q][a] * t
        E = out
    return E


def total_weight(cP):
    """sum_P |c_P|^2 = ||B||_F^2 / 2^n."""
    return float(_transfer(cP)[0, 0, 0].real)


def shadow_norm_sq(cP, basis_probs):
    """Diagonal (state-independent) part of E[xi^2] for a randomised-Pauli
    frame with per-qubit basis probabilities (p_x, p_y, p_z):

        sum_P |c_P|^2 prod_{q in supp(P)} 1 / p_{P_q}

    This is the shadow norm squared of B.  It is a *state-independent proxy*
    for the per-shot second moment: the exact E[xi^2] adds cross terms weighted
    by Pauli expectations of rho, which may add or subtract.  It coincides with
    the exact E[xi^2] when rho is maximally mixed (all such expectations
    vanish), which is the regression test this module ships with.

    Assumes B Hermitian, so that c_P is real and sum_P c_P^2 = sum_P |c_P|^2;
    every B in this pipeline is (M^dag is Hermiticity preserving).  Call
    `hermiticity_defect` to verify.
    """
    px, py, pz = basis_probs
    g = np.array([1.0, 1.0 / px, 1.0 / py, 1.0 / pz])
    return float(_transfer(cP, metric=g)[0, 0, 0].real)


def weight_spectrum(cP, letters="XYZ"):
    """Resolve sum_P |c_P|^2 by how many sites carry a Pauli from `letters`.

    letters="XYZ" gives the usual Pauli-weight (support size) spectrum;
    letters="XY" gives the x/y-weight spectrum, which is the one that
    controls the variance under a z-biased frame.

    Returns a real array S with S[w] = sum over P with that count of |c_P|^2.
    """
    inc = np.array([1 if L in letters else 0 for L in PAULI_LABELS], dtype=int)
    return np.asarray(_transfer(cP, counter=inc)[:, 0, 0].real)


def shadow_spectrum(cP, basis_probs, letters="XY"):
    """Resolve the shadow norm by how many sites carry a Pauli from `letters`:

        S[w] = sum_{P: count(P) = w} |c_P|^2 prod_{q in supp(P)} 1 / p_{P_q}

    so sum(S) == shadow_norm_sq.  This is the diagnostic view: `weight_spectrum`
    says how much of B sits at each x/y weight, and this says how much of the
    *variance* each of those weights is responsible for after the 1/p_a^w
    amplification.  A spectrum whose mass is at w=0 but whose variance is at
    w=6 is the signature of a frame that is wrong for this B.
    """
    px, py, pz = basis_probs
    g = np.array([1.0, 1.0 / px, 1.0 / py, 1.0 / pz])
    inc = np.array([1 if L in letters else 0 for L in PAULI_LABELS], dtype=int)
    return np.asarray(_transfer(cP, metric=g, counter=inc)[:, 0, 0].real)


def optimal_symmetric_frame(cP, grid=None):
    """Minimise the shadow norm over frames of the form (p, p, 1 - 2p).

    Returns (p_best, shadow_norm_sq_best).  This is the analytic counterpart
    of the sampled frame search: it uses only B, so it costs one sweep per
    grid point on an object of bond dim D rather than a full three-layer
    contraction against rho.
    """
    # Each grid point is one full double-layer sweep (~1 s at bond 400), so
    # the grid is kept coarse-but-wide: the shadow norm is smooth and very
    # flat near its minimum, and the point of this is the order of magnitude.
    if grid is None:
        grid = np.concatenate([np.logspace(-4, np.log10(1.0 / 3.0), 24),
                               [1.0 / 3.0]])
    best = None
    for p in grid:
        if not (0.0 < p < 0.5):
            continue
        v = shadow_norm_sq(cP, (p, p, 1.0 - 2.0 * p))
        if best is None or v < best[1]:
            best = (float(p), v)
    return best


def sum_sq(cP):
    """sum_P c_P^2, contracted without conjugating the second layer.

    Equals `total_weight` iff every c_P is real, i.e. iff B is Hermitian.
    """
    return complex(_transfer(cP, conj=False)[0, 0, 0])


def hermiticity_defect(cP):
    """sum_P (Im c_P)^2, exactly, as a fraction of sum_P |c_P|^2.

    From sum_P (Im c_P)^2 = (sum_P |c_P|^2 - Re sum_P c_P^2) / 2, both terms
    being single transfer sweeps.  A non-Hermitian B would invalidate the
    identification of `shadow_norm_sq` with the diagonal part of E[xi^2];
    in exact arithmetic this is zero and in practice it measures how far MPO
    truncation has pushed B off the Hermitian manifold.
    """
    tot = total_weight(cP)
    im2 = 0.5 * (tot - sum_sq(cP).real)
    return im2, (im2 / tot if tot > 0 else 0.0)
