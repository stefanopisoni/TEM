"""Physical test channels: SSP, completely positive and trace preserving by
construction, written as MPOs.

Deciding whether a given MPO is completely positive is NP-hard in general, so
the test channels are assembled from pieces that are CPTP on their own.

Local channels.  A single-qubit SSP channel has PTM 1 (+) M; the CPTP ones are
the unital qubit channels.  We use a Pauli channel followed by a rotation,

    E_loc = (1 (+) R) diag(lambda),   lambda_a = sum_k p_k s_k(a),

with p = (p_I, p_X, p_Y, p_Z) a probability vector, s_k(a) = +1 if sigma_k
and sigma_a commute and -1 otherwise, and R in SO(3) the PTM of a unitary.

Families.
  * `hidden_markov`: a classical hidden chain k_1 ... k_N (initial
    distribution pi, transition matrices P_q) selects the local channel on
    each qubit.  The channel is a convex mixture of product CPTP maps, hence
    CPTP.  As an MPO its cores are A_q[l, r] = P_q(r | l) E_q^(r) (vertex
    emission) or P_q(r | l) E_q^(l, r) (edge emission); the bond dimension is
    the number of hidden states.  The vacuum block A_q[I, I] is P_q.
  * `markov_channel`: weak local noise driven by a hidden chain.
  * `burst_channel`: a two-state chain, quiet or burst; burst sites get strong
    noise, and bursts extend over several qubits.
  * `pauli_lindblad_channel`: nearest-neighbour sparse Pauli-Lindblad noise
    (rates for every weight-1 Pauli and every nearest-neighbour weight-2
    Pauli) followed by a coherent rotation on every qubit.  Bond dimension 4.
  * `lindblad_channel`: the same with general single-qubit unital
    dissipators (Kossakowski matrix c >= 0, not only diagonal).  Both are
    instances of `lindblad_cores`, the SSP Lindblad model.

Channels outside both learning models, for the tests of model mismatch:
  * `correlated_rotation_channel`: local noise, then on every
    nearest-neighbour pair a random rotation by a common Gaussian angle about
    a fixed axis on each qubit (a mixture of product unitaries: SSP and CPTP,
    but neither Pauli-Lindblad nor hidden-Markov).
  * `perturbed`: a channel followed by amplitude damping on every qubit
    (non-unital) or a ZZ rotation on every nearest-neighbour pair
    (entangling): CPTP and not SSP.
"""

import numpy as np

from ssp import compress

#: PAULI_SIGN[k, a] = +1 if sigma_k commutes with sigma_a, else -1.
PAULI_SIGN = np.array([[1, 1, 1, 1],
                       [1, 1, -1, -1],
                       [1, -1, 1, -1],
                       [1, -1, -1, 1]], dtype=float)


def rotation(v):
    """SO(3) rotation by angle |v| about v / |v| (Rodrigues)."""
    v = np.asarray(v)
    th = np.sqrt(np.sum(v * v))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if abs(th) < 1e-12:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def unital_qubit(rotvec, probs):
    """PTM of rotation o Pauli channel, a 4x4 SSP CPTP map."""
    lam = PAULI_SIGN.T @ np.asarray(probs)
    M = np.zeros((4, 4), dtype=np.result_type(lam, np.asarray(rotvec)))
    M[0, 0] = 1.0
    M[1:, 1:] = rotation(rotvec) @ np.diag(lam[1:])
    return M


def random_local(rng, eps):
    """Pauli error probabilities ~ U(0, eps), rotation angles ~ N(0, eps)."""
    p = rng.uniform(0, eps, size=3)
    return rng.normal(scale=eps, size=3), np.concatenate([[1 - p.sum()], p])


def hidden_markov(pi, Ps, local):
    """MPO of sum_k p(k) (x)_q E_q^(k_q) for a hidden Markov chain.

    pi     (chi,) initial distribution
    Ps     list of N-1 (chi, chi) row-stochastic matrices, Ps[q-1] = P_q
    local  local[q] is either (chi, 4, 4) [vertex emission, E_q^(r)] or
           (chi, chi, 4, 4) for q >= 1 [edge emission, E_q^(l, r)]
    """
    n = len(local)
    cores = []
    for q in range(n):
        L = np.asarray(local[q])
        if q == 0:
            A = np.einsum('r,rab->abr', pi, L)[None]
        elif L.ndim == 3:
            A = np.einsum('lr,rab->labr', Ps[q - 1], L)
        else:
            A = np.einsum('lr,lrab->labr', Ps[q - 1], L)
        if q == n - 1:
            A = A.sum(axis=3, keepdims=True)
        cores.append(A)
    return cores


def _sticky(chi, rng, gamma):
    """(1 - gamma) Id + gamma * (random stochastic matrix)."""
    return (1 - gamma) * np.eye(chi) + gamma * rng.dirichlet(np.ones(chi), size=chi)


def markov_params(n, chi, rng, eps, gamma=0.3):
    """Random parameters of a weak-noise hidden-Markov channel."""
    pi = rng.dirichlet(np.ones(chi))
    Ps = [_sticky(chi, rng, gamma) for _ in range(n - 1)]
    rot = np.empty((n, chi, 3))
    prob = np.empty((n, chi, 4))
    for q in range(n):
        for k in range(chi):
            rot[q, k], prob[q, k] = random_local(rng, eps)
    return {'pi': pi, 'Ps': Ps, 'rot': rot, 'prob': prob}


def markov_from_params(par):
    local = [np.array([unital_qubit(r, p) for r, p in zip(par['rot'][q], par['prob'][q])])
             for q in range(len(par['rot']))]
    return hidden_markov(par['pi'], par['Ps'], local)


def markov_channel(n, chi, rng, eps=0.05, gamma=0.3):
    par = markov_params(n, chi, rng, eps, gamma)
    return markov_from_params(par), par


def burst_params(n, rng, eps=0.02, strong=0.2, a=0.02, b=0.3):
    """Two hidden states, quiet (0) and burst (1).  A burst starts with
    probability a and ends with probability b at each step along the chain;
    pi is the stationary distribution."""
    pi = np.array([b, a]) / (a + b)
    P = np.array([[1 - a, a], [b, 1 - b]])
    rot = np.empty((n, 2, 3))
    prob = np.empty((n, 2, 4))
    for q in range(n):
        rot[q, 0], prob[q, 0] = random_local(rng, eps)
        rot[q, 1], prob[q, 1] = random_local(rng, strong)
    return {'pi': pi, 'Ps': [P] * (n - 1), 'rot': rot, 'prob': prob}


def burst_channel(n, rng, **kw):
    par = burst_params(n, rng, **kw)
    return markov_from_params(par), par


def pauli_lindblad_cores(single, pair):
    """MPO of nearest-neighbour sparse Pauli-Lindblad noise (diagonal PTM).

    single (n, 3): rate of each weight-1 Pauli; pair (n-1, 3, 3): rate of each
    weight-2 Pauli on the pair (q, q+1).  The Pauli fidelity of a string a is
    exp(-2 sum_k lambda_k [P_k anticommutes with a]); it factorises into
    nearest-neighbour terms, and the MPO carries a_q on the bond (dim 4).
    """
    n = len(single)
    g = np.ones((n, 4))
    for q in range(n):
        for k in range(3):
            g[q] = g[q] * np.where(PAULI_SIGN[k + 1] < 0, np.exp(-2 * single[q, k]), 1.0)
    h = np.ones((n - 1, 4, 4))
    for q in range(n - 1):
        for k1 in range(3):
            for k2 in range(3):
                anti = np.outer(PAULI_SIGN[k1 + 1], PAULI_SIGN[k2 + 1]) < 0
                h[q] = h[q] * np.where(anti, np.exp(-2 * pair[q, k1, k2]), 1.0)
    cores = []
    for q in range(n):
        A = np.zeros((1 if q == 0 else 4, 4, 4, 1 if q == n - 1 else 4))
        for a in range(4):
            left = np.ones(1) if q == 0 else h[q - 1][:, a]
            if q == n - 1:
                A[:, a, a, 0] = left * g[q, a]
            else:
                A[:, a, a, a] = left * g[q, a]
        cores.append(A)
    return cores


def unital_dissipator(c):
    """PTM of exp(D_c) for the single-qubit unital dissipator
    D_c(rho) = sum_ab c_ab (s_a rho s_b - {s_b s_a, rho}/2), c real symmetric.
    Its generator is 0 (+) (2c - 2 tr(c) Id); the channel is CP iff c >= 0."""
    w, V = np.linalg.eigh(2 * c - 2 * np.trace(c) * np.eye(3))
    M = np.eye(4)
    M[1:, 1:] = (V * np.exp(w)) @ V.T
    return M


def lindblad_cores(rot, c, pair):
    """E = (x)_q [R(rot_q) exp(D_{c_q})]  o  exp(sum of pair Pauli dissipators).

    Every factor is CPTP (c_q >= 0, pair rates >= 0) and SSP, so E is too.
    Bond dimension 4 from the pair part."""
    n = len(rot)
    cores = pauli_lindblad_cores(np.zeros((n, 3)), pair)
    for q in range(n):
        L = unital_dissipator(c[q])
        L[1:, 1:] = rotation(rot[q]) @ L[1:, 1:]
        cores[q] = np.einsum('ac,lcbr->labr', L, cores[q])
    return cores


def lindblad_inverse_cores(rot, c, pair):
    """Exact inverse of `lindblad_cores(rot, c, pair)`:

        E^-1 = exp(-sum of pair Pauli dissipators)  o  (x)_q [exp(-D_{c_q}) R(rot_q)^T].

    The pair part is `pauli_lindblad_cores` with negated rates, so the inverse
    has bond dimension 4 as well.  Not CP: an inverse of noise never is."""
    n = len(rot)
    cores = pauli_lindblad_cores(np.zeros((n, 3)), -np.asarray(pair))
    for q in range(n):
        L = unital_dissipator(-np.asarray(c[q]))
        L[1:, 1:] = L[1:, 1:] @ rotation(rot[q]).T
        cores[q] = np.einsum('lacr,cb->labr', cores[q], L)
    return cores


def pauli_lindblad_channel(n, rng, eps=0.05):
    """Nearest-neighbour sparse Pauli-Lindblad noise, then local rotations.

    Rates: lambda ~ U(0, eps) for each weight-1 Pauli, U(0, eps / 9) for each
    of the nine weight-2 Paulis on every nearest-neighbour pair.  Rotation
    angles ~ N(0, eps).  In the notation of `lindblad_cores` this is
    c_q = diag(single rates), so the parameters are returned in that form too.
    """
    single = rng.uniform(0, eps, size=(n, 3))
    pair = rng.uniform(0, eps / 9, size=(n - 1, 3, 3))
    rots = rng.normal(scale=eps, size=(n, 3))
    c = np.array([np.diag(s) for s in single])
    return (compress(lindblad_cores(rots, c, pair)),
            {'single': single, 'pair': pair, 'rot': rots, 'c': c})


def lindblad_channel(n, rng, eps=0.05):
    """The general model of `lindblad_cores` with random parameters: local
    unital dissipators with c = B B^T (B lower triangular, so c has
    off-diagonal entries: dephasing about tilted axes), nearest-neighbour
    Pauli rates ~ U(0, eps / 9), rotation angles ~ N(0, eps)."""
    B = np.tril(rng.normal(scale=np.sqrt(eps / 3), size=(n, 3, 3)))
    c = np.einsum('qij,qkj->qik', B, B)
    pair = rng.uniform(0, eps / 9, size=(n - 1, 3, 3))
    rots = rng.normal(scale=eps, size=(n, 3))
    return (compress(lindblad_cores(rots, c, pair)),
            {'B': B, 'c': c, 'pair': pair, 'rot': rots})


#: Rate distributions (mean, sd) of the TEM paper's Appendix O: the Fig. 3
#: (TFIM) noise and the Fig. 4 (stabiliser) noise, before its calibration.
FIG3_RATES = {'single': (1e-3, 9e-4), 'pair': (4e-4, 6e-4)}
FIG4_RATES = {'single': (6.67e-5, 6.67e-5), 'pair': (2.22e-5, 2.22e-5)}


def device_channel(n, rng, scale=1.0, coherent=0.005, rates='fig3'):
    """Device-like SSP noise, an instance of the SSP Lindblad model.

    Pair rates on every nearest-neighbour edge and single-qubit dephasing
    rates drawn from the distributions of the TEM paper's Appendix O
    (`rates` = 'fig3': weight 1 N(1e-3, 9e-4), weight 2 N(4e-4, 6e-4);
    'fig4': N(6.67e-5, 6.67e-5) and N(2.22e-5, 2.22e-5); negatives set to 0),
    times `scale`.  Unlike the paper's Pauli noise, each qubit dephases about
    randomly tilted axes (Kossakowski matrix R diag(rates) R^T) and has a
    coherent over-rotation with angles ~ N(0, coherent * scale): errors that
    survive without Pauli twirling, and that keep the PTM non-diagonal."""
    dist = {'fig3': FIG3_RATES, 'fig4': FIG4_RATES}[rates]
    single = np.clip(rng.normal(*dist['single'], size=(n, 3)), 0, None) * scale
    pair = np.clip(rng.normal(*dist['pair'], size=(n - 1, 3, 3)), 0, None) * scale
    tilts = [rotation(rng.normal(size=3)) for _ in range(n)]
    c = np.array([R @ np.diag(r) @ R.T for R, r in zip(tilts, single)])
    rots = rng.normal(scale=coherent * scale, size=(n, 3))
    return (compress(lindblad_cores(rots, c, pair)),
            {'c': c, 'pair': pair, 'rot': rots, 'single': single})


def product_channel(n, rng, eps=0.05):
    return markov_channel(n, 1, rng, eps)


def make(family, n, rng, **kw):
    """Uniform entry point: returns (cores, params, bond dimension)."""
    if family == 'product':
        c, p = product_channel(n, rng, **kw)
    elif family == 'markov':
        c, p = markov_channel(n, rng=rng, **kw)
    elif family == 'burst':
        c, p = burst_channel(n, rng, **kw)
    elif family == 'spl':
        c, p = pauli_lindblad_channel(n, rng, **kw)
    elif family == 'lindblad':
        c, p = lindblad_channel(n, rng, **kw)
    elif family == 'device':
        c, p = device_channel(n, rng, **kw)
    else:
        raise ValueError(family)
    c = compress(c)
    return c, p, max(A.shape[3] for A in c[:-1])


# --- channels outside the learning models (tests of model mismatch) -----------
_PAULIS = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
           np.diag([1.0, -1.0])]


def ptm_of_unitary(U):
    """PTM R_ab = Tr(P_a U P_b U^dag) / 2^k of a k-qubit unitary, indices in
    base 4 with the first qubit most significant."""
    from functools import reduce
    from itertools import product
    k = int(round(np.log2(U.shape[0])))
    P = [reduce(np.kron, ps) for ps in product(_PAULIS, repeat=k)]
    return np.array([[np.trace(Pa @ U @ Pb @ U.conj().T).real / 2 ** k for Pb in P]
                     for Pa in P])


def amplitude_damping(gamma):
    """PTM of amplitude damping with decay probability gamma (non-unital)."""
    g = np.sqrt(1 - gamma)
    return np.array([[1, 0, 0, 0], [0, g, 0, 0], [0, 0, g, 0], [gamma, 0, 0, 1 - gamma]])


def zz_rotation(phi):
    """PTM (16 x 16) of exp(-i phi Z(x)Z / 2), an entangling coherent error."""
    return ptm_of_unitary(np.diag(np.exp(-0.5j * phi * np.array([1, -1, -1, 1]))))


def correlated_rotation(axis1, axis2, sigma, order=40):
    """PTM (16 x 16) of the average of R_axis1(theta) (x) R_axis2(theta) over
    a Gaussian angle theta ~ N(0, sigma^2), by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(order)
    w = w / w.sum()
    a1, a2 = np.asarray(axis1) / np.linalg.norm(axis1), np.asarray(axis2) / np.linalg.norm(axis2)
    out = np.zeros((16, 16))
    for t, wk in zip(sigma * x, w):
        R1, R2 = np.eye(4), np.eye(4)
        R1[1:, 1:] = rotation(t * a1)
        R2[1:, 1:] = rotation(t * a2)
        out += wk * np.kron(R1, R2)
    return out


def two_site_cores(R):
    """Two MPO cores of a 16 x 16 two-qubit PTM, by SVD."""
    T = R.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)   # (a1 b1), (a2 b2)
    U, s, Vt = np.linalg.svd(T)
    k = max(1, int((s > 1e-14 * s[0]).sum()))
    A = (U[:, :k] * s[:k]).reshape(1, 4, 4, k)
    B = Vt[:k].reshape(k, 4, 4, 1)
    return A, B


def layer_cores(n, single=None, pairs=None):
    """MPO of one layer: `single[q]` (4 x 4) on qubit q and `pairs[q]`
    (16 x 16) on the disjoint pairs (q, q + 1); identity elsewhere."""
    cores = [np.eye(4)[None, :, :, None] for _ in range(n)]
    for q, R in (single or {}).items():
        cores[q] = R[None, :, :, None]
    for q, R in (pairs or {}).items():
        cores[q], cores[q + 1] = two_site_cores(R)
    return cores


def nearest_neighbour_layers(n, pair_ptm):
    """E = (odd pairs) o (even pairs), with pair_ptm(q) the PTM on (q, q+1)."""
    from ssp import compose, compress
    even = layer_cores(n, pairs={q: pair_ptm(q) for q in range(0, n - 1, 2)})
    odd = layer_cores(n, pairs={q: pair_ptm(q) for q in range(1, n - 1, 2)})
    return compress(compose(odd, even))


def random_axis(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def correlated_rotation_channel(n, rng, eps=0.05, sigma=0.2):
    """Local unital noise (rotation o Pauli channel, `random_local`), then a
    correlated random rotation on every nearest-neighbour pair: a common angle
    theta ~ N(0, sigma^2) about a random axis on each qubit of the pair."""
    from ssp import compose, compress, ssp_projection
    axes = [(random_axis(rng), random_axis(rng)) for _ in range(n - 1)]
    local = layer_cores(n, single={q: unital_qubit(*random_local(rng, eps)) for q in range(n)})
    corr = nearest_neighbour_layers(n, lambda q: correlated_rotation(*axes[q], sigma))
    # SSP by construction; the projection removes SVD round-off
    return compress(ssp_projection(compose(corr, local))), {'axes': axes, 'sigma': sigma}


def perturbed(cores, kind, strength):
    """`cores` followed by amplitude damping (kind 'ad', decay probability
    `strength`) on every qubit, or by exp(-i phi ZZ / 2) (kind 'zz',
    phi = `strength`) on every nearest-neighbour pair."""
    from ssp import compose, compress
    n = len(cores)
    if kind == 'ad':
        P = layer_cores(n, single={q: amplitude_damping(strength) for q in range(n)})
    elif kind == 'zz':
        P = nearest_neighbour_layers(n, lambda q: zz_rotation(strength))
    else:
        raise ValueError(kind)
    return compress(compose(P, cores))
