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
    else:
        raise ValueError(family)
    c = compress(c)
    return c, p, max(A.shape[3] for A in c[:-1])
