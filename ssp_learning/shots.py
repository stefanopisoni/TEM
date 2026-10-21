"""Step 3: two-qubit data estimated from a finite number of shots.

Measurement model.  For every pair of qubits (i, j) and every setting
(P_i, P_j, M_i, M_j) in {X, Y, Z}^4 (81 settings), K shots: prepare qubits i
and j in eigenstates of P_i and P_j with random signs s_i, s_j = +-1, the other
qubits in any state, apply the channel, and measure M_i and M_j (outcomes
o_i, o_j = +-1).  For an SSP channel only Pauli strings with the same support
are connected, so u = s_i o_i and v = s_j o_j have the distribution

    p(u, v) = (1 + u E^i[M_i, P_i] + v E^j[M_j, P_j]
                 + u v E^ij[M_i M_j, P_i P_j]) / 4,

whatever the signs and the state of the other qubits.  The mean of u v over
the K shots of a setting estimates the pair entry, and the mean of u (v) the
one-qubit entry of qubit i (j); each one-qubit entry pools the 9 (N - 1)
settings of all pairs that contain its qubit.  Every shot is an unbiased +-1
sample, so an entry estimated from n shots has variance (1 - E^2) / n.

The pairs are measured one at a time: 81 K binom(N, 2) shots in all.
Measuring disjoint pairs in parallel would change the correlations between
the estimates of different pairs, not the statistics of each entry.
`sample_data_general` does the same for channels that need not be SSP and
adds a null test of the SSP assumption from the same shots.
"""

import numpy as np

# (u, v) of the four outcomes, in the order of the multinomial counts
_U = np.array([1, 1, -1, -1])
_V = np.array([1, -1, 1, -1])


def pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def sample_data(data, n, shots, rng, pair_list=None):
    """Shot-noise estimate of the two-qubit data vector `data` (layout of
    `ssp.local_vector`, with `pair_list` as its pairs; None = every pair)
    with `shots` shots per setting.

    Returns (estimate, counts), counts[k] = number of shots behind entry k
    (0 for the trace entry, which is known exactly).  A one-qubit entry pools
    the 9 shots-per-setting groups of every listed pair containing its qubit,
    so every qubit must be in at least one pair."""
    pair_list = pairs(n) if pair_list is None else pair_list
    one = data[1:1 + 9 * n].reshape(n, 3, 3)                  # [M, P]
    two = data[1 + 9 * n:].reshape(-1, 3, 3, 3, 3)            # [M_i, M_j, P_i, P_j]
    sum_one = np.zeros((n, 3, 3))
    deg = np.zeros(n, dtype=int)
    est_two = np.empty_like(two)
    for k, (i, j) in enumerate(pair_list):
        deg[i] += 1
        deg[j] += 1
        ei = one[i][:, None, :, None]
        ej = one[j][None, :, None, :]
        eij = two[k]
        p = (1 + _U * ei[..., None] + _V * ej[..., None] + _U * _V * eij[..., None]) / 4
        p = np.clip(p, 0, None)
        p = p / p.sum(axis=-1, keepdims=True)
        c = rng.multinomial(shots, p)                         # (3, 3, 3, 3, 4)
        est_two[k] = (c @ (_U * _V)) / shots
        sum_one[i] += (c @ _U).sum(axis=(1, 3))
        sum_one[j] += (c @ _V).sum(axis=(0, 2))
    if deg.min() == 0:
        raise ValueError('every qubit must be in at least one measured pair')
    n_one = 9 * deg * shots
    est = np.concatenate([[data[0]], (sum_one / n_one[:, None, None]).ravel(),
                          est_two.ravel()])
    counts = np.concatenate([[0], np.repeat(n_one, 9), np.full(est_two.size, shots)])
    return est, counts


# --- channels that need not be SSP: the same protocol, with null tests --------
# For a general channel the other qubits must be prepared in random Pauli
# eigenstates (for an SSP channel their state does not matter).  The outcome
# probabilities are linear in the input state, so on average the other qubits
# are maximally mixed, and that is how the simulation takes them.  Then every
# product o^alpha s^beta of outcomes and signs on a pair is an unbiased +-1
# estimate of one PTM entry E[(M on alpha), (P on beta)].  alpha = beta gives the SSP data above; the
# other nine combinations with alpha nonempty estimate entries that vanish for
# every SSP channel (SSP implies unital): a null test of the SSP assumption
# from the same shots.
_S_I = np.array([1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1])
_S_J = np.array([1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1])
_O_I = np.array([1, 1, -1, -1] * 4)
_O_J = np.array([1, -1, 1, -1] * 4)
_A = {'i': _O_I, 'j': _O_J, 'ij': _O_I * _O_J}
_B = {'': np.ones(16), 'i': _S_I, 'j': _S_J, 'ij': _S_I * _S_J}
# null combinations (alpha, beta) and the setting axes [M_i, M_j, P_i, P_j]
# each one is pooled over (the entry does not depend on them)
_NULL = {('i', ''): (1, 2, 3), ('i', 'j'): (1, 2), ('i', 'ij'): (1,),
         ('j', ''): (0, 2, 3), ('j', 'i'): (0, 3), ('j', 'ij'): (0,),
         ('ij', ''): (2, 3), ('ij', 'i'): (3,), ('ij', 'j'): (2,)}


def sample_data_general(cores, shots, rng):
    """`sample_data` for a channel that need not be SSP (general MPO cores),
    from the full 16 x 16 two-qubit marginals.

    Returns (estimate, counts, null) with estimate and counts as in
    `sample_data`, and null = {'chi2', 'dof', 'p'}: the chi^2 statistic of
    all null entries (each z = estimate / (1 / sqrt(shots behind it))), its
    number of entries and its p-value under the SSP hypothesis.  Entries
    that do not depend on the partner qubit (non-unitality of one qubit) are
    pooled over all pairs."""
    from scipy.stats import chi2 as chi2_dist
    from ssp import marginal
    n = len(cores)
    m3 = np.arange(1, 4)
    Mi, Mj = m3[:, None, None, None], m3[None, :, None, None]
    Pi, Pj = m3[None, None, :, None], m3[None, None, None, :]
    z = np.zeros_like(Mi)
    sum_one = np.zeros((n, 3, 3))
    sum_nu = np.zeros((n, 3))
    est_two = []
    chi2, dof = 0.0, 0
    for i, j in pairs(n):
        R = marginal(cores, (i, j)).reshape(4, 4, 4, 4)       # [a_i, a_j, b_i, b_j]
        coef = {}
        for out, (ai, aj) in (('i', (Mi, z)), ('j', (z, Mj)), ('ij', (Mi, Mj))):
            for inn, (bi, bj) in (('', (z, z)), ('i', (Pi, z)), ('j', (z, Pj)),
                                  ('ij', (Pi, Pj))):
                coef[out, inn] = np.broadcast_to(R[ai, aj, bi, bj], (3, 3, 3, 3))
        p = np.ones((3, 3, 3, 3, 16))
        for out in ('i', 'j', 'ij'):
            m = sum(coef[out, inn][..., None] * _B[inn] for inn in ('', 'i', 'j', 'ij'))
            p = p + _A[out] * m
        p = np.clip(p / 16, 0, None)
        p = p / p.sum(axis=-1, keepdims=True)
        c = rng.multinomial(shots, p)                          # (3, 3, 3, 3, 16)
        stat = {key: c @ (_A[key[0]] * _B[key[1]]) for key in
                list(_NULL) + [('i', 'i'), ('j', 'j'), ('ij', 'ij')]}
        est_two.append(stat['ij', 'ij'] / shots)
        sum_one[i] += stat['i', 'i'].sum(axis=(1, 3))
        sum_one[j] += stat['j', 'j'].sum(axis=(0, 2))
        sum_nu[i] += stat['i', ''].sum(axis=(1, 2, 3))
        sum_nu[j] += stat['j', ''].sum(axis=(0, 2, 3))
        for key, axes in _NULL.items():
            if key in (('i', ''), ('j', '')):
                continue
            nk = shots * 3 ** len(axes)
            mean = stat[key].sum(axis=axes) / nk
            chi2 += nk * float(np.sum(mean ** 2))
            dof += mean.size
    n_nu = 27 * (n - 1) * shots
    chi2 += n_nu * float(np.sum((sum_nu / n_nu) ** 2))
    dof += sum_nu.size
    n_one = 9 * (n - 1) * shots
    est = np.concatenate([[1.0], (sum_one / n_one).ravel(), np.ravel(est_two)])
    counts = np.concatenate([[0], np.full(9 * n, n_one), np.full(81 * len(est_two), shots)])
    return est, counts, {'chi2': chi2, 'dof': dof, 'p': float(chi2_dist.sf(chi2, dof))}


def total_shots(n, shots, pair_list=None):
    """Shots with the pairs measured one at a time."""
    return 81 * shots * len(pairs(n) if pair_list is None else pair_list)


def nearest_neighbour_pairs(n):
    return [(q, q + 1) for q in range(n - 1)]


def parallel_rounds(pair_list):
    """Group pairs into rounds of disjoint pairs (greedy edge colouring); a
    round measures all its pairs in the same shots.  Nearest-neighbour pairs
    on a chain need two rounds, whatever N."""
    rounds = []
    for p in pair_list:
        for r in rounds:
            if all(not set(p) & set(o) for o in r):
                r.append(p)
                break
        else:
            rounds.append([p])
    return rounds


def weights(model, counts):
    """1 / standard deviation of each entry, sqrt(n / (1 - E^2)), with E from
    a model prediction; 1 - E^2 is floored at 1 / n so that entries estimated
    as exactly +-1 do not get infinite weight.  The trace entry gets 1."""
    w = np.ones_like(model)
    m = counts > 0
    var = np.maximum(1 - model[m] ** 2, 1.0 / counts[m]) / counts[m]
    w[m] = 1 / np.sqrt(var)
    return w


def selftest(seed=0):
    """Mean and variance of the estimates against the exact data."""
    import channels
    from ssp import local_vector
    rng = np.random.default_rng(seed)
    n = 4
    E, _, _ = channels.make('markov', n, rng, chi=2, eps=0.1)
    d = local_vector(E)
    shots, reps = 50, 4000
    ests = np.array([sample_data(d, n, shots, rng)[0] for _ in range(reps)])
    _, counts = sample_data(d, n, shots, rng)
    m = counts > 0
    z_mean = (ests.mean(0) - d)[m] / np.sqrt((1 - d[m] ** 2) / counts[m] / reps)
    ratio_var = ests.var(0)[m] / ((1 - d[m] ** 2) / counts[m])
    print(f'  mean: max |z| = {np.abs(z_mean).max():.2f} over {m.sum()} entries')
    print(f'  variance / (1 - E^2)/n: {ratio_var.min():.3f} .. {ratio_var.max():.3f}')
    return np.abs(z_mean).max() < 5 and abs(np.median(ratio_var) - 1) < 0.05


def selftest_general(seed=1):
    """`sample_data_general`: unbiased SSP data for a non-SSP channel, and a
    null test that passes for an SSP channel and fails for a non-SSP one."""
    import channels
    from ssp import local_vector
    rng = np.random.default_rng(seed)
    n = 4
    E, _, _ = channels.make('spl', n, rng, eps=0.05)
    G = channels.perturbed(E, 'zz', 0.1)
    d = local_vector(G)
    shots, reps = 50, 2000
    ests = np.array([sample_data_general(G, shots, rng)[0] for _ in range(reps)])
    _, counts, _ = sample_data_general(G, shots, rng)
    m = counts > 0
    zmax = np.abs((ests.mean(0) - d)[m] / np.sqrt((1 - d[m] ** 2) / counts[m] / reps)).max()
    p_ssp = [sample_data_general(E, 1000, rng)[2]['p'] for _ in range(20)]
    p_zz = sample_data_general(G, 10 ** 5, rng)[2]['p']
    print(f'  non-SSP channel, SSP data: max |z| = {zmax:.2f} over {m.sum()} entries')
    print(f'  null test p-values: SSP channel median {np.median(p_ssp):.2f}, '
          f'ZZ-perturbed channel {p_zz:.1e}')
    return zmax < 5 and 0.1 < np.median(p_ssp) < 0.9 and p_zz < 1e-6


if __name__ == '__main__':
    print('OK' if selftest() else 'FAILED')
    print('OK' if selftest_general() else 'FAILED')
