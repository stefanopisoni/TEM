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
"""

import numpy as np

# (u, v) of the four outcomes, in the order of the multinomial counts
_U = np.array([1, 1, -1, -1])
_V = np.array([1, -1, 1, -1])


def pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def sample_data(data, n, shots, rng):
    """Shot-noise estimate of the two-qubit data vector `data` (layout of
    `ssp.local_vector`) with `shots` shots per setting.

    Returns (estimate, counts), counts[k] = number of shots behind entry k
    (0 for the trace entry, which is known exactly)."""
    one = data[1:1 + 9 * n].reshape(n, 3, 3)                  # [M, P]
    two = data[1 + 9 * n:].reshape(-1, 3, 3, 3, 3)            # [M_i, M_j, P_i, P_j]
    sum_one = np.zeros((n, 3, 3))
    est_two = np.empty_like(two)
    for k, (i, j) in enumerate(pairs(n)):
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
    n_one = 9 * (n - 1) * shots
    est = np.concatenate([[data[0]], (sum_one / n_one).ravel(), est_two.ravel()])
    counts = np.concatenate([[0], np.full(9 * n, n_one), np.full(est_two.size, shots)])
    return est, counts


def total_shots(n, shots):
    return 81 * shots * len(pairs(n))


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


if __name__ == '__main__':
    print('OK' if selftest() else 'FAILED')
