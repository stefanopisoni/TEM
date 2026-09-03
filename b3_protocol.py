"""The paper's nested error estimator, Eq. (B.3) of arXiv:2307.11740.

Our sweep uses Eq. (B.1), the flat form

    dO = sqrt(Var[xi] / S),

with S = 3e6 independent per-shot draws.  The paper's Fig. 3 does something
structurally different: it fixes Q = 300 measurement *basis configurations*
and takes M = 10^4 shots inside each, then reports

    dO = sqrt( (1/(QM)^2) sum_{q,m} [xi(q,m) - xi(q)]^2
               + (1/Q^2)  sum_q     [xi(q)   - Obar ]^2 )
       = sqrt( Var_within / S  +  Var_between / Q ).

The two agree only if the Q drawn configurations are representative.  They are
not.  With (p_x, p_y, p_z) = (0.001, 0.001, 0.998) a configuration carries k
x/y letters with probability C(n,k)(2e-3)^k(0.998)^(n-k), so 300 draws give
~5.9 configurations with one x/y letter and a 5% chance of ever seeing two --
while the variance of B = M^dag(A) lives at x/y weight 9-10 (see
pauli_weight.py).  A Pauli string of x/y weight w reaches E[xi^2] only through
configurations carrying x/y across its whole support, so Eq. (B.3) cannot see
the strings that carry the variance.

Rather than sample 3e6 shots, this module contracts each drawn configuration's
conditional moments E[xi | cfg] and Var[xi | cfg] *exactly* -- the same
three-layer contraction as exact_xi_moments with the per-site outcome sum
restricted to that qubit's two signs -- and then assembles Eq. (B.3) from them
in expectation over the M shots.  Only the draw of the Q configurations is
sampled, which is the part that matters.  Distinct configurations are memoised,
and since ~98% of draws are all-z the number of contractions is ~20, not 300.
"""

import numpy as np

# Outcome ordering fixed by build_povm_frame: basis a in (X, Y, Z) = (0, 1, 2),
# then (+, -).  So configuration letter a occupies outcome rows 2a and 2a+1.
N_SIGNS = 2


def conditional_moments(A_pi, BT_dual, cfg):
    """Exact E[xi | cfg] and E[xi^2 | cfg] for one fixed basis configuration.

    A_pi[q][k]    -- vec(rho) site q with its physical leg on vec(PI_k)^*
    BT_dual[q][k] -- vec(B)   site q transposed and contracted with vec(D_k)
    cfg           -- length-n array of basis letters in {0, 1, 2} = {x, y, z}

    Restricting the outcome sum to rows {2a, 2a+1} contracts

        sum_s p(cfg, s) xi(cfg, s)^j    for j = 1, 2,

    which is P(cfg) times the conditional moment, P(cfg) = prod_q p_{a_q}
    being recovered as the j = 0 contraction rather than assumed -- that way
    the normalisation is exact even if the frame probabilities drift.
    """
    n = len(cfg)
    E0 = np.ones((1, 1), dtype=complex)        # (l_rho, 1)
    E1 = np.ones((1, 1), dtype=complex)        # (l_rho, l_B)
    E2 = np.ones((1, 1, 1), dtype=complex)     # (l_rho, l_B1, l_B2)
    for q in range(n):
        a = int(cfg[q])
        Ap = A_pi[q][N_SIGNS * a: N_SIGNS * (a + 1)]
        Bp = BT_dual[q][N_SIGNS * a: N_SIGNS * (a + 1)]
        acc0 = np.zeros((Ap.shape[2], 1), dtype=complex)
        acc1 = np.zeros((Ap.shape[2], Bp.shape[2]), dtype=complex)
        acc2 = np.zeros((Ap.shape[2], Bp.shape[2], Bp.shape[2]), dtype=complex)
        for k in range(Ap.shape[0]):
            a_k, b_k = Ap[k], Bp[k]
            acc0 += np.tensordot(E0, a_k, axes=([0], [0])).T
            t1 = np.tensordot(E1, a_k, axes=([0], [0]))
            acc1 += np.tensordot(t1, b_k, axes=([0], [0]))
            t2 = np.tensordot(E2, a_k, axes=([0], [0]))
            t2 = np.tensordot(t2, b_k, axes=([0], [0]))
            acc2 += np.tensordot(t2, b_k, axes=([0], [0]))
        E0, E1, E2 = acc0, acc1, acc2
    p_cfg = complex(E0[0, 0]).real
    return (complex(E1[0, 0]).real / p_cfg,
            complex(E2[0, 0, 0]).real / p_cfg,
            p_cfg)


def draw_configs(rng, n, basis_probs, size):
    """Sample basis configurations i.i.d. per site, as the paper's protocol does."""
    return rng.choice(3, size=size, p=np.asarray(basis_probs, dtype=float))


class ConfigCache:
    """Memoised conditional moments, keyed on the configuration tuple.

    ~98% of drawn configurations are all-z and the rest almost always carry a
    single x/y letter, so a study over thousands of simulated runs still only
    needs a few dozen contractions.
    """

    def __init__(self, A_pi, BT_dual):
        self.A_pi, self.BT_dual = A_pi, BT_dual
        self._c = {}
        self.n_contractions = 0

    def __call__(self, cfg):
        key = tuple(int(x) for x in cfg)
        if key not in self._c:
            m1, m2, _ = conditional_moments(self.A_pi, self.BT_dual, key)
            self._c[key] = (m1, max(m2 - m1 * m1, 0.0))
            self.n_contractions += 1
        return self._c[key]


def b3_error(cache, cfgs, Q, M):
    """Eq. (B.3) for one run, given the Q configurations it drew.

    The M shots inside each configuration are not simulated: their sample mean
    xi(q) has mean E[xi|cfg] and variance Var[xi|cfg] / M, so

        E[ (1/(QM)^2) sum_{q,m} (xi(q,m) - xi(q))^2 ] = Var_within / (QM)
        E[ (1/Q^2)    sum_q     (xi(q)   - Obar )^2 ] =
                (Var_between + Var_within / M) / Q

    with Var_within the mean of the drawn configurations' conditional
    variances and Var_between the spread of their conditional means.  Taking
    the shot average in expectation removes 3e6 draws of sampling noise from
    the answer while leaving the configuration draw -- the part that decides
    what Eq. (B.3) can see -- fully stochastic.
    """
    mv = [cache(c) for c in cfgs]
    means = np.array([m for m, _ in mv])
    var_w = float(np.mean([v for _, v in mv]))
    obar = float(means.mean())
    var_b = float(np.mean((means - obar) ** 2)) + var_w / M
    return np.sqrt(var_w / (Q * M) + var_b / Q), obar, var_w, var_b


def study(A_pi, BT_dual, n, basis_probs, Q=300, M=10_000, n_runs=400, seed=0):
    """Distribution of what Eq. (B.3) reports, over independent draws of the
    Q configurations.  Returns a dict; `err` is the array of per-run dO."""
    rng = np.random.default_rng(seed)
    cache = ConfigCache(A_pi, BT_dual)
    err, obar, xy_max = [], [], []
    for _ in range(n_runs):
        cfgs = draw_configs(rng, n, basis_probs, (Q, n))
        e, o, _, _ = b3_error(cache, cfgs, Q, M)
        err.append(e)
        obar.append(o)
        xy_max.append(int((cfgs != 2).sum(axis=1).max()))
    return {"err": np.array(err), "obar": np.array(obar),
            "xy_max": np.array(xy_max), "n_contractions": cache.n_contractions,
            "Q": Q, "M": M}


def study_overhead(A_pi, BT_raw, BT_tem, n, basis_probs,
                   Q=300, M=10_000, n_runs=400, seed=0):
    """Eq. (B.3) for the unmitigated and mitigated arms on the *same* drawn
    configurations, which is what a real experiment does: one set of shadow
    data, scored twice.  The overhead Fig. 3c plots is the ratio of the two,
    so pairing them per run is what makes the ratio meaningful.

    Returns per-run arrays for both errors and their ratio.
    """
    rng = np.random.default_rng(seed)
    c_raw, c_tem = ConfigCache(A_pi, BT_raw), ConfigCache(A_pi, BT_tem)
    e_raw, e_tem, xy_max = [], [], []
    for _ in range(n_runs):
        cfgs = draw_configs(rng, n, basis_probs, (Q, n))
        er, _, _, _ = b3_error(c_raw, cfgs, Q, M)
        et, _, _, _ = b3_error(c_tem, cfgs, Q, M)
        e_raw.append(er)
        e_tem.append(et)
        xy_max.append(int((cfgs != 2).sum(axis=1).max()))
    e_raw, e_tem = np.array(e_raw), np.array(e_tem)
    return {"err_raw": e_raw, "err_tem": e_tem,
            "overhead": e_tem / e_raw, "xy_max": np.array(xy_max),
            "n_contractions": c_raw.n_contractions + c_tem.n_contractions,
            "Q": Q, "M": M, "n_runs": n_runs}
