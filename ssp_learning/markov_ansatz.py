"""A learning model that is CPTP by construction: the hidden-Markov MPO.

    E = sum_k p(k_1 ... k_N) E_1^(.) (x) ... (x) E_N^(.),
    p(k) = pi(k_1) prod_q P_q(k_q | k_(q-1)),

with every local channel a Pauli channel followed by a rotation (see
`channels`).  `emission='vertex'` attaches the local channel of qubit q to the
hidden state k_q; `emission='edge'` attaches it to the transition
(k_(q-1), k_q), which also covers nearest-neighbour Pauli-Lindblad noise.

Parameters are unconstrained reals: softmax logits (one logit per
distribution fixed to 0, so there is no redundancy) and rotation vectors.
Every parameter vector gives a CPTP SSP channel, so a fit of this model to the
two-qubit data imposes complete positivity without any constraint handling,
and it never forms a 4^N matrix.
"""

import numpy as np
from scipy.optimize import least_squares

from channels import hidden_markov, unital_qubit
from ssp import local_vector


def _softmax_fixed(z, fixed):
    """Probability vector from logits z with a 0 inserted at index `fixed`."""
    full = np.insert(z, fixed, 0.0)
    full = full - full.max()
    e = np.exp(full)
    return e / e.sum()


class DataModel:
    """Generic least-squares learning for a model given by `cores(theta)`
    and `random_theta(rng)`: residual, finite-difference Jacobian and a
    multi-start fit.  `pairs` (None = every pair) selects the pair blocks of
    the data, in the layout of `ssp.local_vector(cores, pairs=pairs)`."""

    pairs = None

    def data(self, cores):
        return local_vector(cores, pairs=self.pairs)

    def start_points(self, target, rng, starts):
        """Starting points of the multi-start fit; models with a data-driven
        initial guess put it first."""
        return (self.random_theta(rng) for _ in range(starts))

    def residual(self, theta, target, weights=None):
        r = self.data(self.cores(theta)) - target
        return r if weights is None else weights * r

    def jacobian(self, theta, h=1e-6):
        """Central finite differences of theta -> data."""
        cols = []
        for j in range(len(theta)):
            tp, tm = theta.copy(), theta.copy()
            tp[j] += h
            tm[j] -= h
            cols.append((self.data(self.cores(tp)) -
                         self.data(self.cores(tm))) / (2 * h))
        return np.array(cols).T

    def fit(self, target, rng, starts=6, max_nfev=4000, stop_at=1e-12, weights=None,
            x0s=None, tol=1e-15):
        """Multi-start trust-region least squares; returns the best fit.
        Stops early once a start reaches relative residual `stop_at`.
        `weights` multiply the residuals (1 / standard deviation for noisy
        data); the returned residual is then ||weights * r|| / ||weights * target||.
        `x0s`, if given, replaces the starting points.  `tol` is the
        optimiser's xtol, ftol and gtol; for noisy data a loose value
        suffices."""
        best = None
        norm = np.linalg.norm(target if weights is None else weights * target)
        if x0s is None:
            x0s = self.start_points(target, rng, starts)
        for x0 in x0s:
            if best is not None and best[1] < stop_at:
                break
            try:
                res = least_squares(self.residual, x0,
                                    args=(target, weights), method='trf', jac='2-point',
                                    x_scale='jac', xtol=tol, ftol=tol,
                                    gtol=tol, max_nfev=max_nfev)
            except (np.linalg.LinAlgError, ValueError):
                continue
            r = np.linalg.norm(res.fun) / norm
            if best is None or r < best[1]:
                best = (res.x, r)
        return self.cores(best[0]), best[1], best[0]


class MarkovAnsatz(DataModel):
    def __init__(self, n, chi, emission='vertex', pairs=None):
        self.n, self.chi, self.emission = n, chi, emission
        self.pairs = pairs
        self.n_local = [chi if (q == 0 or emission == 'vertex') else chi * chi
                        for q in range(n)]
        self.n_params = ((chi - 1) + (n - 1) * chi * (chi - 1)
                         + 6 * sum(self.n_local))

    # --- parameter vector <-> model ------------------------------------
    def unpack(self, theta):
        n, chi = self.n, self.chi
        i = 0
        pi = _softmax_fixed(theta[i:i + chi - 1], 0)
        i += chi - 1
        Ps = []
        for q in range(1, n):
            P = np.empty((chi, chi))
            for l in range(chi):
                P[l] = _softmax_fixed(theta[i:i + chi - 1], l)
                i += chi - 1
            Ps.append(P)
        local = []
        for q in range(n):
            mats = []
            for _ in range(self.n_local[q]):
                rot = theta[i:i + 3]
                prob = _softmax_fixed(theta[i + 3:i + 6], 0)
                i += 6
                mats.append(unital_qubit(rot, prob))
            mats = np.array(mats)
            if self.emission == 'edge' and q > 0:
                mats = mats.reshape(chi, chi, 4, 4)
            local.append(mats)
        return pi, Ps, local

    def cores(self, theta):
        return hidden_markov(*self.unpack(theta))

    def theta_from_params(self, par):
        """Parameter vector of a channel built by `channels.markov_params`
        (vertex emission) or of the edge model with emission independent of
        the left state."""
        n, chi = self.n, self.chi
        out = [np.log(par['pi'][1:]) - np.log(par['pi'][0])]
        for P in par['Ps']:
            for l in range(chi):
                z = np.log(P[l]) - np.log(P[l, l])
                out.append(np.delete(z, l))
        for q in range(n):
            reps = chi if (self.emission == 'edge' and q > 0) else 1
            for _ in range(reps):
                for k in range(chi):
                    p = par['prob'][q, k]
                    out.append(par['rot'][q, k])
                    out.append(np.log(p[1:]) - np.log(p[0]))
        return np.concatenate(out)

    def random_theta(self, rng, eps=0.02, gamma=0.3):
        """Near-identity starting point: sticky chain, weak local noise."""
        n, chi = self.n, self.chi
        out = [rng.normal(scale=0.5, size=chi - 1)]
        for q in range(1, n):
            for l in range(chi):
                out.append(np.log(gamma / chi) - np.log(1 - gamma + gamma / chi)
                           + rng.normal(scale=0.5, size=chi - 1))
        for q in range(n):
            for _ in range(self.n_local[q]):
                out.append(rng.normal(scale=eps, size=3))
                out.append(np.log(eps) + rng.normal(scale=0.5, size=3))
        return np.concatenate(out)


def identifiability(ansatz, theta, tol=1e-7):
    """Rank of the data Jacobian at theta: (n_params, rank, singular values)."""
    J = ansatz.jacobian(theta)
    s = np.linalg.svd(J, compute_uv=False)
    return ansatz.n_params, int((s > tol * s[0]).sum()), s
