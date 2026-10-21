"""The SSP noise-learning protocol for TEM, end to end.

    measure  ->  learn  ->  invert  ->  TEM

1. `measure(E, shots, rng, pairs)`: the two-qubit data of one noise layer,
   `shots` shots for each of the 81 preparation/measurement settings of every
   measured pair (`shots.sample_data`).  Nearest-neighbour pairs suffice for
   the SSP Lindblad model, whose other pair blocks are products of one-qubit
   blocks; on a chain they are measured in two parallel rounds, so the number
   of shots does not grow with N.  The hidden-Markov model needs every pair.
2. `learn(data, model)`: a CPTP-by-construction SSP model fitted by weighted
   least squares (weights from the data, then from the fitted model).  The
   result is the full channel as an MPO -- every block, not only the measured
   ones -- and it is CPTP whatever the data.  chi^2 per degree of freedom
   near 1 says the model describes the data.
3. `invert(learned)`: the inverse as an MPO.  Closed form for the SSP
   Lindblad model (bond 4), Newton-Schulz for the hidden-Markov model.

The pair (learned.cores, learned.inverse) is what `tem.channels.MPOChannel`
takes; every layer of a TEM circuit then carries that channel.

`exact=True` in `measure` gives the noiseless data (the limit K -> infinity).
"""

import time
from dataclasses import dataclass, field

import numpy as np

import ssp
from identify import noise_rel_error, residual_noise
from lindblad_ansatz import LindbladAnsatz
from markov_ansatz import MarkovAnsatz
from shots import nearest_neighbour_pairs, pairs as all_pairs, parallel_rounds, \
    sample_data, weights

CHI2_ACCEPT = 2.0     # a start is accepted below this chi^2 / dof
FIT_TOL = 1e-8        # optimiser tolerance for noisy data
EXACT_TOL = 1e-15     # and for exact data (weak noise needs it)


@dataclass
class Data:
    n: int
    pairs: list
    estimate: np.ndarray
    counts: np.ndarray = None          # shots behind each entry; None: exact
    shots: int = None

    @property
    def exact(self):
        return self.counts is None

    def total_shots(self):
        """Shots of the whole characterisation, disjoint pairs in parallel."""
        if self.exact:
            return float('inf')
        return 81 * self.shots * len(parallel_rounds(self.pairs))


def pair_list(n, pairs):
    if pairs == 'nn':
        return nearest_neighbour_pairs(n)
    if pairs == 'all':
        return all_pairs(n)
    return list(pairs)


def measure(E, shots, rng, pairs='nn', exact=False):
    """Two-qubit data of the channel E (MPO cores) from `shots` shots per
    setting; `pairs` is 'nn', 'all' or a list of (i, j)."""
    n = len(E)
    pl = pair_list(n, pairs)
    d = ssp.local_vector(E, pairs=pl)
    if exact:
        return Data(n, pl, d)
    est, counts = sample_data(d, n, shots, rng, pair_list=pl)
    return Data(n, pl, est, counts, shots)


@dataclass
class Learned:
    model: str
    n: int
    theta: np.ndarray
    cores: list
    chi2_dof: float
    dof: int
    n_params: int
    seconds: float
    ansatz: object = field(repr=False)
    inverse: list = field(default=None, repr=False)


def make_ansatz(model, n, pairs, chi=2):
    if model == 'lindblad':
        return LindbladAnsatz(n, pairs=pairs)
    if model == 'markov':
        return MarkovAnsatz(n, chi, pairs=pairs)
    raise ValueError(model)


def learn(data, model='lindblad', rng=None, chi=2, starts=None):
    """Fit one CPTP model to the data; returns a `Learned`."""
    rng = np.random.default_rng(0) if rng is None else rng
    an = make_ansatz(model, data.n, data.pairs, chi)
    starts = starts or (2 if model == 'lindblad' else 4)
    dof = len(data.estimate) - 1 - an.n_params
    t = time.time()
    if data.exact:
        m, r, theta = an.fit(data.estimate, rng, starts=starts, tol=EXACT_TOL)
        chi2 = float('nan')
    else:
        est = data.estimate
        w = weights(est, data.counts)
        stop = np.sqrt(CHI2_ACCEPT * dof) / np.linalg.norm(w * est)
        m, _, theta = an.fit(est, rng, starts=starts, stop_at=stop, weights=w, tol=FIT_TOL)
        # reweight with the model: weights from the data are too large for
        # entries measured as exactly +-1
        w = weights(an.data(m), data.counts)
        m, _, theta = an.fit(est, rng, weights=w, x0s=[theta], tol=FIT_TOL)
        chi2 = float(np.sum((w * (an.data(m) - est)) ** 2) / dof)
    return Learned(model, data.n, theta, m, chi2, dof, an.n_params, time.time() - t, an)


def learn_best(data, models=('lindblad', 'markov'), rng=None, chi=2):
    """Fit several models and keep the one with the smallest chi^2 / dof
    (exact data: the smallest data residual)."""
    fits = [learn(data, m, rng, chi) for m in models]
    if data.exact:
        key = lambda f: np.linalg.norm(f.ansatz.data(f.cores) - data.estimate)  # noqa: E731
    else:
        key = lambda f: f.chi2_dof  # noqa: E731
    return min(fits, key=key), fits


def invert(learned, max_bond=None):
    """The inverse of the learned channel as an MPO, stored on `learned`."""
    if learned.model == 'lindblad':
        X = learned.ansatz.inverse_cores(learned.theta)
    else:
        X = ssp.inverse(learned.cores)
        if X is None:
            raise RuntimeError('Newton-Schulz did not converge and N > 6')
    learned.inverse = ssp.compress(X, max_bond=max_bond)
    return learned.inverse


def assess(learned, E):
    """Channel error e and residual noise eta of the learned channel against
    the true one (simulation only)."""
    out = {'e': noise_rel_error(learned.cores, E)}
    if learned.inverse is not None:
        out['eta'] = residual_noise(learned.inverse, E)
    return out


def bootstrap_eta(learned, data, rng, n_boot=8):
    """Estimate the residual noise eta without knowing the true channel
    (parametric bootstrap): draw data sets from the learned channel with the
    same shots and pairs, refit and invert each, and return the median of
    ||Lambda_b^-1 Lambda_hat - I|| / ||Lambda_hat - I||, together with the
    individual values.  This is what an experiment can compute to decide
    whether K is large enough."""
    if data.exact:
        return 0.0, []
    vals = []
    for _ in range(n_boot):
        d = measure(learned.cores, data.shots, rng, pairs=data.pairs)
        b = learn(d, learned.model, rng)
        invert(b)
        vals.append(residual_noise(b.inverse, learned.cores))
    return float(np.median(vals)), vals


def characterise(E, shots, rng, model='lindblad', pairs=None, exact=False):
    """measure + learn + invert in one call; `pairs` defaults to what the
    model needs ('nn' for the Lindblad model, 'all' otherwise)."""
    pairs = pairs or ('nn' if model == 'lindblad' else 'all')
    data = measure(E, shots, rng, pairs, exact)
    learned = learn(data, model, rng)
    invert(learned)
    return data, learned
