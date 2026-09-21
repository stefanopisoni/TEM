"""Can a bond-chi SSP MPO be recovered from its two-body marginals?

This is the question the 18 June plan turns on, and it splits cleanly into an
information question and an algorithm question.  Both are answered here
*without* running a fit, which matters: an optimiser that stalls tells you
nothing about whether the information was there to begin with.

Three probes, in increasing strength:

`hankel_ranks`
    For each bond cut k, the pair blocks arrange into a matrix whose rows are
    an insertion on the left of the cut and whose columns an insertion on the
    right,

        H_k[(i, a, b), (j, c, d)] = E_{{i,j}}[(a, c), (b, d)],   i <= k < j

    which factors through the bond, so rank(H_k) <= chi_k.  If the numerical
    rank comes out *below* chi_k the extra bond directions are invisible to
    pair data no matter what algorithm is used.  If it comes out *equal*, the
    bond dimension itself is identified -- but, as `jacobian_rank` shows, that
    is far from identifying the cores.

`jacobian_rank`
    The exact rank of d(local data)/d(core entries).  Because every marginal
    is *linear in each core separately* (each core appears once in the chain),
    a Jacobian column is obtained by replacing one core with a single-entry
    tensor and re-evaluating -- exact, no finite differences.  Comparing that
    rank against the gauge-reduced parameter count is the definitive local
    identifiability verdict: a shortfall is a manifold of distinct channels
    sharing the same two-body data.

`als_fit`
    The fit itself.  Linearity in each core makes the least-squares objective
    quadratic per core, so the sweep updates are closed-form normal equations
    -- no nonlinear optimiser, no learning rate.  Reported alongside the fit
    residual is the quantity that actually matters, the global relative
    Frobenius distance to the truth: a residual at machine precision with a
    large global error is exactly the failure mode `jacobian_rank` predicts.
"""

import numpy as np

from ssp import (SSP_MASK, dense, identity_cores, local_blocks, local_vector,
                 n_parameters, overlap, rel_frobenius)


# --- probe 1: rank of the pair-marginal Hankel matrices --------------------

def hankel_ranks(cores, tol=1e-9):
    """Numerical rank of H_k at every bond cut, against the true bond dims."""
    n = len(cores)
    _, _, two = local_blocks(cores)
    out = []
    for k in range(n - 1):                      # cut between site k and k+1
        left, right = range(k + 1), range(k + 1, n)
        H = np.zeros((9 * len(left), 9 * len(right)))
        for li, i in enumerate(left):
            for rj, j in enumerate(right):
                # two[(i,j)] is indexed [(a_i, a_j), (b_i, b_j)]; the Hankel
                # wants both of site i's indices in the row and both of site
                # j's in the column, so regroup [a,c,b,d] -> [a,b,c,d].
                blk = two[(i, j)].reshape(3, 3, 3, 3).transpose(0, 2, 1, 3)
                H[9 * li:9 * li + 9, 9 * rj:9 * rj + 9] = blk.reshape(9, 9)
        s = np.linalg.svd(H, compute_uv=False)
        rank = int((s > tol * max(s[0], 1e-300)).sum())
        out.append({'cut': k, 'chi_true': cores[k].shape[3],
                    'rank': rank, 'shape': H.shape, 'svals': s})
    return out


# --- probe 2: exact Jacobian of the core -> data map -----------------------

def _param_slots(cores, structure='full'):
    """(site, l, a, b, r) for every free (SSP-allowed) core entry.

    structure='diag' additionally forces every bulk core to be diagonal in the
    virtual indices, M_ijk = sum_alpha a_(i alpha) b_(j alpha) c_(k alpha).
    This is the "commuting / diagonal virtual algebra" ansatz: a CP /
    latent-variable decomposition rather than a generic MPO, and the natural
    model for a classical mixture of local noise processes.  It is the
    candidate structure for removing the (chi-1)^2 invisible directions per
    bulk core, because an invisible perturbation would have to be diagonal too
    and generically no diagonal one meets the boundary orthogonality
    conditions.
    """
    n = len(cores)
    slots = []
    for q, A in enumerate(cores):
        dl, _, _, dr = A.shape
        for l in range(dl):
            for r in range(dr):
                if structure == 'diag' and 0 < q < n - 1 and l != r:
                    continue
                for a in range(4):
                    for b in range(4):
                        if SSP_MASK[a, b]:
                            slots.append((q, l, a, b, r))
    return slots


def jacobian(cores, order=2, structure='full'):
    """Exact d(local_vector)/d(theta), shape (n_data, n_params).

    Uses linearity in each core: the derivative w.r.t. one entry equals the
    data vector recomputed with that core replaced by the corresponding
    single-entry tensor.
    """
    slots = _param_slots(cores, structure)
    cols = []
    for (q, l, a, b, r) in slots:
        unit = np.zeros_like(cores[q])
        unit[l, a, b, r] = 1.0
        perturbed = list(cores)
        perturbed[q] = unit
        cols.append(local_vector(perturbed, order))
    return np.array(cols).T, slots


def diag_n_parameters(cores):
    """Effective parameter count for the diagonal-virtual ansatz: 10 chi per
    site (boundary cores unrestricted, bulk cores keeping only their diagonal)
    minus the surviving gauge, the diagonal subgroup, chi per internal bond."""
    n = len(cores)
    chi = cores[0].shape[3]
    return 10 * chi * n - (n - 1) * chi


def jacobian_rank(cores, tol=1e-9, order=2, structure='full'):
    """Local identifiability verdict at this point of parameter space."""
    J, slots = jacobian(cores, order, structure)
    s = np.linalg.svd(J, compute_uv=False)
    rank = int((s > tol * max(s[0], 1e-300)).sum())
    raw, gauge, eff = (n_parameters(cores) if structure == 'full'
                       else (len(slots), len(slots) - diag_n_parameters(cores),
                             diag_n_parameters(cores)))
    return {'n_data': J.shape[0], 'n_raw': raw, 'gauge': gauge, 'n_eff': eff,
            'rank': rank, 'deficiency': eff - rank, 'svals': s}


# --- probe 3: alternating least squares on the two-body data ---------------

def als_fit(target_data, n, chi, rng, sweeps=40, seed_cores=None, ridge=1e-10,
            callback=None, order=2):
    """Fit a bond-`chi` SSP MPO to `target_data` (a `local_vector`).

    One sweep = one exact least-squares solve per site, left to right.  The
    per-site design matrix is the Jacobian restricted to that site's columns,
    which is legitimate precisely because the data is linear in each core.
    """
    from ssp import random_ssp_channel

    cores = ([A.copy() for A in seed_cores] if seed_cores is not None
             else random_ssp_channel(n, chi, rng, eps=0.1))
    hist = []
    for sweep in range(sweeps):
        for q in range(n):
            dl, _, _, dr = cores[q].shape
            slots = [(l, a, b, r) for l in range(dl) for r in range(dr)
                     for a in range(4) for b in range(4) if SSP_MASK[a, b]]
            cols = []
            for (l, a, b, r) in slots:
                unit = np.zeros_like(cores[q])
                unit[l, a, b, r] = 1.0
                perturbed = list(cores)
                perturbed[q] = unit
                cols.append(local_vector(perturbed, order))
            A = np.array(cols).T
            # ridge keeps the gauge directions (exactly null) from blowing up
            sol = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]),
                                  A.T @ target_data)
            new = np.zeros_like(cores[q])
            for v, (l, a, b, r) in zip(sol, slots):
                new[l, a, b, r] = v
            cores[q] = new
        res = np.linalg.norm(local_vector(cores, order) - target_data) / \
            np.linalg.norm(target_data)
        hist.append(res)
        if callback is not None:
            callback(sweep, res, cores)
        if res < 1e-13:
            break
    return cores, hist


# --- what the mitigation actually cares about ------------------------------

def noise_rel_error(c_est, c_true):
    """||E_est - E_true||_F / ||E_true - Id||_F.

    Normalising by the *noise* rather than by ||E||_F matters: E is close to
    the identity, so ||E||_F is dominated by a part every model reproduces
    trivially, and dividing by it makes any fit look good.  This ratio is 1
    when the estimate is no better than "no noise at all".
    """
    n = len(c_true)
    idn = identity_cores(n)
    num = overlap(c_est, c_est) - 2 * overlap(c_est, c_true) + overlap(c_true, c_true)
    den = overlap(c_true, c_true) - 2 * overlap(c_true, idn) + overlap(idn, idn)
    return float(np.sqrt(max(num, 0.0)) / np.sqrt(den))


def inversion_error(c_est, c_true):
    """|| E_est^-1 E_true - Id ||_F / || E_true - Id ||_F, densely.

    The residual noise left after mitigating with the learned inverse, in the
    same units as `noise_rel_error`: below 1 means the learned inverse removed
    some noise, above 1 means it added more than it removed.  Dense, so only
    for n <~ 6.
    """
    A, B = dense(c_est), dense(c_true)
    d = A.shape[0]
    resid = np.linalg.solve(A, B) - np.eye(d)
    return float(np.linalg.norm(resid) / np.linalg.norm(B - np.eye(d)))


def bond_spectrum(E, n, cut):
    """Normalised singular values of a dense PTM across an MPO bond cut.

    Regroups the 2n Pauli indices into per-site pairs (a_q, b_q) -- the
    interleaving an MPO cut actually makes, and the step `tem_library_2`'s
    `_compress_ptm` gets wrong -- then cuts after site `cut`.
    """
    T = E.reshape((4,) * n + (4,) * n)
    order = []
    for q in range(n):
        order += [q, n + q]
    T = T.transpose(order)
    s = np.linalg.svd(T.reshape(16 ** (cut + 1), -1), compute_uv=False)
    return s / s[0]
