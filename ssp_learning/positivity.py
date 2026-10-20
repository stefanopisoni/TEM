"""Complete positivity: Choi matrices, the directions two-body data cannot see,
and a repair step that moves a fitted MPO along those directions until it is
completely positive.

Retired for new work (README, 2026-10-20): `cp_repair` is kept for the
results of ssp_results.pdf; the CPTP models replace it.

Choi matrix.  C(E) = 2^-N sum_ab E_ab sigma_a (x) sigma_b^T, site ordered.  E
is CP iff C(E) >= 0.  The map is linear and acts site by site, so the Choi
matrix of an MPO is an MPO of the same bond dimension; here it is formed
densely, which limits everything in this module to N <~ 5.

Blind directions.  For a bulk core q with vacuum vectors l_q (left) and r_q
(right), a change of the active blocks B_q[mu] -> B_q[mu] + Delta_mu with
l_q Delta_mu = 0 and Delta_mu r_q = 0 leaves every one- and two-qubit datum
unchanged exactly (proof in ssp_status.pdf, Sec. 5, Step 2).  The channel is
linear in each core, so along these directions the Choi matrix moves on an
affine subspace, and the CP channels with the same data form a convex set.

Repair.  `cp_repair` takes any MPO that reproduces the data (an unconstrained
ALS fit, say) and minimises the squared distance of its Choi matrix to the
positive cone, one bulk core at a time, over that core's blind directions.
Each one-core problem is convex and smooth.  The data are untouched
throughout, so the result is a CP channel with the measured marginals.
"""

import numpy as np
from scipy.optimize import minimize

from ssp import SIGMA, environments, overlap

_PT = np.einsum('aij->aji', SIGMA)


def choi(cores):
    """Dense Choi matrix, Hermitian, of size 4^N."""
    acc = np.ones((1, 1, 1), dtype=complex)
    for A in cores:
        W = 0.5 * np.einsum('labr,aij,bkm->likjmr', A, SIGMA, _PT)
        dl, dr = A.shape[0], A.shape[3]
        W = W.reshape(dl, 4, 4, dr)
        acc = np.einsum('xyl,luvr->xuyvr', acc, W)
        acc = acc.reshape(acc.shape[0] * 4, acc.shape[2] * 4, dr)
    J = acc[:, :, 0]
    return 0.5 * (J + J.conj().T)


def cp_violation(cores):
    """(lambda_min / lambda_max of the Choi matrix, ||C_-||_F / ||C||_F)."""
    w = np.linalg.eigvalsh(choi(cores))
    return float(w[0] / w[-1]), float(np.sqrt(np.sum(np.minimum(w, 0) ** 2))
                                      / np.sqrt(np.sum(w ** 2)))


def blind_basis(cores, q):
    """Orthonormal basis (in core space) of the blind directions of core q."""
    pre, suf = environments(cores)
    l, r = pre[q], suf[q + 1]
    if len(l) < 2 or len(r) < 2:
        return []
    Ul = np.linalg.svd(np.eye(len(l)) - np.outer(l, l) / (l @ l))[0][:, :len(l) - 1]
    Ur = np.linalg.svd(np.eye(len(r)) - np.outer(r, r) / (r @ r))[0][:, :len(r) - 1]
    out = []
    for a in range(1, 4):
        for b in range(1, 4):
            for i in range(Ul.shape[1]):
                for j in range(Ur.shape[1]):
                    D = np.zeros_like(cores[q])
                    D[:, a, b, :] = np.outer(Ul[:, i], Ur[:, j])
                    out.append(D)
    return out


def _replace(cores, q, A):
    c = list(cores)
    c[q] = A
    return c


def _whitened(cores, q):
    """Blind directions of core q, recombined so that ||D(theta)||_F =
    ||theta|| for the channel change D(theta); returns (basis, Choi images)."""
    basis = blind_basis(cores, q)
    if not basis:
        return [], None
    mpos = [_replace(cores, q, D) for D in basis]
    G = np.array([[overlap(a, b) for b in mpos] for a in mpos])
    w, V = np.linalg.eigh(G)
    keep = w > 1e-12 * w[-1]
    W = V[:, keep] / np.sqrt(w[keep])
    dirs = [sum(W[j, k] * basis[j] for j in range(len(basis)))
            for k in range(W.shape[1])]
    Cs = np.array([choi(_replace(cores, q, D)) for D in dirs])
    return dirs, Cs


def _negative_part(C):
    w, V = np.linalg.eigh(C)
    neg = w < 0
    Vn = V[:, neg]
    return float(np.sum(w[neg] ** 2)), (Vn * w[neg]) @ Vn.conj().T


def cp_repair(cores, sweeps=30, tol=1e-12, maxiter=400, verbose=False):
    """Move `cores` along blind directions until the Choi matrix is PSD.

    Returns (repaired cores, history of ||C_-||_F / ||C||_F per sweep).
    """
    cores = [A.copy() for A in cores]
    n = len(cores)
    norm = np.linalg.norm(choi(cores))
    hist = [np.sqrt(_negative_part(choi(cores))[0]) / norm]
    for sweep in range(sweeps):
        for q in list(range(1, n - 1)) + list(range(n - 3, 0, -1)):
            dirs, Cs = _whitened(cores, q)
            if not dirs:
                continue
            C0 = choi(cores)
            f0 = _negative_part(C0)[0]
            if f0 == 0.0:
                continue
            flat = Cs.reshape(len(dirs), -1)

            def fg(theta):
                C = C0 + np.tensordot(theta, Cs, axes=1)
                f, Cm = _negative_part(C)
                g = 2 * np.real(flat.conj() @ Cm.ravel())
                return f / f0, g / f0

            res = minimize(fg, np.zeros(len(dirs)), jac=True, method='L-BFGS-B',
                           options={'maxiter': maxiter, 'ftol': 1e-16,
                                    'gtol': 1e-14})
            cores[q] = cores[q] + sum(t * D for t, D in zip(res.x, dirs))
        C = choi(cores)
        hist.append(np.sqrt(_negative_part(C)[0]) / norm)
        if verbose:
            print(f'    cp_repair sweep {sweep}: ||C_-||/||C|| = {hist[-1]:.2e}')
        if hist[-1] < tol:
            break
    return cores, hist
