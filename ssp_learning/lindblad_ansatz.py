"""The SSP Lindblad model: a learning model that is CPTP by construction and
contains nearest-neighbour Pauli-Lindblad noise with coherent errors.

    E = (x)_q [ R(h_q) exp(D_{c_q}) ]  o  exp( sum_<q,q+1> sum_P lambda_P D[P] )

  * h_q (3 numbers): rotation of qubit q (single-qubit Hamiltonian);
  * c_q = B_q B_q^T (B_q lower triangular, 6 numbers): Kossakowski matrix of
    a single-qubit unital dissipator, positive semidefinite for every B_q;
  * lambda_P = theta_P^2 >= 0 (9 numbers per nearest-neighbour pair): rate
    of the correlated Pauli dissipator D[P](rho) = P rho P - rho,
    P in {X, Y, Z}^2.  (A log-parametrisation stalls: once a fit drives a
    log-rate far negative, its gradient vanishes and the rate cannot recover.)

Every factor is the exponential of a valid Lindbladian or a unitary, so E is
CPTP for every parameter value; every factor maps Pauli strings to strings on
the same qubits, so E is SSP.  The two-qubit Hamiltonians and non-unital
dissipators that SSP excludes are absent.  9N + 9(N - 1) parameters; MPO bond
dimension 4.
"""

import numpy as np

from scipy.spatial.transform import Rotation

from channels import lindblad_cores, lindblad_inverse_cores, rotation
from markov_ansatz import DataModel

_TRIL = np.tril_indices(3)
_TRIU = np.triu_indices(3)


def column_groups(S):
    """Greedy colouring of the columns of a sparsity pattern: the columns in
    one group touch disjoint rows, so one function evaluation gives all of
    their finite differences."""
    S = S.tocsc()
    groups, used = [], []
    for j in range(S.shape[1]):
        rows = set(S.indices[S.indptr[j]:S.indptr[j + 1]])
        for g, u in zip(groups, used):
            if not rows & u:
                g.append(j)
                u |= rows
                break
        else:
            groups.append([j])
            used.append(set(rows))
    return groups


def grouped_jacobian(fun, x, S, groups, h=1e-7):
    """Dense forward-difference Jacobian of `fun` at x from one evaluation per
    column group (see `column_groups`)."""
    S = S.tocsc()
    f0 = fun(x)
    J = np.zeros((len(f0), len(x)))
    for g in groups:
        step = np.zeros_like(x)
        step[g] = h * np.maximum(1.0, np.abs(x[g]))
        df = fun(x + step) - f0
        for j in g:
            rows = S.indices[S.indptr[j]:S.indptr[j + 1]]
            J[rows, j] = df[rows] / step[j]
    return J


class LindbladAnsatz(DataModel):
    def __init__(self, n, pairs=None):
        self.n = n
        self.n_params = 9 * n + 9 * (n - 1)
        self.pairs = pairs

    def unpack(self, theta):
        n = self.n
        loc = theta[:9 * n].reshape(n, 9)
        rot = loc[:, :3]
        B = np.zeros((n, 3, 3))
        B[:, _TRIL[0], _TRIL[1]] = loc[:, 3:]
        c = np.einsum('qij,qkj->qik', B, B)
        pair = (theta[9 * n:] ** 2).reshape(n - 1, 3, 3)
        return rot, c, pair

    def cores(self, theta):
        return lindblad_cores(*self.unpack(theta))

    def inverse_cores(self, theta):
        """The exact inverse of the model channel, bond dimension 4."""
        return lindblad_inverse_cores(*self.unpack(theta))

    def theta_from_params(self, par):
        """Parameters of a channel from `channels.pauli_lindblad_channel` or
        `channels.lindblad_channel`."""
        if 'B' in par:
            B = par['B']
        else:      # diagonal c: B = sqrt(c)
            B = np.sqrt(np.maximum(par['c'], 0))
        loc = np.concatenate([par['rot'], B[:, _TRIL[0], _TRIL[1]]], axis=1)
        return np.concatenate([loc.ravel(), np.sqrt(par['pair']).ravel()])

    def random_theta(self, rng, eps=0.02):
        """Near-identity start: small rotations, weak local and pair noise."""
        n = self.n
        loc = np.concatenate([rng.normal(scale=eps, size=(n, 3)),
                              rng.normal(scale=np.sqrt(eps / 3), size=(n, 6))], axis=1)
        pair = np.sqrt(eps / 9) * (1 + 0.5 * rng.normal(size=9 * (n - 1)))
        return np.concatenate([loc.ravel(), pair])

    # --- data-driven starting point --------------------------------------
    def initial_theta(self, data):
        """A starting point read off the data.

        Local part: the one-qubit block M_q (3x3) is approximately R_q S_q with
        S_q symmetric (dissipation); the polar decomposition gives R_q, and
        log S_q = 2c - 2 tr(c) Id gives c_q (projected to c >= 0).  Pair part:
        undo the rotations on the two-qubit block of each neighbouring pair,
        take the log of its diagonal minus the logs of the one-qubit
        diagonals, and solve the 9x9 linear system of sparse Pauli-Lindblad
        learning for the rates (clipped to stay positive).
        """
        from channels import PAULI_SIGN
        from scipy.spatial.transform import Rotation
        n = self.n
        one = data[1:1 + 9 * n].reshape(n, 3, 3)
        two_start = 1 + 9 * n
        pairs = (self.pairs if self.pairs is not None
                 else [(i, j) for i in range(n) for j in range(i + 1, n)])
        rots, loc, Rs, sdiag = [], [], [], []
        for q in range(n):
            U, sv, Vt = np.linalg.svd(one[q])
            if np.linalg.det(U @ Vt) < 0:
                U[:, -1] *= -1
                sv[-1] *= -1
            R = U @ Vt
            S = Vt.T @ np.diag(sv) @ Vt
            w, V = np.linalg.eigh(0.5 * (S + S.T))
            G = (V * np.log(np.clip(w, 1e-6, None))) @ V.T
            tc = -np.trace(G) / 4
            c = 0.5 * (G + 2 * tc * np.eye(3))
            wc, Vc = np.linalg.eigh(c)
            c = (Vc * np.clip(wc, 1e-8, None)) @ Vc.T
            B = np.linalg.cholesky(c)
            rots.append(Rotation.from_matrix(R).as_rotvec())
            loc.append(np.concatenate([rots[-1], B[_TRIL[0], _TRIL[1]]]))
            Rs.append(R)
            sdiag.append(np.diag(R.T @ one[q]))
        # anticommutation pattern of the nine pair generators with (a, b)
        anti = np.array([[float(PAULI_SIGN[k1 + 1][a + 1] * PAULI_SIGN[k2 + 1][b + 1] < 0)
                          for k1 in range(3) for k2 in range(3)]
                         for a in range(3) for b in range(3)])
        rates = []
        for q in range(n - 1):
            k = pairs.index((q, q + 1))
            blk = data[two_start + 81 * k: two_start + 81 * (k + 1)].reshape(9, 9)
            blk = np.kron(Rs[q], Rs[q + 1]).T @ blk
            f = np.clip(np.diag(blk), 1e-6, None)
            conn = np.log(f) - np.log(np.clip(np.repeat(sdiag[q], 3), 1e-6, None)) \
                - np.log(np.clip(np.tile(sdiag[q + 1], 3), 1e-6, None))
            lam = np.linalg.lstsq(-2 * anti, conn, rcond=None)[0]
            rates.append(np.sqrt(np.clip(lam, 1e-6, None)))
        return np.concatenate([np.ravel(loc), np.ravel(rates)])

    def start_points(self, target, rng, starts):
        yield self.initial_theta(target)
        for _ in range(starts - 1):
            yield self.random_theta(rng)

    # --- the channel's own coordinates -------------------------------------
    # x = (rotation, upper triangle of c, pair rates), unconstrained.  The map
    # x -> data is well conditioned (Step 0), whereas theta -> data has
    # vanishing derivatives where c has a small eigenvalue or a rate is small:
    # the edge of the CPTP set, where weak physical noise lives.  So
    # identifiability is measured in x, and the fit runs in x first.
    def x_from_params(self, par):
        loc = np.concatenate([par['rot'], par['c'][:, _TRIU[0], _TRIU[1]]], axis=1)
        return np.concatenate([loc.ravel(), par['pair'].ravel()])

    def unpack_x(self, x):
        n = self.n
        loc = x[:9 * n].reshape(n, 9)
        c = np.zeros((n, 3, 3))
        c[:, _TRIU[0], _TRIU[1]] = loc[:, 3:]
        c = c + np.transpose(c, (0, 2, 1)) - np.einsum('qii->qi', c)[:, :, None] * np.eye(3)
        return loc[:, :3], c, x[9 * n:].reshape(n - 1, 3, 3)

    def cores_x(self, x):
        return lindblad_cores(*self.unpack_x(x))

    def jacobian_x(self, x, h=1e-6):
        cols = []
        for j in range(len(x)):
            a, b = x.copy(), x.copy()
            a[j] += h
            b[j] -= h
            cols.append((self.data(self.cores_x(a)) - self.data(self.cores_x(b))) / (2 * h))
        return np.array(cols).T

    def theta_from_x(self, x):
        """Nearest CPTP parameters: c projected onto c >= 0, rates onto >= 0."""
        rot, c, pair = self.unpack_x(x)
        B = []
        for cq in c:
            w, V = np.linalg.eigh(0.5 * (cq + cq.T))
            B.append(np.linalg.cholesky((V * np.clip(w, 1e-12, None)) @ V.T)[_TRIL[0], _TRIL[1]])
        loc = np.concatenate([rot, np.array(B)], axis=1)
        return np.concatenate([loc.ravel(), np.sqrt(np.clip(pair, 0, None)).ravel()])

    # --- coordinates in which the CPTP constraints are bounds ---------------
    # z = (rotation, eigenbasis of c as a rotation vector, eigenvalues mu of c,
    # pair rates), with mu >= 0 and rates >= 0.  On the boundary of the CPTP
    # set the derivatives along these coordinates do not vanish (unlike those
    # of B B^T and theta^2), so a bounded trust-region fit converges there
    # quickly.  Fits to noisy data of weak noise end on this boundary.
    def unpack_z(self, z):
        n = self.n
        loc = z[:9 * n].reshape(n, 9)
        c = np.array([rotation(v) @ np.diag(mu) @ rotation(v).T
                      for v, mu in zip(loc[:, 3:6], loc[:, 6:])])
        return loc[:, :3], c, z[9 * n:].reshape(n - 1, 3, 3)

    def z_from_x(self, x):
        """The nearest CPTP point: eigenvalues of c and rates clipped at 0."""
        rot, c, pair = self.unpack_x(x)
        loc = []
        for r, cq in zip(rot, c):
            mu, V = np.linalg.eigh(0.5 * (cq + cq.T))
            if np.linalg.det(V) < 0:
                V[:, 0] *= -1
            loc.append(np.concatenate([r, Rotation.from_matrix(V).as_rotvec(),
                                       np.clip(mu, 0, None)]))
        return np.concatenate([np.ravel(loc), np.clip(pair, 0, None).ravel()])

    def x_from_z(self, z):
        rot, c, pair = self.unpack_z(z)
        return self.x_from_params({'rot': rot, 'c': c, 'pair': pair})

    def z_lower_bounds(self):
        n = self.n
        return np.concatenate([np.tile([-np.inf] * 6 + [0.0] * 3, n), np.zeros(9 * (n - 1))])

    def is_cptp_x(self, x):
        _, c, pair = self.unpack_x(x)
        return pair.min() >= 0 and min(np.linalg.eigvalsh(cq).min() for cq in c) >= 0

    def jac_sparsity(self):
        """Which data entries each parameter can change, the same pattern in
        the x, z and theta coordinates: a block on the qubits S depends on the
        local parameters of the qubits in S and on the rates of the edges that
        meet S (vacuum blocks do not depend on any parameter)."""
        from scipy.sparse import lil_matrix
        n = self.n
        pairs = (self.pairs if self.pairs is not None
                 else [(i, j) for i in range(n) for j in range(i + 1, n)])
        J = lil_matrix((1 + 9 * n + 81 * len(pairs), self.n_params), dtype=np.int8)

        def cols(sites):
            c = [9 * q + k for q in sites for k in range(9)]
            for e in range(n - 1):
                if e in sites or e + 1 in sites:
                    c += [9 * n + 9 * e + k for k in range(9)]
            return c

        for q in range(n):
            for r in range(1 + 9 * q, 1 + 9 * q + 9):
                J[r, cols([q])] = 1
        for k, (i, j) in enumerate(pairs):
            cs = cols([i, j])
            for r in range(1 + 9 * n + 81 * k, 1 + 9 * n + 81 * (k + 1)):
                J[r, cs] = 1
        return J.tocsr()

    def fit(self, target, rng, starts=4, max_nfev=2000, stop_at=1e-12, weights=None,
            x0s=None, tol=1e-15, sparse=None):
        """Fit in x from the data-driven start (then random starts if needed).
        If the optimum is not CPTP, project it onto the CPTP set and refit in z
        with the constraints as bounds.  The returned channel is CPTP whatever
        the data.  `weights` multiply the residuals (1 / standard deviation for
        noisy data).  `x0s`, if given, are starting points in theta and
        replace the default ones.  `tol` is the optimiser's xtol, ftol and
        gtol; for noisy data a loose value suffices.  `sparse` (default: more
        than 10 qubits) uses the Jacobian's sparsity pattern, which makes the
        cost of a finite-difference Jacobian independent of N."""
        from scipy.optimize import least_squares
        if sparse is None:
            sparse = self.n > 10
        jopt = ({'jac_sparsity': self.jac_sparsity(), 'tr_solver': 'lsmr'} if sparse
                else {})
        w = np.ones_like(target) if weights is None else weights
        norm = np.linalg.norm(w * target)
        best = None
        if x0s is None:
            x0s = self.start_points(target, rng, starts)
        starts_x = [self.x_from_theta(th) for th in x0s]
        for x0 in starts_x:
            res = least_squares(lambda x: w * (self.data(self.cores_x(x)) - target), x0,
                                method='trf', jac='2-point', x_scale='jac', xtol=tol,
                                ftol=tol, gtol=tol, max_nfev=max_nfev, **jopt)
            r = np.linalg.norm(res.fun) / norm
            if best is None or r < best[1]:
                best = (res.x, r)
            if r < stop_at:
                break
        x = best[0]
        if not self.is_cptp_x(x):
            fz = lambda z: w * (self.data(lindblad_cores(*self.unpack_z(z))) - target)  # noqa: E731
            if sparse:
                # the inexact sparse solver does not converge with many active
                # bounds: grouped finite differences, then the exact solver
                S = jopt['jac_sparsity']
                groups = column_groups(S)
                jac = lambda z: grouped_jacobian(fz, z, S, groups)  # noqa: E731
            else:
                jac = '2-point'
            res = least_squares(
                fz, self.z_from_x(x), bounds=(self.z_lower_bounds(), np.inf), method='trf',
                jac=jac, x_scale=1.0, xtol=tol, ftol=tol, gtol=tol,
                max_nfev=max_nfev)   # x_scale='jac' crawls with many active bounds
            x = self.x_from_z(res.x)
        theta = self.theta_from_x(x)
        r = np.linalg.norm(self.residual(theta, target, weights)) / norm
        return self.cores(theta), r, theta

    def x_from_theta(self, theta):
        rot, c, pair = self.unpack(theta)
        loc = np.concatenate([rot, c[:, _TRIU[0], _TRIU[1]]], axis=1)
        return np.concatenate([loc.ravel(), pair.ravel()])
