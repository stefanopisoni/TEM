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

from channels import lindblad_cores, lindblad_inverse_cores
from ssp import local_vector
from markov_ansatz import DataModel

_TRIL = np.tril_indices(3)
_TRIU = np.triu_indices(3)


class LindbladAnsatz(DataModel):
    def __init__(self, n):
        self.n = n
        self.n_params = 9 * n + 9 * (n - 1)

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
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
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
            cols.append((local_vector(self.cores_x(a)) - local_vector(self.cores_x(b))) / (2 * h))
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

    def fit(self, target, rng, starts=4, max_nfev=2000, stop_at=1e-12):
        """Fit in x from the data-driven start (then random starts if needed),
        convert to the CPTP parametrisation, and polish there.  The returned
        channel is CPTP whatever the data."""
        from scipy.optimize import least_squares
        norm = np.linalg.norm(target)
        best = None
        starts_x = [self.x_from_theta(th) for th in self.start_points(target, rng, starts)]
        for x0 in starts_x:
            res = least_squares(lambda x: local_vector(self.cores_x(x)) - target, x0,
                                method='trf', jac='2-point', x_scale='jac', xtol=1e-15,
                                ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
            r = np.linalg.norm(res.fun) / norm
            if best is None or r < best[1]:
                best = (res.x, r)
            if r < stop_at:
                break
        theta = self.theta_from_x(best[0])
        r = np.linalg.norm(self.residual(theta, target)) / norm
        if r > stop_at:       # the unconstrained optimum left the CPTP set
            res = least_squares(self.residual, theta, args=(target,), method='trf',
                                jac='2-point', x_scale='jac', xtol=1e-15, ftol=1e-15,
                                gtol=1e-15, max_nfev=max_nfev)
            theta = res.x
            r = np.linalg.norm(res.fun) / norm
        return self.cores(theta), r, theta

    def x_from_theta(self, theta):
        rot, c, pair = self.unpack(theta)
        loc = np.concatenate([rot, c[:, _TRIU[0], _TRIU[1]]], axis=1)
        return np.concatenate([loc.ravel(), pair.ravel()])
