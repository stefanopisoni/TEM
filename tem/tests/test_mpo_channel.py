"""A general (non-Pauli) noise channel given as an MPO, against dense algebra.

The channel is SSP but not symmetric: local unital noise with coherent
rotations, and a correlated random rotation on one pair.  This is the form in
which a learned channel reaches TEM (:class:`tem.channels.MPOChannel`).
Checked at n = 4, where every superoperator can be formed densely:

  * forward evolution through MPO noise equals the dense noisy state;
  * the state-side map recovers the ideal state;
  * both observable-side routes recover the ideal expectation value, and they
    do so only because the adjoint (transposed) inverse is applied -- the
    untransposed inverse, used as for SPL noise, gives a wrong value.

Run:  python3 -m tem.tests.test_mpo_channel
"""
import numpy as np

from tem import channels as ch
from tem import circuit as ci
from tem import map as tmap
from tem import observable as ob
from tem.basis import PTM
from tem.compress import legacy_core
from tem.tests import dense as D

np.seterr(all="ignore")
FAIL = 0
N, STEPS = 4, 2
PLAN = legacy_core(256, cutoff=0.0)


def chk(name, got, want, tol):
    global FAIL
    d = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    ok = d <= tol
    FAIL += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<58} max|d| = {d:.2e}")


def rot(v):
    """SO(3) rotation by |v| about v (Rodrigues)."""
    th = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / th
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def local_ptm(rng):
    """Rotation after a Pauli channel: SSP, unital, not symmetric."""
    p = rng.uniform(0, 0.04, 3)
    lam = 1 - 2 * np.array([p[1] + p[2], p[0] + p[2], p[0] + p[1]])
    M = np.eye(4)
    M[1:, 1:] = rot(rng.normal(scale=0.05, size=3)) @ np.diag(lam)
    return M


def correlated_rotation(n, sites, theta):
    """Average of Ad(exp(-i t (X_i + Y_j) / 2)) over t = +-theta: a mixture of
    product unitaries, so SSP and CPTP, with no Pauli-diagonal form."""
    i, j = sites
    H = (D.embed(D.X, (i,), n) + D.embed(D.Y, (j,), n)) / 2
    w, V = np.linalg.eigh(H)
    out = 0
    for t in (theta, -theta):
        U = (V * np.exp(-1j * t * w)) @ V.conj().T
        out = out + 0.5 * D.unitary_superoperator(U, n)
    return out.real


def kron_all(ms):
    out = np.ones((1, 1))
    for m in ms:
        out = np.kron(out, m)
    return out


def dense_to_cores(E, n, tol=1e-13):
    """MPO cores A[l, a_out, a_in, r] of a dense PTM, by sequential SVD."""
    T = E.reshape([4] * (2 * n))
    perm = [x for q in range(n) for x in (q, n + q)]
    C = T.transpose(perm).reshape([16] * n)
    cores, left = [], 1
    for q in range(n - 1):
        U, s, Vt = np.linalg.svd(C.reshape(left * 16, -1), full_matrices=False)
        k = max(1, int((s > tol * s[0]).sum()))
        cores.append(U[:, :k].reshape(left, 4, 4, k))
        C = s[:k, None] * Vt[:k]
        left = k
    cores.append(C.reshape(left, 4, 4, 1))
    return cores


def main():
    rng = np.random.default_rng(3)
    E = kron_all([local_ptm(rng) for _ in range(N)]) @ correlated_rotation(N, (1, 2), 0.3)
    print(f"  channel: asymmetry ||E - E^T|| / ||E - I|| = "
          f"{np.linalg.norm(E - E.T) / np.linalg.norm(E - np.eye(4 ** N)):.2f}")
    chan = ch.MPOChannel(dense_to_cores(E, N), dense_to_cores(np.linalg.inv(E), N), "test")
    circ = ci.tfim_trotter(N, STEPS, 1.0, 0.5236, 0.5, chan, chan)
    obs = ob.global_z(N)
    A = D.observable_matrix(obs.pauli_strings(N), N)

    # dense reference
    P = D.pauli_basis(N)
    rho, rho0 = D.zero_density(N), D.zero_density(N)
    for L in circ:
        U = D.layer_unitary(L.ops, N)
        rho0 = U @ rho0 @ U.conj().T
        rho = D.from_coeffs(E @ D.coeffs(U @ rho @ U.conj().T, N, P), N, P)
    ideal, noisy_val = D.expect(A, rho0).real, D.expect(A, rho).real
    print(f"  <O> ideal {ideal:+.6f}, noisy {noisy_val:+.6f}")

    noisy = tmap.evolve(circ, PLAN)
    chk("forward evolution = dense noisy state",
        np.asarray(noisy.to_dense()).ravel(), D.coeffs(rho, N, P), 1e-12)
    mit = tmap.mitigate_state(noisy, circ, PLAN)
    chk("state-side map recovers the ideal state",
        np.asarray(mit.to_dense()).ravel(), D.coeffs(rho0, N, P), 1e-11)
    B = tmap.apply_to_observable(obs.as_mps(N, PTM), circ, PLAN)
    chk("observable route (direct) recovers <O>", PTM.expect(B, noisy, N).real, ideal, 1e-11)
    M = tmap.build_mpo(circ, PLAN)
    B2 = PLAN.observable.apply(M, obs.as_mps(N, PTM))
    chk("observable route (standalone map) recovers <O>",
        PTM.expect(B2, noisy, N).real, ideal, 1e-11)
    wrong = {id(chan): chan.mpo(inverse=True, adjoint=False)}
    B3 = tmap.apply_to_observable(obs.as_mps(N, PTM), circ, PLAN, noise_inverse=wrong)
    d = abs(PTM.expect(B3, noisy, N).real - ideal)
    ok = d > 1e-4
    global FAIL
    FAIL += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {'untransposed inverse is wrong (control)':<58} "
          f"|d| = {d:.2e}")
    return FAIL


if __name__ == "__main__":
    raise SystemExit(main())
