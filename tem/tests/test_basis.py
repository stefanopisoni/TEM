"""Validate the PTM basis two independent ways.

Every PTM object is built both directly (from its defining trace formula) and
by similarity transform from the vec-basis object the pipeline already uses.
A convention error shows up as a disagreement between the two rather than as
a silently wrong pipeline.
"""

import os, sys
import numpy as np

from tem.tests._root import core

tem = core()
from tem import basis as ptm

# This file transforms the *vec-basis* objects into PTM and checks them against
# ptm.py's direct constructions, so the reference side must be pinned to "vec".
# gate_super_1q / gate_super_2q dispatch on REPRESENTATION, and leaving it at
# the module default would hand back an already-PTM matrix to be transformed a
# second time.
tem.REPRESENTATION = "vec"

rng = np.random.default_rng(5)
FAIL = 0


def chk(name, got, want, tol=1e-12):
    global FAIL
    d = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    ok = d < tol
    FAIL += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<52s} max|d| = {d:.2e}")


def rand_u(k):
    h = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
    q, r = np.linalg.qr(h)
    return q * (np.diag(r) / abs(np.diag(r)))


print("basis change")
chk("S_TO_PTM @ S_TO_VEC == I", ptm.S_TO_PTM @ ptm.S_TO_VEC, np.eye(4))
chk("covector == 2 x ket", ptm.covector(ptm.SIGMA[2]), 2 * ptm.ket(ptm.SIGMA[2]))
for a in range(4):
    e = np.zeros(4); e[a] = 1.0
    chk(f"ket(sigma_{ptm.LABELS[a]}) == e_{ptm.LABELS[a]}", ptm.ket(ptm.SIGMA[a]), e)
chk("ket(|0><0|) == (1/2, 0, 0, 1/2)",
    ptm.ket(np.array([[1, 0], [0, 0]], dtype=complex)), [0.5, 0, 0, 0.5])

print("\n1-qubit unitary superoperator: direct vs similarity transform")
for _ in range(4):
    U = rand_u(2)
    R = ptm.super_1q(U)
    chk("Tr formula == S kron(U,U*) S^-1", R,
        ptm.from_vec_super(tem.gate_super_1q(U)))
    chk("  R is orthogonal (R R^T = I)", R @ R.T, np.eye(4))
chk("super_1q(I) == I", ptm.super_1q(np.eye(2, dtype=complex)), np.eye(4))

print("\n2-qubit unitary superoperator")
for _ in range(3):
    U2 = rand_u(4)
    G = ptm.super_2q(U2)
    G_sim = ptm.from_vec_super(
        tem.gate_super_2q(U2).reshape(16, 16), n_sites=2).reshape(4, 4, 4, 4)
    chk("Tr formula == similarity transform", G, G_sim)
    chk("  orthogonal as a 16x16", G.reshape(16, 16) @ G.reshape(16, 16).T,
        np.eye(16))
cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                dtype=complex)
chk("CNOT PTM is a signed permutation",
    np.abs(ptm.super_2q(cnot).reshape(16, 16)).sum(axis=0), np.ones(16))

print("\nSPL noise is diagonal in this basis")
for p in (1, 2, 3):
    for lam in (0.001, 0.05, 0.3):
        w = 0.5 * (1.0 + np.exp(-2 * lam))
        Lam_vec = w * np.eye(4) + (1 - w) * tem.pauli_super(tem.PAULI[
            ptm.LABELS[p]])
        R = ptm.from_vec_super(Lam_vec)
        chk(f"Lambda({ptm.LABELS[p]}, lam={lam}) == diag(spl_diagonal)",
            R, np.diag(ptm.spl_diagonal(p, w)))
        chk("  eigenvalue is exp(-2 lam) off the commutant",
            ptm.spl_diagonal(p, w)[(p % 3) + 1], np.exp(-2 * lam))
        # the inverse: same construction with w_inv, no square roots involved
        w_inv = 0.5 * (1.0 + np.exp(+2 * lam))
        chk("  forward x inverse diagonal == 1",
            ptm.spl_diagonal(p, w) * ptm.spl_diagonal(p, w_inv), np.ones(4))

print("\ncommutation signs")
for p in range(1, 4):
    for a in range(4):
        comm = np.allclose(ptm.SIGMA[a] @ ptm.SIGMA[p],
                           ptm.SIGMA[p] @ ptm.SIGMA[a])
        chk(f"  sign[{ptm.LABELS[a]},{ptm.LABELS[p]}]",
            ptm.commutation_signs(p)[a], 1.0 if comm else -1.0)

print("\nnon-real input is rejected rather than silently truncated")
try:
    ptm._real(np.array([1 + 1j]), "deliberate")
    print("  [FAIL] _real accepted a complex value"); FAIL += 1
except ValueError:
    print("  [ok ] _real raises on a genuinely complex value")

print("\nproduction PTM dtype follows the BLAS backend")
chk("Accelerate -> complex128 validation dtype",
    int(ptm.production_ptm_dtype("accelerate") is np.complex128), 1)
chk("OpenBLAS -> float64 Hermitian dtype",
    int(ptm.production_ptm_dtype("scipy-openblas") is np.float64), 1)
chk("module PTM matches detected BLAS",
    int(ptm.PTM.dtype == np.dtype(ptm.production_ptm_dtype())), 1)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
sys.exit(1 if FAIL else 0)
