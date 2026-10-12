"""Checks for the Fig. 4 stabiliser experiment.

The experiment's value to the package is that every quantity has a closed
form, so this module is mostly a confrontation between the tensor network and
dense arithmetic that knows nothing about it:

  * Clifford propagation against explicit 2^n x 2^n conjugation;
  * the noisy expectation against a density-matrix simulation;
  * B = M^dag(A) against ``gamma * O_L``, by both observable-side routes and
    by the standalone map of Appendix M, all three against the dense
    mitigation map;
  * the aligned measurement's unbiasedness by enumerating its outcomes.

It also checks that a sweep killed mid-run and resumed from its state file
returns what the uninterrupted sweep does.
"""
import dataclasses
import itertools
import os
import sys
import tempfile

import numpy as np

from tem import map as _map, stabiliser as st
from tem.basis import PTM
from tem.compress import clifford_plan
from tem.examples import fig4
from tem.examples.fig4 import low_weight_observable
from tem.tests import dense

FAIL = 0


def chk(name, got, want, tol=1e-10):
    global FAIL
    d = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    ok = d < tol
    FAIL += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<52s} max|d| = {d:.2e}")


def chk_true(name, cond, detail=""):
    global FAIL
    FAIL += (not cond)
    print(f"  [{'ok ' if cond else 'FAIL'}] {name:<52s} {detail}")


def layers_as_data(circuit):
    """The circuit in the plain (ops, gens) form ``tem.tests.dense`` takes."""
    return [(list(L.ops), [(g.paulis, g.sites, g.rate) for g in L.channel])
            for L in circuit]


# --- the Clifford group -------------------------------------------------------
print("single-qubit Clifford group")
group = st.clifford_1q_group()
chk_true("closure gives 24 elements", len(group) == 24, f"{len(group)}")
prods = set()
for U in group.values():
    for V in group.values():
        prods.add(st.pauli_action(U @ V))
chk_true("closed under multiplication", len(prods) == 24, f"{len(prods)} products")
chk_true("names are the signed (X, Z) images",
         all(name == st._action_name(U) for name, U in group.items()))
bad = [name for name, U in group.items()
       if abs(abs(np.linalg.det(U)) - 1.0) > 1e-12]
chk_true("every element is unitary", not bad, str(bad))

# --- propagation vs dense conjugation ----------------------------------------
print("\nPauli propagation against dense conjugation (n = 4)")
n = 4
rng = np.random.default_rng(3)
ch_e, ch_o = st.stabiliser_noise(n, rng)
circ = st.brickwork(n, 4, ch_e, ch_o, seed=5)
strings, OL = st.layer_strings(circ, st.z_string(n))

U_run = np.eye(2 ** n, dtype=complex)
for l, L in enumerate(circ):
    U_run = dense.layer_unitary(L.ops, n) @ U_run
    P = dense.pauli_matrix(strings[l].letters) * strings[l].sign
    chk(f"V_1..V_{l + 1}(Z^4) == propagated string",
        U_run @ dense.pauli_matrix("Z" * n) @ U_run.conj().T, P, 1e-12)

back, pre = st.layer_strings(circ, OL, backward=True)
chk_true("back-propagating O_L reproduces the forward strings",
         all(b == s for b, s in zip(back, strings)))
chk_true("and lands back on the initial stabiliser",
         pre == st.z_string(n), f"{pre.letters} sign {pre.sign}")

# The paper's own low-weight string has no support below qubit 10, so on a
# 4-qubit register it would be the identity and every check below it would
# pass vacuously.  What panel (c) actually exercises is the *mechanism* -- a
# low-weight observable propagated back through the circuit, with the initial
# state re-prepared to be stabilised by the result -- so the mechanism is
# tested here on a string that fits, and the paper's own string is checked for
# its letters in ``fig4.validate`` at n = 100 where it belongs.
low = st.from_sites(n, {0: "X", 2: "Y"})
chk_true("the small low-weight probe is not vacuous", low.weight == 2,
         f"weight {low.weight}")
chk_true("the paper's own string is the caption's, at n = 100",
         low_weight_observable(100).counts()
         == {"I": 80, "X": 17, "Y": 2, "Z": 1})
lstr, GL = st.layer_strings(circ, low, backward=True)
U_all = np.eye(2 ** n, dtype=complex)
for L in circ:
    U_all = dense.layer_unitary(L.ops, n) @ U_all
chk("G_L == U_L^dag O U_L",
    U_all.conj().T @ dense.pauli_matrix(low.letters) @ U_all,
    dense.pauli_matrix(GL.letters) * GL.sign, 1e-12)

prep = st.stabilised_state(GL)
ket = np.array([1.0])
for letter, sgn in prep:
    sig = {"X": dense.X, "Y": dense.Y, "Z": dense.Z}[letter]
    w, v = np.linalg.eigh(sig)
    ket = np.kron(ket, v[:, 1 if sgn > 0 else 0])
chk("the prepared product state is a +1 eigenstate of G_L",
    (dense.pauli_matrix(GL.letters) * GL.sign) @ ket, ket, 1e-12)

# --- the vectorised noise table ----------------------------------------------
print("\nSPL eigenvalues: NoiseTable against SPLChannel.eigenvalue")
table = st.NoiseTable(ch_e)
for sp in strings + [low, GL]:
    chk(f"f_P, weight {sp.weight}", np.exp(table.log_eigenvalue(sp.indices())),
        ch_e.eigenvalue(sp.letters), 1e-14)
chk("gamma_PEC per layer", table.gamma_pec(), ch_e.gamma_pec(), 1e-12)
chk("calibrated gamma_bar - 1", st.gamma_bar(ch_e, n) - 1.0,
    st.PAPER_GAMMA_BAR_EXCESS, 1e-12)

# --- the noisy expectation against a density matrix ---------------------------
print("\nnoisy expectation against a dense density-matrix simulation (n = 4)")
data = layers_as_data(circ)
f = st.noise_factors(circ, strings)
rho_ideal = dense.evolve(data, n, noiseless=True)
rho_noisy = dense.evolve(data, n)
O_L = dense.pauli_matrix(OL.letters) * OL.sign
chk("exact <O_L> == 1", dense.expect(O_L, rho_ideal).real, 1.0, 1e-12)
chk("noisy <O_L> == prod_l f_l", dense.expect(O_L, rho_noisy).real,
    float(np.prod(f)), 1e-12)
chk("Tr[rho] == 1", np.trace(rho_noisy).real, 1.0, 1e-12)

rho_low_ideal = np.outer(ket, ket.conj())
rho_low = np.outer(ket, ket.conj())
for ops, gens in data:
    U = dense.layer_unitary(ops, n)
    rho_low_ideal = U @ rho_low_ideal @ U.conj().T
    rho_low = dense.apply_channel(U @ rho_low @ U.conj().T, gens, n)
O_low = dense.pauli_matrix(low.letters)
chk("low-weight arm: exact <O> == 1 on the re-stabilised state",
    dense.expect(O_low, rho_low_ideal).real, 1.0, 1e-12)
chk("low-weight arm: noisy <O> == prod_l f_{Q_l}",
    dense.expect(O_low, rho_low).real,
    float(np.prod(st.noise_factors(circ, lstr))), 1e-12)

# --- B = M^dag(A) -------------------------------------------------------------
print("\nB = M^dag(A) against the closed form and the dense map")
plan = clifford_plan(chi=64)
gamma = float(np.prod(1.0 / f))
inv = st.inverse_channel_mpos(circ, plan, PTM)
arm_mpo = st.tem_amplification(circ, OL, plan, PTM, noise_inverse=inv)
arm_sweep = st.tem_amplification(circ, OL, plan, PTM)
chk("observable route, prebuilt Lambda^-1", arm_mpo.gamma, gamma, 1e-11 * gamma)
chk("observable route, generator sweep", arm_sweep.gamma, gamma, 1e-11 * gamma)
chk("B is proportional to O_L (residual)", arm_mpo.residual, 0.0, 1e-12)
chk_true("vec(B) never leaves bond 1", arm_mpo.max_bond == 1,
         f"max bond {arm_mpo.max_bond}")

M = dense.mitigation_map([(ops, gens) for ops, gens in data], n)
a = dense.coeffs(O_L, n)
b = M.T @ a                                    # M^dag in the Pauli basis
chk("dense mitigation map gives the same gamma",
    b @ a / (a @ a), gamma, 1e-10 * gamma)
chk("dense M^dag(O_L) is parallel to O_L",
    np.linalg.norm(b - gamma * a), 0.0, 1e-9 * gamma)

# the standalone-MPO route of Appendix M, at a size where it is affordable
Mdag = _map.build_mpo(circ, plan, PTM)
B = plan.observable.apply(Mdag, OL.as_observable().as_mps(n, PTM))
chk("standalone M^dag MPO (App. M route)",
    st.pauli_coefficient(B, OL.letters) * OL.sign, gamma, 1e-9 * gamma)
print(f"       (the standalone map reaches bond {Mdag.max_bond()} where the "
      f"observable route stays at {arm_mpo.max_bond})")

# --- the aligned measurement ---------------------------------------------------
print("\nthe aligned measurement (App. I), by enumerating its outcomes (n = 4)")
def enumerate_estimator(sp, rho, amp, label):
    """Sum P(k) xi(k) over every outcome of the aligned product measurement."""
    eff, dua = [], []
    for letter in st.aligned_bases(sp):
        sig = {"X": dense.X, "Y": dense.Y, "Z": dense.Z}[letter]
        _w, v = np.linalg.eigh(sig)
        eff.append([np.outer(v[:, c], v[:, c].conj()) for c in (1, 0)])
        dua.append([0.5 * (np.eye(2) + s * sig) for s in (+1.0, -1.0)])
    B_mat = amp * dense.pauli_matrix(sp.letters) * sp.sign
    total, values = 0.0, set()
    for combo in itertools.product((0, 1), repeat=n):
        Pi = dense.kron_all([eff[q][c] for q, c in enumerate(combo)])
        Dk = dense.kron_all([dua[q][c] for q, c in enumerate(combo)])
        total += np.trace(rho @ Pi).real * np.trace(B_mat @ Dk).real
        values.add(round(np.trace(B_mat @ Dk).real, 9))
    chk(f"{label}: sum_k P(k) xi(k) == exact value 1", total, 1.0, 1e-10)
    chk_true(f"{label}: xi takes only the two values +-gamma",
             values == {round(amp, 9), round(-amp, 9)}, f"{sorted(values)}")


enumerate_estimator(OL, rho_noisy, gamma, "high weight")
# The low-weight arm measures its identity sites in an arbitrary basis (Z) and
# starts from a non-trivial product state; neither may bias the estimator.
gamma_low = float(np.prod(1.0 / st.noise_factors(circ, lstr)))
enumerate_estimator(low, rho_low, gamma_low, "low weight ")

# --- the shot model -------------------------------------------------------------
print("\nthe shot model")
rng = np.random.default_rng(0)
S = 400_000
signs = st.sample_signs(f, S, rng)
sd = np.sqrt(max(1.0 - np.prod(f) ** 2, 1e-12) / S)
chk("per-layer flips reproduce prod_l f_l (within 5 sigma)",
    abs(signs.mean() - np.prod(f)) / sd, 0.0, 5.0)
chk_true("outcomes are +-1", set(np.unique(signs)) <= {-1, 1})
collapsed = st.sample_signs([float(np.prod(f))], S, np.random.default_rng(0))
chk("collapsing the layers into one Bernoulli agrees",
    abs(collapsed.mean() - signs.mean()) / sd, 0.0, 5.0)

# --- a resumed sweep is the uninterrupted sweep ------------------------------------
print("\nresuming the Fig. 4 sweep from its state file")


class Killed(Exception):
    pass


def killed_at(n_calls):
    """A checkpoint that dies on its n-th call, as a job at its wall clock does."""
    calls = []

    def checkpoint(_points):
        calls.append(None)
        if len(calls) == n_calls:
            raise Killed
    return checkpoint


FROM_MAP = ("gamma_tn", "residual", "tem", "tem_sd", "overhead")
for route in ("map", "observable"):
    cfg = fig4.Fig4Config(n_qubits=6, depths=(0, 2, 4, 6), chi=64,
                          n_shots=4000, route=route,
                          with_zne=(route == "observable"))
    whole, _ = fig4.run(cfg, verbose=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state.npz")
        try:
            fig4.run(cfg, verbose=False, checkpoint=killed_at(3),
                     state_path=path)
        except Killed:
            pass
        # Killed while depth 4 was being checkpointed: its state is not on disk.
        on_disk = sorted({p.depth for p in fig4.load_state(path, cfg)[0]})
        chk_true(f"{route}: the killed run left depths 0 and 2 on disk",
                 on_disk == [0, 2], f"{on_disk}")
        resumed, _ = fig4.run(cfg, verbose=False, state_path=path)
        a, b = fig4.to_arrays(whole), fig4.to_arrays(resumed)
        # The shot stream and every closed form come back bit for bit; what is
        # read off the restored map agrees to round-off (see MitigationMap.restore).
        # That error is scaled by max(|value|, 1): a standard error that is
        # zero up to round-off (every shot +1) has no relative error to speak of.
        exact = [k for k in a if k not in ("seconds",) + FROM_MAP]
        same = [k for k in exact
                if np.array_equal(a[k], b[k], equal_nan=(k != "arm"))]
        chk_true(f"{route}: shots and closed forms resume bit for bit",
                 len(same) == len(exact),
                 f"{len(same)}/{len(exact)} columns identical")
        chk(f"{route}: map-derived columns resume to round-off",
            max(float(np.max(np.abs(a[k] - b[k])
                             / np.maximum(np.abs(a[k]), 1.0)))
                for k in FROM_MAP), 0.0, 1e-12)
        try:
            fig4.load_state(path, dataclasses.replace(cfg, chi=32))
            refused = False
        except ValueError as e:
            refused = "chi" in str(e)
        chk_true(f"{route}: a state from another configuration is refused",
                 refused)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
sys.exit(1 if FAIL else 0)
