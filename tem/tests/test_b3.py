"""The conditional moments of Eq. (B.3) must recombine into the unconditional ones.

Summing over all ``3^n`` basis configurations, weighted by ``P(cfg)``, has to
reproduce exactly what ``estimator.exact_moments`` contracts in one pass -- and
both have to agree with a brute-force sum over the whole ``K^n`` outcome space
(:mod:`tem.tests.dense`).  Three legs, no shared code between the first and the
last, so a convention error in the outcome-row indexing cannot hide.

Run:  python3 -m tem.tests.test_b3
"""
import itertools
import sys

import numpy as np

from tem import b3
from tem import channels as ch
from tem import circuit as ci
from tem import estimator as est
from tem import map as tmap
from tem import povm
from tem.basis import PTM
from tem.compress import legacy_core
from tem.tests import dense as D

np.seterr(all="ignore")
FAIL = 0
PLAN = legacy_core(256, cutoff=0.0)


def chk(name, got, want, tol):
    global FAIL
    d = abs(float(np.real(got)) - float(np.real(want)))
    rel = d / max(abs(float(np.real(want))), 1e-300)
    ok = rel < tol
    FAIL += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<46s} rel = {rel:.2e}")


def build(n, seed):
    """A genuine noisy state and a mixed-weight observable, both ways.

    The state comes from a random RY/CZ circuit followed by an Appendix-O SPL
    sweep, so the outcome probabilities are physical and the trace is 1.
    """
    rng = np.random.default_rng(seed)
    chan = ch.appendix_o_generators(n, rng)
    circ = ci.ry_cz(n, 2, chan, seed=seed)
    rho = tmap.evolve(circ, PLAN, PTM)
    terms = [(0.7, "Z" * n), (-0.4, "X" + "Z" * (n - 1)), (0.2, "Y" * n)]
    B = PTM.observable(terms, n)
    layers = [(L.ops, [(tuple(g.paulis), tuple(g.sites), g.rate)
                       for g in L.channel]) for L in circ]
    return (rho, B,
            D.evolve(layers, n, noiseless=False),
            D.observable_matrix(terms, n))


for n, probs in ((3, (0.05, 0.05, 0.90)), (4, (0.001, 0.001, 0.998)),
                 (4, (1 / 3, 1 / 3, 1 / 3))):
    print(f"\nn = {n}, frame {probs}")
    frame = povm.PauliFrame(probs)
    eff, dua = D.pauli_frame(probs)
    rho, B, rho_d, B_d = build(n, seed=11 + n)

    A_pi, _R = est.build_sampler(rho, n, frame, PTM)
    BT = est.build_xi_kernel(B, n, frame, PTM)
    m1_ref, m2_ref = est.exact_moments(A_pi, BT, n)
    m1_den, m2_den = D.shadow_moments(rho_d, B_d, eff, dua, n)

    chk("contracted E[xi] == enumerated E[xi]", m1_ref.real, m1_den, 1e-9)
    chk("contracted E[xi^2] == enumerated E[xi^2]", m2_ref.real, m2_den, 1e-8)
    chk("E[xi] == Tr[B rho]", m1_ref.real, D.expect(B_d, rho_d).real, 1e-9)

    tot_p = tot_m1 = tot_m2 = 0.0
    for cfg in itertools.product(range(3), repeat=n):
        c1, c2, p = b3.conditional_moments(A_pi, BT, cfg)
        tot_p += p
        tot_m1 += p * c1
        tot_m2 += p * c2

    chk("sum_cfg P(cfg) == 1", tot_p, 1.0, 1e-12)
    chk("sum_cfg P(cfg) E[xi|cfg] == E[xi]", tot_m1, m1_ref.real, 1e-10)
    chk("sum_cfg P(cfg) E[xi^2|cfg] == E[xi^2]", tot_m2, m2_ref.real, 1e-10)

    # P(cfg) must factorise into the frame probabilities: it is contracted
    # from the state, not assumed, so this checks the outcome-row indexing.
    cfg = tuple(int(x) for x in np.random.default_rng(3).integers(0, 3, n))
    _, _, p = b3.conditional_moments(A_pi, BT, cfg)
    chk("P(cfg) == prod_q p_{a_q}", p,
        float(np.prod([probs[a] for a in cfg])), 1e-10)
    _d1, _d2, dp = D.conditional_moments(rho_d, B_d, eff, dua, cfg, n)
    chk("P(cfg) == enumerated P(cfg)", p, dp, 1e-10)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
sys.exit(1 if FAIL else 0)
