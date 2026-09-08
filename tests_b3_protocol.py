"""Check the per-configuration conditional moments against the unconditional
ones: summing over all 3^n basis configurations, weighted by P(cfg), must
reproduce exactly what exact_xi_moments contracts in one pass."""

import itertools, os, sys
import numpy as np

os.environ["TEM_IMPORT_ONLY"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tem_mpo_SPL_TN as tem          # noqa: E402
import b3_protocol as b3                   # noqa: E402
import reproduce_fig3_full as fig3         # noqa: E402

FAIL = 0


def chk(name, got, want, tol):
    global FAIL
    d = abs(float(np.real(got)) - float(np.real(want)))
    rel = d / max(abs(float(np.real(want))), 1e-300)
    ok = rel < tol
    FAIL += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<46s} rel = {rel:.2e}")


def build_state(n, seed):
    """A genuine noisy state: random 1q/2q gates then an SPL noise sweep, so
    the outcome probabilities are physical and the trace is 1."""
    rng = np.random.default_rng(seed)
    v = tem.vec_zero_state_mps(n)
    ops = []
    for q in range(n):
        h = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        u, _ = np.linalg.qr(h)
        ops.append(("1q", q, u))
    for q in range(n - 1):
        ops.append(("2q", q, q + 1, tem.CNOT if hasattr(tem, "CNOT") else
                    np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                              [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)))
    v = tem.apply_ops_forward(v, ops, 64)
    gens = tem.make_spl_generators_appendixO(n, rng)
    return tem.apply_noise_sweep(v, gens, n, 64)


for n, probs in ((3, (0.05, 0.05, 0.90)), (4, (0.001, 0.001, 0.998)),
                 (4, (1 / 3, 1 / 3, 1 / 3))):
    print(f"\nn = {n}, frame {probs}")
    tem.PI, tem.DUAL = tem.build_povm_frame("pauli", probs)
    tem.N_OUTCOMES = len(tem.PI)

    vec_rho = build_state(n, seed=11 + n)
    vec_B = tem.vec_observable_mps(
        [(0.7, "Z" * n), (-0.4, "X" + "Z" * (n - 1)), (0.2, "Y" * n)], n)

    A_pi, _ = tem.build_povm_sampler(vec_rho, n)
    BT = tem.build_xi_kernel(vec_B, n)
    m1_ref, m2_ref = tem.exact_xi_moments(A_pi, BT, n)

    tot_p = tot_m1 = tot_m2 = 0.0
    for cfg in itertools.product(range(3), repeat=n):
        c1, c2, p = b3.conditional_moments(A_pi, BT, cfg)
        tot_p += p
        tot_m1 += p * c1
        tot_m2 += p * c2

    chk("sum_cfg P(cfg) == 1", tot_p, 1.0, 1e-12)
    chk("sum_cfg P(cfg) E[xi|cfg] == E[xi]", tot_m1, m1_ref.real, 1e-10)
    chk("sum_cfg P(cfg) E[xi^2|cfg] == E[xi^2]", tot_m2, m2_ref.real, 1e-10)
    chk("E[xi] == Tr[B rho]", m1_ref.real,
        tem.expect_B_rho_tn(vec_B, vec_rho, n).real, 1e-10)

    # P(cfg) must factorise into the frame probabilities: it is contracted
    # from vec(rho), not assumed, so this checks the outcome-row indexing.
    cfg = tuple(int(x) for x in np.random.default_rng(3).integers(0, 3, n))
    _, _, p = b3.conditional_moments(A_pi, BT, cfg)
    chk("P(cfg) == prod_q p_{a_q}", p,
        float(np.prod([probs[a] for a in cfg])), 1e-10)


print("\nHermitian-estimator numerical guard")
large_real = np.array([1.0e9 + 1.0e-3j])
projected = fig3._real_estimator_values(large_real)
chk("scale-relative roundoff is projected to real", projected[0], 1.0e9,
    1e-15)

try:
    fig3._real_estimator_values(np.array([1.0 + 1.0e-4j]))
except ValueError:
    print("  [ok ] significant imaginary component is rejected")
else:
    print("  [FAIL] significant imaginary component was accepted")
    FAIL += 1

chk("Accelerate selects validator-only complex128",
    fig3._production_ptm_dtype("accelerate") is np.complex128, True, 1e-15)
chk("OpenBLAS selects real float64",
    fig3._production_ptm_dtype("scipy-openblas") is np.float64, True, 1e-15)

fig3.configure_experiment(10, (1, 5, 10))
chk("custom Trotter count", fig3.N_TROTTER, 10, 1e-15)
if fig3.MEASURE_STEPS == (1, 5, 10):
    print("  [ok ] custom measurement schedule")
else:
    print(f"  [FAIL] custom measurement schedule: {fig3.MEASURE_STEPS}")
    FAIL += 1
try:
    fig3.configure_experiment(10, (1, 5, 5))
except ValueError:
    print("  [ok ] duplicate measurement steps are rejected")
else:
    print("  [FAIL] duplicate measurement steps were accepted")
    FAIL += 1

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
sys.exit(1 if FAIL else 0)
