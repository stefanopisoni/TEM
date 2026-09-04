"""End-to-end equality of the "vec" and "ptm" representations.

The change of basis is site-local, so every scalar the pipeline produces must
agree to round-off: state evolution, the M^dag construction, Tr[B rho], the
exact shadow moments, and the Pauli-weight readout.  This is the test that
would catch a convention error the per-object tests in tests_ptm.py cannot,
because it exercises the objects in composition.
"""

import os, sys
import numpy as np

os.environ["TEM_IMPORT_ONLY"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tem_mpo_SPL_TN as tem      # noqa: E402
import pauli_weight as pw              # noqa: E402

FAIL = 0
N, STEPS, CHI = 5, 2, 64
FRAME = (0.05, 0.05, 0.90)


def chk(name, a, b, tol=1e-9):
    global FAIL
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = float(np.abs(a - b).max())
    rel = d / max(float(np.abs(b).max()), 1e-300)
    ok = rel < tol or d < 1e-13
    FAIL += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<44s} "
          f"vec={np.ravel(b)[0]:+.10e}  rel={rel:.2e}")


def build_layers(n, seed=17):
    rng = np.random.default_rng(seed)
    ge = tem.make_spl_generators_appendixO(n, rng)
    go = tem.make_spl_generators_appendixO(n, rng)
    return tem.make_tfim_trotter_layers(n, STEPS, tem.TFIM_H, tem.TFIM_J,
                                        tem.TFIM_DT, ge, go)


def run(rep, layers, n):
    tem.REPRESENTATION = rep
    tem.PI, tem.DUAL = tem.build_povm_frame("pauli", FRAME)
    tem.N_OUTCOMES = len(tem.PI)

    vA = tem.vec_observable_mps([(1.0, "Z" * n)], n)
    vI = tem.vec_identity_mps(n)

    ideal = tem.vec_zero_state_mps(n)
    noisy = tem.vec_zero_state_mps(n)
    for L in layers:
        tem.apply_ops_forward(ideal, L["ops"], CHI)
        tem.apply_ops_forward(noisy, L["ops"], CHI)
        noisy = tem.apply_noise_sweep(noisy, L["gens"], n, CHI)

    Mdag = tem.build_M_dag_mpo(layers, n, CHI)
    vB = Mdag.apply(vA)
    vB.compress(max_bond=CHI)

    A_pi, _ = tem.build_povm_sampler(noisy, n)
    m1, m2 = tem.exact_xi_moments(A_pi, tem.build_xi_kernel(vB, n), n)
    cP = tem.pauli_arrays(vB, n)

    # mitigate_state route as well: a second, independent path to <B rho>
    mit = tem.mitigate_state(noisy, layers, n, CHI)

    return {
        "ideal": tem.expect_B_rho_tn(vA, ideal, n).real,
        "noisy": tem.expect_B_rho_tn(vA, noisy, n).real,
        "trace": tem.expect_B_rho_tn(vI, noisy, n).real,
        "tem_obs": tem.expect_B_rho_tn(vB, noisy, n).real,
        "tem_state": tem.expect_B_rho_tn(vA, mit, n).real,
        "E_xi": m1.real, "E_xi2": m2.real,
        "cP_total": pw.total_weight(cP),
        "shadow": pw.shadow_norm_sq(cP, FRAME),
        "spec_xy": pw.weight_spectrum(cP, "XY"),
        "bond_B": float(vB.max_bond()), "bond_M": float(Mdag.max_bond()),
        "dtype_state": noisy[0].data.dtype, "dtype_B": vB[0].data.dtype,
        "state_tensors": list(noisy),
    }


layers = build_layers(N)
print(f"n = {N}, {STEPS} Trotter steps, chi = {CHI}, frame {FRAME}\n")
v = run("vec", layers, N)
p = run("ptm", layers, N)

for k in ("ideal", "noisy", "trace", "tem_obs", "tem_state",
          "E_xi", "E_xi2", "cP_total", "shadow", "spec_xy",
          "bond_B", "bond_M"):
    chk(k, p[k], v[k])

print(f"\n  dtypes: vec state {v['dtype_state']}, B {v['dtype_B']}")
print(f"          ptm state {p['dtype_state']}, B {p['dtype_B']}")
# The PTM objects are mathematically real, but the pipeline runs them in
# tem.PTM_DTYPE -- see the comment there: float64 hits an Accelerate fault at
# depth on this machine.  What must hold is that no genuine imaginary part
# appears, which is a stronger statement than the dtype.
im = max(float(np.abs(np.asarray(t.data).imag).max()) if np.iscomplexobj(t.data)
         else 0.0 for t in p["state_tensors"])
chk("PTM state carries no imaginary part", im, 0.0, tol=1e-12)

# The frame condition E[xi] = Tr[B rho] must hold in both
for nm, r in (("vec", v), ("ptm", p)):
    chk(f"{nm}: E[xi] == Tr[B rho]", r["E_xi"], r["tem_obs"])
# The observable-side and state-side routes are equal only in exact
# arithmetic; at finite chi they differ by build_M_dag_mpo's accumulated
# truncation (6.6e-3 at chi=16, falling to 3.8e-5 once |M| drops below the
# cap).  What must hold is that the two representations reproduce that gap
# *identically* -- PTM has to match the vec pipeline's truncation behaviour,
# not just its exact answer.
gap_v = v["tem_obs"] - v["tem_state"]
gap_p = p["tem_obs"] - p["tem_state"]
print(f"\n  observable-vs-state route gap (chi = {CHI}, truncation):")
print(f"    vec {gap_v:+.6e}   ptm {gap_p:+.6e}")
chk("both representations reproduce the same gap", gap_p, gap_v, tol=1e-6)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
sys.exit(1 if FAIL else 0)
