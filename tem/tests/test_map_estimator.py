"""Phase-3 extraction check: map, POVM and estimator reproduce the monolith.

Same acceptance criterion as phase 2 -- the root script is the oracle, and
every route must agree with it element for element.  The compression plan is
``legacy_core``, which is exactly the script's scheme (post-hoc, one chi,
exact SVD, cutoff 1e-12); quimb's implicit default was verified to equal
``method="svd"`` bit for bit, so the two paths are directly comparable.

Run:  python3 -m tem.tests.test_map_estimator
"""
import numpy as np

from tem.tests._root import core as _core_factory

core = _core_factory()

from tem import channels as ch
from tem import circuit as ci
from tem import estimator as est
from tem import map as tmap
from tem import observable as ob
from tem import povm
from tem.basis import PTM
from tem.compress import legacy_core

np.seterr(all="ignore")
FAIL = 0
# Two regimes.  CHI/PLAN is the script's own scheme, deliberately truncating,
# used for every monolith comparison -- agreeing there means both sides
# truncate identically, which is the stronger claim.  PLAN_EXACT switches the
# cutoff off so the three routes can be compared as physics rather than as
# truncation; at n=4 the state bond is 16 and the map bond 256, so nothing is
# capped and the only remaining error is round-off.
N, STEPS, CHI = 4, 2, 24
PLAN = legacy_core(CHI)
PLAN_EXACT = legacy_core(256, cutoff=0.0)


def chk(name, got, want, tol=0.0):
    global FAIL
    try:
        a, b = np.asarray(got), np.asarray(want)
        if a.shape != b.shape:
            ok, detail = False, f"shape {a.shape} vs {b.shape}"
        else:
            d = float(np.abs(a - b).max()) if a.size else 0.0
            ok = (d == 0.0) if tol == 0 else (d <= tol)
            detail = "exact" if d == 0.0 else f"max|d| = {d:.3e}"
    except (TypeError, ValueError):
        ok = list(got) == list(want)
        detail = "exact" if ok else "differs"
    if not ok:
        FAIL += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<50} {detail}")


def dense(o):
    return np.asarray(o.to_dense())


# --- a shared circuit, built once, expressed both ways ----------------------
rng = np.random.default_rng(5)
ce = ch.appendix_o_generators(N, rng)
co = ch.appendix_o_generators(N, rng)
circ = ci.tfim_trotter(N, STEPS, 1.0, 0.5236, 0.5, ce, co)
ref_layers = core.make_tfim_trotter_layers(
    N, STEPS, 1.0, 0.5236, 0.5, ce.to_dicts(), co.to_dicts())
obs = ob.global_z(N)
terms = obs.pauli_strings(N)
A_pkg = obs.as_mps(N, PTM)
A_ref = core.vec_observable_mps(terms, N)

print(f"n = {N}, {STEPS} Trotter steps -> depth {circ.depth}, chi = {CHI}\n")

# --- forward evolution ------------------------------------------------------
print("map: forward evolution")
for noiseless in (True, False):
    tag = "ideal" if noiseless else "noisy"
    pkg = tmap.evolve(circ, PLAN, PTM, noiseless=noiseless)
    ref = core.run_pipeline(ref_layers, N, CHI, noiseless=noiseless)
    chk(f"evolve ({tag})", dense(pkg), dense(ref))

noisy_pkg = tmap.evolve(circ, PLAN, PTM, noiseless=False)
noisy_ref = core.run_pipeline(ref_layers, N, CHI, noiseless=False)
ideal_pkg = tmap.evolve(circ, PLAN, PTM, noiseless=True)

# --- the three mitigation routes -------------------------------------------
print("\nmap: mitigation routes vs the monolith")
chk("mitigate_state",
    dense(tmap.mitigate_state(noisy_pkg, circ, PLAN, PTM)),
    dense(core.mitigate_state(noisy_ref, ref_layers, N, CHI)))
chk("apply_to_observable (direct)",
    dense(tmap.apply_to_observable(A_pkg, circ, PLAN, PTM)),
    dense(core.apply_M_dagger(A_ref, ref_layers, N, CHI)))
chk("build_mpo (standalone M^dag)",
    dense(tmap.build_mpo(circ, PLAN, PTM)),
    dense(core.build_M_dag_mpo(ref_layers, N, CHI)))

# --- carry-forward is not an approximation ----------------------------------
print("\nmap: MitigationMap carry-forward == rebuilding from layer 1")
mm = tmap.MitigationMap(circ, PLAN, PTM)
for d in range(1, circ.depth + 1):
    mm.extend_to(d)
chk("extend_to(L) == build_mpo(L)", dense(mm.mpo), dense(tmap.build_mpo(circ, PLAN, PTM)))
half = circ.depth // 2
mm2 = tmap.MitigationMap(circ, PLAN, PTM).extend_to(half)
mm2.extend_to(circ.depth)
chk("extend in two jumps == one pass", dense(mm2.mpo), dense(mm.mpo))
chk("bond history recorded", [len(mm.bond_history) > 0], [True])
chk("hit_cap is a bool", [isinstance(mm.hit_cap(), bool)], [True])

# --- the routes agree with each other ---------------------------------------
print("\nmap: the three routes agree on the scalar (cutoff off, nothing capped)")
nz = tmap.evolve(circ, PLAN_EXACT, PTM)
idl = tmap.evolve(circ, PLAN_EXACT, PTM, noiseless=True)
mit = tmap.mitigate_state(nz, circ, PLAN_EXACT, PTM)
B_d = tmap.apply_to_observable(A_pkg, circ, PLAN_EXACT, PTM)
B_m = PLAN_EXACT.observable.apply(tmap.build_mpo(circ, PLAN_EXACT, PTM), A_pkg)
e_state = PTM.expect(A_pkg, mit, N).real
e_direct = PTM.expect(B_d, nz, N).real
e_mpo = PTM.expect(B_m, nz, N).real
e_ideal = PTM.expect(A_pkg, idl, N).real
chk("state-side == obs-side direct", [e_state], [e_direct], tol=1e-11)
chk("obs-side direct == obs-side MPO", [e_direct], [e_mpo], tol=1e-11)
chk("TEM recovers the ideal value", [e_state], [e_ideal], tol=1e-11)
chk("Tr[rho_noisy] == 1",
    [PTM.expect(PTM.identity_functional(N), nz, N).real], [1.0], tol=1e-11)
chk("unmitigated is biased away from ideal",
    [abs(PTM.expect(A_pkg, nz, N).real - e_ideal) > 1e-3], [True])

print("\nmap: cutoff, not bond, dominates the error at depth")
# The root script defaults to cutoff=1e-12; reproduce_fig3_full.py uses 0.0.
# With no bond cap active this is the ONLY approximation left, and it is not
# negligible: it costs ~5e-7 in Tr[rho] here, at depth 8 on 4 qubits.
seen = []
for cut in (1e-12, 1e-15, 0.0):
    pl = legacy_core(256, cutoff=cut)
    seen.append(abs(PTM.expect(PTM.identity_functional(N),
                               tmap.evolve(circ, pl, PTM), N).real - 1.0))
chk("smaller cutoff -> smaller Tr defect", [seen == sorted(seen, reverse=True)],
    [True])
chk("cutoff=1e-12 defect is >> round-off", [seen[0] > 1e-9], [True])
chk("cutoff=0 reaches round-off", [seen[2] < 1e-12], [True])

# --- POVM frames ------------------------------------------------------------
print("\npovm: frames match build_povm_frame")
for kind, probs in (("sic", None), ("pauli", (1 / 3, 1 / 3, 1 / 3)),
                    ("pauli", povm.PAPER_FRAME)):
    f = povm.build_frame(kind, probs if probs else povm.PAPER_FRAME)
    eff, dua = core.build_povm_frame(kind, probs if probs else povm.PAPER_FRAME)
    tag = kind if kind == "sic" else f"pauli {probs}"
    chk(f"effects {tag}", f.effects, eff)
    chk(f"duals   {tag}", f.duals, dua)
    f.validate()
chk("paper frame variance factor Z", [povm.paper_frame().variance_factors()["Z"]],
    [1 / 0.998], tol=1e-12)
chk("paper frame variance factor X", [povm.paper_frame().variance_factors()["X"]],
    [1000.0], tol=1e-9)
chk("sic variance factors are all 3",
    list(povm.SICFrame().variance_factors().values()), [3.0] * 3, tol=1e-12)
chk("symmetric_frame(p) sums to 1", [sum(povm.symmetric_frame(0.05).probs)], [1.0],
    tol=1e-15)

# --- estimator kernels ------------------------------------------------------
print("\nestimator: kernels match the monolith")
frame = povm.paper_frame()
core.PI, core.DUAL = core.build_povm_frame("pauli", povm.PAPER_FRAME)
core.N_OUTCOMES = len(core.PI)

api_p, R_p = est.build_sampler(noisy_pkg, N, frame, PTM)
api_r, R_r = core.build_povm_sampler(noisy_ref, N)
flat = lambda xs: np.concatenate([np.ravel(x) for x in xs])
chk("build_sampler A_pi", flat(api_p), flat(api_r))
chk("build_sampler R", flat(R_p[:-1]), flat(R_r[:-1]))
B_mpo = mm.observable(A_pkg)          # truncating plan, matches core
k_p = est.build_xi_kernel(B_mpo, N, frame, PTM)
k_r = core.build_xi_kernel(B_mpo, N)
chk("build_xi_kernel", flat(k_p), flat(k_r))

print("\nestimator: sampling and evaluation")
ks_p = est.sample_outcomes(api_p, R_p, N, 5000, np.random.default_rng(99))
ks_r = core.sample_outcomes_tn(api_r, R_r, N, 5000, np.random.default_rng(99))
chk("sample_outcomes (same seed)", ks_p, ks_r)
chk("eval_xi", est.eval_xi(k_p, ks_p), core.eval_xi(k_r, ks_r))
chk("outcomes in range", [int(ks_p.min()) >= 0 and int(ks_p.max()) < len(frame)],
    [True])

print("\nestimator: exact moments replace sampling the variance")
m1_p, m2_p = est.exact_moments(api_p, k_p, N)
m1_r, m2_r = core.exact_xi_moments(api_r, k_r, N)
chk("exact_moments E[xi]", [m1_p.real], [m1_r.real])
chk("exact_moments E[xi^2]", [m2_p.real], [m2_r.real])
chk("E[xi] == Tr[B rho]  (frame condition)", [m1_p.real],
    [PTM.expect(B_mpo, noisy_pkg, N).real], tol=1e-9)
sd_p = est.exact_sd(frame, B_mpo, noisy_pkg, N, PTM)
sd_r = core.exact_sd(povm.PAPER_FRAME, B_mpo, noisy_ref, N)
chk("exact_sd", [sd_p], [sd_r], tol=1e-9)
chk("exact_sd > 0", [sd_p > 0], [True])

print("\nestimator: exact_sd takes a frame argument, rebinding no globals")
sds = [est.exact_sd(povm.symmetric_frame(p), B_mpo, noisy_pkg, N, PTM)
       for p in (0.001, 0.05, 0.2)]
chk("three frames evaluated in a loop", [len(sds), all(s > 0 for s in sds)],
    [3, True])
chk("frame choice changes the sd", [len(set(np.round(sds, 12))) == 3], [True])

print("\nestimator: memory budget and tail diagnostic")
b_small = est.MemoryBudget(1024)
ks_b = est.sample_outcomes(api_p, R_p, N, 500, np.random.default_rng(7),
                           budget=b_small)
chk("batched sampling has the right shape", list(ks_b.shape), [500, N])
chk("batched eval_xi matches unbatched",
    est.eval_xi(k_p, ks_p[:500], budget=b_small), est.eval_xi(k_p, ks_p[:500]))
tc = est.tail_concentration(est.eval_xi(k_p, ks_p))
chk("tail_concentration in [0, 1]", [0.0 <= tc <= 1.0], [True])

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
