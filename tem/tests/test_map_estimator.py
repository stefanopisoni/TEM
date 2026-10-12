"""Invariants of the map and the estimator that no oracle can state for you.

Correctness against exact dense arithmetic lives in :mod:`tem.tests.test_dense`.
What is checked here is the other half: the properties the implementation must
have *for the same reason it exists* -- that carrying the mitigation map forward
is not an approximation, that the three routes to the scalar agree, that the
cutoff and not the bond is what limits accuracy at this size, that batching a
sampler over shots changes nothing, and that the Hermiticity guard is scale
aware rather than absolute.

Run:  python3 -m tem.tests.test_map_estimator
"""
import io

import numpy as np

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
# At n = 4 a phys-4 MPO reaches bond 16^2 = 256 across the middle cut, so
# PLAN leaves the mitigation map untruncated and the routes can be compared as
# physics.  PLAN_TRUNC saturates deliberately, to exercise the capped regime.
N, STEPS = 4, 2
PLAN = legacy_core(256, cutoff=0.0)
PLAN_TRUNC = legacy_core(24)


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


rng = np.random.default_rng(5)
ce = ch.appendix_o_generators(N, rng)
co = ch.appendix_o_generators(N, rng)
circ = ci.tfim_trotter(N, STEPS, 1.0, 0.5236, 0.5, ce, co)
obs = ob.global_z(N)
A = obs.as_mps(N, PTM)

print(f"n = {N}, {STEPS} Trotter steps -> depth {circ.depth}\n")

# --- carrying M^dagger forward is not an approximation ----------------------
print("map: MitigationMap carry-forward == rebuilding from layer 1")
mm = tmap.MitigationMap(circ, PLAN, PTM)
for d in range(1, circ.depth + 1):
    mm.extend_to(d)
chk("extend_to(L) one layer at a time == build_mpo",
    dense(mm.mpo), dense(tmap.build_mpo(circ, PLAN, PTM)))
mm2 = tmap.MitigationMap(circ, PLAN, PTM).extend_to(circ.depth // 2)
mm2.extend_to(circ.depth)
chk("extend in two jumps == one pass", dense(mm2.mpo), dense(mm.mpo))
chk("extend_to is idempotent at the same depth",
    dense(tmap.MitigationMap(circ, PLAN, PTM).extend_to(circ.depth)
          .extend_to(circ.depth).mpo), dense(mm.mpo))
half = tmap.MitigationMap(circ, PLAN, PTM).extend_to(circ.depth // 2)
buf = io.BytesIO()
np.savez(buf, **half.state())
buf.seek(0)
with np.load(buf, allow_pickle=False) as saved:
    back = tmap.MitigationMap(circ, PLAN, PTM).restore(
        {k: saved[k] for k in saved.files})
chk("a checkpoint restores the map it was taken from",
    dense(back.mpo), dense(half.mpo))
chk("... with its depth and bond history",
    [back.depth_built] + back.bond_history,
    [half.depth_built] + half.bond_history)
# Round-off, not bit for bit, in general: see MitigationMap.restore.
chk("restored, then extended == one uninterrupted pass",
    dense(back.extend_to(circ.depth).mpo), dense(mm.mpo), 1e-12)
chk("an unbuilt map round-trips as unbuilt",
    [tmap.MitigationMap(circ, PLAN, PTM)
     .restore(tmap.MitigationMap(circ, PLAN, PTM).state()).mpo is None],
    [True])
chk("bond history recorded", [len(mm.bond_history) > 0], [True])
chk("bond history is one entry per layer", [len(mm.bond_history)],
    [circ.depth])
chk("hit_cap is a bool", [isinstance(mm.hit_cap(), bool)], [True])
chk("map bond reaches the exact 16^2 at n = 4", [mm.max_bond], [256])
# hit_cap is bond >= cap, so here it fires even though nothing is lost: the
# map's exact bond *is* 256.  Conservative by design -- it warns that the cap
# is binding, not that error was necessarily incurred.
chk("hit_cap fires when the bond equals the cap", [mm.hit_cap()], [True])
chk("a cap above the exact bond clears it",
    [tmap.MitigationMap(circ, legacy_core(512, cutoff=0.0), PTM)
     .extend_to(circ.depth).hit_cap()], [False])
chk("chi = 24 saturates too",
    [tmap.MitigationMap(circ, PLAN_TRUNC, PTM).extend_to(circ.depth).hit_cap()],
    [True])

# --- the three routes agree --------------------------------------------------
print("\nmap: the three routes agree on the scalar (cutoff off, nothing capped)")
nz = tmap.evolve(circ, PLAN, PTM)
idl = tmap.evolve(circ, PLAN, PTM, noiseless=True)
mit = tmap.mitigate_state(nz, circ, PLAN, PTM)
B_d = tmap.apply_to_observable(A, circ, PLAN, PTM)
B_m = PLAN.observable.apply(tmap.build_mpo(circ, PLAN, PTM), A)
e_state = PTM.expect(A, mit, N).real
e_direct = PTM.expect(B_d, nz, N).real
e_mpo = PTM.expect(B_m, nz, N).real
e_ideal = PTM.expect(A, idl, N).real
chk("state-side == obs-side direct", [e_state], [e_direct], tol=1e-11)
chk("obs-side direct == obs-side MPO", [e_direct], [e_mpo], tol=1e-11)
chk("TEM recovers the ideal value", [e_state], [e_ideal], tol=1e-11)
chk("Tr[rho_noisy] == 1",
    [PTM.expect(PTM.identity_functional(N), nz, N).real], [1.0], tol=1e-11)
chk("unmitigated is biased away from ideal",
    [abs(PTM.expect(A, nz, N).real - e_ideal) > 1e-3], [True])

print("\nmap: cutoff, not bond, dominates the error at depth")
# With no bond cap active the cutoff is the ONLY approximation left, and it is
# not negligible: it costs ~5e-7 in Tr[rho] here, at depth 8 on 4 qubits.
seen = []
for cut in (1e-12, 1e-15, 0.0):
    pl = legacy_core(256, cutoff=cut)
    seen.append(abs(PTM.expect(PTM.identity_functional(N),
                               tmap.evolve(circ, pl, PTM), N).real - 1.0))
chk("smaller cutoff -> smaller Tr defect",
    [seen == sorted(seen, reverse=True)], [True])
chk("cutoff=1e-12 defect is >> round-off", [seen[0] > 1e-9], [True])
chk("cutoff=0 reaches round-off", [seen[2] < 1e-12], [True])

# --- POVM frames -------------------------------------------------------------
print("\npovm: frames are valid and their variance factors are the documented ones")
for f in (povm.paper_frame(), povm.SICFrame(),
          povm.PauliFrame((1 / 3, 1 / 3, 1 / 3))):
    f.validate()
    chk(f"{f.name} completeness + frame condition",
        [max(f.completeness_defect(), f.frame_defect())], [0.0], tol=1e-12)
chk("paper frame variance factor Z",
    [povm.paper_frame().variance_factors()["Z"]], [1 / 0.998], tol=1e-12)
chk("paper frame variance factor X",
    [povm.paper_frame().variance_factors()["X"]], [1000.0], tol=1e-9)
chk("sic variance factors are all 3",
    list(povm.SICFrame().variance_factors().values()), [3.0] * 3, tol=1e-12)
chk("symmetric_frame(p) sums to 1",
    [sum(povm.symmetric_frame(0.05).probs)], [1.0], tol=1e-15)
try:
    povm.PauliFrame((0.0, 0.5, 0.5))
except ValueError:
    print("  ok    p_a = 0 is rejected as non-IC                     exact")
else:
    print("  FAIL  p_a = 0 was accepted")
    FAIL += 1

# --- estimator: determinism, batching, diagnostics ---------------------------
print("\nestimator: sampling is a pure function of its seed")
frame = povm.paper_frame()
A_pi, R = est.build_sampler(nz, N, frame, PTM)
B_mpo = mm.observable(A)
k_tem = est.build_xi_kernel(B_mpo, N, frame, PTM)
ks_a = est.sample_outcomes(A_pi, R, N, 5000, np.random.default_rng(99))
ks_b = est.sample_outcomes(A_pi, R, N, 5000, np.random.default_rng(99))
chk("same seed -> same shots", ks_a, ks_b)
chk("outcomes in range",
    [int(ks_a.min()) >= 0 and int(ks_a.max()) < len(frame)], [True])
chk("shot array shape", list(ks_a.shape), [5000, N])

print("\nestimator: batching over shots changes nothing")
b_small = est.MemoryBudget(1024)
ks_batched = est.sample_outcomes(A_pi, R, N, 500, np.random.default_rng(7),
                                 budget=b_small)
chk("batched sampling has the right shape", list(ks_batched.shape), [500, N])
chk("batched eval_xi == unbatched",
    est.eval_xi(k_tem, ks_a[:500], budget=b_small),
    est.eval_xi(k_tem, ks_a[:500]))

print("\nestimator: exact_sd takes a frame argument, rebinding no globals")
m1, m2 = est.exact_moments(A_pi, k_tem, N)
chk("E[xi] == Tr[B rho]  (frame condition)",
    [m1.real], [PTM.expect(B_mpo, nz, N).real], tol=1e-9)
chk("exact_sd == sqrt(E[xi^2] - E[xi]^2)",
    [est.exact_sd(frame, B_mpo, nz, N, PTM)],
    [np.sqrt(max(m2.real - m1.real ** 2, 0.0))], tol=1e-9)
sds = [est.exact_sd(povm.symmetric_frame(p), B_mpo, nz, N, PTM)
       for p in (0.001, 0.05, 0.2)]
chk("three frames evaluated in a loop",
    [len(sds), all(s > 0 for s in sds)], [3, True])
chk("frame choice changes the sd", [len(set(np.round(sds, 12))) == 3], [True])

print("\nestimator: the tail diagnostic")
tc = est.tail_concentration(est.eval_xi(k_tem, ks_a))
chk("tail_concentration in [0, 1]", [0.0 <= tc <= 1.0], [True])
chk("a flat sample is not tail-concentrated",
    [est.tail_concentration(np.ones(10_000)) < 0.01], [True])
chk("one spike is tail-concentrated",
    [est.tail_concentration(np.concatenate([[1e6], np.ones(9999)])) > 0.9],
    [True])

print("\nestimator: the Hermiticity guard is scale aware")
chk("scale-relative roundoff is projected to real",
    est._real_estimator_values(np.array([1.0e9 + 1.0e-3j])), [1.0e9])
chk("a real array passes through untouched",
    est._real_estimator_values(np.array([1.0, -2.0])), [1.0, -2.0])
try:
    est._real_estimator_values(np.array([1.0 + 1.0e-4j]))
except ValueError:
    print("  ok    significant imaginary component is rejected     exact")
else:
    print("  FAIL  significant imaginary component was accepted")
    FAIL += 1

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
