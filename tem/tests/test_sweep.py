"""Phase-4 check: sweep, diagnostics and reference.

The strongest available oracle for a sweep is the *physics*, not another
implementation: at one Trotter step <Z^{otimes n}> = cos(2 h dt)^n exactly, and
the dense statevector arm is an independent, approximation-free reference for
the ideal curve at every step.  Both are checked here, alongside the
monolith-equivalence of the diagnostics that phase 3 did not cover.

Run:  python3 -m tem.tests.test_sweep
"""
import numpy as np

from tem import channels as ch
from tem import circuit as ci
from tem import diagnostics as diag
from tem import estimator as est
from tem import map as tmap
from tem import observable as ob
from tem import povm
from tem import reference as rf
from tem import sweep as sw
from tem.basis import PTM, VEC
from tem.compress import legacy_core

np.seterr(all="ignore")
FAIL = 0
# At n=4 a phys-4 MPO reaches bond 16^2 = 256 across the middle cut, so
# chi = 256 leaves the mitigation map untruncated and the three arms can be
# compared as physics.  At chi = 64 the map saturates and check_bond fires --
# correctly; that regime is exercised in the truncation block below.
N, STEPS, CHI = 4, 2, 256
H, J, DT = 1.0, 0.5236, 0.5


def chk(name, got, want, tol=0.0):
    global FAIL
    try:
        a, b = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        d = float(np.abs(a - b).max()) if a.size else 0.0
        ok = (d == 0.0) if tol == 0 else (d <= tol)
        detail = "exact" if d == 0.0 else f"max|d| = {d:.3e}"
    except (TypeError, ValueError):
        ok, detail = list(got) == list(want), "compared as lists"
    if not ok:
        FAIL += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<50} {detail}")


rng = np.random.default_rng(5)
ce, co = ch.appendix_o_generators(N, rng), ch.appendix_o_generators(N, rng)
circ = ci.tfim_trotter(N, STEPS, H, J, DT, ce, co)
obs = ob.global_z(N)
plan = legacy_core(CHI, cutoff=0.0)

print(f"n = {N}, {STEPS} Trotter steps, chi = {CHI}, cutoff 0\n")

# --- reference arm ----------------------------------------------------------
print("reference: the dense statevector arm is approximation-free")
snaps = rf.exact_statevector(circ, measure_at={0, 4, 8})
chk("<Z^n> at t=1 == cos(2 h dt)^n", [rf.exact_parity(snaps[4])],
    [np.cos(2 * H * DT) ** N], tol=1e-12)
chk("<Z^n> at t=0 == 1", [rf.exact_parity(snaps[0])], [1.0], tol=1e-14)
chk("statevector stays normalised",
    [float(np.abs(np.vdot(snaps[8], snaps[8])).real)], [1.0], tol=1e-12)

A = obs.as_mps(N, PTM)
for t, li in ((1, 4), (2, 8)):
    ideal_mps = tmap.evolve(circ[:li], plan, PTM, noiseless=True)
    chk(f"MPS ideal == dense statevector, t={t}",
        [PTM.expect(A, ideal_mps, N).real], [rf.exact_parity(snaps[li])],
        tol=1e-11)

print("\nreference: PEC samples a valid quasiprobability")
prng = np.random.default_rng(3)
signs, weights = [], []
for _ in range(200):
    s, labels = rf.sample_inverse_component(circ[0].channel, N, prng)
    signs.append(s)
    chk_labels = all(p in "IXYZ" for p in labels) and len(labels) == N
    weights.append(chk_labels)
chk("sampled Pauli labels are well formed", [all(weights)], [True])
chk("signs are +-1", sorted(set(signs)), sorted({-1.0, 1.0}))
traj = list(rf.pec_trajectory(circ, plan, np.random.default_rng(1), PTM,
                              measure_every=4, observable_mps=A))
chk("pec_trajectory yields one record per step", [len(traj)], [STEPS])
chk("PEC weight grows like gamma_PEC per layer",
    [abs(traj[-1][1]) > 1.0], [True])

# --- diagnostics ------------------------------------------------------------
print("\ndiagnostics: checks fire when they should, and only then")
chk("clean trace passes", [diag.check_trace(1.0).trustworthy], [True])
chk("drifted trace fails", [diag.check_trace(0.99).trustworthy], [False])
chk("bond below cap passes", [diag.check_bond(10, 400).trustworthy], [True])
chk("bond at cap fails", [diag.check_bond(400, 400).trustworthy], [False])
chk("cap >= exact bond is lossless, no warning",
    [diag.check_bond(256, 256, exact_bond=256).trustworthy], [True])
chk("max_bond_possible: MPS n=4 phys=4", [diag.max_bond_possible(4, 4)], [16])
chk("max_bond_possible: MPO n=4 phys=4",
    [diag.max_bond_possible(4, 4, operator=True)], [256])
chk("hit_cap recorded", [diag.check_bond(400, 400).hit_cap], [True])
chk("uncapped never fires", [diag.check_bond(999, None).trustworthy], [True])
chk("consistent frame condition passes",
    [diag.check_frame_condition(1.0, 1.0 + 1e-12).trustworthy], [True])
chk("inconsistent frame condition fails",
    [diag.check_frame_condition(1.0, 1.5).trustworthy], [False])
chk("unresolvable value fires", [diag.check_resolvable(1.0, 0.1).trustworthy],
    [False])
chk("merge collects every message",
    [len(diag.merge(diag.check_trace(0.9), diag.check_resolvable(1.0, 0.1))
         .messages)], [2])

noisy = tmap.evolve(circ, plan, PTM)
mm = tmap.MitigationMap(circ, plan, PTM).extend_to(circ.depth)
B = mm.observable(A)
# In PTM the MPS already holds c_P, so the readout is a pass-through; in the
# vec basis it is a per-site change of basis.  Checking the two against each
# other is what makes a convention error in that transform visible.
flat = lambda xs: np.concatenate([np.ravel(x) for x in xs])
chk("pauli_arrays: vec route == ptm route",
    flat(diag.pauli_arrays(VEC.observable(obs.pauli_strings(N), N), N, VEC)),
    flat(diag.pauli_arrays(PTM.observable(obs.pauli_strings(N), N), N, PTM)),
    tol=1e-12)

rep_ = diag.weight_report(B, noisy, A, N, povm.paper_frame(), PTM)
chk("weight report is Hermitian-clean", [rep_.im_fraction < 1e-10], [True])
chk("optimal frame is no worse than the paper frame",
    [rep_.shadow_opt <= rep_.shadow_paper * (1 + 1e-12)], [True])
chk("under-report >= 1", [rep_.under_report >= 1.0 - 1e-12], [True])
chk("k_visible within range", [0 <= rep_.k_visible <= N], [True])
chk("sd_paper == exact_sd", [rep_.sd_paper],
    [est.exact_sd(povm.paper_frame(), B, noisy, N, PTM)], tol=1e-12)

best_frame, best_sd = diag.best_symmetric_frame(B, noisy, N, rep=PTM)
chk("tuned frame is no worse than the paper frame",
    [best_sd <= est.exact_sd(povm.paper_frame(), B, noisy, N, PTM) * (1 + 1e-9)],
    [True])
chk("tuned frame probs sum to 1", [sum(best_frame.probs)], [1.0], tol=1e-12)

# --- the sweep --------------------------------------------------------------
print("\nsweep: runs, and its points agree with direct computation")
cfg = sw.SweepConfig(circuit=circ, observable=obs, plan=plan, rep=PTM,
                     frame=povm.paper_frame(), b3_runs=20, seed=7)
pts = sw.trotter_sweep(cfg, verbose=False)
chk("one point per step, plus t=0", [len(pts)], [STEPS + 1])
chk("t = 0 anchors at <A> on |0..0>", [pts[0].ideal], [1.0], tol=1e-14)
chk("t grid is contiguous", [p.t for p in pts], list(range(STEPS + 1)))

for p in pts[1:]:
    li = p.t * cfg.sublayers_per_step
    chk(f"sweep ideal == dense statevector, t={p.t}",
        [p.ideal], [rf.exact_parity(rf.exact_statevector(circ, {li})[li])],
        tol=1e-11)
chk("TEM recovers ideal at every step",
    [max(abs(p.tem - p.ideal) for p in pts[1:])], [0.0], tol=1e-9)
chk("unmitigated is biased at the last step",
    [abs(pts[-1].noisy - pts[-1].ideal) > 1e-4], [True])
chk("Tr[rho] stays 1", [max(abs(p.trace - 1.0) for p in pts[1:])], [0.0],
    tol=1e-9)
chk("every point trustworthy at this chi",
    [all(p.trustworthy for p in pts)], [True])

print("\nsweep: an under-resolved chi is flagged, not silently wrong")
tight = sw.SweepConfig(circuit=circ, observable=obs, plan=legacy_core(16, 0.0),
                       rep=PTM, frame=povm.paper_frame(), b3_runs=10, seed=7)
pts_t = sw.trotter_sweep(tight, verbose=False)
chk("the map saturates chi = 16", [pts_t[-1].bond_m >= 16], [True])
chk("and the point is marked untrustworthy", [pts_t[-1].trustworthy], [False])
chk("the warning names the cap",
    [any("cap" in m for m in pts_t[-1].checks.messages)], [True])
chk("its TEM value is visibly worse than at chi = 256",
    [abs(pts_t[-1].tem - pts_t[-1].ideal)
     > abs(pts[-1].tem - pts[-1].ideal)], [True])

print("\nsweep: both error protocols are recorded, and they disagree")
chk("exact overhead is finite and >= 1",
    [all(p.overhead_exact >= 1.0 for p in pts[1:])], [True])
chk("b3 overhead is finite and >= 1",
    [all(p.overhead_b3 >= 1.0 for p in pts[1:])], [True])
chk("b3 percentile band brackets its median",
    [all(p.overhead_b3_lo <= p.overhead_b3 <= p.overhead_b3_hi
         for p in pts[1:])], [True])
chk("b3 under-reports the exact overhead at the last step",
    [pts[-1].overhead_b3 <= pts[-1].overhead_exact * (1 + 1e-9)], [True])

print("\nsweep: persistence round-trips")
import tempfile, os
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "s.npz")
    sw.save(pts, path)
    back = sw.load(path)
    chk("saved columns reload", [back["ideal"].tolist()],
        [[p.ideal for p in pts]], tol=1e-15)
    chk("overhead_exact reloads", [back["overhead_exact"][1:].tolist()],
        [[p.overhead_exact for p in pts[1:]]], tol=1e-15)
    chk("trustworthy flag is carried", [back["trustworthy"].all()], [True])
    chk("weight columns present", ["w_under_report" in back], [True])
    chk("bond_m is nan at t=0", [np.isnan(back["bond_m"][0])], [True])

print("\nsweep: frame tuning is a config flag, not a code path")
cfg2 = sw.SweepConfig(circuit=circ, observable=obs, plan=plan, rep=PTM,
                      tune_frame=True, weight_readout=False,
                      b3_runs=10, seed=11)
pts2 = sw.trotter_sweep(cfg2, verbose=False)
chk("tuned sweep completes", [len(pts2)], [STEPS + 1])
chk("tuned sweep records its frame",
    [all(p.frame_p is not None for p in pts2[1:])], [True])
chk("tuning does not change the mean",
    [max(abs(a.tem - b.tem) for a, b in zip(pts[1:], pts2[1:]))], [0.0],
    tol=1e-12)

# --- the noiseless arm must not be truncated --------------------------------
print("\nsweep: the noiseless arm is exact, whatever chi the noisy arm uses")
# The ideal state is pure, so a dense statevector is exact and cheap.  Carrying
# it as a phys-4 density MPS instead reaches bond (2^(n/2))^2 and truncates
# against the same cap as the noisy arm -- silently corrupting the ground truth
# every other arm is judged against.  At chi = 8 that error is 1.6e-1.
from tem import reference as _rf                                    # noqa: E402
_snaps = _rf.exact_statevector(circ, measure_at={4 * t for t in (1, 2)})
_truth = {t: _rf.exact_parity(_snaps[4 * t]) for t in (1, 2)}
_err = {}
for _flag in (True, False):
    _pts = sw.trotter_sweep(sw.SweepConfig(
        circuit=circ, observable=obs, plan=legacy_core(8, cutoff=0.0), rep=PTM,
        frame=povm.paper_frame(), n_steps=2, b3_q=10, b3_m=100, b3_runs=3,
        weight_readout=False, exact_reference=_flag), verbose=False)
    _err[_flag] = max(abs(p.ideal - _truth[p.t]) for p in _pts if p.t > 0)
chk("exact_reference is exact at chi = 8", [_err[True]], [0.0], tol=1e-12)
chk("the density-MPS route is not", [_err[False] > 1e-3], [True])
chk("exact_expectation == exact_parity for Z^n",
    [_rf.exact_expectation(_snaps[4], obs.pauli_strings(N), N)],
    [_rf.exact_parity(_snaps[4])], tol=1e-12)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
