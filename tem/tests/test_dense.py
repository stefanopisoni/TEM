"""The package against exact dense arithmetic.

Every other module in this suite compares a tensor network with a tensor
network.  This one compares the tensor network with a density matrix: states
are propagated as ``2^n x 2^n`` matrices, noise is applied one generator at a
time by its definition, the mitigation map is assembled as a ``4^n x 4^n``
Pauli-basis matrix, and the shadow moments are obtained by enumerating all
``K^n`` POVM outcomes and summing.  See :mod:`tem.tests.dense`, which imports
nothing from ``tem`` so that no convention can leak across.

The two gaps this closes, neither of which any TN-vs-TN check can see:

  * the **noisy channel** -- forward evolution under sparse Pauli--Lindblad
    noise, checked against ``rho -> w rho + (1 - w) P rho P`` applied directly;
  * the **shadow estimator** -- ``exact_moments``, ``eval_xi`` and the sampler,
    checked against a brute-force sum over the whole outcome space.

Run:  python3 -m tem.tests.test_dense
"""
import itertools

import numpy as np

from tem import b3
from tem import channels as ch
from tem import circuit as ci
from tem import estimator as est
from tem import map as tmap
from tem import observable as ob
from tem import povm
from tem.basis import PTM
from tem.compress import legacy_core
from tem.tests import dense as D

np.seterr(all="ignore")
FAIL = 0

# n = 4 is the largest size at which a 4^n x 4^n superoperator is cheap, and
# with chi = 256 and cutoff 0 nothing in the package truncates at that size:
# the state bond reaches 16 and the map bond 256, both under the cap.  So any
# disagreement with the dense oracle is a convention error, not truncation.
N, STEPS, CHI = 4, 2, 256
PLAN = legacy_core(CHI, cutoff=0.0)
TOL = 1e-10


def chk(name, got, want, tol=TOL):
    global FAIL
    a, b = np.asarray(got, dtype=complex), np.asarray(want, dtype=complex)
    if a.shape != b.shape:
        ok, detail = False, f"shape {a.shape} vs {b.shape}"
    else:
        d = float(np.abs(a - b).max()) if a.size else 0.0
        ok, detail = d <= tol, f"max|d| = {d:.2e}"
    FAIL += (not ok)
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<52} {detail}")


def flag(name, cond, detail=""):
    global FAIL
    FAIL += (not cond)
    print(f"  {'ok  ' if cond else 'FAIL'}  {name:<52} {detail}")


def as_gens(channel):
    """A package SPLChannel as the oracle's plain (paulis, sites, rate) data."""
    return [(tuple(g.paulis), tuple(g.sites), g.rate) for g in channel]


def as_layers(circuit):
    """A package Circuit as the oracle's plain (ops, gens) data."""
    return [(L.ops, as_gens(L.channel)) for L in circuit]


def vec(mps):
    return np.asarray(mps.to_dense()).ravel()


def mat(mpo):
    return np.asarray(mpo.to_dense())


# --- the shared problem -----------------------------------------------------
rng = np.random.default_rng(5)
ce = ch.appendix_o_generators(N, rng)
co = ch.appendix_o_generators(N, rng)
circ = ci.tfim_trotter(N, STEPS, 1.0, 0.5236, 0.5, ce, co)
obs = ob.global_z(N)
terms = obs.pauli_strings(N)
A_pkg = obs.as_mps(N, PTM)
layers = as_layers(circ)
BASIS = D.pauli_basis(N)

print(f"n = {N}, {STEPS} Trotter steps -> depth {circ.depth}, "
      f"chi = {CHI} (nothing truncates)\n")

# --- states, observables, pairing -------------------------------------------
print("basis: the package's coefficient conventions are the ones documented")
chk("zero_state == Tr[sigma_a |0><0|^n] / 2^n",
    vec(PTM.zero_state(N)), D.coeffs(D.zero_density(N), N, BASIS))
chk("identity_functional == coeffs(I)",
    vec(PTM.identity_functional(N)), D.coeffs(np.eye(2 ** N), N, BASIS))
A_dense = D.observable_matrix(terms, N)
chk("observable MPS == coeffs(sum c_i P_i)",
    vec(A_pkg), D.coeffs(A_dense, N, BASIS))
chk("expect(A, rho_0) == Tr[A |0><0|]",
    [PTM.expect(A_pkg, PTM.zero_state(N), N)],
    [D.expect(A_dense, D.zero_density(N))])

# --- gates ------------------------------------------------------------------
print("\nbasis: gate superoperators against Tr[sigma_a U sigma_b U^dag] / 2^n")
U1 = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
U2 = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
chk("gate_1q", PTM.gate_1q(U1), D.unitary_superoperator(U1, 1))
chk("gate_2q", np.asarray(PTM.gate_2q(U2)).reshape(16, 16),
    D.unitary_superoperator(U2, 2))
for q in (0, 1, N - 1):
    chk(f"gate_1q_mpo q={q}", mat(PTM.gate_1q_mpo(U1, q, N)),
        D.unitary_superoperator(D.embed(U1, (q,), N), N, BASIS))
for q in (0, N - 2):
    chk(f"gate_2q_mpo q={q}", mat(PTM.gate_2q_mpo(U2, q, N)),
        D.unitary_superoperator(D.embed(U2, (q, q + 1), N), N, BASIS))

# --- the noise channel ------------------------------------------------------
print("\nchannels: SPL generators against rho -> w rho + (1 - w) P rho P")
probe = [ce.generators[0], ce.generators[3 * N - 1],
         ce.generators[3 * N], ce.generators[-1]]
for g in probe:
    one = [(tuple(g.paulis), tuple(g.sites), g.rate)]
    tag = f"{''.join(g.paulis)}@{g.sites}"
    chk(f"generator MPO {tag}", mat(ch.generator_mpo(g, N, PTM)),
        np.diag(D.channel_diagonal(one, N)))
    chk(f"inverse MPO  {tag}", mat(ch.generator_mpo(g, N, PTM, inverse=True)),
        np.diag(D.channel_diagonal(one, N, inverse=True)))

print("\nchannels: the diagonal rule is not assumed but verified")
small = [(("X",), (0,), 0.03), (("Z", "Y"), (1, 2), 0.07)]
chk("diagonal rule == brute-force superoperator (n=3)",
    D.channel_superoperator(small, 3), np.diag(D.channel_diagonal(small, 3)))
chk("forward @ inverse == identity (n=3)",
    D.channel_superoperator(small, 3)
    @ D.channel_superoperator(small, 3, inverse=True), np.eye(4 ** 3))

gens_e = as_gens(ce)
chk("gamma_PEC == exp(2 sum lambda)", [ce.gamma_pec()], [D.gamma_pec(gens_e)])
for s in ("Z" * N, "X" + "I" * (N - 1), "XY" + "I" * (N - 2)):
    want = float(np.prod([1.0 if not D.anticommutes(s, p, si) else 2 * D.spl_w(r) - 1
                          for p, si, r in gens_e]))
    chk(f"channel eigenvalue on {s}", [ce.eigenvalue(s)], [want])

# --- forward evolution: THE NOISY CHANNEL -----------------------------------
print("\nmap: forward evolution against a propagated density matrix")
for noiseless in (True, False):
    tag = "noiseless" if noiseless else "NOISY"
    pkg = tmap.evolve(circ, PLAN, PTM, noiseless=noiseless)
    ref = D.evolve(layers, N, noiseless=noiseless)
    chk(f"evolve ({tag})", vec(pkg), D.coeffs(ref, N, BASIS))

noisy_pkg = tmap.evolve(circ, PLAN, PTM, noiseless=False)
noisy_dense = D.evolve(layers, N, noiseless=False)
ideal_dense = D.evolve(layers, N, noiseless=True)
chk("Tr[rho_noisy] == 1",
    [PTM.expect(PTM.identity_functional(N), noisy_pkg, N)],
    [np.trace(noisy_dense)])
flag("noise actually biases the observable",
     abs(D.expect(A_dense, noisy_dense).real
         - D.expect(A_dense, ideal_dense).real) > 1e-3,
     f"gap = {abs(D.expect(A_dense, noisy_dense).real - D.expect(A_dense, ideal_dense).real):.3e}")

# --- the mitigation map -----------------------------------------------------
print("\nmap: M and M^dagger against the dense Pauli-basis recursion")
M_dense = D.mitigation_map(layers, N, BASIS)
chk("build_mpo == M^T (the HS adjoint)",
    mat(tmap.build_mpo(circ, PLAN, PTM)), M_dense.T)
chk("mitigate_state == M c_noisy",
    vec(tmap.mitigate_state(noisy_pkg, circ, PLAN, PTM)),
    M_dense @ D.coeffs(noisy_dense, N, BASIS))
B_pkg = tmap.apply_to_observable(A_pkg, circ, PLAN, PTM)
B_coeffs = M_dense.T @ D.coeffs(A_dense, N, BASIS)
chk("apply_to_observable == M^T c_A", vec(B_pkg), B_coeffs)

B_dense = D.from_coeffs(B_coeffs, N, BASIS)
chk("TEM recovers the ideal value",
    [PTM.expect(B_pkg, noisy_pkg, N)], [D.expect(A_dense, ideal_dense)])
chk("Tr[B rho_noisy] == Tr[A rho_ideal] densely too",
    [D.expect(B_dense, noisy_dense)], [D.expect(A_dense, ideal_dense)])
chk("B is Hermitian", [np.abs(B_dense - B_dense.conj().T).max()], [0.0], 1e-9)

# --- POVM frames ------------------------------------------------------------
print("\npovm: frames against their defining projectors")
eff_p, dua_p = D.pauli_frame(povm.PAPER_FRAME)
chk("paper frame effects", povm.paper_frame().effects, eff_p)
chk("paper frame duals", povm.paper_frame().duals, dua_p)
eff_s, dua_s = D.sic_frame()
chk("SIC effects", povm.SICFrame().effects, eff_s)
chk("SIC duals", povm.SICFrame().duals, dua_s)

# --- the shadow estimator: THE OTHER HOLE -----------------------------------
print("\nestimator: moments against a brute-force sum over all K^n outcomes")
FRAME_PROBS = (0.1, 0.1, 0.8)
frame = povm.PauliFrame(FRAME_PROBS)
eff, dua = D.pauli_frame(FRAME_PROBS)
A_pi, R = est.build_sampler(noisy_pkg, N, frame, PTM)
k_tem = est.build_xi_kernel(B_pkg, N, frame, PTM)
m1, m2 = est.exact_moments(A_pi, k_tem, N)
r1, r2 = D.shadow_moments(noisy_dense, B_dense, eff, dua, N)
print(f"        (enumerated {len(frame) ** N} outcomes)")
chk("exact_moments E[xi]", [m1], [r1])
chk("exact_moments E[xi^2]", [m2], [r2], 1e-8)
chk("E[xi] == Tr[B rho] (frame condition)",
    [m1], [D.expect(B_dense, noisy_dense)])
sd_pkg = est.exact_sd(frame, B_pkg, noisy_pkg, N, PTM)
chk("exact_sd == sqrt(E[xi^2] - E[xi]^2)",
    [sd_pkg], [np.sqrt(max(r2 - r1 ** 2, 0.0))], 1e-8)

print("\nestimator: per-shot xi against Tr[B D_k] on the same outcomes")
ks = est.sample_outcomes(A_pi, R, N, 20_000, np.random.default_rng(99))
xi_pkg = est.eval_xi(k_tem, ks)
_p_all, xi_all = D.outcome_weights(noisy_dense, B_dense, eff, dua, N)
xi_ref = xi_all[D.flat_outcome_index(ks, len(frame))]
chk("eval_xi == dense Tr[B D_k], shot for shot", xi_pkg, xi_ref, 1e-9)

print("\nestimator: the sampler draws from Tr[rho Pi_k]")
S = 200_000
ks_big = est.sample_outcomes(A_pi, R, N, S, np.random.default_rng(2024))
flat = D.flat_outcome_index(ks_big, len(frame))
emp = np.bincount(flat, minlength=len(_p_all)) / S
tv = 0.5 * np.abs(emp - _p_all).sum()
# A correct sampler still has a TV floor: each count is binomial, so
# E|emp_k - p_k| -> sqrt(2 p_k (1 - p_k) / (pi S)).  Compare against that
# floor rather than against a magic number, which would either pass a broken
# sampler or fail a correct one as soon as S or the frame changed.
tv_floor = 0.5 * np.sqrt(2.0 * _p_all * (1.0 - _p_all) / (np.pi * S)).sum()
flag("total-variation distance at the multinomial floor",
     tv < 1.5 * tv_floor, f"TV = {tv:.4f} vs floor {tv_floor:.4f}, S = {S:,}")
xi_big = est.eval_xi(k_tem, ks_big)
sigma = np.sqrt(max(r2 - r1 ** 2, 0.0) / S)
z = abs(xi_big.mean() - r1) / max(sigma, 1e-300)
flag("sample mean of xi within 4 sigma of E[xi]", z < 4.0, f"z = {z:.2f}")

# --- Eq. (B.3) conditioning -------------------------------------------------
print("\nb3: conditional moments against the restricted enumeration")
for cfg in ((2, 2, 2, 2), (0, 2, 2, 2), (0, 1, 2, 2)):
    c1, c2, p_cfg = b3.conditional_moments(A_pi, k_tem, cfg)
    d1, d2, dp = D.conditional_moments(noisy_dense, B_dense, eff, dua, cfg, N)
    tag = "".join("xyz"[a] for a in cfg)
    chk(f"P(cfg={tag})", [p_cfg], [dp])
    chk(f"E[xi|cfg={tag}]", [c1], [d1], 1e-9)
    chk(f"E[xi^2|cfg={tag}]", [c2], [d2], 1e-8)

tot_p = tot1 = tot2 = 0.0
for cfg in itertools.product(range(3), repeat=N):
    c1, c2, p_cfg = b3.conditional_moments(A_pi, k_tem, cfg)
    tot_p += p_cfg
    tot1 += p_cfg * c1
    tot2 += p_cfg * c2
chk("sum_cfg P(cfg) == 1", [tot_p], [1.0])
chk("sum_cfg P(cfg) E[xi|cfg] == E[xi]", [tot1], [r1])
chk("sum_cfg P(cfg) E[xi^2|cfg] == E[xi^2]", [tot2], [r2], 1e-8)

# --- the paper's two Q x M readings ----------------------------------------
print("\nb3: both grouped protocols estimate the same quantity")
QQ, MM = 60, 400
for protocol in b3.PROTOCOLS:
    g = b3.grouped_measurement(noisy_pkg, A_pkg, B_pkg, N, frame, QQ, MM,
                               np.random.default_rng(4242), PTM,
                               protocol=protocol)
    z = abs(g.tem_mean - r1) / max(g.tem_error, 1e-300)
    flag(f"{protocol}: mean within 4 of its own error bar", z < 4.0,
         f"mean {g.tem_mean:+.5f} vs exact {r1:+.5f}, z = {z:.2f}")
    flag(f"{protocol}: raw arm likewise",
         abs(g.raw_mean - D.expect(A_dense, noisy_dense).real)
         / max(g.raw_error, 1e-300) < 4.0)

# The structural difference: at equal Q, fixed-basis sees Q basis strings while
# per-shot sees Q*M of them, so it reaches x/y weights the other never does.
g_fix = b3.grouped_measurement(noisy_pkg, A_pkg, B_pkg, N, frame, QQ, MM,
                               np.random.default_rng(1), PTM,
                               protocol="fixed-basis")
g_per = b3.grouped_measurement(noisy_pkg, A_pkg, B_pkg, N, frame, QQ, MM,
                               np.random.default_rng(1), PTM,
                               protocol="per-shot")
flag("per-shot reaches a higher x/y weight than fixed-basis",
     g_per.k_visible > g_fix.k_visible,
     f"k_visible: per-shot {g_per.k_visible}, fixed-basis {g_fix.k_visible}")
flag("fixed-basis draws exactly Q basis strings",
     int(np.sum(g_fix.xy_hist)) == QQ, f"{int(np.sum(g_fix.xy_hist))}")
flag("per-shot draws Q*M basis strings",
     int(np.sum(g_per.xy_hist)) == QQ * MM, f"{int(np.sum(g_per.xy_hist))}")

print("\nb3: the unmitigated arm is binomial, not a shadow")
# For iid data Eq. (B.3) double-counts: within and between each contribute
# var/(QM), so it is sqrt(2) times the flat iid error.  That factor is the
# whole difference between this arm and a naive sqrt(Var/S).
parity, Qz, Mz = 0.5, 400, 20_000
_m, e_b3 = b3.z_basis_error(parity, Qz, Mz, np.random.default_rng(7))
e_iid = np.sqrt((1.0 - parity ** 2) / (Qz * Mz))
chk("z_basis_error == sqrt(2) x iid", [e_b3 / e_iid], [np.sqrt(2.0)], 0.05)
flag("z-basis error is far below the IC shadow's raw error",
     e_b3 < float(np.sqrt(max(r2 - r1 ** 2, 0.0) / (Qz * Mz))),
     f"{e_b3:.3e} vs IC {np.sqrt(max(r2 - r1**2, 0.0) / (Qz*Mz)):.3e}")

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
