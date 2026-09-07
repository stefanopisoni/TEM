"""Phase-2 extraction check: the package reproduces the monolith exactly.

Every primitive moved out of ``test_tem_mpo_SPL_TN.py`` is rebuilt here from
``tem.basis`` / ``tem.channels`` / ``tem.circuit`` / ``tem.observable`` and
compared, element for element, against the function it was extracted from.
The root script is the oracle: it is what produced every cached result in the
repository, so "the package agrees with it" is the only acceptance criterion
that matters.

Run:  python3 -m tem.tests.test_extraction
"""
import numpy as np

from tem.tests._root import core as _core_factory

core = _core_factory()

from tem import channels as ch
from tem import circuit as ci
from tem import observable as ob
from tem.basis import PTM, VEC

np.seterr(all="ignore")
FAIL = 0
N = 5


def chk(name, got, want, tol=0.0):
    """Compare two results; tol=0 demands bit-for-bit equality.

    Falls back to plain Python equality for anything numpy cannot make a
    rectangular numeric array of (tuples of differing length, strings).
    """
    global FAIL
    try:
        a, b = np.asarray(got), np.asarray(want)
        if a.dtype.kind in "OU" or b.dtype.kind in "OU":
            raise TypeError
        if a.dtype == bool or b.dtype == bool:
            a, b = a.astype(float), b.astype(float)
        if a.shape != b.shape:
            ok, detail = False, f"shape {a.shape} vs {b.shape}"
        else:
            d = float(np.abs(a - b).max()) if a.size else 0.0
            ok = (d == 0.0) if tol == 0 else (d <= tol)
            detail = "exact" if d == 0.0 else f"max|d| = {d:.3e}"
    except (TypeError, ValueError):
        ok = list(got) == list(want)
        detail = "exact" if ok else f"{list(got)} != {list(want)}"
    if not ok:
        FAIL += 1
    print(f"  {'ok  ' if ok else 'FAIL'}  {name:<52} {detail}")


def dense(obj):
    return np.asarray(obj.to_dense())


# --- the core script is pinned to PTM, so that is the oracle side -----------
print(f"core REPRESENTATION = {core.REPRESENTATION!r}, n = {N}\n")
assert core.REPRESENTATION == "ptm", "oracle expected to be the PTM path"

# --- noise model -----------------------------------------------------------
print("channels: generator sets draw identically")
pkg = ch.appendix_o_generators(N, np.random.default_rng(7))
ref = core.make_spl_generators_appendixO(N, np.random.default_rng(7))
chk("appendix-O rates", [g.rate for g in pkg], [d["lambda"] for d in ref])
chk("appendix-O count", [len(pkg)], [3 * N + 9 * (N - 1)])
chk("appendix-O w", [g.w for g in pkg], [d["w"] for d in ref])
chk("appendix-O eig", [g.eig for g in pkg], [d["eig"] for d in ref])

pkg_l = ch.legacy_generators(N, np.random.default_rng(3))
ref_l = core.make_spl_generators(N, np.random.default_rng(3))
chk("legacy rates", [g.rate for g in pkg_l], [d["lambda"] for d in ref_l])

chk("gamma_pec", [pkg.gamma_pec()], [core.gamma_pec(ref)])
for s in ("Z" * N, "X" + "I" * (N - 1), "XY" + "I" * (N - 2)):
    sites = tuple(i for i, c in enumerate(s) if c != "I")
    paulis = "".join(s[i] for i in sites)
    chk(f"eigenvalue on {s}", [pkg.eigenvalue(s)],
        [core.spl_eigenvalue(paulis, sites, ref, N)])

# --- generator MPOs, both bases --------------------------------------------
print("\nchannels: generator MPOs match the monolith element for element")
probe = [pkg.generators[0],                       # weight-1, site 0
         pkg.generators[3 * N - 1],               # weight-1, last site
         pkg.generators[3 * N],                   # weight-2, edge (0,1)
         pkg.generators[-1]]                      # weight-2, last edge
for g in probe:
    tag = f"{''.join(g.paulis)}@{g.sites}"
    chk(f"forward MPO {tag}",
        dense(ch.generator_mpo(g, N, PTM)),
        dense(core.build_generator_mpo(g.to_dict(), N)))
    chk(f"inverse MPO {tag}",
        dense(ch.generator_mpo(g, N, PTM, inverse=True)),
        dense(core.build_inverse_generator_mpo(g.to_dict(), N)))
    chk(f"MPO bond <= 2 {tag}",
        [ch.generator_mpo(g, N, PTM).max_bond() <= 2], [True])

print("\nchannels: the vec builder describes the same channel")
# The two bases are related by the site-local similarity S (.) S^-1, so the
# vec-basis MPO transformed into PTM must equal the PTM-basis MPO exactly.
from tem.basis import from_vec_super                                # noqa: E402
for g in probe:
    tag = f"{''.join(g.paulis)}@{g.sites}"
    chk(f"S . vec . S^-1 == ptm  {tag}",
        from_vec_super(dense(ch.generator_mpo(g, N, VEC)), n_sites=N),
        np.real(dense(ch.generator_mpo(g, N, PTM))), tol=1e-12)

# --- representation primitives ---------------------------------------------
print("\nbasis: Representation reproduces every REPRESENTATION-dependent primitive")
chk("zero_state", dense(PTM.zero_state(N)), dense(core.vec_zero_state_mps(N)))
chk("identity_functional", dense(PTM.identity_functional(N)),
    dense(core.vec_identity_mps(N)))

rng = np.random.default_rng(11)
U1 = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
U2 = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
chk("gate_1q", PTM.gate_1q(U1), core.gate_super_1q(U1))
chk("gate_2q", PTM.gate_2q(U2), core.gate_super_2q(U2))
chk("identity_mpo", dense(PTM.identity_mpo(N)), dense(core.identity_mpo_phys4(N)))
for q in (0, 2, N - 1):
    chk(f"gate_1q_mpo q={q}", dense(PTM.gate_1q_mpo(U1, q, N)),
        dense(core.single_qubit_super_mpo(U1, q, N)))
for q in (0, 2, N - 2):
    chk(f"gate_2q_mpo q={q}", dense(PTM.gate_2q_mpo(U2, q, N)),
        dense(core.two_qubit_super_mpo(U2, q, N)))

obs = ob.global_z(N)
terms = obs.pauli_strings(N)
chk("observable mps", dense(PTM.observable(terms, N)),
    dense(core.vec_observable_mps(terms, N)))
chk("observable support", obs.support, core.obs_support(obs.terms))
chk("observable pauli_strings", [t[1] for t in terms],
    [t[1] for t in core.obs_to_pauli_strings(obs.terms, N)])

rho, B = PTM.zero_state(N), PTM.observable(terms, N)
chk("expect", [PTM.expect(B, rho, N)], [core.expect_B_rho_tn(B, rho, N)])

# --- circuits --------------------------------------------------------------
print("\ncircuit: builders reproduce the monolith's layer lists")
ce = ch.appendix_o_generators(N, np.random.default_rng(1))
co = ch.appendix_o_generators(N, np.random.default_rng(2))
circ = ci.tfim_trotter(N, 3, 1.0, 0.5236, 0.5, ce, co)
ref_layers = core.make_tfim_trotter_layers(
    N, 3, 1.0, 0.5236, 0.5, ce.to_dicts(), co.to_dicts())
chk("tfim depth", [circ.depth], [len(ref_layers)])
chk("tfim layer names", [L.name for L in circ],
    [d["name"] for d in ref_layers])
bad = 0
for L, d in zip(circ, ref_layers):
    if len(L.ops) != len(d["ops"]):
        bad += 1
        continue
    for a, b in zip(L.ops, d["ops"]):
        if a[0] != b[0] or a[1:-1] != b[1:-1] or not np.array_equal(a[-1], b[-1]):
            bad += 1
chk("tfim ops identical", [bad], [0])

circ_r = ci.ry_cz(N, 2, ce, seed=42)
ref_r = core.make_ry_cz_layers(N, 2, ce.to_dicts(), seed=42)
bad = sum(0 if np.array_equal(a[-1], b[-1]) else 1
          for L, d in zip(circ_r, ref_r) for a, b in zip(L.ops, d["ops"]))
chk("ry_cz ops identical", [bad], [0])
chk("slicing preserves the circuit type", [isinstance(circ[:2], ci.Circuit)], [True])
chk("slice depth", [circ[:2].depth], [2])

# --- rate-table parser -----------------------------------------------------
print("\nchannels: Appendix-O rate-table parser")
tab = "X1 0.001\nZ3X4 0.0002635981122\nZ6Y7 0.0009080912917\nX10 0.0\n"
parsed = ch.parse_rate_table(tab)
chk("row count", [len(parsed)], [4])
chk("1-based indexing -> 0-based sites",
    [g.sites for g in parsed], [(0,), (2, 3), (5, 6), (9,)])
chk("paulis", [g.paulis for g in parsed],
    [("X",), ("Z", "X"), ("Z", "Y"), ("X",)])
chk("rates", [g.rate for g in parsed],
    [0.001, 0.0002635981122, 0.0009080912917, 0.0])
chk("zero rate is a no-op generator", [parsed.generators[3].eig], [1.0])

# --- the two bases agree on physics ----------------------------------------
print("\nbasis: ptm and vec agree on a basis-independent scalar")
tr_ptm = PTM.expect(PTM.identity_functional(N), PTM.zero_state(N), N)
tr_vec = VEC.expect(VEC.identity_functional(N), VEC.zero_state(N), N)
chk("Tr[rho_0] == 1 (ptm)", [tr_ptm.real], [1.0], tol=1e-12)
chk("Tr[rho_0] == 1 (vec)", [tr_vec.real], [1.0], tol=1e-12)
e_ptm = PTM.expect(PTM.observable(terms, N), PTM.zero_state(N), N)
e_vec = VEC.expect(VEC.observable(terms, N), VEC.zero_state(N), N)
chk("<Z^n> on |0> agrees across bases", [e_ptm.real], [e_vec.real], tol=1e-12)
chk("<Z^n> on |0> == 1", [e_ptm.real], [1.0], tol=1e-12)

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
raise SystemExit(1 if FAIL else 0)
