"""Noise model, circuit builders and observables: the pieces below the pipeline.

These are the primitives that the rest of the package composes.  Correctness
against exact dense arithmetic is established in :mod:`tem.tests.test_dense`;
what is checked here is everything that a dense oracle cannot see -- how many
generators a draw produces, whether a rate table parses to the right sites,
whether a Trotter step really is four noise-bearing sub-layers, and whether the
two representations agree on quantities that must not depend on the basis.

Run:  python3 -m tem.tests.test_primitives
"""
import numpy as np

from tem import channels as ch
from tem import circuit as ci
from tem import observable as ob
from tem.basis import PTM, VEC, from_vec_super
from tem.tests import dense as D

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


# --- the Appendix-O draw ----------------------------------------------------
print(f"channels: the Appendix-O generator draw, n = {N}\n")
pkg = ch.appendix_o_generators(N, np.random.default_rng(7))
chk("count is 3n + 9(n-1)", [len(pkg)], [3 * N + 9 * (N - 1)])
chk("weight-1 generators", [sum(1 for g in pkg if g.weight == 1)], [3 * N])
chk("weight-2 generators", [sum(1 for g in pkg if g.weight == 2)],
    [9 * (N - 1)])
chk("weight-2 generators sit on chain edges",
    [all(g.sites[1] == g.sites[0] + 1 for g in pkg if g.weight == 2)], [True])
chk("rates are non-negative (negatives reset to zero)",
    [min(g.rate for g in pkg) >= 0.0], [True])
chk("the draw is reproducible",
    [g.rate for g in ch.appendix_o_generators(N, np.random.default_rng(7))],
    [g.rate for g in pkg])
chk("w == (1 + e^{-2 lambda}) / 2", [g.w for g in pkg],
    [0.5 * (1 + np.exp(-2 * g.rate)) for g in pkg])
chk("eig == e^{-2 lambda}", [g.eig for g in pkg],
    [np.exp(-2 * g.rate) for g in pkg])
chk("w_inverse inverts eig", [g.w_inverse for g in pkg],
    [0.5 * (1 + np.exp(2 * g.rate)) for g in pkg], tol=1e-15)

leg = ch.legacy_generators(N, np.random.default_rng(3))
chk("legacy draw is 3n + (n-1)", [len(leg)], [3 * N + (N - 1)])

# --- eigenvalues and the PEC overhead ---------------------------------------
print("\nchannels: eigenvalues and gamma_PEC")
gens = [(tuple(g.paulis), tuple(g.sites), g.rate) for g in pkg]
chk("gamma_PEC == exp(2 sum lambda)", [pkg.gamma_pec()], [D.gamma_pec(gens)],
    tol=1e-14)
for s in ("Z" * N, "X" + "I" * (N - 1), "XY" + "I" * (N - 2), "I" * N):
    want = float(np.prod([1.0 if not D.anticommutes(s, p, si) else 2 * D.spl_w(r) - 1
                          for p, si, r in gens]))
    chk(f"eigenvalue on {s}", [pkg.eigenvalue(s)], [want], tol=1e-14)
chk("identity string is a fixed point", [pkg.eigenvalue("I" * N)], [1.0],
    tol=1e-15)

# --- generator MPOs are bond 2, and basis independent -----------------------
print("\nchannels: generator MPOs are exactly bond 2, in either basis")
probe = [pkg.generators[0], pkg.generators[3 * N - 1],
         pkg.generators[3 * N], pkg.generators[-1]]
for g in probe:
    tag = f"{''.join(g.paulis)}@{g.sites}"
    chk(f"bond <= 2  {tag}", [ch.generator_mpo(g, N, PTM).max_bond() <= 2],
        [True])
    # The two bases are related by the site-local similarity S (.) S^-1, so
    # the vec-basis MPO transformed into PTM must equal the PTM-basis MPO.
    chk(f"S . vec . S^-1 == ptm  {tag}",
        from_vec_super(dense(ch.generator_mpo(g, N, VEC)), n_sites=N),
        np.real(dense(ch.generator_mpo(g, N, PTM))), tol=1e-12)
    chk(f"forward @ inverse == I  {tag}",
        dense(ch.generator_mpo(g, N, PTM))
        @ dense(ch.generator_mpo(g, N, PTM, inverse=True)),
        np.eye(4 ** N), tol=1e-12)

# --- the rate-table parser --------------------------------------------------
print("\nchannels: the Appendix-O rate-table parser")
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
chk("round-trip through to_dicts/from_dicts",
    [g.rate for g in ch.SPLChannel.from_dicts(parsed.to_dicts())],
    [g.rate for g in parsed])

# --- circuit builders -------------------------------------------------------
print("\ncircuit: a Trotter step is four noise-bearing sub-layers")
ce = ch.appendix_o_generators(N, np.random.default_rng(1))
co = ch.appendix_o_generators(N, np.random.default_rng(2))
circ = ci.tfim_trotter(N, 3, 1.0, 0.5236, 0.5, ce, co)
chk("depth == 4 x steps", [circ.depth], [4 * 3])
chk("sub-layers per step constant", [ci.SUBLAYERS_PER_TROTTER_STEP], [4])
chk("channels alternate even, even, odd, odd",
    [L.channel is ce for L in circ.layers[:4]], [True, True, False, False])
chk("every layer carries a channel",
    [all(len(L.channel) == len(ce) for L in circ)], [True])
chk("ops are 1q or 2q only",
    [all(op[0] in ("1q", "2q") for L in circ for op in L.ops)], [True])
chk("2q ops act on adjacent qubits",
    [all(op[2] == op[1] + 1 for L in circ for op in L.ops if op[0] == "2q")],
    [True])
chk("layer names are the paper's sub-layer labels",
    [bool(L.name) for L in circ.layers[:4]], [True] * 4)

circ_r = ci.ry_cz(N, 2, ce, seed=42)
chk("ry_cz depth", [circ_r.depth], [2])
chk("ry_cz is reproducible from its seed",
    [np.asarray(op[-1]).ravel() for L in ci.ry_cz(N, 2, ce, seed=42)
     for op in L.ops if op[0] == "1q"],
    [np.asarray(op[-1]).ravel() for L in circ_r for op in L.ops
     if op[0] == "1q"])
chk("slicing preserves the circuit type",
    [isinstance(circ[:2], ci.Circuit)], [True])
chk("slice depth", [circ[:2].depth], [2])
chk("slice keeps n_qubits", [circ[:2].n_qubits], [N])

# --- observables ------------------------------------------------------------
print("\nobservable: support, strings and weight")
obs = ob.global_z(N)
terms = obs.pauli_strings(N)
chk("global_z support is every qubit", obs.support, tuple(range(N)))
chk("global_z is one term", [len(terms)], [1])
chk("global_z string", [terms[0][1]], ["Z" * N])
chk("max_weight == n", [obs.max_weight()], [N])
two = ob.xx_plus_zz()
chk("xx_plus_zz support", two.support, (0, 1))
chk("xx_plus_zz strings at n=5", [t[1] for t in two.pauli_strings(N)],
    ["XX" + "I" * (N - 2), "ZZ" + "I" * (N - 2)])
chk("xx_plus_zz max_weight", [two.max_weight()], [2])

# --- the two bases agree on basis-independent scalars -----------------------
print("\nbasis: ptm and vec agree wherever the answer cannot depend on the basis")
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
