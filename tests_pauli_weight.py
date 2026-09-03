import itertools, numpy as np, sys
sys.path.insert(0, "/Users/stefanopisoni/Documents/Work/Codes/TEM")
import pauli_weight as pw

rng = np.random.default_rng(7)
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIG = [I2, X, Y, Z]

def random_lrp(n, D):
    a = []
    for q in range(n):
        l = 1 if q == 0 else D
        r = 1 if q == n - 1 else D
        a.append(rng.normal(size=(l, r, 4)) + 1j * rng.normal(size=(l, r, 4)))
    return a

def dense_vec(arrs):
    out = arrs[0].reshape(arrs[0].shape[1], 4)          # (r, p0)
    for A in arrs[1:]:
        out = np.tensordot(out, A, axes=([0], [0]))     # (p..., r, p_new)
        out = np.moveaxis(out, -2, 0)                   # (r, p..., p_new)
    return out.reshape(-1)

def to_matrix(v, n):
    t = v.reshape((2, 2) * n)
    order = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return t.transpose(order).reshape(2 ** n, 2 ** n)

def brute_cP(B, n):
    c = {}
    for combo in itertools.product(range(4), repeat=n):
        P = SIG[combo[0]]
        for a in combo[1:]:
            P = np.kron(P, SIG[a])
        c[combo] = np.trace(P @ B) / 2 ** n
    return c

FAIL = 0
def chk(name, got, want, tol=1e-10):
    global FAIL
    d = float(abs(np.asarray(got) - np.asarray(want)).max())
    ok = d < tol
    FAIL += (not ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:<42s} max|d| = {d:.2e}")

for n, D in ((3, 3), (4, 5)):
    print(f"\nn = {n}, bond = {D}")
    arrs = random_lrp(n, D)
    B = to_matrix(dense_vec(arrs), n)
    cP = brute_cP(B, n)
    cA = pw.to_pauli_arrays(arrs)
    cD = dense_vec(cA).reshape((4,) * n)
    keys = sorted(cP)
    chk("to_pauli_arrays == Tr[P B]/2^n",
        [cD[k] for k in keys], [cP[k] for k in keys])

    tot = sum(abs(v) ** 2 for v in cP.values())
    chk("total_weight == sum |c_P|^2", pw.total_weight(cA), tot, 1e-9 * tot)
    chk("total_weight == ||B||_F^2/2^n", pw.total_weight(cA),
        np.linalg.norm(B) ** 2 / 2 ** n, 1e-9 * tot)

    for pr in ((1/3, 1/3, 1/3), (0.001, 0.001, 0.998), (0.05, 0.05, 0.90)):
        g = np.array([1.0, 1/pr[0], 1/pr[1], 1/pr[2]])
        want = sum(abs(v)**2 * np.prod([g[a] for a in k]) for k, v in cP.items())
        chk(f"shadow_norm_sq p={pr[0]:g}", pw.shadow_norm_sq(cA, pr), want,
            1e-9 * abs(want))

    for L in ("XYZ", "XY"):
        want = np.zeros(n + 1)
        for k, v in cP.items():
            want[sum(1 for a in k if pw.PAULI_LABELS[a] in L)] += abs(v) ** 2
        got = np.pad(pw.weight_spectrum(cA, L), (0, 0))
        got = np.pad(got, (0, max(0, n + 1 - len(got))))[: n + 1]
        chk(f"weight_spectrum('{L}')", got, want, 1e-9 * tot)

print("\nshadow_norm_sq == exact E[xi^2] at rho = I/2^n (cross terms vanish)")
# B must be Hermitian for sum_P c_P^2 = sum_P |c_P|^2, which is what
# exact_xi_moments (two unconjugated copies of vec(B)) actually contracts.
# Build one directly: real Pauli coefficients <=> Hermitian operator.
n, D = 3, 3
cA = [np.asarray(a.real, dtype=complex) for a in random_lrp(n, D)]
arrs = [np.einsum("lra,ap->lrp", a, pw.PAULI_VEC) for a in cA]
B = to_matrix(dense_vec(arrs), n)
chk("round trip: Pauli basis -> vec -> Pauli basis",
    dense_vec(pw.to_pauli_arrays(arrs)), dense_vec(cA), 1e-10)
chk("B is Hermitian", abs(B - B.conj().T).max(), 0.0, 1e-12)
im2, frac = pw.hermiticity_defect(cA)
chk("hermiticity_defect == 0", frac, 0.0, 1e-14)
rho = np.eye(2 ** n, dtype=complex) / 2 ** n
for pr in ((1/3, 1/3, 1/3), (0.001, 0.001, 0.998)):
    eff, dua = [], []
    for sig, pa in ((X, pr[0]), (Y, pr[1]), (Z, pr[2])):
        w, v = np.linalg.eigh(sig)
        for col, sgn in ((1, +1.0), (0, -1.0)):
            ket = v[:, col]
            eff.append(pa * np.outer(ket, ket.conj()))
            dua.append(0.5 * (I2 + sgn * sig / pa))
    m2 = 0.0 + 0.0j
    for combo in itertools.product(range(6), repeat=n):
        Pi, Dk = eff[combo[0]], dua[combo[0]]
        for k in combo[1:]:
            Pi, Dk = np.kron(Pi, eff[k]), np.kron(Dk, dua[k])
        m2 += np.trace(rho @ Pi).real * np.trace(B @ Dk) ** 2
    chk(f"E[xi^2] p={pr[0]:g}", pw.shadow_norm_sq(cA, pr), m2.real,
        1e-9 * abs(m2.real))

print("\nhermiticity_defect detects a non-Hermitian B")
bad = random_lrp(3, 3)                       # complex, generically non-Hermitian
cbad = pw.to_pauli_arrays(bad)
im2, frac = pw.hermiticity_defect(cbad)
want = sum(v.imag ** 2 for v in brute_cP(to_matrix(dense_vec(bad), 3), 3).values())
chk("hermiticity_defect == sum (Im c_P)^2", im2, want, 1e-9 * max(1.0, want))
print(f"       (non-Hermitian fraction {frac:.3f}, correctly non-zero)")

print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURES"))
sys.exit(1 if FAIL else 0)
