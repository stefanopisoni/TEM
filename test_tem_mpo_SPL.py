"""TEM demo with sparse Pauli-Lindblad (SPL) noise as a layer of bond-2 MPOs.

Pipeline
--------
1. qibo circuit (RY layer + CZ chain) -> quimb MPS (psi_ideal).
2. Define the SPL noise on n qubits:
       L = sum_k lambda_k (P_k . P_k - .)
   with weight-1 generators {X_q, Y_q, Z_q} on every qubit and weight-2
   generators {Z_i Z_{i+1}} on every edge.  All Pauli-Lindblad generators
   commute as superoperators, so
       Lambda = exp(L) = prod_k Lambda_k,
       Lambda_k(rho) = w_k rho + (1-w_k) P_k rho P_k,
       w_k = (1 + e^{-2 lambda_k}) / 2.
   In vec(rho) (Liouville) space each Lambda_k is an MPO supported on |P_k|
   sites with bond dim exactly 2 internally (and bond 1 outside its
   support).  The full noise channel is the product of these local MPOs.
3. Apply Lambda to dense rho = |psi><psi| via 2-Kraus channels (correctness
   check; the same Lambda would be applied as MPOs to an MPDO at scale).
4. Reduce to the 2-qubit marginal rho_{01}^noisy (4x4) by partial trace.
5. Sample 2-qubit SIC-POVM outcomes, reconstruct via classical shadows.
6. Mitigate in PTM space: each Pauli component of the observable picks up
   1 / eig(Lambda, A), where eig is the product over k of e^{-2 lambda_k}
   for every generator P_k that anticommutes with A.  This is exactly
   Lambda^{-1} = prod_k Lambda_k^{-1}, with each Lambda_k^{-1} given by
   lambda_k -> -lambda_k (negative weight, non-CP -- the quasi-probability
   inverse that gives TEM its bias-free / variance-amplified trade-off).

Why X_0 X_1 + Z_0 Z_1?  ZZ noise commutes with Z_0 Z_1 (no shrinkage from
ZZ generators) but anticommutes with X_0 X_1 -- specifically, the
edge-(1,2) generator straddles the observable's support and shrinks XX
even though XX itself only touches qubits 0 and 1.  Different mitigation
factors per Pauli component is what TEM-on-Paulis really exercises.
"""

import numpy as np
import matplotlib.pyplot as plt

import qibo
from qibo import models, gates
import quimb.tensor as qtn


# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
qibo.set_backend(backend="qibotn", platform="quimb")
backend = qibo.get_backend()
backend.configure_tn_simulation(ansatz="mps", max_bond_dimension=32)

NQUBITS = 10
N_SHOTS = 20000
N_TRIALS = 50
SEED = 42
rng = np.random.default_rng(SEED)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


# ---------------------------------------------------------------------------
# 1. qibo circuit  -> quimb MPS
# ---------------------------------------------------------------------------
def make_circuit(n, seed=SEED):
    angles = np.random.default_rng(seed).uniform(0, 2 * np.pi, n)
    c = models.Circuit(n)
    for i, a in enumerate(angles):
        c.add(gates.RY(i, a))
    for i in range(n - 1):
        c.add(gates.CZ(i, i + 1))
    return c


qibo_circ = make_circuit(NQUBITS)
print(qibo_circ)

circ_q = backend._qibo_circuit_to_quimb(qibo_circ, quimb_circuit_type=qtn.CircuitMPS)
psi_ideal = circ_q.psi.copy()
print(f"Ideal MPS bond dim: {psi_ideal.max_bond()}")
assert np.isclose(psi_ideal.norm(), 1.0)


# ---------------------------------------------------------------------------
# 2. Sparse Pauli-Lindblad noise model
# ---------------------------------------------------------------------------
SINGLE_RATES = {"X": 0.015, "Y": 0.015, "Z": 0.020}
DOUBLE_RATE = 0.025


def make_spl_generators(n, rng_):
    gens = []
    for q in range(n):
        for P in ("X", "Y", "Z"):
            r = SINGLE_RATES[P] * rng_.uniform(0.7, 1.3)
            gens.append({"sites": (q,), "paulis": (P,), "lambda": float(r)})
    for q in range(n - 1):
        r = DOUBLE_RATE * rng_.uniform(0.7, 1.3)
        gens.append({"sites": (q, q + 1), "paulis": ("Z", "Z"), "lambda": float(r)})
    for g in gens:
        g["w"] = 0.5 * (1 + np.exp(-2 * g["lambda"]))
        g["eig"] = np.exp(-2 * g["lambda"])  # PTM eigenvalue for any Pauli that anticommutes with P_k
    return gens


generators = make_spl_generators(NQUBITS, rng)
n_w1 = sum(1 for g in generators if len(g["sites"]) == 1)
n_w2 = sum(1 for g in generators if len(g["sites"]) == 2)
print(f"\nSPL noise: {len(generators)} generators "
      f"({n_w1} weight-1 + {n_w2} weight-2 ZZ)")


# ---------------------------------------------------------------------------
# 3. MPO structure of each SPL generator (in vec(rho) / Liouville space)
# ---------------------------------------------------------------------------
# Local single-qubit superoperator  P(.)P  is  P^* (x) P  acting on vec(rho)
# with row-major flattening (vec(rho)_{2a+b} = rho_{ab}).
def pauli_super(P):
    return np.kron(P.conj(), P).astype(complex)  # 4 x 4


def generator_local_tensors(gen):
    """Return Lambda_k's tensor train *on its support*.

    weight-1 generator -> a single (4, 4) site superoperator (bond 1).
    weight-w (w >= 2)  -> w on-support tensors with internal bond dim 2:
        A_first = [[ sqrt(w_k) I_super,  sqrt(1-w_k) P^{(1)}_super ]]   (1, 2, 4, 4)
        A_mid   = diag(I_super, P^{(i)}_super)                          (2, 2, 4, 4)
        A_last  = [[ sqrt(w_k) I_super],
                   [ sqrt(1-w_k) P^{(w)}_super ]]                       (2, 1, 4, 4)
    Off-support sites are the 4x4 identity superoperator (bond 1).
    """
    w = gen["w"]
    P_supers = [pauli_super(PAULI[p]) for p in gen["paulis"]]
    I_super = np.eye(4, dtype=complex)

    if len(P_supers) == 1:
        return [w * I_super + (1 - w) * P_supers[0]]

    A = np.zeros((1, 2, 4, 4), dtype=complex)
    A[0, 0] = np.sqrt(w) * I_super
    A[0, 1] = np.sqrt(1 - w) * P_supers[0]
    B = np.zeros((2, 1, 4, 4), dtype=complex)
    B[0, 0] = np.sqrt(w) * I_super
    B[1, 0] = np.sqrt(1 - w) * P_supers[-1]
    return [A, B]


print("\n--- MPO structure of each SPL generator (in vec(rho) space) ---")
sample_w1 = next(g for g in generators if len(g["sites"]) == 1)
sample_w2 = next(g for g in generators if len(g["sites"]) == 2)
t_w1 = generator_local_tensors(sample_w1)
t_w2 = generator_local_tensors(sample_w2)
print(f"  weight-1 example  P={sample_w1['paulis']} on q{sample_w1['sites']}:")
print(f"    on-support tensor shapes: {[a.shape for a in t_w1]}     (bond 1)")
print(f"  weight-2 example  P={sample_w2['paulis']} on q{sample_w2['sites']}:")
print(f"    on-support tensor shapes: {[a.shape for a in t_w2]}   (bond 2)")
print("  Off-support: 4x4 identity superoperator on each site (bond 1).")
print(f"  Full SPL channel: product of {len(generators)} such MPOs --")
print("  all factors commute (Pauli-Lindblad), so order is irrelevant; the")
print("  inverse is  Lambda^{-1} = prod_k Lambda_k^{-1}  with lambda_k -> -lambda_k")
print("  (giving w_k > 1, a non-CP / quasi-probability map -- this is TEM).")


# ---------------------------------------------------------------------------
# 4. Apply SPL to dense rho via 2-Kraus channels (correctness reference)
# ---------------------------------------------------------------------------
def pauli_string_full(sites, paulis, n):
    ops = [I2] * n
    for s, p in zip(sites, paulis):
        ops[s] = PAULI[p]
    P = ops[0]
    for op in ops[1:]:
        P = np.kron(P, op)
    return P


for g in generators:
    g["P_full"] = pauli_string_full(g["sites"], g["paulis"], NQUBITS)


def apply_spl(rho, gens):
    out = rho
    for g in gens:
        P, w = g["P_full"], g["w"]
        out = w * out + (1 - w) * (P @ out @ P)
    return out


psi_dense = psi_ideal.to_dense().flatten()
rho_full_ideal = np.outer(psi_dense, psi_dense.conj())
print("\nApplying SPL channel to dense rho ...")
rho_full_noisy = apply_spl(rho_full_ideal, generators)
assert np.isclose(np.trace(rho_full_noisy).real, 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Partial trace to qubits (0, 1)
# ---------------------------------------------------------------------------
def partial_trace_to_first_two(rho, n):
    return rho.reshape(4, 2 ** (n - 2), 4, 2 ** (n - 2)).trace(axis1=1, axis2=3)


rho01_ideal = partial_trace_to_first_two(rho_full_ideal, NQUBITS)
rho01_noisy = partial_trace_to_first_two(rho_full_noisy, NQUBITS)


# ---------------------------------------------------------------------------
# 6. Observable: H = X_0 X_1 + Z_0 Z_1
# ---------------------------------------------------------------------------
XX = np.kron(X, X)
ZZ = np.kron(Z, Z)
H_obs = XX + ZZ

exp_xx_ideal = np.trace(XX @ rho01_ideal).real
exp_zz_ideal = np.trace(ZZ @ rho01_ideal).real
exp_ideal = exp_xx_ideal + exp_zz_ideal
exp_xx_noisy = np.trace(XX @ rho01_noisy).real
exp_zz_noisy = np.trace(ZZ @ rho01_noisy).real
exp_noisy = exp_xx_noisy + exp_zz_noisy


# ---------------------------------------------------------------------------
# 7. PTM eigenvalues of Lambda for each Pauli component (Heisenberg picture)
# ---------------------------------------------------------------------------
def spl_eigenvalue(obs_paulis, obs_sites, gens, n):
    """eig(Lambda, A) = prod_k (1 if [A, P_k]=0 else e^{-2 lambda_k})."""
    A = ["I"] * n
    for s, p in zip(obs_sites, obs_paulis):
        A[s] = p
    val = 1.0
    for g in gens:
        anti = 0
        for s, p in zip(g["sites"], g["paulis"]):
            a = A[s]
            if a == "I" or p == "I":
                continue
            if a != p:
                anti += 1
        if anti % 2 == 1:
            val *= g["eig"]
    return val


ev_XX = spl_eigenvalue("XX", (0, 1), generators, NQUBITS)
ev_ZZ = spl_eigenvalue("ZZ", (0, 1), generators, NQUBITS)
print("\n--- PTM eigenvalues / mitigation factors ---")
print(f"  X_0 X_1 :  eig = {ev_XX:.4f}   1/eig = {1 / ev_XX:.4f}")
print(f"  Z_0 Z_1 :  eig = {ev_ZZ:.4f}   1/eig = {1 / ev_ZZ:.4f}")
print("  (different factors: ZZ-edge generators anticommute with XX but not ZZ)")

# Cross-check that the dense-applied channel matches the analytic prediction.
exp_noisy_predicted = ev_XX * exp_xx_ideal + ev_ZZ * exp_zz_ideal
assert np.isclose(exp_noisy_predicted, exp_noisy, atol=1e-10), (
    f"PTM prediction {exp_noisy_predicted} != dense Kraus result {exp_noisy}"
)
print(f"  (cross-check: PTM-predicted noisy = dense-Kraus noisy = {exp_noisy:.6f})")


# ---------------------------------------------------------------------------
# 8. SIC-POVM and frame duals
# ---------------------------------------------------------------------------
sic_dirs = np.array([
    [0, 0, 1],
    [2 * np.sqrt(2) / 3, 0, -1 / 3],
    [-np.sqrt(2) / 3,  np.sqrt(6) / 3, -1 / 3],
    [-np.sqrt(2) / 3, -np.sqrt(6) / 3, -1 / 3],
])
PI = np.array([(I2 + v[0] * X + v[1] * Y + v[2] * Z) / 4 for v in sic_dirs])
DUAL = np.array([6 * Pk - I2 for Pk in PI])


# ---------------------------------------------------------------------------
# 9. Sample SIC outcomes from rho_{01}^noisy
# ---------------------------------------------------------------------------
probs = np.zeros((4, 4))
for k0 in range(4):
    for k1 in range(4):
        probs[k0, k1] = np.trace(np.kron(PI[k0], PI[k1]) @ rho01_noisy).real
probs = np.clip(probs, 0.0, None)
probs /= probs.sum()


# ---------------------------------------------------------------------------
# 10. Shadow estimators: raw and TEM-mitigated, with a per-Pauli rescale
# ---------------------------------------------------------------------------
def shadow_decomposed(outcomes, dual, terms):
    """terms: list of (operator_2q, factor).  Returns sum_t factor_t * <op_t>_shadow."""
    val = 0.0 + 0.0j
    for k0, k1 in outcomes:
        Dk = np.kron(dual[k0], dual[k1])
        for op, f in terms:
            val += f * np.trace(op @ Dk)
    return (val / len(outcomes)).real


raw_terms = [(XX, 1.0), (ZZ, 1.0)]
mit_terms = [(XX, 1.0 / ev_XX), (ZZ, 1.0 / ev_ZZ)]

raw_estimates = np.empty(N_TRIALS)
mit_estimates = np.empty(N_TRIALS)
for t in range(N_TRIALS):
    flat_idx = rng.choice(16, size=N_SHOTS, p=probs.ravel())
    out = np.column_stack([flat_idx // 4, flat_idx % 4])
    raw_estimates[t] = shadow_decomposed(out, DUAL, raw_terms)
    mit_estimates[t] = shadow_decomposed(out, DUAL, mit_terms)

raw_mean, raw_std = raw_estimates.mean(), raw_estimates.std(ddof=1)
mit_mean, mit_std = mit_estimates.mean(), mit_estimates.std(ddof=1)


# ---------------------------------------------------------------------------
# 11. Print and plot
# ---------------------------------------------------------------------------
print("\n" + "=" * 68)
print(f"  <H = X_0 X_1 + Z_0 Z_1>   "
      f"({NQUBITS} qubits, {N_SHOTS} shots x {N_TRIALS} trials)")
print("=" * 68)
print(f"  ideal           : {exp_ideal:+.6f}    "
      f"(<XX>={exp_xx_ideal:+.4f}, <ZZ>={exp_zz_ideal:+.4f})")
print(f"  noisy (exact)   : {exp_noisy:+.6f}    "
      f"bias = {exp_noisy - exp_ideal:+.4f}")
print(f"  shadow raw      : {raw_mean:+.6f} +/- {raw_std:.4f}    "
      f"bias = {raw_mean - exp_ideal:+.4f}")
print(f"  TEM-mitigated   : {mit_mean:+.6f} +/- {mit_std:.4f}    "
      f"bias = {mit_mean - exp_ideal:+.4f}")
print("=" * 68)
print("Per-shot variance is amplified by ~ (1/eig)^2 per Pauli term;")
print("this is the 'sampling overhead' price TEM pays for unbiasedness.")

labels = ["ideal", "noisy (exact)", "shadow raw", "TEM-mitigated"]
values = [exp_ideal, exp_noisy, raw_mean, mit_mean]
errs = [0.0, 0.0, raw_std, mit_std]
colors = ["#3b82f6", "#ef4444", "#f59e0b", "#10b981"]

fig, ax = plt.subplots(figsize=(8.5, 4.8))
bars = ax.bar(labels, values, yerr=errs, color=colors, alpha=0.85, capsize=5)
ax.axhline(exp_ideal, linestyle="--", linewidth=1, color="#3b82f6", alpha=0.6)
ax.set_ylabel(r"$\langle X_0 X_1 + Z_0 Z_1 \rangle$")
ax.set_title(
    f"Sparse Pauli-Lindblad TEM "
    f"({NQUBITS} qubits, {n_w1} weight-1 + {n_w2} weight-2 generators)"
)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.3f}",
            ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
ax.grid(True, alpha=0.2, axis="y")
plt.tight_layout()
plt.savefig("spl_tem_results.png", dpi=140)
print("\nSaved plot to spl_tem_results.png")
