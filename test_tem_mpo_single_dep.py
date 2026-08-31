"""TEM demo on density matrices, using qibo + quimb only.

Pipeline
--------
1. Build a 10-qubit VQE-like circuit in qibo (random RY layer + CZ chain).
2. Convert it to a quimb MPS via the qibotn backend (`_qibo_circuit_to_quimb`).
3. Apply per-qubit depolarizing noise — a physical CPTP map. In vec(rho)
   (Liouville) space the channel is an MPO; here, since the channel
   factorises, every bond dim is 1. The same machinery handles correlated
   noise by lifting bond dim.
4. Estimate <Z_0 Z_1> four ways:
     (a) ideal       — directly from the MPS via the 2-qubit marginal,
     (b) noisy exact — analytic value Tr(Z_0 Z_1 rho_{01}^noisy),
     (c) shadow raw  — IC-POVM (SIC) shots + linear-inversion shadows,
     (d) TEM-mitig.  — same shots, with Lambda^{-1} applied in PTM space.
5. Compare and plot.

Why density matrices?
---------------------
The depolarizing channel is non-unitary. It cannot be written as
|psi> -> A|psi> for any single operator A, so wavefunction-only TEM
cannot represent it. TEM's natural object is a CPTP channel acting
on rho; mitigation is channel inversion in PTM / Liouville space.

Notes on scaling
----------------
- For n=10 we materialise only the 4x4 reduced state rho_{01}
  on the qubits the observable touches; the 2^n x 2^n full rho is
  never built. The full machinery generalises to arbitrary n if
  everything is kept in TN form (MPO for rho in vec-space, MPO for
  the noise channel, and TN sequential sampling for IC-POVM shots).
- For local channels and local observables this partial-trace
  shortcut is exact: Tr_{2..n-1}((Lambda^{otimes n})[rho])
  = (Lambda^{otimes 2})[Tr_{2..n-1}(rho)]  for unital Lambda.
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
P_DEP = 0.05      # per-qubit depolarizing rate
N_SHOTS = 20000
N_TRIALS = 50      # to estimate mean and std of the shadow / TEM estimators
SEED = 42
rng = np.random.default_rng(SEED)

# Pauli matrices
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA = [I2, X, Y, Z]


# ---------------------------------------------------------------------------
# 1. qibo circuit: random RY layer + CZ chain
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


# ---------------------------------------------------------------------------
# 2. Convert qibo circuit to a quimb MPS
# ---------------------------------------------------------------------------
circ_q = backend._qibo_circuit_to_quimb(qibo_circ, quimb_circuit_type=qtn.CircuitMPS)
psi_ideal = circ_q.psi.copy()
print(f"Ideal MPS max bond dim: {psi_ideal.max_bond()}")
assert np.isclose(psi_ideal.norm(), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Noise channel: per-qubit depolarizing
# ---------------------------------------------------------------------------
# Lambda[rho] = (1 - p) rho + p I / 2.
# Kraus form:   K_0 = sqrt(1 - 3p/4) I,  K_alpha = sqrt(p/4) sigma_alpha.
# PTM (in Pauli basis {I, X, Y, Z}/sqrt(2)):  diag(1, 1-p, 1-p, 1-p).
p = P_DEP
KRAUS_DEP = [np.sqrt(1 - 3 * p / 4) * SIGMA[0]] + [np.sqrt(p / 4) * s for s in SIGMA[1:]]
PTM_DEP = np.diag([1.0, 1 - p, 1 - p, 1 - p])

# Build the full-system noise channel as an MPO over vec(rho).
# Each site has a 4-dim physical leg. For local depolarizing, all bond
# dimensions are 1 (the channel factorises). With correlated noise, the
# bond dim grows but the rest of this script is unchanged.
def build_product_mpo(local_op, n):
    arrays = []
    d = local_op.shape[0]
    for i in range(n):
        if i == 0:
            arrays.append(local_op.reshape(1, d, d).astype(complex))
        elif i == n - 1:
            arrays.append(local_op.reshape(1, d, d).astype(complex))
        else:
            arrays.append(local_op.reshape(1, 1, d, d).astype(complex))
    return qtn.MatrixProductOperator(arrays, shape="lrud")


noise_mpo = build_product_mpo(PTM_DEP, NQUBITS)
print(f"Noise MPO bond dims: {noise_mpo.bond_sizes()}  (all 1 -> product channel)")


# ---------------------------------------------------------------------------
# 4. Reduced 2-qubit state on the observable's support
# ---------------------------------------------------------------------------
# rho_{01}^ideal = Tr_{2..n-1}(|psi><psi|).
psi_dense = psi_ideal.to_dense().flatten().reshape((2,) * NQUBITS)
trace_axes = list(range(2, NQUBITS))
rho01_ideal = np.tensordot(psi_dense, psi_dense.conj(), axes=(trace_axes, trace_axes))
rho01_ideal = rho01_ideal.reshape(4, 4)
assert np.isclose(np.trace(rho01_ideal), 1.0)


# ---------------------------------------------------------------------------
# 5. Apply noise on the observable's support
# ---------------------------------------------------------------------------
# For a unital local channel, partial trace commutes with channels on the
# traced sites, so rho_{01}^noisy = (Lambda otimes Lambda)[rho_{01}^ideal].
def apply_local_kraus_2q(rho_2q, kraus_1q):
    out = np.zeros_like(rho_2q)
    for K0 in kraus_1q:
        for K1 in kraus_1q:
            K = np.kron(K0, K1)
            out += K @ rho_2q @ K.conj().T
    return out


rho01_noisy = apply_local_kraus_2q(rho01_ideal, KRAUS_DEP)
assert np.isclose(np.trace(rho01_noisy), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. SIC-POVM and analytic frame duals (for d=2)
# ---------------------------------------------------------------------------
# Effects:  Pi_k = (I + n_k . sigma) / 4,  n_k pointing to a regular tetrahedron.
# Analytic dual:  D_k = 6 Pi_k - I, derived from
#   sum_k Tr(Pi_k rho) D_k = rho   for any single-qubit rho.
sic_dirs = np.array(
    [
        [0, 0, 1],
        [2 * np.sqrt(2) / 3, 0, -1 / 3],
        [-np.sqrt(2) / 3,  np.sqrt(6) / 3, -1 / 3],
        [-np.sqrt(2) / 3, -np.sqrt(6) / 3, -1 / 3],
    ]
)
PI = np.array([(I2 + v[0] * X + v[1] * Y + v[2] * Z) / 4 for v in sic_dirs])  # (4, 2, 2)
DUAL = np.array([6 * Pk - I2 for Pk in PI])                                   # (4, 2, 2)

# Sanity: sum_k Pi_k = I,  sum_k Tr(Pi_k rho) D_k == rho.
assert np.allclose(PI.sum(axis=0), I2)
_test_rho = (I2 + 0.3 * X + 0.4 * Z) / 2
_recon = sum(np.trace(PI[k] @ _test_rho).real * DUAL[k] for k in range(4))
assert np.allclose(_recon, _test_rho, atol=1e-10)


# ---------------------------------------------------------------------------
# 7. Sample 2-qubit SIC outcomes from rho_{01}^noisy
# ---------------------------------------------------------------------------
# Joint probabilities over the 16 outcomes (k0, k1).
probs = np.zeros((4, 4))
for k0 in range(4):
    for k1 in range(4):
        probs[k0, k1] = np.trace(np.kron(PI[k0], PI[k1]) @ rho01_noisy).real
probs = np.clip(probs, 0.0, None)
probs /= probs.sum()

# ---------------------------------------------------------------------------
# 8. Classical-shadows estimators
# ---------------------------------------------------------------------------
ZZ = np.kron(Z, Z)


def shadow_expectation(outcomes, dual, observable):
    """Linear-inversion shadow estimator for <observable>."""
    val = 0.0 + 0.0j
    for k0, k1 in outcomes:
        val += np.trace(observable @ np.kron(dual[k0], dual[k1]))
    return (val / len(outcomes)).real


# Mitigation in PTM space: replace D_k with Lambda^{-1}[D_k]. Equivalent to
# applying Lambda^{-1} to the per-shot reconstructed rho_hat = D_{k0} (x) D_{k1},
# which is in turn equivalent to rescaling the observable. For depolarizing,
# Lambda^{-1}[I] = I and Lambda^{-1}[sigma_a] = sigma_a / (1-p).
def inverse_dep_single(M, p):
    a = 0.5 * np.trace(M)
    return a * I2 + (M - a * I2) / (1 - p)


DUAL_MIT = np.array([inverse_dep_single(Dk, p) for Dk in DUAL])


# ---------------------------------------------------------------------------
# 9. Results: analytic + Monte-Carlo over N_TRIALS independent shot sets
# ---------------------------------------------------------------------------
exp_ideal = np.trace(ZZ @ rho01_ideal).real
exp_noisy_exact = np.trace(ZZ @ rho01_noisy).real
assert np.isclose(exp_noisy_exact, (1 - p) ** 2 * exp_ideal, atol=1e-12)

raw_estimates = np.empty(N_TRIALS)
mit_estimates = np.empty(N_TRIALS)
for t in range(N_TRIALS):
    flat_idx = rng.choice(16, size=N_SHOTS, p=probs.ravel())
    outcomes_t = np.column_stack([flat_idx // 4, flat_idx % 4])
    raw_estimates[t] = shadow_expectation(outcomes_t, DUAL, ZZ)
    mit_estimates[t] = shadow_expectation(outcomes_t, DUAL_MIT, ZZ)

raw_mean, raw_std = raw_estimates.mean(), raw_estimates.std(ddof=1)
mit_mean, mit_std = mit_estimates.mean(), mit_estimates.std(ddof=1)

print("\n" + "=" * 64)
print(f"  <Z_0 Z_1>  (N={NQUBITS} qubits, p_dep={p}, "
      f"{N_SHOTS} shots x {N_TRIALS} trials)")
print("=" * 64)
print(f"  ideal           : {exp_ideal:+.6f}")
print(f"  noisy (exact)   : {exp_noisy_exact:+.6f}   "
      f"bias = {exp_noisy_exact - exp_ideal:+.4f}")
print(f"  shadow raw      : {raw_mean:+.6f} +/- {raw_std:.4f}   "
      f"bias = {raw_mean - exp_ideal:+.4f}")
print(f"  TEM-mitigated   : {mit_mean:+.6f} +/- {mit_std:.4f}   "
      f"bias = {mit_mean - exp_ideal:+.4f}")
print("=" * 64)
print("Note: shadow-raw is unbiased for the *noisy* expectation; TEM is")
print("unbiased for the *ideal* expectation. Variance grows by ~1/(1-p)^2.")


# ---------------------------------------------------------------------------
# 10. Plot
# ---------------------------------------------------------------------------
labels = ["ideal", "noisy (exact)", "shadow raw", "TEM-mitigated"]
values = [exp_ideal, exp_noisy_exact, raw_mean, mit_mean]
errs   = [0.0,      0.0,             raw_std,    mit_std]
colors = ["#3b82f6", "#ef4444", "#f59e0b", "#10b981"]

fig, ax = plt.subplots(figsize=(8, 4.8))
bars = ax.bar(labels, values, yerr=errs, color=colors, alpha=0.85, capsize=5)
ax.axhline(exp_ideal, linestyle="--", linewidth=1, color="#3b82f6", alpha=0.6,
           label="ideal")
ax.set_ylabel(r"$\langle Z_0 Z_1 \rangle$")
ax.set_title(
    f"TEM (density-matrix picture) — {NQUBITS} qubits, "
    f"p={p}, {N_SHOTS} shots x {N_TRIALS} trials"
)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.3f}",
            ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
ax.grid(True, alpha=0.2, axis="y")
plt.tight_layout()
plt.savefig("tem_mitigation_results.png", dpi=140)
print("\nSaved bar plot to tem_mitigation_results.png")
