"""
TEM Library v2 — Quickstart Example
=====================================
Run:  python examples/quickstart.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np

from tem import (Circuit, Gate, NoiseModel, TEMPipeline,
                 measurement_overhead, pec_overhead)
from tem.utils import print_summary

I2 = np.eye(2, dtype=complex)
Z  = np.diag([1., -1.]).astype(complex)
X  = np.array([[0, 1], [1, 0]], dtype=complex)

def sep(title=""):
    w = 60
    if title:
        p = (w - len(title) - 2) // 2
        print(f"\n{'─'*p} {title} {'─'*(w-p-len(title)-2)}")
    else:
        print(f"\n{'═'*w}")

# ── Example 1: Bell ──────────────────────────────────────────
sep("Example 1: Bell State ⟨ZZ⟩")
print("H(0) → CNOT(0,1)  |  Ideal ⟨ZZ⟩ = 1")
circuit = Circuit.bell_pair()
noise   = NoiseModel.depolarizing(n_qubits=2, error_rate=0.03, n_layers=circuit.depth)
ZZ      = np.kron(Z, Z)
pipeline = TEMPipeline(circuit, noise, chi_max=8)
result   = pipeline.run(observable=ZZ, n_shots=30_000, rng_seed=42)
print_summary(result, "Bell ⟨ZZ⟩")
cmp = pipeline.compare_to_pec()
print(f"  γ_TEM={cmp['tem_overhead']:.4f}  γ_PEC={cmp['pec_overhead']:.4f}"
      f"  Advantage: {cmp['overhead_ratio']:.2f}×")

# ── Example 2: GHZ 3-qubit ───────────────────────────────────
sep("Example 2: 3-Qubit GHZ — Multiple Observables")
c3  = Circuit.ghz(3)
nm3 = NoiseModel.depolarizing(n_qubits=3, error_rate=0.015, n_layers=c3.depth)
obs = {
    "Z⊗I⊗I": np.kron(Z, np.kron(I2, I2)),
    "Z⊗Z⊗I": np.kron(Z, np.kron(Z,  I2)),
    "Z⊗Z⊗Z": np.kron(Z, np.kron(Z,  Z )),
    "X⊗X⊗X": np.kron(X, np.kron(X,  X )),
}
p3   = TEMPipeline(c3, nm3, chi_max=4)
res3 = p3.run_multiple_observables(obs, n_shots=20_000)
print(f"\n  {'Obs':<8}  {'Ideal':>8}  {'Noisy':>8}  {'Mitigated':>11}  {'Error':>7}")
print("  " + "─"*50)
for name, r in res3.items():
    ideal = f"{r.ideal_expectation:.4f}" if r.ideal_expectation is not None else "  n/a"
    err   = f"{r.mitigation_error:.4f}"  if r.mitigation_error  is not None else "  n/a"
    print(f"  {name:<8}  {ideal:>8}  {r.noisy_expectation:>8.4f}"
          f"  {r.mitigated_expectation:>11.4f}  {err:>7}")

# ── Example 3: χ sweep ───────────────────────────────────────
sep("Example 3: Bond Dimension χ Convergence")
data = pipeline.chi_max_sweep(
    observable=ZZ, chi_list=[1, 2, 4, 8, 16], n_shots=15_000, rng_seed=99)
print(f"\n  {'χ':>5}  {'Mitigated':>12}  {'Error':>8}  {'Build':>8}")
print("  " + "─"*40)
for i, chi in enumerate(data['chi_max']):
    err = abs(data['mitigated'][i] - data['ideal'][i])
    print(f"  {chi:>5}  {data['mitigated'][i]:>12.6f}  {err:>8.6f}"
          f"  {data['build_time'][i]*1000:>6.2f}ms")

# ── Example 4: Shot convergence ──────────────────────────────
sep("Example 4: Shot-Count Convergence  [σ ∝ γ/√S]")
bench = pipeline.benchmark(
    observable=ZZ, n_shots_list=[500, 2_000, 10_000, 50_000], rng_seed=7)
print(f"\n  {'Shots':>8}  {'Mitigated':>12}  {'σ_mit':>8}  {'σ_noisy':>9}")
print("  " + "─"*46)
for i in range(len(bench['n_shots'])):
    print(f"  {bench['n_shots'][i]:>8}  {bench['mitigated'][i]:>12.5f}"
          f"  {bench['mitigated_std'][i]:>8.5f}  {bench['noisy_std'][i]:>9.5f}")

# ── Example 5: Overhead scaling ──────────────────────────────
sep("Example 5: TEM vs PEC Overhead Scaling")
eps = 0.02
print(f"\n  ε={eps}  {'L':>6}  {'γ_TEM':>8}  {'γ_PEC':>8}  {'Shots×':>8}")
print("  " + "─"*42)
for L in [1, 5, 10, 20, 50]:
    gt = measurement_overhead(eps, L, 'TEM')
    gp = pec_overhead(eps, L)
    print(f"         {L:>6}  {gt:>8.3f}  {gp:>8.3f}  {(gp/gt)**2:>7.1f}×")

# ── Example 6: Noise model comparison ────────────────────────
sep("Example 6: Noise Model Comparison  [Bell ⟨ZZ⟩]")
nm_map = {
    "Depolarizing":      NoiseModel.depolarizing(2, error_rate=0.03, n_layers=2),
    "Amplitude damping": NoiseModel.amplitude_damping(2, gamma=0.03, n_layers=2),
    "Pauli (sparse)":    NoiseModel.sparse_pauli_lindblad(2, error_rate=0.03, n_layers=2),
    "Mixed":             NoiseModel.mixed(2, depol_rate=0.02, damp_gamma=0.01, n_layers=2),
}
print(f"\n  {'Model':<22}  {'Noisy':>7}  {'Mitigated':>10}  {'Error':>7}")
print("  " + "─"*52)
for name, nm in nm_map.items():
    r = TEMPipeline(circuit, nm, chi_max=8).run(
        observable=ZZ, n_shots=20_000, rng_seed=42)
    err = f"{r.mitigation_error:.4f}" if r.mitigation_error is not None else "n/a"
    print(f"  {name:<22}  {r.noisy_expectation:>7.4f}"
          f"  {r.mitigated_expectation:>10.4f}  {err:>7}")

# ── Example 7: SIC vs RandomPauli ────────────────────────────
sep("Example 7: SIC-POVM vs Randomised-Pauli")
from tem.ic_povm import SIC_POVM, RandomPauliPOVM
print(f"\n  {'POVM':<22}  {'Mitigated':>12}  {'σ':>8}  {'Overhead':>9}")
print("  " + "─"*57)
for povm_name, povm_obj in [("RandomPauli (6 out)", RandomPauliPOVM()),
                              ("SIC-POVM  (4 out)",   SIC_POVM())]:
    r = TEMPipeline(circuit, noise, chi_max=8, povm=povm_obj).run(
        observable=ZZ, n_shots=30_000, rng_seed=42)
    print(f"  {povm_name:<22}  {r.mitigated_expectation:>12.5f}"
          f"  {r.mitigated_std:>8.5f}  {r.measurement_overhead:>9.3f}")

sep()
print("  Quickstart v2 complete. Run examples/benchmark.py for timings.")
sep()
