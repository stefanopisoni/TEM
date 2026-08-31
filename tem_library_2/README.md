# TEM Library

**Tensor-Network Error Mitigation** for near-term quantum computing — pure Python, CPU-only.

[![Tests](https://img.shields.io/badge/tests-69%2F69%20passing-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

---

## Overview

TEM is a quantum error mitigation technique that uses a **Matrix Product Operator (MPO)**
to classically invert noise on a quantum circuit. Compared to Probabilistic Error
Cancellation (PEC), TEM achieves a **quadratic reduction in measurement overhead**:

| Method | Overhead γ | Shots scaling |
|--------|-----------|---------------|
| PEC    | exp(2εL)  | exp(4εL)      |
| TEM    | exp(εL)   | exp(2εL)      |

where ε = per-gate error rate, L = circuit depth.

Based on:
- [1] Filippov et al., arXiv:2307.11740 (2023) — main TEM paper
- [2] Mangini et al., arXiv:2402.08556 (2024) — tensor-network noise characterization
- [3] Filippov, Maniscalco, García-Pérez, arXiv:2403.13542 (2024) — optimality proof

---

## Installation

```bash
pip install numpy scipy     # only hard dependencies
git clone <this-repo>
cd tem_library
python -m pytest tests/     # run 69 tests
```

---

## Quickstart

```python
from tem import Circuit, NoiseModel, TEMPipeline
import numpy as np

# 1. Circuit: Bell state
circuit = Circuit.bell_pair()

# 2. Noise model: 2% depolarizing per layer
noise = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02,
                                n_layers=circuit.depth)

# 3. Observable
Z  = np.diag([1., -1.]).astype(complex)
ZZ = np.kron(Z, Z)   # ideal <ZZ>_Bell = 1.0

# 4. Run TEM
pipeline = TEMPipeline(circuit, noise, chi_max=8)
result   = pipeline.run(observable=ZZ, n_shots=30_000)

print(f"Ideal:     {result.ideal_expectation:.4f}")    # 1.0000
print(f"Noisy:     {result.noisy_expectation:.4f}")    # ~0.92
print(f"Mitigated: {result.mitigated_expectation:.4f}") # ~1.00
print(f"Overhead:  {result.measurement_overhead:.2f}")  # ~1.08
```

---

## Key Features

- **Full density-matrix simulation** of noisy circuits on CPU
- **Four noise models**: depolarizing, Pauli channel, amplitude damping, mixed
- **IC POVMs**: SIC-POVM (4 outcomes) and Randomized Pauli (6 outcomes)
- **MPO compression** via sequential SVD, configurable bond dimension χ
- **Noise characterization** via process tomography and randomized benchmarking
- **Multiple observables** from a single shot dataset
- **χ_max convergence sweep** and shot-count benchmarking utilities

---

## Library Structure

```
tem/
├── circuit.py          # Quantum circuits, gates, layers
├── ptm.py              # Pauli Transfer Matrix algebra
├── noise.py            # Noise model specification (CPTP maps)
├── ic_povm.py          # IC POVMs and dual operators
├── mpo.py              # MPO tensor network + SVD compression
├── tem_core.py         # TEM algorithm: build MPO, run estimation
├── pipeline.py         # High-level API (TEMPipeline)
├── characterization.py # Noise tomography (Mangini et al.)
├── sampling.py         # CPU density-matrix simulation
└── utils.py            # Overhead formulae, fidelity, diagnostics
tests/
└── test_all.py         # 69 unit + integration tests
examples/
└── quickstart.py       # 6 worked examples
docs/
└── TEM_Library_Report.pdf  # Full technical reference
```

---

## Examples

```bash
python examples/quickstart.py   # 6 examples: Bell, GHZ, χ-sweep, shot convergence
python tests/test_all.py        # Run full test suite
```

---

## Physical Background

### Pauli Transfer Matrix

Every n-qubit linear map E is encoded as a real (4ⁿ × 4ⁿ) matrix:

```
R_αβ = Tr[σ_α E(σ_β)] / 2ⁿ
```

Channel composition becomes matrix multiplication: `R_{E∘F} = R_E R_F`.

### TEM Mitigation Map

The mitigation map M inverts all noise layers:

```
M_0 = Id
M_l = U_l ∘ M_{l-1} ∘ U_l⁻¹ ∘ N_l⁻¹
```

This is built iteratively and stored as an MPO, compressed after each step.

### Mitigated Estimator

```
<O>_mitigated = (1/S) Σ_shots Tr[D_k M†(O)]
```

where D_k are the IC POVM dual operators and S = number of shots.

---

## License

MIT — see LICENSE file.
