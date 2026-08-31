# References

The PDFs live in `papers/`, which is **not tracked by git** (third-party
material, ~29 MB). Fetch them from arXiv as needed.

## Primary

**[1] Scalable tensor-network error mitigation for near-term quantum computing**
S. Filippov, M. Leahy, M. Rossi, G. García-Pérez — [arXiv:2307.11740](https://arxiv.org/abs/2307.11740) (2023)
Local file: `papers/2307.11740v2-2.pdf` (v2)

The main TEM paper; everything in this repo follows it.
- Sec. III / App. G — middle-out recursion `M_l = V_l M_{l-1} V_l^-1 Λ_l^-1`
- App. A — IC-POVM definition, incl. the **tunable** randomized-Pauli POVM
  `Π_{α±}` with basis probabilities `(p_x, p_y, p_z)` and duals
  `D_{α±} = ½(I ± p_α^-1 σ_α)`
- App. B — estimation errors, Eq. (B.3)
- App. D 3 — the per-shot shadow estimator implemented as `sample_xi`
- **Fig. 3** — the target benchmark: `O = Z^⊗10` on 10 qubits, TFIM Trotter
  circuit (h=1, J=0.5236, δt=0.5), SPL noise as a bond-4 MPO, mitigation map
  to bond 400, and `(p_x, p_y, p_z) = (0.001, 0.001, 0.998)` chosen "to adjust
  for the heavy-weight observable of interest"

**[2] Scalability of quantum error mitigation techniques: from utility to advantage**
S. Filippov, S. Maniscalco, G. García-Pérez — [arXiv:2403.13542](https://arxiv.org/abs/2403.13542) (2024)
Local file: `papers/2403.13542v1-3.pdf`

Overhead scaling: TEM `γ ~ e^{εL}` vs PEC `γ ~ e^{2εL}`.

**[3] Simulating dual-unitary circuits with tensor-network error mitigation**
[arXiv:2411.00765](https://arxiv.org/abs/2411.00765) (2024)
Local file: `papers/2411.00765v1.pdf`

Dual-unitary brickwork / kicked-Ising benchmark; single-qubit `X_i` on the light
cone boundary giving the infinite-temperature autocorrelation `C_n(t)`. A
possible next benchmark target.

## Cited but not stored locally

**[4] Tensor network noise characterization for near-term quantum computers**
Mangini et al. — [arXiv:2402.08556](https://arxiv.org/abs/2402.08556) (2024)
Basis for `tem_library_2/tem/characterization.py`.

**[5] Probabilistic error cancellation with sparse Pauli-Lindblad models**
van den Berg et al., Nat. Phys. (2023) — the SPL noise model.
