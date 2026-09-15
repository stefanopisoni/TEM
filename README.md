# TEM — Tensor-Network Error Mitigation

Implementation and numerical study of Tensor-Network Error Mitigation (TEM)
following Filippov et al., [arXiv:2307.11740](https://arxiv.org/abs/2307.11740).

TEM builds the inverse of a *known* noise channel as a tensor network and
applies it classically to IC-POVM (classical-shadow) measurement data, yielding
unbiased ideal expectation values at a sampling overhead `γ ~ e^{εL}` — a
quadratic improvement over PEC's `e^{2εL}`.

See [REFERENCES.md](REFERENCES.md) for the papers.

## Layout

The repo contains **two independent codebases that do not import each other.**

### `test_tem_mpo_*.py` — the live research line (fully tensor-network)

Nothing of size `2^n` is ever materialised. `ρ` is carried as a phys-4
`vec(ρ)` MPS via qibo → quimb; each sparse Pauli-Lindblad (SPL) generator is an
exact bond-≤2 MPO in Liouville space.

| file | what it is |
|---|---|
| `test_tem_mpo_single_dep.py` | depolarizing noise, dense ρ on the observable's support |
| `test_tem_mpo_SPL.py` | SPL noise, dense reference implementation |
| `test_tem_mpo_SPL_TN.py` | **main artefact** — fully TN pipeline |
| `test_qibo.py` | qibo/qibotn backend scratchpad |

`test_tem_mpo_SPL_TN.py` implements the middle-out recursion
`M_l = V_l M_{l-1} V_l^-1 Λ_l^-1` (inverse via `λ → -λ`, a non-CP
quasi-probability map) and provides:

- **state-side** mitigation (`mitigate_state`)
- **observable-side** `B = M†(A)` by two independent routes — `apply_M_dagger`
  (direct) and `build_M_dag_mpo` (standalone reusable MPO), selected by
  `VEC_B_METHOD`
- `expect_B_rho_tn` — `Tr[Bρ]` as a no-conjugation MPS-MPS contraction
- `sample_xi` — the paper's App. D 3 per-shot estimator: sequential conditional
  IC-POVM sampling off the vec-MPS plus a chain-product `ξ = Tr[B·D_k]`,
  polynomial in `n`

### `tem_library_2/` — earlier general-purpose library

Pure numpy (`Circuit` / `NoiseModel` / PTM / IC-POVM / `TEM` / `TEMPipeline`).
Builds the mitigation map as a **dense 4ⁿ×4ⁿ PTM**, so it is exponential and
practical only to n ≈ 5–6. Superseded by the TN scripts, kept as a reference.

```bash
python3 tem_library_2/tests/test_all.py   # 69/69 pass; pytest not required
```

## Results

`TEM_obs1_N10_L3_chi16_mpo.pdf` — n=10, L=3, χ=16, H = X₀X₁+Z₀Z₁,
10⁶ shots × 10 trials:

| quantity | value |
|---|---|
| ideal (TN) | +0.0074 |
| noisy (TN) | +0.0372 |
| state-side TEM | +0.0088 |
| shadow raw | +0.0336 ± 0.0043 |
| **shadow + TEM** | **+0.0090 ± 0.0062** |

TEM removes the bias; the ~1.4× std ratio is the sampling overhead being paid.

## Environment

Runs in the conda env `qibo_stable`:

```
numpy 2.2.6 · scipy 1.17.1 · matplotlib 3.10.9
quimb 1.13.0 · qibo 0.3.2 · qibotn 0.0.7 · jax 0.10.0
```

`tem_library_2` itself needs only numpy + scipy.

The full randomized-SVD Figure 3 run requires a real `float64` PTM pipeline.
The cluster's OpenBLAS environment provides that path.  The current macOS
`qibo_stable` environment links NumPy against Apple Accelerate, whose float64
tensor path is unstable at n=10, chi=400; the runner therefore permits fast
validation there but blocks the full run.  For a full Mac run, create an
OpenBLAS environment, for example:

```bash
conda create -n tem_openblas -c conda-forge --strict-channel-priority \
  python=3.11 numpy=2.2.6 scipy=1.17.1 matplotlib=3.10.9 quimb=1.13.0 \
  "libblas=*=*openblas"
```

## Docs

`reports-slides/` — LaTeX sources and compiled PDFs:

- `tem_implementation_report.tex` — full walkthrough of the TN pipeline
- `tem_tutorial_slides.tex` — tutorial deck
- `spl_tem_TN_noise.tex` — SPL-as-MPO implementation note
- `tem_pipeline_report.tex` — pipeline overview
- `make_tem_pipeline_doc.py` — builds `tem_pipeline_doc.pdf` with matplotlib
  (no LaTeX needed)

> **Note:** these predate the June 2026 state of `test_tem_mpo_SPL_TN.py`.
> Their "what is missing" lists name the TN inner product and the depth>1
> shadow estimator as open; both are now implemented.
