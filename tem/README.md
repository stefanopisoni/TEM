# `tem` — V0 (under construction)

Tensor-network error mitigation, following Filippov et al.
[arXiv:2307.11740](https://arxiv.org/abs/2307.11740).

This package is being extracted from the two production scripts at the
repository root. **Nothing at the root has been deleted or modified** — the
scripts remain the reference implementation until the extraction is complete,
and `tem/basis.py`, `tem/weights.py`, `tem/b3.py` are currently byte-identical
copies of `ptm.py`, `pauli_weight.py`, `b3_protocol.py`.

No `qibo` dependency. Pure numpy except where `quimb` objects are passed in.

## Present

| module | from | status |
|---|---|---|
| `basis` | `ptm.py` + monolith §4–6 | copy, plus `Representation` |
| `channels` | monolith §3–4 | extracted |
| `circuit` | monolith §1 | extracted |
| `observable` | monolith §2 | extracted |
| `map` | monolith §5, 5b, 5c | extracted |
| `povm` | monolith §7 | extracted |
| `estimator` | monolith §7c | extracted |
| `reference` | `reproduce_fig3_full.py` | extracted |
| `diagnostics` | monolith §9 prints | **structured** |
| `sweep` | monolith §9 | extracted |
| `paper` | `reproduce_fig3_full.py` | published tables + config |
| `plot` | monolith §9 / driver | rewritten |
| `weights` | `pauli_weight.py` | verbatim copy |
| `b3` | `b3_protocol.py` | verbatim copy |
| `compress` | — | **new** |
| `stabiliser` | — | **new** |

`Representation` replaces the monolith's module-level `REPRESENTATION` global.
The basis is now a value (`PTM` / `VEC`), so both can exist in one process —
which is what the vec-vs-ptm cross-check needs, and what a global forbids.

`tem/tests/test_extraction.py` compares **every** extracted primitive against
the function it came from, with the root script as the oracle. All generator
MPOs (forward and inverse, weight-1 and weight-2, at the boundaries and in the
bulk), all gate superoperators and their MPOs, the state and functional MPSs,
the observable MPS, `expect`, both circuit builders, the rate-table parser and
the analytic eigenvalues agree **bit for bit**. The vec-basis builder agrees
with the PTM one to 9e-16 under the similarity transform.

Phase 3 also removed three more globals. `POVM_KIND`/`PAULI_BASIS_PROBS`
became `Frame` objects; `MEM_BUDGET_BYTES` became a `MemoryBudget` policy; and
`exact_sd` no longer rebinds `PI`/`DUAL`/`N_OUTCOMES` — the frame is an
argument, so scanning several frames against one state is an ordinary loop.

`MitigationMap.extend_to()` makes the O(T) Trotter sweep a first-class API
rather than an inlined optimisation, and records `bond_history` / `hit_cap()`
so a sweep can tell truncation from physics programmatically.

### Finding: cutoff, not bond, dominates at depth

The root script defaults to `cutoff=1e-12`; `reproduce_fig3_full.py` uses
`0.0`. With no bond cap active (n=4, depth 8, state bond 16, map bond 256) the
cutoff is the *only* approximation left, and it is not negligible:

| cutoff | \|Tr[rho] − 1\| |
|---|---|
| `1e-12` | 5.1e-07 |
| `1e-15` | 1.3e-10 |
| `0.0` | 2.8e-14 |

At depth 20 the accumulation is correspondingly worse. This is the third of
the four compression axes and it turns out to matter more than the first.

Phase 4 turned the diagnostics from `print()` calls into data. Every
`SweepPoint` carries its own `Checks`, so `p.trustworthy` is queryable and the
flag survives into the cached `.npz` — a sweep can now mark a point as
truncation rather than physics without anyone reading scrollback.

`check_bond` distinguishes *saturated* from *truncated*: on a small system the
exact bond can equal the cap, and `max_bond_possible(n, phys, operator)` is
what stops the warning crying wolf there.

### Worked example

```bash
python3 -m tem.examples.fig3                      # n=4, 2 steps, chi=64
python3 -m tem.examples.fig3 --n 6 --tune-frame --paper-compression
```

Even at n=4 it reproduces the project's headline result: at Trotter step 2 the
paper's Eq. (B.3) protocol reports an overhead of 1.29 while the contracted
exact overhead is 42.3 — a 33x under-report. The ideal arm agrees with a dense,
approximation-free statevector to 3e-16.

### The published configuration

`tem/paper.py` carries the paper's Appendix-O Tables I and II verbatim — 111
rates each — plus the Fig. 3 parameters, the Q=300 x 10^4 protocol and the
Appendix-P compression scheme, as a `PaperConfig` value rather than as edits to
a script header.

The tables are validated against the one number the paper publishes about them:
`gamma_PEC` = exp(2 sum lambda) depends on every one of the 111 rates, so
agreement cannot be accidental. We get **1.1837 / 1.1621** against the quoted
**1.183 / 1.162** — the paper truncates at three decimals rather than rounding.

### The figure

`tem/plot.py` draws Fig. 3b/3c from either a live sweep or a cached `.npz`, so a
figure can be restyled without re-running half an hour of physics. The encoding
is fixed across both panels — **ink = ground truth, blue = what the protocol
reports, orange = unmitigated, muted dashes = theory** — which is what makes the
central result legible: in 3c the blue curve tracks sqrt(gamma_PEC) smoothly
while the ink curve, the same quantity computed exactly, runs away from it.

The two categorical hues are validated (CVD separation, normal-vision floor and
3:1 contrast, light and dark) and are additionally separated by marker shape and
dash, so identity never rests on colour alone. Points the diagnostics flagged
are drawn with a marker and named in the legend, so a truncated run cannot be
mistaken for a physical one when the figure is read months later.
`plot.table()` is the text view of the same record.

```bash
python3 -m tem.examples.reproduce_fig3 --validate      # cheap checks
python3 -m tem.examples.reproduce_fig3 --run           # the paper's 6 points
python3 -m tem.examples.reproduce_fig3 --replot x.npz  # restyle, no physics
```

The full run checkpoints to `*.partial.npz` after every step, and every saved
file carries a `provenance_json` column — commit, dtype, BLAS, frame, protocol,
Q, M, compression — so a cached sweep can still be identified months later.

**The measurement protocol.** The paper fixes Q = 300 configurations of
M = 10^4 shots but never says what is held fixed *inside* a configuration, and
the two readings are different experiments:

| `--protocol` | what a configuration is | distinct basis strings seen |
|---|---|---|
| `conditional` | each drawn configuration contracted exactly, no sampling | Q, contracted not sampled |
| `fixed-basis` | one basis string, held for all M shots | Q |
| `per-shot` | every qubit's basis redrawn per shot; groups are a partition | Q·M |

This matters for the reason Eq. (B.3) is interesting at all: under
`fixed-basis` only Q basis strings are ever drawn, so the x/y-weight tail that
carries the variance is sampled 300 times, not 3×10⁶. The exact contracted
moments are computed at every measured step whatever the protocol, so one run
yields both what Eq. (B.3) reports and what the variance actually is.

```bash
python3 -m tem.examples.reproduce_fig3 --run --steps 20 --measure-steps 1:20 \
        --protocol per-shot --stem fig3_per_shot
```

`--measure-steps` takes `4,8,12`, `1:20` or `every`; omitting it uses the
paper's six points, which is ~3.3× less work than measuring all twenty.
`--frame px,py,pz`, `--q`, `--shots-per-config` and `--chi` override the rest
of the published configuration for convergence studies.

On the cluster, `tem/examples/submit_fig3.slurm` runs the dense checks, then
`--validate`, then the run, then an integrity pass over the saved columns:

```bash
TEM_FIG3_PROTOCOL=per-shot sbatch tem/examples/submit_fig3.slurm
```

### Fig. 4: the stabiliser circuit

The paper's second experiment -- 100 qubits, brick-wall cnots with random
single-qubit Cliffords, depth 0 to 100, one SPL channel per unique cnot layer
at the published effective noise `gamma_bar - 1 = 9.1e-4`.

```
python3 -m tem.tests.test_stabiliser            # dense checks at n = 4
python3 -m tem.examples.fig4 --validate         # the configuration at n = 100
python3 -m tem.examples.fig4 --run --depths 0:100:5 --stem fig4_paper
python3 -m tem.examples.fig4 --map-bond-study   # App. M's map, beside this one
sbatch tem/examples/submit_fig4.slurm           # the same, on the cluster
```

It earns its place because **every quantity has a closed form**, so the
tensor network is checked rather than trusted. A Clifford layer maps a
product Pauli to a product Pauli and SPL noise is diagonal in the Pauli
basis, so `B = M^dag(O_L) = gamma O_L` exactly, with `gamma = prod_l 1/f_l`
and `<O_L>_noisy = 1/gamma`. Over the whole depth-100 sweep the pipeline
agrees with that to `3e-11`, and vec(B) never leaves bond 1.

Which is also why this run takes minutes where the paper reports 63 hours and
100 GB: Appendix M builds `M^dag` standalone, independently of the observable,
and *that* is the object needing bond 700. `--map-bond-study` measures both at
a size where the standalone map is still affordable (n = 8, chi = 256): the
map saturates the cap at depth 2 at ~25 s per layer, the observable route
stays at bond 1 at milliseconds, and the two agree to 1e-13.

The standalone map at the paper's scale is `--route map` (`submit_fig4_map.slurm`
on the cluster): ~130 GB peak and 50-100 min per layer, so depth 100 outlasts a
5-day partition. `--state FILE` makes it resumable -- after every depth the
points, the shot generator and `M^dag` itself (~6 GB at bond 700) are written
there, and a run started on an existing file continues from it, reproducing the
uninterrupted run (shots bit for bit, map-derived values to round-off).

Two truncation lessons came out of it, both now encoded in
`compress.clifford_plan`. MPOs here must use `cutoff = 0`: `M^dag` and
`Lambda^-1` sit within 1e-3 of the identity, so their non-leading singular
values *are* the noise signal and a relative cutoff deletes it. And the MPS
objects must keep a finite cutoff, or they drift up to the cap instead of
truncating back to their true rank of 1.

## Still at the root

`test_tem_mpo_SPL_TN.py` and `reproduce_fig3_full.py` are untouched. The test
suite no longer reads them: the oracle is now `tem/tests/dense.py`, a dense
from-scratch implementation that imports nothing from `tem`. Nothing under
`tem/` — source or tests — depends on anything outside the package.

What the root scripts still hold that the package does not: the unmitigated
arm's direct Z-basis shot error, PEC averaged over trajectories into a plotted
series, and the Fig. 3(a) circuit diagram.

## Tests

```bash
python3 -m tem.tests.run_all     # 9 modules, no pytest required
```

`test_dense` is the one that matters most, and it runs first. Every other
module compares a tensor network with a tensor network, which cannot catch a
shared misconception; `test_dense` propagates density matrices, applies noise
as `rho -> w rho + (1-w) P rho P` one generator at a time, builds the
mitigation map as a `4^n x 4^n` Pauli-basis matrix, and obtains the shadow
moments by enumerating all `K^n` POVM outcomes and summing.

## Why `compress` exists

Truncation is the only approximation in TEM — the noise inverse is analytic and
exact, so every deviation from the exact map enters through an SVD. The two
root scripts truncate differently on **four independent axes**, all hard-coded
at scattered call sites:

| axis | `test_tem_mpo_SPL_TN.py` | `reproduce_fig3_full.py` |
|---|---|---|
| when | post-hoc `.compress()` | fused `apply(compress=True)` |
| `max_bond` | χ=400 for everything | 4 for exact layer/noise MPOs, 400 only for M† |
| `cutoff` | `1e-12` | `0.0` |
| `method` | exact SVD | `rsvd` (paper App. P) |

Measured on random bond-8 phys-4 MPOs at n=8:

- **fused vs post-hoc agree to ≤1.4e-17** at every cap from χ=64 down to χ=4.
  Fused is a *cost* axis — it bounds peak memory by never materialising the
  formal bond-25600 intermediate — not a numerics axis.
- **`rsvd` vs exact SVD differ by 9e-2 – 4e-1** relative at equal `max_bond`,
  with `rsvd` uniformly the less accurate. So the two scripts are **not**
  expected to agree beyond that tolerance, and their disagreeing is not by
  itself evidence of a bug.

`legacy_core()` and `paper_appendix_p()` reproduce each script's scheme exactly,
so moving onto the package is not silently a change of numerics.

```python
from tem import paper_appendix_p
plan = paper_appendix_p(chi=400)
print(plan.summary())          # record this alongside any result
M = plan.map_mpo.apply(factor, M)
plan.state.compress_(rho)
```

## Note on this machine

`RuntimeWarning: divide by zero / overflow encountered in matmul` appears from
`numpy 2.2.6` linked against Apple Accelerate, including inside quimb. It is
benign in the small checks here, but the float64 path diverges at n=10,
chi=400.  Storing the real PTM as complex128 is not a production workaround:
Quimb then draws a complex randomized-SVD trial subspace and the rank-truncated
map need not remain Hermitian.  `PTM` therefore selects float64 on OpenBLAS,
while the full Fig. 3 runner blocks Apple Accelerate and unknown BLAS backends.
Validation still runs on those backends.  A full local Mac run needs a NumPy
environment linked against OpenBLAS; the cluster environment already qualifies.
