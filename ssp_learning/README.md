# `ssp_learning` — learning support-sector-preserving noise as an MPO

Independent of `tem/` and of the root scripts: nothing here imports them and
nothing there imports this. It exists to answer one question before that
question costs anything —

> Can the inverse of a correlated, non-Pauli noise channel be *learned* as an
> MPO from the marginals an experiment can actually measure?

Run `python step1_identifiability.py` for the verdict.

---

## 1. Why SSP is the right class to try this on

A channel is **support-sector preserving** when its Pauli transfer matrix
connects only strings with the same support:

```
E_ab = 0   unless   supp(a) = supp(b),     supp(a) = { q : a_q != 0 }
```

so the PTM is block diagonal with one 3^|S| x 3^|S| block per subset S, and
`sum_k C(N,k) 9^k = 10^N` free parameters.

**What it contains.** Every Pauli channel (the diagonal case, i.e. sparse
Pauli–Lindblad). Every single-qubit coherent error, since a 1-qubit unitary
PTM is exactly `1 (+) SO(3)`. Correlated dephasing and crosstalk between any
set of qubits. It is a strictly richer class than the SPL model in production
use, and it is richer in the direction that matters: **off-diagonal blocks**,
i.e. noise that rotates X into Y rather than just damping both.

**What it excludes.** Amplitude damping and everything non-unital — SSP forces
`E_a0 = E_0a = 0`, so every SSP channel is unital. Entangling coherent errors,
which spread support. So this is a model of *dressed, correlated Pauli noise*,
not of all noise. Worth stating plainly in any write-up.

**Three structural facts** make it tractable. All three are asserted by
`ssp.selftest()` against dense linear algebra, and all three pass:

1. **Sector preservation is strictly local in an MPO.** Unlike Pauli-weight
   preservation, it needs no bond quantum number: it suffices that every core
   vanishes unless `(a_q = 0) <-> (b_q = 0)`, i.e. each core is block diagonal
   in the `1 (+) 3` splitting "this site is identity / this site is not". A
   bond-χ SSP MPO therefore has exactly **10 χ² parameters per site**, and at
   χ = 1 it is precisely the product SSP channels. Enforcing the symmetry is
   one mask, `ssp.SSP_MASK` — no symmetric-tensor machinery, no BSTN needed.

2. **Marginalising = projecting the other legs onto (I, I).** The channel
   `E_S = Tr_Sbar . E . (· ⊗ I/2^(N-|S|))` has PTM equal to the *principal
   submatrix* of `E` on strings supported inside `S`; in MPO language, put
   `T_q = A_q[I,I]` on every site outside `S`. This settles the open question
   in `todo.md`: the marginals are automatically CPTP (they are a composition
   of CPTP maps) and automatically PSD if the parent PTM is (a principal
   submatrix of a PSD matrix is PSD). No extra work to keep them physical.

3. **Marginalising commutes with inversion, exactly.** A block-diagonal matrix
   inverts blockwise and the marginal collects whole blocks, so
   `(E_S)^-1 = (E^-1)_S` to machine precision. This is the single strongest
   argument for the class: it is the property that makes SPL learning
   unbiased, and it *survives* the generalisation from diagonal to block
   diagonal. Concretely, "invert the two-body marginals locally, then learn
   the inverse" from the 18 June plan is **not** an approximation — and
   learning `E` and learning `E^-1` are the same problem, so any failure is a
   failure of the ansatz, never of the inversion step.

---

## 2. The finding: pair marginals do not determine the MPO

The naive count is encouraging and wrong. Two-body data is
`1 + 9N + 81 C(N,2) ~ 40 N²` numbers against `~9Nχ²` gauge-reduced
parameters, suggesting χ ~ sqrt(N) is affordable. It is not, because the pair
data is enormously redundant: its rank grows like **N χ**, not N².

Measured exactly (`identify.jacobian_rank`, using the fact that every marginal
is *linear in each core separately*, so Jacobian columns are exact and need no
finite differences):

| probe | result |
|---|---|
| rank of the pair Hankel matrix at each bond cut | **= χ_k exactly**, every χ tested |
| rank of d(2-body data)/d(cores) | `(18χ − 9)·N + O(1)` |
| gauge-reduced parameter count | `9χ²·N + O(1)` |
| **blind directions** | **`9(χ−1)²·(N−2)`, exactly** |

So the bond dimension **is** identified from pair data — model selection is
free — but the cores are not, for any χ ≥ 2. The blind subspace is `9(χ−1)²`
per **bulk** site; the two boundary cores are always determined, which is the
tell that gives the mechanism away:

> Any two-body datum touching site q has its *other* insertion entirely on one
> side of q, so the environment on the opposite side is always the **same
> fixed vector**. Pair data probes a rank-one slice of each bulk core from the
> left and a rank-one slice from the right — `9χ + 9χ − 9` numbers about a
> `9χ²`-parameter object. Equality holds only at χ = 1.

`probe 3` confirms this is not academic. ALS fits the two-body data to `1e-9`
and the learned channel is still wrong, with

```
|| E_est^-1 E_true − Id ||  /  || E_true − Id ||   =   1.04 … 1.22
```

i.e. **mitigating with the pair-learned inverse achieves nothing at all** —
slightly worse than not mitigating. A perfect fit to the data is not evidence.

### The fix, measured

Three-body marginals restore exact identifiability: `deficiency = 0` at every
χ tested, because a third insertion supplies a spanning basis on *both* bonds
of every core.

> **Correction (after the SSP/MPO transcript).** An earlier version of this
> file reported a ceiling at χ = 10, from χ = 11 appearing "blind in 198
> directions". That was an artifact of *my own parameter count*, not a
> property of the data. The transcript's `χ_k ≤ 10^min(k, N−k)` is the point:
> the local active operator space has dimension 10, so at N = 5 the boundary
> bonds cannot exceed 10 and a nominal χ = 11 there is pure
> over-parametrisation. Capping the bonds gives 3168 effective parameters —
> exactly the measured Jacobian rank, deficiency **0**. Three-body data is
> fully identifying at every χ tested, with no ceiling. The cap now lives in
> `ssp.max_bond` and `n_parameters` applies it.

The lesson is methodological: never score a Jacobian rank against an analytic
parameter count without capping the bond dimensions at what the cut can
actually carry.

Probe 5 shows the remaining gap is the **solver**, not the information — and
says two useful things about it. Across nine runs (χ = 2, 3, 4 × cold /
seeded 10% from truth / seeded 1% from truth):

- **The residual becomes a faithful proxy for correctness.** Every run with a
  fit residual below `~1e-7` recovers the channel (error `0.0000`–`0.0018`);
  every run that stalls above it is wrong. There is no low-residual/wrong-channel
  row anywhere — the exact opposite of probe 3, and precisely what
  identifiability buys. At order 3 a bad fit is therefore *detectable without
  knowing the truth*, which is what makes the method usable on real data.
- **Proximity to the truth is not the lever.** The worst failure in the table
  is a seed 1% from the truth (χ = 4: residual `6e-5`, error 151), while two
  cold starts succeed outright. One-site ALS is simply unreliable on an
  exactly-determined objective. The fix is a better *local update* — two-site
  DMRG, which can move bond dimension between sites — not a better
  initialisation.

### Independently derived, and it agrees

The `9(χ−1)²` count is not just numerics. Working the N = 3 case by hand (see
the SSP/MPO transcript) gives the same thing analytically: with
`M_ijk = u_iᵀ B_j v_k`, the pair marginals fix only `B_j v_0` and `u_0ᵀ B_j` —
`2χ − 1` of the `χ²` entries, since the scalar `u_0ᵀ B_j v_0` is counted twice
— so every middle core keeps `χ² − (2χ − 1) = (χ−1)²` invisible directions,
and with 9 non-identity values of `j` the undetermined three-body sector has
`≈ 9(χ−1)²` parameters. At χ = 2, N = 3 that is **9 free numbers in place of
the 729** of a general `T₁₂₃`.

The Jacobian measurement here is the N-site generalisation of exactly that
argument: `9(χ−1)²` per **bulk** core, `(N−2)` of them. The invisible
perturbation is `B_j → B_j + θ_j r sᵀ` with `u_0ᵀ r = 0` and `sᵀ v_0 = 0`,
which is the algebraic form of "the far environment is always the same fixed
vector".

It is also the operator-space instance of a known state-space theorem: MPS
tomography from local RDMs (Cramer *et al.*, Nat. Commun. **1**, 149 (2010);
Baumgratz *et al.*, PRL **111**, 020401 (2013)) needs blocks of `R` sites with
`d^R` large enough for χ. So the answer to "how many bodies do we need" is
settled, not open.

### A useful reframing

In the 10-dimensional local basis `{E₀₀} ∪ {E_pq}`, the whole problem is
**tensor completion**. For N = 3 the coefficient tensor `M_ijk` is
`10 × 10 × 10`; the pair marginals hand you its three coordinate *faces*
`M_ij0`, `M_i0k`, `M_0jk`, and the `9 × 9 × 9` interior is exactly the unknown
three-body sector. "Does a bond-χ MPO determine the higher sectors" is then
"does a TT-rank constraint make that interior uniquely completable from its
faces" — and the answer is no for χ ≥ 2, by `9(χ−1)²` dimensions.

### Does a structured virtual algebra fix it?

The transcript's most promising suggestion is to restrict the *virtual* index:
require every bulk core to be diagonal in a common basis, so that

```
M_ijk = sum_alpha  a_(i alpha) b_(j alpha) c_(k alpha)
```

— a CP / latent-variable decomposition rather than a generic MPO, and the
natural model for a **classical mixture of local noise processes**. The hope
is that an invisible perturbation would now have to be diagonal too, and
generically no diagonal `r sᵀ` meets `u_0ᵀ r = 0`, `sᵀ v_0 = 0`.

Measured (`structure='diag'` in `identify.jacobian_rank`), it *nearly* works:

| ansatz | blind directions from pair data |
|---|---|
| generic bond-χ MPO | `9(χ−1)²·(N−2)` — grows with system size |
| diagonal virtual algebra | **`χ(χ−1)/2` — independent of N** |

At N = 6, χ = 4 that is 324 blind directions versus **6**. But it is *not*
zero, so pairwise faces do **not** fully identify the latent factors, and the
residual does not shrink as more qubits are added. Three-body data closes the
remaining `χ(χ−1)/2` exactly.

(Watch the conditioning: with decaying diagonal transfer matrices the prefix
products underflow and the rank test reports spurious deficiency — at N = 7,
χ = 5 it claimed 124. Normalising the transfer diagonal to 1 restores the
exact `χ(χ−1)/2 = 10`, with a `10¹⁰` spectral gap. Any rank verdict here needs
that check.)

### And the inverse stays cheap

Probe 6: for `E = Id + eps·R` at bond χ, the singular values of `E^-1`
across a bond cut are the χ of `E` followed by a tail decaying by roughly
`eps²` per extra bond. At `eps = 0.15`, bond χ + 2 captures `E^-1` to `1e-8`.
So the representation cost of the inverse is not the obstacle — the
identifiability of the forward model is.

---

## 3. Where this leaves the plan

**Do not** build a DMRG pipeline that learns an MPO from two-body marginals.
It will report success and deliver nothing; probe 3 is that experiment, run to
convergence, at a size where the truth is knowable.

Three viable directions, in the order I would try them:

1. **Move to three-body marginals** (χ ≤ 10). Identifiability is proved and
   the residual is a trustworthy convergence test, so the open problem is
   purely algorithmic: replace one-site ALS with two-site DMRG updates.
   (Do *not* invest in initialisation schemes first — probe 5 shows seeding
   near the truth does not rescue the one-site sweep.) Cost is `729 C(N,3)`
   numbers, still polynomial, and reachable by cycle benchmarking on triples.
   This is the direction that keeps the MPO as the model.

2. **Change the ansatz to a 2-local generator: `E = exp(sum_{i<j} G_ij)`.**
   Sums of SSP generators are SSP and exponentials of block-diagonal matrices
   are block diagonal, so this is exactly SSP by construction. It has `81` free
   parameters per pair, `O(N²)` in total — *matched* to the two-body data
   rather than exponentially beyond it — and `E^-1 = exp(−sum G_ij)` is the
   same object at the same cost, which is precisely what TEM needs and what a
   learned low-rank MPO does not give for free. This is the natural
   generalisation of sparse Pauli–Lindblad from diagonal to block diagonal,
   and the honest reading of probe 2 is that it, not the low-rank MPO, is the
   right learning model. The MPO then re-enters as the *representation* of
   `exp(±G)`, which is what quimb is good at.

   **Caveat, from the transcript and worth stating up front:** the measured
   pair marginal `ε_ij` is *not* `exp(G_ij)`. Marginalising `exp(Σ G)` mixes in
   every other generator through the BCH series, so recovering `{G_ij}` from
   `{ε_ij}` is itself a nonlinear inverse problem — solvable perturbatively in
   the weak-noise regime TEM lives in, but not free.

3. **Constrain the MPO instead of enlarging the data** — translation
   invariance, or few distinct cores. Cheapest to test, least physically
   motivated.

Direction 2 is the recommendation.

---

## 4. What this codebase does **not** do

**Complete positivity is absent.** `random_ssp_channel` builds `E = Id + εR`,
which is exactly SSP, trace preserving, unital and invertible — and *never
checked for CP*. That is fine for identifiability, which is a question about
the parametrisation and not about physicality, but it means one whole half of
the transcript's picture is untested here: that for N = 3, χ = 2 the surviving
freedom is 9 numbers entering the Choi matrix **affinely**,
`J(θ) = J₀ + Σ θ_j J_j`, so CPTP reconstruction is a small SDP feasibility
problem. CPTP will not generically give uniqueness (if some `J(θ₀) ≻ 0` then a
neighbourhood of `θ₀` is also CP), but it does constrain the blind directions
*convexly*, and how much it shrinks them is an open and cheap question — nine
variables. Adding a Choi builder and an SDP feasibility check is the obvious
next increment.

Also absent: the two-site realignment `M = [[c, vec(B)ᵀ], [vec(A), R(D)]]` with
`R(D)_(p,q),(r,s) = D_(pr,qs)`, whose rank is the exact two-site bond dimension
(generically 10). `hankel_ranks` and `bond_spectrum` measure quantities
consistent with it, but the closed form is never used.

## 5. Files

| file | contents |
|---|---|
| `ssp.py` | conventions, SSP mask, random SSP channels, marginals/sector blocks, distances, quimb bridge, `selftest()` |
| `identify.py` | Hankel ranks, exact Jacobian rank, ALS fit, operational error metrics, bond spectra |
| `step1_identifiability.py` | all seven probes above, end to end (~8 min) |

Representation: a channel is a list of cores `A[l, a_out, a_in, r]`, plain
numpy. At the bond dimensions where identifiability is decided (χ ≲ 10) an
explicit list is faster and far clearer than a tensor-network object;
`to_quimb` / `from_quimb` bridge to `quimb.tensor` for the steps where that
stops being true. Conventions follow the orthonormal PTM used in `tem/basis.py`
(`E_ab = tr[σ_a E(σ_b)] / 2^N`), so everything is real and composition is
matrix multiplication.

Environment: `qibo_stable` (see project notes). Runs in float64; the tensors
here are small enough that the Accelerate float64 problem recorded for the
large TN pipeline does not apply, but the spurious `RuntimeWarning`s from
small matmuls do appear and are filtered in the runners.
