# `ssp_learning`: learning support-sector-preserving noise as an MPO

Can a correlated, non-Pauli noise channel, or its inverse, be learned as a
matrix product operator (MPO) from the two-qubit marginals an experiment
measures? This directory answers that question numerically for
support-sector-preserving (SSP) channels. It is independent of `tem/` and of
the root scripts.

A channel is SSP when its Pauli transfer matrix (PTM) connects only Pauli
strings with the same support. The class contains all Pauli channels, all
single-qubit coherent errors and classical mixtures of them; it has `10^N`
parameters. In an MPO the SSP condition is a fixed zero pattern in every core
(10 allowed entries per pair of bond indices).

## Reports

| File | Content |
|---|---|
| `ssp_status.pdf` | Background from first principles, first-round results with unconstrained fits, proof that two-qubit data leave `9(chi-1)^2(N-2)` MPO parameters undetermined. |
| `ssp_plan_review.pdf` | The 18 June plan compared with the implementation; why Steps 1 and 2 are the same problem; complete positivity. |
| `ssp_results.pdf` | Steps 1 and 2 of the revised plan on physical (CPTP) noise: methods, figures, tables. |
| `ssp_protocol.pdf` | The protocol end to end (measure, learn a CPTP model, invert, TEM), its results up to N = 100 and the paper's two circuits, and an assessment: cost, limitations, failure modes. |
| `marginals_explained.pdf` | How the two-qubit marginals are obtained from the MPO, in the standard diagrammatic notation, with worked examples. |

## Code

| Module | Content |
|---|---|
| `ssp.py` | Conventions, SSP MPOs, marginals and two-qubit data, MPO algebra (composition, compression, Newton-Schulz inverse, distances), `quimb` bridge, `selftest()`. |
| `channels.py` | Physical test channels, CPTP by construction: hidden-Markov mixtures of local unital noise, correlated bursts, nearest-neighbour Pauli-Lindblad noise with local rotations, and the general SSP Lindblad family. |
| `identify.py` | Hankel ranks, exact Jacobian and identifiability count, ALS and Gauss-Newton fits, blockwise inversion of the data (route A), error measures. |
| `positivity.py` | Choi matrix, the blind directions of two-qubit data, `cp_repair` (moves a fit along those directions until it is completely positive; dense, N <= 5). |
| `markov_ansatz.py` | Hidden-Markov MPO model, CPTP for every parameter value; multi-start least-squares fit (`DataModel` base class). |
| `lindblad_ansatz.py` | SSP Lindblad model: local rotations and unital dissipators (Kossakowski c >= 0) after correlated nearest-neighbour Pauli dissipators. CPTP for every parameter value; contains Pauli-Lindblad noise with coherent errors. Fitted in channel coordinates; if the optimum is not CPTP, refitted with the constraints as bounds. Closed-form inverse. |
| `run_mismatch.py` | Both CPTP models on noise outside their family: cross-family, correlated rotations (SSP), amplitude damping and ZZ crosstalk (not SSP); exact and shot-noise data with the SSP null test. |
| `pipeline.py` | The protocol: `measure` (two-qubit data, nearest-neighbour or all pairs, in parallel rounds), `learn` (two-pass weighted CPTP fit), `invert` (closed form or Newton-Schulz), `assess`, `bootstrap_eta` (residual noise estimated without the truth), `characterise`. TEM takes the result as `tem.channels.MPOChannel`. |
| `run_protocol.py` | The protocol with TEM: the paper's Fig. 3 circuit at n = 8 and 10, its Fig. 4 circuit at n = 100, learning at N = 10 ... 100, TEM's bond growth with non-Pauli noise. |
| `check_bootstrap.py` | Checks `bootstrap_eta` against the true residual noise (output in `results/bootstrap.txt`). |
| `shots.py` | Step 3 measurement model: two-qubit data estimated from K shots per preparation/measurement setting, sampled exactly from the two-qubit marginals; weights for least squares; `selftest()`. |

## Running

The conda env `qibo_stable` has everything needed (numpy, scipy, matplotlib).

```
python ssp.py                     # self-test, a few seconds
python run_identifiability.py     # Step 0 -> results/step0.json, ~2 min
python run_learning.py            # Steps 1-2 -> results/step12.json, ~4 h on 8 cores (resumes)
python run_learning.py main       # only some groups: main | n5 | scaling | generator
python run_shots.py               # Step 3 -> results/step3.json, ~23 core-h: use the cluster
python run_mismatch.py            # model mismatch -> results/mismatch.json, ~17 core-h: cluster
python make_figures.py            # figures/*.pdf and results/tables.tex
python run_protocol.py            # protocol + TEM -> results/protocol.json, ~25 core-h: cluster
python check_bootstrap.py         # bootstrap check, ~10 min
python make_protocol_figures.py   # figures/protocol_*.pdf, results/table_protocol_*.tex
```

Long runs go to the QRC cluster: `ssp_learning/submit_ssp_learning.slurm`
(usage in its header; `SSP_SCRIPT=run_shots.py` runs Step 3,
`SSP_SCRIPT=run_protocol.py` the protocol, `SSP_GROUPS` selects the groups,
results resume from the JSON file in `$SSP_RUN_DIR`).

**Retired lines (2026-10-20).** The generic bond-chi MPO fitted by ALS, its
positivity repair (`positivity.cp_repair`) and route A of Step 2
(`identify.invert_data` + fit) are not pursued further: two-qubit data do not
determine the generic MPO, the repair needs the dense Choi matrix (N <= 5),
and route A cannot use positivity. The code stays because `ssp_results.pdf`
reports its results (`run_learning.py`, `run_shots.py` at N = 4); new work
uses the CPTP models (`markov_ansatz.py`, `lindblad_ansatz.py`).

`probes_v1.py` is the first-round probe script, kept because `ssp_status.pdf`
reports its output. It uses test channels `E = I + eps R`, which are not
completely positive.

## Conventions

Orthonormal PTM, `E_ab = Tr[sigma_a E(sigma_b)] / 2^N`, so composition is
matrix multiplication. A channel is a list of cores `cores[q]` of shape
`(D_left, 4, 4, D_right)` indexed `[l, a_out, a_in, r]`. Errors are relative to
the size of the noise: `||E_est - E||_F / ||E - I||_F` for a channel and
`eta = ||F E - I||_F / ||E - I||_F` for an estimated inverse `F`.

The Accelerate BLAS in `qibo_stable` prints spurious `RuntimeWarning`s from
small matrix products; the scripts silence them.
