"""Sparse Pauli-Lindblad TEM, fully tensor-network (no dense rho).

rho is kept as vec(rho) MPS (phys leg = 4, bond <= D^2 where D is psi's bond).
Each Lambda_k is a quimb MPO in vec(rho) space (phys leg = 4, bond <= 2 across
its support, bond 1 elsewhere).  Lambda = prod_k Lambda_k is applied as a
layer of MPOs with periodic compression to bound the bond.  Partial trace
becomes a TN contraction with vec(I) on traced sites.  Nothing 2^n x 2^n is
materialised; cost ~ n * (D^2 * bond_MPO * 4)^2.

Cross-checked against the dense reference in test_tem_mpo_SPL.py.
"""

import math
import os
import time

import numpy as np
import matplotlib.pyplot as plt

import quimb.tensor as qtn

import b3_protocol as b3
import pauli_weight as pw
import ptm


# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
NQUBITS = 10

# Which circuit to run.
#   "tfim"  -- paper Fig. 3(a): one-dimensional transverse-field Ising Trotter
#              step.  DEPTH is derived as 4 * N_TROTTER noise-bearing
#              sub-layers (see make_tfim_trotter_layers).
#   "ry_cz" -- the original random-angle RY layer + CZ chain, kept for
#              regression against every earlier result in this repo.
CIRCUIT   = "tfim"          # "tfim" | "ry_cz"
N_TROTTER = 5               # Trotter steps            (tfim only)
TFIM_H, TFIM_J, TFIM_DT = 1.0, 0.5236, 0.5   # paper Fig. 3 caption
RY_CZ_DEPTH = 1             # number of RY+CZ layers   (ry_cz only)
N_SHOTS = 1000000
N_TRIALS = 10
SEED = 42
# Max bond for the vec(rho) MPS during MPO sweeps.  This is the only cost
# knob left in the pipeline, and it is circuit-dependent: the ideal vec(rho)
# bond of the TFIM circuit grows by ~x4 per Trotter step (4, 16, 64, 256 for
# 1..4 steps), so chi = 16 silently destroys anything past step 2.  Watch the
# Tr[rho] diagnostic -- it is 1 for an untruncated state.
# Basis carried on the phys-4 legs.  "ptm" stores an operator by its Pauli
# coefficients (B = sum_P b_P P); "vec" stores it in the Liouville basis
# {|a><b|} with alpha = 2a+b.  Both give identical results -- the change of
# basis is site-local, so every bond structure and every MPS/MPO algorithm
# below is untouched -- but PTM makes the SPL noise diagonal, keeps the whole
# pipeline real, and needs no complex numbers in the inverse noise MPO.
# "vec" is retained as the independent reference the PTM path is checked
# against; see tests_ptm.py and tests_representation.py.
REPRESENTATION = "ptm"                    # "ptm" | "vec"

# Working dtype for the PTM path.  Every PTM object is mathematically real --
# unitary PTMs are real orthogonal, the SPL diagonals are real, and every
# operator carried is Hermitian -- so float64 ought to halve memory and
# roughly double throughput, and it does for the first three Trotter steps.
# It is nevertheless NOT safe on this machine.  numpy 2.2.6 here links Apple
# Accelerate for BLAS/LAPACK, and at n=10, chi=400 the real path diverges
# abruptly inside a noise sweep (Tr[rho] 0.999995 -> 0.038 at one generator,
# bit-identical up to the one before) and then segfaults.  Isolated checks
# exonerate the obvious suspects: np.linalg.svd agrees to 1e-16 between real
# and complex, and quimb's compress is accurate on both random and
# steeply-decaying synthetic MPS.  A segfault is not reachable from this code,
# so the fault is below numpy.  complex128 reproduces the vec pipeline exactly.
# Flip this back to np.float64 only with a different BLAS.
PTM_DTYPE = np.complex128

COMPRESS_BOND = 400

# Peak size allowed for the (shots x bond x bond) intermediates inside the
# shot estimator; both the sampler and eval_xi batch over shots to respect it.
MEM_BUDGET_BYTES = 512 * 1024 ** 2

# Which Form-B route to use to build vec(B) = M^dag(A) for the per-shot
# estimator Tr[D_k · B]:
#   "direct" -- apply M^dag's factors directly to vec(A) (apply_M_dagger).
#               Cheaper, observable-dependent at build time; the bond of
#               vec(B) is governed by the light cone of the specific obs.
#   "mpo"    -- build M^dag as a standalone MPO once (build_M_dag_mpo),
#               then apply it to vec(A).  Heavier per build, but the MPO is
#               obs-agnostic and can be reused if you sweep many observables
#               against the same circuit/noise.
# Both routes feed the same per-shot sampler (`sample_outcomes_tn` +
# `eval_xi`).
VEC_B_METHOD = "mpo"

# The single-depth block below runs the full analysis once at maximum depth:
# both M^dag routes, the state-side map, the two cross-checks and a shot
# estimate.  It is a debugging aid, and its results are the last point of the
# Trotter sweep in section 9, so it is pure duplication for a production run.
SINGLE_DEPTH_DIAGNOSTICS = False

# Single-qubit IC-POVM used for the shots.  "sic" is the symmetric
# tetrahedral frame; "pauli" is the paper's randomised Pauli measurement with
# tunable basis probabilities (p_x, p_y, p_z), which is what makes a
# heavy-weight observable such as Z^{otimes 10} statistically affordable.
# See build_povm_frame below.  Paper Fig. 3 uses (0.001, 0.001, 0.998).
POVM_KIND = "pauli"                       # "sic" | "pauli"
# The paper's Fig. 3 uses (0.001, 0.001, 0.998), matched to the Z-weight of
# O = Z^{otimes 10}.  That is optimal only while B = M^dag(A) stays Z-diagonal,
# which holds at Trotter step 1 and fails immediately after: every x/y factor
# M^dag puts into B is weighted by 1/p_x = 1000.  Scanning the frame with the
# exact variance (exact_xi_moments) on this circuit gives, for the error on
# <O> at S = 3e6:
#     step 2:  (.001,.001,.998) 73.0   (.01,..) 1.2e-2  (.05,.05,.90) 1.8e-3   sic 0.20
#     step 3:  (.001,.001,.998) 3.1e4  (.01,..) 4.7e-1  (.05,.05,.90) 3.6e-3   sic 0.13
# so (0.05, 0.05, 0.90) is the default here -- four orders of magnitude better
# than the paper's value beyond depth 1, and its overhead tracks the
# sqrt(gamma_PEC) scaling law (1.85 vs 1.71 at step 2, 3.71 vs 2.24 at step 3).
PAULI_BASIS_PROBS = (0.001, 0.001, 0.998)  # (p_x, p_y, p_z); must sum to 1
# ^ the frame Fig. 3 of arXiv:2307.11740 uses, held fixed over all its steps.

rng = np.random.default_rng(SEED)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


# ---------------------------------------------------------------------------
# 2. Observable definition
# ---------------------------------------------------------------------------
# A Hermitian observable H = sum_i c_i P_i is declared once here as an
# n-independent list of (coefficient, ((qubit, "I/X/Y/Z"), ...)) tuples; any
# qubit not mentioned in a term is implicitly I.  The helpers below derive
# the support, the dense matrix on that support, the per-Pauli term lists
# for the shadow estimators, and the full-length-n Pauli strings for the
# vec(A) MPS builder -- so swapping observable means editing only this block.
OBSERVABLE_1 = [
    (1.0, ((0, "X"), (1, "X"))),                  # X_0 X_1
    (1.0, ((0, "Z"), (1, "Z"))),                  # Z_0 Z_1
]
OBSERVABLE_LABEL_1 = r"$X_0 X_1 + Z_0 Z_1$"
obs_name_1 = "obs1"

OBSERVABLE_2 = [
    (1.0, ((0, "Z"), (1, "Z"), (2, "Z"), (3 , "Z"), (4, "Z"), 
            (5, "Z"), (6, "Z"), (7, "Z"), (8, "Z"), (9, "Z") )) , # Z^{\otimes 10}
]
OBSERVABLE_LABEL_2 = r"$Z^{\otimes 10}$"
obs_name_2 = "obs2"


OBSERVABLE = OBSERVABLE_2
OBSERVABLE_LABEL = OBSERVABLE_LABEL_2
obs_name = obs_name_2

def obs_support(obs):
    """Sorted tuple of qubit indices touched by any non-I Pauli in `obs`."""
    sites = set()
    for _, term in obs:
        for q, p in term:
            if p != "I":
                sites.add(q)
    return tuple(sorted(sites))


def obs_to_pauli_strings(obs, n):
    """Each term as (coefficient, length-n Pauli string)."""
    out = []
    for c, term in obs:
        s = ["I"] * n
        for q, p in term:
            s[q] = p
        out.append((c, "".join(s)))
    return out


# ---------------------------------------------------------------------------
# 1. Circuits, as lists of layers
# ---------------------------------------------------------------------------
def rx_matrix(theta):
    c, s_ = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s_], [-1j * s_, c]], dtype=complex)


def ry_matrix(theta):
    c, s_ = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s_], [s_, c]], dtype=complex)


def rz_matrix(theta):
    return np.array([[np.exp(-1j * theta / 2), 0],
                     [0, np.exp(1j * theta / 2)]], dtype=complex)


CZ_MATRIX   = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
CNOT_MATRIX = np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1],
                        [0, 0, 1, 0]], dtype=complex)   # control q0, target q1


def even_links(n):
    return [(q, q + 1) for q in range(0, n - 1, 2)]


def odd_links(n):
    return [(q, q + 1) for q in range(1, n - 1, 2)]


def make_ry_cz_layers(n, depth, gens, seed=SEED):
    """Legacy circuit: per layer, a random-angle RY on every qubit followed by
    an ascending CZ chain.  One noise channel `gens` after every layer."""
    rng_c = np.random.default_rng(seed)
    layers = []
    for _ in range(depth):
        angles = rng_c.uniform(0, 2 * np.pi, n)
        ops  = [("1q", q, ry_matrix(a)) for q, a in enumerate(angles)]
        ops += [("2q", q, q + 1, CZ_MATRIX) for q in range(n - 1)]
        layers.append({"ops": ops, "gens": gens, "name": "ry+cz"})
    return layers


def make_tfim_trotter_layers(n, n_steps, h, J, dt, gens_even, gens_odd):
    """Paper Fig. 3(a): one Trotter step of the 1-D transverse-field Ising
    model, as four noise-bearing sub-layers.

    Per Trotter step the caption specifies an R_X(2 h dt) on every qubit plus
    two distinct pairwise ZZ-rotation blocks (even links, then odd links),
    "each consisting of two repeated cnot layers intervened by the unitary
    rotation R_Z(-2 J dt)".  Using the identity

        exp(-i phi Z_c Z_t / 2) = CNOT_{c->t} . RZ(phi)_t . CNOT_{c->t}

    a ZZ block is CNOT-layer, RZ-layer, CNOT-layer.  The caption further says
    each *unique* cnot layer is followed by its own sparse Pauli-Lindblad
    channel -- noise model 1 after every even-link cnot layer, noise model 2
    after every odd-link one.  Splitting the step at those four cnot layers
    gives the layer decomposition below, which is exactly the granularity the
    M_l = V_l M_{l-1} V_l^-1 Lambda_l^-1 recursion needs.

        sub-layer 1:  RX(2h dt) all qubits, CNOT(even)          -> noise 1
        sub-layer 2:  RZ(-2J dt) on even targets, CNOT(even)    -> noise 1
        sub-layer 3:  CNOT(odd)                                 -> noise 2
        sub-layer 4:  RZ(-2J dt) on odd targets, CNOT(odd)      -> noise 2

    The RX layer is placed first within the step (a Trotter ordering choice;
    the caption does not fix it).
    """
    theta_x = 2.0 * h * dt
    phi_z   = -2.0 * J * dt
    ev, od  = even_links(n), odd_links(n)
    layers  = []
    for _ in range(n_steps):
        layers.append({
            "ops": [("1q", q, rx_matrix(theta_x)) for q in range(n)]
                   + [("2q", c, t, CNOT_MATRIX) for c, t in ev],
            "gens": gens_even, "name": "RX + cnot(even)"})
        layers.append({
            "ops": [("1q", t, rz_matrix(phi_z)) for _c, t in ev]
                   + [("2q", c, t, CNOT_MATRIX) for c, t in ev],
            "gens": gens_even, "name": "RZ + cnot(even)"})
        layers.append({
            "ops": [("2q", c, t, CNOT_MATRIX) for c, t in od],
            "gens": gens_odd,  "name": "cnot(odd)"})
        layers.append({
            "ops": [("1q", t, rz_matrix(phi_z)) for _c, t in od]
                   + [("2q", c, t, CNOT_MATRIX) for c, t in od],
            "gens": gens_odd,  "name": "RZ + cnot(odd)"})
    return layers


# ---------------------------------------------------------------------------
# 3. SPL noise model
# ---------------------------------------------------------------------------
# Legacy rates, used only by the ry+cz circuit.
LEGACY_SINGLE_RATES = {"X": 0.015, "Y": 0.015, "Z": 0.020}
LEGACY_DOUBLE_RATE  = 0.025

# Paper Appendix O.  The jump operator sigma_alpha carries the noise map
# exp[lambda_alpha (sigma_alpha . sigma_alpha - .)], i.e. exactly the
# convention used by build_generator_mpo.  For the 10-qubit Trotter example
# the rates are drawn as
#     weight-1 (X_q, Y_q, Z_q on every qubit):        N(0.001,  0.0009)
#     weight-2 (all 9 P(x)Q on every chain edge):     N(0.0004, 0.0006)
# with negative draws reset to zero.  That is 3n + 9(n-1) = 111 generators for
# n = 10, matching the "111 decoherence rates" the paper quotes; the same
# formula gives 1191 for the n = 100 stabiliser example, also as quoted.
# The paper's own tables are not published ("available upon request"), so the
# rates here are an independent draw from the stated distributions: the noise
# is statistically equivalent, not identical.
APPO_SINGLE = (0.001, 0.0009)      # (mean, sd)
APPO_DOUBLE = (0.0004, 0.0006)
PAULI_LETTERS = ("X", "Y", "Z")


def _finalise(gens):
    for g in gens:
        g["w"]   = 0.5 * (1 + np.exp(-2 * g["lambda"]))
        g["eig"] = np.exp(-2 * g["lambda"])
    return gens


def make_spl_generators(n, rng_):
    """Legacy generator set: 3n weight-1 plus one ZZ per edge (39 for n=10)."""
    gens = []
    for q in range(n):
        for P in PAULI_LETTERS:
            r = LEGACY_SINGLE_RATES[P] * rng_.uniform(0.7, 1.3)
            gens.append({"sites": (q,), "paulis": (P,), "lambda": float(r)})
    for q in range(n - 1):
        r = LEGACY_DOUBLE_RATE * rng_.uniform(0.7, 1.3)
        gens.append({"sites": (q, q + 1), "paulis": ("Z", "Z"),
                     "lambda": float(r)})
    return _finalise(gens)


def make_spl_generators_appendixO(n, rng_,
                                  single=APPO_SINGLE, double=APPO_DOUBLE):
    """Full SPL generator set of paper Appendix O: 3n weight-1 generators and
    all 9 two-qubit Paulis on each nearest-neighbour edge."""
    m1, s1 = single
    m2, s2 = double
    gens = []
    for q in range(n):
        for P in PAULI_LETTERS:
            r = max(0.0, float(rng_.normal(m1, s1)))
            gens.append({"sites": (q,), "paulis": (P,), "lambda": r})
    for q in range(n - 1):
        for P in PAULI_LETTERS:
            for Q in PAULI_LETTERS:
                r = max(0.0, float(rng_.normal(m2, s2)))
                gens.append({"sites": (q, q + 1), "paulis": (P, Q),
                             "lambda": r})
    return _finalise(gens)


def gamma_pec(gens):
    """PEC sampling overhead of an SPL channel: each generator contributes
    |w_inv| + |1 - w_inv| = e^{2 lambda}, so gamma = exp(2 sum lambda).
    This is the quantity the paper quotes as 1.183 / 1.162 for its two
    n=10 noise layers."""
    return float(np.exp(2.0 * sum(g["lambda"] for g in gens)))


def spl_eigenvalue(obs_paulis, obs_sites, gens, n):
    """PTM eigenvalue of the SPL channel on the Pauli string defined by
    (obs_paulis, obs_sites): product of e^{-2 lambda_k} over generators k
    that anticommute with this Pauli string."""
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


if CIRCUIT == "tfim":
    # Two independent noise models, one per unique cnot layer (paper Fig. 3
    # caption quotes gamma_PEC = 1.183 and 1.162 for its own draw).
    gens_even = make_spl_generators_appendixO(NQUBITS, rng)
    gens_odd  = make_spl_generators_appendixO(NQUBITS, rng)
    LAYERS = make_tfim_trotter_layers(NQUBITS, N_TROTTER,
                                      TFIM_H, TFIM_J, TFIM_DT,
                                      gens_even, gens_odd)
    generators = gens_even          # for the depth-1 analytic cross-check
    print(f"\nCircuit: TFIM Trotter, {N_TROTTER} step(s) "
          f"-> {len(LAYERS)} noise-bearing sub-layers")
    print(f"  RX angle 2h.dt = {2*TFIM_H*TFIM_DT:+.4f}, "
          f"RZ angle -2J.dt = {-2*TFIM_J*TFIM_DT:+.4f}")
    for _lbl, _g in (("even-link", gens_even), ("odd-link", gens_odd)):
        _n1 = sum(1 for g in _g if len(g["sites"]) == 1)
        _n2 = len(_g) - _n1
        print(f"  SPL {_lbl} noise: {len(_g)} generators "
              f"({_n1} weight-1 + {_n2} weight-2), "
              f"gamma_PEC = {gamma_pec(_g):.4f}")
else:
    generators = make_spl_generators(NQUBITS, rng)
    LAYERS = make_ry_cz_layers(NQUBITS, RY_CZ_DEPTH, generators, seed=SEED)
    n_w1 = sum(1 for g in generators if len(g["sites"]) == 1)
    n_w2 = len(generators) - n_w1
    print(f"\nCircuit: RY+CZ, {RY_CZ_DEPTH} layer(s)")
    print(f"  SPL: {len(generators)} generators "
          f"({n_w1} weight-1 + {n_w2} weight-2 ZZ), "
          f"gamma_PEC = {gamma_pec(generators):.4f}")

DEPTH = len(LAYERS)


# ---------------------------------------------------------------------------
# 4. Build each Lambda_k as a quimb MPO in vec(rho) space
# ---------------------------------------------------------------------------
def pauli_super(P):
    """Single-qubit superoperator P(.)P = P^* (x) P  acting on vec(rho)
    with row-major flattening vec(rho)_{2a+b} = rho_{a,b}."""
    return np.kron(P.conj(), P).astype(complex)  # 4x4


def build_generator_mpo(gen, n, w_override=None):
    """Lambda_k as a MatrixProductOperator with phys=4 per site:
        weight-1: bond 1 throughout (4x4 superoperator on its qubit).
        weight-2: bond 2 across the support, bond 1 elsewhere.
    Edge tensors have shape (r, u, d) on first / (l, u, d) on last;
    middle tensors are (l, r, u, d).  shape='lrud'.

    If w_override is given, use it instead of gen["w"] (used by the
    inverse-noise builder to substitute w -> (1 + e^{+2 lambda})/2).
    """
    if REPRESENTATION == "ptm":
        return build_generator_mpo_ptm(gen, n, w_override)
    sites = gen["sites"]
    paulis = gen["paulis"]
    w = gen["w"] if w_override is None else w_override
    smin, smax = sites[0], sites[-1]
    P_supers = {s: pauli_super(PAULI[p]) for s, p in zip(sites, paulis)}
    I_super = np.eye(4, dtype=complex)

    arrays = []
    for q in range(n):
        is_first = (q == 0)
        is_last = (q == n - 1)
        in_supp = (smin <= q <= smax)

        if not in_supp:
            T = I_super
            if is_first:
                arrays.append(T.reshape(1, 4, 4))            # (r, u, d)
            elif is_last:
                arrays.append(T.reshape(1, 4, 4))            # (l, u, d)
            else:
                arrays.append(T.reshape(1, 1, 4, 4))         # (l, r, u, d)
        elif smin == smax:
            T = w * I_super + (1 - w) * P_supers[smin]
            if is_first:
                arrays.append(T.reshape(1, 4, 4))
            elif is_last:
                arrays.append(T.reshape(1, 4, 4))
            else:
                arrays.append(T.reshape(1, 1, 4, 4))
        else:
            P_local = P_supers.get(q, I_super)
            if q == smin:
                if is_first:
                    arr = np.zeros((2, 4, 4), dtype=complex)
                    arr[0] = np.sqrt(complex(w)) * I_super
                    arr[1] = np.sqrt(complex(1 - w)) * P_local
                else:
                    arr = np.zeros((1, 2, 4, 4), dtype=complex)
                    arr[0, 0] = np.sqrt(complex(w)) * I_super
                    arr[0, 1] = np.sqrt(complex(1 - w)) * P_local
                arrays.append(arr)
            elif q == smax:
                if is_last:
                    arr = np.zeros((2, 4, 4), dtype=complex)
                    arr[0] = np.sqrt(complex(w)) * I_super
                    arr[1] = np.sqrt(complex(1 - w)) * P_local
                else:
                    arr = np.zeros((2, 1, 4, 4), dtype=complex)
                    arr[0, 0] = np.sqrt(complex(w)) * I_super
                    arr[1, 0] = np.sqrt(complex(1 - w)) * P_local
                arrays.append(arr)
            else:
                # Middle of weight >= 3 support (we don't use these here, but
                # included for completeness): rank-2 diagonal pass-through.
                arr = np.zeros((2, 2, 4, 4), dtype=complex)
                arr[0, 0] = I_super
                arr[1, 1] = P_local
                arrays.append(arr)
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def build_generator_mpo_ptm(gen, n, w_override=None):
    """Lambda_k as a phys-4 MPO in the Pauli basis.

    Diagonal here: Lambda_k multiplies a Pauli string by 1 if it commutes with
    P_k and by 2w - 1 if it anticommutes, so the site tensors are
        d[a] = w + (1 - w) prod_q s_q[a_q],
    a sum of two product terms and hence bond 2 across the support.

    The bond-2 split is deliberately ASYMMETRIC -- both scalars sit on the
    left site and the right site carries ones -- where the vec builder splits
    symmetrically as sqrt(w), sqrt(1-w).  For the inverse channel w_inv > 1
    makes 1 - w_inv negative, so the symmetric split needs the square root of
    a negative number and drags the whole pipeline into complex arithmetic.
    Nothing here takes that square root, so forward and inverse are both real.
    """
    sites, paulis = gen["sites"], gen["paulis"]
    w = gen["w"] if w_override is None else w_override
    smin, smax = sites[0], sites[-1]
    sgn = {s: ptm.commutation_signs(ptm.LABELS.index(p))
           for s, p in zip(sites, paulis)}
    I4 = np.eye(4, dtype=PTM_DTYPE)

    arrays = []
    for q in range(n):
        first, last = q == 0, q == n - 1
        if not (smin <= q <= smax):
            T = I4
            arrays.append(T.reshape(1, 4, 4) if first or last
                          else T.reshape(1, 1, 4, 4))
        elif smin == smax:
            T = np.diag(ptm.spl_diagonal(ptm.LABELS.index(paulis[0]), w)
                        ).astype(PTM_DTYPE)
            arrays.append(T.reshape(1, 4, 4) if first or last
                          else T.reshape(1, 1, 4, 4))
        else:
            D = np.diag(sgn.get(q, np.ones(4))).astype(PTM_DTYPE)
            if q == smin:
                # both scalars sit on this site; the far end carries ones
                if first:
                    arr = np.zeros((2, 4, 4), dtype=PTM_DTYPE)   # (r, u, d)
                    arr[0], arr[1] = w * I4, (1.0 - w) * D
                else:
                    arr = np.zeros((1, 2, 4, 4), dtype=PTM_DTYPE)  # (l,r,u,d)
                    arr[0, 0], arr[0, 1] = w * I4, (1.0 - w) * D
                arrays.append(arr)
            elif q == smax:
                arr = (np.zeros((2, 4, 4), dtype=PTM_DTYPE) if last
                       else np.zeros((2, 1, 4, 4), dtype=PTM_DTYPE))
                if last:
                    arr[0], arr[1] = I4, D
                else:
                    arr[0, 0], arr[1, 0] = I4, D
                arrays.append(arr)
            else:
                arr = np.zeros((2, 2, 4, 4), dtype=PTM_DTYPE)
                arr[0, 0], arr[1, 1] = I4, D
                arrays.append(arr)
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def build_inverse_generator_mpo(gen, n):
    """Lambda_k^{-1} in vec(rho) space: same MPO structure but with
        w_inv = (1 + e^{+2 lambda_k}) / 2 = (1 + 1/eig(Lambda_k)) / 2 > 1
    so the PTM eigenvalue on Paulis anticommuting with P_k becomes
    e^{+2 lambda_k}, exactly the inverse of the forward channel.
    Note: 1 - w_inv < 0, so the bond-2 split uses sqrt of a negative
    real (a pure imaginary).  qtn handles this in complex128.
    """
    w_inv = 0.5 * (1.0 + 1.0 / gen["eig"])
    return build_generator_mpo(gen, n, w_override=w_inv)


# ---------------------------------------------------------------------------
# 5. Per-layer pipeline: noise interleaved after each circuit layer
# ---------------------------------------------------------------------------
# The state lives in vec(rho) space from t = 0; gates become super-operators
# (U* (x) U) on the phys-4 legs.  After every (RY + CZ chain) block we apply
# the same SPL MPO sweep used in the single-shot pipeline.
def vec_zero_state_mps(n):
    """|0><0|^{otimes n} as a phys-4 product MPS (bond 1 everywhere).

    In the vec basis that is the coefficient of |0><0|; in PTM it is
    (I + Z)/2, i.e. coefficients (1/2, 0, 0, 1/2)."""
    site = (np.array([0.5, 0, 0, 0.5], dtype=PTM_DTYPE)
            if REPRESENTATION == "ptm"
            else np.array([1, 0, 0, 0], dtype=complex))
    arrays = ([site.reshape(1, 4)]
              + [site.reshape(1, 1, 4)] * (n - 2)
              + [site.reshape(1, 4)])
    return qtn.MatrixProductState(arrays, shape="lrp")


def gate_super_1q(U):
    """1-qubit unitary conjugation as a phys-4 superoperator, 4x4.

    vec:  kron(U, U*), from vec(U rho U†)[2a'+b'] = (U (x) U*) vec(rho).
    ptm:  R[a, b] = Tr[sigma_a U sigma_b U^dag] / 2, real and orthogonal."""
    if REPRESENTATION == "ptm":
        return ptm.super_1q(U).astype(PTM_DTYPE)
    return np.kron(U, U.conj()).astype(complex)


def gate_super_2q(U2):
    """2-qubit unitary super-op in per-site vec(rho) MPS convention.
    The kron formula kron(U, U*) on the 4x4 U groups indices as
    ((a0,a1),(b0,b1)) but MPS phys legs use alpha_q = 2*a_q + b_q,
    i.e. ((a0,b0),(a1,b1)).  Build G directly via einsum.
    Returns G[alpha0', alpha1', alpha0, alpha1], shape (4,4,4,4)."""
    if REPRESENTATION == "ptm":
        return ptm.super_2q(U2).astype(PTM_DTYPE)
    U4 = U2.reshape(2, 2, 2, 2)                       # [a0',a1',a0,a1]
    G = np.einsum('abcd,efgh->aebfcgdh', U4, U4.conj())
    # axes after einsum: (a0',b0',a1',b1',a0,b0,a1,b1)
    return G.reshape(4, 4, 4, 4)                       # (alpha0',alpha1',alpha0,alpha1)


def ry_matrix(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


CZ_MATRIX = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)


# A circuit is a list of layers.  Each layer is
#     {"ops": [...], "gens": [...], "name": str}
# where `ops` is the layer's unitary as an ordered list of gate operations
#     ("1q", q, U)          single-qubit U on qubit q
#     ("2q", q0, q1, U2)    two-qubit U2 on the adjacent pair (q0, q1)
# and `gens` is the SPL generator list for the noise channel that follows it.
# Carrying `gens` per layer is what lets different layers have different noise
# -- the paper's Fig. 3 uses two distinct noise models, one per unique cnot
# layer.

def apply_ops_forward(vec_state, ops, max_bond, cutoff=1e-12):
    """V_l(.) = U_l (.) U_l^+ , applying `ops` in order."""
    for op in ops:
        if op[0] == "1q":
            _, q, U = op
            vec_state.gate_(gate_super_1q(U), where=(q,), contract=True)
        else:
            _, q0, q1, U2 = op
            vec_state.gate_(gate_super_2q(U2), where=(q0, q1),
                            contract="split", max_bond=max_bond, cutoff=cutoff)
    return vec_state


def apply_ops_inverse(vec_state, ops, max_bond, cutoff=1e-12):
    """V_l^{-1}(.) = U_l^+ (.) U_l : `ops` reversed, each gate daggered."""
    for op in reversed(ops):
        if op[0] == "1q":
            _, q, U = op
            vec_state.gate_(gate_super_1q(U.conj().T), where=(q,),
                            contract=True)
        else:
            _, q0, q1, U2 = op
            vec_state.gate_(gate_super_2q(U2.conj().T), where=(q0, q1),
                            contract="split", max_bond=max_bond, cutoff=cutoff)
    return vec_state


def apply_noise_sweep(vec_state, gens, n, max_bond, cutoff=1e-12, inverse=False):
    """Sweep of bond-<=2 MPOs for Lambda (or Lambda^{-1}) over all generators."""
    builder = build_inverse_generator_mpo if inverse else build_generator_mpo
    for g in gens:
        vec_state = builder(g, n).apply(vec_state)
        vec_state.compress(max_bond=max_bond, cutoff=cutoff)
    return vec_state


def run_pipeline(layers, n, max_bond, noiseless=False, cutoff=1e-12):
    """Forward evolution of vec(rho) from |0..0>, layer by layer.
    `noiseless=True` skips every noise sweep, giving the ideal state."""
    vec_state = vec_zero_state_mps(n)
    for L in layers:
        apply_ops_forward(vec_state, L["ops"], max_bond, cutoff)
        if not noiseless:
            vec_state = apply_noise_sweep(vec_state, L["gens"], n,
                                          max_bond, cutoff, inverse=False)
    return vec_state


def mitigate_state(vec_noisy, layers, n, max_bond, cutoff=1e-12):
    """Apply the TEM map M to vec_noisy, returning the mitigated vec(rho).

    M is built iteratively from the recursion
        M_l = V_l . M_{l-1} . V_l^{-1} . Lambda_l^{-1},   M_1 = Lambda_1^{-1}.
    Acting right-to-left on vec_noisy gives the sequence:
        Phase 1 (l = L .. 2):  Lambda_l^{-1}, then V_l^{-1}
        Then:                  Lambda_1^{-1}
        Phase 2 (l = 2 .. L):  V_l
    Per-layer compression keeps the bond bounded by max_bond.
    """
    depth = len(layers)
    state = vec_noisy.copy()

    # Phase 1
    for l in range(depth - 1, 0, -1):
        state = apply_noise_sweep(state, layers[l]["gens"], n,
                                  max_bond, cutoff, inverse=True)
        state = apply_ops_inverse(state, layers[l]["ops"], max_bond, cutoff)
    # M_1 = Lambda_1^{-1}
    state = apply_noise_sweep(state, layers[0]["gens"], n,
                              max_bond, cutoff, inverse=True)

    # Phase 2
    for l in range(1, depth):
        state = apply_ops_forward(state, layers[l]["ops"], max_bond, cutoff)
    return state


# ---------------------------------------------------------------------------
# 5b. Observable-side TEM: apply M^dagger to vec(A) -> vec(B), then estimate
#     Tr[B rho_noisy].  This is the pipeline a hardware experiment uses with
#     shadow tomography: A is mitigated classically once the noise is known, 
#     while the samples come from the physical noisy state.  Mathematically 
#     yields the same scalar as mitigate_state, but it is the right object 
#     to feed into a shadow estimator (we just compute it via TN here for 
#     cross-checking).
# ---------------------------------------------------------------------------
PAULI_VEC = {
    "I": np.array([1, 0, 0,  1], dtype=complex),
    "X": np.array([0, 1, 1,  0], dtype=complex),
    "Y": np.array([0, -1j, 1j, 0], dtype=complex),
    "Z": np.array([1, 0, 0, -1], dtype=complex),
}


def vec_observable_mps(pauli_terms, n):
    """Build vec(A) as a phys-4 MPS for A = sum_i c_i P_i.

    pauli_terms : list of (coeff, length-n string of 'I/X/Y/Z').
    Bond dim = number of terms (no compression yet).
    """
    k = len(pauli_terms)
    # In PTM a Pauli string IS a basis vector, so its coefficient tensor is
    # the indicator of its own label -- no change of basis to apply.
    if REPRESENTATION == "ptm":
        table = {L: np.eye(4)[i] for i, L in enumerate(ptm.LABELS)}
        dt = PTM_DTYPE
    else:
        table, dt = PAULI_VEC, complex
    arrays = []
    for q in range(n):
        if q == 0:
            arr = np.zeros((1, k, 4), dtype=dt)
            for i, (c, ps) in enumerate(pauli_terms):
                arr[0, i, :] = c * table[ps[q]]
        elif q == n - 1:
            arr = np.zeros((k, 1, 4), dtype=dt)
            for i, (_c, ps) in enumerate(pauli_terms):
                arr[i, 0, :] = table[ps[q]]
        else:
            arr = np.zeros((k, k, 4), dtype=dt)
            for i, (_c, ps) in enumerate(pauli_terms):
                arr[i, i, :] = table[ps[q]]
        arrays.append(arr)
    return qtn.MatrixProductState(arrays, shape="lrp")


def apply_M_dagger(vec_obs, layers, n, max_bond, cutoff=1e-12):
    """Apply M^dagger (Heisenberg adjoint of the TEM map) to vec(A) -> vec(B).

    From M_l = V_l . M_{l-1} . V_l^{-1} . Lambda_l^{-1}  with Lambda^dag = Lambda
    and V^dag = V^{-1}, the adjoint recursion is
        M_l^dag = Lambda_l^{-1} . V_l . M_{l-1}^dag . V_l^{-1}.
    Applied right-to-left on vec(A), this gives the factor sequence
        Phase 1: V_L^{-1}, V_{L-1}^{-1}, ..., V_2^{-1}
        Then:    Lambda_1^{-1}
        Phase 2: V_2, Lambda_2^{-1}, V_3, Lambda_3^{-1}, ..., V_L, Lambda_L^{-1}.
    """
    depth = len(layers)
    state = vec_obs.copy()

    # Phase 1: peel all unitaries V_L^{-1} ... V_2^{-1}
    for l in range(depth - 1, 0, -1):
        state = apply_ops_inverse(state, layers[l]["ops"], max_bond, cutoff)
    # Lambda_1^{-1}
    state = apply_noise_sweep(state, layers[0]["gens"], n,
                              max_bond, cutoff, inverse=True)

    # Phase 2: alternate V_l forward, Lambda_l^{-1} for l = 2..L
    for l in range(1, depth):
        state = apply_ops_forward(state, layers[l]["ops"], max_bond, cutoff)
        state = apply_noise_sweep(state, layers[l]["gens"], n,
                                  max_bond, cutoff, inverse=True)
    return state


if SINGLE_DEPTH_DIAGNOSTICS:
    print("\nBuilding ideal and noisy vec-MPS via per-layer pipeline ...")
    vec_ideal = run_pipeline(LAYERS, NQUBITS, COMPRESS_BOND, noiseless=True)
    vec_noisy = run_pipeline(LAYERS, NQUBITS, COMPRESS_BOND, noiseless=False)
    print(f"  ideal  vec MPS max bond = {vec_ideal.max_bond()}")
    print(f"  noisy  vec MPS max bond = {vec_noisy.max_bond()}")

    print("Applying TEM mitigation map M = N^{-1} ...")
    vec_mitig = mitigate_state(vec_noisy, LAYERS, NQUBITS, COMPRESS_BOND)
    print(f"  mitig  vec MPS max bond = {vec_mitig.max_bond()}")

print("Building vec(A) and vec(B = M^dag(A)) for observable-side TEM ...")
OBS_PAULI_TERMS = obs_to_pauli_strings(OBSERVABLE, NQUBITS)
vec_A = vec_observable_mps(OBS_PAULI_TERMS, NQUBITS)
print(f"  vec(A) max bond = {vec_A.max_bond()}")

if SINGLE_DEPTH_DIAGNOSTICS:
    # Method 1 (Form B, direct): apply M^dag's factors to vec(A) on the fly.
    vec_B_direct = apply_M_dagger(vec_A, LAYERS, NQUBITS, COMPRESS_BOND)
    print(f"  Method 1 (direct):    vec(B) max bond = {vec_B_direct.max_bond()}")

# ---------------------------------------------------------------------------
# 5c. Standalone MPO construction of M^dag (paper App. G, middle-out)
# ---------------------------------------------------------------------------
# Alternative to apply_M_dagger: construct M^dag as a single phys-4 (l,r,u,d)
# MPO via the middle-out recursion of Filippov et al. (2307.11740 App. G):
#     M_l^dag = Lambda_l^{-1} ∘ V_l ∘ M_{l-1}^dag ∘ V_l^{-1},
#     M_1^dag = Lambda_1^{-1}.
# Each iteration sandwiches the previous M_{l-1}^dag with V_l on the left and
# V_l^{-1} on the right, then composes Lambda_l^{-1} on the left.  Each layer
# MPO is built from sub-MPO factors and compressed; the final M^dag MPO can
# be applied to vec(A) -- the result must match the direct apply_M_dagger
# output within MPO truncation.

def identity_mpo_phys4(n):
    """Identity superoperator as phys-4 MPO: each site = I_{4x4}, bond 1.
    Basis independent (S I S^-1 = I), but kept real so it does not promote a
    PTM pipeline to complex."""
    I4 = (np.eye(4, dtype=PTM_DTYPE) if REPRESENTATION == "ptm"
          else np.eye(4, dtype=complex))
    arrays = []
    for q in range(n):
        if q == 0 or q == n - 1:
            arrays.append(I4.reshape(1, 4, 4))
        else:
            arrays.append(I4.reshape(1, 1, 4, 4))
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def single_qubit_super_mpo(U, q, n):
    """1q super-op kron(U, U*) on site q, identity elsewhere.  Bond 1."""
    S = gate_super_1q(U)
    I4 = np.eye(4, dtype=S.dtype)
    arrays = []
    for site in range(n):
        T = S if site == q else I4
        if site == 0 or site == n - 1:
            arrays.append(T.reshape(1, 4, 4))
        else:
            arrays.append(T.reshape(1, 1, 4, 4))
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def two_qubit_super_mpo(U2, q, n):
    """2q super-op on (q, q+1) via SVD across the bond.  Bond <= 4 across
    the support, 1 elsewhere."""
    G = gate_super_2q(U2)                              # (u0, u1, d0, d1)
    I4 = (np.eye(4, dtype=PTM_DTYPE) if REPRESENTATION == "ptm"
          else np.eye(4, dtype=complex))
    G_re = G.transpose(0, 2, 1, 3).reshape(16, 16)     # rows (u0,d0), cols (u1,d1)
    Uu, s, Vh = np.linalg.svd(G_re, full_matrices=False)
    chi = int((s > 1e-12).sum())
    Uu, s, Vh = Uu[:, :chi], s[:chi], Vh[:chi, :]
    sqrt_s = np.sqrt(s)
    A_site = (Uu * sqrt_s).reshape(4, 4, chi)          # (u0, d0, r)
    B_site = (sqrt_s[:, None] * Vh).reshape(chi, 4, 4) # (l, u1, d1)
    A_lrud = A_site.transpose(2, 0, 1)                 # (r=chi, u, d)
    arrays = []
    for site in range(n):
        if site == q:
            arrays.append(A_lrud if q == 0 else A_lrud[None, :, :, :])
        elif site == q + 1:
            arrays.append(B_site if site == n - 1
                          else B_site[:, None, :, :])
        elif site == 0 or site == n - 1:
            arrays.append(I4.reshape(1, 4, 4))
        else:
            arrays.append(I4.reshape(1, 1, 4, 4))
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def build_ops_mpo(ops, n, max_bond, cutoff=1e-12, inverse=False):
    """A layer's unitary V_l (or V_l^{-1}) as a single phys-4 MPO."""
    M = identity_mpo_phys4(n)
    seq = list(reversed(ops)) if inverse else list(ops)
    for op in seq:
        if op[0] == "1q":
            _, q, U = op
            Uq = U.conj().T if inverse else U
            M = single_qubit_super_mpo(Uq, q, n).apply(M)
        else:
            _, q0, q1, U2 = op
            Uq = U2.conj().T if inverse else U2
            M = two_qubit_super_mpo(Uq, q0, n).apply(M)
        M.compress(max_bond=max_bond, cutoff=cutoff)
    return M


def build_full_noise_inverse_mpo(gens, n, max_bond, cutoff=1e-12):
    """Lambda^{-1} = prod_k Lambda_k^{-1} as one MPO (compressed)."""
    M = identity_mpo_phys4(n)
    for g in gens:
        M = build_inverse_generator_mpo(g, n).apply(M)
        M.compress(max_bond=max_bond, cutoff=cutoff)
    return M


def extend_M_dag_mpo(M, layers_new, n, max_bond, cutoff=1e-12):
    """Continue the middle-out recursion on an existing M^dag.

        M_l^dag = Lambda_l^{-1} . V_l . M_{l-1}^dag . V_l^{-1}

    The recursion depends only on M_{l-1}^dag and layer l, so extending a
    cached M^dag by a few layers is bit-identical to rebuilding it from
    layer 1 -- compressions included, since the sequence of operations is the
    same (verified: relative difference 0.0).

    This is what makes the Trotter sweep O(T) instead of O(T^2).  The
    recursion already passes through M^dag at every intermediate depth, and
    those are exactly the depths Fig. 3b plots; rebuilding from scratch at
    each plotted step recomputes all of them.  The recursion itself is
    unchanged -- this is about not discarding its intermediate results.
    """
    for L in layers_new:
        Lambda_inv = build_full_noise_inverse_mpo(L["gens"], n,
                                                  max_bond, cutoff)
        V     = build_ops_mpo(L["ops"], n, max_bond, cutoff)
        V_inv = build_ops_mpo(L["ops"], n, max_bond, cutoff, inverse=True)
        M = M.apply(V_inv)
        M.compress(max_bond=max_bond, cutoff=cutoff)
        M = V.apply(M)
        M.compress(max_bond=max_bond, cutoff=cutoff)
        M = Lambda_inv.apply(M)
        M.compress(max_bond=max_bond, cutoff=cutoff)
    return M


def build_M_dag_mpo(layers, n, max_bond, cutoff=1e-12):
    """Middle-out construction of M^dag as a single MPO.

       Recursion (adjoint form of paper Eq. 1):
           M_l^dag = Lambda_l^{-1} . V_l . M_{l-1}^dag . V_l^{-1},
           M_1^dag = Lambda_1^{-1}.
       In quimb, A.apply(B) computes the operator product A . B such that
       (A . B)(psi) = A(B(psi)); we wrap M_{l-1}^dag with V on the left and
       V^{-1} on the right via two successive .apply() calls, then compose
       Lambda_l^{-1} on the left."""
    M = build_full_noise_inverse_mpo(layers[0]["gens"], n, max_bond, cutoff)
    return extend_M_dag_mpo(M, layers[1:], n, max_bond, cutoff)


if SINGLE_DEPTH_DIAGNOSTICS:
    # Method 2 (Form B, MPO): build M^dag as a standalone MPO, then apply to vec(A).
    M_dag_mpo = build_M_dag_mpo(LAYERS, NQUBITS, COMPRESS_BOND)
    vec_B_mpo = M_dag_mpo.apply(vec_A)
    vec_B_mpo.compress(max_bond=COMPRESS_BOND)
    print(f"  Method 2 (MPO build): M_dag MPO bond = {M_dag_mpo.max_bond()}, "
          f"vec(B) bond = {vec_B_mpo.max_bond()}")

    # Pick the production vec_B from VEC_B_METHOD; both feed the same sampler.
    vec_B = vec_B_direct if VEC_B_METHOD == "direct" else vec_B_mpo
    print(f"  Production sampler uses Method '{VEC_B_METHOD}' "
          f"(vec(B) bond = {vec_B.max_bond()})")

# ---------------------------------------------------------------------------
# 6. Scalar extraction from a vec(rho) MPS by TN contraction
# ---------------------------------------------------------------------------
def vec_identity_mps(n):
    """vec(I^{otimes n}) as a phys-4 product MPS (bond 1 everywhere).

    vec(I) = (1, 0, 0, 1) per site in the vec basis; in PTM the identity has
    a single Pauli coefficient, (1, 0, 0, 0).  Contracting this against a rho MPS
    with expect_B_rho_tn gives Tr[rho] -- the truncation diagnostic that used
    to be read off the diagonal of a dense reduced density matrix."""
    site = (np.array([1.0, 0, 0, 0], dtype=PTM_DTYPE)
            if REPRESENTATION == "ptm"
            else np.array([1, 0, 0, 1], dtype=complex))
    return qtn.MatrixProductState(
        [site.reshape(1, 4)] + [site.reshape(1, 1, 4)] * (n - 2)
        + [site.reshape(1, 4)], shape="lrp")


def expect_B_rho_tn(vec_B, vec_rho, n):
    """Tr[B rho] via TN contraction (no dense 2^n materialisation).

    vec: Tr[B rho] = sum_alpha vec(B^T)[alpha] * vec(rho)[alpha], and the
    per-qubit transpose B -> B^T acts on each phys-4 leg as the row/col
    swap a <-> b in alpha = 2a+b, i.e. the permutation [0, 2, 1, 3].
    Permute each phys leg of vec(B), then contract with vec(rho) on the
    matching site indices (no conjugation).  Cost ~ n * (D_B * D_rho)^2 * 4.
    """
    b = vec_B.copy()
    if REPRESENTATION == "vec":
        perm = [0, 2, 1, 3]
        for site in range(n):
            t = b[site]
            phys_ind = b.site_ind(site)
            ax = t.inds.index(phys_ind)
            t.modify(data=np.take(t.data, perm, axis=ax))
    # Make b's internal bonds unique from vec_rho's, then combine.  Phys legs
    # share names ('k{i}') across both MPSs, so combining auto-contracts them.
    site_inds = {b.site_ind(i) for i in range(n)}
    b_inner = [ix for ix in b.ind_map.keys() if ix not in site_inds]
    b.reindex_({ix: ix + "_btr" for ix in b_inner})
    tn = b | vec_rho.copy()
    res = tn ^ all
    val = complex(res.data if isinstance(res, qtn.Tensor) else res)
    # In PTM both operands are coefficient vectors, so the pairing picks up
    # Tr[sigma_a sigma_a] = 2 per site.  No transpose is needed: the Pauli
    # basis is its own dual up to that constant.
    return val * (2.0 ** n) if REPRESENTATION == "ptm" else val


# ---------------------------------------------------------------------------
# 7. Observable, PTM eigenvalues, SIC sampling, shadow estimators
# ---------------------------------------------------------------------------
OBS_SUPPORT = obs_support(OBSERVABLE)

# Every exact reference value below is a TN contraction against the vec(rho)
# MPS -- Tr[A rho] via expect_B_rho_tn -- so nothing of size 4^|support| is
# built.  (The original route reduced rho to a dense 2^k x 2^k matrix on the
# observable's support, which is fine for |supp| = 2 but needs 4^10 entries
# for a global observable such as Z^{otimes 10}.)
vec_I_mps   = vec_identity_mps(NQUBITS)
vec_A_terms = [vec_observable_mps([(1.0, ps)], NQUBITS)
               for _, ps in OBS_PAULI_TERMS]     # bond-1 vec(P_i), coeff 1


def trace_of(vec_rho):
    """Tr[rho] via TN contraction; deviation from 1.0 is truncation error."""
    return expect_B_rho_tn(vec_I_mps, vec_rho, NQUBITS).real


def expect_A(vec_rho):
    """<A> = Tr[A rho] for the full observable A, via TN contraction."""
    return expect_B_rho_tn(vec_A, vec_rho, NQUBITS).real


if SINGLE_DEPTH_DIAGNOSTICS:
    _traces = {"ideal": trace_of(vec_ideal),
               "noisy": trace_of(vec_noisy),
               "mitig": trace_of(vec_mitig)}
    print()
    for _k, _v in _traces.items():
        print(f"Tr[rho] ({_k}): {_v:.6f}")
    _worst = max(abs(_v - 1.0) for _v in _traces.values())
    if _worst > 1e-3:
        print(f"  ** WARNING: Tr[rho] is off by {_worst:.2e}.  COMPRESS_BOND"
              f" = {COMPRESS_BOND} is too small for this circuit and depth;"
              f"\n     every number below is truncation error, not physics."
              f"  Raise COMPRESS_BOND.")

    # Per-term ideal expectations and SPL PTM eigenvalues; cached for the
    # DEPTH=1 sanity check and the 1/ev shadow estimator below.
    per_term_ideal  = [expect_B_rho_tn(vt, vec_ideal, NQUBITS).real
                       for vt in vec_A_terms]
    per_term_spl_ev = [
        spl_eigenvalue("".join(p for _, p in term),
                       tuple(q for q, _ in term), generators, NQUBITS)
        for _, term in OBSERVABLE
    ]

    exp_ideal = expect_A(vec_ideal)
    exp_noisy = expect_A(vec_noisy)
    exp_mitig = expect_A(vec_mitig)

    # TEM map should classically recover <A>_ideal up to truncation error.
    delta_mitig = abs(exp_mitig - exp_ideal)
    print(f"\nTEM-map cross-check (DEPTH={DEPTH}): "
          f"<H>_mitig = {exp_mitig:+.6f}, <H>_ideal = {exp_ideal:+.6f}, "
          f"|delta| = {delta_mitig:.2e}")

    # Observable-side cross-check: Tr[B rho_noisy] with B = M^dag(A) must equal
    # the state-side Tr[A rho_mitig] up to MPO truncation error in computing B.
    # Computed via TN inner product (per-leg [0,2,1,3] swap on vec(B), then
    # no-conjugation MPS-MPS contraction with vec(rho_noisy)).
    # Obs-side: compute <H>_obs via BOTH builds of vec(B), report side by side.
    exp_obs_direct = expect_B_rho_tn(vec_B_direct, vec_noisy, NQUBITS).real
    exp_obs_mpo    = expect_B_rho_tn(vec_B_mpo,    vec_noisy, NQUBITS).real
    delta_methods  = abs(exp_obs_direct - exp_obs_mpo)
    exp_obs_side   = exp_obs_direct if VEC_B_METHOD == "direct" else exp_obs_mpo
    delta_obs      = abs(exp_obs_side - exp_mitig)
    print(f"Obs-side cross-check (DEPTH={DEPTH}):")
    print(f"  Method 1 (direct):  <H>_obs = {exp_obs_direct:+.6f}, "
          f"|delta vs <H>_state| = {abs(exp_obs_direct - exp_mitig):.2e}")
    print(f"  Method 2 (MPO):     <H>_obs = {exp_obs_mpo:+.6f}, "
          f"|delta vs <H>_state| = {abs(exp_obs_mpo - exp_mitig):.2e}")
    print(f"  Method 1 vs Method 2: |delta| = {delta_methods:.2e}")
    print(f"  -> production uses '{VEC_B_METHOD}': <H>_obs = {exp_obs_side:+.6f}")


    predicted_noisy = sum(ev * c * e_id for (c, _), ev, e_id
                          in zip(OBSERVABLE, per_term_spl_ev, per_term_ideal))

# --- Single-qubit IC-POVM frame -------------------------------------------
# Two frames are available, selected by POVM_KIND at the top of the file.
#
# "sic"    Tetrahedral SIC-POVM, 4 rank-1 effects PI_k = (I + n_k.sigma)/4
#          with duals D_k = 6 PI_k - I.  Symmetric: every Pauli direction is
#          measured equally well, so the per-qubit second moment
#          E_k[(Tr[D_k sigma_a])^2] = 3 for every a.  A weight-w Pauli
#          therefore costs 3^w in variance -- 3^10 = 59049 for Z^{otimes 10}.
#
# "pauli"  Randomised Pauli measurement, paper Appendix A Eqs. (A.2)-(A.4):
#              PI_{a,+-} = p_a |a,+->< a,+-|,   a in {x, y, z}
#              D_{a,+-}  = (I +- sigma_a / p_a) / 2
#          Informationally complete for any p_a > 0, so TEM stays unbiased,
#          but the variance is now *tunable*: the per-qubit second moment for
#          an observable factor sigma_a is 1/p_a.  Biasing the basis choice
#          towards the observable's own basis is how the paper makes the
#          weight-10 observable of its Fig. 3 affordable -- it uses
#          (p_x, p_y, p_z) = (0.001, 0.001, 0.998), giving 1/p_z^10 = 1.02
#          instead of 3^10.
#
# The price is symmetric: a sigma_x factor then costs 1/p_x = 1000.  The
# frame must be matched to where the *back-propagated* observable
# B = M^dag(A) actually has weight, which at DEPTH > 1 is not the same place
# as A -- see the per-frame diagnostics printed below.

def build_povm_frame(kind, basis_probs):
    """Return (effects, duals) for the chosen single-qubit IC-POVM.

    effects[k], duals[k] are 2x2 complex; k indexes outcomes (4 for "sic",
    6 for "pauli")."""
    if kind == "sic":
        dirs = np.array([
            [0, 0, 1],
            [2 * np.sqrt(2) / 3, 0, -1 / 3],
            [-np.sqrt(2) / 3,  np.sqrt(6) / 3, -1 / 3],
            [-np.sqrt(2) / 3, -np.sqrt(6) / 3, -1 / 3],
        ])
        eff = np.array([(I2 + v[0] * X + v[1] * Y + v[2] * Z) / 4 for v in dirs])
        dua = np.array([6 * Pk - I2 for Pk in eff])
        return eff, dua

    if kind == "pauli":
        px, py, pz = basis_probs
        if not np.isclose(px + py + pz, 1.0):
            raise ValueError(f"basis probs must sum to 1, got {px+py+pz}")
        if min(px, py, pz) <= 0.0:
            raise ValueError("every basis prob must be > 0 for IC")
        eff, dua = [], []
        for sigma, pa in ((X, px), (Y, py), (Z, pz)):
            w, v = np.linalg.eigh(sigma)            # w = [-1, +1]
            for col, sgn in ((1, +1.0), (0, -1.0)):
                ket = v[:, col]
                eff.append(pa * np.outer(ket, ket.conj()))
                dua.append(0.5 * (I2 + sgn * sigma / pa))
        return np.array(eff), np.array(dua)

    raise ValueError(f"unknown POVM_KIND {kind!r}; use 'sic' or 'pauli'")


PI, DUAL = build_povm_frame(POVM_KIND, PAULI_BASIS_PROBS)
N_OUTCOMES = len(PI)

# Frame sanity: completeness sum_k PI_k = I, and the linear-inversion
# (frame) condition rho = sum_k Tr[rho PI_k] D_k on a random qubit state.
assert np.allclose(PI.sum(axis=0), I2), "POVM effects do not sum to I"
_rt = np.array([[0.6, 0.2 - 0.3j], [0.2 + 0.3j, 0.4]], dtype=complex)
_rec = sum(np.trace(PI[k] @ _rt) * DUAL[k] for k in range(N_OUTCOMES))
assert np.allclose(_rec, _rt, atol=1e-12), "duals fail the frame condition"

# Per-qubit second moment E_k[(Tr[D_k sigma_a])^2] at the maximally mixed
# state: the factor by which each sigma_a in a Pauli term multiplies the
# shadow variance.  This is what makes or breaks a heavy-weight observable.
_mom = {}
for _nm, _sig in (("X", X), ("Y", Y), ("Z", Z)):
    _mom[_nm] = float(sum(np.trace(PI[k] @ (I2 / 2)).real
                          * np.trace(DUAL[k] @ _sig).real ** 2
                          for k in range(N_OUTCOMES)))
print(f"\nIC-POVM frame: {POVM_KIND!r} with {N_OUTCOMES} outcomes"
      + (f", (p_x, p_y, p_z) = {PAULI_BASIS_PROBS}" if POVM_KIND == "pauli" else ""))
print("  per-qubit variance factor per Pauli letter: "
      + ", ".join(f"{k}={v:.4g}" for k, v in _mom.items()))
_pred = 1.0
for _c, _ps in OBS_PAULI_TERMS:
    _t = 1.0
    for _ch in _ps:
        if _ch != "I":
            _t *= _mom[_ch]
    _pred = max(_pred, _t)
print(f"  => predicted shadow norm, heaviest term of A: {np.sqrt(_pred):.4g}"
      f"   [governs the RAW arm]")
print("     NB this is computed from A.  The MITIGATED arm's variance is set by"
      "\n     B = M^dag(A), which at DEPTH > 1 carries Pauli weight A does not"
      "\n     -- compare against the empirical shadow norms reported below.")

# ---------------------------------------------------------------------------
# 7c. Paper-style per-shot TN shadow estimator (Appendix D 3 of 2307.11740)
# ---------------------------------------------------------------------------
# For each shot s, IC-POVM outcome k(s) = (k_0,...,k_{n-1}) is drawn from the
# joint P(k) = Tr[(⊗_q PI[k_q]) rho_noisy]; the dual snapshot D_{k(s)} is the
# bond-1 product ⊗_q DUAL[k_q]; the per-shot scalar ξ(s) = Tr[B · D_{k(s)}].
# The estimator (1/S) Σ_s ξ(s) is the paper's eq. (D.4).
#
# Implementation is fully polynomial in n -- no 4^n materialisation:
#   - Outcomes are sampled by sequential conditional sampling from vec(rho):
#     sweep left-to-right; at site q the conditional P(k_q | k_0,...,k_{q-1})
#     is a 4-way evaluation of the partial contraction (left history × site
#     tensor with vec(PI[k])^* × right environment with vec(I) marginalised).
#     Cost per shot ~ n * D_rho^2 * 4.
#   - ξ(s) is the chain product over sites of vec(B)^T tensors contracted
#     with vec(DUAL[k_q]) -- same Step-1 inner product (expect_B_rho_tn) on
#     a bond-1 vec(D_k) product MPS, written directly in numpy for speed.
#     Cost per shot ~ n * D_B^2 * 4.
# Both kernels reuse pre-computed per-site numpy arrays built once.

def mps_to_lrp_arrays(mps, n):
    """Extract per-site MPS tensors as (l, r, p) numpy arrays.  Handles two
    boundary conventions: tensors built with an explicit dim-1 left/right
    bond (as in vec_observable_mps) and tensors with only the open bond
    (as in vec_zero_state_mps).  Any trivial dim-1 leftover bond is folded
    into the produced l/r axis; missing bonds are inserted as a new dim-1
    axis."""
    arrays = []
    for q in range(n):
        t = mps[q]
        phys = mps.site_ind(q)
        non_phys = [ix for ix in t.inds if ix != phys]
        right = left = None
        if q < n - 1:
            common = set(non_phys) & set(mps[q + 1].inds)
            if common:
                right = next(iter(common))
        if q > 0:
            common = set(non_phys) & set(mps[q - 1].inds)
            if common:
                left = next(iter(common))
        trivial = [ix for ix in non_phys if ix != right and ix != left]
        # Promote a trivial dim-1 axis at the boundary into the missing side.
        if left is None and q == 0 and trivial:
            left = trivial.pop(0)
        if right is None and q == n - 1 and trivial:
            right = trivial.pop(0)
        order = ([left] if left is not None else []) + \
                ([right] if right is not None else []) + [phys]
        # Any further leftover trivial indices (shouldn't happen for an MPS)
        # would go in front and get squeezed out.
        order = trivial + order
        data = t.transpose(*order).data
        for _ in trivial:
            data = data[0]
        if left is None:
            data = data[None, ...]
        if right is None:
            data = data[:, None, :]
        arrays.append(np.asarray(data, dtype=complex))
    return arrays


def build_povm_sampler(vec_rho, n):
    """Pre-process vec(rho) for sequential IC-POVM outcome sampling.
    Returns (A_pi, R) where A_pi[q] has shape (n_out, l_q, r_q) — vec(rho)[q]
    with phys leg contracted onto vec(PI[k])^* for each k — and R[q] has
    shape (l_q,) — the right environment with vec(I) marginalised on
    sites q..n-1.  Pre-computed once, used per shot."""
    # The effect enters as a trace functional, not a coefficient vector:
    # p(k) = Tr[rho PI_k] factorises per site, and using Tr[sigma_a PI] (which
    # is twice the PTM coefficient) absorbs the per-site factor 2 so no global
    # 2^n is left over.  In the vec basis the same role is played by
    # vec(PI)^*, since Tr[PI^dag rho] = Tr[PI rho] for Hermitian PI.
    if REPRESENTATION == "ptm":
        vec_I = ptm.covector(np.eye(2, dtype=complex))       # (2, 0, 0, 0)
        PI_conj = np.stack([ptm.covector(PI[k]) for k in range(N_OUTCOMES)])
    else:
        vec_I = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex)
        PI_conj = np.stack([PI[k].ravel().conj()
                            for k in range(N_OUTCOMES)])   # (n_out, 4)
    arrays = mps_to_lrp_arrays(vec_rho, n)
    A_pi = [np.einsum('lrp,kp->klr', A, PI_conj) for A in arrays]
    A_I = [np.einsum('lrp,p->lr', A, vec_I) for A in arrays]
    R = [None] * (n + 1)
    R[n] = np.ones(1, dtype=complex)
    for q in range(n - 1, -1, -1):
        R[q] = A_I[q] @ R[q + 1]
    return A_pi, R


def build_xi_kernel(vec_B, n):
    """Pre-process vec(B) for per-shot ξ_k = Tr[B · D_k] evaluation.
    Returns BT_dual[q] of shape (4, l_q, r_q) — vec(B)[q] with its phys
    leg first permuted by [0,2,1,3] (the per-qubit transpose B → B^T from
    Step 1) and then contracted with vec(DUAL[k]) for each k.
    Per-shot ξ_k(s) = chain-product of BT_dual[q][k_q(s)]."""
    # Same duality as in build_povm_sampler: the dual snapshot is a trace
    # functional.  In PTM that removes the transpose entirely -- the Pauli
    # basis is self-dual up to the per-site factor 2 that covector() carries.
    if REPRESENTATION == "ptm":
        M = np.stack([ptm.covector(DUAL[k]) for k in range(N_OUTCOMES)])
    else:
        perm = np.array([0, 2, 1, 3])
        DUAL_vec = np.stack([DUAL[k].ravel()
                             for k in range(N_OUTCOMES)])  # (n_out, 4)
        M = DUAL_vec[:, perm]                      # M[k, beta] = vec(D_k)[perm[beta]]
    arrays = mps_to_lrp_arrays(vec_B, n)
    return [np.einsum('lrp,kp->klr', A, M) for A in arrays]


def exact_xi_moments(A_pi, BT_dual, n):
    """Exact E[xi] and E[xi^2] of the per-shot estimator, by TN contraction.

    The per-shot scalar is xi_k = Tr[B D_k] and the outcome probability is
    p(k) = Tr[rho PI_k]; both factorise over sites, with the per-site, per-
    outcome factors being exactly the arrays the sampler and the xi-kernel
    already precompute -- A_pi[q][k] and BT_dual[q][k].  Hence

        E[xi]   = sum_k p(k) xi_k       -> vec(rho) with ONE copy of vec(B)
        E[xi^2] = sum_k p(k) xi_k^2     -> vec(rho) with TWO copies of vec(B)

    contracted left to right, summing the outcome index at each site.  Keeping
    k explicit (N_OUTCOMES values) avoids ever forming the joint (4,4,4)
    site tensor densely.

    This replaces sampling the variance.  Under a strongly biased Pauli frame
    sum(xi^2) is dominated by a handful of rare high-weight shots, so the
    sampled variance needs impractically many shots to converge; this is exact.

    E[xi] must equal Tr[B rho] by the frame condition sum_k p(k) D_k = rho,
    which is a free correctness check on the whole construction.

    Cost ~ n * N_OUTCOMES * D_rho * D_B^2 * max(D_rho, D_B).
    Returns (E[xi], E[xi^2]) as complex.
    """
    K = A_pi[0].shape[0]
    E1 = np.ones((1, 1), dtype=complex)        # (l_rho, l_B)
    E2 = np.ones((1, 1, 1), dtype=complex)     # (l_rho, l_B1, l_B2)
    for q in range(n):
        Ap, Bp = A_pi[q], BT_dual[q]           # (K, l, r) each
        acc1 = np.zeros((Ap.shape[2], Bp.shape[2]), dtype=complex)
        acc2 = np.zeros((Ap.shape[2], Bp.shape[2], Bp.shape[2]), dtype=complex)
        for k in range(K):
            a, b = Ap[k], Bp[k]
            t1 = np.tensordot(E1, a, axes=([0], [0]))       # (l_B, r_rho)
            acc1 += np.tensordot(t1, b, axes=([0], [0]))    # (r_rho, r_B)
            t2 = np.tensordot(E2, a, axes=([0], [0]))       # (l_B1, l_B2, r_rho)
            t2 = np.tensordot(t2, b, axes=([0], [0]))       # (l_B2, r_rho, r_B1)
            acc2 += np.tensordot(t2, b, axes=([0], [0]))    # (r_rho, r_B1, r_B2)
        E1, E2 = acc1, acc2
    return complex(E1[0, 0]), complex(E2[0, 0, 0])


def sample_outcomes_tn(A_pi, R, n, n_shots, rng):
    """Sequential conditional IC-POVM sampling off the vec(rho) MPS.

    Sweeps left to right; at site q the conditional P(k_q | k_0..k_{q-1}) is a
    4-way evaluation of (left history) x (site tensor contracted with
    vec(PI[k])^*) x (right environment with vec(I) marginalised).
    Returns an int array of shape (n_shots, n).
    Cost per trial: O(n · n_shots · D^2 · 4)."""
    bond_sq = max(a.shape[1] * a.shape[2] for a in A_pi)
    chunk = _shot_chunk(bond_sq * N_OUTCOMES)
    if chunk < n_shots:                    # batch, same stream semantics
        return np.concatenate([
            sample_outcomes_tn(A_pi, R, n, min(chunk, n_shots - a), rng)
            for a in range(0, n_shots, chunk)], axis=0)

    # Left environments for all shots, initially all 1.
    L = np.ones((n_shots, 1), dtype=complex)
    ks = np.empty((n_shots, n), dtype=np.int8)
    for q in range(n):
        # tmp[s, k, r] = sum_l L[s, l] · A_pi[q][k, l, r]
        tmp = np.einsum('sl,klr->skr', L, A_pi[q])              # (S, 4, r_q)
        # unnormalised conditional probs[s, k] = sum_r tmp[s, k, r] · R[q+1][r]
        probs = (tmp @ R[q + 1]).real                           # (S, 4)
        probs = np.clip(probs, 0.0, None)
        sums = probs.sum(axis=1, keepdims=True)
        probs = np.where(sums > 0.0, probs / sums,
                         np.full_like(probs, 1.0 / probs.shape[1]))
        # Inverse-CDF sampling, per row.
        cum = probs.cumsum(axis=1)
        u = rng.random(n_shots) * cum[:, -1]
        k_q = (cum > u[:, None]).argmax(axis=1).astype(np.int8)
        ks[:, q] = k_q
        # Update L: L[s, :] = tmp[s, k_q[s], :]
        L = tmp[np.arange(n_shots), k_q, :]
    return ks


def _shot_chunk(bond_sq, budget_bytes=None):
    """Shots per batch so that a (chunk, D, D) complex intermediate stays
    inside the memory budget.  Resolved at call time, not at def time, so
    MEM_BUDGET_BYTES can be changed at runtime."""
    if budget_bytes is None:
        budget_bytes = MEM_BUDGET_BYTES
    return max(1, int(budget_bytes / (16.0 * max(bond_sq, 1))))


def eval_xi(BT_dual, ks):
    """Per-shot scalar ξ(s) = Tr[O · D_{k(s)}] for the operator whose ξ-kernel
    is `BT_dual`, evaluated on an *existing* outcome set `ks`.

    Keeping this separate from the sampler is what lets a single shot set be
    post-processed against several operators -- the raw observable A and the
    TEM-mitigated B = M^dag(A) -- which is exactly what a hardware experiment
    does: one IC-POVM dataset, several classical post-processings.
    Cost: O(n · n_shots · D^2).

    Batched over shots: the per-site gather BT_dual[q][ks[:, q]] has shape
    (n_shots, l_q, r_q), which at bond 400 is ~2.6 GB per 10^4 shots.  Without
    batching a 10^6-shot run at that bond needs hundreds of GB."""
    n_shots, n = ks.shape
    bond_sq = max(k.shape[1] * k.shape[2] for k in BT_dual)
    chunk = _shot_chunk(bond_sq)
    out = np.empty(n_shots, dtype=float)
    for a in range(0, n_shots, chunk):
        b = min(a + chunk, n_shots)
        xi_L = np.ones((b - a, 1), dtype=complex)
        for q in range(n):
            M = BT_dual[q][ks[a:b, q]]                          # (chunk, l, r)
            xi_L = np.einsum('sl,slr->sr', xi_L, M)
        out[a:b] = xi_L.squeeze(axis=1).real
    return out


if SINGLE_DEPTH_DIAGNOSTICS:
    print("\nPaper-style per-shot TN shadow (polynomial-cost sequential MPS "
          "sampling) ...")
    A_pi, R_env = build_povm_sampler(vec_noisy, NQUBITS)
    BT_dual_B = build_xi_kernel(vec_B, NQUBITS)   # mitigated:  B = M^dag(A)
    BT_dual_A = build_xi_kernel(vec_A, NQUBITS)   # raw:        A itself
    print(f"  Pre-computed sampler arrays (vec_rho bond <= {vec_noisy.max_bond()},"
          f" vec_B bond <= {vec_B.max_bond()},"
          f" vec_A bond <= {vec_A.max_bond()}).")

    # One shot set per trial, post-processed twice: against vec(A) for the raw
    # (unmitigated) estimate and against vec(B) for the TEM-mitigated one.  Both
    # arms therefore see identical shots, which is both what a hardware run does
    # and what makes their difference a paired comparison.
    paper_estimates = np.empty(N_TRIALS)
    raw_estimates   = np.empty(N_TRIALS)
    last_xi_shots = last_xi_raw = None
    for t in range(N_TRIALS):
        ks_t          = sample_outcomes_tn(A_pi, R_env, NQUBITS, N_SHOTS, rng)
        last_xi_raw   = eval_xi(BT_dual_A, ks_t)
        last_xi_shots = eval_xi(BT_dual_B, ks_t)
        raw_estimates[t]   = last_xi_raw.mean()
        paper_estimates[t] = last_xi_shots.mean()
    paper_mean, paper_std = paper_estimates.mean(), paper_estimates.std(ddof=1)
    raw_mean,   raw_std   = raw_estimates.mean(),   raw_estimates.std(ddof=1)
    print(f"TN shadow estimators ({N_TRIALS} trials x {N_SHOTS} shots, shared shots):")
    print(f"  <H>_raw   = {raw_mean:+.6f} +/- {raw_std:.4f}    "
          f"bias = {raw_mean - exp_ideal:+.4f}    "
          f"(target exp_noisy = {exp_noisy:+.6f})")
    print(f"  <H>_paper = {paper_mean:+.6f} +/- {paper_std:.4f}    "
          f"bias = {paper_mean - exp_ideal:+.4f}    "
          f"(target exp_obs_side = {exp_obs_side:+.6f})")

    # Empirical per-shot shadow norms from the actual shots (paper's measurement-
    # overhead diagnostic, Appendix K).  Their ratio is the sampling overhead
    # gamma that TEM pays for unbiasedness.
    emp_shadow_norm     = last_xi_shots.std(ddof=1)
    emp_shadow_norm_raw = last_xi_raw.std(ddof=1)
    print(f"  empirical shadow norm sqrt(Var[xi]):  raw = {emp_shadow_norm_raw:.4f}, "
          f"TEM = {emp_shadow_norm:.4f}")
    print(f"  => per-trial std on mean = {emp_shadow_norm / np.sqrt(N_SHOTS):.4f}  "
          f"(observed across trials: {paper_std:.4f})")
    if emp_shadow_norm_raw > 0:
        print(f"  => measurement overhead gamma = "
              f"{emp_shadow_norm / emp_shadow_norm_raw:.3f}")

# ---------------------------------------------------------------------------
# 8. Output and plot
# ---------------------------------------------------------------------------
if SINGLE_DEPTH_DIAGNOSTICS:
    print("\n" + "=" * 70)
    print(f"  <H = {OBSERVABLE_LABEL}>   (TN-only SPL TEM, "
          f"compress bond <= {COMPRESS_BOND})")
    print("=" * 70)
    per_term_str = ", ".join(
        f"<{ps[min(OBS_SUPPORT):max(OBS_SUPPORT)+1]}>={e:+.4f}"
        for (_, ps), e in zip(OBS_PAULI_TERMS, per_term_ideal))
    print(f"  ideal           : {exp_ideal:+.6f}    ({per_term_str})")
    print(f"  noisy (vec MPS) : {exp_noisy:+.6f}    bias = {exp_noisy - exp_ideal:+.4f}")
    print(f"  TEM (M-map TN)  : {exp_mitig:+.6f}    bias = {exp_mitig - exp_ideal:+.4f}")
    print(f"  shadow raw      : {raw_mean:+.6f} +/- {raw_std:.4f}    "
          f"bias = {raw_mean - exp_ideal:+.4f}")
    print(f"  shadow + B (TN) : {paper_mean:+.6f} +/- {paper_std:.4f}    "
          f"bias = {paper_mean - exp_ideal:+.4f}    [paper Appendix D 3]")
    print("=" * 70)
    print(f"  PTM cross-check (DEPTH=1 noise): predicted noisy = {predicted_noisy:+.6f}, "
          f"TN noisy = {exp_noisy:+.6f}, |delta| = {abs(predicted_noisy-exp_noisy):.2e}")

# ---------------------------------------------------------------------------
# 9. Fig. 3b / 3c: observable dynamics versus Trotter step
# ---------------------------------------------------------------------------
# Fig. 3b of arXiv:2307.11740 plots <O> against Trotter step for the exact,
# unmitigated and TEM-mitigated estimates; Fig. 3c plots the measurement
# overhead, the ratio of mitigated to unmitigated estimation error.
#
# Error bars are NOT empirical scatter over repeated shot sets.  The paper's
# caption states they are "the estimation errors ... computed using Eq. (B.3)",
# i.e. analytic.  We do the same, which is also what makes the sweep tractable:
#
#   mean   <O> = Tr[B rho_noisy]           exact, one TN contraction
#   error  sqrt(Var[xi] / S)               Var[xi] estimated from N_VAR_SHOTS
#
# The per-shot estimator costs O(S n D^2), and vec(B) saturates the bond cap
# by Trotter step 3, so evaluating the paper's full S = 300 x 10^4 budget would
# take hours *per step* to produce a number we already know exactly.  Drawing
# N_VAR_SHOTS ~ 10^4 pins Var[xi] to ~1/sqrt(2 N) ~ 0.7% and the error bar is
# then scaled analytically to any S.
#
# The forward evolution is run once and snapshotted after each Trotter step,
# so the sweep costs O(T) forward passes rather than O(T^2).

TROTTER_GRID  = list(range(1, N_TROTTER + 1))
PAPER_SHOTS   = 300 * 10_000     # paper Fig. 3: 300 circuits x 10^4 shots
N_VAR_SHOTS   = 100_000          # only for the optional sampled cross-check
# WARNING on the analytic error bar.  sqrt(Var[xi]/S) is only as good as the
# estimate of Var[xi], and under a strongly biased Pauli frame xi is violently
# heavy-tailed: a shot in which some qubit lands in the rare x/y basis carries
# dual weight 1/p_x = 1000 per such factor.  Measured at Trotter step 3 with
# (0.001, 0.001, 0.998), a SINGLE shot out of 200,000 carried 79% of sum(xi^2),
# the top 10 carried 97%.  Consequently std(xi_B) across six independent draws
# spanned 2.34-37.36 at S = 10^4 (a factor 16) and 15.0-27.4 at S = 10^5
# (a factor 1.8).  10^4 is far too few; the error bars it produces are noise.
# The proper fix is to stop sampling the variance and contract it exactly:
#     E[xi^2] = sum_k Tr[rho PI_k] (Tr[B D_k])^2
# factorises site-wise through T[a,b,c] = sum_k PI_k*[a] D_k[b] D_k[c], giving
# a three-layer TN (vec(rho) with two copies of vec(B)).  Not yet implemented.
SUBLAYERS_PER_STEP = 4

# A single fixed frame cannot stay optimal: B = M^dag(A) acquires more x/y
# weight at every layer, so the p that minimises Var[xi] drifts upward with
# depth.  With exact_xi_moments the variance is cheap, so the frame can be
# re-chosen per step by direct search -- a few seconds against the minutes
# build_M_dag_mpo costs.  Set False to hold PAULI_BASIS_PROBS fixed.
# The paper holds one frame for all 20 steps, so reproducing it means False.
# True re-optimises p per step -- a real improvement (nine orders of magnitude
# off the step-5 variance) but a DEVIATION, and the two must not be conflated.
OPTIMISE_FRAME_PER_STEP = False
FRAME_GRID = (0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15,
              0.2, 0.25, 1.0 / 3.0)

# Read B out in the Pauli basis at every step (see pauli_weight.py).  The
# question this answers: our exact Var[xi] under the paper's own frame is
# astronomical where the paper reports a small overhead, and the two candidate
# explanations -- B genuinely carries x/y-heavy Pauli weight (structural, so
# the paper's frame cannot work either), or our M^dag is polluted by bond
# truncation -- are distinguished by where |c_P|^2 actually sits.  The readout
# is a handful of transfer sweeps over vec(B), i.e. free next to build_M_dag_mpo.
PAULI_WEIGHT_READOUT = True
PAPER_FRAME = (0.001, 0.001, 0.998)     # the frame Fig. 3 of the paper uses
PAPER_Q = 300                            # basis configurations behind Eq. (B.3)

# Error bars.  "b3" reproduces the paper: Q = 300 fixed basis configurations x
# M = 10^4 shots, scored by the nested Eq. (B.3), with each configuration's
# conditional moments contracted exactly rather than sampled (b3_protocol.py).
# "exact" is Eq. (B.1) with the full variance contracted -- what the paper
# cannot compute, and what shows Eq. (B.3) under-reporting by up to 1e9.
# Both are always recorded; this only selects which one the sweep prints and
# which one Fig. 3b draws.
ERROR_BARS = "b3"                        # "b3" | "exact"
B3_RUNS = 200                            # simulated runs of the Q-draw
CACHE_VEC_B = True                       # dump vec(B) per step for re-analysis

def pauli_arrays(obj, n):
    """Per-site Pauli coefficient arrays c_P of an operator MPS.

    Under REPRESENTATION = "ptm" the MPS already holds exactly these, so the
    change of basis is the identity; under "vec" it is pauli_weight's per-site
    4x4 transform.  Both produce the convention pauli_weight expects,
    c_P = Tr[P B] / 2^n."""
    arrs = mps_to_lrp_arrays(obj, n)
    return arrs if REPRESENTATION == "ptm" else pw.to_pauli_arrays(arrs)


def exact_sd(frame, vec_B, vec_rho, n):
    """std[xi] of the per-shot shadow estimator under a randomised-Pauli frame.

    Rebinds the module-level frame globals that build_povm_sampler and
    build_xi_kernel read, so callers that care must set them back afterwards.
    """
    global PI, DUAL, N_OUTCOMES
    PI, DUAL = build_povm_frame("pauli", frame)
    N_OUTCOMES = len(PI)
    api, _ = build_povm_sampler(vec_rho, n)
    q1, q2 = exact_xi_moments(api, build_xi_kernel(vec_B, n), n)
    return float(np.sqrt(max(q2.real - q1.real ** 2, 0.0)))


def report_pauli_weight(vec_B, vec_rho, n, tuned_frame, top=6):
    """Print where B keeps its Pauli weight, and what that implies for the
    shadow variance.  Returns a dict of the scalars, for caching.

    The shadow norm sum_P |c_P|^2 prod_{q in supp} 1/p_{P_q} is the *state-
    independent* part of E[xi^2]; the exact variance we already contract adds
    rho-dependent cross terms.  Printing both separates "B is intrinsically
    expensive under this frame" from "this particular rho makes it expensive".
    """
    cP = pauli_arrays(vec_B, n)
    tot = pw.total_weight(cP)
    im2, im_frac = pw.hermiticity_defect(cP)
    s_xy = pw.weight_spectrum(cP, "XY")
    s_all = pw.weight_spectrum(cP, "XYZ")
    sh_xy = pw.shadow_spectrum(cP, PAPER_FRAME, "XY")
    sn_paper = pw.shadow_norm_sq(cP, PAPER_FRAME)
    sn_tuned = pw.shadow_norm_sq(cP, tuned_frame)
    p_opt, sn_opt = pw.optimal_symmetric_frame(cP)

    def _spec(s, norm):
        # print every weight that carries a non-negligible share, not the
        # leading few: B = M^dag(Z^{otimes 10}) keeps its support-weight mass
        # at w = n, and its *variance* at high x/y weight.
        return "  ".join(f"{w}:{v / norm:.1e}" for w, v in enumerate(s)
                         if abs(v / norm) > 1e-6)

    print(f"     B Pauli readout: sum|c_P|^2 = {tot:.6e}   "
          f"non-Hermitian fraction {im_frac:.1e}")
    print(f"        |c|^2 by xy-weight   {_spec(s_xy, tot)}")
    print(f"        |c|^2 by supp-weight {_spec(s_all, tot)}")
    print(f"        variance by xy-weight (paper frame) {_spec(sh_xy, sn_paper)}")
    print(f"        shadow ||B||^2:  paper p=1e-3 {sn_paper:.4e}   "
          f"tuned p={tuned_frame[0]:.3f} {sn_tuned:.4e}   "
          f"opt p={p_opt:.4f} {sn_opt:.4e}")
    sd_paper = exact_sd(PAPER_FRAME, vec_B, vec_rho, n)
    print(f"        exact std[xi]:   paper {sd_paper:.4e}  "
          f"(shadow/exact^2 = {sn_paper / max(sd_paper ** 2, 1e-300):.3f})")

    # What a Q-configuration protocol can actually observe.
    #
    # The paper's Eq. (B.3) estimates the error empirically from Q = 300 fixed
    # basis configurations x M = 10^4 shots.  With p_x = p_y = 0.001 a drawn
    # configuration has k x/y letters with probability C(n,k) (2e-3)^k
    # (0.998)^(n-k), so 300 draws yield ~6 configurations with one x/y letter
    # and essentially never more than two.  A Pauli string of x/y weight w only
    # contributes to E[xi^2] through configurations carrying x/y on its whole
    # x/y support, so a run that never draws such a configuration is blind to
    # every string above that weight -- and it is exactly those strings that
    # carry the variance (the mass falls ~x0.01 per weight while 1/p_a^w grows
    # x1000).  Truncating the shadow spectrum at K therefore reproduces what
    # the empirical estimator reports, and comparing it against the full sum
    # says by how much Eq. (B.3) under-reports at this depth.
    cA = pauli_arrays(vec_A, n)
    m2_raw = pw.shadow_norm_sq(cA, PAPER_FRAME)
    cum = np.cumsum(sh_xy)
    p_xy = PAPER_FRAME[0] + PAPER_FRAME[1]
    n_cfg = [math.comb(n, k) * p_xy ** k * (1 - p_xy) ** (n - k) * PAPER_Q
             for k in range(len(cum))]
    k_vis = max(k for k in range(len(cum)) if n_cfg[k] >= 1.0)
    ovh_vis = np.sqrt(cum[k_vis] / m2_raw)
    ovh_true = np.sqrt(cum[-1] / m2_raw)
    print(f"        Q={PAPER_Q} protocol reaches xy-count {k_vis} "
          f"(E[#cfgs] = {n_cfg[k_vis]:.2f}; next K has {n_cfg[k_vis+1]:.1e})")
    print(f"        overhead:  Eq.(B.3) would report {ovh_vis:8.2f}   "
          f"true {ovh_true:.3e}   under-report x{ovh_true / ovh_vis:.2e}")
    return {"tot": tot, "im_frac": im_frac, "spec_xy": s_xy, "spec_all": s_all,
            "shadow_xy": sh_xy, "k_vis": k_vis, "ovh_vis": ovh_vis,
            "ovh_true": ovh_true, "m2_raw": m2_raw,
            "sn_paper": sn_paper, "sn_tuned": sn_tuned, "p_opt": p_opt,
            "sn_opt": sn_opt, "sd_paper": sd_paper}


if CIRCUIT != "tfim":
    print("\n[skip] the Trotter sweep is only meaningful for CIRCUIT='tfim'")
    TROTTER_GRID = []

# Everything above this point is cheap setup that an analysis script may want
# (LAYERS, the SPL generators, the frame, vec(A), and every function).  Only
# the sweep below is expensive, so importing with TEM_IMPORT_ONLY=1 gives a
# module rather than a 45-minute run.
if os.environ.get("TEM_IMPORT_ONLY") == "1":
    TROTTER_GRID = []

sweep = {k: [] for k in ("t", "ideal", "noisy", "obs", "err_raw", "err_tem",
                         "overhead", "tr", "bond_B", "bond_M",
                         "err_raw_ex", "err_tem_ex", "overhead_ex",
                         "err_raw_b3", "err_tem_b3", "overhead_b3",
                         "overhead_b3_lo", "overhead_b3_hi")}
pauli_diag = []      # one report_pauli_weight dict per Trotter step

_state_noisy = vec_zero_state_mps(NQUBITS)
_state_ideal = vec_zero_state_mps(NQUBITS)
# M^dag is carried across Trotter steps by extend_M_dag_mpo, which requires
# the grid to be contiguous from 1 so that each step appends exactly its own
# sub-layers.
_Mdag_running = None
assert TROTTER_GRID == list(range(1, len(TROTTER_GRID) + 1)), \
    "incremental M^dag needs a contiguous Trotter grid starting at 1"

# t = 0: no gates and no noise, so exact, unmitigated and mitigated all equal
# <A> on |0...0>.  Including it anchors the decay -- without it the plot starts
# mid-fall and the dynamic range is hard to read.
if TROTTER_GRID:
    _a0 = expect_B_rho_tn(vec_A, vec_zero_state_mps(NQUBITS), NQUBITS).real
    for _k, _v in (("t", 0), ("ideal", _a0), ("noisy", _a0), ("obs", _a0),
                   ("err_raw", 0.0), ("err_tem", 0.0), ("overhead", np.nan),
                   ("tr", 1.0), ("bond_B", 1), ("bond_M", None),
                   ("err_raw_ex", 0.0), ("err_tem_ex", 0.0),
                   ("overhead_ex", np.nan),
                   ("err_raw_b3", 0.0), ("err_tem_b3", 0.0),
                   ("overhead_b3", np.nan), ("overhead_b3_lo", np.nan),
                   ("overhead_b3_hi", np.nan)):
        sweep[_k].append(_v)
print(f"\nTrotter sweep: steps {TROTTER_GRID}, chi = {COMPRESS_BOND}, "
      f"error bars at S = {PAPER_SHOTS:,}")
for _t in TROTTER_GRID:
    _t0 = time.perf_counter()
    # advance one Trotter step (four sub-layers) on both trajectories
    for _L in LAYERS[(_t - 1) * SUBLAYERS_PER_STEP: _t * SUBLAYERS_PER_STEP]:
        apply_ops_forward(_state_ideal, _L["ops"], COMPRESS_BOND)
        apply_ops_forward(_state_noisy, _L["ops"], COMPRESS_BOND)
        _state_noisy = apply_noise_sweep(_state_noisy, _L["gens"], NQUBITS,
                                         COMPRESS_BOND)
    _layers_t = LAYERS[:_t * SUBLAYERS_PER_STEP]

    _e_ideal = expect_B_rho_tn(vec_A, _state_ideal, NQUBITS).real
    _e_noisy = expect_B_rho_tn(vec_A, _state_noisy, NQUBITS).real
    # B = M^dag(A).  The "mpo" route builds M^dag as a standalone MPO by the
    # paper's middle-out recursion (App. G) and then applies it, which is the
    # construction the paper describes; "direct" instead pushes M^dag's
    # factors through vec(A) one at a time.
    if VEC_B_METHOD == "mpo":
        # Continue the recursion from the previous step rather than restarting
        # it: identical output, O(T) instead of O(T^2) sub-layer builds.
        _new = LAYERS[(_t - 1) * SUBLAYERS_PER_STEP: _t * SUBLAYERS_PER_STEP]
        if _Mdag_running is None:
            _Mdag_running = build_M_dag_mpo(_new, NQUBITS, COMPRESS_BOND)
        else:
            _Mdag_running = extend_M_dag_mpo(_Mdag_running, _new, NQUBITS,
                                             COMPRESS_BOND)
        _Mdag = _Mdag_running
        _vB   = _Mdag.apply(vec_A)
        _vB.compress(max_bond=COMPRESS_BOND)
        _mbond = _Mdag.max_bond()
    else:
        _vB    = apply_M_dagger(vec_A, _layers_t, NQUBITS, COMPRESS_BOND)
        _mbond = None
    _e_obs   = expect_B_rho_tn(_vB, _state_noisy, NQUBITS).real
    _tr      = expect_B_rho_tn(vec_I_mps, _state_noisy, NQUBITS).real

    # Per-shot variances -> error bars at PAPER_SHOTS.  Both moments are
    # contracted exactly (exact_xi_moments); sampling them is hopeless under a
    # biased frame because sum(xi^2) is carried by unobservably rare shots.
    if POVM_KIND == "pauli" and OPTIMISE_FRAME_PER_STEP:
        _best = None
        for _p in FRAME_GRID:
            _fr = (_p, _p, 1.0 - 2.0 * _p)
            _sd = exact_sd(_fr, _vB, _state_noisy, NQUBITS)
            if _best is None or _sd < _best[1]:
                _best = (_fr, _sd)
        PI, DUAL = build_povm_frame("pauli", _best[0])
        N_OUTCOMES = len(PI)
        _frame = _best[0]
    else:
        _frame = PAULI_BASIS_PROBS if POVM_KIND == "pauli" else "sic"

    if CACHE_VEC_B:
        os.makedirs("cache", exist_ok=True)
        for _tag, _obj in (("vecB", _vB), ("rho", _state_noisy)):
            np.savez_compressed(
                f"cache/{_tag}_N{NQUBITS}_chi{COMPRESS_BOND}"
                f"_{REPRESENTATION}_t{_t}.npz",
                **{f"s{_q}": _a for _q, _a
                   in enumerate(mps_to_lrp_arrays(_obj, NQUBITS))})

    if PAULI_WEIGHT_READOUT and POVM_KIND == "pauli":
        _pwd = report_pauli_weight(_vB, _state_noisy, NQUBITS, _frame)
        pauli_diag.append(_pwd)
        # report_pauli_weight evaluates the paper frame, which leaves the frame
        # globals pointing at it; restore the frame this step actually uses
        # before the moments below are contracted.
        PI, DUAL = build_povm_frame("pauli", _frame)
        N_OUTCOMES = len(PI)

    _Api, _R  = build_povm_sampler(_state_noisy, NQUBITS)
    _m1A, _m2A = exact_xi_moments(_Api, build_xi_kernel(vec_A, NQUBITS), NQUBITS)
    _m1B, _m2B = exact_xi_moments(_Api, build_xi_kernel(_vB,   NQUBITS), NQUBITS)
    _v_raw   = np.sqrt(max(_m2A.real - _m1A.real ** 2, 0.0))
    _v_tem   = np.sqrt(max(_m2B.real - _m1B.real ** 2, 0.0))
    _err_raw_ex = _v_raw / np.sqrt(PAPER_SHOTS)
    _err_tem_ex = _v_tem / np.sqrt(PAPER_SHOTS)

    # The paper's own estimator, on the same frame and the same B.  Its median
    # over independent draws of the Q configurations is what Fig. 3 reports;
    # the spread matters too, because a run that happens to draw an x/y-heavy
    # configuration reports something wildly different.
    _b3 = b3.study_overhead(_Api, build_xi_kernel(vec_A, NQUBITS),
                            build_xi_kernel(_vB, NQUBITS), NQUBITS, _frame,
                            Q=PAPER_Q, M=10_000, n_runs=B3_RUNS, seed=100 + _t)
    _err_raw_b3 = float(np.median(_b3["err_raw"]))
    _err_tem_b3 = float(np.median(_b3["err_tem"]))
    _ovh_b3 = float(np.median(_b3["overhead"]))
    _ovh_b3_lo, _ovh_b3_hi = (float(x) for x in
                              np.percentile(_b3["overhead"], [5, 95]))

    if ERROR_BARS == "b3":
        _err_raw, _err_tem = _err_raw_b3, _err_tem_b3
    else:
        _err_raw, _err_tem = _err_raw_ex, _err_tem_ex
    # Free correctness check: E[xi] must equal Tr[B rho] by the frame condition.
    _dchk = abs(_m1B.real - _e_obs)
    if _dchk > 1e-8 * max(1.0, abs(_e_obs)):
        print(f"     ** E[xi] {_m1B.real:+.9f} != Tr[B rho] {_e_obs:+.9f} "
              f"(|d| {_dchk:.1e}) -- frame or contraction inconsistent")
    if _err_tem > abs(_e_obs):
        print(f"     ** error bar {_err_tem:.3g} exceeds the value itself "
              f"({_e_obs:+.3g}): at S = {PAPER_SHOTS:,} this frame cannot "
              f"resolve\n        the observable at this depth.")

    for _k, _v in (("t", _t), ("ideal", _e_ideal), ("noisy", _e_noisy),
                   ("obs", _e_obs), ("err_raw", _err_raw), ("err_tem", _err_tem),
                   ("overhead", _err_tem / _err_raw if _err_raw > 0 else np.nan),
                   ("tr", _tr), ("bond_B", _vB.max_bond()), ("bond_M", _mbond),
                   ("err_raw_ex", _err_raw_ex), ("err_tem_ex", _err_tem_ex),
                   ("overhead_ex", _v_tem / _v_raw if _v_raw > 0 else np.nan),
                   ("err_raw_b3", _err_raw_b3), ("err_tem_b3", _err_tem_b3),
                   ("overhead_b3", _ovh_b3),
                   ("overhead_b3_lo", _ovh_b3_lo),
                   ("overhead_b3_hi", _ovh_b3_hi)):
        sweep[_k].append(_v)
    print(f"  step {_t:>2}: ideal {_e_ideal:+.6f}  noisy {_e_noisy:+.6f}  "
          f"TEM {_e_obs:+.6f} +/- {_err_tem:.2e}  "
          f"gamma(B.3) {_ovh_b3:6.2f}  gamma(exact) {_v_tem/_v_raw:9.3e}  "
          f"Tr {_tr:.5f}  |B| {_vB.max_bond():>4}"
          + (f"  |M| {_mbond:>4}" if _mbond else "")
          + (f"  p={_frame[0]:.3f}" if isinstance(_frame, tuple) else "")
          + f"  [{time.perf_counter()-_t0:.0f}s]", flush=True)
    if abs(_tr - 1.0) > 1e-3:
        print(f"     ** Tr[rho] off by {abs(_tr-1):.1e}: chi = {COMPRESS_BOND} "
              f"is too small at this depth; values above are truncation error.")

# ---------------------------------------------------------------------------
if TROTTER_GRID:
    fig, (axb, axc) = plt.subplots(
        2, 1, figsize=(8.4, 8.0), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]})

    t = np.array(sweep["t"])
    axb.plot(t, sweep["ideal"], "k-", lw=1.6, marker="o", ms=4,
             label="exact (noiseless TN)")
    axb.plot(t, sweep["noisy"], "--", color="#ef4444", lw=1.5, marker="s",
             ms=4, label="unmitigated")
    axb.errorbar(t, sweep["obs"], yerr=sweep["err_tem"], fmt="^-",
                 color="#0ea5e9", lw=1.5, ms=5, capsize=3,
                 label=f"TEM  (S = {PAPER_SHOTS:,})")
    axb.axhline(0.0, color="grey", lw=0.6, alpha=0.5)
    # Linear y, as in the paper's Fig. 3b.  The dynamics are a period-3
    # revival between ~0 and ~0.85 rather than a decay, so a linear axis reads
    # fine; the near-zero steps sit on the axis exactly as they do there.
    axb.set_ylim(-1.5, 1.5)
    axb.set_ylabel(rf"$\langle {OBSERVABLE_LABEL[1:-1]} \rangle$")
    axb.set_title(f"TFIM Trotter dynamics, n = {NQUBITS}, "
                  f"h = {TFIM_H}, J = {TFIM_J}, $\delta t$ = {TFIM_DT}, "
                  f"$\chi \leq$ {COMPRESS_BOND}")
    axb.legend(fontsize=9)
    axb.grid(alpha=0.25)

    axc.plot(t, sweep["overhead"], "o", color="#16a34a", ms=6,
             label="TEM (measured)")
    # Paper Fig. 3c overlays gamma_PEC (for PEC) and sqrt(gamma_PEC) (for TEM).
    # One Trotter step applies noise layer 1 twice and layer 2 twice, so the
    # per-step overhead is (g1 * g2)^2 and TEM's prediction is its square root.
    if CIRCUIT == "tfim":
        _g_step = (gamma_pec(gens_even) * gamma_pec(gens_odd)) ** 2
        _tt = np.linspace(0, max(t), 100)
        axc.plot(_tt, _g_step ** (_tt / 2.0), "-", color="#16a34a", lw=1.3,
                 label=r"$\sqrt{\gamma_{\rm PEC}}$")
        axc.plot(_tt, _g_step ** _tt, "-", color="#2563eb", lw=1.3,
                 label=r"$\gamma_{\rm PEC}$ (PEC, not simulated)")
    axc.set_yscale("log")
    axc.set_xlabel("Trotter step")
    axc.set_ylabel("measurement overhead")
    axc.grid(alpha=0.25, which="both")
    axc.legend(fontsize=9)

    plt.tight_layout()
    _stem = (f"TEM_fig3_{obs_name}_N{NQUBITS}_T{max(TROTTER_GRID)}"
             f"_chi{COMPRESS_BOND}_{VEC_B_METHOD}")
    plt.savefig(_stem + ".pdf", dpi=300)
    # Cache the sweep so the figure can be restyled without re-running: at
    # chi=400 the five points cost ~33 min, almost all of it in M^dag.
    np.savez(_stem + ".npz",
             **{k: np.asarray([np.nan if v is None else v for v in vals],
                              dtype=float)
                for k, vals in sweep.items()})
    if pauli_diag:
        _nw = max(len(d["spec_xy"]) for d in pauli_diag)
        _nw = max(_nw, max(len(d["shadow_xy"]) for d in pauli_diag))
        np.savez(_stem + "_pauli.npz",
                 t=np.asarray(sweep["t"][1:], dtype=float),
                 **{k: np.asarray([d[k] for d in pauli_diag], dtype=float)
                    for k in ("tot", "im_frac", "sn_paper", "sn_tuned",
                              "p_opt", "sn_opt", "sd_paper", "k_vis",
                              "ovh_vis", "ovh_true", "m2_raw")},
                 **{k: np.stack([np.pad(d[k], (0, _nw - len(d[k])))
                                 for d in pauli_diag])
                    for k in ("spec_xy", "spec_all", "shadow_xy")})
        print(f"Saved Pauli-weight readout to {_stem}_pauli.npz")
    print(f"\nSaved Fig. 3b/3c-style plot to {_stem}.pdf")
    print(f"Saved sweep data to {_stem}.npz")

