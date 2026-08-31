"""Sparse Pauli-Lindblad TEM, fully tensor-network (no dense rho).

rho is kept as vec(rho) MPS (phys leg = 4, bond <= D^2 where D is psi's bond).
Each Lambda_k is a quimb MPO in vec(rho) space (phys leg = 4, bond <= 2 across
its support, bond 1 elsewhere).  Lambda = prod_k Lambda_k is applied as a
layer of MPOs with periodic compression to bound the bond.  Partial trace
becomes a TN contraction with vec(I) on traced sites.  Nothing 2^n x 2^n is
materialised; cost ~ n * (D^2 * bond_MPO * 4)^2.

Cross-checked against the dense reference in test_tem_mpo_SPL.py.
"""

import numpy as np
import matplotlib.pyplot as plt

import quimb.tensor as qtn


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
N_TROTTER = 2               # Trotter steps            (tfim only)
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
COMPRESS_BOND = 128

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

# Single-qubit IC-POVM used for the shots.  "sic" is the symmetric
# tetrahedral frame; "pauli" is the paper's randomised Pauli measurement with
# tunable basis probabilities (p_x, p_y, p_z), which is what makes a
# heavy-weight observable such as Z^{otimes 10} statistically affordable.
# See build_povm_frame below.  Paper Fig. 3 uses (0.001, 0.001, 0.998).
POVM_KIND = "pauli"                       # "sic" | "pauli"
PAULI_BASIS_PROBS = (0.001, 0.001, 0.998)  # (p_x, p_y, p_z); must sum to 1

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
    """vec(|0><0|^{otimes n}) as a phys-4 product MPS (bond 1 everywhere)."""
    s_mid  = np.array([1, 0, 0, 0], dtype=complex).reshape(1, 1, 4)
    s_edge = np.array([1, 0, 0, 0], dtype=complex).reshape(1, 4)
    arrays = [s_edge] + [s_mid] * (n - 2) + [s_edge]
    return qtn.MatrixProductState(arrays, shape="lrp")


def gate_super_1q(U):
    """1-qubit unitary super-op in vec(rho) row-major convention.
    vec(U rho U†)[2a'+b'] = sum_{a,b} (U⊗U*)[2a'+b', 2a+b] vec(rho)[2a+b]
    = kron(U, U*).  Shape 4x4."""
    return np.kron(U, U.conj()).astype(complex)


def gate_super_2q(U2):
    """2-qubit unitary super-op in per-site vec(rho) MPS convention.
    The kron formula kron(U, U*) on the 4x4 U groups indices as
    ((a0,a1),(b0,b1)) but MPS phys legs use alpha_q = 2*a_q + b_q,
    i.e. ((a0,b0),(a1,b1)).  Build G directly via einsum.
    Returns G[alpha0', alpha1', alpha0, alpha1], shape (4,4,4,4)."""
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
    arrays = []
    for q in range(n):
        if q == 0:
            arr = np.zeros((1, k, 4), dtype=complex)
            for i, (c, ps) in enumerate(pauli_terms):
                arr[0, i, :] = c * PAULI_VEC[ps[q]]
        elif q == n - 1:
            arr = np.zeros((k, 1, 4), dtype=complex)
            for i, (_c, ps) in enumerate(pauli_terms):
                arr[i, 0, :] = PAULI_VEC[ps[q]]
        else:
            arr = np.zeros((k, k, 4), dtype=complex)
            for i, (_c, ps) in enumerate(pauli_terms):
                arr[i, i, :] = PAULI_VEC[ps[q]]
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
    """Identity superoperator as phys-4 MPO: each site = I_{4x4}, bond 1."""
    I4 = np.eye(4, dtype=complex)
    arrays = []
    for q in range(n):
        if q == 0 or q == n - 1:
            arrays.append(I4.reshape(1, 4, 4))
        else:
            arrays.append(I4.reshape(1, 1, 4, 4))
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def single_qubit_super_mpo(U, q, n):
    """1q super-op kron(U, U*) on site q, identity elsewhere.  Bond 1."""
    S = np.kron(U, U.conj()).astype(complex)
    I4 = np.eye(4, dtype=complex)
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
    G_re = G.transpose(0, 2, 1, 3).reshape(16, 16)     # rows (u0,d0), cols (u1,d1)
    Uu, s, Vh = np.linalg.svd(G_re, full_matrices=False)
    chi = int((s > 1e-12).sum())
    Uu, s, Vh = Uu[:, :chi], s[:chi], Vh[:chi, :]
    sqrt_s = np.sqrt(s)
    A_site = (Uu * sqrt_s).reshape(4, 4, chi)          # (u0, d0, r)
    B_site = (sqrt_s[:, None] * Vh).reshape(chi, 4, 4) # (l, u1, d1)
    A_lrud = A_site.transpose(2, 0, 1)                 # (r=chi, u, d)
    I4 = np.eye(4, dtype=complex)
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


def build_M_dag_mpo(layers, n, max_bond, cutoff=1e-12):
    """Middle-out construction of M^dag as a single MPO.

       Recursion (adjoint form of paper Eq. 1):
           M_l^dag = Lambda_l^{-1} . V_l . M_{l-1}^dag . V_l^{-1},
           M_1^dag = Lambda_1^{-1}.
       In quimb, A.apply(B) computes the operator product A . B such that
       (A . B)(psi) = A(B(psi)); we wrap M_{l-1}^dag with V on the left and
       V^{-1} on the right via two successive .apply() calls, then compose
       Lambda_l^{-1} on the left."""
    depth = len(layers)
    M = build_full_noise_inverse_mpo(layers[0]["gens"], n, max_bond, cutoff)
    for l in range(1, depth):
        Lambda_inv = build_full_noise_inverse_mpo(layers[l]["gens"], n,
                                                  max_bond, cutoff)
        V     = build_ops_mpo(layers[l]["ops"], n, max_bond, cutoff)
        V_inv = build_ops_mpo(layers[l]["ops"], n, max_bond, cutoff,
                              inverse=True)
        M = M.apply(V_inv)
        M.compress(max_bond=max_bond, cutoff=cutoff)
        M = V.apply(M)
        M.compress(max_bond=max_bond, cutoff=cutoff)
        M = Lambda_inv.apply(M)
        M.compress(max_bond=max_bond, cutoff=cutoff)
    return M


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

    vec(I) = (1, 0, 0, 1) per site.  Contracting this against a vec(rho) MPS
    with expect_B_rho_tn gives Tr[rho] -- the truncation diagnostic that used
    to be read off the diagonal of a dense reduced density matrix."""
    a_edge = np.array([1, 0, 0, 1], dtype=complex).reshape(1, 4)
    a_mid  = np.array([1, 0, 0, 1], dtype=complex).reshape(1, 1, 4)
    return qtn.MatrixProductState([a_edge] + [a_mid] * (n - 2) + [a_edge],
                                  shape="lrp")


def expect_B_rho_tn(vec_B, vec_rho, n):
    """Tr[B rho] via TN contraction (no dense 2^n materialisation).

    Tr[B rho] = sum_alpha vec(B^T)[alpha] * vec(rho)[alpha], and the
    per-qubit transpose B -> B^T acts on each phys-4 leg as the row/col
    swap a <-> b in alpha = 2a+b, i.e. the permutation [0, 2, 1, 3].
    Permute each phys leg of vec(B), then contract with vec(rho) on the
    matching site indices (no conjugation).  Cost ~ n * (D_B * D_rho)^2 * 4.
    """
    perm = [0, 2, 1, 3]
    b = vec_B.copy()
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
    return complex(res.data if isinstance(res, qtn.Tensor) else res)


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
    perm = np.array([0, 2, 1, 3])
    DUAL_vec = np.stack([DUAL[k].ravel()
                         for k in range(N_OUTCOMES)])  # (n_out, 4)
    M = DUAL_vec[:, perm]                          # M[k, beta] = vec(D_k)[perm[beta]]
    arrays = mps_to_lrp_arrays(vec_B, n)
    return [np.einsum('lrp,kp->klr', A, M) for A in arrays]


def sample_outcomes_tn(A_pi, R, n, n_shots, rng):
    """Sequential conditional IC-POVM sampling off the vec(rho) MPS.

    Sweeps left to right; at site q the conditional P(k_q | k_0..k_{q-1}) is a
    4-way evaluation of (left history) x (site tensor contracted with
    vec(PI[k])^*) x (right environment with vec(I) marginalised).
    Returns an int array of shape (n_shots, n).
    Cost per trial: O(n · n_shots · D^2 · 4)."""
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


def eval_xi(BT_dual, ks):
    """Per-shot scalar ξ(s) = Tr[O · D_{k(s)}] for the operator whose ξ-kernel
    is `BT_dual`, evaluated on an *existing* outcome set `ks`.

    Keeping this separate from the sampler is what lets a single shot set be
    post-processed against several operators -- the raw observable A and the
    TEM-mitigated B = M^dag(A) -- which is exactly what a hardware experiment
    does: one IC-POVM dataset, several classical post-processings.
    Cost: O(n · n_shots · D^2)."""
    n_shots, n = ks.shape
    xi_L = np.ones((n_shots, 1), dtype=complex)
    for q in range(n):
        M = BT_dual[q][ks[:, q]]                                # (S, l_q, r_q)
        xi_L = np.einsum('sl,slr->sr', xi_L, M)
    return xi_L.squeeze(axis=1).real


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

# Bar-chart data (rendered later as an inset of the convergence plot).
bar_labels = ["ideal (TN)", "noisy (TN)", "ideal + TEM",
               "shadow raw", "shadow + TEM"]
bar_values = [exp_ideal, exp_noisy, exp_mitig, raw_mean, paper_mean]
bar_errs   = [0.0, 0.0, 0.0, raw_std, paper_std]
bar_colors = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#0ea5e9"]


# ---------------------------------------------------------------------------
# 9. Convergence sweep: <H> versus shot count
# ---------------------------------------------------------------------------
SHOT_GRID = [1000, 3000, 10000, 30000, 100000, 1000000]
N_TRIALS_SWEEP = N_TRIALS

print(f"\nShot-count sweep: {SHOT_GRID}, {N_TRIALS_SWEEP} trials per point ...")
raw_grid_mean = np.empty(len(SHOT_GRID))
raw_grid_std = np.empty(len(SHOT_GRID))
paper_grid_mean = np.empty(len(SHOT_GRID))
paper_grid_std = np.empty(len(SHOT_GRID))

for j, n_shots in enumerate(SHOT_GRID):
    raws = np.empty(N_TRIALS_SWEEP)
    papers = np.empty(N_TRIALS_SWEEP)
    for t in range(N_TRIALS_SWEEP):
        ks_t      = sample_outcomes_tn(A_pi, R_env, NQUBITS, n_shots, rng)
        raws[t]   = eval_xi(BT_dual_A, ks_t).mean()
        papers[t] = eval_xi(BT_dual_B, ks_t).mean()
    raw_grid_mean[j] = raws.mean()
    raw_grid_std[j]  = raws.std(ddof=1)
    paper_grid_mean[j] = papers.mean()
    paper_grid_std[j]  = papers.std(ddof=1)
    print(f"  N={n_shots:6d} : raw = {raws.mean():+.4f} +/- {raws.std(ddof=1):.4f}    "
          f"paper TEM = {papers.mean():+.4f} +/- {papers.std(ddof=1):.4f}")

fig, ax = plt.subplots(figsize=(10.0, 6.2))

# Vertical band marking the shot count used for the bar-chart inset.
ax.axvline(N_SHOTS, color="grey", linewidth=8, alpha=0.18, zorder=0,
            label=f"bar-chart shot count  (N={N_SHOTS})")

# Reference horizontals: ideal (dashed blue), noisy exact (dashed red),
# TEM M-map exact (dotted green -- the asymptote 'shadow + TEM' targets).
ax.axhline(exp_ideal, color="#3b82f6", linestyle="--", linewidth=1.4,
            label=f"ideal (TN)  ({exp_ideal:+.4f})")
ax.axhline(exp_noisy, color="#ef4444", linestyle="--", linewidth=1.4,
            label=f"noisy (TN)  ({exp_noisy:+.4f})")
ax.axhline(exp_mitig, color="#10b981", linestyle=":", linewidth=1.8,
            label=f"ideal + TEM  ({exp_mitig:+.4f})")

# Convergence curves (legend labels carry converged estimate at the largest N).
_raw_label = (f"shadow raw  ({raw_grid_mean[-1]:+.4f} $\\pm$ "
              f"{raw_grid_std[-1]:.4f} @ N={SHOT_GRID[-1]})")
_paper_label = (f"shadow + TEM  ({paper_grid_mean[-1]:+.4f} $\\pm$ "
                f"{paper_grid_std[-1]:.4f} @ N={SHOT_GRID[-1]})")
ax.errorbar(SHOT_GRID, raw_grid_mean, yerr=raw_grid_std,
            fmt="o-", color="#f59e0b", capsize=4, label=_raw_label)
ax.errorbar(SHOT_GRID, paper_grid_mean, yerr=paper_grid_std,
            fmt="^-", color="#0ea5e9", capsize=4, label=_paper_label)
ax.set_xscale("log")
ax.set_xlabel("number of shots")
ax.set_ylabel(rf"$\langle {OBSERVABLE_LABEL[1:-1]} \rangle$ (layer = RY + CZ, noise = Pauli (3x{NQUBITS} 1qb gens + {NQUBITS-1} 2qb ZZ gens))")
ax.set_title(
    f"Shot-count convergence  (N_trials: {N_TRIALS_SWEEP}, B-method: {VEC_B_METHOD}, "
    f"$\chi \leq {COMPRESS_BOND}$, N_qb:{NQUBITS}, L:{DEPTH})"
)
ax.grid(True, which="both", alpha=0.25)
ax.legend(loc="upper right", fontsize=9)

# Inset: bar chart of single-N (= N_SHOTS) results, anchored at bottom-right.
# Use numeric x positions + explicit tick labels to avoid the parent's
# log-numeric x-axis unit registry clashing with categorical strings.
ax_in = ax.inset_axes([0.62, 0.05, 0.35, 0.35], zorder=5)
ax_in.set_facecolor("white")
for spine in ax_in.spines.values():
    spine.set_edgecolor("black")
    spine.set_linewidth(0.8)
_xpos = np.arange(len(bar_labels))
in_bars = ax_in.bar(_xpos, bar_values, yerr=bar_errs,
                    color=bar_colors, alpha=0.9, capsize=3, ecolor="gray")
ax_in.set_xticks(_xpos)
ax_in.set_xticklabels(bar_labels, rotation=30, fontsize=7, ha="right")
ax_in.axhline(exp_ideal, linestyle="--", linewidth=0.8,
              color="#3b82f6", alpha=0.6)
ax_in.set_title(
    f"shadow estimators @ N={N_SHOTS} ({N_TRIALS} trials)", fontsize=9)
ax_in.tick_params(axis="y", labelsize=7)
for bar, v in zip(in_bars, bar_values):
    ax_in.text(bar.get_x() + bar.get_width() / 2, v, f"{v:+.3f}",
               ha="center", va="bottom" if v >= 0 else "top", fontsize=6)
ax_in.grid(True, alpha=0.2, axis="y")

plt.tight_layout()
_fname = f"TEM_{obs_name}_N{NQUBITS}_L{DEPTH}_chi{COMPRESS_BOND}_{VEC_B_METHOD}.pdf"
plt.savefig(_fname, dpi=300)
print(f"\nSaved combined plot to {_fname}")


