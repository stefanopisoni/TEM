"""Full numerical reproduction of Fig. 3 in arXiv:2307.11740v2.

This is intentionally separate from ``test_tem_mpo_SPL_TN.py``.  It reuses
that file's tested tensor primitives but replaces every experiment-level
choice with the one stated in the paper:

* the exact 111 rates in Tables I and II (rather than a new random draw),
* 20 TFIM Trotter steps with h=1, J=0.5236, dt=0.5,
* the fixed Pauli frame (px, py, pz)=(0.001, 0.001, 0.998),
* Q=300 measurement configurations and M=10000 shots per configuration,
* the double-averaging error estimator in Eq. (B.3),
* a chi<=400 TEM mitigation MPO compressed with randomized SVD, and
* a dense state-vector exact curve, with the noisy state also capped at 400,
* measurements only at Trotter steps 0, 4, 8, 12, 16, and 20, and
* the TEM data and its comparison with the paper's theoretical overhead.

The ``.npz`` output also retains the sampled basis strings, per-configuration
means and within-group sums of squares, the two separate contributions to
Eq. (B.3), deterministic tensor-network expectations, bond dimensions, timing,
and software/RNG metadata.  These diagnostics are small compared with the
simulation and make rare-basis variance spikes auditable after the job ends.

Importing this module is cheap and does not launch the experiment.  Commands:

    python reproduce_fig3_full.py --validate
    python reproduce_fig3_full.py --run
    python reproduce_fig3_full.py --run --with-pec  # optional, very expensive

The full run is deliberately explicit because it is long and memory hungry.
The paper does not publish its Monte-Carlo seed, so the exact locations of the
finite-sample dots cannot be bit-for-bit identical; the circuit, channels,
sampling distributions, shot allocation, and error formula follow the literal
fixed-basis-per-circuit reading of its Fig. 3 caption.  Appendix B does not
unambiguously state how often the TEM basis choice itself is refreshed.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import os
import platform
import re
import subprocess
import time

import numpy as np

# Import only the reusable tensor primitives.  The environment flag prevents
# the source module's expensive sweep, and redirect_stdout suppresses its
# configuration report (which describes its intentionally different defaults).
os.environ["TEM_IMPORT_ONLY"] = "1"
with contextlib.redirect_stdout(io.StringIO()):
    import test_tem_mpo_SPL_TN as core


N = 10
DEFAULT_N_TROTTER = 20
DEFAULT_MEASURE_STEPS = (0, 4, 8, 12, 16, 20)
DEFAULT_MEASUREMENT_PROTOCOL = "fixed-basis"
N_TROTTER = DEFAULT_N_TROTTER
MEASURE_STEPS = DEFAULT_MEASURE_STEPS
MEASUREMENT_PROTOCOL = DEFAULT_MEASUREMENT_PROTOCOL
H = 1.0
J = 0.5236
DT = 0.5
Q_CONFIGS = 300
SHOTS_PER_CONFIG = 10_000
TOTAL_SHOTS = Q_CONFIGS * SHOTS_PER_CONFIG
FRAME = (0.001, 0.001, 0.998)
TEM_MAX_BOND = 400
# The noisy density MPS uses the same practical resource cap as the mitigation
# map.  The noiseless reference is kept exact and cheap as a 2**N state vector.
NOISY_STATE_MAX_BOND = 400
SEED = 230711740  # reproducible replacement; the paper's seed is unpublished
OUTPUT_STEM = "figure3_full_reproduction"


def configure_experiment(n_trotter, measure_steps):
    """Set and validate the requested Trotter/measurement schedule."""
    global N_TROTTER, MEASURE_STEPS
    n_trotter = int(n_trotter)
    measure_steps = tuple(int(t) for t in measure_steps)
    if n_trotter < 1:
        raise ValueError("--steps must be at least 1")
    if not measure_steps:
        raise ValueError("--measure-steps must contain at least one step")
    if tuple(sorted(set(measure_steps))) != measure_steps:
        raise ValueError("--measure-steps must be unique and increasing")
    if measure_steps[0] < 0 or measure_steps[-1] > n_trotter:
        raise ValueError(
            f"--measure-steps must lie between 0 and {n_trotter}"
        )
    N_TROTTER = n_trotter
    MEASURE_STEPS = measure_steps


def configure_measurement_protocol(protocol):
    """Select fixed-per-configuration or independently redrawn shot bases."""
    global MEASUREMENT_PROTOCOL
    if protocol not in ("fixed-basis", "per-shot"):
        raise ValueError(
            "measurement protocol must be 'fixed-basis' or 'per-shot'"
        )
    MEASUREMENT_PROTOCOL = protocol


def parse_measure_steps(value):
    """Parse a comma-separated measurement schedule for argparse."""
    try:
        return tuple(int(item.strip()) for item in value.split(",")
                     if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "measurement steps must be comma-separated integers"
        ) from exc


def _numpy_blas_name():
    """Return the configured NumPy BLAS name for backend safety checks."""
    config = getattr(np.__config__, "CONFIG", {})
    return str(config.get("Build Dependencies", {}).get("blas", {}).get(
        "name", "unknown"
    )).lower()


BLAS_NAME = _numpy_blas_name()


def _package_version(name):
    """Return an installed package version without making it a dependency."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _git_metadata():
    """Return the source revision and dirty flag, or explicit fallbacks."""
    repo = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", repo, "status", "--porcelain"], check=True,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def runtime_metadata():
    """Small, pickle-free metadata payload stored alongside every result."""
    commit, dirty = _git_metadata()
    return {
        "metadata_schema_version": np.asarray(1, dtype=np.int64),
        "measurement_protocol": np.asarray(MEASUREMENT_PROTOCOL),
        "basis_draws_per_group": np.asarray(
            1 if MEASUREMENT_PROTOCOL == "fixed-basis"
            else SHOTS_PER_CONFIG,
            dtype=np.int64,
        ),
        "basis_code_encoding": np.asarray(
            "sum_q basis[q]*3**q, with 0=X,1=Y,2=Z"
        ),
        "noisy_error_protocol": np.asarray(
            "Q binomial Z-parity batches evaluated with paper Eq. (B.3)"
        ),
        "basis_encoding": np.asarray("0=X,1=Y,2=Z"),
        "b3_normalization": np.asarray("population; paper Eq. (B.3)"),
        "rsvd_seed_policy": np.asarray(
            "library/backend RNG; not explicitly controlled"
        ),
        "n_qubits": np.asarray(N, dtype=np.int64),
        "n_trotter": np.asarray(N_TROTTER, dtype=np.int64),
        "measure_steps": np.asarray(MEASURE_STEPS, dtype=np.int64),
        "frame_probabilities": np.asarray(FRAME, dtype=float),
        "q_configurations": np.asarray(Q_CONFIGS, dtype=np.int64),
        "shots_per_configuration": np.asarray(
            SHOTS_PER_CONFIG, dtype=np.int64
        ),
        "measurement_seed_entropy": np.asarray(SEED, dtype=np.int64),
        "measurement_seed_spawn_keys": np.asarray(
            [[0], [1], [2]], dtype=np.int64
        ),
        "tem_max_bond": np.asarray(TEM_MAX_BOND, dtype=np.int64),
        "noisy_state_max_bond": np.asarray(
            NOISY_STATE_MAX_BOND, dtype=np.int64
        ),
        "ptm_dtype": np.asarray(np.dtype(core.PTM_DTYPE).name),
        "blas_name": np.asarray(BLAS_NAME),
        "python_version": np.asarray(platform.python_version()),
        "numpy_version": np.asarray(np.__version__),
        "quimb_version": np.asarray(_package_version("quimb")),
        "scipy_version": np.asarray(_package_version("scipy")),
        "platform": np.asarray(platform.platform()),
        "hostname": np.asarray(platform.node()),
        "slurm_job_id": np.asarray(os.environ.get("SLURM_JOB_ID", "")),
        "slurm_cpus_per_task": np.asarray(
            os.environ.get("SLURM_CPUS_PER_TASK", "")
        ),
        "git_commit": np.asarray(commit),
        "git_dirty": np.asarray(dirty),
    }


def _production_ptm_dtype(blas_name=BLAS_NAME):
    """Use real PTMs unless BLAS is unknown or Apple Accelerate."""
    name = str(blas_name).lower()
    if name == "unknown" or "accelerate" in name:
        return np.complex128
    return np.float64


# Appendix O, Table I.  Operators retain the paper's one-based qubit labels.
TABLE_I = """
X1 0.0007188384538
Y10 0.0010735326374
Z3Z4 0.0
X7X8 0.0006800975765
Y1 0.0026219497414
Z10 0.0009854359356
X4X5 0.0
X7Y8 0.0011992236472
Z1 0.0015496680743
X1X2 0.0004171448785
X4Y5 0.0004145140852
X7Z8 0.0010657734054
X2 0.0013697548210
X1Y2 0.0004000124513
X4Z5 0.0
Y7X8 0.0005693122825
Y2 0.0015972844218
X1Z2 0.0
Y4X5 0.0002399826614
Y7Y8 0.0000110333258
Z2 0.0026786081192
Y1X2 0.0013544305447
Y4Y5 0.0014391631248
Y7Z8 0.0005851477777
X3 0.0009840379484
Y1Y2 0.0006013215169
Y4Z5 0.0
Z7X8 0.0008180286985
Y3 0.0015345232914
Y1Z2 0.0001360847576
Z4X5 0.0
Z7Y8 0.0
Z3 0.0020274482252
Z1X2 0.0002374506778
Z4Y5 0.0
Z7Z8 0.0002920344835
X4 0.0010863884090
Z1Y2 0.0
Z4Z5 0.0011609124234
X8X9 0.0003609533666
Y4 0.0001065144408
Z1Z2 0.0
X5X6 0.0
X8Y9 0.0006946695859
Z4 0.0017631475265
X2X3 0.0
X5Y6 0.0020571240593
X8Z9 0.0011090370933
X5 0.0
X2Y3 0.0014591789675
X5Z6 0.0
Y8X9 0.0004346218145
Y5 0.0
X2Z3 0.0001143396436
Y5X6 0.0011758015780
Y8Y9 0.0
Z5 0.0015495526495
Y2X3 0.0003231157903
Y5Y6 0.0003494956822
Y8Z9 0.0001599411535
X6 0.0
Y2Y3 0.0003047123740
Y5Z6 0.0005244052712
Z8X9 0.0006980513828
Y6 0.0023902359479
Y2Z3 0.0009723767925
Z5X6 0.0003472416886
Z8Y9 0.0
Z6 0.0010958132238
Z2X3 0.0009163673808
Z5Y6 0.0002517186965
Z8Z9 0.0013271429858
X7 0.0020257855184
Z2Y3 0.0014617357731
Z5Z6 0.0008080793202
X9X10 0.0009791413973
Y7 0.0021400855405
Z2Z3 0.0001052694463
X6X7 0.0004431773843
X9Y10 0.0011589174283
Z7 0.0005788805915
X3X4 0.0007171705339
X6Y7 0.0000341754743
X9Z10 0.0001831596684
X8 0.0019446767565
X3Y4 0.0004325833089
X6Z7 0.0002432753686
Y9X10 0.0003006216905
Y8 0.0014794883469
X3Z4 0.0017211740069
Y6X7 0.0009004397971
Y9Y10 0.0004491016202
Z8 0.0004834382590
Y3X4 0.0010317935262
Y6Y7 0.0
Y9Z10 0.0010136247483
X9 0.0014522106481
Y3Y4 0.0007849610247
Y6Z7 0.0008233462545
Z9X10 0.0010611984571
Y9 0.0009070535380
Y3Z4 0.0009968302758
Z6X7 0.0007495748739
Z9Y10 0.0
Z9 0.0023264494057
Z3X4 0.0
Z6Y7 0.0007152515147
Z9Z10 0.0012903240539
X10 0.0006858528793
Z3Y4 0.0002774239964
Z6Z7 0.0012941373561
"""


# Appendix O, Table II.
TABLE_II = """
X1 0.0
Y10 0.0017389696194
Z3Z4 0.0017425011303
X7X8 0.0007253097676
Y1 0.0014693600715
Z10 0.0026542233490
X4X5 0.0007077367641
X7Y8 0.0
Z1 0.0026627276453
X1X2 0.0004237835913
X4Y5 0.0002408123508
X7Z8 0.0004465530507
X2 0.0009620591518
X1Y2 0.0003630373210
X4Z5 0.0006666894811
Y7X8 0.0006274975328
Y2 0.0010564395207
X1Z2 0.0002848231897
Y4X5 0.0000454529163
Y7Y8 0.0
Z2 0.0009723465495
Y1X2 0.0
Y4Y5 0.0004523831237
Y7Z8 0.0006127668507
X3 0.0013388355933
Y1Y2 0.0
Y4Z5 0.0003603372457
Z7X8 0.0012447982973
Y3 0.0010427760033
Y1Z2 0.0005966276473
Z4X5 0.0
Z7Y8 0.0006178629978
Z3 0.0
Z1X2 0.0
Z4Y5 0.0002380569629
Z7Z8 0.0006609217767
X4 0.0023105048745
Z1Y2 0.0007309942553
Z4Z5 0.0004160620513
X8X9 0.0002185124723
Y4 0.0014919297884
Z1Z2 0.0000015157442
X5X6 0.0
X8Y9 0.0005693242109
Z4 0.0002082390859
X2X3 0.0015575541386
X5Y6 0.0011914765728
X8Z9 0.0007241280299
X5 0.0009261012701
X2Y3 0.0
X5Z6 0.0008437638617
Y8X9 0.0007282630750
Y5 0.0007442025724
X2Z3 0.0005837913797
Y5X6 0.0001668267636
Y8Y9 0.0010641609267
Z5 0.0023443828473
Y2X3 0.0001372174639
Y5Y6 0.0009173528423
Y8Z9 0.0001106725915
X6 0.0
Y2Y3 0.0001625124553
Y5Z6 0.0
Z8X9 0.0
Y6 0.0007993187098
Y2Z3 0.0009019187150
Z5X6 0.0010055930809
Z8Y9 0.0020606323308
Z6 0.0017095711268
Z2X3 0.0
Z5Y6 0.0000652947879
Z8Z9 0.0003172806200
X7 0.0006089087327
Z2Y3 0.0002304339894
Z5Z6 0.0007740090482
X9X10 0.0002306927820
Y7 0.0003111400198
Z2Z3 0.0000869601531
X6X7 0.0003856405199
X9Y10 0.0008086945582
Z7 0.0
X3X4 0.0008090860326
X6Y7 0.0017265374157
X9Z10 0.0014672289588
X8 0.0021851855014
X3Y4 0.0009637438292
X6Z7 0.0011718305575
Y9X10 0.0
Y8 0.0006081573813
X3Z4 0.0008743308693
Y6X7 0.0003206445689
Y9Y10 0.0009904281035
Z8 0.0010763953485
Y3X4 0.0002868450783
Y6Y7 0.0003806542922
Y9Z10 0.0002488933528
X9 0.0006056925257
Y3Y4 0.0013018963990
Y6Z7 0.0009424159528
Z9X10 0.0003356747248
Y9 0.0008321612132
Y3Z4 0.0000797314206
Z6X7 0.0005749526574
Z9Y10 0.0
Z9 0.0010019294656
Z3X4 0.0002635981122
Z6Y7 0.0009080912917
Z9Z10 0.0003655776749
X10 0.0
Z3Y4 0.0001441857959
Z6Z7 0.0012534980664
"""


def parse_rate_table(table: str) -> list[dict]:
    """Convert an Appendix O table to the generator format used by ``core``."""
    out = []
    seen = set()
    for line in table.splitlines():
        if not line.strip():
            continue
        label, value = line.split()
        matches = re.findall(r"([XYZ])(\d+)", label)
        if not 1 <= len(matches) <= 2 or "".join(p + q for p, q in matches) != label:
            raise ValueError(f"invalid Pauli label {label!r}")
        sites = tuple(int(q) - 1 for _p, q in matches)
        paulis = tuple(p for p, _q in matches)
        key = tuple(zip(sites, paulis))
        if key in seen:
            raise ValueError(f"duplicate generator {label}")
        if any(not 0 <= q < N for q in sites):
            raise ValueError(f"qubit outside 1..{N}: {label}")
        if len(sites) == 2 and sites[1] != sites[0] + 1:
            raise ValueError(f"non-nearest-neighbour generator {label}")
        seen.add(key)
        out.append({"sites": sites, "paulis": paulis, "lambda": float(value)})
    if len(out) != 111:
        raise ValueError(f"expected 111 generators, found {len(out)}")
    expected = {
        ((q, p),) for q in range(N) for p in ("X", "Y", "Z")
    }
    expected.update({
        ((q, p), (q + 1, r))
        for q in range(N - 1)
        for p in ("X", "Y", "Z")
        for r in ("X", "Y", "Z")
    })
    if seen != expected:
        raise ValueError("rate table does not contain the complete 30+81 model")
    return core._finalise(out)


def configure_core():
    """Fix the shared tensor helpers to the representation used here."""
    core.REPRESENTATION = "ptm"
    core.PTM_DTYPE = _production_ptm_dtype()
    core.PI, core.DUAL = core.build_povm_frame("pauli", FRAME)
    core.N_OUTCOMES = len(core.PI)


def paper_objects():
    configure_core()
    noise_1 = parse_rate_table(TABLE_I)
    noise_2 = parse_rate_table(TABLE_II)
    layers = core.make_tfim_trotter_layers(
        N, N_TROTTER, H, J, DT, noise_1, noise_2
    )
    observable = core.vec_observable_mps([(1.0, "Z" * N)], N)
    return noise_1, noise_2, layers, observable


def rsvd_compress(obj, max_bond: int):
    """The compression choice reported in Appendix P of the paper."""
    obj.compress(max_bond=max_bond, cutoff=0.0, method="rsvd")
    return obj


def build_exact_layer_mpo(ops, inverse=False):
    """Build a circuit-layer MPO; its exact bond dimension is at most four."""
    mpo = core.identity_mpo_phys4(N)
    sequence = list(reversed(ops)) if inverse else list(ops)
    for op in sequence:
        if op[0] == "1q":
            _, q, gate = op
            if inverse:
                gate = gate.conj().T
            factor = core.single_qubit_super_mpo(gate, q, N)
        else:
            _, q0, _q1, gate = op
            if inverse:
                gate = gate.conj().T
            factor = core.two_qubit_super_mpo(gate, q0, N)
        mpo = factor.apply(mpo, compress=True, max_bond=4,
                           cutoff=0.0, method="rsvd")
    return mpo


def build_exact_noise_inverse_mpo(generators):
    """Build the nearest-neighbour SPL inverse, whose exact MPO bond is <=4."""
    mpo = core.identity_mpo_phys4(N)
    for gen in generators:
        factor = core.build_inverse_generator_mpo(gen, N)
        mpo = factor.apply(mpo, compress=True, max_bond=4,
                           cutoff=0.0, method="rsvd")
    return mpo


def advance_m_dagger(m_dag, layer, layer_index, cached_layer_mpos):
    """Perform one adjoint middle-out iteration with chi<=400.

    Quimb compresses each MPO product as it is formed, which avoids explicitly
    materialising the formal bond-25600 product.  Every compression uses the
    paper's randomized-SVD method and the same final chi cap.
    """
    noise_inv, v, v_inv = cached_layer_mpos[layer_index % 4]
    if layer_index == 0:
        return noise_inv.copy()
    m_dag = m_dag.apply(v_inv, compress=True, max_bond=TEM_MAX_BOND,
                        cutoff=0.0, method="rsvd")
    m_dag = v.apply(m_dag, compress=True, max_bond=TEM_MAX_BOND,
                    cutoff=0.0, method="rsvd")
    return noise_inv.apply(m_dag, compress=True, max_bond=TEM_MAX_BOND,
                           cutoff=0.0, method="rsvd")


def cache_unique_layer_mpos(layers):
    """The four layer types repeat unchanged at every Trotter step."""
    cached = []
    for layer in layers[:4]:
        cached.append((
            build_exact_noise_inverse_mpo(layer["gens"]),
            build_exact_layer_mpo(layer["ops"]),
            build_exact_layer_mpo(layer["ops"], inverse=True),
        ))
    return cached


def advance_noisy_state(state, layer):
    """Advance the noisy density MPS with the requested bond-400 cap."""
    core.apply_ops_forward(
        state, layer["ops"], NOISY_STATE_MAX_BOND, cutoff=0.0
    )
    state = core.apply_noise_sweep(
        state, layer["gens"], N, NOISY_STATE_MAX_BOND, cutoff=0.0
    )
    return state


def apply_dense_gate(state, gate, sites):
    """Apply a one- or two-qubit gate to a dense N-qubit state vector."""
    sites = tuple(sites)
    rest = tuple(q for q in range(N) if q not in sites)
    order = sites + rest
    inverse_order = np.argsort(order)
    tensor = state.reshape((2,) * N).transpose(order)
    tensor = gate.reshape(2 ** len(sites), 2 ** len(sites)) @ tensor.reshape(
        2 ** len(sites), -1
    )
    return tensor.reshape((2,) * N).transpose(inverse_order).reshape(-1)


def advance_exact_statevector(state, layer):
    """Advance the exact noiseless 2**N state vector through one sublayer."""
    for op in layer["ops"]:
        if op[0] == "1q":
            _, q, gate = op
            state = apply_dense_gate(state, gate, (q,))
        else:
            _, q0, q1, gate = op
            state = apply_dense_gate(state, gate, (q0, q1))
    return state


PARITY_SIGNS = (-1.0) ** np.array(
    [int(i).bit_count() for i in range(2 ** N)], dtype=float
)


def exact_parity(state):
    """Return <Z^otimes N> for a dense pure state."""
    return float(np.dot(PARITY_SIGNS, np.abs(state) ** 2).real)


SIGMAS = (core.X, core.Y, core.Z)

# The PTM coefficients of every observable in this experiment are real, but
# complex128 randomized SVDs can leave a tiny complex gauge residue.  The
# strongly biased frame then multiplies some contractions by powers of 1/p,
# so a fixed absolute check is not scale invariant.  Keep an absolute floor
# for estimates near zero and a strict relative guard for large estimates.
XI_IMAG_ATOL = 1e-8
XI_IMAG_RTOL = 1e-10


def _real_estimator_values(values):
    """Project numerical roundoff onto the real Hermitian estimator.

    Taking the real part is the PTM form of replacing B by (B + B^dagger)/2.
    A genuinely non-Hermitian result still fails loudly, with diagnostics that
    make the absolute and relative defect visible in the Slurm error log.
    """
    values = np.asarray(values)
    if not np.iscomplexobj(values):
        return values
    imag_max = float(np.max(np.abs(values.imag), initial=0.0))
    real_scale = max(1.0, float(np.max(np.abs(values.real), initial=0.0)))
    allowed = XI_IMAG_ATOL + XI_IMAG_RTOL * real_scale
    if imag_max > allowed:
        raise ValueError(
            "Hermitian estimator acquired a complex component: "
            f"max |Im|={imag_max:.3e}, real scale={real_scale:.3e}, "
            f"relative defect={imag_max / real_scale:.3e}, "
            f"allowed={allowed:.3e}"
        )
    return values.real


def basis_local_data(bases):
    """Projective effects and IC duals for one fixed N-qubit basis setting."""
    effects, duals = [], []
    for a in bases:
        sigma = SIGMAS[int(a)]
        effects.append(np.stack([
            core.ptm.covector((core.I2 + sigma) / 2.0),
            core.ptm.covector((core.I2 - sigma) / 2.0),
        ]))
        p = FRAME[int(a)]
        duals.append(np.stack([
            core.ptm.covector((core.I2 + sigma / p) / 2.0),
            core.ptm.covector((core.I2 - sigma / p) / 2.0),
        ]))
    return effects, duals


def fixed_basis_sampler(rho, effects, n_shots, rng):
    """Sample projective outcomes with a basis held fixed for all shots."""
    arrays = core.mps_to_lrp_arrays(rho, N)
    a_proj = [np.einsum("lrp,kp->klr", a, e) for a, e in zip(arrays, effects)]
    identity = core.ptm.covector(core.I2)
    a_id = [np.einsum("lrp,p->lr", a, identity) for a in arrays]
    right = [None] * (N + 1)
    right[N] = np.ones(1, dtype=complex)
    for q in range(N - 1, -1, -1):
        right[q] = a_id[q] @ right[q + 1]

    # Memory is O(chunk * max bond), rather than O(shots * bond**2).
    max_bond = max(max(a.shape[1:]) for a in a_proj)
    chunk = max(1, min(n_shots, core.MEM_BUDGET_BYTES //
                       (16 * 8 * max(max_bond, 1))))
    result = np.empty((n_shots, N), dtype=np.int8)
    for start in range(0, n_shots, chunk):
        stop = min(start + chunk, n_shots)
        left = np.ones((stop - start, 1), dtype=complex)
        for q in range(N):
            tmp = np.einsum("sl,klr->skr", left, a_proj[q])
            probs = np.clip((tmp @ right[q + 1]).real, 0.0, None)
            norm = probs.sum(axis=1, keepdims=True)
            if np.any(norm <= 0.0):
                raise FloatingPointError("non-positive conditional probability")
            probs /= norm
            choose = rng.random(stop - start)
            outcome = (choose >= probs[:, 0]).astype(np.int8)
            result[start:stop, q] = outcome
            left = tmp[np.arange(stop - start), outcome]
    return result


def fixed_basis_xi(operator, duals, outcomes):
    """Evaluate xi=Tr[D_k operator] for outcomes from one fixed basis."""
    arrays = core.mps_to_lrp_arrays(operator, N)
    kernels = [np.einsum("lrp,kp->klr", a, d)
               for a, d in zip(arrays, duals)]
    n_shots = len(outcomes)
    bond_sq = max(k.shape[1] * k.shape[2] for k in kernels)
    chunk = max(1, int(core.MEM_BUDGET_BYTES / (16 * max(bond_sq, 1))))
    result = np.empty(n_shots, dtype=float)
    for start in range(0, n_shots, chunk):
        stop = min(start + chunk, n_shots)
        left = np.ones((stop - start, 1), dtype=complex)
        for q in range(N):
            mats = kernels[q][outcomes[start:stop, q]]
            left = np.einsum("sl,slr->sr", left, mats)
        result[start:stop] = _real_estimator_values(left[:, 0])
    return result


def b3_from_samples(groups):
    """Eq. (B.3) for a dense array with shape (Q configurations, M shots)."""
    group_means = groups.mean(axis=1)
    within_sse = np.square(groups - group_means[:, None]).sum(axis=1)
    details = b3_details_from_summaries(group_means, within_sse)
    return details["mean"], details["error"]


def b3_details_from_summaries(group_means, within_sse):
    """Eq. (B.3), retaining the quantities needed to audit its error bar."""
    group_means = np.asarray(group_means, dtype=float)
    within_sse = np.asarray(within_sse, dtype=float)
    if group_means.shape != (Q_CONFIGS,) or within_sse.shape != (Q_CONFIGS,):
        raise ValueError(
            f"B.3 summaries must each have shape ({Q_CONFIGS},)"
        )
    mean = float(group_means.mean())
    within_se2 = float(np.sum(within_sse)) / (
        Q_CONFIGS * SHOTS_PER_CONFIG
    ) ** 2
    between_sse = np.square(group_means - mean)
    between_se2 = float(np.sum(between_sse)) / Q_CONFIGS ** 2
    flat_iid_se2 = (
        float(np.sum(within_sse))
        + SHOTS_PER_CONFIG * float(np.sum(between_sse))
    ) / (Q_CONFIGS * SHOTS_PER_CONFIG) ** 2
    return {
        "mean": mean,
        "error": float(np.sqrt(within_se2 + between_se2)),
        "group_means": group_means.copy(),
        "within_sse": within_sse.copy(),
        "between_sse": between_sse,
        "within_se2": within_se2,
        "between_se2": between_se2,
        "flat_iid_error": float(np.sqrt(flat_iid_se2)),
    }


def b3_from_summaries(group_means, within_sse):
    """Eq. (B.3) without retaining every shot."""
    details = b3_details_from_summaries(group_means, within_sse)
    return details["mean"], details["error"]


def _basis_histograms(configs):
    """Count transverse weight and exact base-3 basis strings compactly."""
    configs = np.asarray(configs, dtype=np.uint8)
    xy_count = np.count_nonzero(configs != 2, axis=1)
    xy_hist = np.bincount(xy_count, minlength=N + 1)
    powers = np.power(3, np.arange(N, dtype=np.int64))
    codes = configs.astype(np.int64) @ powers
    config_counts = np.bincount(codes, minlength=3 ** N)
    return xy_count, xy_hist, config_counts


def grouped_tem_measurement_fixed_basis(
        rho, observable, mitigated_observable, rng):
    """The fixed-basis reading of the paper's Q x M measurement protocol."""
    raw = np.empty((Q_CONFIGS, SHOTS_PER_CONFIG), dtype=float)
    tem = np.empty_like(raw)
    configs = np.empty((Q_CONFIGS, N), dtype=np.uint8)
    for q in range(Q_CONFIGS):
        bases = rng.choice(3, size=N, p=FRAME)
        configs[q] = bases
        effects, duals = basis_local_data(bases)
        outcomes = fixed_basis_sampler(rho, effects, SHOTS_PER_CONFIG, rng)
        raw[q] = fixed_basis_xi(observable, duals, outcomes)
        tem[q] = fixed_basis_xi(mitigated_observable, duals, outcomes)
    raw_group_means = raw.mean(axis=1)
    tem_group_means = tem.mean(axis=1)
    raw_details = b3_details_from_summaries(
        raw_group_means,
        np.square(raw - raw_group_means[:, None]).sum(axis=1),
    )
    raw_details["sample_min"] = raw.min(axis=1)
    raw_details["sample_max"] = raw.max(axis=1)
    tem_details = b3_details_from_summaries(
        tem_group_means,
        np.square(tem - tem_group_means[:, None]).sum(axis=1),
    )
    tem_details["sample_min"] = tem.min(axis=1)
    tem_details["sample_max"] = tem.max(axis=1)
    xy_count, xy_hist, config_counts = _basis_histograms(configs)
    xy_hist_by_group = np.zeros((Q_CONFIGS, N + 1), dtype=np.int64)
    xy_hist_by_group[np.arange(Q_CONFIGS), xy_count] = 1
    diagnostics = {
        "basis_configs": configs,
        "basis_xy_count": xy_count,
        "basis_xy_hist": xy_hist,
        "basis_xy_hist_by_group": xy_hist_by_group,
        "basis_config_counts": config_counts,
        "raw": raw_details,
        "tem": tem_details,
    }
    return (raw_details["mean"], raw_details["error"],
            tem_details["mean"], tem_details["error"], diagnostics)


def build_projective_basis_sampler(rho):
    """Precompute conditional sign sampling for independently drawn bases."""
    effects = np.stack([
        np.stack([
            core.ptm.covector((core.I2 + sigma) / 2.0),
            core.ptm.covector((core.I2 - sigma) / 2.0),
        ])
        for sigma in SIGMAS
    ])
    arrays = core.mps_to_lrp_arrays(rho, N)
    projected = [
        np.einsum("lrp,akp->aklr", array, effects)
        for array in arrays
    ]
    identity = core.ptm.covector(core.I2)
    identity_arrays = [
        np.einsum("lrp,p->lr", array, identity) for array in arrays
    ]
    right = [None] * (N + 1)
    right[N] = np.ones(1, dtype=complex)
    for q in range(N - 1, -1, -1):
        right[q] = identity_arrays[q] @ right[q + 1]
    return projected, right


def sample_random_basis_outcomes(projected, right, bases, rng):
    """Sample signs for per-shot bases without evaluating all six outcomes."""
    bases = np.asarray(bases, dtype=np.uint8)
    n_shots = len(bases)
    left = np.ones((n_shots, 1), dtype=complex)
    signs = np.empty((n_shots, N), dtype=np.uint8)
    for q in range(N):
        next_left = np.empty((n_shots, projected[q].shape[-1]), dtype=complex)
        for basis in range(3):
            rows = np.flatnonzero(bases[:, q] == basis)
            if rows.size == 0:
                continue
            tmp = np.einsum(
                "sl,klr->skr", left[rows], projected[q][basis]
            )
            probs = np.clip((tmp @ right[q + 1]).real, 0.0, None)
            norm = probs.sum(axis=1, keepdims=True)
            if np.any(norm <= 0.0):
                raise FloatingPointError("non-positive conditional probability")
            probs /= norm
            sign = (rng.random(rows.size) >= probs[:, 0]).astype(np.uint8)
            signs[rows, q] = sign
            next_left[rows] = tmp[np.arange(rows.size), sign]
        left = next_left
    return (2 * bases + signs).astype(np.int8, copy=False)


def grouped_tem_measurement_per_shot(
        rho, observable, mitigated_observable, rng):
    """Redraw every qubit's local Pauli basis independently for every shot."""
    projected, right = build_projective_basis_sampler(rho)
    raw_kernel = core.build_xi_kernel(observable, N)
    tem_kernel = core.build_xi_kernel(mitigated_observable, N)
    raw_group_means = np.empty(Q_CONFIGS)
    tem_group_means = np.empty(Q_CONFIGS)
    raw_within_sse = np.empty(Q_CONFIGS)
    tem_within_sse = np.empty(Q_CONFIGS)
    raw_min = np.empty(Q_CONFIGS)
    raw_max = np.empty(Q_CONFIGS)
    tem_min = np.empty(Q_CONFIGS)
    tem_max = np.empty(Q_CONFIGS)
    xy_hist_by_group = np.zeros((Q_CONFIGS, N + 1), dtype=np.int64)
    config_counts = np.zeros(3 ** N, dtype=np.int64)

    for q in range(Q_CONFIGS):
        bases = rng.choice(
            3, size=(SHOTS_PER_CONFIG, N), p=FRAME
        ).astype(np.uint8, copy=False)
        outcomes = sample_random_basis_outcomes(projected, right, bases, rng)
        raw = core.eval_xi(raw_kernel, outcomes)
        tem = _real_estimator_values(core.eval_xi(tem_kernel, outcomes))
        raw_group_means[q] = raw.mean()
        tem_group_means[q] = tem.mean()
        raw_within_sse[q] = np.square(raw - raw_group_means[q]).sum()
        tem_within_sse[q] = np.square(tem - tem_group_means[q]).sum()
        raw_min[q], raw_max[q] = raw.min(), raw.max()
        tem_min[q], tem_max[q] = tem.min(), tem.max()
        _xy_count, xy_hist, counts = _basis_histograms(bases)
        xy_hist_by_group[q] = xy_hist
        config_counts += counts

    raw_details = b3_details_from_summaries(
        raw_group_means, raw_within_sse
    )
    tem_details = b3_details_from_summaries(
        tem_group_means, tem_within_sse
    )
    raw_details.update(sample_min=raw_min, sample_max=raw_max)
    tem_details.update(sample_min=tem_min, sample_max=tem_max)
    diagnostics = {
        "basis_configs": np.empty((0, N), dtype=np.uint8),
        "basis_xy_count": np.empty(0, dtype=np.uint8),
        "basis_xy_hist": xy_hist_by_group.sum(axis=0),
        "basis_xy_hist_by_group": xy_hist_by_group,
        "basis_config_counts": config_counts,
        "raw": raw_details,
        "tem": tem_details,
    }
    return (raw_details["mean"], raw_details["error"],
            tem_details["mean"], tem_details["error"], diagnostics)


def grouped_tem_measurement(rho, observable, mitigated_observable, rng):
    """Execute the selected basis-refresh protocol."""
    if MEASUREMENT_PROTOCOL == "fixed-basis":
        return grouped_tem_measurement_fixed_basis(
            rho, observable, mitigated_observable, rng
        )
    if MEASUREMENT_PROTOCOL == "per-shot":
        return grouped_tem_measurement_per_shot(
            rho, observable, mitigated_observable, rng
        )
    raise AssertionError(f"unconfigured protocol {MEASUREMENT_PROTOCOL!r}")


_PAULI_BITS = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
_BITS_PAULI = {v: k for k, v in _PAULI_BITS.items()}


def sample_inverse_component(generators, rng):
    """Sample one quasiprobability component of an inverse SPL layer.

    For each generator the absolute normalized inverse coefficients are exactly
    (w, 1-w), with the Pauli term carrying a negative sign.  Global phases in
    products of sampled Paulis disappear under conjugation.
    """
    x = np.zeros(N, dtype=np.int8)
    z = np.zeros(N, dtype=np.int8)
    negative = False
    for gen in generators:
        if rng.random() < 0.5 * (1.0 - gen["eig"]):
            negative = not negative
            for site, pauli in zip(gen["sites"], gen["paulis"]):
                px, pz = _PAULI_BITS[pauli]
                x[site] ^= px
                z[site] ^= pz
    labels = [_BITS_PAULI[(int(px), int(pz))] for px, pz in zip(x, z)]
    return (-1.0 if negative else 1.0), labels


def apply_pauli_component(state, labels):
    ops = [("1q", q, core.PAULI[p]) for q, p in enumerate(labels) if p != "I"]
    return core.apply_ops_forward(
        state, ops, NOISY_STATE_MAX_BOND, cutoff=0.0
    )


def run_pec(layers, observable, rng):
    """PEC arm: Q inverse-noise circuit samples and M Z-basis shots each."""
    means = np.empty((len(MEASURE_STEPS), Q_CONFIGS), dtype=float)
    within = np.empty_like(means)
    if 0 in MEASURE_STEPS:
        ti = MEASURE_STEPS.index(0)
        means[ti] = 1.0
        within[ti] = 0.0
    for q in range(Q_CONFIGS):
        state = core.vec_zero_state_mps(N)
        weight = 1.0
        for li, layer in enumerate(layers):
            state = advance_noisy_state(state, layer)
            sign, paulis = sample_inverse_component(layer["gens"], rng)
            apply_pauli_component(state, paulis)
            weight *= sign * core.gamma_pec(layer["gens"])
            if (li + 1) % 4 == 0:
                t = (li + 1) // 4
                if t not in MEASURE_STEPS:
                    continue
                ti = MEASURE_STEPS.index(t)
                parity = core.expect_B_rho_tn(observable, state, N).real
                probability_plus = np.clip((1.0 + parity) / 2.0, 0.0, 1.0)
                count_plus = rng.binomial(SHOTS_PER_CONFIG, probability_plus)
                parity_mean = 2.0 * count_plus / SHOTS_PER_CONFIG - 1.0
                means[ti, q] = weight * parity_mean
                within[ti, q] = (weight ** 2 * SHOTS_PER_CONFIG
                                 * (1.0 - parity_mean ** 2))
        print(f"    PEC circuit {q + 1:3d}/{Q_CONFIGS}", flush=True)
    pec_mean, pec_error = [], []
    for ti in range(len(MEASURE_STEPS)):
        m, e = b3_from_summaries(means[ti], within[ti])
        pec_mean.append(m)
        pec_error.append(e)
    return np.asarray(pec_mean), np.asarray(pec_error)


def computational_noisy_errors(noisy_values, rng):
    """Unmitigated Z-parity errors with the same Q x M shot allocation."""
    errors = []
    all_group_means = []
    all_within_sse = []
    all_within_se2 = []
    all_between_se2 = []
    for parity in noisy_values:
        p = np.clip((1.0 + parity) / 2.0, 0.0, 1.0)
        counts = rng.binomial(SHOTS_PER_CONFIG, p, size=Q_CONFIGS)
        group_means = 2.0 * counts / SHOTS_PER_CONFIG - 1.0
        within = SHOTS_PER_CONFIG * (1.0 - group_means ** 2)
        details = b3_details_from_summaries(group_means, within)
        errors.append(details["error"])
        all_group_means.append(details["group_means"])
        all_within_sse.append(details["within_sse"])
        all_within_se2.append(details["within_se2"])
        all_between_se2.append(details["between_se2"])
    return np.asarray(errors), {
        "group_means": np.asarray(all_group_means),
        "within_sse": np.asarray(all_within_sse),
        "within_se2": np.asarray(all_within_se2),
        "between_se2": np.asarray(all_between_se2),
    }


def validate():
    """Fast checks only; no Trotter evolution, chi-400 map, or shot sampling."""
    noise_1, noise_2, layers, observable = paper_objects()
    assert len(noise_1) == len(noise_2) == 111
    assert len(layers) == 4 * N_TROTTER
    assert MEASURE_STEPS
    assert tuple(sorted(set(MEASURE_STEPS))) == MEASURE_STEPS
    assert 0 <= MEASURE_STEPS[0] <= MEASURE_STEPS[-1] <= N_TROTTER
    assert MEASUREMENT_PROTOCOL in ("fixed-basis", "per-shot")
    assert np.isclose(sum(FRAME), 1.0)
    assert observable.max_bond() == 1
    g1, g2 = core.gamma_pec(noise_1), core.gamma_pec(noise_2)
    # Directly evaluating the printed table entries gives 1.1837297 and
    # 1.1621146.  These agree with the caption's displayed 1.183 and 1.162 at
    # its stated precision (the first caption value is evidently truncated).
    assert np.isclose(g1, 1.183, atol=1e-3), g1
    assert np.isclose(g2, 1.162, atol=1e-3), g2

    # Circuit structure and exact angles from Fig. 3a.
    assert len(layers[0]["ops"]) == N + 5
    assert len(layers[1]["ops"]) == 10
    assert len(layers[2]["ops"]) == 4
    assert len(layers[3]["ops"]) == 8
    assert layers[0]["gens"] is noise_1 and layers[1]["gens"] is noise_1
    assert layers[2]["gens"] is noise_2 and layers[3]["gens"] is noise_2

    # Dense noiseless evolution reproduces the analytic first-step parity.
    psi = np.zeros(2 ** N, dtype=complex)
    psi[0] = 1.0
    for layer in layers[:4]:
        psi = advance_exact_statevector(psi, layer)
    assert np.isclose(np.linalg.norm(psi), 1.0, atol=1e-12)
    assert np.isclose(exact_parity(psi), np.cos(2 * H * DT) ** N, atol=1e-12)

    # The IC frame must reconstruct an arbitrary one-qubit state.
    effects, duals = core.build_povm_frame("pauli", FRAME)
    rho = np.array([[0.7, 0.1 - 0.2j], [0.1 + 0.2j, 0.3]])
    recovered = sum(np.trace(e @ rho) * d for e, d in zip(effects, duals))
    assert np.allclose(recovered, rho, atol=1e-12)

    # Eq. (B.3) agrees with its summary-only implementation.
    toy = np.arange(Q_CONFIGS * 2, dtype=float).reshape(Q_CONFIGS, 2)
    old_m = globals()["SHOTS_PER_CONFIG"]
    globals()["SHOTS_PER_CONFIG"] = 2
    try:
        a = b3_from_samples(toy)
        gm = toy.mean(axis=1)
        ss = np.square(toy - gm[:, None]).sum(axis=1)
        b = b3_from_summaries(gm, ss)
        assert np.allclose(a, b)
    finally:
        globals()["SHOTS_PER_CONFIG"] = old_m

    print("Validation passed")
    print(f"  Table I:  111 rates, gamma_PEC={g1:.12f} (paper: 1.183)")
    print(f"  Table II: 111 rates, gamma_PEC={g2:.12f} (paper: 1.162)")
    print(f"  circuit: {N_TROTTER} steps, {len(layers)} noisy CNOT sublayers")
    print(f"  frame: {FRAME}; shots: {Q_CONFIGS} x {SHOTS_PER_CONFIG:,}")
    print(f"  measurement protocol: {MEASUREMENT_PROTOCOL}")
    print(f"  measurement steps: {MEASURE_STEPS}; noisy-state bond <= {NOISY_STATE_MAX_BOND}")
    print(f"  PTM dtype: {np.dtype(core.PTM_DTYPE).name}; BLAS: {BLAS_NAME}")


def draw_trotter_step(ax):
    """Panel (a): the gate/noise layout used by the numerical experiment."""
    import matplotlib.patches as patches

    ys = np.arange(N - 1, -1, -1, dtype=float)
    for y in ys:
        ax.plot([-0.4, 10.4], [y, y], color="black", lw=0.7, zorder=0)

    def square(x, y, color, size=0.42):
        ax.add_patch(patches.Rectangle((x - size / 2, y - size / 2), size, size,
                                       facecolor=color, edgecolor="black", lw=0.7,
                                       zorder=3))

    def cnot_column(x, links):
        for control, target in links:
            yc, yt = ys[control], ys[target]
            ax.plot([x, x], [yc, yt], color="black", lw=0.8)
            ax.plot(x, yc, "o", color="black", ms=3.2)
            ax.plot(x, yt, "o", mfc="white", mec="black", mew=0.8, ms=5.2)
            ax.plot([x - 0.11, x + 0.11], [yt, yt], color="black", lw=0.7)
            ax.plot([x, x], [yt - 0.11, yt + 0.11], color="black", lw=0.7)

    even, odd = core.even_links(N), core.odd_links(N)
    for y in ys:
        square(0, y, "#9ac77f")                         # RX
    cnot_column(1, even)
    for target in (t for _c, t in even):
        square(3, ys[target], "#00843d")                # RZ
    cnot_column(4, even)
    cnot_column(6, odd)
    for target in (t for _c, t in odd):
        square(8, ys[target], "#00a859")                # RZ
    cnot_column(9, odd)

    for x, label in ((2, "noise\nlayer 1"), (5, "noise\nlayer 1"),
                     (7, "noise\nlayer 2"), (10, "noise\nlayer 2")):
        ax.add_patch(patches.Rectangle((x - 0.28, -0.35), 0.56, N - 0.3,
                                       facecolor="#c7c7c7", alpha=0.45,
                                       edgecolor="none", zorder=1))
        for y in ys:
            square(x, y, "#f4b778", size=0.34)
        ax.text(x, N - 0.05, label, ha="center", va="bottom", fontsize=7,
                linespacing=0.85)

    ax.text(0, -0.72, r"$R_X(2h\delta t)$", ha="center", va="top", fontsize=7)
    ax.text(5, -1.15, "one Trotter step", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.55, 10.55)
    ax.set_ylim(-1.5, N + 0.9)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_results(data, output_stem):
    import matplotlib.pyplot as plt

    t = data["t"]
    fig, (axa, axb, axc) = plt.subplots(
        1, 3, figsize=(14.2, 4.2), gridspec_kw={"width_ratios": [1.18, 1.7, 1.3]}
    )
    draw_trotter_step(axa)
    axa.set_title("a", loc="left", fontweight="bold")
    axb.plot(t, data["noisy"], color="#ff9d9d", lw=1.4, label="noisy")
    if np.isfinite(data["pec"]).any():
        axb.errorbar(t, data["pec"], yerr=data["pec_error"], color="#5267ff",
                     fmt=".-", lw=1.0, capsize=2, label="PEC")
    axb.errorbar(t, data["tem"], yerr=data["tem_error"], color="#00a52b",
                 fmt=".-", lw=1.0, capsize=2, label="TEM")
    axb.plot(t, data["ideal"], "k--", lw=1.2, label="exact")
    axb.set(xlim=(0, N_TROTTER), ylim=(-1.5, 1.2), xlabel="Trotter step",
            ylabel=r"$\langle Z^{\otimes 10}\rangle$")
    axb.set_title("b", loc="left", fontweight="bold")
    axb.legend(frameon=False)

    valid = t > 0
    if np.isfinite(data["pec_error"]).any():
        axc.plot(t[valid], data["pec_error"][valid] / data["noisy_error"][valid],
                 ".", color="#5267ff", label="PEC")
    axc.plot(t[valid], data["tem_error"][valid] / data["noisy_error"][valid],
             ".", color="#00a52b", label="TEM")
    axc.plot(t, data["gamma_pec"], color="#304ffe", lw=1.2,
             label=r"$\gamma_{\rm PEC}$")
    axc.plot(t, data["gamma_tem_prediction"], color="#00a52b", lw=1.2,
             label=r"$\sqrt{\gamma_{\rm PEC}}$")
    axc.set_yscale("log")
    axc.set(xlim=(0, N_TROTTER), xlabel="Trotter step",
            ylabel=r"$\Delta\bar O_{\rm n.m.}/\Delta\bar O_{\rm noisy}$")
    axc.set_title("c", loc="left", fontweight="bold")
    axc.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_stem + ".pdf", dpi=300)
    plt.close(fig)


def run_full(output_stem=OUTPUT_STEM, with_pec=False):
    """Launch the complete long-running reproduction."""
    validate()
    if not np.issubdtype(core.PTM_DTYPE, np.floating):
        raise RuntimeError(
            "The full randomized-SVD run requires real float64 PTMs. "
            f"This NumPy uses {BLAS_NAME!r}; Apple Accelerate's float64 "
            "path is known to fail at depth. Use a macOS OpenBLAS environment "
            "or run on Linux/OpenBLAS."
        )
    noise_1, noise_2, layers, observable = paper_objects()
    cached_mpos = cache_unique_layer_mpos(layers)
    seed_sequence = np.random.SeedSequence(SEED)
    seed_children = seed_sequence.spawn(3)
    rng_tem, rng_pec, rng_noisy = [np.random.default_rng(s)
                                   for s in seed_children]

    ideal_state = np.zeros(2 ** N, dtype=complex)
    ideal_state[0] = 1.0
    noisy_state = core.vec_zero_state_mps(N)
    m_dag = core.identity_mpo_phys4(N)
    ideal = []
    noisy = []
    tem_mean, tem_error = [], []
    raw_mean, raw_error = [], []
    measurement_diagnostics = []
    deterministic_tem = []
    m_dag_bond = []
    mitigated_observable_bond = []
    noisy_state_bond = []
    evolution_seconds = []
    observable_build_seconds = []
    deterministic_tem_seconds = []
    measurement_seconds = []
    evolution_since_measurement = 0.0

    if 0 in MEASURE_STEPS:
        ideal.append(1.0)
        noisy.append(1.0)
        measurement_started = time.perf_counter()
        rmean, rerr, tmean, terr, diagnostics = grouped_tem_measurement(
            noisy_state, observable, observable, rng_tem
        )
        measurement_seconds.append(time.perf_counter() - measurement_started)
        raw_mean.append(rmean)
        raw_error.append(rerr)
        tem_mean.append(tmean)
        tem_error.append(terr)
        measurement_diagnostics.append(diagnostics)
        deterministic_tem.append(1.0 + 0.0j)
        m_dag_bond.append(m_dag.max_bond())
        mitigated_observable_bond.append(observable.max_bond())
        noisy_state_bond.append(noisy_state.max_bond())
        evolution_seconds.append(0.0)
        observable_build_seconds.append(0.0)
        deterministic_tem_seconds.append(0.0)

    print("Running TEM/reference arm ...", flush=True)
    checkpoint_started = time.perf_counter()
    for li, layer in enumerate(layers):
        evolution_started = time.perf_counter()
        ideal_state = advance_exact_statevector(ideal_state, layer)
        noisy_state = advance_noisy_state(noisy_state, layer)
        m_dag = advance_m_dagger(m_dag, layer, li, cached_mpos)
        evolution_since_measurement += time.perf_counter() - evolution_started
        if (li + 1) % 4 != 0:
            continue

        t = (li + 1) // 4
        if t not in MEASURE_STEPS:
            continue
        observable_started = time.perf_counter()
        mitigated_observable = m_dag.apply(
            observable, compress=True, max_bond=TEM_MAX_BOND,
            cutoff=0.0, method="rsvd"
        )
        observable_build_seconds.append(
            time.perf_counter() - observable_started
        )
        ideal.append(exact_parity(ideal_state))
        noisy.append(core.expect_B_rho_tn(observable, noisy_state, N).real)
        deterministic_started = time.perf_counter()
        deterministic_tem.append(
            complex(core.expect_B_rho_tn(
                mitigated_observable, noisy_state, N
            ))
        )
        deterministic_tem_seconds.append(
            time.perf_counter() - deterministic_started
        )
        measurement_started = time.perf_counter()
        rmean, rerr, tmean, terr, diagnostics = grouped_tem_measurement(
            noisy_state, observable, mitigated_observable, rng_tem
        )
        measurement_seconds.append(time.perf_counter() - measurement_started)
        raw_mean.append(rmean)
        raw_error.append(rerr)
        tem_mean.append(tmean)
        tem_error.append(terr)
        measurement_diagnostics.append(diagnostics)
        m_dag_bond.append(m_dag.max_bond())
        mitigated_observable_bond.append(mitigated_observable.max_bond())
        noisy_state_bond.append(noisy_state.max_bond())
        evolution_seconds.append(evolution_since_measurement)
        evolution_since_measurement = 0.0
        print(f"  step {t:2d}: ideal={ideal[-1]:+.6f} "
              f"noisy={noisy[-1]:+.6f} TEM={tmean:+.6f}+/-{terr:.3g} "
              f"detTEM={deterministic_tem[-1].real:+.6f} "
              f"chi(M)={m_dag.max_bond()} "
              f"[{time.perf_counter()-checkpoint_started:.0f}s since checkpoint]",
              flush=True)
        checkpoint_started = time.perf_counter()

    ideal = np.asarray(ideal)
    noisy = np.asarray(noisy)
    if with_pec:
        print("Running PEC arm ...", flush=True)
        pec_mean, pec_error = run_pec(layers, observable, rng_pec)
    else:
        pec_mean = np.full(len(MEASURE_STEPS), np.nan)
        pec_error = np.full(len(MEASURE_STEPS), np.nan)

    noisy_error, noisy_diagnostics = computational_noisy_errors(
        noisy, rng_noisy
    )
    noisy_single_shot_variance = np.maximum(1.0 - np.square(noisy), 0.0)
    noisy_error_iid = np.sqrt(noisy_single_shot_variance / TOTAL_SHOTS)
    noisy_error_b3_expectation = np.sqrt(noisy_single_shot_variance * (
        (SHOTS_PER_CONFIG - 1)
        / (Q_CONFIGS * SHOTS_PER_CONFIG ** 2)
        + (Q_CONFIGS - 1)
        / (Q_CONFIGS ** 2 * SHOTS_PER_CONFIG)
    ))
    g_step = (core.gamma_pec(noise_1) * core.gamma_pec(noise_2)) ** 2
    t = np.asarray(MEASURE_STEPS, dtype=float)
    raw_details = [d["raw"] for d in measurement_diagnostics]
    tem_details = [d["tem"] for d in measurement_diagnostics]
    data = {
        "t": t,
        "ideal": ideal,
        "noisy": noisy,
        "raw_ic": np.asarray(raw_mean),
        "raw_ic_error": np.asarray(raw_error),
        "tem": np.asarray(tem_mean),
        "tem_error": np.asarray(tem_error),
        "pec": pec_mean,
        "pec_error": pec_error,
        "noisy_error": noisy_error,
        "noisy_error_iid": noisy_error_iid,
        "noisy_error_b3_expectation": noisy_error_b3_expectation,
        "gamma_pec": g_step ** t,
        "gamma_tem_prediction": g_step ** (t / 2.0),
        "gamma_layer_1": np.asarray(core.gamma_pec(noise_1)),
        "gamma_layer_2": np.asarray(core.gamma_pec(noise_2)),
        "basis_configs": np.asarray([
            d["basis_configs"] for d in measurement_diagnostics
        ], dtype=np.uint8),
        "basis_xy_count": np.asarray([
            d["basis_xy_count"] for d in measurement_diagnostics
        ], dtype=np.uint8),
        "raw_ic_group_means": np.asarray([
            d["group_means"] for d in raw_details
        ]),
        "raw_ic_group_within_sse": np.asarray([
            d["within_sse"] for d in raw_details
        ]),
        "raw_ic_group_sample_min": np.asarray([
            d["sample_min"] for d in raw_details
        ]),
        "raw_ic_group_sample_max": np.asarray([
            d["sample_max"] for d in raw_details
        ]),
        "raw_ic_b3_within_se2": np.asarray([
            d["within_se2"] for d in raw_details
        ]),
        "raw_ic_b3_between_se2": np.asarray([
            d["between_se2"] for d in raw_details
        ]),
        "raw_ic_flat_iid_error": np.asarray([
            d["flat_iid_error"] for d in raw_details
        ]),
        "raw_ic_group_sample_min": np.asarray([
            d["sample_min"] for d in raw_details
        ]),
        "raw_ic_group_sample_max": np.asarray([
            d["sample_max"] for d in raw_details
        ]),
        "tem_group_means": np.asarray([
            d["group_means"] for d in tem_details
        ]),
        "tem_group_within_sse": np.asarray([
            d["within_sse"] for d in tem_details
        ]),
        "tem_group_sample_min": np.asarray([
            d["sample_min"] for d in tem_details
        ]),
        "tem_group_sample_max": np.asarray([
            d["sample_max"] for d in tem_details
        ]),
        "tem_b3_within_se2": np.asarray([
            d["within_se2"] for d in tem_details
        ]),
        "tem_b3_between_se2": np.asarray([
            d["between_se2"] for d in tem_details
        ]),
        "tem_flat_iid_error": np.asarray([
            d["flat_iid_error"] for d in tem_details
        ]),
        "tem_group_sample_min": np.asarray([
            d["sample_min"] for d in tem_details
        ]),
        "tem_group_sample_max": np.asarray([
            d["sample_max"] for d in tem_details
        ]),
        "basis_xy_hist": np.asarray([
            d["basis_xy_hist"] for d in measurement_diagnostics
        ], dtype=np.int64),
        "basis_xy_hist_by_group": np.asarray([
            d["basis_xy_hist_by_group"] for d in measurement_diagnostics
        ], dtype=np.int64),
        "basis_config_counts": np.asarray([
            d["basis_config_counts"] for d in measurement_diagnostics
        ], dtype=np.int64),
        "noisy_z_group_means": noisy_diagnostics["group_means"],
        "noisy_z_group_within_sse": noisy_diagnostics["within_sse"],
        "noisy_z_b3_within_se2": noisy_diagnostics["within_se2"],
        "noisy_z_b3_between_se2": noisy_diagnostics["between_se2"],
        "deterministic_tem": np.asarray(deterministic_tem),
        "m_dag_bond": np.asarray(m_dag_bond, dtype=np.int64),
        "mitigated_observable_bond": np.asarray(
            mitigated_observable_bond, dtype=np.int64
        ),
        "noisy_state_bond": np.asarray(noisy_state_bond, dtype=np.int64),
        "evolution_seconds_since_previous_measurement": np.asarray(
            evolution_seconds
        ),
        "observable_build_seconds": np.asarray(observable_build_seconds),
        "deterministic_tem_seconds": np.asarray(deterministic_tem_seconds),
        "measurement_seconds": np.asarray(measurement_seconds),
    }
    data.update(runtime_metadata())
    data["measurement_seed_spawn_keys"] = np.asarray(
        [s.spawn_key for s in seed_children], dtype=np.int64
    )
    np.savez(output_stem + ".npz", **data)
    plot_results(data, output_stem)
    print(f"Saved {output_stem}.npz and {output_stem}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--validate", action="store_true",
                        help="run only fast configuration/formula checks")
    action.add_argument("--run", action="store_true",
                        help="run the full long, memory-intensive reproduction")
    parser.add_argument("--with-pec", action="store_true",
                        help="with --run, also launch the especially expensive PEC arm")
    parser.add_argument("--output-stem", default=OUTPUT_STEM)
    parser.add_argument("--steps", type=int, default=DEFAULT_N_TROTTER,
                        help="number of Trotter steps (default: 20)")
    parser.add_argument(
        "--measure-steps", type=parse_measure_steps,
        default=DEFAULT_MEASURE_STEPS,
        help="comma-separated Trotter steps to measure (default: 0,4,8,12,16,20)",
    )
    parser.add_argument(
        "--measurement-protocol",
        choices=("fixed-basis", "per-shot"),
        default=DEFAULT_MEASUREMENT_PROTOCOL,
        help=("basis refresh cadence: fixed for each 10,000-shot group "
              "or independently redrawn for every shot"),
    )
    args = parser.parse_args()
    configure_experiment(args.steps, args.measure_steps)
    configure_measurement_protocol(args.measurement_protocol)
    if args.validate:
        validate()
    else:
        run_full(args.output_stem, with_pec=args.with_pec)


if __name__ == "__main__":
    main()
