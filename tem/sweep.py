"""Sweeps: the objects that produce figures.

Every result in this project is a sweep over *something* -- Trotter depth, chi,
shot count, POVM bias, qubit number -- so the sweep is an object rather than a
section of a script.  A sweep returns tidy records, caches to `.npz`, and
carries its own diagnostics, so a figure can be restyled, re-analysed or
audited without re-running the physics.

Two error protocols are computed at every point and both are always recorded:

``exact``
    Eq. (B.1) with the variance *contracted* rather than sampled.  Under a
    biased frame sum(xi^2) is carried by unobservably rare shots, so sampling
    it does not converge; contracting it is exact and cheap.

``b3``
    The paper's own Eq. (B.3): Q fixed basis configurations x M shots, scored
    by double averaging.  This is what Fig. 3c reports.

They are recorded together because their disagreement is the project's main
result: at depth the paper's estimator under-reports the true overhead by many
orders of magnitude, because Q draws never reach the x/y weights that carry
the variance.  A sweep that computed only one of them could not show this.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

import numpy as np

from . import b3 as _b3
from . import diagnostics as diag
from . import reference as _ref
from . import estimator as est
from . import map as _map
from .basis import BLAS_NAME, PTM
from .compress import CompressionPlan, legacy_core

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from .povm import PAPER_FRAME, Frame, PauliFrame

#: b3_mode values that execute the paper's protocol with real shots, mapped to
#: the tem.b3 protocol they select.  "sampled" is kept as an alias for the
#: fixed-basis reading, which is what it meant when it was the only one.
_SAMPLED_MODES = {"fixed-basis": "fixed-basis", "per-shot": "per-shot",
                  "sampled": "fixed-basis"}


@dataclass
class SweepConfig:
    """Everything that defines a Trotter sweep, in one value."""

    circuit: object
    observable: object
    plan: CompressionPlan = field(default_factory=legacy_core)
    rep: object = PTM
    frame: Frame = field(default_factory=lambda: PauliFrame(PAPER_FRAME))
    sublayers_per_step: int = 4
    n_steps: Optional[int] = None          # default: all of the circuit
    measure_steps: Optional[Tuple[int, ...]] = None  # default: t=0 and all steps
    paper_shots: int = 300 * 10_000
    tune_frame: bool = False               # re-optimise the frame per step
    weight_readout: bool = True
    # The noiseless arm is a *pure* state, so a dense state vector is both
    # exact and cheap; carrying it as a phys-4 density MPS instead reaches bond
    # (2^(n/2))^2 and truncates against the same cap as the noisy arm, which
    # silently corrupts the ground truth the other arms are judged against.
    exact_reference: bool = True
    exact_reference_max_n: int = 16
    b3_runs: int = 200
    b3_q: int = 300
    b3_m: int = 10_000
    # "conditional" contracts each drawn configuration exactly; "fixed-basis"
    # and "per-shot" execute the paper's Q x M protocol with real shots, and
    # differ in what is held fixed inside a configuration (see tem.b3).
    b3_mode: str = "conditional"
    seed: int = 100

    @property
    def steps(self) -> List[int]:
        total = self.circuit.depth // self.sublayers_per_step
        limit = self.n_steps or total
        if limit < 1 or limit > total:
            raise ValueError(f"n_steps must lie between 1 and {total}")
        requested = (tuple(range(0, limit + 1)) if self.measure_steps is None
                     else tuple(int(t) for t in self.measure_steps))
        if not requested:
            raise ValueError("measure_steps must contain at least one step")
        if tuple(sorted(set(requested))) != requested:
            raise ValueError("measure_steps must be unique and increasing")
        if requested[0] < 0 or requested[-1] > limit:
            raise ValueError(f"measure_steps must lie between 0 and {limit}")
        return [t for t in requested if t > 0]

    @property
    def include_zero(self) -> bool:
        return self.measure_steps is None or 0 in self.measure_steps


@dataclass
class SweepPoint:
    """One Trotter step's worth of results."""

    t: int
    ideal: float
    noisy: float
    tem: float
    tem_exact: float
    trace: float
    bond_b: int
    bond_m: Optional[int]
    # exact protocol
    err_raw_exact: float
    err_tem_exact: float
    overhead_exact: float
    # paper Eq. (B.3) protocol
    err_raw_b3: float
    err_tem_b3: float
    overhead_b3: float
    overhead_b3_lo: float
    overhead_b3_hi: float
    err_noisy_z: float = np.nan        # unmitigated arm, direct Z-basis shots
    k_visible_b3: Optional[int] = None  # largest x/y weight the Q draws reached
    frame_p: Optional[float] = None
    seconds: float = 0.0
    checks: diag.Checks = field(default_factory=diag.Checks)
    weight: Optional[diag.WeightReport] = None

    @property
    def trustworthy(self) -> bool:
        return self.checks.trustworthy

    def row(self) -> str:
        return (f"  step {self.t:>2}: ideal {self.ideal:+.6f}  "
                f"noisy {self.noisy:+.6f}  TEM {self.tem:+.6f} "
                f"+/- {self.err_tem_b3:.2e}  "
                f"gamma(B.3) {self.overhead_b3:6.2f}  "
                f"gamma(exact) {self.overhead_exact:9.3e}  "
                f"Tr {self.trace:.5f}  |B| {self.bond_b:>4}"
                + (f"  |M| {self.bond_m:>4}" if self.bond_m else "")
                + (f"  p={self.frame_p:.3f}" if self.frame_p else "")
                + f"  [{self.seconds:.0f}s]")


def _zero_point(cfg, a0):
    """t = 0: no gates and no noise, so all three arms equal <A> on |0..0>.

    Including it anchors the plot; without it the curve starts mid-fall.
    """
    return SweepPoint(t=0, ideal=a0, noisy=a0, tem=a0, tem_exact=a0, trace=1.0,
                      bond_b=1, bond_m=None,
                      err_raw_exact=0.0, err_tem_exact=0.0,
                      overhead_exact=np.nan,
                      err_raw_b3=0.0, err_tem_b3=0.0, overhead_b3=np.nan,
                      overhead_b3_lo=np.nan, overhead_b3_hi=np.nan)


def trotter_sweep(cfg: SweepConfig, verbose=True, on_point=None):
    """Run the sweep, returning a list of :class:`SweepPoint`.

    The forward trajectories are advanced in place and M^dag is carried
    forward, so the whole sweep costs O(T) layer builds rather than O(T^2).
    """
    n = cfg.circuit.n_qubits
    rep, plan = cfg.rep, cfg.plan
    A = cfg.observable.as_mps(n, rep)
    ident = rep.identity_functional(n)
    chi = plan.map_mpo.max_bond

    ideal_state = rep.zero_state(n)
    noisy_state = rep.zero_state(n)
    obs_terms = cfg.observable.pauli_strings(n)
    use_psi = cfg.exact_reference and n <= cfg.exact_reference_max_n
    psi = _ref.zero_statevector(n) if use_psi else None
    mm = _map.MitigationMap(cfg.circuit, plan, rep)
    frame = cfg.frame

    wanted = set(cfg.steps)
    a0 = (_ref.exact_expectation(_ref.zero_statevector(n), obs_terms, n)
          if use_psi else rep.expect(A, rep.zero_state(n), n).real)
    points = [_zero_point(cfg, a0)] if cfg.include_zero else []
    for t in range(1, max(wanted, default=0) + 1):
        t0 = time.perf_counter()
        lo, hi = (t - 1) * cfg.sublayers_per_step, t * cfg.sublayers_per_step
        for layer in cfg.circuit.layers[lo:hi]:
            if use_psi:
                psi = _ref.advance_statevector(psi, layer, n)
            _map.apply_ops(ideal_state, layer.ops, plan.gate_split, rep)
            _map.apply_ops(noisy_state, layer.ops, plan.gate_split, rep)
            noisy_state = _map.apply_channel(noisy_state, layer.channel, n,
                                             plan.state, rep)

        if t not in wanted:
            continue

        e_ideal = (_ref.exact_expectation(psi, obs_terms, n) if use_psi
                   else rep.expect(A, ideal_state, n).real)
        e_noisy = rep.expect(A, noisy_state, n).real
        mm.extend_to(hi)
        B = mm.observable(A)
        e_tem = rep.expect(B, noisy_state, n).real
        trace = rep.expect(ident, noisy_state, n).real

        if cfg.tune_frame:
            frame, _sd = diag.best_symmetric_frame(B, noisy_state, n, rep=rep)

        report = None
        if cfg.weight_readout and isinstance(frame, PauliFrame):
            report = diag.weight_report(B, noisy_state, A, n, frame, rep,
                                        q_configs=cfg.b3_q)

        # exact protocol: contract both moments
        A_pi, _R = est.build_sampler(noisy_state, n, frame, rep)
        k_raw = est.build_xi_kernel(A, n, frame, rep)
        k_tem = est.build_xi_kernel(B, n, frame, rep)
        m1a, m2a = est.exact_moments(A_pi, k_raw, n)
        m1b, m2b = est.exact_moments(A_pi, k_tem, n)
        sd_raw = np.sqrt(max(m2a.real - m1a.real ** 2, 0.0))
        sd_tem = np.sqrt(max(m2b.real - m1b.real ** 2, 0.0))
        err_raw_ex = sd_raw / np.sqrt(cfg.paper_shots)
        err_tem_ex = sd_tem / np.sqrt(cfg.paper_shots)

        # the paper's protocol, on the same frame and the same B
        probs = frame.probs if isinstance(frame, PauliFrame) else PAPER_FRAME
        k_visible = None
        if cfg.b3_mode == "conditional":
            b3r = _b3.study_overhead(A_pi, k_raw, k_tem, n, probs,
                                     Q=cfg.b3_q, M=cfg.b3_m,
                                     n_runs=cfg.b3_runs, seed=cfg.seed + t)
            err_raw_b3 = float(np.median(b3r["err_raw"]))
            err_tem_b3 = float(np.median(b3r["err_tem"]))
            overhead_b3 = float(np.median(b3r["overhead"]))
            lo_hi = np.percentile(b3r["overhead"], [5, 95])
            e_tem_reported = e_tem
        elif cfg.b3_mode in _SAMPLED_MODES:
            grouped = _b3.grouped_measurement(
                noisy_state, A, B, n, frame, cfg.b3_q, cfg.b3_m,
                np.random.default_rng(cfg.seed + t), rep,
                protocol=_SAMPLED_MODES[cfg.b3_mode])
            err_raw_b3, err_tem_b3 = grouped.raw_error, grouped.tem_error
            overhead_b3 = grouped.overhead
            lo_hi = (overhead_b3, overhead_b3)
            e_tem_reported = grouped.tem_mean
            k_visible = grouped.k_visible
        else:
            raise ValueError(
                f"b3_mode must be 'conditional' or one of "
                f"{tuple(_SAMPLED_MODES)}, got {cfg.b3_mode!r}")

        # The unmitigated arm is read straight off the computational basis, so
        # its error is binomial, not the informationally-complete shadow's.
        err_noisy_z = _b3.z_basis_error(
            e_noisy, cfg.b3_q, cfg.b3_m,
            np.random.default_rng(cfg.seed + 7919 + t))[1]

        checks = diag.merge(
            diag.check_trace(trace, chi=chi),
            diag.check_bond(mm.max_bond, chi, "M^dag",
                            exact_bond=diag.max_bond_possible(
                                n, 4, operator=True)),
            diag.check_frame_condition(m1b.real, e_tem),
            diag.check_resolvable(err_tem_b3, e_tem))

        pt = SweepPoint(
            t=t, ideal=e_ideal, noisy=e_noisy, tem=e_tem_reported,
            tem_exact=e_tem, trace=trace,
            bond_b=B.max_bond(), bond_m=mm.max_bond,
            err_raw_exact=err_raw_ex, err_tem_exact=err_tem_ex,
            overhead_exact=(sd_tem / sd_raw) if sd_raw > 0 else np.nan,
            err_raw_b3=err_raw_b3,
            err_tem_b3=err_tem_b3,
            overhead_b3=overhead_b3,
            overhead_b3_lo=float(lo_hi[0]), overhead_b3_hi=float(lo_hi[1]),
            err_noisy_z=err_noisy_z, k_visible_b3=k_visible,
            frame_p=probs[0] if isinstance(frame, PauliFrame) else None,
            seconds=time.perf_counter() - t0,
            checks=checks, weight=report)
        points.append(pt)
        if verbose:
            print(pt.row(), flush=True)
            for m in pt.checks.messages:
                print(f"     ** {m}", flush=True)
        if on_point is not None:
            on_point(pt)
    return points


# --- persistence ------------------------------------------------------------
_SCALARS = ("t", "ideal", "noisy", "tem", "tem_exact", "trace", "bond_b", "bond_m",
            "err_raw_exact", "err_tem_exact", "overhead_exact",
            "err_raw_b3", "err_tem_b3", "overhead_b3",
            "overhead_b3_lo", "overhead_b3_hi", "err_noisy_z", "k_visible_b3",
            "frame_p", "seconds")


def to_arrays(points) -> dict:
    """Tidy column arrays, ready for `np.savez` or a plot."""
    out = {}
    for k in _SCALARS:
        out[k] = np.array([np.nan if getattr(p, k) is None else getattr(p, k)
                           for p in points], dtype=float)
    out["trustworthy"] = np.array([p.trustworthy for p in points], dtype=bool)
    have = [p.weight for p in points if p.weight is not None]
    if have:
        for k in ("shadow_paper", "shadow_tuned", "shadow_opt", "p_opt",
                  "sd_paper", "m2_raw", "k_visible",
                  "overhead_visible", "overhead_true", "under_report"):
            out["w_" + k] = np.array(
                [getattr(p.weight, k) if p.weight else np.nan
                 for p in points], dtype=float)
    return out


def provenance(cfg: Optional[SweepConfig] = None) -> dict:
    """What it takes to say which run produced a file, months later.

    A cached sweep outlives the shell that produced it, and "which commit, on
    which BLAS, in which dtype" is exactly what one wants to know when two runs
    disagree.  Collected here rather than in the launcher so that every saved
    sweep carries it, however it was started.
    """
    import platform
    import subprocess

    def git(*args):
        try:
            return subprocess.run(("git", "-C", _ROOT) + args,
                                  capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    meta = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "blas_name": BLAS_NAME,
        "ptm_dtype": np.dtype(PTM.dtype).name,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK", ""),
    }
    try:
        import quimb
        meta["quimb_version"] = quimb.__version__
    except Exception:
        meta["quimb_version"] = ""
    if cfg is not None:
        meta.update(
            n_qubits=cfg.circuit.n_qubits,
            depth=cfg.circuit.depth,
            sublayers_per_step=cfg.sublayers_per_step,
            measure_steps=list(cfg.steps),
            b3_mode=cfg.b3_mode,
            b3_q=cfg.b3_q,
            b3_m=cfg.b3_m,
            b3_runs=cfg.b3_runs,
            paper_shots=cfg.paper_shots,
            tune_frame=cfg.tune_frame,
            seed=cfg.seed,
            frame=list(cfg.frame.probs) if isinstance(cfg.frame, PauliFrame)
            else cfg.frame.name,
            compression=cfg.plan.summary(),
            representation=cfg.rep.name,
        )
    return meta


def save(points, path, cfg: Optional[SweepConfig] = None):
    """Cache a sweep so its figure can be restyled without re-running it.

    ``cfg`` is optional only so that a partial checkpoint written mid-run can
    skip it; pass it for anything meant to be read later.
    """
    cols = to_arrays(points)
    cols["provenance_json"] = json.dumps(provenance(cfg), sort_keys=True)
    np.savez(path, **cols)
    return path


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
