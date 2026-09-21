"""Diagnostics as data, not printed text.

Every number here answers one question: **is this result physics, or is it
truncation?**  The production scripts answer it with `print()`, which means a
sweep cannot act on the answer and a cached `.npz` does not carry it.  Here
each check returns a value and each result carries its own warnings, so a
sweep can mark a point untrustworthy in the record itself.

The Pauli-weight readout is the other half.  Under a biased frame the shadow
variance is set by where B = M^dag(A) keeps its x/y weight, and that is also
exactly what the paper's Eq. (B.3) protocol cannot see: with p_x = p_y = 0.001
a run of Q = 300 configurations draws roughly six with one x/y letter and
essentially never more than two, so it is blind to every Pauli string of
higher x/y weight -- and those are the strings carrying the variance, since
the mass falls ~x0.01 per weight while 1/p_a^w grows x1000.  Truncating the
shadow spectrum at the highest visible weight reproduces what Eq. (B.3)
reports; comparing that against the full sum says by how much it under-reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import weights as pw
from .basis import PTM
from .estimator import exact_sd, mps_to_lrp_arrays
from .povm import PAPER_FRAME, PauliFrame, symmetric_frame


def pauli_arrays(obj, n, rep=PTM):
    """Per-site Pauli coefficient arrays c_P of an operator MPS.

    In PTM the MPS already holds these, so the change of basis is the
    identity; in the vec basis it is the per-site 4x4 transform.  Both yield
    the convention :mod:`tem.weights` expects, c_P = Tr[P B] / 2^n.
    """
    arrs = mps_to_lrp_arrays(obj, n)
    return arrs if rep.is_ptm else pw.to_pauli_arrays(arrs)


@dataclass(frozen=True)
class WeightReport:
    """Where B keeps its Pauli weight, and what that costs under a frame."""

    total: float                  # sum |c_P|^2
    im_fraction: float            # non-Hermitian share; should be ~0
    spec_xy: np.ndarray           # |c|^2 by x/y weight
    spec_all: np.ndarray          # |c|^2 by support weight
    shadow_xy: np.ndarray         # variance by x/y weight, paper frame
    shadow_paper: float           # shadow ||B||^2 under the paper frame
    shadow_tuned: float           # ... under the frame actually in use
    p_opt: float                  # best p in the symmetric family
    shadow_opt: float             # ... and its shadow norm
    sd_paper: float               # exact std[xi] under the paper frame
    m2_raw: float                 # shadow ||A||^2, the raw arm's scale
    k_visible: int                # highest x/y weight a Q-config run sees
    overhead_visible: float       # what Eq. (B.3) would therefore report
    overhead_true: float          # the true overhead
    under_report: float           # their ratio

    def summary(self) -> str:
        return (f"sum|c_P|^2 = {self.total:.4e}  non-Hermitian {self.im_fraction:.1e}\n"
                f"  shadow ||B||^2: paper {self.shadow_paper:.4e}  "
                f"tuned {self.shadow_tuned:.4e}  "
                f"opt(p={self.p_opt:.4f}) {self.shadow_opt:.4e}\n"
                f"  Q-protocol reaches xy-weight {self.k_visible}: reports "
                f"{self.overhead_visible:.2f} vs true {self.overhead_true:.3e} "
                f"(under-report x{self.under_report:.2e})")


def weight_report(obs_mps, state, obs_a_mps, n, frame_in_use,
                  rep=PTM, paper_frame=PAPER_FRAME, q_configs=300):
    """Structured version of the script's ``report_pauli_weight``.

    Takes the frame as an argument and rebinds nothing; the script's version
    mutated module-level frame globals and required callers to restore them.
    """
    cP = pauli_arrays(obs_mps, n, rep)
    cA = pauli_arrays(obs_a_mps, n, rep)
    tot = pw.total_weight(cP)
    _im2, im_frac = pw.hermiticity_defect(cP)
    s_xy = pw.weight_spectrum(cP, "XY")
    s_all = pw.weight_spectrum(cP, "XYZ")
    sh_xy = pw.shadow_spectrum(cP, paper_frame, "XY")
    sn_paper = pw.shadow_norm_sq(cP, paper_frame)
    tuned = frame_in_use.probs if isinstance(frame_in_use, PauliFrame) \
        else tuple(frame_in_use)
    sn_tuned = pw.shadow_norm_sq(cP, tuned)
    p_opt, sn_opt = pw.optimal_symmetric_frame(cP)
    m2_raw = pw.shadow_norm_sq(cA, paper_frame)

    # How far up the x/y-weight ladder can Q configurations actually reach?
    cum = np.cumsum(sh_xy)
    p_xy = paper_frame[0] + paper_frame[1]
    n_cfg = [math.comb(n, k) * p_xy ** k * (1 - p_xy) ** (n - k) * q_configs
             for k in range(len(cum))]
    k_vis = max(k for k in range(len(cum)) if n_cfg[k] >= 1.0)
    ovh_vis = float(np.sqrt(cum[k_vis] / m2_raw))
    ovh_true = float(np.sqrt(cum[-1] / m2_raw))

    return WeightReport(
        total=float(tot), im_fraction=float(im_frac),
        spec_xy=np.asarray(s_xy), spec_all=np.asarray(s_all),
        shadow_xy=np.asarray(sh_xy), shadow_paper=float(sn_paper),
        shadow_tuned=float(sn_tuned), p_opt=float(p_opt),
        shadow_opt=float(sn_opt),
        sd_paper=exact_sd(PauliFrame(paper_frame), obs_mps, state, n, rep),
        m2_raw=float(m2_raw), k_visible=int(k_vis),
        overhead_visible=ovh_vis, overhead_true=ovh_true,
        under_report=float(ovh_true / ovh_vis) if ovh_vis > 0 else np.inf)


@dataclass
class Checks:
    """Warnings attached to one result.  Empty means nothing looked wrong."""

    messages: List[str] = field(default_factory=list)
    trace: Optional[float] = None
    hit_cap: bool = False

    def __bool__(self):
        return not self.messages

    @property
    def trustworthy(self) -> bool:
        return not self.messages

    def add(self, msg):
        self.messages.append(msg)
        return self


def check_trace(trace, tol=1e-3, chi=None):
    """Tr[rho] must be 1; anything else is truncation, not physics."""
    c = Checks(trace=float(trace))
    if abs(trace - 1.0) > tol:
        c.add(f"Tr[rho] off by {abs(trace - 1.0):.1e}"
              + (f": chi = {chi} is too small at this depth" if chi else "")
              + " -- these values are truncation error")
    return c


def max_bond_possible(n, phys=4, operator=False):
    """The largest bond an *exact* MPS/MPO on n sites could ever need.

    An MPS bond at cut k is at most phys^min(k, n-k); an MPO doubles the
    exponent because each site carries two physical legs.  Knowing this is
    what stops :func:`check_bond` crying wolf: on a small system the exact
    bond can equal the cap, and reaching it then means the object is exact,
    not that it was truncated.
    """
    if n <= 1:
        return 1
    p = phys ** 2 if operator else phys
    return max(p ** min(k, n - k) for k in range(1, n))


def check_bond(bond, cap, what="object", exact_bond=None):
    """Saturating the cap means the result is cap-limited -- unless the exact
    bond is itself no larger than the cap, in which case nothing was lost.

    Pass ``exact_bond`` (e.g. from :func:`max_bond_possible`) to enable that
    distinction; without it, any saturation is reported.
    """
    saturated = cap is not None and bond is not None and bond >= cap
    lossless = exact_bond is not None and cap is not None and cap >= exact_bond
    c = Checks(hit_cap=saturated and not lossless)
    if c.hit_cap:
        c.add(f"{what} bond {bond} reached the cap {cap}: "
              "raise chi or treat this point as truncation-limited")
    return c


def check_frame_condition(e_xi, tr_b_rho, rtol=1e-8):
    """E[xi] must equal Tr[B rho] by sum_k p(k) D_k = rho.

    A free correctness check on the frame, the kernels and the contraction all
    at once: if this fails, something is inconsistent, not merely truncated.
    """
    c = Checks()
    d = abs(e_xi - tr_b_rho)
    if d > rtol * max(1.0, abs(tr_b_rho)):
        c.add(f"E[xi] {e_xi:+.9f} != Tr[B rho] {tr_b_rho:+.9f} (|d| {d:.1e}) "
              "-- frame or contraction inconsistent")
    return c


def check_resolvable(err, value):
    """An error bar exceeding the value means this frame cannot resolve it."""
    c = Checks()
    if err > abs(value):
        c.add(f"error bar {err:.3g} exceeds the value itself ({value:+.3g}): "
              "this frame cannot resolve the observable at this depth")
    return c


def merge(*checks) -> Checks:
    out = Checks()
    for c in checks:
        out.messages.extend(c.messages)
        if c.trace is not None:
            out.trace = c.trace
        out.hit_cap = out.hit_cap or c.hit_cap
    return out


def best_symmetric_frame(obs_mps, state, n, grid=None, rep=PTM):
    """Scan the symmetric family p_x = p_y = p for the smallest exact std[xi].

    This is the frame tuning the sweep does per Trotter step.  It is a plain
    loop because :func:`tem.estimator.exact_sd` takes the frame as an argument.
    """
    if grid is None:
        grid = np.concatenate([np.geomspace(1e-4, 0.05, 12),
                               np.linspace(0.06, 0.30, 9)])
    best = None
    for p in grid:
        fr = symmetric_frame(float(p))
        sd = exact_sd(fr, obs_mps, state, n, rep)
        if best is None or sd < best[1]:
            best = (fr, sd)
    return best
