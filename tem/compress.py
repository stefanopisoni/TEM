"""Explicit compression policy for every truncation in the TEM pipeline.

Why this module exists
----------------------
Truncation is the only approximation anywhere in TEM: the noise inverse is
analytic and exact (lambda -> -lambda per generator), so every deviation from
the exact mitigation map enters through an SVD.  In the two production scripts
that SVD is configured at roughly a dozen scattered call sites, and the two
scripts disagree on **four independent axes**:

    axis          test_tem_mpo_SPL_TN.py        reproduce_fig3_full.py
    ------------  ----------------------------  ---------------------------
    when          post-hoc: form the product,   fused: factor.apply(other,
                  then obj.compress(...)        compress=True, ...)
    max_bond      chi (=400) uniformly, even    4 for the exact layer/noise
                  for objects whose exact       MPOs (their provable exact
                  bond is 4                     bond), chi only for M^dag
    cutoff        1e-12                         0.0
    method        quimb default (exact SVD)     "rsvd" (paper Appendix P)

None of these is obviously right, they are not equivalent, and which one was
used is currently only discoverable by reading the call site.  This module
makes the choice a value that is passed in, named, and recorded.

`fused` deserves a note.  ``A.apply(B, compress=True, ...)`` compresses while
the product is being formed, so the formal intermediate bond (up to
chi_A * chi_B, e.g. 400*64 = 25600) is never materialised.  Post-hoc
``A.apply(B)`` followed by ``.compress()`` forms that product in full and then
truncates it.  Measured on random bond-8 phys-4 MPOs at n=8, the two agree to
machine precision (relative difference <= 1.4e-17 at every cap from chi=64 down
to chi=4), so **fused is a cost axis, not a numerics axis**: it bounds peak
memory, it does not change the answer.

The axis that does change the answer is ``method``.  At equal ``max_bond``,
randomized SVD differs from exact SVD by 9e-2 to 4e-1 relative on the same
operands, and is uniformly the less accurate of the two -- as expected, since
it is an approximation of the same decomposition.  So a result computed with
``method="rsvd"`` (the paper's Appendix P choice, used throughout
``reproduce_fig3_full.py``) is not expected to reproduce one computed with
exact SVD (``test_tem_mpo_SPL_TN.py``) beyond that tolerance, and the two
scripts disagreeing is not by itself evidence of a bug.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class CompressionPolicy:
    """How one class of object is truncated.

    Parameters
    ----------
    max_bond : int or None
        Bond cap.  ``None`` means "no cap"; combined with ``cutoff=0.0`` that
        disables compression entirely (see :attr:`is_noop`).
    cutoff : float
        Relative singular-value cutoff.  ``0.0`` keeps every singular value
        that ``max_bond`` allows.
    method : str
        Passed through to quimb: ``"svd"`` (exact) or ``"rsvd"`` (randomized,
        the paper's Appendix P choice), among others quimb supports.
    fused : bool
        ``True`` compresses during the product (``apply(..., compress=True)``);
        ``False`` forms the product then compresses it.
    """

    max_bond: Optional[int] = None
    cutoff: float = 1e-12
    method: str = "svd"
    fused: bool = True

    # -- introspection ------------------------------------------------------
    @property
    def is_noop(self) -> bool:
        """True when this policy cannot discard anything."""
        return self.max_bond is None and self.cutoff == 0.0

    def opts(self) -> dict:
        """Keyword arguments for quimb's ``compress``."""
        o = {"cutoff": self.cutoff, "method": self.method}
        if self.max_bond is not None:
            o["max_bond"] = self.max_bond
        return o

    def with_(self, **kw) -> "CompressionPolicy":
        """A copy with some fields replaced (policies are frozen)."""
        return replace(self, **kw)

    # -- the two operations the pipeline actually performs -------------------
    def apply(self, factor, target):
        """Return ``factor . target`` truncated according to this policy.

        Works for MPO-on-MPO and MPO-on-MPS alike; the result has the same
        structure as ``target``, per quimb's convention.
        """
        if self.is_noop:
            return factor.apply(target)
        if self.fused:
            return factor.apply(target, compress=True, **self.opts())
        out = factor.apply(target)
        out.compress(**self.opts())
        return out

    def compress_(self, obj):
        """Truncate ``obj`` in place; returns it for chaining."""
        if not self.is_noop:
            obj.compress(**self.opts())
        return obj

    def gate_opts(self) -> dict:
        """Keyword arguments for quimb's ``gate_(..., contract='split')``.

        The split-gate path is a different mechanism from ``compress`` -- it
        truncates the bond created by the gate itself -- and takes only
        ``max_bond`` and ``cutoff``.
        """
        return {"max_bond": self.max_bond, "cutoff": self.cutoff}


#: Never truncates.  Useful as an exactness oracle at small n.
EXACT = CompressionPolicy(max_bond=None, cutoff=0.0)


@dataclass(frozen=True)
class CompressionPlan:
    """One policy per class of object in the pipeline.

    Separating these is not pedantry: the circuit-layer and noise MPOs have a
    *provable* exact bond (4 for the paper's nearest-neighbour circuit and SPL
    noise), so capping them at chi wastes work truncating nothing, while
    capping them at 4 is exact.  Only the accumulating mitigation map genuinely
    needs chi.
    """

    layer_mpo:  CompressionPolicy   # V_l and V_l^-1 as standalone MPOs
    noise_mpo:  CompressionPolicy   # Lambda_l^-1 as a standalone MPO
    map_mpo:    CompressionPolicy   # the accumulating M^dag
    state:      CompressionPolicy   # vec(rho) MPS under an MPO sweep
    observable: CompressionPolicy   # vec(B) MPS
    gate_split: CompressionPolicy   # 2q gate applied directly to a state

    def with_(self, **kw) -> "CompressionPlan":
        return replace(self, **kw)

    def summary(self) -> str:
        """One line per policy -- meant to be recorded alongside results."""
        rows = []
        for name in ("layer_mpo", "noise_mpo", "map_mpo",
                     "state", "observable", "gate_split"):
            p = getattr(self, name)
            rows.append(f"  {name:<11} max_bond={p.max_bond} "
                        f"cutoff={p.cutoff:g} method={p.method} "
                        f"fused={p.fused}")
        return "\n".join(rows)


# --- presets ---------------------------------------------------------------
# These reproduce, exactly, what each production script does today, so that
# switching to the library is not silently a change of numerics.

def legacy_core(chi: int = 400, cutoff: float = 1e-12) -> CompressionPlan:
    """The truncation scheme of ``test_tem_mpo_SPL_TN.py``.

    Post-hoc compression everywhere, one chi for every object, exact SVD,
    cutoff 1e-12.
    """
    p = CompressionPolicy(max_bond=chi, cutoff=cutoff,
                          method="svd", fused=False)
    return CompressionPlan(layer_mpo=p, noise_mpo=p, map_mpo=p,
                           state=p, observable=p, gate_split=p)


def paper_appendix_p(chi: int = 400,
                     exact_bond: int = 4,
                     state_chi: Optional[int] = None) -> CompressionPlan:
    """The truncation scheme of ``reproduce_fig3_full.py`` (paper App. P).

    Randomized SVD with cutoff 0 throughout; the circuit-layer and noise MPOs
    are capped at their exact bond (4), so those compressions are lossless;
    only ``map_mpo`` is capped at chi.  The state keeps the core script's
    post-hoc exact-SVD path but with cutoff 0.
    """
    if state_chi is None:
        state_chi = chi
    exact = CompressionPolicy(max_bond=exact_bond, cutoff=0.0,
                              method="rsvd", fused=True)
    heavy = CompressionPolicy(max_bond=chi, cutoff=0.0,
                              method="rsvd", fused=True)
    state = CompressionPolicy(max_bond=state_chi, cutoff=0.0,
                              method="svd", fused=False)
    return CompressionPlan(layer_mpo=exact, noise_mpo=exact, map_mpo=heavy,
                           state=state, observable=state, gate_split=state)


def exact_plan() -> CompressionPlan:
    """No truncation anywhere.  Only tractable at small n; the test oracle."""
    return CompressionPlan(*(EXACT,) * 6)


def clifford_plan(chi: int = 700, exact_bond: int = 4,
                  cutoff: float = 1e-12, method: str = "svd") -> CompressionPlan:
    """The scheme for the Fig. 4 stabiliser run.

    Two deliberate departures from :func:`paper_appendix_p`:

    *Exact SVD, not randomized.*  Here the objects that get truncated are
    tiny -- a Clifford layer maps a product Pauli to a product Pauli, so
    vec(B) stays bond 1 -- and every compression is a rank-1 decision that
    rsvd would only make noisier.  ``chi`` is still carried, since the paper
    runs Fig. 4 at bond 700, so a run records whether the cap was ever
    approached rather than assuming it was not.

    *A zero cutoff on the MPOs, a finite one on the MPS.*  Lambda^-1 and
    M^dag both sit within ~1e-3 of the identity, so their non-leading singular
    values -- which carry the entire noise signal -- are 1e-5 to 1e-15
    *relative* to the leading one, and a relative cutoff discards signal
    rather than noise.  Measured at n = 6, a 1e-12 cutoff moves a single
    layer's amplification by 5e-9 and the depth-5 answer by 3e-10; on the
    standalone M^dag of Appendix M at n = 4 it costs 1e-7.  The MPS objects
    have no such structure -- their exact rank is 1 -- so they keep the finite
    cutoff, which is what truncates them back to bond 1 instead of letting
    them drift up to the cap.
    """
    # ``method`` reaches only the accumulating map, which is the one object
    # big enough for the choice to cost anything.  Appendix P uses rsvd there;
    # at these sizes it is the difference between hours and days, and because
    # the closed form is known the accuracy it trades away is measurable
    # rather than assumed.
    exact = CompressionPolicy(max_bond=exact_bond, cutoff=0.0,
                              method="svd", fused=True)
    heavy = CompressionPolicy(max_bond=chi, cutoff=0.0,
                              method=method, fused=True)
    mps = CompressionPolicy(max_bond=chi, cutoff=cutoff,
                            method="svd", fused=True)
    return CompressionPlan(layer_mpo=exact, noise_mpo=exact, map_mpo=heavy,
                           state=mps, observable=mps, gate_split=mps)
