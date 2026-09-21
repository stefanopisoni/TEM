"""Informationally complete POVM frames.

A single-qubit IC-POVM is a set of effects {Pi_k} summing to the identity,
together with duals {D_k} satisfying the frame condition

    rho = sum_k Tr[rho Pi_k] D_k.

Informational completeness is all TEM needs to stay *unbiased*; the frame only
sets the variance.  That is the whole reason a frame is a tunable object here
rather than a constant.

Two frames are provided:

``SICFrame``
    The tetrahedral SIC-POVM, 4 rank-1 effects with D_k = 6 Pi_k - I.
    Symmetric, so every Pauli direction costs the same: the per-qubit second
    moment E_k[(Tr[D_k sigma_a])^2] is 3 for every a, and a weight-w Pauli
    costs 3^w in variance -- 3^10 = 59049 for Z^{otimes 10}.

``PauliFrame``
    The paper's randomised Pauli measurement (App. A, Eqs. A.2-A.4), with
    *tunable* basis probabilities:

        Pi_{a,+-} = p_a |a,+-><a,+-|,     D_{a,+-} = (I +- sigma_a / p_a) / 2

    IC for any p_a > 0, so TEM stays unbiased, but the per-qubit second moment
    for a sigma_a factor is now 1/p_a.  Biasing towards the observable's own
    basis is what makes the paper's weight-10 observable affordable:
    (0.001, 0.001, 0.998) gives 1/p_z^10 = 1.02 instead of 3^10.

The price is symmetric, and it is the project's central open problem: a
sigma_x factor then costs 1/p_x = 1000, so the frame must be matched to where
**B = M^dag(A)** carries weight, which for depth > 1 is not where A carries it.
See :mod:`tem.weights` for the readout that answers this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .basis import I2, X, Y, Z, PTM

_LETTER_SIGMA = (("X", X), ("Y", Y), ("Z", Z))


class Frame:
    """Base class: effects, duals, and the quantities derived from them."""

    effects: np.ndarray      # (n_outcomes, 2, 2)
    duals: np.ndarray        # (n_outcomes, 2, 2)
    name: str

    def __len__(self):
        return len(self.effects)

    @property
    def n_outcomes(self) -> int:
        return len(self.effects)

    # -- validity -----------------------------------------------------------
    def completeness_defect(self) -> float:
        """max |sum_k Pi_k - I|; zero for a valid POVM."""
        return float(np.abs(self.effects.sum(axis=0) - I2).max())

    def frame_defect(self, rho=None) -> float:
        """max |sum_k Tr[rho Pi_k] D_k - rho| on a probe state."""
        if rho is None:
            rho = np.array([[0.6, 0.2 - 0.3j], [0.2 + 0.3j, 0.4]], dtype=complex)
        rec = sum(np.trace(self.effects[k] @ rho) * self.duals[k]
                  for k in range(self.n_outcomes))
        return float(np.abs(rec - rho).max())

    def validate(self, atol=1e-12):
        """Raise unless the frame is complete and satisfies frame inversion."""
        if self.completeness_defect() > atol:
            raise ValueError(f"{self.name}: effects do not sum to I "
                             f"({self.completeness_defect():.2e})")
        if self.frame_defect() > atol:
            raise ValueError(f"{self.name}: duals fail the frame condition "
                             f"({self.frame_defect():.2e})")
        return self

    # -- variance -----------------------------------------------------------
    def variance_factors(self) -> dict:
        """E_k[(Tr[D_k sigma_a])^2] at rho = I/2, per Pauli letter.

        The factor by which each sigma_a in a Pauli term multiplies the shadow
        variance.  This is what makes or breaks a heavy-weight observable.
        """
        out = {}
        for name, sig in _LETTER_SIGMA:
            out[name] = float(sum(
                np.trace(self.effects[k] @ (I2 / 2)).real
                * np.trace(self.duals[k] @ sig).real ** 2
                for k in range(self.n_outcomes)))
        return out

    def predicted_shadow_norm(self, pauli_terms) -> float:
        """sqrt of the heaviest term's variance factor product.

        Governs the RAW arm.  The MITIGATED arm's variance is set by
        B = M^dag(A), which carries Pauli weight A does not -- use
        :func:`tem.estimator.exact_sd` for that, never this.
        """
        mom = self.variance_factors()
        best = 1.0
        for _c, ps in pauli_terms:
            t = 1.0
            for ch in ps:
                if ch != "I":
                    t *= mom[ch]
            best = max(best, t)
        return float(np.sqrt(best))

    # -- functionals for the estimator kernels ------------------------------
    def effect_functionals(self, rep=None) -> np.ndarray:
        """(n_outcomes, 4): each effect as a per-site trace functional."""
        rep = rep if rep is not None else PTM
        return np.stack([rep.operator_functional(P) for P in self.effects])

    def dual_functionals(self, rep=None) -> np.ndarray:
        """(n_outcomes, 4): each dual as a per-site trace functional.

        In PTM this removes the [0, 2, 1, 3] transpose entirely -- the Pauli
        basis is self-dual up to the per-site factor 2 the covector carries.
        """
        rep = rep if rep is not None else PTM
        if rep.is_ptm:
            return np.stack([rep.operator_functional(D) for D in self.duals])
        perm = np.array([0, 2, 1, 3])
        return np.stack([D.ravel() for D in self.duals])[:, perm]

    def __repr__(self):
        return (f"{type(self).__name__}({self.name!r}, "
                f"{self.n_outcomes} outcomes)")


class SICFrame(Frame):
    """Tetrahedral SIC-POVM: 4 effects, symmetric in every direction."""

    name = "sic"

    def __init__(self):
        dirs = np.array([
            [0, 0, 1],
            [2 * np.sqrt(2) / 3, 0, -1 / 3],
            [-np.sqrt(2) / 3, np.sqrt(6) / 3, -1 / 3],
            [-np.sqrt(2) / 3, -np.sqrt(6) / 3, -1 / 3],
        ])
        self.effects = np.array(
            [(I2 + v[0] * X + v[1] * Y + v[2] * Z) / 4 for v in dirs])
        self.duals = np.array([6 * Pk - I2 for Pk in self.effects])


@dataclass(frozen=True, repr=False)
class PauliFrame(Frame):
    """Randomised Pauli measurement with tunable basis probabilities.

    Outcome ordering is fixed and relied upon elsewhere: basis a in (X, Y, Z)
    occupies rows 2a and 2a+1, for the + and - eigenvectors respectively.
    """

    probs: Tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    name: str = "pauli"

    def __post_init__(self):
        px, py, pz = self.probs
        if not np.isclose(px + py + pz, 1.0):
            raise ValueError(f"basis probs must sum to 1, got {px + py + pz}")
        if min(px, py, pz) <= 0.0:
            raise ValueError("every basis prob must be > 0 for IC")
        eff, dua = [], []
        for (_L, sigma), pa in zip(_LETTER_SIGMA, self.probs):
            _w, v = np.linalg.eigh(sigma)              # eigenvalues [-1, +1]
            for col, sgn in ((1, +1.0), (0, -1.0)):
                ket = v[:, col]
                eff.append(pa * np.outer(ket, ket.conj()))
                dua.append(0.5 * (I2 + sgn * sigma / pa))
        object.__setattr__(self, "effects", np.array(eff))
        object.__setattr__(self, "duals", np.array(dua))

    def with_probs(self, probs) -> "PauliFrame":
        return PauliFrame(tuple(probs))

    def __repr__(self):
        return (f"PauliFrame(p=({self.probs[0]:.4g}, {self.probs[1]:.4g}, "
                f"{self.probs[2]:.4g}))")


#: The frame used throughout the paper's Fig. 3.
PAPER_FRAME = (0.001, 0.001, 0.998)


def paper_frame() -> PauliFrame:
    return PauliFrame(PAPER_FRAME)


def symmetric_frame(p_xy: float) -> PauliFrame:
    """The one-parameter family p_x = p_y = p_xy, p_z = 1 - 2 p_xy.

    This is the family :func:`tem.weights.optimal_symmetric_frame` searches:
    for a Z-heavy observable the only meaningful freedom is how much
    probability to leave for the x/y bases that B leaks into.
    """
    return PauliFrame((p_xy, p_xy, 1.0 - 2.0 * p_xy))


def build_frame(kind="pauli", probs=PAPER_FRAME) -> Frame:
    """Frame by name -- the library form of the script's ``POVM_KIND``."""
    if kind == "sic":
        return SICFrame()
    if kind == "pauli":
        return PauliFrame(tuple(probs))
    raise ValueError(f"unknown frame {kind!r}; use 'sic' or 'pauli'")
