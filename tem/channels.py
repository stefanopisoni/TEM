"""Sparse Pauli-Lindblad noise, and its exact analytic inverse.

An SPL channel is a product of commuting single-generator maps

    Lambda_k = exp[lambda_k (sigma_k . sigma_k - .)],    lambda_k >= 0,

each acting on one or two neighbouring qubits.  Two facts make this the whole
reason TEM is tractable:

1.  **Each generator is an exact bond-2 MPO** across its support, bond 1
    elsewhere.  Nothing is truncated to represent the noise.

2.  **The inverse is analytic**: lambda -> -lambda.  It is obtained by
    substitution, never by a numerical matrix inverse, so it can neither be
    ill-conditioned nor inherit error from a previous truncation.  The
    resulting map is not CP -- it is a quasi-probability -- which is precisely
    why it can be applied in classical post-processing but not on hardware.

The ordering matters and is a project invariant: **invert first, exactly, at
the level of the individual generator; compose and compress afterwards.**  The
only approximation anywhere in the mitigation map is the SVD in
:mod:`tem.compress`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import quimb.tensor as qtn

from . import basis as _basis

PAULI_LETTERS = ("X", "Y", "Z")

# Legacy rates, used only by the ry+cz regression circuit.
LEGACY_SINGLE_RATES = {"X": 0.015, "Y": 0.015, "Z": 0.020}
LEGACY_DOUBLE_RATE = 0.025

# Paper Appendix O: weight-1 generators on every qubit, and all nine P(x)Q on
# every nearest-neighbour edge.  That is 3n + 9(n-1) generators -- 111 at
# n = 10, matching the paper's "111 decoherence rates", and 1191 at n = 100.
APPO_SINGLE = (0.001, 0.0009)      # (mean, sd)
APPO_DOUBLE = (0.0004, 0.0006)


@dataclass(frozen=True)
class SPLGenerator:
    """One Lindblad generator: a Pauli string on 1-2 sites, and its rate."""

    sites: tuple
    paulis: tuple
    rate: float                       # lambda_k

    @property
    def eig(self) -> float:
        """PTM eigenvalue on anticommuting Paulis: exp(-2 lambda)."""
        return math.exp(-2.0 * self.rate)

    @property
    def w(self) -> float:
        """Mixing weight of the forward channel, (1 + exp(-2 lambda)) / 2."""
        return 0.5 * (1.0 + self.eig)

    @property
    def w_inverse(self) -> float:
        """Mixing weight of Lambda^-1: (1 + exp(+2 lambda)) / 2 > 1."""
        return 0.5 * (1.0 + 1.0 / self.eig)

    @property
    def weight(self) -> int:
        return len(self.sites)

    def anticommutes_with(self, string: Sequence[str]) -> bool:
        """Does this generator anticommute with a length-n Pauli string?"""
        anti = 0
        for s, p in zip(self.sites, self.paulis):
            a = string[s]
            if a != "I" and p != "I" and a != p:
                anti += 1
        return anti % 2 == 1

    # -- interop with the root script's dict format -------------------------
    def to_dict(self) -> dict:
        return {"sites": self.sites, "paulis": self.paulis,
                "lambda": self.rate, "w": self.w, "eig": self.eig}

    @classmethod
    def from_dict(cls, d: dict) -> "SPLGenerator":
        return cls(tuple(d["sites"]), tuple(d["paulis"]), float(d["lambda"]))


class SPLChannel:
    """A product of commuting :class:`SPLGenerator` maps."""

    def __init__(self, generators: Iterable[SPLGenerator]):
        self.generators = tuple(generators)

    def __len__(self):
        return len(self.generators)

    def __iter__(self):
        return iter(self.generators)

    def __repr__(self):
        w1 = sum(1 for g in self if g.weight == 1)
        return (f"SPLChannel({len(self)} generators: {w1} weight-1 + "
                f"{len(self) - w1} weight-2, gamma_PEC={self.gamma_pec():.4f})")

    def gamma_pec(self) -> float:
        """PEC sampling overhead, exp(2 sum lambda).

        Each generator contributes |w_inv| + |1 - w_inv| = exp(2 lambda).  The
        paper quotes 1.183 / 1.162 for its two n=10 noise layers.
        """
        return float(np.exp(2.0 * sum(g.rate for g in self)))

    def eigenvalue(self, string: Sequence[str]) -> float:
        """PTM eigenvalue on a length-n Pauli string.

        The product of exp(-2 lambda_k) over the generators that anticommute
        with it -- in PTM this is literally one diagonal entry of the channel.
        """
        val = 1.0
        for g in self:
            if g.anticommutes_with(string):
                val *= g.eig
        return val

    def to_dicts(self) -> list:
        return [g.to_dict() for g in self]

    @classmethod
    def from_dicts(cls, ds) -> "SPLChannel":
        return cls(SPLGenerator.from_dict(d) for d in ds)


# --- generator sets --------------------------------------------------------
def appendix_o_generators(n, rng, single=APPO_SINGLE, double=APPO_DOUBLE):
    """Draw the paper's Appendix-O generator set: 3n weight-1 and 9(n-1)
    weight-2, with negative draws reset to zero."""
    m1, s1 = single
    m2, s2 = double
    gens = []
    for q in range(n):
        for P in PAULI_LETTERS:
            gens.append(SPLGenerator((q,), (P,),
                                     max(0.0, float(rng.normal(m1, s1)))))
    for q in range(n - 1):
        for P in PAULI_LETTERS:
            for Q in PAULI_LETTERS:
                gens.append(SPLGenerator((q, q + 1), (P, Q),
                                         max(0.0, float(rng.normal(m2, s2)))))
    return SPLChannel(gens)


def legacy_generators(n, rng):
    """The pre-paper generator set: 3n weight-1 plus one ZZ per edge."""
    gens = []
    for q in range(n):
        for P in PAULI_LETTERS:
            gens.append(SPLGenerator(
                (q,), (P,), float(LEGACY_SINGLE_RATES[P] * rng.uniform(0.7, 1.3))))
    for q in range(n - 1):
        gens.append(SPLGenerator(
            (q, q + 1), ("Z", "Z"),
            float(LEGACY_DOUBLE_RATE * rng.uniform(0.7, 1.3))))
    return SPLChannel(gens)


_RATE_ROW = re.compile(r"^\s*([IXYZ])(\d+)(?:([IXYZ])(\d+))?\s+([0-9.eE+-]+)\s*$")


def parse_rate_table(table: str, one_based: bool = True) -> SPLChannel:
    """Parse an Appendix-O rate table into a channel.

    Rows look like ``X10 0.0`` or ``Z6Y7 0.0009080912917``.  The paper indexes
    qubits from 1; pass ``one_based=False`` for a table that does not.
    """
    gens = []
    for line in table.strip().splitlines():
        if not line.strip():
            continue
        m = _RATE_ROW.match(line)
        if m is None:
            raise ValueError(f"cannot parse rate-table row {line!r}")
        p0, q0, p1, q1, rate = m.groups()
        off = 1 if one_based else 0
        if p1 is None:
            sites, paulis = (int(q0) - off,), (p0,)
        else:
            a, b = int(q0) - off, int(q1) - off
            sites, paulis = ((a, b), (p0, p1)) if a <= b else ((b, a), (p1, p0))
        gens.append(SPLGenerator(sites, paulis, float(rate)))
    return SPLChannel(gens)


# --- MPO construction ------------------------------------------------------
def generator_mpo(gen: SPLGenerator, n: int, rep=None, inverse: bool = False):
    """One generator (or its exact inverse) as a phys-4 MPO.

    Bond 2 across the support, bond 1 elsewhere -- exact in both bases.
    ``shape='lrud'``: edge tensors are (r, u, d) / (l, u, d), middles are
    (l, r, u, d).
    """
    rep = rep if rep is not None else _basis.PTM
    w = gen.w_inverse if inverse else gen.w
    return (_generator_mpo_ptm(gen, n, w, rep) if rep.is_ptm
            else _generator_mpo_vec(gen, n, w))


def _generator_mpo_ptm(gen, n, w, rep):
    """Diagonal in the Pauli basis.

    Lambda_k multiplies a Pauli string by 1 if it commutes with sigma_k and by
    2w - 1 if it anticommutes, so the site tensors are
    d[a] = w + (1 - w) prod_q s_q[a_q]: a sum of two product terms, hence
    bond 2 across the support.

    The bond-2 split is deliberately ASYMMETRIC -- both scalars sit on the
    left site, the right site carries ones -- where the vec builder splits
    symmetrically as sqrt(w), sqrt(1-w).  For the inverse, w_inv > 1 makes
    1 - w_inv negative, so a symmetric split would need the square root of a
    negative number and would drag the pipeline into complex arithmetic.
    Nothing here takes that square root.
    """
    sites, paulis = gen.sites, gen.paulis
    smin, smax = sites[0], sites[-1]
    dt = rep.dtype
    sgn = {s: _basis.commutation_signs(_basis.LABELS.index(p))
           for s, p in zip(sites, paulis)}
    I4 = np.eye(4, dtype=dt)

    arrays = []
    for q in range(n):
        first, last = q == 0, q == n - 1
        if not (smin <= q <= smax):
            arrays.append(I4.reshape(1, 4, 4) if first or last
                          else I4.reshape(1, 1, 4, 4))
        elif smin == smax:
            T = np.diag(_basis.spl_diagonal(
                _basis.LABELS.index(paulis[0]), w)).astype(dt)
            arrays.append(T.reshape(1, 4, 4) if first or last
                          else T.reshape(1, 1, 4, 4))
        else:
            D = np.diag(sgn.get(q, np.ones(4))).astype(dt)
            if q == smin:
                if first:
                    arr = np.zeros((2, 4, 4), dtype=dt)
                    arr[0], arr[1] = w * I4, (1.0 - w) * D
                else:
                    arr = np.zeros((1, 2, 4, 4), dtype=dt)
                    arr[0, 0], arr[0, 1] = w * I4, (1.0 - w) * D
            elif q == smax:
                if last:
                    arr = np.zeros((2, 4, 4), dtype=dt)
                    arr[0], arr[1] = I4, D
                else:
                    arr = np.zeros((2, 1, 4, 4), dtype=dt)
                    arr[0, 0], arr[1, 0] = I4, D
            else:
                arr = np.zeros((2, 2, 4, 4), dtype=dt)
                arr[0, 0], arr[1, 1] = I4, D
            arrays.append(arr)
    return qtn.MatrixProductOperator(arrays, shape="lrud")


def _pauli_super(P):
    """P(.)P as a vec-basis superoperator, row-major alpha = 2a + b."""
    return np.kron(P.conj(), P).astype(complex)


def _generator_mpo_vec(gen, n, w):
    """The same channel in the Liouville basis, split symmetrically."""
    sites, paulis = gen.sites, gen.paulis
    smin, smax = sites[0], sites[-1]
    P_supers = {s: _pauli_super(_basis.SIGMA[_basis.LABELS.index(p)])
                for s, p in zip(sites, paulis)}
    I_super = np.eye(4, dtype=complex)

    arrays = []
    for q in range(n):
        first, last = q == 0, q == n - 1
        if not (smin <= q <= smax):
            arrays.append(I_super.reshape(1, 4, 4) if first or last
                          else I_super.reshape(1, 1, 4, 4))
        elif smin == smax:
            T = w * I_super + (1 - w) * P_supers[smin]
            arrays.append(T.reshape(1, 4, 4) if first or last
                          else T.reshape(1, 1, 4, 4))
        else:
            P_local = P_supers.get(q, I_super)
            sw, sp = np.sqrt(complex(w)), np.sqrt(complex(1 - w))
            if q == smin:
                if first:
                    arr = np.zeros((2, 4, 4), dtype=complex)
                    arr[0], arr[1] = sw * I_super, sp * P_local
                else:
                    arr = np.zeros((1, 2, 4, 4), dtype=complex)
                    arr[0, 0], arr[0, 1] = sw * I_super, sp * P_local
            elif q == smax:
                if last:
                    arr = np.zeros((2, 4, 4), dtype=complex)
                    arr[0], arr[1] = sw * I_super, sp * P_local
                else:
                    arr = np.zeros((2, 1, 4, 4), dtype=complex)
                    arr[0, 0], arr[1, 0] = sw * I_super, sp * P_local
            else:
                arr = np.zeros((2, 2, 4, 4), dtype=complex)
                arr[0, 0], arr[1, 1] = I_super, P_local
            arrays.append(arr)
    return qtn.MatrixProductOperator(arrays, shape="lrud")


# --- general channels given as MPOs -------------------------------------------
def cores_to_mpo(cores):
    """quimb phys-4 MPO (shape 'lrud': up = output, down = input) from cores
    ``A[l, a_out, a_in, r]`` in the PTM basis of :mod:`tem.basis`."""
    arrays = []
    for q, A in enumerate(cores):
        B = np.asarray(A).transpose(0, 3, 1, 2)
        if q == 0:
            B = B[0]
        elif q == len(cores) - 1:
            B = B[:, 0]
        arrays.append(B)
    return qtn.MatrixProductOperator(arrays, shape="lrud")


class MPOChannel:
    """A noise channel that is not a product of commuting Pauli generators,
    given by its PTM as an MPO together with the MPO of its inverse.

    This is the form in which a learned channel arrives (``ssp_learning``: a
    CPTP model fitted to two-qubit data, and its inverse).  ``forward`` and
    ``inverse`` are lists of cores ``A[l, a_out, a_in, r]``.

    **Adjoint.**  The observable-side routes need ``(Lambda^-1)^dag``, which in
    the orthonormal Pauli basis is the transpose of the PTM.  An SPL channel is
    diagonal, so the distinction never arose; a general channel (coherent
    errors, correlated non-Pauli terms) is not symmetric, and using
    ``Lambda^-1`` there gives a wrong answer.  :meth:`mpo` returns the right
    object for each route.
    """

    def __init__(self, forward, inverse, label="learned"):
        self.forward = [np.asarray(A) for A in forward]
        self.inverse = [np.asarray(A) for A in inverse]
        self.label = label

    def mpo(self, inverse=False, adjoint=False):
        cores = self.inverse if inverse else self.forward
        if adjoint:
            cores = [A.transpose(0, 2, 1, 3) for A in cores]
        return cores_to_mpo(cores)

    @property
    def n_qubits(self):
        return len(self.forward)

    def bond(self, inverse=False):
        cores = self.inverse if inverse else self.forward
        return max(A.shape[3] for A in cores[:-1])

    def __len__(self):
        return 1

    def __repr__(self):
        return (f"MPOChannel({self.label!r}, n={self.n_qubits}, bond {self.bond()}, "
                f"inverse bond {self.bond(inverse=True)})")

    def to_dicts(self) -> list:
        return [{"mpo_channel": self.label, "bond": self.bond(),
                 "inverse_bond": self.bond(inverse=True)}]
