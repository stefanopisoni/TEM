"""Observables as Pauli sums.

A Hermitian observable H = sum_i c_i P_i is declared once, independently of n,
as a list of ``(coefficient, ((qubit, "I/X/Y/Z"), ...))`` terms; any qubit not
mentioned in a term is implicitly the identity.  Everything downstream -- the
support, the length-n Pauli strings, the MPS -- is derived, so changing the
observable means changing one object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Observable:
    """A Pauli sum, plus a display label."""

    terms: Tuple
    label: str = ""
    name: str = ""

    def __len__(self):
        return len(self.terms)

    @property
    def support(self) -> Tuple[int, ...]:
        """Sorted qubit indices touched by any non-identity Pauli."""
        sites = set()
        for _c, term in self.terms:
            for q, p in term:
                if p != "I":
                    sites.add(q)
        return tuple(sorted(sites))

    def pauli_strings(self, n) -> list:
        """Each term as ``(coefficient, length-n 'I/X/Y/Z' string)``."""
        out = []
        for c, term in self.terms:
            s = ["I"] * n
            for q, p in term:
                s[q] = p
            out.append((c, "".join(s)))
        return out

    def as_mps(self, n, rep):
        """This observable as a phys-4 MPS in the given representation."""
        return rep.observable(self.pauli_strings(n), n)

    def max_weight(self) -> int:
        return max((sum(1 for _q, p in t if p != "I") for _c, t in self.terms),
                   default=0)


def global_z(n) -> Observable:
    """Z^{otimes n} -- the paper's Fig. 3 observable."""
    return Observable(((1.0, tuple((q, "Z") for q in range(n))),),
                      label=r"$Z^{\otimes %d}$" % n, name=f"z{n}")


def xx_plus_zz() -> Observable:
    """X_0 X_1 + Z_0 Z_1 -- the pre-paper regression observable."""
    return Observable(((1.0, ((0, "X"), (1, "X"))),
                       (1.0, ((0, "Z"), (1, "Z")))),
                      label=r"$X_0 X_1 + Z_0 Z_1$", name="obs1")
