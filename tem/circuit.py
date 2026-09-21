"""Circuits as sequences of noise-bearing layers.

The unit of a TEM circuit is **not** a time step -- it is a *noise-bearing
sub-layer*: a block of unitaries followed by one SPL channel.  That granularity
is dictated by the recursion

    M_l = V_l M_{l-1} V_l^-1 Lambda_l^-1,

which consumes exactly one (unitary, channel) pair per iteration.  It is also
what the paper's Fig. 3 caption specifies: an independent channel after every
*unique* cnot layer, so one TFIM Trotter step is four layers, not one.

Note what is deliberately absent: there is no constraint that a layer's gates
act on disjoint qubits.  ``tem_library_2`` enforced that, and it would reject
the paper's own circuit, whose first sub-layer is an R_X on every qubit
followed by a cnot layer on the same qubits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np

from .channels import SPLChannel


# --- gate matrices ---------------------------------------------------------
def rx(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta):
    return np.array([[np.exp(-1j * theta / 2), 0],
                     [0, np.exp(1j * theta / 2)]], dtype=complex)


CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)      # control q0, target q1


def even_links(n):
    return [(q, q + 1) for q in range(0, n - 1, 2)]


def odd_links(n):
    return [(q, q + 1) for q in range(1, n - 1, 2)]


# --- layers ----------------------------------------------------------------
@dataclass(frozen=True)
class Layer:
    """One unitary block plus the SPL channel that follows it.

    ``ops`` is an ordered tuple of gate operations,
        ``("1q", q, U)``          single-qubit U on qubit q
        ``("2q", q0, q1, U2)``    two-qubit U2 on the adjacent pair (q0, q1)
    applied left to right.  ``channel`` is this layer's noise; carrying it per
    layer is what allows the paper's two distinct noise models, one per unique
    cnot layer.
    """

    ops: Tuple
    channel: SPLChannel
    name: str = ""

    def __len__(self):
        return len(self.ops)

    def as_dict(self) -> dict:
        """The root script's layer format, for cross-checking."""
        return {"ops": list(self.ops), "gens": self.channel.to_dicts(),
                "name": self.name}


@dataclass(frozen=True)
class Circuit:
    """An ordered sequence of noise-bearing layers on ``n_qubits`` qubits."""

    n_qubits: int
    layers: Tuple[Layer, ...]
    name: str = ""
    meta: dict = field(default_factory=dict, compare=False)

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return Circuit(self.n_qubits, self.layers[i], self.name, self.meta)
        return self.layers[i]

    def __iter__(self):
        return iter(self.layers)

    @property
    def depth(self) -> int:
        """Number of noise-bearing layers -- the L of the recursion."""
        return len(self.layers)

    def as_dicts(self) -> list:
        return [L.as_dict() for L in self.layers]

    def __repr__(self):
        return (f"Circuit(n={self.n_qubits}, depth={self.depth}"
                + (f", {self.name!r}" if self.name else "") + ")")


# --- builders --------------------------------------------------------------
def tfim_trotter(n, n_steps, h, J, dt, channel_even, channel_odd):
    """Paper Fig. 3(a): TFIM Trotter dynamics, four sub-layers per step.

    The caption gives an R_X(2 h dt) on every qubit plus two pairwise ZZ blocks
    (even links, then odd), "each consisting of two repeated cnot layers
    intervened by the unitary rotation R_Z(-2 J dt)".  Using

        exp(-i phi Z_c Z_t / 2) = CNOT . R_Z(phi)_t . CNOT

    a ZZ block is cnot-layer, R_Z-layer, cnot-layer, and splitting the step at
    its four cnot layers gives:

        1: R_X(2h dt) all qubits, cnot(even)        -> channel_even
        2: R_Z(-2J dt) on even targets, cnot(even)  -> channel_even
        3: cnot(odd)                                -> channel_odd
        4: R_Z(-2J dt) on odd targets, cnot(odd)    -> channel_odd

    The R_X layer is placed first within the step; the caption does not fix
    that ordering, so it is a Trotter choice of ours.
    """
    theta_x, phi_z = 2.0 * h * dt, -2.0 * J * dt
    ev, od = even_links(n), odd_links(n)
    layers = []
    for _ in range(n_steps):
        layers += [
            Layer(tuple([("1q", q, rx(theta_x)) for q in range(n)]
                        + [("2q", c, t, CNOT) for c, t in ev]),
                  channel_even, "RX + cnot(even)"),
            Layer(tuple([("1q", t, rz(phi_z)) for _c, t in ev]
                        + [("2q", c, t, CNOT) for c, t in ev]),
                  channel_even, "RZ + cnot(even)"),
            Layer(tuple(("2q", c, t, CNOT) for c, t in od),
                  channel_odd, "cnot(odd)"),
            Layer(tuple([("1q", t, rz(phi_z)) for _c, t in od]
                        + [("2q", c, t, CNOT) for c, t in od]),
                  channel_odd, "RZ + cnot(odd)"),
        ]
    return Circuit(n, tuple(layers), name="tfim",
                   meta={"h": h, "J": J, "dt": dt, "n_steps": n_steps,
                         "sublayers_per_step": 4})


SUBLAYERS_PER_TROTTER_STEP = 4


def ry_cz(n, depth, channel, seed=42):
    """The pre-paper regression circuit: a random-angle R_Y layer on every
    qubit followed by an ascending CZ chain, one channel per layer."""
    rng = np.random.default_rng(seed)
    layers = []
    for _ in range(depth):
        angles = rng.uniform(0, 2 * np.pi, n)
        ops = tuple([("1q", q, ry(a)) for q, a in enumerate(angles)]
                    + [("2q", q, q + 1, CZ) for q in range(n - 1)])
        layers.append(Layer(ops, channel, "ry+cz"))
    return Circuit(n, tuple(layers), name="ry_cz", meta={"seed": seed})
