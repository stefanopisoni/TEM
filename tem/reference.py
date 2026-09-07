"""Reference arms: what TEM is compared *against*.

Three things live here, deliberately separated from the mitigation map:

``exact_statevector``
    A dense 2^n noiseless simulation.  Exponential and therefore only a
    reference, but it is the one arm with no tensor-network approximation at
    all, so it pins the ideal curve independently of chi.

``pec``
    Probabilistic error cancellation, TEM's competitor: sample a
    quasiprobability component of each inverse noise layer, apply it as a
    Pauli on the device, and reweight.  Its overhead is gamma_PEC^L against
    TEM's sqrt of that, which is the whole point of the comparison.

**Light-cone truncation belongs here and nowhere else.**  It is a statement
about which gates can affect a given observable in an *exact* simulation; the
mitigation map inverts the whole circuit and has no light cone to exploit.
Putting it in this module is what keeps that distinction enforceable.
"""

from __future__ import annotations

import numpy as np

from . import map as _map
from .basis import PAULI_MATRICES, PTM

_PAULI_BITS = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
_BITS_PAULI = {v: k for k, v in _PAULI_BITS.items()}


# --- dense statevector ------------------------------------------------------
def apply_dense_gate(state, gate, sites, n):
    """Apply a 1- or 2-qubit gate to a dense n-qubit state vector."""
    sites = tuple(sites)
    rest = tuple(q for q in range(n) if q not in sites)
    order = sites + rest
    inverse_order = np.argsort(order)
    tensor = state.reshape((2,) * n).transpose(order)
    k = 2 ** len(sites)
    tensor = gate.reshape(k, k) @ tensor.reshape(k, -1)
    return tensor.reshape((2,) * n).transpose(inverse_order).reshape(-1)


def advance_statevector(state, layer, n):
    """Advance a dense noiseless state vector through one layer's unitary."""
    for op in layer.ops:
        if op[0] == "1q":
            _, q, g = op
            state = apply_dense_gate(state, g, (q,), n)
        else:
            _, q0, q1, g = op
            state = apply_dense_gate(state, g, (q0, q1), n)
    return state


def zero_statevector(n):
    v = np.zeros(2 ** n, dtype=complex)
    v[0] = 1.0
    return v


def parity_signs(n):
    """(-1)^{popcount} -- the diagonal of Z^{otimes n}."""
    return (-1.0) ** np.array([int(i).bit_count() for i in range(2 ** n)],
                              dtype=float)


def exact_parity(state, signs=None):
    """<Z^{otimes n}> for a dense pure state."""
    n = int(np.log2(len(state)))
    s = parity_signs(n) if signs is None else signs
    return float(np.dot(s, np.abs(state) ** 2).real)


def exact_statevector(circuit, measure_at=None):
    """Noiseless dense evolution, returning {layer_index: statevector}.

    ``measure_at`` is a set of layer counts to snapshot at; ``None`` snapshots
    only the final state.
    """
    n = circuit.n_qubits
    state = zero_statevector(n)
    want = set(measure_at) if measure_at is not None else {circuit.depth}
    out = {0: state.copy()} if 0 in want else {}
    for i, layer in enumerate(circuit, start=1):
        state = advance_statevector(state, layer, n)
        if i in want:
            out[i] = state.copy()
    return out


# --- PEC --------------------------------------------------------------------
def sample_inverse_component(channel, n, rng):
    """One quasiprobability component of an inverse SPL layer.

    For each generator the absolute normalised inverse coefficients are exactly
    (w, 1-w), the Pauli term carrying the negative sign.  Global phases in
    products of sampled Paulis cancel under conjugation, so only the Pauli
    label per site and an overall sign survive.
    """
    x = np.zeros(n, dtype=np.int8)
    z = np.zeros(n, dtype=np.int8)
    negative = False
    for g in channel:
        if rng.random() < 0.5 * (1.0 - g.eig):
            negative = not negative
            for site, p in zip(g.sites, g.paulis):
                px, pz = _PAULI_BITS[p]
                x[site] ^= px
                z[site] ^= pz
    labels = [_BITS_PAULI[(int(a), int(b))] for a, b in zip(x, z)]
    return (-1.0 if negative else 1.0), labels


def apply_pauli_component(state, labels, policy, rep=PTM):
    """Apply a sampled Pauli string to a state MPS."""
    ops = [("1q", q, PAULI_MATRICES[p]) for q, p in enumerate(labels)
           if p != "I"]
    return _map.apply_ops(state, ops, policy, rep)


def pec_trajectory(circuit, plan, rng, rep=PTM, measure_every=None,
                   observable_mps=None):
    """One PEC circuit sample: noisy evolution with sampled inverse Paulis.

    Yields ``(layer_index, weight, parity)`` at each requested measurement
    point.  ``weight`` is the running quasiprobability factor, whose growth is
    the PEC overhead being paid.
    """
    n = circuit.n_qubits
    state = rep.zero_state(n)
    weight = 1.0
    for li, layer in enumerate(circuit, start=1):
        _map.apply_ops(state, layer.ops, plan.gate_split, rep)
        state = _map.apply_channel(state, layer.channel, n, plan.state, rep)
        sign, paulis = sample_inverse_component(layer.channel, n, rng)
        apply_pauli_component(state, paulis, plan.gate_split, rep)
        weight *= sign * layer.channel.gamma_pec()
        if measure_every and li % measure_every == 0:
            parity = (rep.expect(observable_mps, state, n).real
                      if observable_mps is not None else np.nan)
            yield li, weight, parity
