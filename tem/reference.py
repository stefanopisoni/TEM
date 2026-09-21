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


def exact_expectation(state, pauli_terms, n):
    """``<psi|A|psi>`` for ``A = sum_i c_i P_i`` on a dense pure state.

    Each Pauli string is applied to the state rather than materialised as a
    2^n x 2^n matrix, so this costs O(k 2^n) for k terms.  Used for the
    noiseless reference arm, where the state is pure and no density matrix is
    needed -- evolving one as a phys-4 MPS instead would carry bond up to
    (2^(n/2))^2 and truncate, which is precisely the error this avoids.
    """
    total = 0.0
    for c, string in pauli_terms:
        if len(string) != n:
            raise ValueError(f"term {string!r} is not {n} characters")
        v = np.asarray(state, dtype=complex)
        for q, letter in enumerate(string):
            if letter == "I":
                continue
            v = apply_dense_gate(v, PAULI_MATRICES[letter], (q,), n)
        total += float(c) * float(np.vdot(state, v).real)
    return total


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


# --- zero-noise extrapolation -----------------------------------------------
#: The three noise gains of the paper's Fig. 4 (App. L), taken from the
#: hardware experiment it cites.
ZNE_GAINS = (1.0, 1.2, 1.6)


def zne_extrapolate(gains, values):
    """Exponential extrapolation to zero noise: fit log y = c - b G, return e^c.

    For a Pauli string under Pauli noise the model is *exact*, and the
    amplified values obey log y(G) = G log y(1) -- a line through the origin --
    so the fitted intercept is an unbiased estimate of the noiseless value.
    Bias is not what breaks ZNE here; variance is.

    Non-positive values carry no logarithm.  They are dropped, and if fewer
    than two survive the replicate has no extrapolation and returns NaN -- a
    failure that is counted rather than hidden, since at depth it is the
    dominant one.
    """
    gains, values = np.asarray(gains, float), np.asarray(values, float)
    ok = values > 0
    if int(ok.sum()) < 2:
        return np.nan
    slope, intercept = np.polyfit(gains[ok], np.log(values[ok]), 1)
    return float(np.exp(intercept))


def zne_bootstrap(means, n_shots, gains=ZNE_GAINS, n_boot=100, rng=None):
    """The paper's App. L protocol, on +-1 measurement outcomes.

    ``means`` are the true amplified expectation values, one per gain; for a
    stabiliser circuit under gain G the noise rates scale by G, so each Pauli
    factor becomes ``f^G`` and the mean is ``<O>_noisy^G``.  One shot set of
    ``n_shots`` outcomes is drawn per gain (a +-1 sample is a binomial count,
    so it is drawn as one), the outcomes are resampled ``n_boot`` times, each
    resampled tuple is extrapolated, and the reported value is the median of
    that set with the central 68% as the error bar -- "throw away the 16%
    largest and 16% smallest".

    Returns ``(median, lo, hi, observed, failures, dropped)``.  ``dropped`` is
    how many of the ``n_boot x len(gains)`` resampled values came out
    non-positive and so carried no logarithm -- at depth this is not rare and
    it is what turns a three-point extrapolation into a two-point one, so it
    is recorded rather than left implicit.  ``failures`` counts the replicates
    where fewer than two survived and no extrapolation exists at all.
    """
    rng = rng if rng is not None else np.random.default_rng()
    means = np.asarray(means, float)
    observed = (2.0 * rng.binomial(n_shots, 0.5 * (1.0 + means)) - n_shots) / n_shots
    draws = np.empty((n_boot, len(means)))
    for i, y in enumerate(observed):
        draws[:, i] = (2.0 * rng.binomial(n_shots, 0.5 * (1.0 + y), size=n_boot)
                       - n_shots) / n_shots
    vals = np.array([zne_extrapolate(gains, row) for row in draws])
    good = vals[np.isfinite(vals)]
    failures = int(n_boot - good.size)
    dropped = int((draws <= 0.0).sum())
    if good.size == 0:
        return np.nan, np.nan, np.nan, observed, failures, dropped
    return (float(np.median(good)), float(np.percentile(good, 16)),
            float(np.percentile(good, 84)), observed, failures, dropped)
