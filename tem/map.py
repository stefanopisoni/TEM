"""The TEM mitigation map, and the forward evolution it inverts.

For a circuit of L noise-bearing layers, layer l being a unitary block V_l
followed by an SPL channel Lambda_l, the mitigation map is built by the
middle-out recursion of the paper (Eq. 1, App. G):

    M_l = V_l . M_{l-1} . V_l^-1 . Lambda_l^-1,        M_1 = Lambda_1^-1,

whose adjoint, used on the observable side, is

    M_l^dag = Lambda_l^-1 . V_l . M_{l-1}^dag . V_l^-1.

Three routes compute the same scalar and cross-check each other:

``mitigate_state``       apply M to the noisy state          (state side)
``apply_to_observable``  push M^dag's factors through A      (observable side)
``build_mpo``            build M^dag standalone, then apply  (observable side)

Only the observable-side routes correspond to what a hardware experiment does:
A is back-propagated classically once the noise is characterised, while the
shots come from the physical noisy state.  ``mitigate_state`` exists as an
independent check.  ``build_mpo`` is observable-agnostic and can be reused
across many observables against one circuit; ``apply_to_observable`` is cheaper
but its bond is governed by the light cone of the specific observable.

**Invariant.**  Lambda_l^-1 is always obtained analytically per generator
(lambda -> -lambda, see :mod:`tem.channels`) and only then composed and
compressed.  Inversion never acts on a composed or already-truncated object,
so it can neither be ill-conditioned nor inherit truncation error.  Every
approximation in this module is an SVD governed by :mod:`tem.compress`.
"""

from __future__ import annotations

import numpy as np

from . import channels as _ch
from .basis import PTM
from .compress import CompressionPlan, legacy_core


# --- layer algebra on a state MPS -------------------------------------------
def apply_ops(state, ops, policy, rep=PTM, inverse=False):
    """Apply a layer's unitary block to a state MPS, in place.

    ``inverse=True`` gives V^-1(.) = U^dag (.) U: the ops reversed, each gate
    daggered.  1q gates never grow a bond and are contracted exactly; 2q gates
    are split under ``policy``.
    """
    seq = reversed(ops) if inverse else ops
    for op in seq:
        if op[0] == "1q":
            _, q, U = op
            state.gate_(rep.gate_1q(U.conj().T if inverse else U),
                        where=(q,), contract=True)
        else:
            _, q0, q1, U2 = op
            state.gate_(rep.gate_2q(U2.conj().T if inverse else U2),
                        where=(q0, q1), contract="split", **policy.gate_opts())
    return state


def apply_channel(state, channel, n, policy, rep=PTM, inverse=False):
    """Sweep the channel's bond-2 generator MPOs over a state MPS."""
    for g in channel:
        state = policy.apply(_ch.generator_mpo(g, n, rep, inverse=inverse),
                             state)
    return state


def evolve(circuit, plan, rep=PTM, noiseless=False, initial=None):
    """Forward evolution from |0..0>, layer by layer.

    ``noiseless=True`` skips every channel, giving the exact reference state.
    Pass ``initial`` to continue an existing trajectory -- which is what a
    Trotter sweep does to avoid re-running earlier steps.
    """
    n = circuit.n_qubits
    state = rep.zero_state(n) if initial is None else initial
    for L in circuit:
        apply_ops(state, L.ops, plan.gate_split, rep)
        if not noiseless:
            state = apply_channel(state, L.channel, n, plan.state, rep)
    return state


# --- state-side mitigation ---------------------------------------------------
def mitigate_state(noisy, circuit, plan, rep=PTM):
    """Apply M to a noisy state MPS, returning the mitigated state.

    Acting right-to-left with the recursion gives the factor sequence
        phase 1 (l = L..2):  Lambda_l^-1 then V_l^-1
        then:                Lambda_1^-1
        phase 2 (l = 2..L):  V_l
    """
    n, depth = circuit.n_qubits, circuit.depth
    state = noisy.copy()
    for l in range(depth - 1, 0, -1):
        state = apply_channel(state, circuit[l].channel, n, plan.state, rep,
                              inverse=True)
        state = apply_ops(state, circuit[l].ops, plan.gate_split, rep,
                          inverse=True)
    state = apply_channel(state, circuit[0].channel, n, plan.state, rep,
                          inverse=True)
    for l in range(1, depth):
        state = apply_ops(state, circuit[l].ops, plan.gate_split, rep)
    return state


# --- observable-side, direct -------------------------------------------------
def _inverse_channel(state, channel, n, policy, rep, prebuilt):
    """Lambda^-1 on a state: as one prebuilt MPO if offered, else generator by
    generator.

    The two are the same operator.  Lambda^-1 for SPL noise has an exact bond
    of 4, so composing its generators into one MPO at cap 4 discards nothing;
    what the prebuilt form saves is the repetition -- the paper's circuits
    carry one channel per *unique* cnot layer, so a 100-layer, 1191-generator
    circuit sweeps two MPOs instead of 119,100.
    """
    if prebuilt is not None:
        hit = prebuilt.get(id(channel))
        if hit is not None:
            return policy.apply(hit, state)
    return apply_channel(state, channel, n, policy, rep, inverse=True)


def apply_to_observable(obs_mps, circuit, plan, rep=PTM, noise_inverse=None):
    """Push M^dag's factors through vec(A), giving vec(B) = M^dag(A).

    From the adjoint recursion, right-to-left on A:
        phase 1: V_L^-1, ..., V_2^-1
        then:    Lambda_1^-1
        phase 2: V_2, Lambda_2^-1, ..., V_L, Lambda_L^-1

    ``noise_inverse`` optionally maps ``id(channel)`` to a prebuilt Lambda^-1
    MPO (see :func:`tem.stabiliser.inverse_channel_mpos`); it changes only how
    often that MPO is assembled, not the arithmetic applied to the observable.
    """
    n, depth = circuit.n_qubits, circuit.depth
    state = obs_mps.copy()
    for l in range(depth - 1, 0, -1):
        state = apply_ops(state, circuit[l].ops, plan.gate_split, rep,
                          inverse=True)
    state = _inverse_channel(state, circuit[0].channel, n, plan.observable,
                             rep, noise_inverse)
    for l in range(1, depth):
        state = apply_ops(state, circuit[l].ops, plan.gate_split, rep)
        state = _inverse_channel(state, circuit[l].channel, n, plan.observable,
                                 rep, noise_inverse)
    return state


# --- observable-side, standalone MPO ----------------------------------------
def layer_mpo(ops, n, policy, rep=PTM, inverse=False):
    """A layer's unitary V_l (or V_l^-1) as one phys-4 MPO.

    Its exact bond is at most 4 for a nearest-neighbour layer, so a policy
    capped at 4 is lossless here -- see ``compress.paper_appendix_p``.
    """
    M = rep.identity_mpo(n)
    seq = reversed(ops) if inverse else ops
    for op in seq:
        if op[0] == "1q":
            _, q, U = op
            factor = rep.gate_1q_mpo(U.conj().T if inverse else U, q, n)
        else:
            _, q0, _q1, U2 = op
            factor = rep.gate_2q_mpo(U2.conj().T if inverse else U2, q0, n)
        M = policy.apply(factor, M)
    return M


def channel_inverse_mpo(channel, n, policy, rep=PTM):
    """Lambda^-1 = prod_k Lambda_k^-1 as one MPO.  Exact bond 4 for SPL."""
    M = rep.identity_mpo(n)
    for g in channel:
        M = policy.apply(_ch.generator_mpo(g, n, rep, inverse=True), M)
    return M


def extend_mpo(M, layers, n, plan, rep=PTM, noise_inverse=None, hook=None):
    """Continue the middle-out recursion on an existing M^dag.

    The recursion depends only on M_{l-1}^dag and layer l, so extending a
    cached M^dag by further layers is identical to rebuilding it from layer 1,
    compressions included -- the sequence of operations is the same.

    This is what makes a Trotter sweep O(T) rather than O(T^2): the recursion
    already passes through M^dag at every intermediate depth, and those are
    exactly the depths a sweep plots.  It is not an approximation, it is not
    discarding the intermediates.

    ``noise_inverse`` maps ``id(channel)`` to a prebuilt Lambda^-1 MPO; the
    paper's circuits carry one channel per *unique* cnot layer, so without it
    a 100-layer run recomposes the same 1191-generator MPO 100 times.
    ``hook(layer_index, M)`` is called after each layer, which is where a long
    run gets its progress and its checkpoints.
    """
    for i, L in enumerate(layers, start=1):
        noise_inv = None if noise_inverse is None else noise_inverse.get(id(L.channel))
        if noise_inv is None:
            noise_inv = channel_inverse_mpo(L.channel, n, plan.noise_mpo, rep)
        V = layer_mpo(L.ops, n, plan.layer_mpo, rep)
        V_inv = layer_mpo(L.ops, n, plan.layer_mpo, rep, inverse=True)
        M = plan.map_mpo.apply(M, V_inv)      # M . V^-1
        M = plan.map_mpo.apply(V, M)          # V . (M . V^-1)
        M = plan.map_mpo.apply(noise_inv, M)  # Lambda^-1 . (...)
        if hook is not None:
            hook(i, M)
    return M


def build_mpo(circuit, plan, rep=PTM, noise_inverse=None, hook=None):
    """M^dag as a single MPO, by the middle-out recursion from M_1^dag."""
    n = circuit.n_qubits
    first = None if noise_inverse is None else noise_inverse.get(id(circuit[0].channel))
    M = (first.copy() if first is not None
         else channel_inverse_mpo(circuit[0].channel, n, plan.noise_mpo, rep))
    return extend_mpo(M, circuit.layers[1:], n, plan, rep, noise_inverse, hook)


# --- a small carrier for the sweep ------------------------------------------
class MitigationMap:
    """M^dag as a standalone MPO, extendable layer by layer.

    Holds the plan and representation so a sweep does not have to thread them
    through every call, and records the bond actually reached at each depth --
    which is the difference between "this point is physics" and "this point is
    truncation error".
    """

    def __init__(self, circuit, plan=None, rep=PTM, noise_inverse=None):
        self.circuit = circuit
        self.plan = plan if plan is not None else legacy_core()
        self.rep = rep
        self.noise_inverse = noise_inverse
        self.mpo = None
        self.depth_built = 0
        self.bond_history = []

    def _noise_inv(self, channel):
        hit = None if self.noise_inverse is None else self.noise_inverse.get(id(channel))
        return hit.copy() if hit is not None else channel_inverse_mpo(
            channel, self.circuit.n_qubits, self.plan.noise_mpo, self.rep)

    def extend_to(self, depth, hook=None):
        """Build or extend M^dag up to ``depth`` layers.  Returns self."""
        if depth < self.depth_built:
            raise ValueError("cannot shrink a MitigationMap; build a new one")
        if depth == self.depth_built:
            return self
        n = self.circuit.n_qubits
        if self.mpo is None:
            self.mpo = self._noise_inv(self.circuit[0].channel)
            self.depth_built = 1
            self.bond_history.append(self.mpo.max_bond())
            if hook is not None:
                hook(1, self.mpo)
        new = self.circuit.layers[self.depth_built:depth]
        if new:
            offset = self.depth_built
            self.mpo = extend_mpo(
                self.mpo, new, n, self.plan, self.rep, self.noise_inverse,
                None if hook is None else (lambda i, M: hook(offset + i, M)))
            self.depth_built = depth
            self.bond_history.append(self.mpo.max_bond())
        return self

    # -- checkpointing ---------------------------------------------------------
    def state(self) -> dict:
        """The built map as plain arrays, for a checkpoint; see :meth:`restore`.

        Each site tensor is stored in (left, right, up, down) order, so the
        record does not depend on quimb's randomly named bond indices.  At
        n = 100 and bond 700 this is ~6 GB in float64 -- the map itself, not
        the ~100 GB bond-2800 intermediate a layer passes through -- which is
        what makes a run measured in days survivable past its wall clock.
        """
        out = {"map_depth_built": np.array(self.depth_built),
               "map_bond_history": np.array(self.bond_history, dtype=int)}
        if self.mpo is None:
            return out
        M, n = self.mpo, self.circuit.n_qubits
        out["map_ind_ids"] = np.array([M.upper_ind_id, M.lower_ind_id,
                                       M.site_tag_id])
        for i in range(n):
            order = ([M.bond(i - 1, i)] if i > 0 else []) \
                + ([M.bond(i, i + 1)] if i < n - 1 else []) \
                + [M.upper_ind(i), M.lower_ind(i)]
            out[f"map_site_{i:04d}"] = M[M.site_tag(i)].transpose(*order).data
        return out

    def restore(self, state) -> "MitigationMap":
        """Reinstate a map recorded by :meth:`state`.  Returns self.

        Extending the restored map is the same recursion as extending the
        original, so a resumed sweep reproduces an uninterrupted one -- to
        round-off, not bit for bit: the live tensors are strided views into
        the SVD's buffers, the restored ones are contiguous, and BLAS sums the
        next contraction in a different order (~1e-14 relative, measured).
        """
        import quimb.tensor as qtn

        self.depth_built = int(state["map_depth_built"])
        self.bond_history = [int(b) for b in state["map_bond_history"]]
        if self.depth_built == 0:
            self.mpo = None
            return self
        upper, lower, site = (str(s) for s in state["map_ind_ids"])
        arrays = [np.asarray(state[f"map_site_{i:04d}"])
                  for i in range(self.circuit.n_qubits)]
        self.mpo = qtn.MatrixProductOperator(
            arrays, shape="lrud", upper_ind_id=upper, lower_ind_id=lower,
            site_tag_id=site)
        return self

    def observable(self, obs_mps):
        """vec(B) = M^dag(A) for an observable MPS, compressed per the plan."""
        if self.mpo is None:
            raise RuntimeError("call extend_to() first")
        return self.plan.observable.apply(self.mpo, obs_mps)

    @property
    def max_bond(self):
        return None if self.mpo is None else self.mpo.max_bond()

    def hit_cap(self):
        """True when the map saturated its bond cap -- a truncation warning."""
        cap = self.plan.map_mpo.max_bond
        return cap is not None and self.max_bond is not None \
            and self.max_bond >= cap

    def __repr__(self):
        return (f"MitigationMap(depth_built={self.depth_built}, "
                f"max_bond={self.max_bond}, hit_cap={self.hit_cap()})")
