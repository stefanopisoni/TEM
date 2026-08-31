"""
Informationally Complete (IC) POVM module.

An IC POVM {Π_k} spans B(H).  Dual operators {D_k} satisfy:
    Σ_k D_k Tr[Π_k ρ] = ρ   (frame condition)

For n qubits, outcomes are sampled from the FULL JOINT distribution:
    p(k0,…,k_{n-1}) = Tr[ρ  Π_{k0}⊗…⊗Π_{k_{n-1}}]

Estimator (big-endian Pauli basis):
    ⟨O⟩ ≈ (1/S) Σ_shots Σ_α O_vec[α] Π_m d_tr[k_m, α_m]

References: Filippov et al., arXiv:2307.11740, Appendices A–B.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


# ── Abstract base ─────────────────────────────────────────────────────────────

class ICPOVM(ABC):
    @property
    @abstractmethod
    def n_outcomes(self) -> int: ...

    @property
    @abstractmethod
    def effects(self) -> np.ndarray: ...   # (n_out, 2, 2)

    @property
    def dual_operators(self) -> np.ndarray:
        return dual_operators(self.effects)

    def sample(self, rho: np.ndarray, n_shots: int,
               rng: Optional[np.random.Generator] = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        probs = np.einsum('kij,ji->k', self.effects, rho).real
        probs = np.clip(probs, 0., None); probs /= probs.sum()
        return rng.choice(self.n_outcomes, size=n_shots, p=probs)

    def estimate_expectation(self, outcomes: np.ndarray,
                             observable: np.ndarray) -> Tuple[float, float]:
        o_vals = np.einsum('kij,ji->k', self.dual_operators, observable).real
        vals   = o_vals[outcomes]
        return float(vals.mean()), float(vals.std() / np.sqrt(len(vals)))

    def __repr__(self):
        return f"{self.__class__.__name__}(n_outcomes={self.n_outcomes})"


def dual_operators(effects: np.ndarray) -> np.ndarray:
    n_eff, d, _ = effects.shape
    pi_vecs   = effects.reshape(n_eff, d * d)
    F         = pi_vecs.T.conj() @ pi_vecs
    dual_vecs = (np.linalg.pinv(F) @ pi_vecs.T).T
    return dual_vecs.reshape(n_eff, d, d)


# ── Concrete POVMs ────────────────────────────────────────────────────────────

class SIC_POVM(ICPOVM):
    """SIC-POVM: 4 tetrahedral rank-1 effects  Π_k = (I + n_k·σ)/4."""
    def __init__(self):
        I = np.eye(2, dtype=complex)
        X = np.array([[0,1],[1,0]], dtype=complex)
        Y = np.array([[0,-1j],[1j,0]], dtype=complex)
        Z = np.array([[1,0],[0,-1]], dtype=complex)
        vecs = np.array([
            [0,              0,             1   ],
            [2*np.sqrt(2)/3, 0,            -1/3 ],
            [-np.sqrt(2)/3,  np.sqrt(6)/3, -1/3 ],
            [-np.sqrt(2)/3, -np.sqrt(6)/3, -1/3 ],
        ])
        self._eff = np.array(
            [(I + v[0]*X + v[1]*Y + v[2]*Z)/4 for v in vecs], dtype=complex)
    @property
    def n_outcomes(self): return 4
    @property
    def effects(self):    return self._eff


class RandomPauliPOVM(ICPOVM):
    """Randomised Pauli measurements: 6 outcomes = {X,Y,Z}×{+,−}."""
    def __init__(self):
        s = 1/np.sqrt(2)
        kets = [
            np.array([s,  s   ], dtype=complex),
            np.array([s, -s   ], dtype=complex),
            np.array([s,  s*1j], dtype=complex),
            np.array([s, -s*1j], dtype=complex),
            np.array([1,  0   ], dtype=complex),
            np.array([0,  1   ], dtype=complex),
        ]
        self._eff = np.array([np.outer(k, k.conj())/3 for k in kets],
                             dtype=complex)
    @property
    def n_outcomes(self): return 6
    @property
    def effects(self):    return self._eff


class MUBPauli(RandomPauliPOVM):
    """Alias for RandomPauliPOVM."""
    pass

class TetrahedralPOVM(SIC_POVM):
    """Alias for SIC_POVM."""
    pass


# ── n-qubit IC POVM ───────────────────────────────────────────────────────────

class NQubitICPOVM:
    """
    Tensor-product IC POVM for n qubits with correct joint sampling.

    Uses the full joint POVM distribution (not independent marginals) so
    it is correct for entangled states.
    """

    def __init__(self, n_qubits: int,
                 single_qubit_povm: Optional[ICPOVM] = None):
        self.n_qubits    = n_qubits
        self.single_povm = single_qubit_povm or RandomPauliPOVM()
        self._d_tr: Optional[np.ndarray] = None   # cached (n_out, 4)

    @property
    def n_outcomes_per_qubit(self) -> int: return self.single_povm.n_outcomes
    @property
    def single_effects(self) -> np.ndarray: return self.single_povm.effects
    @property
    def single_duals(self) -> np.ndarray: return self.single_povm.dual_operators

    def _get_d_tr(self) -> np.ndarray:
        """d_tr[k,a] = Tr[D_k σ_a],  shape (n_out, 4).  Cached."""
        if self._d_tr is None:
            from .ptm import _PAULI_1Q
            self._d_tr = np.einsum('kij,aji->ka',
                                   self.single_duals, _PAULI_1Q).real
        return self._d_tr

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample(self, rho: np.ndarray, n_shots: int,
               rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Sample n_shots joint outcomes.  Returns (n_shots, n_qubits) int array."""
        if rng is None:
            rng = np.random.default_rng()
        n, m  = self.n_qubits, self.single_povm.n_outcomes
        total = m ** n
        if total <= 100_000:
            probs = self._joint_probs(rho)
            flat  = rng.choice(total, size=n_shots, p=probs / probs.sum())
        else:
            return self._sample_sequential(rho, n_shots, rng)
        outcomes = np.empty((n_shots, n), dtype=np.int32)
        tmp = flat.copy()
        for q in range(n):
            outcomes[:, q] = tmp % m
            tmp            //= m
        return outcomes

    def _joint_probs(self, rho: np.ndarray) -> np.ndarray:
        """
        Joint POVM probabilities via sequential tensor contraction.

        Builds ρ with interleaved qubit axes (i0,j0,i1,j1,…) then contracts
        each (iq,jq) pair with effects to accumulate outcome axes.

        Returns flat array length m^n (little-endian: k0 is fastest).
        """
        n, m = self.n_qubits, self.single_povm.n_outcomes
        eff  = self.single_effects      # (m, 2, 2)

        rho_t = rho.reshape([2] * (2 * n))
        perm  = [x for q in range(n) for x in (q, n + q)]
        C     = rho_t.transpose(perm)   # (i0,j0,i1,j1,…)

        for q in range(n):
            if q == 0:
                # Contract (i0,j0) = axes 0,1 of C with (i,j) = axes 1,2 of eff
                C = np.tensordot(eff, C, axes=([1, 2], [0, 1]))
                # C: (m, i1,j1,…)
            else:
                # C: (k0,…,k_{q-1}, iq, jq, …)
                # Contract axes 1,2 of C (= iq,jq) with axes 1,2 of eff
                C = np.tensordot(eff, C, axes=([1, 2], [1, 2]))
                # C: (mq, k0,…,k_{q-1})  →  move new axis to end
                C = np.moveaxis(C, 0, -1)
                # C: (k0,…,k_{q-1}, mq)

        # C: (k0, k1, …, k_{n-1})  (little-endian: k0 at axis 0)
        return np.clip(C.reshape(-1).real, 0.0, None)

    def _sample_sequential(self, rho: np.ndarray,
                           n_shots: int,
                           rng: np.random.Generator) -> np.ndarray:
        """Marginal sampling for large n (approximate for entangled states)."""
        n, m     = self.n_qubits, self.single_povm.n_outcomes
        outcomes = np.empty((n_shots, n), dtype=np.int32)
        for q in range(n):
            rho_q = _partial_trace_to_qubit(rho, q, n)
            probs = np.einsum('kij,ji->k', self.single_effects, rho_q).real
            probs = np.clip(probs, 0., None); probs /= probs.sum()
            outcomes[:, q] = rng.choice(m, size=n_shots, p=probs)
        return outcomes

    # ── Estimation ────────────────────────────────────────────────────────────

    def estimate_expectation_local(self,
                                   outcomes: np.ndarray,
                                   O_vec:    np.ndarray) -> Tuple[float, float]:
        """
        Estimate Tr[ρ O] from joint IC POVM outcomes.

        O_vec[α] = Tr[σ_α O] / 2^n  (big-endian Pauli index, qubit 0 = MSB).

        Algorithm — shots kept as LAST axis throughout to avoid memory explosion:

          C = O_vec.reshape(4, 4, …, 4)              # (4,)*n
          For q = n-1 down to 1:
            C = einsum('…q,sq->…s', C, W[:,q,:])     # contract last Pauli axis
            # C: (4,)*(n-1-q) + ... shrinks by one Pauli axis per step, shots stay last
          shot_vals = einsum('as,sa->s', C, W[:,0,:]) # final qubit-0 contraction

        Memory: O(4^n + S·n·4) — never forms an S×S matrix.
        """
        n_shots, n = outcomes.shape
        d_tr = self._get_d_tr()          # (n_out, 4)
        W    = d_tr[outcomes]            # (n_shots, n, 4)

        # Reshape observable as (4,)*n Pauli tensor (big-endian)
        C = O_vec.reshape([4] * n)

        if n == 1:
            shot_vals = W[:, 0, :] @ C                    # (n_shots,)
        else:
            # Contract qubits from last (q=n-1) to first (q=0).
            # Keep shots as the LAST axis to avoid O(S²) memory.
            #
            # q=n-1 (first step, no shots axis yet):
            #   C(4,…,4), W[:,n-1,:](S,4)
            #   einsum 'abc,sc->abs': contract last Pauli axis, shots appended
            #   C → (4,)*(n-1) + (S,)
            #
            # q=n-2…1 (shots already present as last axis):
            #   C(4,…,4,S), W[:,q,:](S,4)
            #   einsum '...as,sa->...s': contract second-to-last axis with W
            #   C → (4,)*(q-1) + (S,)   (one fewer Pauli axis each step)
            #
            # q=0 (final step):
            #   C(4,S), W[:,0,:](S,4)
            #   shot_vals = einsum 'as,sa->s'

            letters = [chr(ord('a') + i) for i in range(n)]

            # First contraction (q = n-1): pure Pauli → append shots
            c_sub  = ''.join(letters[:n])          # e.g. 'abcd'
            q_last = letters[n - 1]                # 'd'
            out    = ''.join(letters[:n-1]) + 's'  # 'abcs'
            C = np.einsum(f'{c_sub},s{q_last}->{out}', C, W[:, n - 1, :])

            # Middle contractions (q = n-2 down to 1)
            for q in range(n - 2, 0, -1):
                # C: (4,)*(q) + (S,)  — contract second-to-last axis
                C = np.einsum('...as,sa->...s', C, W[:, q, :])

            # Final contraction (q = 0): C(4, S), W[:,0,:](S,4)
            shot_vals = np.einsum('as,sa->s', C, W[:, 0, :])

        est = float(shot_vals.mean())
        std = float(shot_vals.std() / np.sqrt(n_shots))
        return est, std


# ── Partial trace ─────────────────────────────────────────────────────────────

def _partial_trace_to_qubit(rho: np.ndarray, qubit: int, n: int) -> np.ndarray:
    """Trace out all qubits except `qubit`, returning the 2×2 reduced state."""
    rho_t  = rho.reshape([2] * (2 * n))
    offset = 0
    for q in sorted(q2 for q2 in range(n) if q2 != qubit):
        current_n = n - offset
        ax_r = q - offset
        ax_c = current_n + ax_r
        rho_t  = np.trace(rho_t, axis1=ax_r, axis2=ax_c)
        offset += 1
    return rho_t.reshape(2, 2)
