"""
Noise models for TEM.

TEM requires knowledge of the noise channels acting on each gate layer.
These can come from:
  1. Analytic noise models (depolarizing, Pauli, amplitude damping).
  2. Noise characterization experiments (see characterization.py).
  3. User-supplied PTMs or Kraus operators.

Physical interpretation
-----------------------
After each ideal gate layer U_l, the hardware applies an additional CPTP map
N_l (the noise channel). The total noisy circuit output is:

    ρ_noisy = N_L ∘ U_L ∘ N_{L-1} ∘ U_{L-1} ∘ … ∘ N_1 ∘ U_1(|0><0|^⊗n)

TEM constructs M = (U_L ∘ N_L^{-1} ∘ U_L^{-1}) ∘ … classically.
The noise model provides {N_l^{-1}} in PTM form for each layer.

References
----------
[1] Filippov et al., arXiv:2307.11740, Sec. II–III.
[2] Mangini et al., arXiv:2402.08556, Sec. II.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union
import numpy as np

from .ptm import (
    depolarizing_ptm, pauli_channel_ptm, amplitude_damping_ptm,
    phase_damping_ptm, single_qubit_ptm, pauli_transfer_matrix,
    invert_ptm,
)


@dataclass
class NoiseLayer:
    """
    Per-layer noise specification.

    For each qubit q in layer l, stores the PTM of the noise channel N_l^{(q)}.
    For two-qubit gates, stores a 16×16 PTM for the qubit pair.

    Parameters
    ----------
    n_qubits : int
    single_qubit_ptms : dict {qubit_index: 4×4 PTM}
    two_qubit_ptms : dict {(q0,q1): 16×16 PTM}
    """
    n_qubits: int
    single_qubit_ptms: Dict[int, np.ndarray] = field(default_factory=dict)
    two_qubit_ptms: Dict[tuple, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        # Mutable cache — not included in dataclass field to avoid hashing issues
        object.__setattr__(self, '_ptm_cache', None)

    @classmethod
    def identity(cls, n_qubits: int) -> "NoiseLayer":
        """No noise (identity channel on all qubits)."""
        return cls(
            n_qubits=n_qubits,
            single_qubit_ptms={q: np.eye(4) for q in range(n_qubits)},
        )

    def get_full_ptm(self) -> np.ndarray:
        """
        Build (and cache) the full 4^n × 4^n PTM for this noise layer.

        For uncorrelated noise: R_full = ⊗_q R_q  (Kronecker product).
        Two-qubit noise uses embed_ptm_2q for correct qubit ordering.
        Result is cached — call invalidate_ptm_cache() after modifying PTMs.
        """
        if self._ptm_cache is not None:
            return self._ptm_cache

        n = self.n_qubits
        from .ptm import embed_ptm_1q, embed_ptm_2q
        dim = 4 ** n

        if not self.two_qubit_ptms:
            # Pure product noise: fast Kronecker path
            result = np.array([[1.0]])
            for q in range(n):
                ptm_1q = self.single_qubit_ptms.get(q, np.eye(4))
                result = np.kron(result, ptm_1q)
        else:
            # General: build full matrix by embedding each channel
            result = np.eye(dim)
            q = 0
            covered = set()
            while q < n:
                found_2q = False
                for (q0, q1), ptm_2q in self.two_qubit_ptms.items():
                    if q0 == q and q0 not in covered and q1 not in covered:
                        R_emb  = embed_ptm_2q(ptm_2q, q0, q1, n)
                        result = R_emb @ result
                        covered.update([q0, q1])
                        q = max(q0, q1) + 1
                        found_2q = True
                        break
                if not found_2q:
                    if q not in covered:
                        ptm_1q = self.single_qubit_ptms.get(q, None)
                        if ptm_1q is not None:
                            R_emb  = embed_ptm_1q(ptm_1q, q, n)
                            result = R_emb @ result
                    q += 1

        self._ptm_cache = result
        return result

    def invalidate_ptm_cache(self):
        """Clear the cached full PTM (call after modifying single/two-qubit PTMs)."""
        self._ptm_cache = None

    def inverse_ptm(self) -> np.ndarray:
        """Return the PTM for N_l^{-1} (the noise-inversion map)."""
        return invert_ptm(self.get_full_ptm())


class NoiseModel:
    """
    Noise model specifying the noise channel for each circuit layer.

    A NoiseModel is a list of NoiseLayer objects (one per circuit layer).
    Each NoiseLayer describes the CPTP map N_l that acts after the ideal
    gate layer U_l.

    Parameters
    ----------
    n_qubits : int
    layers : List[NoiseLayer]
        One noise layer per circuit layer. If fewer are provided,
        the remainder are treated as identity (no noise).

    Examples
    --------
    >>> nm = NoiseModel.depolarizing(n_qubits=3, error_rate=0.01)
    >>> nm = NoiseModel.sparse_pauli_lindblad(n_qubits=4, error_rate=0.005)
    """

    def __init__(self, n_qubits: int, layers: Optional[List[NoiseLayer]] = None):
        self.n_qubits = n_qubits
        self.layers: List[NoiseLayer] = layers or []

    def get_layer(self, layer_idx: int) -> NoiseLayer:
        if layer_idx < len(self.layers):
            return self.layers[layer_idx]
        return NoiseLayer.identity(self.n_qubits)

    def __len__(self):
        return len(self.layers)

    # ── Factory methods ───────────────────────────────────────────────────────

    @classmethod
    def depolarizing(cls, n_qubits: int, error_rate: float,
                     n_layers: int = 1) -> "NoiseModel":
        """
        Uniform single-qubit depolarizing noise on all qubits in each layer.

        E(ρ) = (1-p)ρ + p I/2   for each qubit independently.

        Parameters
        ----------
        n_qubits : int
        error_rate : float
            Single-qubit depolarizing probability p ∈ [0, 1].
        n_layers : int
            Number of layers (same noise repeated).
        """
        ptm_1q = depolarizing_ptm(n_qubits=1, p=error_rate)
        noise_layer = NoiseLayer(
            n_qubits=n_qubits,
            single_qubit_ptms={q: ptm_1q.copy() for q in range(n_qubits)},
        )
        return cls(n_qubits=n_qubits, layers=[noise_layer] * n_layers)

    @classmethod
    def amplitude_damping(cls, n_qubits: int, gamma: float,
                          n_layers: int = 1) -> "NoiseModel":
        """
        Amplitude damping noise (T1 relaxation) on all qubits.

        K0 = [[1,0],[0,√(1-γ)]], K1 = [[0,√γ],[0,0]].
        """
        ptm_1q = amplitude_damping_ptm(gamma)
        noise_layer = NoiseLayer(
            n_qubits=n_qubits,
            single_qubit_ptms={q: ptm_1q.copy() for q in range(n_qubits)},
        )
        return cls(n_qubits=n_qubits, layers=[noise_layer] * n_layers)

    @classmethod
    def sparse_pauli_lindblad(cls, n_qubits: int, error_rate: float,
                               n_layers: int = 1,
                               seed: int = 42) -> "NoiseModel":
        """
        Sparse Pauli-Lindblad noise model (as in van den Berg et al., Nat. Phys. 2023).

        Models hardware noise as a Pauli channel with sparse coefficients,
        capturing nearest-neighbor correlations.

        N(ρ) = Σ_α p_α σ_α ρ σ_α,  p_0 ≈ 1 - ε,  p_{others} ≈ ε/|support|.
        """
        rng = np.random.default_rng(seed)
        noise_layers = []
        for _ in range(n_layers):
            sq_ptms = {}
            for q in range(n_qubits):
                # Single-qubit Pauli noise with small random rates
                probs = np.zeros(4)
                probs[1:] = rng.dirichlet(np.ones(3)) * error_rate
                probs[0] = 1 - error_rate
                ptm = pauli_channel_ptm(n_qubits=1, probs=probs)
                sq_ptms[q] = ptm
            noise_layers.append(NoiseLayer(
                n_qubits=n_qubits,
                single_qubit_ptms=sq_ptms,
            ))
        return cls(n_qubits=n_qubits, layers=noise_layers)

    @classmethod
    def from_ptms(cls, n_qubits: int,
                  ptm_list: List[np.ndarray]) -> "NoiseModel":
        """
        Create a NoiseModel from a list of full 4^n × 4^n PTMs per layer.

        Parameters
        ----------
        n_qubits : int
        ptm_list : List[np.ndarray]
            One 4^n×4^n PTM per circuit layer.
        """
        layers = []
        for ptm in ptm_list:
            nl = NoiseLayer(n_qubits=n_qubits)
            nl._full_ptm_override = ptm  # Store as override
            layers.append(nl)
        model = cls(n_qubits=n_qubits, layers=layers)
        return model

    @classmethod
    def from_kraus(cls, n_qubits: int,
                   kraus_list: List[List[np.ndarray]]) -> "NoiseModel":
        """
        Create a NoiseModel from Kraus operators per layer.

        Parameters
        ----------
        kraus_list : List[List[np.ndarray]]
            kraus_list[l] = list of Kraus operators for layer l.
        """
        from .ptm import pauli_transfer_matrix
        ptm_list = [pauli_transfer_matrix(kraus, n_qubits) for kraus in kraus_list]
        return cls.from_ptms(n_qubits, ptm_list)

    @classmethod
    def mixed(cls, n_qubits: int,
              depol_rate: float = 0.005,
              damp_gamma: float = 0.002,
              n_layers: int = 1) -> "NoiseModel":
        """
        Combined depolarizing + amplitude damping (realistic hardware noise).
        N = N_damp ∘ N_depol.
        """
        ptm_dep = depolarizing_ptm(1, depol_rate)
        ptm_damp = amplitude_damping_ptm(damp_gamma)
        # Compose: first depolarize, then damp
        ptm_combined = ptm_damp @ ptm_dep
        noise_layer = NoiseLayer(
            n_qubits=n_qubits,
            single_qubit_ptms={q: ptm_combined.copy() for q in range(n_qubits)},
        )
        return cls(n_qubits=n_qubits, layers=[noise_layer] * n_layers)

    def __repr__(self) -> str:
        return f"NoiseModel(n_qubits={self.n_qubits}, n_layers={len(self.layers)})"


# ── Convenience sub-classes with cleaner names ────────────────────────────────

class DepolarizingNoise(NoiseModel):
    def __init__(self, n_qubits: int, error_rate: float, n_layers: int = 1):
        nm = NoiseModel.depolarizing(n_qubits, error_rate, n_layers)
        super().__init__(n_qubits, nm.layers)


class PauliNoise(NoiseModel):
    def __init__(self, n_qubits: int, px: float, py: float, pz: float,
                 n_layers: int = 1):
        probs = np.array([1 - px - py - pz, px, py, pz])
        ptm = pauli_channel_ptm(1, probs)
        noise_layer = NoiseLayer(
            n_qubits=n_qubits,
            single_qubit_ptms={q: ptm.copy() for q in range(n_qubits)},
        )
        super().__init__(n_qubits, [noise_layer] * n_layers)


class AmplitudeDampingNoise(NoiseModel):
    def __init__(self, n_qubits: int, gamma: float, n_layers: int = 1):
        nm = NoiseModel.amplitude_damping(n_qubits, gamma, n_layers)
        super().__init__(n_qubits, nm.layers)


class LocalPauliNoise(NoiseModel):
    """Qubit-dependent Pauli noise rates."""
    def __init__(self, n_qubits: int, rates: Dict[int, float], n_layers: int = 1):
        sq_ptms = {}
        for q in range(n_qubits):
            p = rates.get(q, 0.0)
            sq_ptms[q] = depolarizing_ptm(1, p)
        noise_layer = NoiseLayer(n_qubits=n_qubits, single_qubit_ptms=sq_ptms)
        super().__init__(n_qubits, [noise_layer] * n_layers)
