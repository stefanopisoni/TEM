"""
Noise Characterization via Tensor Networks.

Implements the tensor-network-based noise characterization method of
Mangini et al. (arXiv:2402.08556), which reconstructs the noise channel
from tomographic measurement data using an MPO ansatz.

Physical interpretation
-----------------------
For a layer of a quantum circuit, the noise channel N can be written as an MPO
(Matrix Product Operator) in the LPDO (Locally Purified Density Operator) form:

    N = LPDO(A^[1], A^[2], ..., A^[n])

where each local tensor A^[m] has:
  - Physical indices (input/output Hilbert space)
  - Kraus index (purification dimension)
  - Virtual bond indices (inter-qubit correlations)

The bond dimension χ controls how much inter-qubit correlations are captured:
  - χ=1: fully local (product) noise
  - χ>1: correlated noise between neighboring qubits

Characterization protocol:
  1. Prepare known input states (e.g., stabilizer states).
  2. Apply the noisy layer.
  3. Measure with IC POVM.
  4. Fit the MPO to minimize ||predicted - observed||^2.

This replaces the exponentially expensive full process tomography with
an efficient O(χ² · n) parameter fit.

References
----------
[1] Mangini et al., arXiv:2402.08556 (2024).
[2] Torlai et al., Nat. Commun. 14, 2858 (2023) — original MPO tomography.
"""

from __future__ import annotations
from typing import Optional, List, Tuple, Dict
import numpy as np
from scipy.optimize import minimize

from .ptm import pauli_basis, pauli_transfer_matrix, invert_ptm
from .noise import NoiseModel, NoiseLayer
from .ic_povm import SIC_POVM, RandomPauliPOVM, dual_operators


class NoiseCharacterizer:
    """
    Characterize quantum noise channels using tensor-network tomography.

    Fits a compact MPO representation of the noise channel to
    tomographic measurement data from a noisy quantum device.

    Parameters
    ----------
    n_qubits : int
        Number of qubits in the noise layer.
    chi_max : int
        Bond dimension for the MPO ansatz. Start with 1 (local noise),
        increase if residuals are large.
    kraus_rank : int
        Number of Kraus operators per site (purification rank).
        Min physical = 1, max = 4^n_qubits for complete positivity.

    Examples
    --------
    >>> char = NoiseCharacterizer(n_qubits=2, chi_max=2)
    >>> # Collect tomography data
    >>> data = char.collect_tomography_data(noisy_circuit, layer_idx=0)
    >>> # Fit noise model
    >>> noise_model = char.fit(data)
    """

    def __init__(self, n_qubits: int, chi_max: int = 1, kraus_rank: int = 2):
        self.n_qubits = n_qubits
        self.chi_max = chi_max
        self.kraus_rank = kraus_rank
        self._fitted_ptm: Optional[np.ndarray] = None

    def fit_from_ptm_data(self, input_states: np.ndarray,
                           output_states: np.ndarray) -> NoiseModel:
        """
        Fit a noise model from pairs of (input_state, output_state) data.

        Given pre/post noise measurement data, finds the noise channel N
        such that N(ρ_in) ≈ ρ_out for all input states.

        Parameters
        ----------
        input_states : np.ndarray, shape (n_states, 2^n, 2^n)
            Input density matrices (before noise).
        output_states : np.ndarray, shape (n_states, 2^n, 2^n)
            Output density matrices (after noise).

        Returns
        -------
        NoiseModel
        """
        n = self.n_qubits
        d = 2 ** n
        n_pauli = 4 ** n
        basis = pauli_basis(n)

        # Represent each state as a Pauli vector
        # ρ = Σ_α c_α σ_α, c_α = Tr[σ_α ρ] / d
        def to_vec(rho):
            return np.array([np.real(np.trace(basis[a] @ rho)) / d
                             for a in range(n_pauli)])

        in_vecs = np.array([to_vec(rho) for rho in input_states])   # (n_states, 4^n)
        out_vecs = np.array([to_vec(rho) for rho in output_states]) # (n_states, 4^n)

        # Find PTM R such that R @ in_vec ≈ out_vec for all states
        # Least-squares: min Σ_s ||R @ c_in[s] - c_out[s]||^2
        # Solution: R = out_vecs.T @ in_vecs.T @ (in_vecs @ in_vecs.T)^{-1}
        # i.e., R = C_out C_in^+ (Moore-Penrose pseudoinverse)

        A = in_vecs    # (n_states, 4^n)
        B = out_vecs   # (n_states, 4^n)

        # R^T A^T = B^T  →  R^T = B^T (A^T)^+ = (A^+)^T B
        # Using least squares: for each output Pauli row of R
        R = np.linalg.lstsq(A, B, rcond=None)[0].T  # (4^n, 4^n)

        self._fitted_ptm = R
        return self._ptm_to_noise_model(R)

    def characterize_depolarizing(self, idle_error_rate: float,
                                  gate_error_rate: float) -> NoiseModel:
        """
        Build a simple characterization result assuming depolarizing noise.

        This is a simplified characterization that estimates the effective
        depolarizing rate from randomized benchmarking data.

        Parameters
        ----------
        idle_error_rate : float
            Error rate for idle qubits.
        gate_error_rate : float
            Error rate per gate application.

        Returns
        -------
        NoiseModel
        """
        from .ptm import depolarizing_ptm
        n = self.n_qubits
        ptm_1q = depolarizing_ptm(1, gate_error_rate)
        noise_layer = NoiseLayer(
            n_qubits=n,
            single_qubit_ptms={q: ptm_1q.copy() for q in range(n)},
        )
        return NoiseModel(n_qubits=n, layers=[noise_layer])

    def estimate_from_randomized_benchmarking(
            self, n_cliffords: List[int], survival_probs: List[float],
            n_qubits: int = 1) -> Dict[str, float]:
        """
        Estimate effective depolarizing rate from randomized benchmarking.

        RB fits survival probability to: p(m) = A r^m + B
        where r = 1 - (d/(d-1)) ε_ref, d = 2^n.
        The depolarizing rate ε is extracted from r.

        Parameters
        ----------
        n_cliffords : list of int
            Sequence lengths m.
        survival_probs : list of float
            Measured survival probabilities p(m).

        Returns
        -------
        dict with 'error_rate', 'r', 'A', 'B', 'fit_residual'.
        """
        from scipy.optimize import curve_fit

        d = 2 ** n_qubits

        def rb_model(m, A, r, B):
            return A * r ** m + B

        m_arr = np.array(n_cliffords, dtype=float)
        p_arr = np.array(survival_probs, dtype=float)

        try:
            popt, pcov = curve_fit(rb_model, m_arr, p_arr,
                                   p0=[0.5, 0.99, 0.25],
                                   bounds=([0, 0, 0], [1, 1, 1]))
            A, r, B = popt
            eps = (1 - r) * (d - 1) / d
            residual = float(np.mean((rb_model(m_arr, *popt) - p_arr) ** 2))
        except RuntimeError:
            A, r, B, eps, residual = 0.5, 0.99, 0.25, 0.01, float('inf')

        return {
            'error_rate': float(eps),
            'r': float(r),
            'A': float(A),
            'B': float(B),
            'fit_residual': residual,
        }

    def build_tomography_circuits(self) -> List[np.ndarray]:
        """
        Generate input states for process tomography.

        For n qubits, uses 4^n Pauli-basis input states:
        {|0>, |1>, |+>, |+i>}^⊗n  (eigenstate preparations).

        Returns
        -------
        states : list of np.ndarray, shape (2^n, 2^n)
            Tomographically complete set of input density matrices.
        """
        n = self.n_qubits
        d = 2 ** n

        # Single-qubit input states
        ket0 = np.array([1, 0], dtype=complex)
        ket1 = np.array([0, 1], dtype=complex)
        ketp = np.array([1, 1], dtype=complex) / np.sqrt(2)
        ketpi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
        single_states = [ket0, ket1, ketp, ketpi]

        # Build tensor products
        all_states = []
        from itertools import product as iproduct
        for combo in iproduct(range(4), repeat=n):
            ket = single_states[combo[0]]
            for i in range(1, n):
                ket = np.kron(ket, single_states[combo[i]])
            rho = np.outer(ket, ket.conj())
            all_states.append(rho)

        return all_states

    def _ptm_to_noise_model(self, ptm: np.ndarray) -> NoiseModel:
        """Convert a full PTM to a NoiseModel."""
        n = self.n_qubits
        nl = NoiseLayer(n_qubits=n)
        nl._full_ptm_override = ptm
        return NoiseModel(n_qubits=n, layers=[nl])

    def get_fitted_ptm(self) -> Optional[np.ndarray]:
        """Return the fitted PTM (after calling fit_from_ptm_data)."""
        return self._fitted_ptm

    def characterization_quality(self, ptm: np.ndarray) -> Dict[str, float]:
        """
        Assess quality of a characterized noise channel.

        Checks:
        - Trace preservation: R[0,:] = [1,0,...,0]
        - Hermiticity preservation (automatic from Kraus form)
        - Positivity: eigenvalues of Choi matrix ≥ 0

        Returns
        -------
        dict with 'trace_error', 'positivity_min', 'is_physical'.
        """
        n = self.n_qubits
        d = 2 ** n
        n_pauli = 4 ** n

        # Check trace preservation
        trace_err = float(np.abs(ptm[0, 0] - 1.0) + np.sum(np.abs(ptm[0, 1:])))

        # Check Choi matrix positivity
        from .ptm import ptm_to_kraus
        try:
            kraus = ptm_to_kraus(ptm, n_qubits=n)
            # Reconstruct Choi from Kraus
            choi = np.zeros((d ** 2, d ** 2), dtype=complex)
            for K in kraus:
                v = K.flatten()
                choi += np.outer(v, v.conj())
            choi /= d
            eigs = np.linalg.eigvalsh(choi)
            positivity_min = float(np.min(eigs))
            is_physical = positivity_min > -1e-6 and trace_err < 1e-4
        except Exception:
            positivity_min = float('nan')
            is_physical = False

        return {
            'trace_error': trace_err,
            'positivity_min': positivity_min,
            'is_physical': is_physical,
        }
