"""
TEMPipeline: high-level API for Tensor-Network Error Mitigation.

This module provides the primary user-facing interface. A graduate student
wants to:
  1. Define a quantum circuit.
  2. Specify (or characterize) noise.
  3. Run TEM and get mitigated expectation values.

The pipeline automates: circuit layer parsing, noise model assignment,
MPO build, IC POVM sampling, post-processing, and result reporting.

Example
-------
>>> from tem import TEMPipeline, Circuit, NoiseModel
>>> import numpy as np
>>>
>>> # 1. Circuit
>>> circuit = Circuit.ghz(n=4)
>>>
>>> # 2. Noise model
>>> noise = NoiseModel.depolarizing(n_qubits=4, error_rate=0.01,
...                                 n_layers=circuit.depth)
>>>
>>> # 3. Observable: <ZZ> on qubits 0,1
>>> Z = np.diag([1, -1]).astype(complex)
>>> ZZ = np.kron(Z, np.kron(Z, np.eye(4)))
>>>
>>> # 4. Run TEM
>>> pipeline = TEMPipeline(circuit, noise, chi_max=8)
>>> result = pipeline.run(observable=ZZ, n_shots=50000)
>>> print(result)
"""

from __future__ import annotations
from typing import Optional, List, Dict, Union
import numpy as np
import time

from .circuit import Circuit
from .noise import NoiseModel
from .ic_povm import ICPOVM, RandomPauliPOVM, SIC_POVM
from .tem_core import TEM, TEMResult
from .sampling import MeasurementSampler, simulate_noisy_state
from .utils import measurement_overhead, pec_overhead


class TEMPipeline:
    """
    High-level pipeline for TEM-mitigated expectation value estimation.

    Wraps circuit, noise model, TEM build, IC POVM sampling, and result
    reporting into a single workflow.

    Parameters
    ----------
    circuit : Circuit
        The quantum circuit to execute.
    noise_model : NoiseModel
        Noise channels for each circuit layer.
    chi_max : int
        Max MPO bond dimension. Controls accuracy/speed trade-off.
        Recommended: start with 4, increase until results stabilize.
    povm : ICPOVM, optional
        IC POVM for measurements. Default: RandomPauliPOVM (3 Pauli bases).
    tol : float
        SVD truncation tolerance for MPO compression.
    verbose : bool
        Print progress messages.

    Notes
    -----
    Memory cost: O(χ² · n · 16) floats for MPO storage.
    CPU cost: O(χ³ · n · L) for MPO build; O(S · n) for post-processing.
    where χ = chi_max, n = n_qubits, L = circuit depth, S = n_shots.
    """

    def __init__(self, circuit: Circuit, noise_model: NoiseModel,
                 chi_max: int = 8, povm: Optional[ICPOVM] = None,
                 tol: float = 1e-10, verbose: bool = False):
        self.circuit = circuit
        self.noise_model = noise_model
        self.chi_max = chi_max
        self.povm = povm or RandomPauliPOVM()
        self.tol = tol
        self.verbose = verbose

        self._tem = TEM(circuit, noise_model, chi_max=chi_max,
                        tol=tol, povm=self.povm, verbose=verbose)
        self._sampler = MeasurementSampler(circuit, noise_model, self.povm)
        self._built = False

    def build(self) -> "TEMPipeline":
        """Pre-build the TEM MPO (optional; run() calls this automatically)."""
        if not self._built:
            self._tem.build()
            self._built = True
        return self

    def run(self, observable: Optional[np.ndarray] = None,
            n_shots: int = 10000,
            rng_seed: int = 42,
            compute_ideal: bool = True) -> TEMResult:
        """
        Execute the full TEM pipeline and return mitigated results.

        Parameters
        ----------
        observable : np.ndarray, shape (2^n, 2^n), optional
            Hermitian observable to estimate. Default: Z ⊗ I ⊗ ... ⊗ I.
        n_shots : int
            Number of IC POVM measurement shots.
        rng_seed : int
            Random seed for reproducibility.
        compute_ideal : bool
            Whether to compute the ideal (noiseless) expectation value.

        Returns
        -------
        TEMResult
        """
        if not self._built:
            self.build()

        n = self.circuit.n_qubits

        # Default observable: Z on qubit 0
        if observable is None:
            Z = np.array([[1, 0], [0, -1]], dtype=complex)
            observable = np.kron(Z, np.eye(2 ** (n - 1)))

        # Simulate noisy state
        noisy_state = simulate_noisy_state(self.circuit, self.noise_model)

        return self._tem.run(
            n_shots=n_shots,
            observable=observable,
            noisy_state=noisy_state,
            rng_seed=rng_seed,
        )

    def run_multiple_observables(
            self,
            observables: Dict[str, np.ndarray],
            n_shots: int = 10000,
            rng_seed: int = 42) -> Dict[str, TEMResult]:
        """
        Estimate multiple observables from a single set of IC POVM shots.

        This is efficient because TEM only requires one set of shots;
        multiple observables can be post-processed from the same data.

        Parameters
        ----------
        observables : dict {name: matrix}
        n_shots : int
        rng_seed : int

        Returns
        -------
        results : dict {name: TEMResult}
        """
        if not self._built:
            self.build()

        results = {}
        for name, obs in observables.items():
            if self.verbose:
                print(f"  Estimating {name}...")
            results[name] = self.run(observable=obs, n_shots=n_shots,
                                     rng_seed=rng_seed)
        return results

    def benchmark(self, observable: Optional[np.ndarray] = None,
                  n_shots_list: Optional[List[int]] = None,
                  rng_seed: int = 42) -> Dict[str, List]:
        """
        Run TEM at multiple shot counts to study convergence.

        Useful for determining how many shots are needed to reach a target
        precision with TEM vs. unmitigated estimation.

        Parameters
        ----------
        observable : np.ndarray, optional
        n_shots_list : list of int, optional
            Default: [1000, 5000, 10000, 50000].
        rng_seed : int

        Returns
        -------
        dict with keys: 'n_shots', 'mitigated', 'mitigated_std',
                        'noisy', 'noisy_std', 'ideal', 'overhead'.
        """
        if n_shots_list is None:
            n_shots_list = [1000, 5000, 10000, 50000]

        if not self._built:
            self.build()

        n = self.circuit.n_qubits
        if observable is None:
            Z = np.array([[1, 0], [0, -1]], dtype=complex)
            observable = np.kron(Z, np.eye(2 ** (n - 1)))

        data = {
            'n_shots': [], 'mitigated': [], 'mitigated_std': [],
            'noisy': [], 'noisy_std': [], 'ideal': [], 'overhead': []
        }

        for n_shots in n_shots_list:
            result = self.run(observable=observable, n_shots=n_shots,
                              rng_seed=rng_seed)
            data['n_shots'].append(n_shots)
            data['mitigated'].append(result.mitigated_expectation)
            data['mitigated_std'].append(result.mitigated_std)
            data['noisy'].append(result.noisy_expectation)
            data['noisy_std'].append(result.noisy_std)
            data['ideal'].append(result.ideal_expectation)
            data['overhead'].append(result.measurement_overhead)

        return data

    def chi_max_sweep(self, observable: Optional[np.ndarray] = None,
                      chi_list: Optional[List[int]] = None,
                      n_shots: int = 10000,
                      rng_seed: int = 42) -> Dict[str, List]:
        """
        Study the effect of bond dimension chi_max on mitigation accuracy.

        As χ increases, TEM captures more noise correlations and the
        mitigated estimate should converge to the ideal value.

        Parameters
        ----------
        observable : np.ndarray, optional
        chi_list : list of int, optional
            Default: [1, 2, 4, 8, 16].
        n_shots : int
        rng_seed : int

        Returns
        -------
        dict with keys: 'chi_max', 'mitigated', 'mitigated_std',
                        'noisy', 'ideal', 'build_time', 'overhead'.
        """
        if chi_list is None:
            chi_list = [1, 2, 4, 8, 16]

        n = self.circuit.n_qubits
        if observable is None:
            Z = np.array([[1, 0], [0, -1]], dtype=complex)
            observable = np.kron(Z, np.eye(2 ** (n - 1)))

        data = {
            'chi_max': [], 'mitigated': [], 'mitigated_std': [],
            'noisy': [], 'ideal': [], 'build_time': [], 'overhead': []
        }

        for chi in chi_list:
            if self.verbose:
                print(f"  chi_max = {chi}...")
            tem_chi = TEM(self.circuit, self.noise_model, chi_max=chi,
                          tol=self.tol, povm=self.povm)
            tem_chi.build()
            noisy_state = simulate_noisy_state(self.circuit, self.noise_model)
            result = tem_chi.run(
                n_shots=n_shots, observable=observable,
                noisy_state=noisy_state, rng_seed=rng_seed
            )
            data['chi_max'].append(chi)
            data['mitigated'].append(result.mitigated_expectation)
            data['mitigated_std'].append(result.mitigated_std)
            data['noisy'].append(result.noisy_expectation)
            data['ideal'].append(result.ideal_expectation)
            data['build_time'].append(result.build_time)
            data['overhead'].append(result.measurement_overhead)

        return data

    def compare_to_pec(self, observable: Optional[np.ndarray] = None,
                       n_shots: int = 10000) -> Dict[str, float]:
        """
        Compare TEM and PEC measurement overheads for this circuit/noise.

        Returns theoretical overhead estimates:
        - γ_TEM ≈ exp(ε · L) for weak noise
        - γ_PEC ≈ exp(2ε · L) for the same noise
        showing TEM's quadratic advantage.

        Parameters
        ----------
        observable : np.ndarray, optional
        n_shots : int

        Returns
        -------
        dict with 'tem_overhead', 'pec_overhead', 'overhead_ratio'.
        """
        from .utils import measurement_overhead as mo_fn, pec_overhead as pec_fn

        # Estimate noise rate from model
        noise_layer = self.noise_model.get_layer(0)
        # Get first qubit's PTM
        ptm = noise_layer.single_qubit_ptms.get(0, np.eye(4))
        eps = _estimate_error_rate(ptm)
        L = self.circuit.depth

        gamma_tem = mo_fn(eps, L, method='TEM')
        gamma_pec = pec_fn(eps, L)

        return {
            'tem_overhead': gamma_tem,
            'pec_overhead': gamma_pec,
            'overhead_ratio': gamma_pec / gamma_tem if gamma_tem > 0 else float('inf'),
            'effective_error_rate': eps,
            'circuit_depth': L,
            'n_qubits': self.circuit.n_qubits,
        }

    @property
    def tem(self) -> TEM:
        """Access the underlying TEM object."""
        return self._tem

    @property
    def sampler(self) -> MeasurementSampler:
        """Access the measurement sampler."""
        return self._sampler

    def __repr__(self) -> str:
        return (f"TEMPipeline(n_qubits={self.circuit.n_qubits}, "
                f"depth={self.circuit.depth}, chi_max={self.chi_max})")


def _estimate_error_rate(ptm: np.ndarray) -> float:
    """Estimate noise strength from diagonal of PTM (1 - avg diagonal)."""
    diag = np.diag(ptm)
    # Error rate ≈ 1 - min(diagonal[1:]) (worst single-qubit depolarization)
    if len(diag) > 1:
        return float(1 - np.mean(np.abs(diag[1:])))
    return 0.0
