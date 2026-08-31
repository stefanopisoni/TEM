"""
TEM - Tensor Network Error Mitigation Library
==============================================

A full-stack Python library implementing the Tensor-Network Error Mitigation (TEM)
algorithm for near-term quantum computing.

References
----------
[1] Filippov et al., "Scalable tensor-network error mitigation for near-term quantum
    computing," arXiv:2307.11740 (2023).
[2] Mangini et al., "Tensor network noise characterization for near-term quantum
    computers," arXiv:2402.08556 (2024).
[3] Filippov, Maniscalco, García-Pérez, "Scalability of quantum error mitigation
    techniques: from utility to advantage," arXiv:2403.13542 (2024).

Quickstart
----------
>>> from tem import TEMPipeline, NoiseModel, Circuit
>>> circuit = Circuit.from_qasm("circuit.qasm")
>>> noise_model = NoiseModel.depolarizing(n_qubits=4, error_rate=0.01)
>>> pipeline = TEMPipeline(circuit, noise_model, chi_max=8)
>>> result = pipeline.run(n_shots=10000)
>>> print(result.mitigated_expectation)
"""

from .circuit import Circuit, Gate, Layer
from .noise import (
    NoiseModel,
    DepolarizingNoise,
    PauliNoise,
    AmplitudeDampingNoise,
    LocalPauliNoise,
)
from .mpo import MPO, MPOLayer
from .ptm import (
    pauli_transfer_matrix,
    pauli_channel_ptm,
    depolarizing_ptm,
    amplitude_damping_ptm,
    single_qubit_ptm,
)
from .ic_povm import (
    ICPOVM,
    SIC_POVM,
    RandomPauliPOVM,
    TetrahedralPOVM,
    MUBPauli,
    dual_operators,
)
from .tem_core import TEM, TEMResult
from .pipeline import TEMPipeline
from .characterization import NoiseCharacterizer
from .sampling import MeasurementSampler, simulate_noisy_shots
from .utils import (
    measurement_overhead,
    pec_overhead,
    ptm_to_kraus,
    kraus_to_ptm,
    partial_trace,
)

__version__ = "1.0.0"
__authors__ = [
    "TEM Library (based on Filippov et al. 2023, Mangini et al. 2024)",
]

__all__ = [
    # Circuit
    "Circuit", "Gate", "Layer",
    # Noise
    "NoiseModel", "DepolarizingNoise", "PauliNoise",
    "AmplitudeDampingNoise", "LocalPauliNoise",
    # MPO
    "MPO", "MPOLayer",
    # PTM
    "pauli_transfer_matrix", "pauli_channel_ptm",
    "depolarizing_ptm", "amplitude_damping_ptm", "single_qubit_ptm",
    # IC-POVM
    "ICPOVM", "SIC_POVM", "RandomPauliPOVM", "TetrahedralPOVM",
    "MUBPauli", "dual_operators",
    # TEM core
    "TEM", "TEMResult",
    # Pipeline
    "TEMPipeline",
    # Characterization
    "NoiseCharacterizer",
    # Sampling
    "MeasurementSampler", "simulate_noisy_shots",
    # Utils
    "measurement_overhead", "pec_overhead", "ptm_to_kraus",
    "kraus_to_ptm", "partial_trace",
]
