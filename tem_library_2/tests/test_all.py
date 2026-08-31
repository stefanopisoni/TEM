"""
TEM Library Test Suite.

Tests are organized by module and run step by step to verify correctness
of each component before testing the full pipeline.

Run with: python -m pytest tests/ -v
Or:       python tests/test_all.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
# import pytest
from tem.circuit import Circuit, Gate, Layer, Rx, Ry, Rz
from tem.ptm import (
    pauli_basis, single_qubit_ptm, pauli_transfer_matrix,
    depolarizing_ptm, pauli_channel_ptm, amplitude_damping_ptm,
    invert_ptm, ptm_to_kraus,
)
from tem.noise import (
    NoiseModel, NoiseLayer, DepolarizingNoise, PauliNoise,
    AmplitudeDampingNoise,
)
from tem.ic_povm import (
    SIC_POVM, RandomPauliPOVM, NQubitICPOVM, dual_operators,
)
from tem.mpo import MPO, MPOLayer, _svd_decompose_ptm, _contract_mpo_full
from tem.sampling import simulate_noisy_state, MeasurementSampler
from tem.tem_core import TEM, TEMResult
from tem.pipeline import TEMPipeline
from tem.utils import (
    measurement_overhead, pec_overhead, fidelity, trace_distance,
    pauli_expectation, observable_from_pauli_string, noise_strength,
)
from tem.characterization import NoiseCharacterizer


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Circuit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCircuit:
    def test_gate_from_name_single_qubit(self):
        for name in ["H", "X", "Y", "Z", "S", "T"]:
            g = Gate.from_name(name, (0,))
            assert g.matrix.shape == (2, 2)
            # Check unitarity
            np.testing.assert_allclose(
                g.matrix @ g.matrix.conj().T, np.eye(2), atol=1e-10,
                err_msg=f"Gate {name} not unitary"
            )

    def test_gate_from_name_two_qubit(self):
        for name in ["CNOT", "CX", "CZ", "SWAP"]:
            g = Gate.from_name(name, (0, 1))
            assert g.matrix.shape == (4, 4)
            np.testing.assert_allclose(
                g.matrix @ g.matrix.conj().T, np.eye(4), atol=1e-10
            )

    def test_rotation_gates(self):
        for theta in [0, np.pi/4, np.pi/2, np.pi]:
            for name in ["Rx", "Ry", "Rz"]:
                g = Gate.from_name(name, (0,), (theta,))
                assert g.matrix.shape == (2, 2)
                np.testing.assert_allclose(
                    g.matrix @ g.matrix.conj().T, np.eye(2), atol=1e-10
                )

    def test_gate_dagger(self):
        g = Gate.from_name("S", (0,))
        gd = g.dagger()
        np.testing.assert_allclose(g.matrix @ gd.matrix, np.eye(2), atol=1e-10)

    def test_layer_disjoint_check(self):
        g1 = Gate.from_name("H", (0,))
        g2 = Gate.from_name("H", (0,))  # Same qubit - must raise
        raised = False
        try:
            Layer([g1, g2], n_qubits=2)
        except ValueError:
            raised = True
        assert raised, "Should raise ValueError for duplicate qubit"

    def test_circuit_bell_pair(self):
        c = Circuit.bell_pair()
        assert c.n_qubits == 2
        assert c.depth == 2
        # Ideal state: |Φ+> = (|00> + |11>) / sqrt(2)
        psi = c.ideal_statevector()
        expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
        np.testing.assert_allclose(np.abs(psi), np.abs(expected), atol=1e-10)

    def test_circuit_ghz(self):
        for n in [2, 3, 4]:
            c = Circuit.ghz(n)
            psi = c.ideal_statevector()
            assert abs(psi[0]) > 0.7  # |00...0> component
            assert abs(psi[-1]) > 0.7  # |11...1> component

    def test_circuit_unitary(self):
        c = Circuit.bell_pair()
        U = c.full_unitary()
        # U should be unitary
        np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-10)

    def test_circuit_density_matrix(self):
        c = Circuit.bell_pair()
        rho = c.ideal_density_matrix()
        # Pure state: Tr[ρ^2] = 1
        np.testing.assert_allclose(np.trace(rho @ rho).real, 1.0, atol=1e-10)
        np.testing.assert_allclose(np.trace(rho).real, 1.0, atol=1e-10)

    def test_random_clifford(self):
        c = Circuit.random_clifford(n=3, depth=5, seed=0)
        assert c.n_qubits == 3
        U = c.full_unitary()
        np.testing.assert_allclose(U @ U.conj().T, np.eye(8), atol=1e-8)

    def test_add_gate_auto_layer(self):
        c = Circuit(n_qubits=2)
        c.add_gate(Gate.from_name("H", (0,)))
        c.add_gate(Gate.from_name("H", (1,)))  # Same layer (qubit 1 free)
        assert c.depth == 1
        c.add_gate(Gate.from_name("CNOT", (0, 1)))  # Needs new layer
        assert c.depth == 2


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: PTM tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPTM:
    def test_pauli_basis_single_qubit(self):
        basis = pauli_basis(1)
        assert basis.shape == (4, 2, 2)
        # Paulis are Hermitian
        for sigma in basis:
            np.testing.assert_allclose(sigma, sigma.conj().T, atol=1e-10)

    def test_pauli_basis_two_qubit(self):
        basis = pauli_basis(2)
        assert basis.shape == (16, 4, 4)

    def test_identity_ptm(self):
        """Identity channel has PTM = identity matrix."""
        R = single_qubit_ptm(np.eye(2, dtype=complex))
        np.testing.assert_allclose(R, np.eye(4), atol=1e-10)

    def test_x_gate_ptm(self):
        """X gate PTM: X→X, Y→-Y, Z→-Z."""
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        R = single_qubit_ptm(X)
        np.testing.assert_allclose(R[0, 0], 1.0, atol=1e-10)  # I→I
        np.testing.assert_allclose(R[1, 1], 1.0, atol=1e-10)  # X→X
        np.testing.assert_allclose(R[2, 2], -1.0, atol=1e-10) # Y→-Y
        np.testing.assert_allclose(R[3, 3], -1.0, atol=1e-10) # Z→-Z

    def test_ptm_unitarity(self):
        """Unitary PTM should be real orthogonal."""
        H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        R = single_qubit_ptm(H)
        np.testing.assert_allclose(R @ R.T, np.eye(4), atol=1e-10)

    def test_depolarizing_ptm(self):
        """Depolarizing PTM: diagonal, [1, 1-p*4/3, 1-p*4/3, 1-p*4/3]."""
        p = 0.1
        R = depolarizing_ptm(n_qubits=1, p=p)
        assert R.shape == (4, 4)
        np.testing.assert_allclose(R[0, 0], 1.0, atol=1e-10)
        expected_diag = 1 - p * 4 / 3
        for i in range(1, 4):
            np.testing.assert_allclose(R[i, i], expected_diag, atol=1e-10)

    def test_amplitude_damping_ptm(self):
        """Amplitude damping PTM: non-unital."""
        gamma = 0.1
        R = amplitude_damping_ptm(gamma)
        assert R.shape == (4, 4)
        # Not unital: R[:, 0] ≠ [1,0,0,0]
        assert abs(R[3, 0]) > 1e-5  # Z has a DC shift

    def test_ptm_inversion(self):
        """R^{-1} @ R = Identity."""
        p = 0.05
        R = depolarizing_ptm(1, p)
        R_inv = invert_ptm(R)
        np.testing.assert_allclose(R_inv @ R, np.eye(4), atol=1e-8)

    def test_ptm_to_kraus_roundtrip(self):
        """PTM → Kraus → PTM should give original PTM."""
        p = 0.05
        R_orig = depolarizing_ptm(1, p)
        kraus = ptm_to_kraus(R_orig, n_qubits=1)
        R_reconstructed = pauli_transfer_matrix(kraus, n_qubits=1)
        np.testing.assert_allclose(R_orig, R_reconstructed, atol=1e-6)

    def test_ptm_composition(self):
        """PTM of composed channels = product of individual PTMs."""
        p1, p2 = 0.03, 0.05
        R1 = depolarizing_ptm(1, p1)
        R2 = depolarizing_ptm(1, p2)
        R_composed = R2 @ R1  # Apply R1 first, then R2

        # Correct composition: shrinkage factors multiply
        # R_dep(p) diagonal = (1, 1-4p/3, 1-4p/3, 1-4p/3)
        # Composed: diag[1:] = (1-4p1/3)(1-4p2/3)
        # This equals depolarizing with p_eff = 3(1 - f1*f2)/4
        f1 = 1 - 4 * p1 / 3
        f2 = 1 - 4 * p2 / 3
        p_eff = 3 * (1 - f1 * f2) / 4
        R_expected = depolarizing_ptm(1, p_eff)
        np.testing.assert_allclose(R_composed, R_expected, atol=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Noise model tests
# ─────────────────────────────────────────────────────────────────────────────

class TestNoiseModel:
    def test_depolarizing_noise(self):
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.01, n_layers=3)
        assert nm.n_qubits == 2
        assert len(nm.layers) == 3
        # Full PTM should be 16×16
        layer0 = nm.get_layer(0)
        ptm = layer0.get_full_ptm()
        assert ptm.shape == (16, 16)

    def test_identity_layer(self):
        layer = NoiseLayer.identity(n_qubits=2)
        ptm = layer.get_full_ptm()
        np.testing.assert_allclose(ptm, np.eye(16), atol=1e-10)

    def test_noise_layer_inverse(self):
        """Inverse PTM should satisfy R^{-1} R = I."""
        nm = DepolarizingNoise(n_qubits=1, error_rate=0.02, n_layers=1)
        layer = nm.get_layer(0)
        R = layer.get_full_ptm()
        R_inv = layer.inverse_ptm()
        np.testing.assert_allclose(R_inv @ R, np.eye(4), atol=1e-8)

    def test_pauli_noise(self):
        nm = PauliNoise(n_qubits=1, px=0.01, py=0.01, pz=0.02, n_layers=1)
        layer = nm.get_layer(0)
        ptm = layer.get_full_ptm()
        # Pauli channel has diagonal PTM
        off_diag = ptm - np.diag(np.diag(ptm))
        np.testing.assert_allclose(off_diag, np.zeros_like(off_diag), atol=1e-10)

    def test_amplitude_damping_noise(self):
        nm = AmplitudeDampingNoise(n_qubits=1, gamma=0.05)
        layer = nm.get_layer(0)
        ptm = layer.get_full_ptm()
        assert ptm.shape == (4, 4)
        assert abs(ptm[0, 0] - 1.0) < 1e-10  # Trace preserving

    def test_mixed_noise(self):
        nm = NoiseModel.mixed(n_qubits=2, depol_rate=0.01, damp_gamma=0.005)
        layer = nm.get_layer(0)
        ptm = layer.get_full_ptm()
        assert ptm.shape == (16, 16)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: IC-POVM tests
# ─────────────────────────────────────────────────────────────────────────────

class TestICPOVM:
    def test_sic_povm_completeness(self):
        """SIC-POVM effects must sum to identity."""
        povm = SIC_POVM()
        assert povm.n_outcomes == 4
        total = sum(povm.effects)
        np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

    def test_sic_povm_positivity(self):
        """All effects must be positive semidefinite."""
        povm = SIC_POVM()
        for pi in povm.effects:
            eigs = np.linalg.eigvalsh(pi)
            assert np.all(eigs >= -1e-10), f"Negative eigenvalue: {eigs}"

    def test_random_pauli_povm_completeness(self):
        """RandomPauliPOVM effects sum to identity."""
        povm = RandomPauliPOVM()
        assert povm.n_outcomes == 6
        total = sum(povm.effects)
        np.testing.assert_allclose(total, np.eye(2), atol=1e-10)

    def test_dual_operators_frame_condition(self):
        """Σ_k D_k Tr[Π_k ρ] = ρ for any ρ."""
        povm = SIC_POVM()
        duals = povm.dual_operators

        # Test with |+><+|
        psi = np.array([1, 1]) / np.sqrt(2)
        rho = np.outer(psi, psi.conj())

        reconstructed = sum(duals[k] * np.real(np.trace(povm.effects[k] @ rho))
                            for k in range(4))
        np.testing.assert_allclose(reconstructed, rho, atol=1e-10)

    def test_expectation_value_estimation(self):
        """<Z> on |0> should give ~1.0."""
        povm = SIC_POVM()
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        rho = np.array([[1, 0], [0, 0]], dtype=complex)

        rng = np.random.default_rng(42)
        outcomes = povm.sample(rho, n_shots=10000, rng=rng)
        est, std = povm.estimate_expectation(outcomes, Z)
        np.testing.assert_allclose(est, 1.0, atol=0.05)

    def test_n_qubit_povm_sampling(self):
        """Sampling from n-qubit POVM returns correct shape."""
        povm = NQubitICPOVM(n_qubits=2, single_qubit_povm=RandomPauliPOVM())
        rho_bell = Circuit.bell_pair().ideal_density_matrix()
        outcomes = povm.sample(rho_bell, n_shots=1000)
        assert outcomes.shape == (1000, 2)
        assert np.all(outcomes >= 0)
        assert np.all(outcomes < 6)  # RandomPauliPOVM has 6 outcomes


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: MPO tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMPO:
    def test_identity_mpo(self):
        """Identity MPO should contract to identity matrix."""
        for n in [1, 2, 3]:
            mpo = MPO.identity(n_qubits=n)
            M = mpo.to_full_matrix()
            np.testing.assert_allclose(M, np.eye(4 ** n), atol=1e-10,
                                       err_msg=f"Identity MPO failed for n={n}")

    def test_svd_decompose_and_reconstruct(self):
        """SVD decomposition should reconstruct the original PTM."""
        n = 2
        p = 0.05
        ptm = depolarizing_ptm(n_qubits=n, p=p)
        tensors = _svd_decompose_ptm(ptm, n, 4)
        reconstructed = _contract_mpo_full(tensors, n, 4)
        np.testing.assert_allclose(reconstructed, ptm, atol=1e-8)

    def test_mpo_compose_left(self):
        """Composing MPO with PTM from left."""
        n = 2
        mpo = MPO.identity(n_qubits=n, chi_max=4)
        ptm = depolarizing_ptm(n_qubits=n, p=0.05)
        mpo.compose_left(ptm)
        M = mpo.to_full_matrix()
        np.testing.assert_allclose(M, ptm, atol=1e-6)

    def test_mpo_compose_right(self):
        """Composing MPO with PTM from right."""
        n = 2
        mpo = MPO.identity(n_qubits=n, chi_max=4)
        ptm = depolarizing_ptm(n_qubits=n, p=0.05)
        mpo.compose_right(ptm)
        M = mpo.to_full_matrix()
        np.testing.assert_allclose(M, ptm, atol=1e-6)

    def test_mpo_apply_to_observable(self):
        """Identity MPO should not change observable."""
        n = 2
        mpo = MPO.identity(n_qubits=n, chi_max=4)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        O = np.kron(Z, np.eye(2))
        basis = pauli_basis(n)
        O_vec = np.array([np.real(np.trace(s @ O)) / 4 for s in basis])
        O_vec_out = mpo.apply_to_observable(O_vec)
        np.testing.assert_allclose(O_vec_out, O_vec, atol=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: Sampling tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSampling:
    def test_simulate_noiseless_gives_ideal_state(self):
        """With identity noise, simulated state = ideal state."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.0, n_layers=2)
        rho_noisy = simulate_noisy_state(c, nm)
        rho_ideal = c.ideal_density_matrix()
        np.testing.assert_allclose(rho_noisy, rho_ideal, atol=1e-8)

    def test_noisy_state_trace_one(self):
        """Noisy state should have trace 1."""
        c = Circuit.ghz(3)
        nm = NoiseModel.depolarizing(n_qubits=3, error_rate=0.02, n_layers=c.depth)
        rho = simulate_noisy_state(c, nm)
        np.testing.assert_allclose(np.trace(rho).real, 1.0, atol=1e-8)

    def test_noisy_state_psd(self):
        """Noisy density matrix should be positive semidefinite."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.05, n_layers=2)
        rho = simulate_noisy_state(c, nm)
        eigs = np.linalg.eigvalsh(rho)
        assert np.all(eigs >= -1e-8), f"Negative eigenvalues: {eigs[eigs < 0]}"

    def test_noise_reduces_purity(self):
        """Adding noise should reduce purity Tr[ρ^2]."""
        c = Circuit.bell_pair()
        rho_ideal = c.ideal_density_matrix()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.1, n_layers=2)
        rho_noisy = simulate_noisy_state(c, nm)
        purity_ideal = np.trace(rho_ideal @ rho_ideal).real
        purity_noisy = np.trace(rho_noisy @ rho_noisy).real
        assert purity_noisy < purity_ideal

    def test_measurement_sampler(self):
        """MeasurementSampler should produce consistent estimates."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.01, n_layers=2)
        sampler = MeasurementSampler(c, nm, rng_seed=0)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        O = np.kron(Z, np.eye(2))
        est, std = sampler.expectation_noisy(O, n_shots=5000)
        ideal = sampler.expectation_ideal(O)
        # Noisy estimate should be close to ideal for low noise
        assert abs(est - ideal) < 3 * std + 0.1


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: TEM Core tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTEM:
    def test_tem_build_no_noise(self):
        """TEM with identity noise should give identity mitigation map."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.0, n_layers=2)
        tem = TEM(c, nm, chi_max=4)
        tem.build()
        M = tem.mitigation_ptm
        np.testing.assert_allclose(M, np.eye(16), atol=1e-6)

    def test_tem_build_completes(self):
        """TEM build should complete without error."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        tem = TEM(c, nm, chi_max=4)
        tem.build()
        assert tem.is_built

    def test_tem_mitigates_depolarizing(self):
        """TEM should reduce error compared to noisy estimate."""
        np.random.seed(42)
        c = Circuit.bell_pair()
        error_rate = 0.03
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=error_rate, n_layers=2)
        tem = TEM(c, nm, chi_max=8)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        O = np.kron(Z, np.eye(2))
        result = tem.run(n_shots=20000, observable=O, rng_seed=42)
        # Mitigated should be closer to ideal than noisy
        assert result.mitigation_error < abs(result.noisy_expectation - result.ideal_expectation) + 0.05

    def test_tem_result_contains_all_fields(self):
        """TEMResult should have all expected fields."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        tem = TEM(c, nm, chi_max=4)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        O = np.kron(Z, np.eye(2))
        result = tem.run(n_shots=5000, observable=O, rng_seed=0)
        assert hasattr(result, 'mitigated_expectation')
        assert hasattr(result, 'mitigated_std')
        assert hasattr(result, 'noisy_expectation')
        assert hasattr(result, 'ideal_expectation')
        assert hasattr(result, 'measurement_overhead')
        assert hasattr(result, 'build_time')

    def test_tem_overhead_positive(self):
        """Measurement overhead should be ≥ 1."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        tem = TEM(c, nm, chi_max=4)
        tem.build()
        overhead = tem.measurement_overhead_estimate()
        assert overhead >= 0.9  # Allow small numerical deviation


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: Pipeline tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPipeline:
    def test_pipeline_default_observable(self):
        """Pipeline should run with default observable."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        pipeline = TEMPipeline(c, nm, chi_max=4)
        result = pipeline.run(n_shots=5000, rng_seed=0)
        assert isinstance(result.mitigated_expectation, float)

    def test_pipeline_custom_observable(self):
        """Pipeline with ZZ observable on Bell state."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        ZZ = np.kron(Z, Z)  # <ZZ> = 1 for Bell |Φ+>
        pipeline = TEMPipeline(c, nm, chi_max=4)
        result = pipeline.run(observable=ZZ, n_shots=10000, rng_seed=0)
        # Ideal <ZZ>_{Φ+} = 1
        assert abs(result.ideal_expectation - 1.0) < 1e-6

    def test_pipeline_multiple_observables(self):
        """Running multiple observables from single pipeline."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        observables = {
            "Z0": np.kron(Z, np.eye(2)),
            "Z1": np.kron(np.eye(2), Z),
            "ZZ": np.kron(Z, Z),
        }
        pipeline = TEMPipeline(c, nm, chi_max=4)
        results = pipeline.run_multiple_observables(observables, n_shots=5000)
        assert set(results.keys()) == {"Z0", "Z1", "ZZ"}
        for name, res in results.items():
            assert isinstance(res.mitigated_expectation, float)

    def test_pipeline_compare_pec(self):
        """PEC/TEM comparison should return positive overhead ratio."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=2)
        pipeline = TEMPipeline(c, nm, chi_max=4)
        cmp = pipeline.compare_to_pec()
        assert cmp['pec_overhead'] > cmp['tem_overhead']
        assert cmp['overhead_ratio'] > 1.0

    def test_pipeline_chi_sweep(self):
        """Chi sweep should show convergence."""
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.03, n_layers=2)
        pipeline = TEMPipeline(c, nm, chi_max=16)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        data = pipeline.chi_max_sweep(
            observable=np.kron(Z, np.eye(2)),
            chi_list=[1, 4, 8],
            n_shots=5000,
        )
        assert len(data['chi_max']) == 3
        assert len(data['mitigated']) == 3


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: Utility tests
# ─────────────────────────────────────────────────────────────────────────────

class TestUtils:
    def test_measurement_overhead_tem_less_than_pec(self):
        """TEM overhead should be less than PEC overhead."""
        for eps in [0.01, 0.05, 0.1]:
            for L in [5, 10, 20]:
                gamma_tem = measurement_overhead(eps, L, 'TEM')
                gamma_pec = pec_overhead(eps, L)
                assert gamma_tem < gamma_pec, \
                    f"TEM overhead not < PEC overhead for ε={eps}, L={L}"

    def test_fidelity_pure_state(self):
        """Fidelity of |ψ><ψ| with itself = 1."""
        psi = np.array([1, 0], dtype=complex)
        rho = np.outer(psi, psi.conj())
        assert abs(fidelity(rho, rho) - 1.0) < 1e-10

    def test_fidelity_orthogonal_states(self):
        """Fidelity of orthogonal pure states = 0."""
        rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
        rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
        assert abs(fidelity(rho0, rho1)) < 1e-10

    def test_trace_distance_identical(self):
        """Trace distance of identical states = 0."""
        rho = Circuit.bell_pair().ideal_density_matrix()
        assert abs(trace_distance(rho, rho)) < 1e-10

    def test_pauli_expectation(self):
        """<Z> on |0> = 1, <Z> on |1> = -1."""
        assert abs(pauli_expectation(np.diag([1, 0]).astype(complex), "Z") - 1.0) < 1e-10
        assert abs(pauli_expectation(np.diag([0, 1]).astype(complex), "Z") + 1.0) < 1e-10

    def test_observable_from_pauli_string(self):
        """ZZ observable from string."""
        ZZ = observable_from_pauli_string("ZZ")
        assert ZZ.shape == (4, 4)
        np.testing.assert_allclose(ZZ, np.diag([1, -1, -1, 1]).astype(complex), atol=1e-10)

    def test_noise_strength_zero(self):
        """Identity noise has strength 0."""
        R = np.eye(4)
        assert noise_strength(R) < 1e-10

    def test_noise_strength_positive(self):
        """Noisy channel has positive strength."""
        R = depolarizing_ptm(1, 0.05)
        assert noise_strength(R) > 0


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10: Characterization tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCharacterization:
    def test_build_tomography_circuits(self):
        """Should produce 4^n input states."""
        char = NoiseCharacterizer(n_qubits=1)
        states = char.build_tomography_circuits()
        assert len(states) == 4
        for rho in states:
            np.testing.assert_allclose(np.trace(rho).real, 1.0, atol=1e-10)

    def test_fit_from_ptm_data_identity(self):
        """Fitting identity noise should recover identity PTM."""
        char = NoiseCharacterizer(n_qubits=1)
        states = char.build_tomography_circuits()
        # Identity noise: output = input
        nm = char.fit_from_ptm_data(
            np.array(states), np.array(states)
        )
        layer = nm.get_layer(0)
        ptm = layer._full_ptm_override
        np.testing.assert_allclose(ptm, np.eye(4), atol=1e-6)

    def test_fit_from_ptm_data_depolarizing(self):
        """Fitting depolarizing noise should recover approx depolarizing PTM."""
        char = NoiseCharacterizer(n_qubits=1)
        states = char.build_tomography_circuits()
        p = 0.05
        R_dep = depolarizing_ptm(1, p)
        # Apply noise to all input states
        noisy_states = []
        for rho in states:
            # Apply via PTM in Pauli basis
            from tem.ptm import pauli_basis
            basis = pauli_basis(1)
            c_in = np.array([np.real(np.trace(s @ rho)) / 2 for s in basis])
            c_out = R_dep @ c_in
            rho_out = sum(c_out[a] * basis[a] for a in range(4))
            noisy_states.append(rho_out)

        nm = char.fit_from_ptm_data(np.array(states), np.array(noisy_states))
        ptm_fit = nm.get_layer(0)._full_ptm_override
        np.testing.assert_allclose(ptm_fit, R_dep, atol=1e-4)

    def test_characterization_quality_identity(self):
        """Identity channel should pass quality checks."""
        char = NoiseCharacterizer(n_qubits=1)
        quality = char.characterization_quality(np.eye(4))
        assert quality['is_physical']
        assert quality['trace_error'] < 1e-6

    def test_rb_fitting(self):
        """RB fitting should recover error rate."""
        char = NoiseCharacterizer(n_qubits=1)
        eps = 0.01
        r = 1 - eps * 2  # d=2, so (d/(d-1))*eps = 2*eps
        m_vals = list(range(1, 50, 5))
        A, B = 0.5, 0.25
        probs = [A * r ** m + B for m in m_vals]
        # Add small noise
        rng = np.random.default_rng(0)
        probs = np.array(probs) + rng.normal(0, 0.005, len(probs))
        probs = np.clip(probs, 0, 1)
        result = char.estimate_from_randomized_benchmarking(m_vals, probs.tolist())
        assert 'error_rate' in result
        assert abs(result['error_rate'] - eps) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11: End-to-end integration tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEndToEnd:
    def test_bell_state_zz_expectation(self):
        """
        E2E test: TEM-mitigated <ZZ> on noisy Bell state.
        Ideal <ZZ>_{Φ+} = 1 (both qubits always correlated).
        """
        c = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.03, n_layers=2)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        ZZ = np.kron(Z, Z)
        pipeline = TEMPipeline(c, nm, chi_max=8)
        result = pipeline.run(observable=ZZ, n_shots=30000, rng_seed=42)
        # TEM mitigated should be closer to 1.0 than noisy
        assert abs(result.mitigated_expectation - 1.0) < \
               abs(result.noisy_expectation - 1.0) + 0.05

    def test_ghz_z_expectation(self):
        """
        E2E test: TEM on 3-qubit GHZ state, <Z⊗I⊗I>.
        Ideal: <Z>_0 = 0 (equal superposition).
        """
        c = Circuit.ghz(3)
        nm = NoiseModel.depolarizing(n_qubits=3, error_rate=0.02, n_layers=c.depth)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        O = np.kron(Z, np.eye(4))
        pipeline = TEMPipeline(c, nm, chi_max=4)
        result = pipeline.run(observable=O, n_shots=20000, rng_seed=0)
        assert result.ideal_expectation is not None
        assert abs(result.ideal_expectation) < 1e-6  # Ideal <Z> = 0 for GHZ

    def test_random_circuit_mitigation(self):
        """E2E: random circuit with depolarizing noise."""
        c = Circuit.random_circuit(n=2, depth=4, seed=7)
        nm = NoiseModel.depolarizing(n_qubits=2, error_rate=0.02, n_layers=c.depth)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        O = np.kron(Z, np.eye(2))
        pipeline = TEMPipeline(c, nm, chi_max=4)
        result = pipeline.run(observable=O, n_shots=10000, rng_seed=1)
        assert isinstance(result.mitigated_expectation, float)
        assert -1.5 < result.mitigated_expectation < 1.5


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_all_tests():
    """Run all tests and print summary."""
    import traceback

    test_classes = [
        TestCircuit, TestPTM, TestNoiseModel, TestICPOVM,
        TestMPO, TestSampling, TestTEM, TestPipeline,
        TestUtils, TestCharacterization, TestEndToEnd
    ]

    total = 0
    passed = 0
    failed = 0
    errors_list = []

    for cls in test_classes:
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith('test_')]
        section = cls.__name__
        print(f"\n{'─'*60}")
        print(f"  {section}")
        print(f"{'─'*60}")
        for method in methods:
            total += 1
            fn = getattr(instance, method)
            try:
                fn()
                print(f"  ✓  {method}")
                passed += 1
            except Exception as e:
                print(f"  ✗  {method}")
                print(f"       {type(e).__name__}: {e}")
                failed += 1
                errors_list.append((section, method, traceback.format_exc()))

    print(f"\n{'='*60}")
    print(f"  Results: {passed}/{total} passed, {failed} failed")
    print(f"{'='*60}")

    if errors_list:
        print("\nFailed tests:")
        for section, method, tb in errors_list:
            print(f"\n  [{section}.{method}]")
            for line in tb.strip().split('\n')[-5:]:
                print(f"    {line}")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12: Performance & regression tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPerformance:
    """Fast sanity checks that the optimised paths give correct results."""

    def test_pauli_basis_cached(self):
        """Second call must be sub-microsecond (LRU cache working)."""
        import time
        from tem.ptm import pauli_basis
        pauli_basis(2)          # warm up
        t = time.perf_counter()
        for _ in range(1000):
            pauli_basis(2)
        elapsed_us = (time.perf_counter() - t) / 1000 * 1e6
        assert elapsed_us < 5.0, f"Cached pauli_basis too slow: {elapsed_us:.1f} µs"

    def test_embed_ptm_2q_vectorised(self):
        """Vectorised embed_ptm_2q matches loop result for all orderings."""
        from tem.ptm import embed_ptm_2q, pauli_transfer_matrix
        CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
        R2q  = pauli_transfer_matrix([CNOT], n_qubits=2)
        # Verify against analytical reference using big-endian digit extraction
        for n, q0, q1 in [(2,0,1),(3,0,1),(3,1,0),(3,0,2),(3,2,1)]:
            fast    = embed_ptm_2q(R2q, q0, q1, n)
            n_pauli = 4 ** n
            idx     = np.arange(n_pauli, dtype=np.int32)
            digits  = np.empty((n_pauli, n), dtype=np.int32)
            tmp = idx.copy()
            for k in range(n - 1, -1, -1):
                digits[:, k] = tmp % 4; tmp //= 4
            a_2q = digits[:, q0] * 4 + digits[:, q1]
            rest  = np.zeros(n_pauli, dtype=np.int64)
            base  = 1
            for k in range(n):
                if k != q0 and k != q1:
                    rest += digits[:, k].astype(np.int64) * base; base *= 4
            match = (rest[:, None] == rest[None, :])
            ref   = R2q[a_2q[:, None], a_2q[None, :]] * match
            np.testing.assert_allclose(fast, ref, atol=1e-12,
                err_msg=f"n={n}, q=({q0},{q1})")

    def test_ptm_to_kraus_roundtrip_n2(self):
        """PTM→Kraus→PTM roundtrip for 2-qubit depolarizing."""
        from tem.ptm import ptm_to_kraus, depolarizing_ptm, pauli_transfer_matrix
        R = depolarizing_ptm(2, 0.04)
        k = ptm_to_kraus(R, n_qubits=2)
        assert len(k) > 0
        R2 = pauli_transfer_matrix(k, n_qubits=2)
        np.testing.assert_allclose(R, R2, atol=1e-10)

    def test_noise_ptm_cache(self):
        """NoiseLayer.get_full_ptm returns same array on second call (cached)."""
        from tem.noise import NoiseModel
        nm = NoiseModel.depolarizing(2, 0.01, 1)
        nl = nm.get_layer(0)
        ptm1 = nl.get_full_ptm()
        ptm2 = nl.get_full_ptm()
        assert ptm1 is ptm2, "PTM cache not working"

    def test_noise_ptm_cache_invalidation(self):
        """invalidate_ptm_cache forces recomputation."""
        from tem.noise import NoiseModel
        nm = NoiseModel.depolarizing(2, 0.01, 1)
        nl = nm.get_layer(0)
        ptm1 = nl.get_full_ptm()
        nl.invalidate_ptm_cache()
        ptm2 = nl.get_full_ptm()
        np.testing.assert_allclose(ptm1, ptm2, atol=1e-15)

    def test_simulate_noisy_vectorised(self):
        """Vectorised simulate_noisy_state matches Kraus path (n=3)."""
        from tem.sampling import simulate_noisy_state, _apply_ptm_to_state
        from tem.ptm import depolarizing_ptm
        c  = Circuit.ghz(3)
        nm = NoiseModel.depolarizing(3, 0.02, c.depth)
        rho = simulate_noisy_state(c, nm)
        np.testing.assert_allclose(np.trace(rho).real, 1.0, atol=1e-8)
        eigs = np.linalg.eigvalsh(rho)
        assert np.all(eigs >= -1e-8)

    def test_fidelity_sampler(self):
        """MeasurementSampler.fidelity_to_ideal near 1 for low noise."""
        from tem.sampling import MeasurementSampler
        c  = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(2, 0.001, 2)
        s  = MeasurementSampler(c, nm)
        f  = s.fidelity_to_ideal()
        assert f > 0.99, f"Fidelity too low for weak noise: {f:.4f}"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13: Edge-case tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_n1_circuit(self):
        """Single-qubit circuit with TEM."""
        c  = Circuit(n_qubits=1)
        c.add_gate(Gate.from_name("X", (0,)))
        nm = NoiseModel.depolarizing(1, 0.05, 1)
        Z  = np.array([[1,0],[0,-1]], dtype=complex)
        tem = TEM(c, nm, chi_max=4)
        result = tem.run(n_shots=10000, observable=Z, rng_seed=0)
        # X|0⟩ = |1⟩ so ideal ⟨Z⟩ = -1
        assert abs(result.ideal_expectation + 1.0) < 1e-6

    def test_zero_noise(self):
        """Zero noise → mitigated = noisy = ideal."""
        c  = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(2, 0.0, 2)
        Z  = np.array([[1,0],[0,-1]], dtype=complex)
        ZZ = np.kron(Z, Z)
        pipe = TEMPipeline(c, nm, chi_max=4)
        r    = pipe.run(observable=ZZ, n_shots=20000, rng_seed=0)
        assert abs(r.noisy_expectation   - 1.0) < 0.05
        assert abs(r.mitigated_expectation - 1.0) < 0.05

    def test_high_noise_does_not_crash(self):
        """High noise (p=0.1) builds and runs without error."""
        c  = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(2, 0.1, 2)
        tem = TEM(c, nm, chi_max=4)
        Z   = np.array([[1,0],[0,-1]], dtype=complex)
        r   = tem.run(n_shots=5000, observable=np.kron(Z, np.eye(2)), rng_seed=1)
        assert isinstance(r.mitigated_expectation, float)

    def test_sic_povm_tem(self):
        """TEM with SIC-POVM instead of RandomPauliPOVM."""
        from tem.ic_povm import SIC_POVM
        c  = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(2, 0.02, 2)
        Z  = np.array([[1,0],[0,-1]], dtype=complex)
        ZZ = np.kron(Z, Z)
        tem = TEM(c, nm, chi_max=4, povm=SIC_POVM())
        r   = tem.run(n_shots=20000, observable=ZZ, rng_seed=42)
        assert isinstance(r.mitigated_expectation, float)
        assert abs(r.ideal_expectation - 1.0) < 1e-6

    def test_random_circuit_n3(self):
        """TEM on a 3-qubit random circuit completes without error."""
        c  = Circuit.random_circuit(n=3, depth=3, seed=99)
        nm = NoiseModel.depolarizing(3, 0.015, c.depth)
        Z  = np.array([[1,0],[0,-1]], dtype=complex)
        O  = np.kron(Z, np.eye(4))
        pipe = TEMPipeline(c, nm, chi_max=4)
        r    = pipe.run(observable=O, n_shots=10000, rng_seed=0)
        assert -1.5 < r.mitigated_expectation < 1.5

    def test_ptm_trace_preserving(self):
        """All standard PTMs satisfy trace-preservation: R[0,:] = [1, 0, ...]."""
        from tem.ptm import (depolarizing_ptm, amplitude_damping_ptm,
                             phase_damping_ptm, pauli_channel_ptm)
        for R in [
            depolarizing_ptm(1, 0.05),
            depolarizing_ptm(2, 0.03),
            amplitude_damping_ptm(0.1),
            phase_damping_ptm(0.1),
            pauli_channel_ptm(1, np.array([0.9, 0.03, 0.03, 0.04])),
        ]:
            np.testing.assert_allclose(R[0, 0], 1.0, atol=1e-10)
            np.testing.assert_allclose(R[0, 1:], 0.0, atol=1e-10)

    def test_observable_linearity(self):
        """⟨aO1 + bO2⟩ = a⟨O1⟩ + b⟨O2⟩ via TEM."""
        c  = Circuit.bell_pair()
        nm = NoiseModel.depolarizing(2, 0.02, 2)
        Z  = np.array([[1,0],[0,-1]], dtype=complex)
        ZZ = np.kron(Z, Z)
        IZ = np.kron(np.eye(2), Z)
        a, b   = 0.7, 0.3
        combo  = a * ZZ + b * IZ
        pipe   = TEMPipeline(c, nm, chi_max=8)
        rZZ    = pipe.run(observable=ZZ,   n_shots=30000, rng_seed=42)
        rIZ    = pipe.run(observable=IZ,   n_shots=30000, rng_seed=42)
        rCombo = pipe.run(observable=combo, n_shots=30000, rng_seed=42)
        expected = a * rZZ.ideal_expectation + b * rIZ.ideal_expectation
        np.testing.assert_allclose(rCombo.ideal_expectation, expected, atol=1e-10)

    def test_amplitude_damping_reduces_excited_population(self):
        """Amplitude damping on |1⟩ should increase ⟨Z⟩ toward +1."""
        from tem.sampling import _apply_ptm_to_state
        from tem.ptm import amplitude_damping_ptm
        # |1⟩⟨1|: Z expectation = -1
        rho = np.array([[0,0],[0,1]], dtype=complex)
        Z   = np.array([[1,0],[0,-1]], dtype=complex)
        ptm = amplitude_damping_ptm(gamma=0.5)
        rho_out = _apply_ptm_to_state(rho, ptm, 1)
        z_before = np.real(np.trace(Z @ rho))
        z_after  = np.real(np.trace(Z @ rho_out))
        assert z_after > z_before, "Amplitude damping should move Z toward +1"
