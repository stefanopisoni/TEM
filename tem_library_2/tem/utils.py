"""
Utility functions for TEM.

Physical quantities, overhead formulae, and matrix algebra helpers.

References
----------
[1] Filippov et al., arXiv:2307.11740, Sec. IV.
[2] Filippov, Maniscalco, García-Pérez, arXiv:2403.13542, Sec. III.
"""

from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np


def measurement_overhead(error_rate: float, depth: int,
                          method: str = 'TEM') -> float:
    """
    Estimate the measurement overhead γ for error mitigation.

    The overhead γ^2 is the factor by which more shots are needed to achieve
    the same precision as the noise-free case.

    TEM:   γ_TEM ≈ exp(ε · L)          (leading order in ε)
    PEC:   γ_PEC ≈ exp(2ε · L)         (leading order in ε)
    ZNE:   γ_ZNE ≈ exp(k · ε · L) · k  (k = amplification factor)

    TEM achieves a quadratic advantage: γ_TEM^2 ≈ γ_PEC,
    meaning ~4× fewer shots needed for the same precision.

    Parameters
    ----------
    error_rate : float
        Per-gate depolarizing error rate ε.
    depth : int
        Circuit depth L (number of gate layers).
    method : str
        'TEM', 'PEC', or 'ZNE'.

    Returns
    -------
    gamma : float
        Measurement overhead.
    """
    eps = error_rate
    L = depth
    if method.upper() == 'TEM':
        return float(np.exp(eps * L))
    elif method.upper() == 'PEC':
        return float(np.exp(2 * eps * L))
    elif method.upper() == 'ZNE':
        return float(np.exp(3 * eps * L) * 3)  # k=3 amplification
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'TEM', 'PEC', or 'ZNE'.")


def pec_overhead(error_rate: float, depth: int) -> float:
    """PEC measurement overhead (convenience wrapper)."""
    return measurement_overhead(error_rate, depth, method='PEC')


def tem_advantage_ratio(error_rate: float, depth: int) -> float:
    """
    Ratio γ_PEC / γ_TEM — the advantage of TEM over PEC in overhead.

    For n qubits and L layers with per-gate error rate ε:
        Advantage = exp(ε · L) → large for deep circuits or large noise.
    """
    return pec_overhead(error_rate, depth) / measurement_overhead(error_rate, depth, 'TEM')


def required_shots(precision: float, overhead: float,
                   base_shots_formula: str = 'variance') -> int:
    """
    Estimate required shot count to achieve given precision after mitigation.

    For observable in [-1, 1]: Var[O] ≤ 1, so shots ≈ γ^2 / δ^2.

    Parameters
    ----------
    precision : float
        Target standard deviation δ for the mitigated estimate.
    overhead : float
        Measurement overhead γ.
    base_shots_formula : str
        'variance' uses shots = γ^2 / δ^2.

    Returns
    -------
    n_shots : int
    """
    return int(np.ceil(overhead ** 2 / precision ** 2))


def ptm_to_kraus(ptm: np.ndarray, n_qubits: int = 1) -> List[np.ndarray]:
    """
    Convert Pauli Transfer Matrix to Kraus operators.
    Wrapper around ptm.ptm_to_kraus for convenience.
    """
    from .ptm import ptm_to_kraus as _ptm_to_kraus
    return _ptm_to_kraus(ptm, n_qubits)


def kraus_to_ptm(kraus_ops: List[np.ndarray], n_qubits: int = 1) -> np.ndarray:
    """
    Convert Kraus operators to Pauli Transfer Matrix.
    """
    from .ptm import pauli_transfer_matrix
    return pauli_transfer_matrix(kraus_ops, n_qubits)


def partial_trace(rho: np.ndarray, keep_qubits: List[int], n: int) -> np.ndarray:
    """
    Compute the partial trace of an n-qubit density matrix.

    Parameters
    ----------
    rho : np.ndarray, shape (2^n, 2^n)
    keep_qubits : list of int
        Qubit indices to keep.
    n : int
        Total number of qubits.

    Returns
    -------
    rho_reduced : np.ndarray, shape (2^k, 2^k)
        Reduced density matrix for the kept qubits.
    """
    dim = 2 ** n
    keep = sorted(keep_qubits)
    trace_out = [q for q in range(n) if q not in keep]
    k = len(keep)
    d_keep = 2 ** k
    d_trace = 2 ** len(trace_out)

    rho_out = np.zeros((d_keep, d_keep), dtype=complex)

    for t_idx in range(d_trace):
        t_bits = list(map(int, np.binary_repr(t_idx, len(trace_out))))

        for r in range(d_keep):
            r_bits = list(map(int, np.binary_repr(r, k)))
            for c in range(d_keep):
                c_bits = list(map(int, np.binary_repr(c, k)))

                # Build full row/col indices
                row_full = [0] * n
                col_full = [0] * n
                for i, q in enumerate(keep):
                    row_full[q] = r_bits[i]
                    col_full[q] = c_bits[i]
                for i, q in enumerate(trace_out):
                    row_full[q] = t_bits[i]
                    col_full[q] = t_bits[i]

                row = int("".join(map(str, row_full)), 2)
                col = int("".join(map(str, col_full)), 2)
                rho_out[r, c] += rho[row, col]

    return rho_out


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """
    Quantum fidelity F(ρ, σ) = Tr[√(√ρ σ √ρ)]^2.

    For pure σ = |ψ><ψ|: F(ρ, σ) = <ψ|ρ|ψ>.
    """
    # Pure state case
    if np.abs(np.trace(sigma @ sigma) - 1.0) < 1e-8:
        return float(np.real(np.trace(sigma @ rho)))
    # General case
    sqrt_rho = matrix_sqrt(rho)
    M = sqrt_rho @ sigma @ sqrt_rho
    sv = np.linalg.svd(M, compute_uv=False)
    return float(np.sum(np.sqrt(np.clip(sv, 0, None))) ** 2)


def matrix_sqrt(A: np.ndarray) -> np.ndarray:
    """Compute matrix square root via eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.clip(eigvals, 0, None)
    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.conj().T


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """
    Trace distance T(ρ, σ) = (1/2) ||ρ - σ||_1 = (1/2) Tr|ρ - σ|.
    """
    diff = rho - sigma
    sv = np.linalg.svd(diff, compute_uv=False)
    return 0.5 * float(np.sum(sv))


def pauli_expectation(rho: np.ndarray, pauli_string: str) -> float:
    """
    Compute Tr[ρ P] for a Pauli string P like "ZZI", "XYZ".

    Parameters
    ----------
    rho : np.ndarray, shape (2^n, 2^n)
    pauli_string : str
        String of I, X, Y, Z characters, one per qubit.

    Returns
    -------
    float
    """
    _P = {'I': np.eye(2), 'X': np.array([[0,1],[1,0]]),
          'Y': np.array([[0,-1j],[1j,0]]), 'Z': np.array([[1,0],[0,-1]])}
    P = _P[pauli_string[0]].astype(complex)
    for ch in pauli_string[1:]:
        P = np.kron(P, _P[ch].astype(complex))
    return float(np.real(np.trace(rho @ P)))


def observable_from_pauli_string(pauli_string: str) -> np.ndarray:
    """Build observable matrix from Pauli string like 'ZZI'."""
    _P = {'I': np.eye(2, dtype=complex), 'X': np.array([[0,1],[1,0]], dtype=complex),
          'Y': np.array([[0,-1j],[1j,0]], dtype=complex),
          'Z': np.array([[1,0],[0,-1]], dtype=complex)}
    O = _P[pauli_string[0]]
    for ch in pauli_string[1:]:
        O = np.kron(O, _P[ch])
    return O


def mitigation_bias(mitigated: float, ideal: float) -> float:
    """Systematic error (bias) of the mitigated estimate."""
    return abs(mitigated - ideal)


def noise_strength(ptm: np.ndarray) -> float:
    """
    Estimate noise strength ε from a single-qubit PTM.
    ε ≈ 1 - min diagonal element of PTM (excluding PTM[0,0]=1).
    """
    diag = np.diag(ptm)
    if len(diag) <= 1:
        return 0.0
    return float(1 - np.min(np.abs(diag[1:])))


def print_summary(result, label: str = "TEM Result"):
    """Pretty-print a TEMResult."""
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Mitigated : {result.mitigated_expectation:.6f} ± {result.mitigated_std:.6f}")
    print(f"  Noisy     : {result.noisy_expectation:.6f} ± {result.noisy_std:.6f}")
    if result.ideal_expectation is not None:
        print(f"  Ideal     : {result.ideal_expectation:.6f}")
        print(f"  Error     : {result.mitigation_error:.6f}")
        noisy_err = abs(result.noisy_expectation - result.ideal_expectation)
        print(f"  Noise err : {noisy_err:.6f}")
        if noisy_err > 1e-8:
            print(f"  Improvement: {noisy_err / result.mitigation_error:.1f}×")
    print(f"  Overhead  : {result.measurement_overhead:.3f}")
    print(f"  Shots     : {result.n_shots}")
    print(f"  chi_max   : {result.chi_max}")
    print(f"{'='*50}\n")
