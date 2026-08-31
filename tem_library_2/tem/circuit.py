"""
Circuit representation for TEM.

Circuits are stored as a sequence of layers, each layer containing
single-qubit and two-qubit gates acting on disjoint qubits (parallelism).
This layer structure is essential for the MPO-based TEM contraction.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Sequence
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Pauli and standard gate matrices
# ─────────────────────────────────────────────────────────────────────────────

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H_gate = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S_gate = np.array([[1, 0], [0, 1j]], dtype=complex)
T_gate = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
], dtype=complex)
CZ = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, -1],
], dtype=complex)
SWAP = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
], dtype=complex)

GATE_LIBRARY: Dict[str, np.ndarray] = {
    "I": I2, "X": X, "Y": Y, "Z": Z,
    "H": H_gate, "S": S_gate, "T": T_gate,
    "CNOT": CNOT, "CX": CNOT, "CZ": CZ, "SWAP": SWAP,
}


def Rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def Ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def Rz(theta: float) -> np.ndarray:
    return np.array([[np.exp(-1j * theta / 2), 0],
                     [0, np.exp(1j * theta / 2)]], dtype=complex)


def U3(theta: float, phi: float, lam: float) -> np.ndarray:
    """General single-qubit gate as in OpenQASM 2.0."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([
        [c, -np.exp(1j * lam) * s],
        [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
    ], dtype=complex)


# ─────────────────────────────────────────────────────────────────────────────
# Gate dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Gate:
    """
    A quantum gate acting on one or two qubits.

    Parameters
    ----------
    name : str
        Gate identifier (e.g. "H", "CNOT", "Rz").
    qubits : Tuple[int, ...]
        Target qubit indices (0-based).
    matrix : np.ndarray
        Unitary matrix of shape (2^n, 2^n) where n = len(qubits).
    params : Tuple[float, ...]
        Rotation angles or other continuous parameters.
    """
    name: str
    qubits: Tuple[int, ...]
    matrix: np.ndarray
    params: Tuple[float, ...] = field(default_factory=tuple)

    @classmethod
    def from_name(cls, name: str, qubits: Tuple[int, ...],
                  params: Tuple[float, ...] = ()) -> "Gate":
        name_upper = name.upper()
        if name_upper in GATE_LIBRARY:
            mat = GATE_LIBRARY[name_upper]
        elif name_upper == "RX":
            mat = Rx(params[0])
        elif name_upper == "RY":
            mat = Ry(params[0])
        elif name_upper == "RZ":
            mat = Rz(params[0])
        elif name_upper == "U3":
            mat = U3(*params[:3])
        else:
            raise ValueError(f"Unknown gate '{name}'. Provide matrix explicitly.")
        return cls(name=name, qubits=qubits, matrix=mat, params=params)

    @property
    def n_qubits(self) -> int:
        return len(self.qubits)

    @property
    def is_single_qubit(self) -> bool:
        return self.n_qubits == 1

    @property
    def is_two_qubit(self) -> bool:
        return self.n_qubits == 2

    def dagger(self) -> "Gate":
        return Gate(
            name=f"{self.name}†",
            qubits=self.qubits,
            matrix=self.matrix.conj().T,
            params=tuple(-p for p in self.params),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Layer: a collection of simultaneously applied gates (disjoint qubits)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Layer:
    """
    A single time-step of a quantum circuit.

    All gates in a layer act on disjoint qubits and can be executed in parallel.
    The layer collectively defines a unitary on all n_qubits qubits (identities
    on idle qubits).
    """
    gates: List[Gate]
    n_qubits: int

    def __post_init__(self):
        # Validate that no qubit appears twice
        seen = set()
        for g in self.gates:
            for q in g.qubits:
                if q in seen:
                    raise ValueError(
                        f"Qubit {q} appears more than once in this layer."
                    )
                seen.add(q)

    @property
    def active_qubits(self) -> List[int]:
        return [q for g in self.gates for q in g.qubits]

    @property
    def idle_qubits(self) -> List[int]:
        active = set(self.active_qubits)
        return [q for q in range(self.n_qubits) if q not in active]

    def full_unitary(self) -> np.ndarray:
        """
        Build the full 2^n × 2^n unitary matrix for the layer (tensor product
        of gate matrices, identity on idle qubits).
        """
        dim = 2 ** self.n_qubits
        U = np.eye(dim, dtype=complex)

        for gate in self.gates:
            # Embed the gate unitary into the full space
            U_gate = _embed_gate(gate, self.n_qubits)
            U = U_gate @ U

        return U


def _embed_gate(gate: Gate, n_total: int) -> np.ndarray:
    """Embed a gate matrix into the full n_total-qubit Hilbert space."""
    dim = 2 ** n_total
    U_full = np.eye(dim, dtype=complex)

    qubits = gate.qubits
    n_gate = len(qubits)
    mat = gate.matrix  # shape (2^n_gate, 2^n_gate)

    # Build basis permutation: bring target qubits to the front
    perm = list(qubits) + [q for q in range(n_total) if q not in qubits]
    inv_perm = np.argsort(perm)

    # Tensor reshape approach
    # State vector shape: (2,) * n_total
    U_full = np.zeros((dim, dim), dtype=complex)
    dim_rest = 2 ** (n_total - n_gate)

    for i in range(dim):
        bits_i = np.array(list(np.binary_repr(i, n_total)), dtype=int)
        bits_perm_i = bits_i[perm]
        gate_bits_i = bits_perm_i[:n_gate]
        rest_bits_i = bits_perm_i[n_gate:]
        gate_idx_i = int("".join(map(str, gate_bits_i)), 2)

        for j in range(dim):
            bits_j = np.array(list(np.binary_repr(j, n_total)), dtype=int)
            bits_perm_j = bits_j[perm]
            gate_bits_j = bits_perm_j[:n_gate]
            rest_bits_j = bits_perm_j[n_gate:]
            gate_idx_j = int("".join(map(str, gate_bits_j)), 2)

            if np.array_equal(rest_bits_i, rest_bits_j):
                U_full[i, j] = mat[gate_idx_i, gate_idx_j]

    return U_full


# ─────────────────────────────────────────────────────────────────────────────
# Circuit class
# ─────────────────────────────────────────────────────────────────────────────

class Circuit:
    """
    A quantum circuit represented as an ordered sequence of layers.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.
    layers : List[Layer]
        The circuit layers in temporal order.

    Examples
    --------
    >>> from tem.circuit import Circuit, Gate, Layer
    >>> g1 = Gate.from_name("H", (0,))
    >>> g2 = Gate.from_name("CNOT", (0, 1))
    >>> layer1 = Layer([g1], n_qubits=2)
    >>> layer2 = Layer([g2], n_qubits=2)
    >>> circuit = Circuit(n_qubits=2, layers=[layer1, layer2])
    """

    def __init__(self, n_qubits: int, layers: Optional[List[Layer]] = None):
        self.n_qubits = n_qubits
        self.layers: List[Layer] = layers or []

    def add_layer(self, gates: List[Gate]) -> "Circuit":
        """Add a new layer to the circuit."""
        self.layers.append(Layer(gates, self.n_qubits))
        return self

    def add_gate(self, gate: Gate, new_layer: bool = False) -> "Circuit":
        """
        Add a gate, either creating a new layer or appending to the last one
        if the qubits are available.
        """
        if new_layer or not self.layers:
            self.layers.append(Layer([gate], self.n_qubits))
        else:
            last_layer = self.layers[-1]
            occupied = set(last_layer.active_qubits)
            if any(q in occupied for q in gate.qubits):
                self.layers.append(Layer([gate], self.n_qubits))
            else:
                last_layer.gates.append(gate)
        return self

    @property
    def depth(self) -> int:
        return len(self.layers)

    @property
    def n_gates(self) -> int:
        return sum(len(l.gates) for l in self.layers)

    def full_unitary(self) -> np.ndarray:
        """Compute the full circuit unitary (product of layer unitaries)."""
        dim = 2 ** self.n_qubits
        U = np.eye(dim, dtype=complex)
        for layer in self.layers:
            U = layer.full_unitary() @ U
        return U

    def ideal_statevector(self, init_state: Optional[np.ndarray] = None) -> np.ndarray:
        """Simulate noiseless circuit, returning final state vector."""
        if init_state is None:
            psi = np.zeros(2 ** self.n_qubits, dtype=complex)
            psi[0] = 1.0
        else:
            psi = init_state.copy()
        U = self.full_unitary()
        return U @ psi

    def ideal_density_matrix(self) -> np.ndarray:
        """Simulate noiseless circuit, returning final density matrix."""
        psi = self.ideal_statevector()
        return np.outer(psi, psi.conj())

    # ── Factory methods ───────────────────────────────────────────────────────

    @classmethod
    def bell_pair(cls) -> "Circuit":
        """Create a Bell-pair circuit on 2 qubits."""
        c = cls(n_qubits=2)
        c.add_layer([Gate.from_name("H", (0,))])
        c.add_layer([Gate.from_name("CNOT", (0, 1))])
        return c

    @classmethod
    def ghz(cls, n: int) -> "Circuit":
        """GHZ state preparation on n qubits."""
        c = cls(n_qubits=n)
        c.add_layer([Gate.from_name("H", (0,))])
        for i in range(n - 1):
            c.add_layer([Gate.from_name("CNOT", (i, i + 1))])
        return c

    @classmethod
    def random_clifford(cls, n: int, depth: int, seed: int = 42) -> "Circuit":
        """Random Clifford circuit for benchmarking."""
        rng = np.random.default_rng(seed)
        clifford_1q = ["H", "S", "X", "Y", "Z"]
        c = cls(n_qubits=n)

        for _ in range(depth):
            gates = []
            qubits_used = set()
            # Single-qubit gates on every qubit
            for q in range(n):
                name = rng.choice(clifford_1q)
                gates.append(Gate.from_name(name, (q,)))
                qubits_used.add(q)
            c.add_layer(gates)

            # Two-qubit gates on alternating pairs
            if n >= 2:
                gates_2q = []
                qs = list(range(n))
                rng.shuffle(qs)
                for i in range(0, len(qs) - 1, 2):
                    q0, q1 = qs[i], qs[i + 1]
                    gates_2q.append(Gate.from_name("CNOT", (q0, q1)))
                if gates_2q:
                    c.add_layer(gates_2q)

        return c

    @classmethod
    def random_circuit(cls, n: int, depth: int, seed: int = 42,
                       two_qubit_prob: float = 0.3) -> "Circuit":
        """Random circuit with Rx, Ry, Rz single-qubit and CNOT two-qubit gates."""
        rng = np.random.default_rng(seed)
        c = cls(n_qubits=n)
        for _ in range(depth):
            gates = []
            for q in range(n):
                axis = rng.choice(["Rx", "Ry", "Rz"])
                theta = rng.uniform(0, 2 * np.pi)
                gates.append(Gate.from_name(axis, (q,), (theta,)))
            c.add_layer(gates)
            if n >= 2 and rng.random() < two_qubit_prob:
                q0, q1 = rng.choice(n, size=2, replace=False)
                c.add_layer([Gate.from_name("CNOT", (int(q0), int(q1)))])
        return c

    def __repr__(self) -> str:
        return (f"Circuit(n_qubits={self.n_qubits}, depth={self.depth}, "
                f"n_gates={self.n_gates})")
