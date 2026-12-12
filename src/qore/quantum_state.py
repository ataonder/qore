from collections.abc import Sequence

import numpy as np

from ._validation import (
    validate_num_qubits,
    validate_qubit_index,
    validate_qubit_indices,
    validated_amplitudes,
)
from .qubit import Qubit
from .gate import Gate
from .gates import X, Y, Z


_PAULI_GATES = {"X": X, "Y": Y, "Z": Z}


def _validate_gate_targets(
    gate: Gate, qubits: tuple[int, ...], num_qubits: int
) -> tuple[int, ...]:
    if not isinstance(gate, Gate):
        raise TypeError("Gate must be a Gate instance.")

    if not isinstance(qubits, tuple):
        raise TypeError("Qubits must be provided as a tuple.")

    if len(qubits) != gate.num_qubits:
        raise ValueError(
            f"Gate acts on {gate.num_qubits} qubits, "
            f"but {len(qubits)} qubits were provided."
        )

    return validate_qubit_indices(qubits, num_qubits)


class QuantumState:
    def __init__(self, num_qubits: int, state=None) -> None:
        self.num_qubits = validate_num_qubits(num_qubits)
        dimension = 2 ** self.num_qubits

        if state is None:
            self.state = np.zeros(dimension, dtype=np.complex128)
            self.state[0] = 1.0
        else:
            self.state = validated_amplitudes(state, dimension)

    @classmethod
    def from_qubits(cls, *qubits: Qubit) -> "QuantumState":
        if not qubits:
            raise ValueError("At least one qubit is required.")

        state = np.array([1.0 + 0j], dtype=np.complex128)

        for qubit in qubits:
            if not isinstance(qubit, Qubit):
                raise TypeError("All arguments must be Qubit instances.")

            state = np.kron(state, qubit.state)

        return cls(len(qubits), state)

    def set_state(self, state) -> None:
        self.state = validated_amplitudes(state, 2 ** self.num_qubits)

    @property
    def probabilities(self) -> np.ndarray:
        return np.abs(self.state) ** 2

    def density_matrix(self) -> np.ndarray:
        """Return the full density matrix |ψ⟩⟨ψ| in computational basis order."""
        return np.outer(self.state, self.state.conj())

    def _bipartition(self, qubits: Sequence[int]) -> np.ndarray:
        """Group amplitudes by selected qubits (rows) and remaining qubits (columns)."""
        indices = validate_qubit_indices(qubits, self.num_qubits)
        if not indices:
            raise ValueError("Select at least one qubit to analyze.")

        tensor = self.state.reshape((2,) * self.num_qubits)
        ordered = np.moveaxis(tensor, indices, range(len(indices)))
        return ordered.reshape(2 ** len(indices), -1)

    def reduced_density_matrix(self, qubits: Sequence[int]) -> np.ndarray:
        """Trace out unselected qubits, keeping the supplied qubit order."""
        amplitudes = self._bipartition(qubits)
        return amplitudes @ amplitudes.conj().T

    def _density_spectrum(self, qubits: Sequence[int] | None) -> np.ndarray:
        if qubits is None:
            return np.ones(1)
        amplitudes = self._bipartition(qubits)
        if amplitudes.shape[1] == 1:
            return np.ones(1)

        # Squared Schmidt coefficients give the spectrum without forming ρ.
        weights = np.linalg.svd(amplitudes, compute_uv=False) ** 2
        return weights / weights.sum()

    def purity(self, qubits: Sequence[int] | None = None) -> float:
        """Return Tr(ρ²) for the selected qubits or the full pure state."""
        weights = self._density_spectrum(qubits)
        return float(weights @ weights)

    def entropy(self, qubits: Sequence[int] | None = None) -> float:
        """Return the von Neumann entropy in bits for a subsystem or the full state."""
        weights = self._density_spectrum(qubits)
        positive = weights[weights > 0]
        if positive.size == 1:
            return 0.0
        return float(-np.sum(positive * np.log2(positive)))

    def expectation(self, pauli: str) -> float:
        """Return the expectation of a Pauli string in q0-to-qN order."""
        if not isinstance(pauli, str):
            raise TypeError("The Pauli observable must be a string.")
        if len(pauli) != self.num_qubits or any(symbol not in "IXYZ" for symbol in pauli):
            raise ValueError("Provide one I, X, Y, or Z per qubit.")

        transformed = QuantumState(self.num_qubits, self.state)
        for qubit, symbol in enumerate(pauli):
            if symbol != "I":
                transformed.apply_gate(_PAULI_GATES[symbol], qubit=qubit)
        return float(np.vdot(self.state, transformed.state).real)

    def apply_gate(self, gate: Gate, qubit: int = 0, qubits: tuple[int, ...] | None = None) -> None:
        if qubits is None:
            qubits = (qubit,)

        qubits = _validate_gate_targets(gate, qubits, self.num_qubits)

        if len(qubits) == 1:
            # Each block contains the two rows mixed by this gate.
            stride = 2 ** (self.num_qubits - qubits[0] - 1)
            if stride == 1:
                # Adjacent pairs form a single matrix of row vectors.
                pairs = self.state.reshape(-1, 2)
                pairs[:] = pairs @ gate.matrix.T
            else:
                blocks = self.state.reshape(-1, 2, stride)
                blocks[:] = gate.matrix @ blocks
            return

        # Bring the operands to the front in gate order. Each column then
        # represents one assignment of the remaining qubits.
        tensor = self.state.reshape((2,) * self.num_qubits)
        operands = np.moveaxis(tensor, qubits, range(len(qubits)))
        transformed = gate.matrix @ operands.reshape(gate.matrix.shape[0], -1)
        operands[...] = transformed.reshape(operands.shape)

    def measure(self) -> int:
        probabilities = self.probabilities
        result = int(np.random.choice(len(self.state), p=probabilities / probabilities.sum()))

        self.state = np.zeros_like(self.state)
        self.state[result] = 1.0

        return result

    def measure_qubit(self, qubit: int) -> int:
        """Measure one qubit in the computational basis and collapse its branch."""
        qubit = validate_qubit_index(qubit, self.num_qubits)
        stride = 2 ** (self.num_qubits - qubit - 1)
        weights = self.probabilities.reshape(-1, 2, stride).sum(axis=(0, 2))
        result = int(np.random.choice(2, p=weights / weights.sum()))
        collapsed = self.state.copy().reshape(-1, 2, stride)
        collapsed[:, 1 - result, :] = 0
        collapsed[:, result, :] /= np.sqrt(weights[result])
        self.state = collapsed.ravel()
        return result

    def __repr__(self) -> str:
        return (
            f"QuantumState("
            f"\tnum_qubits={self.num_qubits}"
            f"\tstate={self.state}"
            f")"
        )
