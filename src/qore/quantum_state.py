import numpy as np

from .qubit import Qubit
from .gate import Gate
from .gates import X, Y, Z


_PAULI_GATES = {"X": X, "Y": Y, "Z": Z}


def _validate_num_qubits(num_qubits: int) -> None:
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("Number of qubits must be a positive integer.")


def _validate_gate_targets(
    gate: Gate, qubits: tuple[int, ...], num_qubits: int
) -> None:
    if not isinstance(gate, Gate):
        raise TypeError("Gate must be a Gate instance.")

    if not isinstance(qubits, tuple):
        raise TypeError("Qubits must be provided at tuple.")

    if len(qubits) != gate.num_qubits:
        raise ValueError(
            f"Gate acts on {gate.num_qubits} qubits, "
            f"but {len(qubits)} qubits were provided."
        )

    for index in qubits:
        if not isinstance(index, int):
            raise TypeError("Qubit indices must be integer.")

        if index < 0 or index >= num_qubits:
            raise IndexError(f"Qubit index must be between 0 and {num_qubits - 1}.")

    if len(set(qubits)) != len(qubits):
        raise ValueError("Qubit indices must be unique.")


class QuantumState:
    def __init__(self, num_qubits: int, state=None) -> None:
        _validate_num_qubits(num_qubits)

        self.num_qubits = num_qubits
        dimension = 2 ** num_qubits

        if state is None:
            state = np.zeros(
                dimension,
                dtype=np.complex128
            )
            state[0] = 1.0

        self.state = self._validate_state(state)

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

    def _validate_state(self, state):
        state = np.asarray(state, dtype=np.complex128)

        dimension = 2 ** self.num_qubits

        if state.ndim != 1:
            raise ValueError(
                "Quantum state must be a 1-dimensional vector."
            )

        if state.shape[0] != dimension:
            raise ValueError(
                f"Quantum state must contain exactly "
                f"{dimension} amplitudes."
            )

        norm = np.sum(np.abs(state) ** 2)

        if not np.isclose(norm, 1.0):
            raise ValueError(
                "Quantum state must be normalized."
            )

        return state

    def set_state(self, state) -> None:
        self.state = self._validate_state(state)

    @property
    def probabilities(self) -> np.ndarray:
        return np.abs(self.state) ** 2

    def expectation(self, pauli: str) -> float:
        """Return the expectation of a Pauli string in q0-to-qN order."""
        if not isinstance(pauli, str):
            raise TypeError("The Pauli observable must be a string.")
        if len(pauli) != self.num_qubits or any(symbol not in "IXYZ" for symbol in pauli):
            raise ValueError("Provide one I, X, Y, or Z per qubit.")

        transformed = QuantumState(self.num_qubits, self.state.copy())
        for qubit, symbol in enumerate(pauli):
            if symbol != "I":
                transformed.apply_gate(_PAULI_GATES[symbol], qubit=qubit)
        return float(np.vdot(self.state, transformed.state).real)

    def apply_gate(self, gate: Gate, qubit: int = 0, qubits: tuple[int, ...] | None = None) -> None:
        if qubits is None:
            qubits = (qubit,)

        _validate_gate_targets(gate, qubits, self.num_qubits)

        if gate.num_qubits == 1:
            stride = 2 ** (self.num_qubits - qubits[0] - 1)
            step = stride * 2

            for start in range(0, len(self.state), step):
                for offset in range(stride):
                    i = start + offset
                    j = i + stride

                    pair = self.state[[i, j]]
                    self.state[[i, j]] = gate.matrix @ pair

            return

        self._apply_multi_qubit_gate(gate, qubits)

    def _apply_multi_qubit_gate(self, gate: Gate, qubits: tuple[int, ...]) -> None:
        num_gate_qubits = gate.num_qubits
        dimension = 2 ** num_gate_qubits

        positions = [
            self.num_qubits - 1 - qubit
            for qubit in qubits
        ]

        selected_mask = 0

        for position in positions:
            selected_mask |= 1 << position

        for base_index in range(len(self.state)):
            # Process each combination only once.
            if base_index & selected_mask:
                continue

            indices = []

            for gate_index in range(dimension):
                state_index = base_index

                for gate_qubit, position in enumerate(positions):
                    bit = (
                        gate_index
                        >> (num_gate_qubits - gate_qubit - 1)
                    ) & 1

                    state_index |= bit << position

                indices.append(state_index)

            vector = self.state[indices]
            self.state[indices] = gate.matrix @ vector

    def measure(self) -> int:
        result = int(
            np.random.choice(
                len(self.state),
                p=self.probabilities
            )
        )

        self.state = np.zeros_like(self.state)
        self.state[result] = 1.0

        return result

    def measure_qubit(self, qubit: int) -> int:
        """Measure one qubit in the computational basis and collapse its branch."""
        if isinstance(qubit, bool) or not isinstance(qubit, (int, np.integer)):
            raise TypeError("Qubit index must be an integer.")
        if not 0 <= qubit < self.num_qubits:
            raise IndexError(f"Qubit index must be between 0 and {self.num_qubits - 1}.")

        stride = 2 ** (self.num_qubits - int(qubit) - 1)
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
