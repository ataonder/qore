from .gate import Gate
from .quantum_state import QuantumState, _validate_gate_targets, _validate_num_qubits


class QuantumCircuit:
    """An ordered sequence of gates acting on a fixed number of qubits."""

    def __init__(self, num_qubits: int) -> None:
        _validate_num_qubits(num_qubits)
        self.num_qubits = num_qubits
        self._operations: list[tuple[Gate, tuple[int, ...]]] = []

    def add_gate(
        self, gate: Gate, qubit: int = 0, qubits: tuple[int, ...] | None = None
    ) -> None:
        """Append a gate with the same target arguments as QuantumState.apply_gate."""
        if qubits is None:
            qubits = (qubit,)

        _validate_gate_targets(gate, qubits, self.num_qubits)
        self._operations.append((gate, qubits))

    def run(self) -> QuantumState:
        """Apply all gates in order to a fresh all-zero state."""
        state = QuantumState(self.num_qubits)
        for gate, qubits in self._operations:
            state.apply_gate(gate, qubits=qubits)
        return state
