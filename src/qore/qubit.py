import numpy as np

from ._validation import validated_amplitudes
from .gate import Gate
from .gates import H

class Qubit:
    def __init__(self, state: None | list | np.ndarray =None):
        if state is None:
            state = [1, 0]

        self.state = validated_amplitudes(state, 2)

    @property
    def probabilities(self) -> np.ndarray:
        return np.abs(self.state) ** 2

    def apply_gate(self, gate: Gate) -> None:
        if gate.num_qubits != 1:
            raise ValueError("A single Qubit can only apply singe-qubit gates.")

        self.state = gate.matrix @ self.state

    def set_state(self, state) -> None:
        self.state = validated_amplitudes(state, 2)

    def measure(self) -> int:
        probabilities = self.probabilities
        result = int(np.random.choice(2, p=probabilities / probabilities.sum()))

        self.state = np.array(
            [1, 0] if result == 0 else [0, 1],
            dtype=np.complex128
        )

        return result

    @classmethod
    def superposition(cls) -> "Qubit":
        qubit = cls()
        qubit.apply_gate(H)
        return qubit

    @classmethod
    def zero(cls) -> "Qubit":
        return cls([1, 0])

    @classmethod
    def one(cls) -> "Qubit":
        return cls([0, 1])

    def __repr__(self) -> str:
        return f"Qubit(state={self.state})"
