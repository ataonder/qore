from collections.abc import Sequence
from math import sqrt
from numbers import Real

import numpy as np

from .gates import X, Y, Z
from .quantum_state import QuantumState


def _probability(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Probability must be a real number.")
    if not 0 <= value <= 1:
        raise ValueError("Probability must be between 0 and 1.")
    return float(value)


class NoiseModel:
    """Independent noise on each gate operand, applied in registration order.

    Set after_gate to restrict gate noise to one operation (numbered from 1).
    Explicit qubits replace the gate operands, e.g. for a round of storage noise.
    Readout errors apply independently to all measured bits.
    """

    def __init__(
        self, *, after_gate: int | None = None, qubits: Sequence[int] | None = None
    ) -> None:
        if after_gate is not None:
            if isinstance(after_gate, bool) or not isinstance(after_gate, (int, np.integer)):
                raise TypeError("Gate number must be an integer.")
            if after_gate < 1:
                raise ValueError("Gate numbers start at 1.")
        self.after_gate = after_gate
        if qubits is not None and (
            not isinstance(qubits, Sequence) or isinstance(qubits, (str, bytes, bytearray))
        ):
            raise TypeError("Noise qubits must be a sequence of indices.")
        self.qubits = None if qubits is None else tuple(qubits)
        self._channels: list[tuple[str, float]] = []
        self._readout = 0.0

    def bit_flip(self, probability: float) -> None:
        """Apply X with the given probability."""
        self._add("X", probability)

    def phase_flip(self, probability: float) -> None:
        """Apply Z with the given probability."""
        self._add("Z", probability)

    def depolarizing(self, probability: float) -> None:
        """Apply X, Y or Z with probability p/3 each."""
        self._add("depolarizing", probability)

    def amplitude_damping(self, probability: float) -> None:
        """Relax |1> to |0> with probability p for an excited input."""
        self._add("damping", probability)

    def phase_damping(self, probability: float) -> None:
        """Reduce off-diagonal density matrix elements by a factor sqrt(1-p)."""
        # A random Z with probability r multiplies coherence by 1 - 2r.
        self.phase_flip((1 - sqrt(1 - _probability(probability))) / 2)

    def readout_error(self, probability: float) -> None:
        """Set the probability of reporting the opposite measurement bit."""
        self._readout = _probability(probability)

    def _add(self, channel: str, probability: float) -> None:
        p = _probability(probability)
        if p:
            self._channels.append((channel, p))

    def _affects_gate(self, position: int) -> bool:
        return bool(self._channels) and self.after_gate in (None, position)

    def _apply(self, state: QuantumState, operands: tuple[int, ...]) -> None:
        targets = self.qubits if self.qubits is not None else operands
        for channel, probability in self._channels:
            for qubit in targets:
                if channel == "damping":
                    _damp(state, int(qubit), probability)
                elif np.random.random() < probability:
                    if channel == "depolarizing":
                        gate = (X, Y, Z)[np.random.randint(3)]
                    else:
                        gate = X if channel == "X" else Z
                    state.apply_gate(gate, qubit=qubit)

    def _report_bit(self, bit: int) -> int:
        if self._readout and np.random.random() < self._readout:
            return 1 - bit
        return bit

    def _readout_probabilities(self, probabilities: np.ndarray) -> np.ndarray:
        # Mix each pair of output probabilities that differs only in one bit.
        p = self._readout
        if p:
            transition = np.array([[1 - p, p], [p, 1 - p]])
            for bit in range(len(probabilities).bit_length() - 1):
                pairs = probabilities.reshape(-1, 2, 2 ** bit)
                pairs[:] = transition @ pairs
        return probabilities


def _damp(state: QuantumState, qubit: int, probability: float) -> None:
    """Sample one amplitude-damping Kraus operator and normalize its branch."""
    stride = 2 ** (state.num_qubits - qubit - 1)
    blocks = state.state.reshape(-1, 2, stride)
    excited = blocks[:, 1, :]
    weights = np.sum(np.abs(blocks) ** 2, axis=(0, 2))
    jump_probability = probability * weights[1] / weights.sum()
    if np.random.random() < jump_probability:
        blocks[:, 0, :] = excited
        excited[:] = 0
    else:
        excited *= sqrt(1 - probability)
    state.state /= sqrt(np.sum(np.abs(state.state) ** 2))
