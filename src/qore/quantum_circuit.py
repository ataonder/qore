from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from ._validation import validate_num_qubits, validate_qubit_index
from .gate import Gate
from .gates import CCX, CNOT, CZ, H, SWAP, X
from .noise import NoiseModel
from .quantum_state import QuantumState, _validate_gate_targets


@dataclass(frozen=True, slots=True, eq=False)
class TraceStep:
    """The gate and computational-basis state immediately after it is applied."""

    gate: str
    qubits: tuple[int, ...]
    amplitudes: np.ndarray
    probabilities: np.ndarray
    measurement: tuple[int, int] | None = None
    applied: bool = True


@dataclass(frozen=True, slots=True)
class _Measurement:
    bit: int


@dataclass(frozen=True, slots=True)
class _ConditionalGate:
    gate: Gate
    bit: int
    value: int


_Operation = Gate | _Measurement | _ConditionalGate


class QuantumCircuit:
    """An ordered sequence of gates acting on a fixed number of qubits."""

    def __init__(self, num_qubits: int) -> None:
        self.num_qubits = validate_num_qubits(num_qubits)
        self._operations: list[tuple[_Operation, tuple[int, ...]]] = []

    def add_gate(
        self, gate: Gate, qubit: int = 0, qubits: tuple[int, ...] | None = None
    ) -> None:
        """Append a gate with the same target arguments as QuantumState.apply_gate."""
        if qubits is None:
            qubits = (qubit,)

        qubits = _validate_gate_targets(gate, qubits, self.num_qubits)
        self._operations.append((gate, qubits))

    def add_measurement(self, qubit: int, *, bit: int | None = None) -> None:
        """Measure qubit during execution and store the result in a classical bit."""
        targets = self._qubit_indices((qubit,))
        bit = targets[0] if bit is None else self._classical_bit_index(bit)
        self._operations.append((_Measurement(bit), targets))

    def add_conditional_gate(
        self, gate: Gate, qubit: int = 0, qubits: tuple[int, ...] | None = None,
        *, bit: int, value: int = 1,
    ) -> None:
        """Apply gate when the latest measurement in bit equals value."""
        bit = self._classical_bit_index(bit)
        if not isinstance(value, (int, np.integer)) or value not in (0, 1):
            raise ValueError("The condition must compare the bit with 0 or 1.")
        if not any(isinstance(op, _Measurement) and op.bit == bit for op, _ in self._operations):
            raise ValueError(f"Classical bit {bit} must be measured before it is used.")

        if qubits is None:
            qubits = (qubit,)
        qubits = _validate_gate_targets(gate, qubits, self.num_qubits)
        self._operations.append((_ConditionalGate(gate, bit, int(value)), qubits))

    @staticmethod
    def _classical_bit_index(bit: int) -> int:
        if isinstance(bit, bool) or not isinstance(bit, (int, np.integer)):
            raise TypeError("Classical bit index must be an integer.")
        if bit < 0:
            raise ValueError("Classical bit index must be nonnegative.")
        return int(bit)

    def _validate_noise(self, noise: NoiseModel | None) -> None:
        if noise is None:
            return
        if not isinstance(noise, NoiseModel):
            raise TypeError("noise must be a NoiseModel.")
        if noise.qubits is not None and not self._qubit_indices(noise.qubits):
            raise ValueError("Select at least one qubit for noise.")
        if noise.after_gate is not None:
            operation, _ = self._operations[self._gate_index(noise.after_gate)]
            if isinstance(operation, _Measurement):
                raise ValueError("Gate noise must follow a gate, not a measurement.")

    def run(self, *, noise: NoiseModel | None = None) -> QuantumState:
        """Execute the circuit once from a fresh all-zero state."""
        state, _ = self.run_with_measurements(noise=noise)
        return state

    def run_with_measurements(
        self, *, noise: NoiseModel | None = None
    ) -> tuple[QuantumState, dict[int, int]]:
        """Execute once and return the final state and latest classical bit values."""
        self._validate_noise(noise)
        state = QuantumState(self.num_qubits)
        bits: dict[int, int] = {}
        for position, (operation, qubits) in enumerate(self._operations, start=1):
            self._execute_operation(state, operation, qubits, bits, position, noise)
        return state, bits

    @staticmethod
    def _execute_operation(
        state: QuantumState,
        operation: _Operation,
        qubits: tuple[int, ...],
        bits: dict[int, int],
        position: int,
        noise: NoiseModel | None,
    ) -> bool:
        if isinstance(operation, _Measurement):
            result = state.measure_qubit(qubits[0])
            bits[operation.bit] = noise._report_bit(result) if noise is not None else result
            return True
        if isinstance(operation, _ConditionalGate):
            if bits[operation.bit] != operation.value:
                return False
            operation = operation.gate
        state.apply_gate(operation, qubits=qubits)
        if noise is not None and noise._affects_gate(position):
            noise._apply(state, qubits)
        return True

    def trace(self, *, noise: NoiseModel | None = None) -> Iterator[TraceStep]:
        """Start from the all-zero state and yield a snapshot after each operation."""
        self._validate_noise(noise)
        state = QuantumState(self.num_qubits)
        bits: dict[int, int] = {}
        for position, (operation, qubits) in enumerate(self._operations, start=1):
            applied = self._execute_operation(state, operation, qubits, bits, position, noise)
            measurement = None
            if isinstance(operation, _Measurement):
                name = "MEASURE"
                measurement = (operation.bit, bits[operation.bit])
            else:
                name = operation.gate.name if isinstance(operation, _ConditionalGate) else operation.name
            yield TraceStep(name, qubits, state.state.copy(), state.probabilities, measurement, applied)

    def inject_bit_flip(self, after_gate: int, qubit: int) -> "QuantumCircuit":
        """Return a new circuit with an X after the given one-based gate number."""
        position = self._gate_index(after_gate) + 1
        (target,) = self._qubit_indices((qubit,))

        injected = QuantumCircuit(self.num_qubits)
        injected._operations.extend(self._operations[:position])
        injected.add_gate(X, qubit=target)
        injected._operations.extend(self._operations[position:])
        return injected

    def sweep(
        self, gate_number: int, values: Iterable[float], *, gate_factory: Callable[[float], Gate]
    ) -> Iterator[tuple[float, QuantumState]]:
        """Yield (value, final state) for replacements at a one-based gate number."""
        index = self._gate_index(gate_number)
        if not callable(gate_factory):
            raise TypeError("The gate factory must be callable.")

        swept = QuantumCircuit(self.num_qubits)
        swept._operations = self._operations.copy()
        original, qubits = swept._operations[index]
        if isinstance(original, _Measurement):
            raise ValueError("A measurement has no gate parameter to sweep.")
        for value in values:
            replacement = gate_factory(value)
            _validate_gate_targets(replacement, qubits, self.num_qubits)
            operation = (
                _ConditionalGate(replacement, original.bit, original.value)
                if isinstance(original, _ConditionalGate) else replacement
            )
            swept._operations[index] = (operation, qubits)
            yield value, swept.run()

    def _gate_index(self, gate_number: int) -> int:
        if isinstance(gate_number, bool) or not isinstance(gate_number, (int, np.integer)):
            raise TypeError("Gate number must be an integer.")
        if not 1 <= gate_number <= len(self._operations):
            raise IndexError("Gate number must identify an existing gate, starting at 1.")
        return int(gate_number) - 1

    def inverse(self) -> "QuantumCircuit":
        """Return a circuit with the adjoint gates applied in reverse order."""
        inverted = QuantumCircuit(self.num_qubits)
        for gate, qubits in reversed(self._operations):
            if not isinstance(gate, Gate):
                raise ValueError("A circuit with measurements or conditions has no unitary inverse.")
            adjoint = gate.matrix.conj().T
            inverse_gate = gate
            if not np.array_equal(adjoint, gate.matrix):
                inverse_gate = Gate(f"{gate.name}^dagger", adjoint)
            inverted.add_gate(inverse_gate, qubits=qubits)
        return inverted

    def optimize(self) -> "QuantumCircuit":
        """Return a new circuit with adjacent H, X, and CNOT pairs canceled."""
        optimized = QuantumCircuit(self.num_qubits)
        remaining = optimized._operations
        for gate, qubits in self._operations:
            if remaining and (gate is H or gate is X or gate is CNOT):
                previous_gate, previous_qubits = remaining[-1]
                if previous_gate is gate and previous_qubits == qubits:
                    remaining.pop()
                    continue
            remaining.append((gate, qubits))
        return optimized

    def compose(
        self, other: "QuantumCircuit", *, qubits: Sequence[int] | None = None
    ) -> "QuantumCircuit":
        """Return a new circuit that runs this circuit followed by other.

        Each entry in qubits maps the corresponding wire of other to a wire
        of this circuit. By default, the wire indices stay the same.
        """
        if not isinstance(other, QuantumCircuit):
            raise TypeError("Can only compose with another QuantumCircuit.")
        if other.num_qubits > self.num_qubits:
            raise ValueError("The appended circuit has more qubits than the receiving circuit.")

        if qubits is None:
            qubits = range(other.num_qubits)
        targets = self._qubit_indices(qubits)
        if len(targets) != other.num_qubits:
            raise ValueError("Provide one target qubit for each qubit in the appended circuit.")

        composed = QuantumCircuit(self.num_qubits)
        composed._operations.extend(self._operations)
        for operation, operands in other._operations:
            mapped = tuple(targets[index] for index in operands)
            if isinstance(operation, Gate):
                composed.add_gate(operation, qubits=mapped)
            else:
                composed._operations.append((operation, mapped))
        return composed

    def _qubit_indices(self, qubits: Sequence[int]) -> tuple[int, ...]:
        if not isinstance(qubits, Sequence) or isinstance(qubits, (str, bytes, bytearray)):
            raise TypeError("Qubits must be a sequence of indices.")

        indices = tuple(validate_qubit_index(index, self.num_qubits) for index in qubits)
        if len(set(indices)) != len(indices):
            raise ValueError("Qubit indices must be unique.")
        return indices

    def sample(
        self, shots: int = 1000, *, qubits: Sequence[int] | None = None,
        noise: NoiseModel | None = None,
    ) -> dict[str, int]:
        """Count measurements with bits ordered as in qubits, or measure all qubits."""
        if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 1:
            raise ValueError("Number of shots must be a positive integer.")

        width = self.num_qubits
        if qubits is not None:
            qubits = self._qubit_indices(qubits)
            if not qubits:
                raise ValueError("Select at least one qubit to measure.")
            width = len(qubits)

        # Reuse only the deterministic prefix. Each shot needs its own noise draws.
        self._validate_noise(noise)
        state = QuantumState(self.num_qubits)
        for position, (operation, targets) in enumerate(self._operations, start=1):
            if not isinstance(operation, Gate) or (noise is not None and noise._affects_gate(position)):
                break
            state.apply_gate(operation, qubits=targets)
        else:
            probabilities = self._sample_probabilities(state, qubits, noise)
            counts = np.random.multinomial(shots, probabilities)
            return self._format_counts(counts, width)

        prepared = state.state.copy()
        remaining = self._operations[position - 1:]
        counts = np.zeros(2 ** width, dtype=int)
        for _ in range(shots):
            state.state[:] = prepared
            bits = {}
            for number, (operation, targets) in enumerate(remaining, start=position):
                self._execute_operation(state, operation, targets, bits, number, noise)
            probabilities = self._sample_probabilities(state, qubits, noise)
            result = np.random.choice(len(probabilities), p=probabilities)
            counts[result] += 1
        return self._format_counts(counts, width)

    @staticmethod
    def _format_counts(counts: np.ndarray, width: int) -> dict[str, int]:
        return {
            format(index, f"0{width}b"): int(count)
            for index, count in enumerate(counts)
            if count
        }

    def _sample_probabilities(
        self, state: QuantumState, qubits: tuple[int, ...] | None, noise: NoiseModel | None
    ) -> np.ndarray:
        probabilities = state.probabilities
        if qubits is not None:
            # Each tensor axis represents the corresponding qubit, starting with q0.
            unmeasured = tuple(index for index in range(self.num_qubits) if index not in qubits)
            tensor = probabilities.reshape((2,) * self.num_qubits)
            ordered = tensor.transpose(qubits + unmeasured)
            probabilities = ordered.sum(axis=tuple(range(len(qubits), self.num_qubits))).ravel()
        if noise is not None:
            probabilities = noise._readout_probabilities(probabilities)
        return probabilities / probabilities.sum()

    def draw(self) -> str:
        """Return an ASCII diagram with qubit 0 on top and time running right."""
        has_global_gates = any(not qubits for _, qubits in self._operations)
        label_width = max(len(f"q{self.num_qubits - 1}:"), 7 if has_global_gates else 0)
        wires = [[f"q{index}:".ljust(label_width) + " -"] for index in range(self.num_qubits)]
        gaps = [[" " * (label_width + 2)] for _ in range(self.num_qubits - 1)]
        global_row = ["global:".ljust(label_width) + "  "]

        for gate, qubits in self._operations:
            if isinstance(gate, _Measurement):
                labels = (f"[M->c{gate.bit}]",)
            elif isinstance(gate, _ConditionalGate):
                name = ascii(str(gate.gate.name))[1:-1]
                condition = f"c{gate.bit}={gate.value}"
                if len(qubits) > 1:
                    labels = tuple(f"[{name}:{index}|{condition}]" for index in range(len(qubits)))
                else:
                    labels = (f"[{name}|{condition}]",)
            elif gate is CNOT:
                labels = ("@", "[X]")
            elif gate is CCX:
                labels = ("@", "@", "[X]")
            elif gate is CZ:
                labels = ("@", "[Z]")
            elif gate is SWAP:
                labels = ("x", "x")
            elif len(qubits) > 1:
                name = ascii(str(gate.name))[1:-1]
                labels = tuple(f"[{name}:{index}]" for index in range(len(qubits)))
            else:
                name = ascii(str(gate.name))[1:-1]
                labels = (f"[{name}]",)

            width = max(map(len, labels)) // 2 * 2 + 3
            targets = dict(zip(qubits, labels))
            first = min(qubits, default=-1)
            last = max(qubits, default=-1)
            for index, wire in enumerate(wires):
                crossing = "|" if first < index < last else ""
                wire.append(targets.get(index, crossing).center(width, "-"))
            for index, gap in enumerate(gaps):
                gap.append("|".center(width) if first <= index < last else " " * width)
            global_row.append(labels[0].center(width) if not qubits else " " * width)

        rows = ["".join(global_row).rstrip()] if has_global_gates else []
        for wire, gap in zip(wires, [*gaps, []], strict=True):
            rows.append("".join(wire))
            if gap:
                rows.append("".join(gap).rstrip())
        return "\n".join(rows)

    def __str__(self) -> str:
        return self.draw()
