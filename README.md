# Qore

A lightweight quantum computing library built from scratch with Python

> **Early development:** The API is unstable and subject to change.

## Features

Currently, Qore provides:
- Single-qubit and multi-qubit state representation with `Qubit` and `QuantumState`
- Quantum gate abstraction
- Basic and parametric single-qubit gates
- Multi-qubit gate application, including `CNOT`, `CZ`, `SWAP`, and `CCX` (Toffoli)
- Computational-basis measurement with state collapse
- Full and reduced density matrices, purity and von Neumann entropy
- Sequential gate execution and repeated measurement with `QuantumCircuit`
- Gate noise, damping and readout errors with `NoiseModel`
- NumPy-based state manipulation

## Installation

For installing the **Qore**:
```bash
pip install -e .
```

## Quick Start

```python
from qore import Qubit
from qore import H, X

qubit = Qubit()

qubit.apply_gate(H)
print(qubit.state)

qubit.apply_gate(X)
print(qubit.state)
```

### Multi-qubit operations and measurement

Create a two-qubit state in `|00⟩`, then apply `H` and `CNOT` to prepare an entangled Bell state.

```python
from qore import CNOT, H, QuantumState

state = QuantumState(2)
state.apply_gate(H, qubit=0)
state.apply_gate(CNOT, qubits=(0, 1))

print(state.probabilities)  # [0.5 0.  0.  0.5]
result = state.measure()
print(format(result, "02b"))  # 00 or 11
```

Qubit indices start at zero, with qubit `0` corresponding to the leftmost bit. In the `CNOT` call, `(0, 1)` selects qubit `0` as the control and qubit `1` as the target. `QuantumState.measure()` measures all qubits, returns the sampled basis state's integer index, and collapses the state to that outcome. `Qubit.measure()` measures a single qubit and returns `0` or `1`.

`state.expectation("ZI")` gives the exact expectation value of `Z` on `q0` for a two-qubit state. Provide one of `I`, `X`, `Y`, or `Z` per qubit in index order. Run `python -m examples.ghz` to see how `XXX` distinguishes the two GHZ phases.

### Density matrices and entanglement

A Bell pair is pure as a whole, but either qubit viewed alone is maximally mixed. You can inspect both without measuring or changing the state.

```python
from qore import CNOT, H, QuantumState

state = QuantumState(2)
state.apply_gate(H, qubit=0)
state.apply_gate(CNOT, qubits=(0, 1))

print(state.density_matrix())                     # 4 × 4 matrix for the pair
print(state.reduced_density_matrix(qubits=(0,)))  # 2 × 2 identity divided by 2
print(state.purity(), state.entropy())            # 1.0, 0.0 bits
print(state.purity((0,)), state.entropy((0,)))    # 0.5, 1.0 bit
```

`reduced_density_matrix(qubits)` traces out all other qubits and keeps the selected qubits in the order given. Pass at least one distinct, zero-based index. The full density matrix has `4**n` entries for `n` qubits. Subsystem analysis works directly from the state vector and avoids allocating that full matrix.

`purity()` computes Tr(ρ²) and `entropy()` computes the von Neumann entropy in bits. Both default to the full state. A `QuantumState` represents a single pure state, so these defaults give 1 and 0 even for a single noisy run. They describe that run only, without averaging over noise realizations.

### Quantum circuits

Add gates in execution order. Each call to `run()` starts from `|00⟩` for this two-qubit circuit and returns a fresh `QuantumState` that you can inspect or measure.

```python
from qore import CNOT, H, QuantumCircuit

circuit = QuantumCircuit(2)
circuit.add_gate(H, qubit=0)
circuit.add_gate(CNOT, qubits=(0, 1))

print(circuit)  # ASCII gate diagram
state = circuit.run()
print(format(state.measure(), "02b"))  # 00 or 11
print(circuit.sample(shots=1000))      # e.g. {'00': 498, '11': 502}
print(circuit.sample(shots=1000, qubits=(0,)))  # e.g. {'0': 503, '1': 497}
```

Use `circuit.draw()` to get the diagram as a string. Gates are drawn left to right, with qubit `0` on top. `@` marks a control of `CNOT`, `CZ`, or `CCX`, and `x` marks either end of a `SWAP`. For `CCX`, pass the two controls first and the target last, for example `qubits=(1, 2, 0)`. Other multi-qubit gates use numbered labels such as `[G:0]` to show their operand order.

For a circuit made of ideal gates, `sample()` simulates the circuit once and draws independent measurements from the final probabilities. For mid-circuit measurements or gate noise, it reuses the state up to the first stochastic operation, then runs the remaining operations independently for each shot. By default `sample()` measures every qubit and returns counts for observed bitstrings with qubit `0` on the left. `shots` defaults to `1000` and must be a positive integer.

Pass `qubits` to measure a subset. Select at least one qubit and provide distinct, zero-based indices. The bits follow the order you pass, so `qubits=(2, 0)` puts `q2` on the left and `q0` on the right. The probabilities of unselected qubits are summed out.

`circuit.inverse()` returns a new circuit that applies the adjoint of each gate in reverse order. For example, the inverse of an `RX(theta)` operation applies the same rotation as `RX(-theta)`.

`circuit.compose(other)` returns a new circuit that runs `circuit` first and then `other`. By default the wire indices stay the same. For a two-qubit subcircuit, `circuit.compose(other, qubits=(2, 0))` maps its first wire to `q2` and its second wire to `q0`. Composing a circuit with its inverse, as in `circuit.compose(circuit.inverse())`, returns the initial state when run.

`circuit.optimize()` returns a new circuit with adjacent pairs of `H`, `X`, or `CNOT` removed when their qubits match, including the control and target order for `CNOT`. Canceling a pair can expose another pair. Run `python -m examples.circuit_optimization` to compare the ASCII diagrams and measurement probabilities.

### Mid-circuit measurements

`add_measurement(qubit, bit=...)` collapses the selected qubit and writes the outcome to a classical bit during execution. The bit index defaults to the qubit index. `add_conditional_gate()` applies a gate when the latest value of a previously written bit matches `value`, which defaults to `1`.

```python
from qore import H, X, QuantumCircuit

dynamic = QuantumCircuit(2)
dynamic.add_gate(H, qubit=0)
dynamic.add_measurement(0, bit=0)
dynamic.add_conditional_gate(X, qubit=1, bit=0)
state, bits = dynamic.run_with_measurements()
print(bits)  # {0: 0} or {0: 1}
```

`run()` returns the final quantum state from one execution. `run_with_measurements()` also returns the latest values of the classical bits. Composed circuits share classical bit indices, and `compose(qubits=...)` remaps the quantum wires. Run `python -m examples.teleportation` to see the corrections and verify the recovered state by fidelity.

### Noise simulation

Pass a `NoiseModel` to `sample()` to draw independent noisy shots. In this example, each qubit can flip after the CNOT, so the Bell pair can also produce `01` and `10`.

```python
from qore import CNOT, H, NoiseModel, QuantumCircuit

bell = QuantumCircuit(2)
bell.add_gate(H)
bell.add_gate(CNOT, qubits=(0, 1))

noise = NoiseModel()
noise.bit_flip(probability=0.1)
print(bell.sample(shots=4000, noise=noise))
```

Gate channels run in registration order, independently on each operand of every executed gate. Measurements and skipped gates do not trigger gate noise. Each probability is between 0 and 1 inclusive.

| Method | Effect |
| --- | --- |
| `bit_flip(p)` | Apply X with probability p. |
| `phase_flip(p)` | Apply Z with probability p. |
| `depolarizing(p)` | Apply X, Y or Z with probability p/3 each, or the identity with probability 1−p. |
| `amplitude_damping(p)` | Relax an excited qubit to its ground state with probability p. |
| `phase_damping(p)` | Multiply ensemble coherence by √(1−p) while preserving populations. |
| `readout_error(p)` | Set the probability of flipping each reported bit, including classical bits used by conditional gates. |

`NoiseModel(after_gate=2, qubits=(0, 1, 2))` restricts gate noise to the second operation and explicitly targets all three wires, including idle ones. Operation numbers start at 1. Readout errors apply to all measurements independently of this gate selection.

`run(noise=noise)`, `run_with_measurements(noise=noise)` and `trace(noise=noise)` each simulate one random trajectory. Trace snapshots include the effects of noise. Readout errors affect reported bits while the quantum state collapses to the physical outcome.

Run `python -m examples.bit_flip_code --noise` to compare the three-qubit code with the theoretical logical error rate for one round of independent bit flips after encoding.

### Circuit inspection

`circuit.trace()` yields a `TraceStep` after each operation, starting from the all-zero state. Each step contains its name (`gate`), the target indices (`qubits`), and independent snapshots of the computational-basis `amplitudes` and `probabilities`. For a measurement, `measurement` is `(bit, outcome)`. A skipped conditional gate has `applied=False`.

```python
for step in circuit.trace():
    print(step.gate, step.qubits, step.amplitudes)
```

Run `python -m examples.grover_search --trace` to see the amplitude changes after each gate, including the oracle's sign flip on `11`.

`circuit.inject_bit_flip(after_gate=2, qubit=0)` returns a new circuit with an `X` on `q0` immediately after the second operation. Position numbers start at 1 and include measurements and conditional gates.

`circuit.sweep(2, angles, gate_factory=RZ)` replaces the second gate with `RZ(angle)` for each angle and yields `(angle, final_state)` in input order. The replacements use the original gate's qubits and leave the source circuit unchanged. Run `python -m examples.phase_interference --sweep` to compare the result with `sin²(theta/2)`.

Run `python -m examples.bell` to sample a Bell state or `python -m examples.deutsch_jozsa` to compare the counts for constant and balanced functions.

Two examples compare probabilities derived from gate operations with simulator probabilities and sample counts:

- `python -m examples.phase_interference` shows how a phase rotation changes measurement probabilities after a Hadamard gate.
- `python -m examples.three_qubit_correlation` shows how a CNOT correlates two qubits while a third qubit remains independent.

Run `python -m examples.bit_flip_code` to compare the syndromes and logical measurement counts for an injected `X` error on each of the three qubits.
Add `--sweep` to try each error after every gate and see the exact logical error probability for input `|0⟩`.

## Roadmap

- [X] Qubit
- [X] Gate abstraction
- [X] Basic quantum gates
- [X] Parametric gates
- [X] Multi-qubit operations
- [X] Measurement
- [X] Quantum circuits
- [X] Basic circuit optimization (adjacent gate cancellation)
- [ ] Performance backends (NumPy, C/C++, Rust)
- [ ] GPU acceleration

## Development
Qore is currently developed in Python using NumPy. The architecture is intended to support future high-performance C/C++ and Rust backends.  

Run tests with:
```bash
pytest
```

## Contributing
Contributions are welcome.

Before opening a pull request:
1. Create a feature branch.
2. Keep changes focused and minimal.
3. Add or update tests when applicable.
4. Make sure all tests pass with `pytest`.
5. Use clear and descriptive commit messages.

For larger changes, please open an issue first to discuss the proposed approach.

See [CONTRIBUTING.md](CONTRIBUTING.md) for more details.

## License
Qore is licensed under the *MIT License*. See [LICENSE](LICENSE) for more details.
