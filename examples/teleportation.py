from collections import Counter
from math import pi

import numpy as np

from qore import CNOT, H, RY, S, X, Z, QuantumCircuit


def build_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(3)
    # Prepare sqrt(3)/2 |0> + i/2 |1> on q0.
    circuit.add_gate(RY(pi / 3), qubit=0)
    circuit.add_gate(S, qubit=0)

    # Share a Bell pair between the sender (q1) and receiver (q2).
    circuit.add_gate(H, qubit=1)
    circuit.add_gate(CNOT, qubits=(1, 2))

    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(H, qubit=0)
    circuit.add_measurement(0, bit=0)
    circuit.add_measurement(1, bit=1)

    circuit.add_conditional_gate(X, qubit=2, bit=1)
    circuit.add_conditional_gate(Z, qubit=2, bit=0)
    return circuit


if __name__ == "__main__":
    circuit = build_circuit()
    print("Quantum teleportation from q0 to q2")
    print(circuit)
    print("\nInput on q0: sqrt(3)/2 |0> + i/2 |1>.")
    print("Alice's two measurements have four equiprobable outcomes.")
    print("Bob applies X when c1 = 1 and Z when c0 = 1 to recover the input on q2.")
    print("The ideal fidelity with the input state is 1 in every branch.")

    shots = 128
    expected = np.array([np.sqrt(3) / 2, 0.5j])
    outcomes: Counter[str] = Counter()
    minimum_fidelity: dict[str, float] = {}
    for _ in range(shots):
        state, bits = circuit.run_with_measurements()
        outcome = f"{bits[0]}{bits[1]}"
        # q0 and q1 have collapsed. The two amplitudes in this row describe q2.
        receiver = state.state.reshape(4, 2)[int(outcome, 2)]
        fidelity = float(abs(np.vdot(expected, receiver)) ** 2)
        outcomes[outcome] += 1
        minimum_fidelity[outcome] = min(minimum_fidelity.get(outcome, fidelity), fidelity)

    print(f"\n{'c0 c1':<8} {'Count':>6} {'Minimum fidelity':>18}")
    for outcome in sorted(outcomes):
        print(f"{outcome:<8} {outcomes[outcome]:>6} {minimum_fidelity[outcome]:>18.6f}")
