from qore import CCX, CNOT, X, QuantumCircuit


def build_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(3)

    # Encode the logical qubit q0 into q1 and q2.
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))

    # Introduce a single bit flip on q1.
    circuit.add_gate(X, qubit=1)

    # Decode into q0 and the two syndrome bits, then correct q0 if needed.
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))
    circuit.add_gate(CCX, qubits=(1, 2, 0))
    return circuit


if __name__ == "__main__":
    shots = 1000
    circuit = build_circuit()

    print("Three-qubit bit-flip code with an error on q1")
    print(circuit)
    print()
    print("Theory (bit order q0 q1 q2): |000> -> |000> -> |010> -> |010> -> |010>")
    print("Stages: initial state, encoding, error, decoding, correction.")
    print("The syndrome q1q2 is 10, so the two CCX controls are not both 1.")
    print("The final state is |010>, giving P(q0 = 0) = 1.")

    probabilities = circuit.run().probabilities
    print(f"Simulation probabilities (000 through 111): {probabilities}")
    print(f"Only q0 ({shots} shots): {circuit.sample(shots=shots, qubits=(0,))}")
