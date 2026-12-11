from qore import CCX, CNOT, QuantumCircuit


def build_circuit(error_qubit: int = 1) -> QuantumCircuit:
    circuit = QuantumCircuit(3)

    # Encode the logical qubit q0 into q1 and q2.
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))

    # Decode into q0 and the two syndrome bits, then correct q0 if needed.
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))
    circuit.add_gate(CCX, qubits=(1, 2, 0))
    return circuit.inject_bit_flip(after_gate=2, qubit=error_qubit)


if __name__ == "__main__":
    shots = 1000
    cases = [
        (qubit, syndrome, build_circuit(qubit))
        for qubit, syndrome in enumerate(("11", "10", "01"))
    ]

    print("Three-qubit bit-flip code")
    for qubit, _, circuit in cases:
        print(f"\nX on q{qubit} after encoding")
        print(circuit)
    print()
    print("The logical input is |0>. After decoding, q1 and q2 hold the error syndrome.")
    print("An error on q0 gives syndrome 11, so CCX flips q0 back to 0.")
    print("An error on q1 or q2 gives syndrome 10 or 01. CCX leaves q0 at 0.")
    print("The simulated basis states below are in q0 q1 q2 order.")

    print(f"\n{'Error':<7} {'Syndrome':<10} {'Theory':<8} {'Simulation':<12}"
          f" q0 counts ({shots} shots)")
    for qubit, syndrome, circuit in cases:
        error = f"X(q{qubit})"
        expected = f"0{syndrome}"
        simulated = format(circuit.run().probabilities.argmax(), "03b")
        counts = circuit.sample(shots=shots, qubits=(0,))
        print(f"{error:<7} {syndrome:<10} {expected:<8} {simulated:<12} {counts}")
