from qore import CNOT, H, QuantumCircuit


if __name__ == "__main__":
    shots = 1000
    circuit = QuantumCircuit(2)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))

    print("Bell circuit")
    print(circuit)
    print()
    print("H creates (|00> + |10>) / sqrt(2); CNOT turns |10> into |11>.")
    print("Theory (00, 01, 10, 11): [0.5, 0, 0, 0.5]")
    print("Measuring q0 alone gives P(0) = 0.5 and P(1) = 0.5.")
    print(f"Simulation probabilities: {circuit.run().probabilities}")
    print(f"Both qubits ({shots} shots): {circuit.sample(shots=shots)}")
    print(f"Only q0 ({shots} shots):      {circuit.sample(shots=shots, qubits=(0,))}")
