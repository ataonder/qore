from qore import CNOT, H, QuantumCircuit


if __name__ == "__main__":
    circuit = QuantumCircuit(2)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))

    print(f"Bell counts (1000 shots): {circuit.sample(shots=1000)}")
