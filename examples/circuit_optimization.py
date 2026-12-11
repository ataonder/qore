from qore import CNOT, H, X, QuantumCircuit


if __name__ == "__main__":
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 1))

    # These gates stay and prepare a Bell state.
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))

    optimized = circuit.optimize()
    before = circuit.draw().splitlines()
    after = optimized.draw().splitlines()
    width = max(map(len, before)) + 4
    print(f"{'Before optimization':<{width}}After optimization")
    for original, simplified in zip(before, after, strict=True):
        print(f"{original:<{width}}{simplified}")

    print("\nCanceling H-H brings the two X gates together, so they cancel too.")
    print("The repeated CNOTs have matching controls and targets and cancel.")
    print("Probabilities (00, 01, 10, 11)")
    print(f"Before: {circuit.run().probabilities}")
    print(f"After:  {optimized.run().probabilities}")
