from qore import CNOT, H, X, QuantumCircuit, QuantumState


def with_quantum_state(balanced: bool = True) -> QuantumState:
    state = QuantumState(2)
    state.set_state([0, 1, 0, 0])  # Prepare |01>.

    state.apply_gate(H, qubit=0)
    state.apply_gate(H, qubit=1)
    # The oracle for f(x) = 0 is the identity. For f(x) = x, apply CNOT.
    if balanced:
        state.apply_gate(CNOT, qubits=(0, 1))
    state.apply_gate(H, qubit=0)

    return state


def build_circuit(balanced: bool = True) -> QuantumCircuit:
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=1)  # Prepare |01> from |00>.

    circuit.add_gate(H, qubit=0)
    circuit.add_gate(H, qubit=1)
    if balanced:
        circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(H, qubit=0)

    return circuit


def print_result(state: QuantumState) -> None:
    result = state.measure()
    input_result = result >> 1  # Only the leftmost (input) bit classifies f.

    print(f"Measurement: {result:02b} (input bit: {input_result})")
    if input_result == 0:
        print("Function is constant.")
    else:
        print("Function is balanced.")


if __name__ == "__main__":
    shots = 1000
    for balanced, function in ((False, "f(x) = 0"), (True, "f(x) = x")):
        circuit = build_circuit(balanced=balanced)
        print(f"Deutsch–Jozsa circuit for {function}")
        print(circuit)
        print()

        if balanced:
            print("CNOT changes the input from |+> to |->; the final H maps it to |1>.")
            theory = [0, 0, 0.5, 0.5]
        else:
            print("The identity oracle leaves the input in |+>; the final H maps it to |0>.")
            theory = [0.5, 0.5, 0, 0]
        print(f"Theory (00, 01, 10, 11): {theory}")

        direct_state = with_quantum_state(balanced=balanced)
        circuit_state = circuit.run()
        print(f"QuantumState probabilities:   {direct_state.probabilities}")
        print(f"QuantumCircuit probabilities: {circuit_state.probabilities}")
        print("QuantumState")
        print_result(direct_state)
        print("QuantumCircuit")
        print_result(circuit_state)
        print(f"Counts ({shots} shots): {circuit.sample(shots=shots)}")
        print()
