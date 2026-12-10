from itertools import product

from qore import CCX, CNOT, X, QuantumCircuit


def build_circuit(a: int, b: int, carry_in: int = 0) -> QuantumCircuit:
    """Build the adder with sum on q3 and carry-out on q5."""
    circuit = QuantumCircuit(6)
    for qubit, bit in ((0, a), (1, carry_in), (2, b)):
        if not isinstance(bit, int) or bit not in (0, 1):
            raise ValueError("Adder inputs must be bits (0 or 1).")
        if bit:
            circuit.add_gate(X, qubit=qubit)

    # First half adder: store a AND b on q4 and a XOR b on q2.
    circuit.add_gate(CCX, qubits=(0, 2, 4))
    circuit.add_gate(CNOT, qubits=(0, 2))
    circuit.add_gate(CNOT, qubits=(2, 3))

    # Second half adder: add carry-in to the partial sum on q3.
    circuit.add_gate(CCX, qubits=(1, 3, 5))
    circuit.add_gate(CNOT, qubits=(1, 3))

    # The two carry terms cannot both be 1, so XOR combines them as OR.
    circuit.add_gate(CNOT, qubits=(4, 5))
    return circuit


def print_result(a: int, b: int, carry_in: int = 0) -> None:
    shots = 1000
    circuit = build_circuit(a, b, carry_in)
    print(f"a={a}, b={b}, carry-in={carry_in}")
    print(circuit)

    partial_sum = a ^ b
    sum_bit = partial_sum ^ carry_in
    carry_out = (a & b) | (carry_in & partial_sum)
    expected = f"{carry_out}{sum_bit}"
    counts = circuit.sample(shots=shots, qubits=(5, 3))
    print(f"Theory (carry-out, sum): {expected}")
    print(f"Simulation ({shots} shots, q5 q3): {counts}")
    print()


if __name__ == "__main__":
    print("Half-adder truth table (carry-in = 0)")
    for a, b in product((0, 1), repeat=2):
        print_result(a, b)

    print("Full-adder example with carry-in = 1")
    print_result(1, 1, carry_in=1)
