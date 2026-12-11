from qore import CNOT, H, Z, QuantumCircuit


if __name__ == "__main__":
    shots = 1000
    circuit = QuantumCircuit(3)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))

    print("Three-qubit GHZ circuit")
    print(circuit)
    print()
    print("H creates (|000> + |100>) / sqrt(2).")
    print("The two CNOT gates take |100> to |111>, giving (|000> + |111>) / sqrt(2).")
    print("Measuring all three qubits gives 000 or 111 with probability 1/2 each.")
    print("Measuring q0 alone gives 0 or 1 with probability 1/2 each.")

    single_counts = circuit.sample(shots=shots, qubits=(0,))
    joint_counts = circuit.sample(shots=shots)

    print(f"\nIndependent measurements ({shots} shots per column)")
    print(f"{'Theory':>8} {'Only q0':>10} {'Count':>8} {'q0 q1 q2':>10} {'Count':>8}")
    for bit in ("0", "1"):
        bits = bit * 3
        print(f"{'50%':>8} {bit:>10} {single_counts.get(bit, 0):>8} "
              f"{bits:>10} {joint_counts.get(bits, 0):>8}")

    phase_flip = QuantumCircuit(3)
    phase_flip.add_gate(Z, qubit=0)
    plus = circuit.run()
    minus = circuit.compose(phase_flip).run()
    print("\nA Z on q0 gives (|000> - |111>) / sqrt(2) with the same Z-basis probabilities.")
    print(f"GHZ+ <XXX> = {plus.expectation('XXX'):+.1f}")
    print(f"GHZ- <XXX> = {minus.expectation('XXX'):+.1f}")
