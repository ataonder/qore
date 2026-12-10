from qore import CZ, H, X, QuantumCircuit


if __name__ == "__main__":
    shots = 1000
    circuit = QuantumCircuit(2)

    # Prepare an equal superposition of all four candidates.
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(H, qubit=1)
    initial = circuit.run()

    # The oracle flips the sign of the marked state's amplitude.
    circuit.add_gate(CZ, qubits=(0, 1))
    marked = circuit.run()

    # Diffusion: H on both, X on both, CZ, X on both, H on both.
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(H, qubit=1)
    circuit.add_gate(X, qubit=0)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(CZ, qubits=(0, 1))
    circuit.add_gate(X, qubit=0)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(H, qubit=1)

    print("Two-qubit Grover search for 11")
    print(circuit)
    print()
    print("The first H gates give every state amplitude 1/2, so P(11) = 25%.")
    print("The first CZ marks 11: its amplitude becomes -1/2 and P(11) stays at 25%.")
    print("The mean amplitude is now (1/2 + 1/2 + 1/2 - 1/2) / 4 = 1/4.")
    print("Reflection about this mean gives 2*(1/4) - (-1/2) = 1 for 11")
    print("and 2*(1/4) - 1/2 = 0 for the other states, so P(11) = 100%.")
    print("The rendered diffuser differs from this reflection by an overall sign.")

    final = circuit.run()
    print(f"\n{'Stage':<20} {'Theory P(11)':>14} {'Simulated P(11)':>17}")
    for stage, theory, state in (
        ("Superposition", 0.25, initial),
        ("After oracle", 0.25, marked),
        ("After diffusion", 1.0, final),
    ):
        print(f"{stage:<20} {theory:>14.0%} {state.probabilities[0b11]:>17.0%}")

    print(f"\nMeasurement counts ({shots} shots): {circuit.sample(shots=shots)}")
