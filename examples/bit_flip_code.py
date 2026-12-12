from argparse import ArgumentParser

from qore import CCX, CNOT, NoiseModel, QuantumCircuit


def build_circuit(error_qubit: int | None = 1) -> QuantumCircuit:
    circuit = QuantumCircuit(3)

    # Encode the logical qubit q0 into q1 and q2.
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))

    # Decode into q0 and the two syndrome bits, then correct q0 if needed.
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(0, 2))
    circuit.add_gate(CCX, qubits=(1, 2, 0))
    if error_qubit is None:
        return circuit
    return circuit.inject_bit_flip(after_gate=2, qubit=error_qubit)


def print_sweep() -> None:
    circuit = build_circuit(error_qubit=None)
    print("Three-qubit bit-flip code without an injected error")
    print(circuit)
    print("\nP(q0 = 1) for logical input |0>, after one injected X")
    print(f"{'After gate':<12} {'X(q0)':>8} {'X(q1)':>8} {'X(q2)':>8}")
    for position, step in enumerate(circuit.trace(), start=1):
        row = f"{position}. {step.gate}"
        failure_rates = []
        for qubit in range(circuit.num_qubits):
            faulty = circuit.inject_bit_flip(after_gate=position, qubit=qubit)
            probabilities = faulty.run().probabilities
            # Basis indices in the upper half have q0 = 1.
            failure_rates.append(probabilities[len(probabilities) // 2 :].sum())
        print(f"{row:<12}" + "".join(f" {rate:>8.0%}" for rate in failure_rates))


def print_noise_comparison() -> None:
    circuit = build_circuit(error_qubit=None)
    shots = 4000
    print("Three-qubit bit-flip code with one round of storage noise")
    print(circuit)
    print("\nAfter encoding, each qubit flips independently with probability p.")
    print("Two or three flips cause a logical error, so P(error) = 3p²(1-p) + p³.")
    print(f"\n{'Unencoded':>12} {'Corrected theory':>18} {'Simulated':>12} {'Errors':>12}")
    for p in (0.0, 0.05, 0.1, 0.2, 0.5):
        noise = NoiseModel(after_gate=2, qubits=(0, 1, 2))
        noise.bit_flip(probability=p)
        counts = circuit.sample(shots=shots, qubits=(0,), noise=noise)
        errors = counts.get("1", 0)
        expected = 3 * p**2 * (1 - p) + p**3
        print(f"{p:>12.2%} {expected:>18.3%} {errors / shots:>12.3%} {errors:>7}/{shots}")


def main() -> None:
    parser = ArgumentParser(description="Compare injected errors in the three-qubit bit-flip code.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sweep", action="store_true", help="try one X on each wire after every gate")
    modes.add_argument("--noise", action="store_true", help="compare independent bit flips with theory")
    args = parser.parse_args()
    if args.sweep:
        print_sweep()
        return
    if args.noise:
        print_noise_comparison()
        return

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


if __name__ == "__main__":
    main()
