from argparse import ArgumentParser

import numpy as np

from qore import CZ, H, X, QuantumCircuit, QuantumState


def print_trace(circuit: QuantumCircuit) -> None:
    previous = QuantumState(circuit.num_qubits).state
    print("\nGate trace (changed amplitudes)")
    for index, step in enumerate(circuit.trace(), start=1):
        print(f"{index:2}. {step.gate} on {', '.join(f'q{qubit}' for qubit in step.qubits)}")
        changed = np.flatnonzero(~np.isclose(previous, step.amplitudes, atol=1e-12, rtol=0))
        for basis_index in changed:
            bits = format(basis_index, f"0{circuit.num_qubits}b")
            print(f"    |{bits}>: {previous[basis_index]:.3g} -> "
                  f"{step.amplitudes[basis_index]:.3g} (P = {step.probabilities[basis_index]:.1%})")
        previous = step.amplitudes


if __name__ == "__main__":
    parser = ArgumentParser(description="Run a two-qubit Grover search for 11.")
    parser.add_argument("--trace", action="store_true", help="show amplitude changes after each gate")
    args = parser.parse_args()
    shots = 1000

    # Prepare an equal superposition of all four candidates.
    preparation = QuantumCircuit(2)
    preparation.add_gate(H, qubit=0)
    preparation.add_gate(H, qubit=1)

    # The oracle flips the sign of the marked state's amplitude.
    oracle = QuantumCircuit(2)
    oracle.add_gate(CZ, qubits=(0, 1))

    # Diffusion: H on both, X on both, CZ, X on both, H on both.
    diffusion = QuantumCircuit(2)
    diffusion.add_gate(H, qubit=0)
    diffusion.add_gate(H, qubit=1)
    diffusion.add_gate(X, qubit=0)
    diffusion.add_gate(X, qubit=1)
    diffusion.add_gate(CZ, qubits=(0, 1))
    diffusion.add_gate(X, qubit=0)
    diffusion.add_gate(X, qubit=1)
    diffusion.add_gate(H, qubit=0)
    diffusion.add_gate(H, qubit=1)

    after_oracle = preparation.compose(oracle)
    circuit = after_oracle.compose(diffusion)

    print("Two-qubit Grover search for 11")
    print(circuit)
    print()
    print("The first H gates give every state amplitude 1/2, so P(11) = 25%.")
    print("The first CZ marks 11: its amplitude becomes -1/2 and P(11) stays at 25%.")
    print("The mean amplitude is now (1/2 + 1/2 + 1/2 - 1/2) / 4 = 1/4.")
    print("Reflection about this mean gives 2*(1/4) - (-1/2) = 1 for 11")
    print("and 2*(1/4) - 1/2 = 0 for the other states, so P(11) = 100%.")
    print("The rendered diffuser differs from this reflection by an overall sign.")

    print(f"\n{'Stage':<20} {'Theory P(11)':>14} {'Simulated P(11)':>17}")
    for stage, theory, stage_circuit in (
        ("Superposition", 0.25, preparation),
        ("After oracle", 0.25, after_oracle),
        ("After diffusion", 1.0, circuit),
    ):
        probability = stage_circuit.run().probabilities[0b11]
        print(f"{stage:<20} {theory:>14.0%} {probability:>17.0%}")

    if args.trace:
        print_trace(circuit)

    print(f"\nMeasurement counts ({shots} shots): {circuit.sample(shots=shots)}")
