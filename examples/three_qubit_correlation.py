from math import cos, pi, sin

from qore import CNOT, H, RY, QuantumCircuit


if __name__ == "__main__":
    theta = pi / 3
    shots = 1000

    circuit = QuantumCircuit(3)
    circuit.add_gate(RY(theta), qubit=0)
    circuit.add_gate(H, qubit=1)
    circuit.add_gate(CNOT, qubits=(0, 2))

    print("Three-qubit correlation with theta = pi/3 (bit order q0 q1 q2)")
    print(circuit)
    print()
    print("RY prepares cos(theta/2)|0> + sin(theta/2)|1> on q0.")
    print("H gives q1 equal probabilities; CNOT flips q2 exactly when q0 is 1.")
    print("The final state is [cos(theta/2)(|000> + |010>)")
    print("                + sin(theta/2)(|101> + |111>)] / sqrt(2).")
    print("P(000) = P(010) = cos²(theta/2)/2; P(101) = P(111) = sin²(theta/2)/2.")

    probability_zero = cos(theta / 2) ** 2 / 2
    probability_one = sin(theta / 2) ** 2 / 2
    theory = {
        "000": probability_zero,
        "010": probability_zero,
        "101": probability_one,
        "111": probability_one,
    }
    simulation = circuit.run().probabilities
    counts = circuit.sample(shots=shots)

    print(f"\n{'Bits':<5} {'Theory':>10} {'Simulation':>12} {f'Counts ({shots})':>15}")
    for index, simulated in enumerate(simulation):
        bits = format(index, "03b")
        expected = theory.get(bits, 0.0)
        print(f"{bits:<5} {expected:>10.6f} {simulated:>12.6f} {counts.get(bits, 0):>15}")
