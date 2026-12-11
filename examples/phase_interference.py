from argparse import ArgumentParser
from math import cos, pi, sin

from qore import H, RZ, QuantumCircuit


if __name__ == "__main__":
    parser = ArgumentParser(description="Compare phase-interference theory and simulation.")
    parser.add_argument("--sweep", action="store_true", help="scan the RZ angle from 0 to 2*pi")
    args = parser.parse_args()
    theta = pi / 3
    shots = 1000

    circuit = QuantumCircuit(1)
    circuit.add_gate(H)
    circuit.add_gate(RZ(theta))
    circuit.add_gate(H)

    print("Phase interference with theta = pi/3")
    print(circuit)
    print()
    print("H prepares (|0> + |1>) / sqrt(2).")
    print("RZ adds the phases exp(-i*theta/2) to |0> and exp(i*theta/2) to |1>.")
    print("The final H gives cos(theta/2)|0> - i*sin(theta/2)|1>.")
    print("Squaring the amplitude magnitudes gives cos²(theta/2) and sin²(theta/2).")

    theory = (cos(theta / 2) ** 2, sin(theta / 2) ** 2)
    simulation = circuit.run().probabilities
    counts = circuit.sample(shots=shots)

    print(f"\n{'Bits':<5} {'Theory':>10} {'Simulation':>12} {f'Counts ({shots})':>15}")
    for index, (expected, simulated) in enumerate(zip(theory, simulation, strict=True)):
        bits = str(index)
        print(f"{bits:<5} {expected:>10.6f} {simulated:>12.6f} {counts.get(bits, 0):>15}")

    if args.sweep:
        print("\nRZ angle sweep")
        print(f"{'Angle / pi':>10} {'Theory P(1)':>14} {'Simulated P(1)':>16}")
        angles = (step * pi / 4 for step in range(9))
        for angle, state in circuit.sweep(2, angles, gate_factory=RZ):
            expected = sin(angle / 2) ** 2
            print(f"{angle / pi:>10.2f} {expected:>14.6f} {state.probabilities[1]:>16.6f}")
