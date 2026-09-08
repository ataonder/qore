from qore import QuantumState
from qore import H, CNOT


state = QuantumState(2)

state.set_state([0, 1, 0, 0])

state.apply_gate(H, qubit=0)
state.apply_gate(H, qubit=1)

state.apply_gate(CNOT, qubits=(0, 1))
state.apply_gate(H, qubit=0)

result = state.measure()

input_result = result >> 1

print("Measurement:", format(result, "02b"))

if input_result == 0:
    print("Function is constant.")
else:
    print("Function is balanced.")