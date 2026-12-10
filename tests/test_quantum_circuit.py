import numpy as np
import pytest

from qore import CNOT, H, X, QuantumCircuit, QuantumState


def test_empty_circuit_returns_zero_state():
    state = QuantumCircuit(2).run()

    assert isinstance(state, QuantumState)
    np.testing.assert_array_equal(state.state, [1, 0, 0, 0])


def test_circuit_applies_gates_in_order_and_runs_from_a_fresh_state():
    circuit = QuantumCircuit(2)
    circuit.add_gate(H)
    circuit.add_gate(CNOT, qubits=(0, 1))
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)

    first_run = circuit.run()
    np.testing.assert_allclose(first_run.state, expected)
    first_run.measure()

    second_run = circuit.run()
    assert second_run is not first_run
    np.testing.assert_allclose(second_run.state, expected)


def test_circuit_preserves_multi_qubit_target_order():
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(CNOT, qubits=(1, 0))

    np.testing.assert_array_equal(circuit.run().state, [0, 0, 0, 1])


@pytest.mark.parametrize("num_qubits", [0, -1, 1.5])
def test_circuit_rejects_invalid_qubit_counts(num_qubits):
    with pytest.raises(ValueError):
        QuantumCircuit(num_qubits)


@pytest.mark.parametrize(
    ("gate", "qubits", "error"),
    [
        ("X", (0,), TypeError),
        (X, [0], TypeError),
        (X, ("0",), TypeError),
        (X, (-1,), IndexError),
        (X, (2,), IndexError),
        (CNOT, (0,), ValueError),
        (CNOT, (0, 0), ValueError),
    ],
)
def test_circuit_rejects_invalid_operations_when_added(gate, qubits, error):
    circuit = QuantumCircuit(2)
    circuit.add_gate(X)

    with pytest.raises(error):
        circuit.add_gate(gate, qubits=qubits)

    np.testing.assert_array_equal(circuit.run().state, [0, 0, 1, 0])


def test_sample_returns_observed_bitstrings_with_default_shots():
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=1)

    assert circuit.sample() == {"01": 1000}


def test_sample_counts_bell_outcomes_without_collapsing_circuit():
    circuit = QuantumCircuit(2)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))

    counts = circuit.sample(shots=257)

    assert counts.keys() <= {"00", "11"}
    assert sum(counts.values()) == 257
    assert all(type(count) is int and count > 0 for count in counts.values())
    np.testing.assert_allclose(circuit.run().probabilities, [0.5, 0, 0, 0.5])


@pytest.mark.parametrize("shots", [0, -1, 1.5, True])
def test_sample_rejects_invalid_shot_counts(shots):
    with pytest.raises(ValueError, match="positive integer"):
        QuantumCircuit(1).sample(shots)
