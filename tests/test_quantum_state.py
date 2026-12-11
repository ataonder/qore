import numpy as np
import pytest

from qore import Qubit
from qore import QuantumState
from qore import X, H, CNOT, CZ, SWAP


@pytest.mark.parametrize("outcome", [0, 1])
def test_measure_qubit_preserves_coherence_in_the_selected_branch(monkeypatch, outcome):
    amplitudes = np.array([1, 1j, 1, -1j]) / 2
    state = QuantumState(2, state=amplitudes)

    def choose(size, p):
        assert size == 2
        np.testing.assert_allclose(p, [0.5, 0.5])
        return outcome

    monkeypatch.setattr(np.random, "choice", choose)
    assert state.measure_qubit(0) == outcome
    expected = [1, 1j, 0, 0] if outcome == 0 else [0, 0, 1, -1j]
    np.testing.assert_allclose(state.state, np.array(expected) / np.sqrt(2))
    np.testing.assert_array_equal(amplitudes, np.array([1, 1j, 1, -1j]) / 2)


def test_expectation_uses_qubit_order_and_supports_identity():
    state = QuantumState(2, state=[0, 1, 0, 0])

    assert state.expectation("ZI") == pytest.approx(1)
    assert state.expectation("IZ") == pytest.approx(-1)
    assert state.expectation("II") == pytest.approx(1)
    assert state.expectation("XI") == pytest.approx(0)


def test_expectation_supports_complex_y_without_mutating_the_state():
    amplitudes = np.array([1, 1j]) / np.sqrt(2)
    state = QuantumState(1, state=amplitudes.copy())

    assert state.expectation("Y") == pytest.approx(1)
    np.testing.assert_array_equal(state.state, amplitudes)


def test_expectation_distinguishes_ghz_relative_phases():
    plus = QuantumState(3, state=np.array([1, 0, 0, 0, 0, 0, 0, 1]) / np.sqrt(2))
    minus = QuantumState(3, state=np.array([1, 0, 0, 0, 0, 0, 0, -1]) / np.sqrt(2))

    np.testing.assert_array_equal(plus.probabilities, minus.probabilities)
    assert plus.expectation("XXX") == pytest.approx(1)
    assert minus.expectation("XXX") == pytest.approx(-1)
    assert plus.expectation("XYY") == pytest.approx(-1)


@pytest.mark.parametrize("pauli", ["", "XY", "Q", "x"])
def test_expectation_rejects_invalid_pauli_strings(pauli):
    with pytest.raises(ValueError):
        QuantumState(1).expectation(pauli)


def test_expectation_requires_a_string():
    with pytest.raises(TypeError):
        QuantumState(1).expectation(["X"])


def test_initial_state():
    state = QuantumState(1)

    np.testing.assert_allclose(
        state.state,
        [1, 0]
    )


def test_two_qubit_initial_state():
    state = QuantumState(2)

    np.testing.assert_allclose(
        state.state,
        [1, 0, 0, 0]
    )


def test_state_dimension():
    for num_qubits in range(1, 5):
        state = QuantumState(num_qubits=num_qubits)

        assert len(state.state) == 2 ** num_qubits


def test_custom_state():
    state = QuantumState(
        2,
        [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]
    )

    np.testing.assert_allclose(
        state.state,
        [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]
    )


def test_probabilities():
    state = QuantumState(
        2,
        [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]
    )

    np.testing.assert_allclose(
        state.probabilities,
        [0.5, 0, 0, 0.5]
    )


def test_invalid_num_qubits():
    with pytest.raises(ValueError):
        QuantumState(0)

    with pytest.raises(ValueError):
        QuantumState(-1)


def test_invalid_state_dimension():
    with pytest.raises(ValueError):
        QuantumState(2, [1, 0])


def test_invalid_state_normalization():
    with pytest.raises(ValueError):
        QuantumState(2, [1, 1, 0, 0])


def test_from_qubits():
    q1 = Qubit.zero()
    q2 = Qubit.one()

    state = QuantumState.from_qubits(q1, q2)

    np.testing.assert_allclose(
        state.state,
        [0, 1, 0, 0]
    )


def test_from_three_qubits():
    q1 = Qubit.zero()
    q2 = Qubit.one()
    q3 = Qubit.zero()

    state = QuantumState.from_qubits(q1, q2, q3)

    np.testing.assert_allclose(
        state.state,
        [0, 0, 1, 0, 0, 0, 0, 0]
    )


def test_from_superposition_qubits():
    q1 = Qubit.superposition()
    q2 = Qubit.zero()

    state = QuantumState.from_qubits(q1, q2)

    np.testing.assert_allclose(
        state.state,
        [
            1 / np.sqrt(2),
            0,
            1 / np.sqrt(2),
            0
        ]
    )


def test_from_qubits_requires_qubit():
    with pytest.raises(TypeError):
        QuantumState.from_qubits(Qubit.zero(), [1, 0])


def test_from_qubits_requires_at_least_one_qubit():
    with pytest.raises(ValueError):
        QuantumState.from_qubits()


def test_apply_gate_zero_state():
    state = QuantumState(1)

    state.apply_gate(X)

    np.testing.assert_allclose(
        state.state,
        [0, 1]
    )


def test_apply_gate_hadamard():
    state = QuantumState(1)

    state.apply_gate(H)

    np.testing.assert_allclose(
        state.state,
        [1 / np.sqrt(2), 1 / np.sqrt(2)]
    )


def test_apply_gate_two_qubits_first_qubit():
    state = QuantumState(2)

    state.apply_gate(H, qubit=0)

    np.testing.assert_allclose(
        state.state,
        [
            1 / np.sqrt(2),
            0,
            1 / np.sqrt(2),
            0
        ]
    )


def test_apply_gate_two_qubits_second_qubit():
    state = QuantumState(2)

    state.apply_gate(H, qubit=1)

    np.testing.assert_allclose(
        state.state,
        [
            1 / np.sqrt(2),
            1 / np.sqrt(2),
            0,
            0
        ]
    )


def test_apply_gate_preserves_normalization():
    state = QuantumState(3)

    state.apply_gate(H, qubit=0)
    state.apply_gate(X, qubit=1)
    state.apply_gate(H, qubit=2)

    assert np.isclose(
        np.sum(np.abs(state.state) ** 2),
        1.0
    )


def test_apply_gate_invalid_gate():
    state = QuantumState(2)

    with pytest.raises(TypeError):
        state.apply_gate([[1, 0], [0, 1]])


def test_apply_gate_invalid_qubit_index():
    state = QuantumState(2)

    with pytest.raises(IndexError):
        state.apply_gate(H, qubit=2)

    with pytest.raises(IndexError):
        state.apply_gate(H, qubit=-1)


def test_apply_gate_invalid_qubit_type():
    state = QuantumState(2)

    with pytest.raises(TypeError):
        state.apply_gate(H, qubit=0.5)

def test_apply_cnot():
    state = QuantumState(2)

    state.apply_gate(H, qubit=0)
    state.apply_gate(CNOT, qubits=(0, 1))

    np.testing.assert_allclose(
        state.state,
        [
            1 / np.sqrt(2),
            0,
            0,
            1 / np.sqrt(2),
        ]
    )


def test_apply_cnot_to_basis_state():
    state = QuantumState(2)

    state.set_state([0, 0, 1, 0])
    state.apply_gate(CNOT, qubits=(0, 1))

    np.testing.assert_allclose(
        state.state,
        [0, 0, 0, 1]
    )


def test_apply_cz():
    state = QuantumState(2)

    state.set_state([0, 0, 0, 1])
    state.apply_gate(CZ, qubits=(0, 1))

    np.testing.assert_allclose(
        state.state,
        [0, 0, 0, -1]
    )


def test_apply_swap():
    state = QuantumState(2)

    state.set_state([0, 1, 0, 0])
    state.apply_gate(SWAP, qubits=(0, 1))

    np.testing.assert_allclose(
        state.state,
        [0, 0, 1, 0]
    )


def test_apply_gate_wrong_qubit_count():
    state = QuantumState(2)

    with pytest.raises(ValueError):
        state.apply_gate(CNOT, qubits=(0,))


def test_apply_gate_duplicate_qubits():
    state = QuantumState(2)

    with pytest.raises(ValueError):
        state.apply_gate(CNOT, qubits=(0, 0))


def test_apply_gate_out_of_range_multi_qubit():
    state = QuantumState(2)

    with pytest.raises(IndexError):
        state.apply_gate(CNOT, qubits=(0, 2))


def test_apply_gate_invalid_qubits_type():
    state = QuantumState(2)

    with pytest.raises(TypeError):
        state.apply_gate(CNOT, qubits=[0, 1])


def test_apply_cnot_reversed_qubits():
    state = QuantumState(2)

    state.set_state([0, 1, 0, 0])
    state.apply_gate(CNOT, qubits=(1, 0))

    np.testing.assert_allclose(
        state.state,
        [0, 0, 0, 1]
    )


def test_measure_basis_state():
    state = QuantumState(2)

    state.set_state([0, 0, 1, 0])

    result = state.measure()

    assert result == 2

    np.testing.assert_allclose(
        state.state,
        [0, 0, 1, 0]
    )


def test_measure_collapses_state():
    state = QuantumState(2)

    state.set_state([
        1 / np.sqrt(2),
        0,
        0,
        1 / np.sqrt(2),
    ])

    result = state.measure()

    assert result in {0, 3}

    expected = np.zeros(4, dtype=np.complex128)
    expected[result] = 1.0

    np.testing.assert_allclose(
        state.state,
        expected
    )


def test_measure_returns_valid_basis_state():
    state = QuantumState(3)

    result = state.measure()

    assert 0 <= result < 8

    assert np.isclose(
        np.sum(np.abs(state.state) ** 2),
        1.0
    )


def test_measure_collapsed_state_is_deterministic():
    state = QuantumState(3)

    state.set_state([0, 0, 0, 0, 0, 0, 0, 1])

    result = state.measure()

    assert result == 7

    np.testing.assert_allclose(
        state.state,
        [0, 0, 0, 0, 0, 0, 0, 1]
    )
