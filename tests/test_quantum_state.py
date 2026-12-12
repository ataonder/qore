import numpy as np
import pytest

from qore import CNOT, CZ, H, SWAP, X, Y, Gate, Qubit, QuantumState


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


@pytest.mark.parametrize("state", [Qubit(), QuantumState(1)])
def test_set_state_owns_and_normalizes_accepted_input(state):
    source = np.array([1.000001, 0], dtype=np.complex128)
    state.set_state(source)
    assert source[0] == 1.000001
    source[:] = 0
    np.testing.assert_allclose(state.probabilities, [1, 0], atol=1e-14, rtol=0)
    assert state.measure() == 0


def test_gate_application_does_not_change_other_states_or_the_input():
    source = np.array([1, 0], dtype=np.complex128)
    first = QuantumState(1, source)
    second = QuantumState(1, source)
    first.apply_gate(X)
    np.testing.assert_array_equal(first.state, [0, 1])
    np.testing.assert_array_equal(second.state, [1, 0])
    np.testing.assert_array_equal(source, [1, 0])


def test_integer_indices_are_consistent_for_gates_and_measurements():
    state = QuantumState(np.int64(2))
    state.apply_gate(X, qubit=np.int64(1))
    assert state.measure_qubit(np.int64(1)) == 1
    with pytest.raises(TypeError):
        state.apply_gate(X, qubit=False)
    with pytest.raises(ValueError):
        QuantumState(True)


@pytest.mark.parametrize("target", [0, 1, 2])
def test_single_qubit_gate_matches_tensor_product_on_complex_state(target):
    vector = np.arange(8) + 1j * np.arange(8)[::-1]
    vector /= np.linalg.norm(vector)
    state = QuantumState(3, vector)
    factors = [np.eye(2)] * 3
    factors[target] = Y.matrix
    operator = np.kron(np.kron(factors[0], factors[1]), factors[2])

    state.apply_gate(Y, qubit=target)

    np.testing.assert_allclose(state.state, operator @ vector, atol=1e-13)


def test_non_adjacent_gate_respects_reversed_operand_order_and_phase():
    # Apply Y on q2 and H on q0, with q1 as a spectator.
    gate = Gate("YH", np.kron(Y.matrix, H.matrix))
    vector = np.arange(8) + 1j * np.arange(8)[::-1]
    vector /= np.linalg.norm(vector)
    state = QuantumState(3, vector)

    state.apply_gate(gate, qubits=(2, 0))

    expected = np.kron(np.kron(H.matrix, np.eye(2)), Y.matrix) @ vector
    np.testing.assert_allclose(state.state, expected, atol=1e-13)


def test_global_phase_applies_to_every_amplitude():
    state = QuantumState(2)
    state.apply_gate(H)
    before = state.state.copy()
    state.apply_gate(Gate("phase", [[1j]]), qubits=())
    np.testing.assert_allclose(state.state, 1j * before)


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
