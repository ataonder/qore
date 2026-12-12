import numpy as np
import pytest

from qore import Gate, Qubit, QuantumState
from qore import H, S, T, X, Y, Z, RX, RY, RZ, CNOT, CZ, SWAP, CCX


def test_empty_gate_is_rejected_but_global_phase_is_valid():
    with pytest.raises(ValueError):
        Gate("empty", np.empty((0, 0)))
    assert Gate("phase", [[1j]]).num_qubits == 0


def test_gate_owns_its_matrix():
    matrix = np.eye(2, dtype=np.complex128)
    gate = Gate("identity", matrix)
    matrix[:] = 0
    np.testing.assert_array_equal(gate.matrix, np.eye(2))


def test_h_gate():
    qubit = Qubit()

    qubit.apply_gate(H)

    expected = np.array([
        1 / np.sqrt(2),
        1 / np.sqrt(2)
    ])

    assert np.allclose(
        qubit.state,
        expected
    )


def test_s_gate():
    qubit = Qubit()

    qubit.apply_gate(S)

    expected = np.array([1, 0])

    assert np.allclose(
        qubit.state,
        expected
    )


def test_t_gate():
    qubit = Qubit()

    qubit.apply_gate(T)

    expected = np.array([1, 0])

    assert np.allclose(
        qubit.state,
        expected
    )


def test_x_gate():
    qubit = Qubit()

    qubit.apply_gate(X)

    expected = np.array([0, 1])

    assert np.allclose(
        qubit.state,
        expected
    )


def test_y_gate():
    qubit = Qubit()

    qubit.apply_gate(Y)

    expected = np.array([0, 1j])

    assert np.allclose(
        qubit.state,
        expected
    )


def test_z_gate():
    qubit = Qubit()

    qubit.apply_gate(Z)

    expected = np.array([1, 0])

    assert np.allclose(
        qubit.state,
        expected
    )


def test_rx_gate():
    theta = np.pi / 2

    expected = np.array([
        [np.cos(theta / 2), -1j * np.sin(theta / 2)],
        [-1j * np.sin(theta / 2), np.cos(theta / 2)],
    ])

    gate = RX(theta)

    assert np.allclose(
        gate.matrix,
        expected
    )


def test_ry_gate():
    theta = np.pi / 2

    expected = np.array([
        [np.cos(theta / 2), -np.sin(theta / 2)],
        [np.sin(theta / 2), np.cos(theta / 2)],
    ])

    gate = RY(theta)

    assert np.allclose(
        gate.matrix,
        expected
    )


def test_rz_gate():
    theta = np.pi / 2

    expected = np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)],
    ])

    gate = RZ(theta)


def test_rx_gate_is_unitary():
    gate = RX(0.73)

    assert np.allclose(
        gate.matrix.conj().T @ gate.matrix,
        np.eye(2)
    )


def test_ry_gate_is_unitary():
    gate = RY(0.73)

    assert np.allclose(
        gate.matrix.conj().T @ gate.matrix,
        np.eye(2)
    )


def test_rz_gate_is_unitary():
    gate = RZ(0.73)

    assert np.allclose(
        gate.matrix.conj().T @ gate.matrix,
        np.eye(2)
    )


def test_rx_gate_zero_is_identity():
    gate = RX(0)

    assert np.allclose(
        gate.matrix,
        np.eye(2)
    )


def test_ry_gate_zero_is_identity():
    gate = RY(0)

    assert np.allclose(
        gate.matrix,
        np.eye(2)
    )


def test_rz_gate_zero_is_identity():
    gate = RZ(0)

    assert np.allclose(
        gate.matrix,
        np.eye(2)
    )


def test_cnot():
    assert CNOT.num_qubits == 2


def test_cz():
    assert CZ.num_qubits == 2


def test_swap():
    assert SWAP.num_qubits == 2


def test_ccx_flips_the_target_only_when_both_controls_are_one():
    assert CCX.num_qubits == 3

    basis_states = np.eye(8, dtype=np.complex128)
    for index, basis_state in enumerate(basis_states):
        state = QuantumState(3, state=basis_state.copy())
        state.apply_gate(CCX, qubits=(1, 2, 0))

        expected = index ^ 0b100 if (index & 0b011) == 0b011 else index
        np.testing.assert_array_equal(state.state, basis_states[expected])
