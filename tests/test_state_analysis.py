import numpy as np
import pytest

from qore import CNOT, H, QuantumState


@pytest.fixture
def bell():
    state = QuantumState(2)
    state.apply_gate(H, qubit=0)
    state.apply_gate(CNOT, qubits=(0, 1))
    return state


def test_density_matrix_preserves_phase_and_owns_its_data():
    amplitudes = np.array([1, 1j]) / np.sqrt(2)
    state = QuantumState(1, amplitudes)

    rho = state.density_matrix()
    np.testing.assert_allclose(rho, [[0.5, -0.5j], [0.5j, 0.5]])
    rho[0, 0] = 0
    np.testing.assert_array_equal(state.state, amplitudes)


def test_bell_density_matrix_includes_coherences(bell):
    expected = np.zeros((4, 4))
    expected[::3, ::3] = 0.5
    rho = bell.density_matrix()

    np.testing.assert_allclose(rho, expected)
    np.testing.assert_allclose(rho.diagonal(), bell.probabilities)
    assert np.trace(rho) == pytest.approx(1)


@pytest.mark.parametrize("qubits", [(0,), [np.int64(1)]])
def test_either_half_of_bell_is_maximally_mixed(bell, qubits):
    np.testing.assert_allclose(bell.reduced_density_matrix(qubits), np.eye(2) / 2)


def test_reduction_keeps_nonadjacent_qubits_in_requested_order():
    # (|100⟩ + i|101⟩) / √2 becomes (|01⟩ + i|11⟩) / √2 in q2, q0 order.
    amplitudes = np.array([0, 0, 0, 0, 1, 1j, 0, 0]) / np.sqrt(2)
    state = QuantumState(3, amplitudes)
    expected = np.zeros((4, 4), dtype=complex)
    expected[1::2, 1::2] = [[0.5, -0.5j], [0.5j, 0.5]]

    np.testing.assert_allclose(state.reduced_density_matrix((2, 0)), expected)
    np.testing.assert_allclose(state.reduced_density_matrix((0, 1, 2)), state.density_matrix())
    np.testing.assert_array_equal(state.state, amplitudes)


def test_ghz_reduction_keeps_correlations_but_loses_coherence():
    state = QuantumState(3)
    state.apply_gate(H, qubit=0)
    state.apply_gate(CNOT, qubits=(0, 1))
    state.apply_gate(CNOT, qubits=(0, 2))

    np.testing.assert_allclose(state.reduced_density_matrix((0, 2)), np.diag([0.5, 0, 0, 0.5]))


@pytest.mark.parametrize(
    "qubits, error",
    [
        ((), ValueError),
        ((0, 0), ValueError),
        ((-1,), IndexError),
        ((2,), IndexError),
        ((True,), TypeError),
        ((0.5,), TypeError),
        ("0", TypeError),
        (0, TypeError),
    ],
)
def test_invalid_subsystem_selection(bell, qubits, error):
    with pytest.raises(error):
        bell.reduced_density_matrix(qubits)
    with pytest.raises(error):
        bell.purity(qubits)
    with pytest.raises(error):
        bell.entropy(qubits)


def test_bell_purity_depends_on_the_subsystem(bell):
    assert bell.purity() == 1.0
    assert bell.purity((1, 0)) == 1.0
    assert bell.purity(qubits=(0,)) == pytest.approx(0.5)


def test_purity_of_unevenly_entangled_qubits():
    state = QuantumState(2, [0.5, 0, 0, 1j * np.sqrt(0.75)])

    assert state.purity((1,)) == pytest.approx(0.25**2 + 0.75**2)


@pytest.fixture
def two_bell_pairs():
    state = QuantumState(4)
    for control, target in [(0, 2), (1, 3)]:
        state.apply_gate(H, qubit=control)
        state.apply_gate(CNOT, qubits=(control, target))
    return state


def test_purity_of_one_pair_and_two_unpaired_qubits(two_bell_pairs):
    assert two_bell_pairs.purity((0, 2)) == pytest.approx(1)
    assert two_bell_pairs.purity((0, 1)) == pytest.approx(0.25)
    assert two_bell_pairs.purity((0, 1, 2)) == pytest.approx(0.5)


def test_bell_entropy_in_bits_before_and_after_measurement(bell):
    assert bell.entropy() == 0.0
    assert bell.entropy((0, 1)) == 0.0
    assert bell.entropy(qubits=[1]) == pytest.approx(1)

    bell.measure_qubit(0)
    assert bell.entropy((1,)) == 0.0
    assert bell.purity((1,)) == pytest.approx(1)


def test_entropy_of_unevenly_entangled_qubits():
    state = QuantumState(2, [0.5, 0, 0, 1j * np.sqrt(0.75)])

    assert state.entropy((0,)) == pytest.approx(0.8112781244591328)


def test_entropy_of_complementary_subsystems(two_bell_pairs):
    assert two_bell_pairs.entropy((0, 2)) == pytest.approx(0)
    assert two_bell_pairs.entropy((0, 1)) == pytest.approx(2)
    assert two_bell_pairs.entropy((0, 1, 2)) == pytest.approx(two_bell_pairs.entropy((3,)))
