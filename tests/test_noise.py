import numpy as np
import pytest

from qore import CNOT, H, S, X, Z, NoiseModel, QuantumCircuit


def test_bit_flip_is_resampled_for_every_shot_and_operand(monkeypatch):
    circuit = QuantumCircuit(3)
    circuit.add_gate(CNOT, qubits=(2, 0))
    noise = NoiseModel()
    noise.bit_flip(probability=0.25)
    draws = iter([0.1, 0.4, 0.6, 0.2, 0.8, 0.9])
    monkeypatch.setattr(np.random, "random", lambda: next(draws))

    assert circuit.sample(3, noise=noise) == {"001": 1, "100": 1, "000": 1}
    assert circuit.sample(3) == {"000": 3}


def test_noise_after_specific_operation_changes_interference_and_trace():
    circuit = QuantumCircuit(1)
    circuit.add_gate(H)
    circuit.add_gate(H)
    noise = NoiseModel(after_gate=1)
    noise.phase_flip(1)

    first, second = circuit.trace(noise=noise)
    np.testing.assert_allclose(first.amplitudes, np.array([1, -1]) / np.sqrt(2))
    np.testing.assert_allclose(second.amplitudes, [0, 1], atol=1e-14)
    assert circuit.sample(8, noise=noise) == {"1": 8}


@pytest.mark.parametrize("index, expected", [(0, [0, 1]), (1, [0, 1j]), (2, [1, 0])])
def test_depolarizing_selects_a_pauli(monkeypatch, index, expected):
    circuit = QuantumCircuit(1)
    circuit.add_gate(Z)
    noise = NoiseModel()
    noise.depolarizing(1)
    monkeypatch.setattr(np.random, "randint", lambda limit: index)

    np.testing.assert_allclose(circuit.run(noise=noise).state, expected)


@pytest.mark.parametrize(
    ("draw", "expected"),
    [
        (0.24, [0, 1, 0, 0]),
        (0.26, [np.sqrt(2 / 3), 0, 0, np.sqrt(1 / 3)]),
    ],
)
def test_amplitude_damping_on_entangled_wire(monkeypatch, draw, expected):
    circuit = QuantumCircuit(2)
    circuit.add_gate(H)
    circuit.add_gate(CNOT, qubits=(0, 1))
    noise = NoiseModel(after_gate=2, qubits=(0,))
    noise.amplitude_damping(0.5)
    monkeypatch.setattr(np.random, "random", lambda: draw)

    # A jump maps |11> to |01>. Otherwise only |11> is attenuated.
    state = circuit.run(noise=noise)
    np.testing.assert_allclose(state.state, expected)


def test_phase_damping_reduces_coherence_without_changing_populations(monkeypatch):
    circuit = QuantumCircuit(1)
    circuit.add_gate(H)
    noise = NoiseModel()
    noise.phase_damping(0.75)
    draws = iter([0.125, 0.375, 0.625, 0.875])
    monkeypatch.setattr(np.random, "random", lambda: next(draws))

    states = [circuit.run(noise=noise) for _ in range(4)]
    for state in states:
        np.testing.assert_allclose(state.probabilities, [0.5, 0.5])
    assert np.mean([state.expectation("X") for state in states]) == pytest.approx(0.5)


def test_channels_run_in_registration_order():
    circuit = QuantumCircuit(1)
    circuit.add_gate(S)
    noise = NoiseModel()
    noise.bit_flip(1)
    noise.amplitude_damping(1)
    assert circuit.sample(3, noise=noise) == {"0": 3}


def test_readout_changes_classical_control_and_final_reports_only():
    circuit = QuantumCircuit(2)
    circuit.add_measurement(0)
    circuit.add_conditional_gate(X, qubit=1, bit=0)
    noise = NoiseModel()
    noise.readout_error(1)

    state, bits = circuit.run_with_measurements(noise=noise)
    assert bits == {0: 1}
    np.testing.assert_array_equal(state.state, [0, 1, 0, 0])
    assert circuit.sample(4, noise=noise) == {"10": 4}
    assert circuit.sample(4, qubits=(1, 0), noise=noise) == {"01": 4}


def test_noise_does_not_fire_after_skipped_gates_or_measurements():
    circuit = QuantumCircuit(2)
    circuit.add_measurement(0)
    circuit.add_conditional_gate(X, qubit=1, bit=0)
    noise = NoiseModel()
    noise.bit_flip(1)
    assert circuit.sample(5, noise=noise) == {"00": 5}
    circuit.add_conditional_gate(Z, qubit=1, bit=0, value=0)
    assert circuit.sample(5, noise=noise) == {"01": 5}


def test_zero_noise_keeps_the_ideal_sampling_path(monkeypatch):
    circuit = QuantumCircuit(1)
    circuit.add_gate(X)
    noise = NoiseModel()
    noise.bit_flip(0)
    monkeypatch.setattr(np.random, "random", lambda: pytest.fail("Unexpected noise draw"))
    assert circuit.sample(5, noise=noise) == {"1": 5}


@pytest.mark.parametrize("p", [-0.01, 1.1, np.nan, np.inf])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        NoiseModel().bit_flip(p)


@pytest.mark.parametrize("p", [True, "0.5", None])
def test_non_numeric_probabilities(p):
    with pytest.raises(TypeError):
        NoiseModel().readout_error(p)


def test_noise_scope_validation():
    circuit = QuantumCircuit(2)
    circuit.add_measurement(0)
    with pytest.raises(ValueError):
        circuit.run(noise=NoiseModel(after_gate=1))
    with pytest.raises(IndexError):
        circuit.sample(noise=NoiseModel(after_gate=2))
    with pytest.raises(IndexError):
        circuit.run(noise=NoiseModel(qubits=(2,)))
    with pytest.raises(ValueError):
        circuit.sample(noise=NoiseModel(qubits=(0, 0)))
    with pytest.raises(TypeError):
        circuit.run(noise=0.1)
