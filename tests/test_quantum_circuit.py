import numpy as np
import pytest

from qore import CCX, CNOT, CZ, H, RZ, S, SWAP, X, Gate, QuantumCircuit, QuantumState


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


def test_trace_records_phases_probabilities_and_operand_order():
    circuit = QuantumCircuit(2)
    circuit.add_gate(H, qubit=1)
    circuit.add_gate(CNOT, qubits=(1, 0))
    circuit.add_gate(S, qubit=0)

    steps = list(circuit.trace())

    assert [(step.gate, step.qubits) for step in steps] == [
        ("H", (1,)), ("CNOT", (1, 0)), ("S", (0,)),
    ]
    np.testing.assert_allclose(steps[0].amplitudes, np.array([1, 1, 0, 0]) / np.sqrt(2))
    np.testing.assert_allclose(steps[1].amplitudes, np.array([1, 0, 0, 1]) / np.sqrt(2))
    np.testing.assert_allclose(steps[2].amplitudes, np.array([1, 0, 0, 1j]) / np.sqrt(2))
    np.testing.assert_allclose(steps[2].probabilities, steps[1].probabilities)
    np.testing.assert_allclose(steps[2].amplitudes, circuit.run().state)


def test_trace_snapshots_do_not_affect_later_steps():
    circuit = QuantumCircuit(1)
    circuit.add_gate(X)
    circuit.add_gate(X)
    trace = circuit.trace()

    first = next(trace)
    first.amplitudes[:] = 0
    first.probabilities[:] = 0
    second = next(trace)

    np.testing.assert_array_equal(second.amplitudes, [1, 0])
    np.testing.assert_array_equal(second.probabilities, [1, 0])


def test_trace_of_empty_circuit_has_no_steps():
    assert list(QuantumCircuit(1).trace()) == []


def test_conditions_use_the_latest_measurement_and_can_check_for_zero():
    circuit = QuantumCircuit(2)
    circuit.add_gate(X)
    circuit.add_measurement(0, bit=5)
    circuit.add_conditional_gate(X, qubit=0, bit=5)
    circuit.add_measurement(0, bit=5)
    circuit.add_conditional_gate(X, qubit=1, bit=5)
    circuit.add_conditional_gate(X, qubit=1, bit=5, value=0)

    state, bits = circuit.run_with_measurements()

    assert bits == {5: 0}
    np.testing.assert_array_equal(state.state, [0, 1, 0, 0])
    steps = list(circuit.trace())
    assert [step.measurement for step in steps if step.measurement is not None] == [(5, 1), (5, 0)]
    assert [step.applied for step in steps] == [True, True, True, True, False, True]
    assert "[M->c5]" in circuit.draw()
    assert "[X|c5=0]" in circuit.draw()


def test_dynamic_sample_executes_measurements_again_for_each_shot(monkeypatch):
    circuit = QuantumCircuit(2)
    circuit.add_gate(H)
    circuit.add_measurement(0)
    circuit.add_conditional_gate(X, qubit=1, bit=0)
    results = iter((0, 1))
    applied = []
    apply_gate = QuantumState.apply_gate

    def record_gate(state, gate, **kwargs):
        applied.append(gate.name)
        apply_gate(state, gate, **kwargs)

    def choose(size, p):
        assert size == 2
        if np.allclose(p, [0.5, 0.5]):
            return next(results)
        return p.argmax()

    monkeypatch.setattr(np.random, "choice", choose)
    monkeypatch.setattr(QuantumState, "apply_gate", record_gate)
    assert circuit.sample(shots=2, qubits=(1,)) == {"0": 1, "1": 1}
    assert applied == ["H", "X"]


def test_compose_remaps_dynamic_wires_and_preserves_classical_bits():
    preparation = QuantumCircuit(3)
    preparation.add_gate(X, qubit=2)
    dynamic = QuantumCircuit(2)
    dynamic.add_measurement(0, bit=7)
    dynamic.add_conditional_gate(X, qubit=1, bit=7)

    composed = preparation.compose(dynamic, qubits=(2, 0)).optimize()
    state, bits = composed.run_with_measurements()

    assert bits == {7: 1}
    assert state.probabilities.argmax() == 0b101
    with pytest.raises(ValueError, match="unitary inverse"):
        composed.inverse()


def test_dynamic_operations_validate_measurement_and_condition():
    circuit = QuantumCircuit(1)
    with pytest.raises(IndexError):
        circuit.add_measurement(1)
    with pytest.raises(ValueError, match="nonnegative"):
        circuit.add_measurement(0, bit=-1)
    with pytest.raises(ValueError, match="measured before"):
        circuit.add_conditional_gate(X, bit=0)

    circuit.add_measurement(0)
    with pytest.raises(ValueError, match="0 or 1"):
        circuit.add_conditional_gate(X, bit=0, value=2)
    with pytest.raises(ValueError, match="no gate parameter"):
        list(circuit.sweep(1, [0], gate_factory=RZ))


def test_inject_bit_flip_inserts_x_at_the_selected_position():
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))

    before_cnot = circuit.inject_bit_flip(after_gate=1, qubit=0)
    after_cnot = circuit.inject_bit_flip(after_gate=2, qubit=0)

    assert [(step.gate, step.qubits) for step in before_cnot.trace()] == [
        ("X", (0,)), ("X", (0,)), ("CNOT", (0, 1)),
    ]
    assert before_cnot.sample(shots=3) == {"00": 3}
    assert after_cnot.sample(shots=3) == {"01": 3}
    assert circuit.sample(shots=3) == {"11": 3}


@pytest.mark.parametrize(
    ("after_gate", "qubit", "error"),
    [
        (0, 0, IndexError),
        (2, 0, IndexError),
        (True, 0, TypeError),
        (1.5, 0, TypeError),
        (1, 1, IndexError),
        (1, True, TypeError),
    ],
)
def test_inject_bit_flip_rejects_invalid_positions(after_gate, qubit, error):
    circuit = QuantumCircuit(1)
    circuit.add_gate(H)

    with pytest.raises(error):
        circuit.inject_bit_flip(after_gate=after_gate, qubit=qubit)


def test_inject_bit_flip_requires_an_existing_gate():
    with pytest.raises(IndexError):
        QuantumCircuit(1).inject_bit_flip(after_gate=1, qubit=0)


def test_sweep_runs_fresh_states_in_order_and_keeps_the_original_gate():
    circuit = QuantumCircuit(1)
    circuit.add_gate(H)
    circuit.add_gate(RZ(np.pi / 3))
    circuit.add_gate(H)
    angles = [np.pi, 0, np.pi / 2, 0]

    results = list(circuit.sweep(2, iter(angles), gate_factory=RZ))

    assert [angle for angle, _ in results] == angles
    np.testing.assert_allclose(
        [state.probabilities[1] for _, state in results], [1, 0, 0.5, 0], atol=1e-12
    )
    results[1][1].state[:] = 0
    np.testing.assert_allclose(results[3][1].probabilities, [1, 0], atol=1e-12)
    np.testing.assert_allclose(circuit.run().probabilities, [0.75, 0.25])


def test_sweep_preserves_operand_order_when_replacing_a_gate():
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(SWAP, qubits=(1, 0))

    (_, state), = circuit.sweep(2, [0], gate_factory=lambda _: CNOT)

    np.testing.assert_array_equal(state.probabilities, [0, 0, 0, 1])


def test_sweep_validates_position_and_gate_factory():
    circuit = QuantumCircuit(1)
    circuit.add_gate(H)

    assert list(circuit.sweep(1, [], gate_factory=RZ)) == []
    with pytest.raises(IndexError):
        list(circuit.sweep(2, [0], gate_factory=RZ))
    with pytest.raises(TypeError):
        list(circuit.sweep(1, [0], gate_factory=H))
    with pytest.raises(ValueError):
        list(circuit.sweep(1, [0], gate_factory=lambda _: CNOT))


def test_inverse_reverses_order_and_conjugates_phase():
    circuit = QuantumCircuit(2)
    circuit.add_gate(S)
    circuit.add_gate(H)
    circuit.add_gate(CNOT, qubits=(0, 1))

    inverted = circuit.inverse()

    np.testing.assert_allclose(inverted.run().state, np.array([1, 0, -1j, 0]) / np.sqrt(2))
    np.testing.assert_allclose(circuit.run().state, np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_inverse_preserves_control_and_target_order():
    circuit = QuantumCircuit(2)
    circuit.add_gate(CNOT, qubits=(1, 0))
    circuit.add_gate(X, qubit=1)

    np.testing.assert_array_equal(circuit.inverse().run().state, [0, 0, 0, 1])


def test_inverse_of_empty_circuit_is_a_new_empty_circuit():
    circuit = QuantumCircuit(2)

    inverted = circuit.inverse()

    assert inverted is not circuit
    np.testing.assert_array_equal(inverted.run().state, [1, 0, 0, 0])


@pytest.mark.parametrize(("gate", "qubits"), [(H, (0,)), (X, (1,)), (CNOT, (1, 0))])
def test_optimize_cancels_consecutive_pairs(gate, qubits):
    circuit = QuantumCircuit(2)
    circuit.add_gate(gate, qubits=qubits)
    circuit.add_gate(gate, qubits=qubits)

    optimized = circuit.optimize()

    assert optimized is not circuit
    assert list(optimized.trace()) == []
    assert len(list(circuit.trace())) == 2
    np.testing.assert_allclose(optimized.run().state, circuit.run().state, atol=1e-12)


def test_optimize_cancels_newly_adjacent_pairs_and_preserves_the_result():
    circuit = QuantumCircuit(2)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(H)
    circuit.add_gate(H)
    circuit.add_gate(X, qubit=1)
    circuit.add_gate(H)
    circuit.add_gate(CNOT, qubits=(0, 1))

    optimized = circuit.optimize()

    assert [(step.gate, step.qubits) for step in optimized.trace()] == [
        ("H", (0,)), ("CNOT", (0, 1)),
    ]
    np.testing.assert_allclose(optimized.run().state, circuit.run().state, atol=1e-12)


def test_optimize_keeps_different_targets_reversed_controls_and_other_gates():
    circuit = QuantumCircuit(2)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(H, qubit=1)
    circuit.add_gate(X)
    circuit.add_gate(S)
    circuit.add_gate(X)
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(CNOT, qubits=(1, 0))
    circuit.add_gate(CZ, qubits=(0, 1))
    circuit.add_gate(CZ, qubits=(0, 1))
    custom = Gate("H", S.matrix)
    circuit.add_gate(custom)
    circuit.add_gate(custom)

    optimized = circuit.optimize()

    assert optimized.draw() == circuit.draw()
    np.testing.assert_array_equal(optimized.run().state, circuit.run().state)


def test_compose_appends_a_smaller_circuit_on_the_leading_wires():
    circuit = QuantumCircuit(2)
    circuit.add_gate(CNOT, qubits=(0, 1))
    other = QuantumCircuit(1)
    other.add_gate(X)

    composed = circuit.compose(other)

    np.testing.assert_array_equal(composed.run().state, [0, 0, 1, 0])
    np.testing.assert_array_equal(circuit.run().state, [1, 0, 0, 0])
    np.testing.assert_array_equal(other.run().state, [0, 1])

    other.add_gate(X)
    np.testing.assert_array_equal(composed.run().state, [0, 0, 1, 0])


def test_compose_remaps_multi_qubit_operands_in_order():
    circuit = QuantumCircuit(3)
    circuit.add_gate(X, qubit=2)
    other = QuantumCircuit(2)
    other.add_gate(CNOT, qubits=(0, 1))

    composed = circuit.compose(other, qubits=[2, 0])

    assert composed.sample() == {"101": 1000}


def test_compose_with_inverse_returns_to_the_initial_state():
    circuit = QuantumCircuit(2)
    circuit.add_gate(H)
    circuit.add_gate(CNOT, qubits=(0, 1))
    circuit.add_gate(S, qubit=1)

    restored = circuit.compose(circuit.inverse()).run()

    np.testing.assert_allclose(restored.state, [1, 0, 0, 0], atol=1e-12)


@pytest.mark.parametrize(
    ("qubits", "error"),
    [
        ((1,), ValueError),
        ((0, 1, 2), ValueError),
        ((1, 1), ValueError),
        ((1, 3), IndexError),
        ((-1, 0), IndexError),
        ((True, 1), TypeError),
        ("01", TypeError),
    ],
)
def test_compose_rejects_invalid_qubit_mappings(qubits, error):
    with pytest.raises(error):
        QuantumCircuit(3).compose(QuantumCircuit(2), qubits=qubits)


def test_compose_rejects_an_incompatible_circuit():
    circuit = QuantumCircuit(1)

    with pytest.raises(TypeError):
        circuit.compose(X)
    with pytest.raises(ValueError):
        circuit.compose(QuantumCircuit(2))


@pytest.mark.parametrize("num_qubits", [0, -1, 1.5, True])
def test_circuit_rejects_invalid_qubit_counts(num_qubits):
    with pytest.raises(ValueError):
        QuantumCircuit(num_qubits)


@pytest.mark.parametrize(
    ("gate", "qubits", "error"),
    [
        ("X", (0,), TypeError),
        (X, [0], TypeError),
        (X, ("0",), TypeError),
        (X, (True,), TypeError),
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


def test_sample_marginalizes_bell_probabilities(monkeypatch):
    circuit = QuantumCircuit(2)
    circuit.add_gate(H, qubit=0)
    circuit.add_gate(CNOT, qubits=(0, 1))

    def multinomial(shots, probabilities):
        assert shots == 10
        np.testing.assert_allclose(probabilities, [0.5, 0.5])
        return np.array([4, 6])

    monkeypatch.setattr(np.random, "multinomial", multinomial)
    assert circuit.sample(shots=10, qubits=(0,)) == {"0": 4, "1": 6}
    assert circuit.sample(shots=10, qubits=(1,)) == {"0": 4, "1": 6}


def test_sample_uses_requested_qubit_order():
    circuit = QuantumCircuit(3)
    circuit.add_gate(X, qubit=0)
    circuit.add_gate(H, qubit=1)

    assert circuit.sample(shots=5, qubits=[2, 0]) == {"01": 5}
    assert circuit.sample(shots=5, qubits=(0, 2)) == {"10": 5}
    assert circuit.sample(shots=5, qubits=(2, 1, 0)).keys() <= {"001", "011"}


@pytest.mark.parametrize(
    ("qubits", "error"),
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
def test_sample_rejects_invalid_qubit_selections(qubits, error):
    with pytest.raises(error):
        QuantumCircuit(2).sample(qubits=qubits)


def test_draw_empty_circuit():
    assert QuantumCircuit(2).draw() == "q0: -\n\nq1: -"


def test_draw_shows_gate_order_and_reversed_non_adjacent_control(capsys):
    circuit = QuantumCircuit(3)
    circuit.add_gate(H)
    circuit.add_gate(CNOT, qubits=(2, 0))
    circuit.add_gate(CZ, qubits=(0, 1))
    circuit.add_gate(SWAP, qubits=(1, 2))

    expected = "\n".join([
        "q0: --[H]--[X]---@-----",
        "            |    |",
        "q1: --------|---[Z]--x-",
        "            |        |",
        "q2: --------@--------x-",
    ])
    assert circuit.draw() == expected
    print(circuit)
    assert capsys.readouterr().out == expected + "\n"


def test_draw_labels_custom_operands_and_global_gate():
    circuit = QuantumCircuit(3)
    circuit.add_gate(Gate("G", np.eye(8)), qubits=(2, 0, 1))
    circuit.add_gate(Gate("φ", [[1j]]), qubits=())

    global_row, first, _, second, _, third = circuit.draw().splitlines()
    assert global_row.startswith("global:")
    assert r"[\u03c6]" in global_row
    assert "[G:1]" in first
    assert "[G:2]" in second
    assert "[G:0]" in third


def test_draw_ccx_with_both_controls_below_the_target():
    circuit = QuantumCircuit(3)
    circuit.add_gate(CCX, qubits=(1, 2, 0))

    assert circuit.draw().splitlines() == [
        "q0: --[X]-",
        "       |",
        "q1: ---@--",
        "       |",
        "q2: ---@--",
    ]
