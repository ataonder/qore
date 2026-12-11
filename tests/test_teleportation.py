from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


@pytest.mark.parametrize("alice_bits", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_teleportation_preserves_phase_in_every_measurement_branch(monkeypatch, alice_bits):
    example = Path(__file__).resolve().parents[1] / "examples" / "teleportation.py"
    circuit = run_path(str(example))["build_circuit"]()
    pending = iter(alice_bits)

    def choose(size, p):
        assert size == 2
        np.testing.assert_allclose(p, [0.5, 0.5])
        return next(pending)

    monkeypatch.setattr(np.random, "choice", choose)
    state, bits = circuit.run_with_measurements()

    assert (bits[0], bits[1]) == alice_bits
    receiver = state.state.reshape(4, 2)[2 * bits[0] + bits[1]]
    expected = np.array([np.sqrt(3) / 2, 0.5j])
    assert abs(np.vdot(expected, receiver)) ** 2 == pytest.approx(1)
