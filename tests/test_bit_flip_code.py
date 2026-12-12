from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np

from qore import NoiseModel


def test_bit_flip_sweep_reports_logical_failure_for_every_gate_and_qubit():
    output = subprocess.check_output(
        [sys.executable, "-m", "examples.bit_flip_code", "--sweep"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
    )
    rows = [line.split() for line in output.splitlines() if line.endswith("%")]

    assert rows == [
        ["1.", "CNOT", "100%", "0%", "0%"],
        ["2.", "CNOT", "0%", "0%", "0%"],
        ["3.", "CNOT", "100%", "0%", "0%"],
        ["4.", "CNOT", "100%", "0%", "0%"],
        ["5.", "CCX", "100%", "0%", "0%"],
    ]


def test_storage_noise_corrects_exactly_the_zero_and_single_flip_cases(monkeypatch):
    example = Path(__file__).resolve().parents[1] / "examples" / "bit_flip_code.py"
    circuit = run_path(str(example))["build_circuit"](error_qubit=None)
    noise = NoiseModel(after_gate=2, qubits=(0, 1, 2))
    noise.bit_flip(probability=0.5)

    for mask in range(8):
        draws = iter([0.25 if bit == "1" else 0.75 for bit in f"{mask:03b}"])
        monkeypatch.setattr(np.random, "random", lambda: next(draws))
        expected = "1" if mask.bit_count() >= 2 else "0"
        assert circuit.sample(1, qubits=(0,), noise=noise) == {expected: 1}
