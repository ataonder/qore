from pathlib import Path
import subprocess
import sys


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
