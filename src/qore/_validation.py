from collections.abc import Sequence

import numpy as np


def validate_num_qubits(count: int) -> int:
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Number of qubits must be a positive integer.")
    return int(count)


def validate_qubit_index(index: int, num_qubits: int) -> int:
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise TypeError("Qubit index must be an integer.")
    if not 0 <= index < num_qubits:
        raise IndexError(f"Qubit index must be between 0 and {num_qubits - 1}.")
    return int(index)


def validate_qubit_indices(qubits: Sequence[int], num_qubits: int) -> tuple[int, ...]:
    if not isinstance(qubits, Sequence) or isinstance(qubits, (str, bytes, bytearray)):
        raise TypeError("Qubits must be a sequence of indices.")

    indices = tuple(validate_qubit_index(index, num_qubits) for index in qubits)
    if len(set(indices)) != len(indices):
        raise ValueError("Qubit indices must be unique.")
    return indices


def validated_amplitudes(state, dimension: int) -> np.ndarray:
    """Own the input buffer and correct small normalization errors on import."""
    amplitudes = np.array(state, dtype=np.complex128, copy=True)
    if amplitudes.shape != (dimension,):
        raise ValueError(f"State must be a vector of exactly {dimension} amplitudes.")

    norm_squared = np.sum(np.abs(amplitudes) ** 2)
    if not np.isclose(norm_squared, 1.0):
        raise ValueError("State must be normalized.")
    if abs(norm_squared - 1.0) > np.finfo(float).eps:
        amplitudes /= np.sqrt(norm_squared)
    return amplitudes
