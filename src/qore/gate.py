import numpy as np

class Gate:
    def __init__(self, name: str, matrix: np.ndarray) -> None:
        matrix = np.array(matrix, dtype=np.complex128, copy=True)

        if matrix.ndim != 2:
            raise ValueError("Gate matrix must be 2-dimensional.")

        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Gate matrix must be square.")

        if matrix.shape[0] == 0 or matrix.shape[0] & (matrix.shape[0] - 1):
            raise ValueError("Gate matrix dimension must be power of 2.")

        if not np.allclose(
            matrix.conj().T @ matrix,
            np.eye(matrix.shape[0])
        ):
            raise ValueError("Gate matrix must be unitary.")

        self.name = name
        self.matrix = matrix

    @property
    def num_qubits(self) -> int:
        return self.matrix.shape[0].bit_length() - 1

    def __repr__(self) -> str:
        return f"Gate(name='{self.name}', num_qubits={self.num_qubits})"
