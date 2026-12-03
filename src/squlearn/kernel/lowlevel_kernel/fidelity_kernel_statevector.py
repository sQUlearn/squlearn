"""Fidelity Quantum Kernel class"""

from typing import Union
from functools import lru_cache
import numpy as np

from qiskit_algorithms.utils import algorithm_globals

from qc_executor.parameters import Parameters

from ...encoding_circuit.encoding_circuit_base import EncodingCircuitBase
from ...util.executor import Executor

from ...util.data_preprocessing import adjust_features


class FidelityKernelStatevector:
    """
    Fidelity Quantum Kernel implementation using statevectors or PennyLane sampling.

    Args:
        encoding_circuit (EncodingCircuitBase): The encoding circuit.
        executor (Executor): The executor for the quantum circuit.
        num_features (int): The number of features in the input data.
        evaluate_duplicates (str): The evaluation mode for duplicates. Options are:
            - "all": Evaluate all duplicates.
            - "off_diagonal": Evaluate only off-diagonal duplicates.
            - "none": Do not evaluate any duplicates.
        cache_size (int): The cache size for the lru_cache.
    """

    def __init__(
        self,
        encoding_circuit: EncodingCircuitBase,
        executor: Executor,
        num_features: int,
        evaluate_duplicates: str = "off_diagonal",
        cache_size=None,
    ) -> None:

        self._encoding_circuit = encoding_circuit
        self._executor = executor
        self._evaluate_duplicates = evaluate_duplicates
        self._cache_size = cache_size
        self._num_features = num_features
        self._parameters = None

        if self._executor.quantum_framework not in [
            "pennylane",
            "qulacs",
            "qiskit",
            "pauli_propagation",
        ]:
            raise NotImplementedError(
                "FidelityKernelStatevector is not supported for this quantum framework:",
                self._executor.quantum_framework,
            )

        if self._executor.is_statevector:

            # Mode 1 for statevector: calculate the statevector of the quantum circuit
            # and use it to calculate the fidelity as the overlap of the two states.

            x = Parameters("x", self._num_features)
            if self.num_parameters > 0:
                self._parameter_vector = Parameters("p", self.num_parameters)
            else:
                self._parameter_vector = None

            self._native_circuit = self._encoding_circuit.get_circuit(x, self._parameter_vector)

            self._build_cached_execution()

        else:

            # Mode 2 for shot based: calculate the |0> probabilities
            # of the quantum circuit U(y)^-1 U(x) |0>

            if self._executor.quantum_framework == "pennylane":
                # Composed on the EncodingCircuitBase level, not via qc_executor's own
                # compose()/invert() (both squash or misplace circuit parameters).
                composed_circuit = self._encoding_circuit.compose(
                    self._encoding_circuit.inverse(),
                    concatenate_features=True,
                    num_circuit_features=(self._num_features, self._num_features),
                )
                x = Parameters("x", 2 * self._num_features)
                if self.num_parameters > 0:
                    self._parameter_vector = Parameters("p", self.num_parameters)
                else:
                    self._parameter_vector = None

                self._native_circuit_shots = composed_circuit.get_circuit(
                    x, self._parameter_vector
                )
            elif self._executor.quantum_framework == "qulacs":
                raise NotImplementedError(
                    "Shot based fidelity kernel is not implemented for Qulacs yet."
                )
            else:
                raise RuntimeError(
                    "Quantum framework not supported for FidelityKernelStatevector: "
                    f"{self._executor.quantum_framework}"
                )

    def _build_cached_execution(self) -> None:
        """(Re)create the ``lru_cache``-wrapped circuit executor.

        Only statevector kernels use a cached executor (shot-based kernels do
        not). The closure is rebuilt from the already-constructed circuit
        object rather than from the executor's framework, so it survives being
        deserialized onto a different backend executor (see
        :meth:`__getstate__`/:meth:`__setstate__`).
        """
        if not self._executor.is_statevector:
            return

        if getattr(self, "_native_circuit", None) is None:
            return

        @lru_cache(maxsize=self._cache_size)
        def native_circuit_executor(*args):
            args_numpy = [np.array(arg) for arg in args]
            if len(args_numpy) == 0:
                return self._executor.statevector(self._native_circuit)
            elif len(args_numpy) == 1:
                return self._executor.statevector(self._native_circuit, x=args_numpy[0])
            elif len(args_numpy) == 2:
                return self._executor.statevector(
                    self._native_circuit, p=args_numpy[0], x=args_numpy[1]
                )

        self._cached_execution = native_circuit_executor

    def __getstate__(self) -> dict:
        """Return a picklable copy of the kernel's state.

        ``self._cached_execution`` is a local closure wrapped in
        :func:`functools.lru_cache`. Such objects are not picklable by
        reference: pickle/cloudpickle serialize them via the wrapped function's
        ``<locals>`` qualname
        (``FidelityKernelStatevector._build_cached_execution.<locals>.native_circuit_executor``),
        which cannot be resolved on load -> ``AttributeError: Can't get local
        object ...``. It is a pure memoization cache, so we drop it here and
        rebuild it in :meth:`__setstate__`; every other attribute (including the
        circuit objects) is preserved unchanged.
        """
        state = self.__dict__.copy()
        state.pop("_cached_execution", None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore the kernel and rebuild the dropped executor closure."""
        self.__dict__.update(state)
        self._build_cached_execution()

    @property
    def num_parameters(self) -> int:
        """Returns the number of trainable parameters."""
        return self._encoding_circuit.num_parameters

    def assign_training_parameters(self, parameters: np.ndarray) -> None:
        """Assigns trainable parameters to the encoding circuit.

        Args:
            parameters (np.ndarray): Array of trainable parameters.
        """
        if self._parameter_vector is None:
            raise ValueError("No trainable parameters are available for assignment.")
        if len(parameters) != self.num_parameters:
            raise ValueError(
                "Number of parameters does not match the number of trainable parameters."
            )
        self._parameters = parameters

    def evaluate(self, x: np.ndarray, y: Union[np.ndarray, None] = None) -> np.ndarray:
        """Evaluates the fidelity kernel matrix.

        Args:
            x (np.ndarray) :
                Vector of training or test data for which the kernel matrix is evaluated
            y (np.ndarray, default=None) :
                Vector of training or test data for which the kernel matrix is evaluated
        Returns:
            Returns the quantum kernel matrix as 2D numpy array.
        """

        if y is None:
            y = x

        kernel_matrix = np.ones((x.shape[0], y.shape[0]))

        if self._executor.is_statevector:
            kernel_matrix = self.evaluate_kernel_sv(x, y)
        else:
            kernel_matrix = self.evaluate_kernel_shots(x, y)

        return kernel_matrix

    def evaluate_kernel_shots(self, x, y):
        """Function to evaluate the kernel matrix using PennyLane based on fidelity test.

        Args:
            x (np.ndarray): Vector of data for which the kernel matrix is evaluated
            y (np.ndarray): Vector of data for which the kernel matrix is evaluated
                            (can be similar to x)

        Returns:
            np.ndarray: Quantum kernel matrix as 2D numpy array.
        """

        if self._executor.quantum_framework != "pennylane":
            raise RuntimeError(
                "Quantum framework not supported for FidelityKernelStatevector: "
                f"{self._executor.quantum_framework}"
            )

        def not_needed(i: int, j: int, x_i: np.ndarray, y_j: np.ndarray, symmetric: bool) -> bool:
            """Verifies if the kernel entry is trivial (to be set to `1.0`) or not.

            Args:
                i: Row index kernel matrix entry.
                j: Column index kernel matrix matrix entry.
                x_i: A sample from the dataset corresponding to the row in the kernel matrix.
                y_j: A sample from the dataset corresponding to the column in the kernel matrix.
                symmetric: Boolean indicating whether it is a symmetric case or not.

            Returns:
                True if value is trivial, False otherwise.
            """
            # evaluate all combinations -> all are needed
            if self._evaluate_duplicates == "all":
                return False

            # only off-diagonal entries are needed
            if symmetric and i == j and self._evaluate_duplicates == "off_diagonal":
                return True

            # don't evaluate any duplicates
            if np.array_equal(x_i, y_j) and self._evaluate_duplicates == "none":
                return True

            # otherwise evaluate
            return False

        is_symmetric = np.array_equal(x, y)
        num_features = x.shape[1]
        x_list = np.zeros((0, num_features))
        y_list = np.zeros((0, num_features))

        if is_symmetric:
            indices = []
            for i, x_i in enumerate(x):
                for j, x_j in enumerate(x[i:]):
                    if not_needed(i, i + j, x_i, x_j, True):
                        continue
                    x_list = np.vstack((x_list, x_i))
                    y_list = np.vstack((y_list, x_j))
                    indices.append((i, i + j))
        else:
            indices = []
            for i, x_i in enumerate(x):
                for j, y_j in enumerate(y):
                    if not_needed(i, j, x_i, y_j, False):
                        continue
                    x_list = np.vstack((x_list, x_i))
                    y_list = np.vstack((y_list, y_j))
                    indices.append((i, j))

        xy_list = np.hstack((x_list, y_list))

        if self._parameter_vector is not None:
            if self._parameters is None:
                raise ValueError(
                    "Parameters have to been set with assign_parameters or as initial parameters!"
                )
            kwargs = {"p": self._parameters}
        else:
            kwargs = {}

        if len(xy_list) == 0:
            kernel_entries = []
        else:
            # One batched call across the whole xy_list
            # instead of pennylane_execute_batched's own per-entry tape construction.
            probs = self._executor.probabilities(self._native_circuit_shots, x=xy_list, **kwargs)
            if not isinstance(probs, list):
                probs = [probs]
            kernel_entries = [pr.get(0, 0.0) for pr in probs]  # |0...0> probability

        kernel_matrix = np.ones((x.shape[0], y.shape[0]))
        if is_symmetric:
            for i, (col, row) in enumerate(indices):
                kernel_matrix[col, row] = kernel_entries[i]
                kernel_matrix[row, col] = kernel_entries[i]
        else:
            for i, (col, row) in enumerate(indices):
                kernel_matrix[col, row] = kernel_entries[i]

        return kernel_matrix

    def evaluate_kernel_sv(self, x, y):
        """
        Function to evaluate the kernel matrix with statevector simulator using PennyLane.

        Evaluates the kernel matrix using the statevectors, overlap is then
        classically calculated using vectorized matrix operations.

        Improvements:
        - Batches statevector evaluation: submits all samples in a single executor call
        - Vectorizes kernel matrix construction: uses matrix multiplication instead of
          nested loops for pairwise overlap calculation

        Args:
            x (np.ndarray): Vector of data for which the kernel matrix is evaluated
            y (np.ndarray): Vector of data for which the kernel matrix is evaluated
                            (can be similar to x)

        Returns:
            np.ndarray: Quantum kernel matrix as 2D numpy array.
        """
        shots = self._executor.shots
        self._executor.set_shots(None)
        try:
            is_symmetric = np.array_equal(x, y)
            x_inp, _ = adjust_features(x, self._num_features)
            y_inp, _ = adjust_features(y, self._num_features)

            if self._executor.quantum_framework in (
                "pennylane",
                "qulacs",
                "qiskit",
                "pauli_propagation",
            ):
                x_sv = self._batch_evaluate_statevectors(x_inp)
                if is_symmetric:
                    y_sv = x_sv
                else:
                    y_sv = self._batch_evaluate_statevectors(y_inp)
            else:
                raise RuntimeError(
                    "Quantum framework not supported for FidelityKernelStatevector: "
                    f"{self._executor.quantum_framework}"
                )
            return self._compute_kernel_matrix_vectorized(x_sv, y_sv, is_symmetric, shots)
        finally:
            self._executor.set_shots(shots)

    def _batch_evaluate_statevectors(self, x_inp: np.ndarray) -> np.ndarray:
        """
        Evaluate statevectors for a batch of input samples in a single call.

        This method submits all samples to the executor at once. Execution within
        the batch depends on the executor backend.

        When training parameters are used, they are passed as a scalar parameter
        and the batching applies only to the data features.

        Args:
            x_inp (np.ndarray): Batch of input samples, shape (n_samples, n_features)

        Returns:
            np.ndarray: Array of statevectors, shape (n_samples, 2^n_qubits)
        """
        if self._parameter_vector is not None:
            if self._parameters is None:
                raise ValueError(
                    "Parameters have to been set with assign_parameters or as initial parameters!"
                )
            # Pass training parameters as scalar, batch data as 2D array
            statevectors = self._executor.statevector(
                self._native_circuit, p=self._parameters, x=x_inp
            )
        else:
            # Batch execute all input samples at once
            statevectors = self._executor.statevector(self._native_circuit, x=x_inp)

        statevectors = np.asarray(statevectors)
        if statevectors.ndim == 1:
            statevectors = statevectors[np.newaxis, :]
        if statevectors.ndim != 2 or statevectors.shape[0] != len(x_inp):
            raise ValueError("Executor returned an unexpected statevector batch shape.")
        return statevectors

    def _compute_kernel_matrix_vectorized(
        self,
        x_sv: np.ndarray,
        y_sv: np.ndarray,
        is_symmetric: bool,
        shots: Union[int, None],
    ) -> np.ndarray:
        """
        Compute the fidelity kernel matrix using vectorized operations.

        Instead of computing pairwise overlaps in nested loops, this method
        uses matrix multiplication to compute all overlaps simultaneously:
            overlaps = x_sv.conj() @ y_sv.T
            kernel_matrix = np.abs(overlaps) ** 2

        Handles the evaluate_duplicates modes and shot-based sampling.

        Args:
            x_sv (np.ndarray): Batch of statevectors, shape (n_x, 2^n_qubits)
            y_sv (np.ndarray): Batch of statevectors, shape (n_y, 2^n_qubits)
            is_symmetric (bool): Whether x and y are identical (symmetric case)
            shots (int or None): Number of shots for sampling (None for exact)

        Returns:
            np.ndarray: Kernel matrix of shape (n_x, n_y)
        """
        kernel_matrix = np.abs(x_sv.conj() @ y_sv.T) ** 2
        skip_sampling = np.zeros(kernel_matrix.shape, dtype=bool)
        if self._evaluate_duplicates == "none":
            for i, state in enumerate(x_sv):
                skip_sampling[i] = np.all(y_sv == state, axis=1)
        elif self._evaluate_duplicates == "off_diagonal" and is_symmetric:
            np.fill_diagonal(skip_sampling, True)

        kernel_matrix[skip_sampling] = 1.0
        if shots is not None and shots > 0:
            sample_mask = ~skip_sampling
            if is_symmetric:
                sample_mask &= np.tril(np.ones(kernel_matrix.shape, dtype=bool))
            probabilities = np.clip(kernel_matrix[sample_mask], 0.0, 1.0)
            kernel_matrix[sample_mask] = (
                algorithm_globals.random.binomial(n=shots, p=probabilities) / shots
            )
            if is_symmetric:
                rows, cols = np.tril_indices_from(kernel_matrix, k=-1)
                kernel_matrix[cols, rows] = kernel_matrix[rows, cols]

        return kernel_matrix
