"""Tests for batched and vectorized fidelity kernel evaluation."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from squlearn.kernel.lowlevel_kernel.fidelity_kernel_statevector import (
    FidelityKernelStatevector,
)
from squlearn.util.data_preprocessing import adjust_features


def make_mock_executor(is_statevector=True, framework="pennylane", shots=None):
    """Create a minimal mock executor for testing."""
    exec_mock = MagicMock()
    exec_mock.is_statevector = is_statevector
    exec_mock.quantum_framework = framework
    exec_mock.shots = shots
    exec_mock.set_shots = MagicMock()
    return exec_mock


def make_mock_encoding_circuit(num_parameters=0):
    """Create a minimal mock encoding circuit."""
    enc = MagicMock()
    enc.num_parameters = num_parameters
    enc.get_circuit = MagicMock(return_value="dummy_circuit")
    return enc


class TestBatchedStatevectorEvaluation:
    """Tests for batched statevector evaluation."""

    def test_batch_evaluate_statevectors_single_sample(self):
        """Test batched evaluation with a single sample."""
        k = object.__new__(FidelityKernelStatevector)
        k._num_features = 2
        k._parameter_vector = None
        k._parameters = None
        k._native_circuit = "dummy_circuit"

        # Mock executor that returns a single statevector for a single input
        exec_mock = make_mock_executor()
        statevector_mock = np.array([1.0, 0.0, 0.0, 0.0])  # |00> state
        exec_mock.statevector.return_value = statevector_mock
        k._executor = exec_mock

        # Test input
        x_inp = np.array([[0.1, 0.2]])
        result = k._batch_evaluate_statevectors(x_inp)

        # Verify executor was called with batched input
        exec_mock.statevector.assert_called_once()
        call_kwargs = exec_mock.statevector.call_args[1]
        assert "x" in call_kwargs
        np.testing.assert_array_equal(call_kwargs["x"], x_inp)

        # Result should be wrapped as 2D array
        assert result.shape == (1, 4)
        np.testing.assert_array_equal(result[0], statevector_mock)

    def test_batch_evaluate_statevectors_multiple_samples(self):
        """Test batched evaluation with multiple samples."""
        k = object.__new__(FidelityKernelStatevector)
        k._num_features = 2
        k._parameter_vector = None
        k._parameters = None
        k._native_circuit = "dummy_circuit"

        # Mock executor that returns multiple statevectors
        exec_mock = make_mock_executor()
        statevectors_mock = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # |00> state
                [0.0, 1.0, 0.0, 0.0],  # |01> state
                [0.0, 0.0, 1.0, 0.0],  # |10> state
            ]
        )
        exec_mock.statevector.return_value = statevectors_mock
        k._executor = exec_mock

        # Test input with 3 samples
        x_inp = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        result = k._batch_evaluate_statevectors(x_inp)

        # Verify executor was called with batched input
        exec_mock.statevector.assert_called_once()
        call_kwargs = exec_mock.statevector.call_args[1]
        assert "x" in call_kwargs
        np.testing.assert_array_equal(call_kwargs["x"], x_inp)

        # Result should match the mock
        assert result.shape == (3, 4)
        np.testing.assert_array_equal(result, statevectors_mock)

    def test_batch_evaluate_with_trainable_parameters(self):
        """Test batched evaluation with trainable parameters."""
        k = object.__new__(FidelityKernelStatevector)
        k._num_features = 2
        k._parameter_vector = "param_vector"
        k._parameters = np.array([0.1, 0.2])
        k._native_circuit = "dummy_circuit"

        # Mock executor
        exec_mock = make_mock_executor()
        statevectors_mock = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        exec_mock.statevector.return_value = statevectors_mock
        k._executor = exec_mock

        # Test input
        x_inp = np.array([[0.1, 0.2], [0.3, 0.4]])
        result = k._batch_evaluate_statevectors(x_inp)

        # Verify executor was called with both parameters and batched input
        exec_mock.statevector.assert_called_once()
        call_kwargs = exec_mock.statevector.call_args[1]
        assert "x" in call_kwargs
        assert "p" in call_kwargs
        np.testing.assert_array_equal(call_kwargs["x"], x_inp)
        np.testing.assert_array_equal(call_kwargs["p"], k._parameters)

        # Result should match the mock
        assert result.shape == (2, 4)
        np.testing.assert_array_equal(result, statevectors_mock)

    def test_batch_evaluate_missing_parameters_raises(self):
        """Test that missing trainable parameters raise an error."""
        k = object.__new__(FidelityKernelStatevector)
        k._num_features = 2
        k._parameter_vector = "param_vector"
        k._parameters = None  # Parameters not assigned
        k._native_circuit = "dummy_circuit"

        exec_mock = make_mock_executor()
        k._executor = exec_mock

        x_inp = np.array([[0.1, 0.2]])

        with pytest.raises(ValueError, match="Parameters have to been set"):
            k._batch_evaluate_statevectors(x_inp)


class TestVectorizedKernelMatrixComputation:
    """Tests for vectorized kernel matrix computation."""

    def test_vectorized_kernel_matrix_all_duplicates(self):
        """Test vectorized kernel matrix with 'all' duplicate mode."""
        k = object.__new__(FidelityKernelStatevector)
        k._evaluate_duplicates = "all"

        # Create simple statevectors
        x_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        y_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )

        result = k._compute_kernel_matrix_vectorized(x_sv, y_sv, is_symmetric=False, shots=None)

        # Expected: identity matrix (orthogonal states)
        expected = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_vectorized_kernel_matrix_symmetric(self):
        """Test vectorized kernel matrix with symmetric inputs."""
        k = object.__new__(FidelityKernelStatevector)
        k._evaluate_duplicates = "all"

        # Create simple statevectors
        x_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )

        result = k._compute_kernel_matrix_vectorized(x_sv, x_sv, is_symmetric=True, shots=None)

        # Result should be symmetric
        np.testing.assert_array_almost_equal(result, result.T)
        # Diagonal should be 1.0
        np.testing.assert_array_almost_equal(np.diag(result), np.ones(2))

    def test_vectorized_kernel_matrix_off_diagonal_mode(self):
        """Test vectorized kernel matrix with off_diagonal mode."""
        k = object.__new__(FidelityKernelStatevector)
        k._evaluate_duplicates = "off_diagonal"

        # Create statevectors
        x_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )

        # Compute non-symmetric kernel first
        result = k._compute_kernel_matrix_vectorized(x_sv, x_sv, is_symmetric=True, shots=None)

        # Diagonal should be 1.0
        np.testing.assert_array_almost_equal(np.diag(result), np.ones(2))

    def test_vectorized_kernel_matrix_none_duplicates(self):
        """Test vectorized kernel matrix with 'none' duplicate mode."""
        k = object.__new__(FidelityKernelStatevector)
        k._evaluate_duplicates = "none"

        # Create statevectors
        x_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )

        result = k._compute_kernel_matrix_vectorized(x_sv, x_sv, is_symmetric=True, shots=None)

        # Diagonal should be 1.0 (identical samples)
        np.testing.assert_array_almost_equal(np.diag(result), np.ones(2))

    def test_vectorized_kernel_matrix_with_shots(self):
        """Test vectorized kernel matrix with shot-based sampling."""
        k = object.__new__(FidelityKernelStatevector)
        k._evaluate_duplicates = "all"

        # Create simple statevectors
        x_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # |00> with probability 1.0
            ]
        )
        y_sv = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # |00>
            ]
        )

        # With shots, the result should be sampled from binomial distribution
        # For this test, we just check that it doesn't raise and returns correct shape
        with patch(
            "squlearn.kernel.lowlevel_kernel.fidelity_kernel_statevector.algorithm_globals"
        ) as mock_globals:
            mock_globals.random.binomial.return_value = np.array([950])
            result = k._compute_kernel_matrix_vectorized(
                x_sv, y_sv, is_symmetric=False, shots=1000
            )
            np.testing.assert_array_equal(result, [[0.95]])
            mock_globals.random.binomial.assert_called_once()


class TestBatchedKernelEvaluation:
    """Integration tests for batched kernel evaluation."""

    def test_evaluate_kernel_sv_batched(self):
        """Test that evaluate_kernel_sv uses batching."""
        k = object.__new__(FidelityKernelStatevector)
        k._num_features = 2
        k._evaluate_duplicates = "all"
        k._parameter_vector = None
        k._parameters = None
        k._native_circuit = "dummy_circuit"

        # Create mock executor
        exec_mock = make_mock_executor(is_statevector=True)
        exec_mock.shots = None

        # Mock statevector batching
        x_sv_mock = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        exec_mock.statevector.return_value = x_sv_mock
        k._executor = exec_mock

        # Test inputs
        x = np.array([[0.1, 0.2], [0.3, 0.4]])
        y = np.array([[0.1, 0.2], [0.3, 0.4]])

        result = k.evaluate_kernel_sv(x, y)

        # Verify batching was used (single call to statevector with batched input)
        assert exec_mock.statevector.call_count == 1
        call_kwargs = exec_mock.statevector.call_args[1]
        assert "x" in call_kwargs
        # Should be batched input
        assert call_kwargs["x"].shape[0] == 2

        # Result should be a kernel matrix
        assert result.shape == (2, 2)

    def test_evaluate_kernel_sv_different_x_y(self):
        """Test batched evaluation with different x and y."""
        k = object.__new__(FidelityKernelStatevector)
        k._num_features = 2
        k._evaluate_duplicates = "all"
        k._parameter_vector = None
        k._parameters = None
        k._native_circuit = "dummy_circuit"

        # Create mock executor
        exec_mock = make_mock_executor(is_statevector=True)
        exec_mock.shots = None

        # Mock separate statevector batches
        def mock_statevector(circuit, x=None):
            if x.shape[0] == 2:
                # x samples
                return np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                    ]
                )
            else:
                # y samples
                return np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ]
                )

        exec_mock.statevector.side_effect = mock_statevector
        k._executor = exec_mock

        # Different x and y
        x = np.array([[0.1, 0.2], [0.3, 0.4]])
        y = np.array([[0.5, 0.6], [0.7, 0.8], [0.9, 1.0]])

        result = k.evaluate_kernel_sv(x, y)

        # Result should be (2, 3) kernel matrix
        assert result.shape == (2, 3)
        # Verify batching was used (two calls: one for x, one for y)
        assert exec_mock.statevector.call_count == 2


def test_complex_overlaps_match_individual_fidelities():
    kernel = object.__new__(FidelityKernelStatevector)
    kernel._evaluate_duplicates = "all"
    x = np.array([[1, 1j], [1, -1j]], dtype=complex) / np.sqrt(2)
    y = np.array([[1, 1j], [1, 0]], dtype=complex)
    y[0] /= np.sqrt(2)
    expected = np.array([[abs(np.vdot(a, b)) ** 2 for b in y] for a in x])
    np.testing.assert_allclose(
        kernel._compute_kernel_matrix_vectorized(x, y, False, None), expected, atol=1e-12
    )


def test_duplicate_mode_none_checks_actual_statevectors():
    kernel = object.__new__(FidelityKernelStatevector)
    kernel._evaluate_duplicates = "none"
    x = np.array([[1.0, 0.0], [1.0, 0.0]])
    y = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = kernel._compute_kernel_matrix_vectorized(x, y, False, 10)
    np.testing.assert_array_equal(result, [[0.0, 1.0], [0.0, 1.0]])


def test_symmetric_shots_sample_each_pair_once():
    kernel = object.__new__(FidelityKernelStatevector)
    kernel._evaluate_duplicates = "off_diagonal"
    states = np.array([[1.0, 0.0], [1 / np.sqrt(2), 1 / np.sqrt(2)]])
    with patch(
        "squlearn.kernel.lowlevel_kernel.fidelity_kernel_statevector.algorithm_globals"
    ) as globals_mock:
        globals_mock.random.binomial.return_value = np.array([3])
        result = kernel._compute_kernel_matrix_vectorized(states, states, True, 10)
    np.testing.assert_array_equal(result, [[1.0, 0.3], [0.3, 1.0]])
    assert globals_mock.random.binomial.call_args.kwargs["p"].shape == (1,)


def test_single_shot_samples_the_overlap():
    kernel = object.__new__(FidelityKernelStatevector)
    kernel._evaluate_duplicates = "all"
    x = np.array([[1.0, 0.0]])
    y = np.array([[1 / np.sqrt(2), 1 / np.sqrt(2)]])
    with patch(
        "squlearn.kernel.lowlevel_kernel.fidelity_kernel_statevector.algorithm_globals"
    ) as globals_mock:
        globals_mock.random.binomial.return_value = np.array([0])
        result = kernel._compute_kernel_matrix_vectorized(x, y, False, 1)
    np.testing.assert_array_equal(result, [[0.0]])
    globals_mock.random.binomial.assert_called_once()


def test_qiskit_default_fidelity_keeps_qiskit_ml_kernel():
    from qiskit_machine_learning.kernels import TrainableFidelityStatevectorKernel
    from squlearn.encoding_circuit import ChebyshevPQC
    from squlearn.kernel import FidelityKernel
    from squlearn.util import Executor

    circuit = ChebyshevPQC(num_qubits=2, num_features=2, num_layers=1)
    kernel = FidelityKernel(circuit, Executor("qiskit"))
    kernel.evaluate(np.array([[0.1, 0.2], [0.3, 0.4]]))
    assert isinstance(kernel._quantum_kernel, TrainableFidelityStatevectorKernel)


def test_fidelity_matrices_match_across_statevector_backends():
    from squlearn.encoding_circuit import ChebyshevPQC
    from squlearn.kernel import FidelityKernel
    from squlearn.util import Executor

    circuit = ChebyshevPQC(num_qubits=2, num_features=2, num_layers=1)
    x = np.array([[0.1, 0.2], [0.3, 0.4], [0.8, 0.6]])
    y = np.array([[0.4, 0.7], [0.1, 0.2]])
    expected = FidelityKernel(circuit, Executor("qiskit"), parameter_seed=5).evaluate(x, y)
    for backend in ("pennylane", "qulacs", "pauli_propagation"):
        result = FidelityKernel(circuit, Executor(backend), parameter_seed=5).evaluate(x, y)
        np.testing.assert_allclose(result, expected, atol=1e-10)


def test_shots_restored_when_batch_execution_fails():
    kernel = object.__new__(FidelityKernelStatevector)
    kernel._num_features = 1
    kernel._parameter_vector = None
    kernel._native_circuit = "circ"
    kernel._executor = make_mock_executor(shots=100)
    kernel._executor.statevector.side_effect = RuntimeError("execution failed")
    with pytest.raises(RuntimeError, match="execution failed"):
        kernel.evaluate_kernel_sv(np.array([[0.1]]), np.array([[0.1]]))
    assert kernel._executor.set_shots.call_args_list[-1].args == (100,)


@pytest.mark.parametrize("framework", ["pennylane", "qulacs", "qiskit", "pauli_propagation"])
def test_real_executor_batched_fidelity_matches_individual_statevectors(framework):
    from squlearn.encoding_circuit import ChebyshevPQC
    from squlearn.util import Executor

    executor = Executor(framework)
    circuit = ChebyshevPQC(num_qubits=2, num_features=2, num_layers=1)
    kernel = FidelityKernelStatevector(
        circuit, executor, num_features=2, evaluate_duplicates="all"
    )
    if kernel.num_parameters:
        kernel.assign_training_parameters(np.linspace(0.1, 0.5, kernel.num_parameters))
    x = np.array([[0.1, 0.2], [0.3, 0.4], [0.8, 0.6]])
    y = np.array([[0.4, 0.7], [0.1, 0.2]])
    kwargs = {"p": kernel._parameters} if kernel._parameter_vector is not None else {}
    x_sv = [executor.statevector(kernel._native_circuit, x=row, **kwargs) for row in x]
    y_sv = [executor.statevector(kernel._native_circuit, x=row, **kwargs) for row in y]
    expected = np.array([[abs(np.vdot(a, b)) ** 2 for b in y_sv] for a in x_sv])
    np.testing.assert_allclose(kernel.evaluate(x, y), expected, atol=1e-10)


@pytest.mark.parametrize(
    "framework,module",
    [
        ("qulacs", "qc_executor.qulacs.qulacs_executor"),
        ("pennylane", "qc_executor.pennylane.pennylane_executor"),
        ("qiskit", "qc_executor.qiskit.qiskit_executor"),
        ("pauli_propagation", "qc_executor.pauli_propagation.pauli_propagation_executor"),
    ],
)
def test_kernel_batch_uses_parallel_executor(framework, module):
    from concurrent.futures import ProcessPoolExecutor
    from squlearn.encoding_circuit import ChebyshevPQC
    from squlearn.kernel import FidelityKernel
    from squlearn.util import Executor

    executor = Executor(framework, n_jobs=2)
    circuit = ChebyshevPQC(num_qubits=2, num_features=2, num_layers=1)
    kernel = FidelityKernel(circuit, executor, parameter_seed=5)
    x = np.linspace(0.1, 0.8, 32).reshape(16, 2)
    serial_kernel = FidelityKernel(circuit, Executor(framework), parameter_seed=5)
    expected = serial_kernel.evaluate(x)
    with patch(f"{module}.ProcessPoolExecutor", wraps=ProcessPoolExecutor) as pool:
        result = kernel.evaluate(x)
    assert pool.call_count == 1
    assert pool.call_args.kwargs["max_workers"] == 2
    np.testing.assert_allclose(result, expected, atol=1e-10)
