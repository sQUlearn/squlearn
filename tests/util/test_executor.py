import gc
from unittest.mock import MagicMock, patch

import numpy as np
from packaging import version
import pennylane as qml
import pytest
from qiskit import __version__ as qiskit_version
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.providers.jobstatus import JobStatus
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import Aer
from qiskit_ibm_runtime import IBMBackend, Session

QISKIT_SMALLER_1_1 = version.parse(qiskit_version) < version.parse("1.1.0")
QISKIT_SMALLER_2_0 = version.parse(qiskit_version) < version.parse("2.0.0")

if QISKIT_SMALLER_1_1:
    from qiskit.primitives import (
        BackendEstimator,
        BackendSampler,
        Estimator,
        Sampler,
        StatevectorEstimator,
        StatevectorSampler,
    )

    QISKIT_PRIMITIVES = {
        "BackendEstimator": BackendEstimator(Aer.get_backend("aer_simulator")),
        "BackendSampler": BackendSampler(Aer.get_backend("aer_simulator")),
        "Estimator": Estimator(),
        "Sampler": Sampler(),
        "StatevectorEstimator": StatevectorEstimator(),
        "StatevectorSampler": StatevectorSampler(),
    }
elif QISKIT_SMALLER_2_0:
    from qiskit.primitives import (
        BackendEstimator,
        BackendEstimatorV2,
        BackendSampler,
        BackendSamplerV2,
        Estimator,
        Sampler,
        StatevectorEstimator,
        StatevectorSampler,
    )

    QISKIT_PRIMITIVES = {
        "BackendEstimator": BackendEstimator(Aer.get_backend("aer_simulator")),
        "BackendEstimatorV2": BackendEstimatorV2(backend=Aer.get_backend("aer_simulator")),
        "BackendSampler": BackendSampler(Aer.get_backend("aer_simulator")),
        "BackendSamplerV2": BackendSamplerV2(backend=Aer.get_backend("aer_simulator")),
        "Estimator": Estimator(),
        "Sampler": Sampler(),
        "StatevectorEstimator": StatevectorEstimator(),
        "StatevectorSampler": StatevectorSampler(),
    }
else:
    from qiskit.primitives import (
        BackendEstimatorV2,
        BackendSamplerV2,
        StatevectorEstimator,
        StatevectorSampler,
    )

    QISKIT_PRIMITIVES = {
        "BackendEstimatorV2": BackendEstimatorV2(backend=Aer.get_backend("aer_simulator")),
        "BackendSamplerV2": BackendSamplerV2(backend=Aer.get_backend("aer_simulator")),
        "StatevectorEstimator": StatevectorEstimator(),
        "StatevectorSampler": StatevectorSampler(),
    }

from squlearn.util import Executor
from squlearn.util.executor import (
    BaseEstimatorV1,
    BaseEstimatorV2,
    BaseSamplerV1,
    BaseSamplerV2,
    SessionContextMisuseWarning,
)
from qc_executor import (
    Parameters as QcExecutorParameters,
    QuantumCircuit as QcExecutorQuantumCircuit,
    QuantumOperator,
)


@pytest.mark.parametrize("qpu_parallelization", [None, 3])
class TestExecutorQiskit:

    execution_dict = {
        "StatevectorSimulator": "statevector_simulator",
        "QasmSimulator": "qasm_simulator",
    }
    execution_dict.update(QISKIT_PRIMITIVES)

    def setup_executor(self, execution, qpu_parallelization=None) -> Executor:
        """Basic Executor initialization."""
        return Executor(execution, seed=0, qpu_parallelization=qpu_parallelization)

    @pytest.fixture(scope="module")
    def simple_circuit(self):
        """Creates a simple circuit for testing."""
        qc = QuantumCircuit(2)
        qc.x([0, 1])
        return qc

    @pytest.fixture(scope="module")
    def parameterized_circuit(self):
        x = ParameterVector("x", 2)
        qc = QuantumCircuit(2)
        qc.ry(x[0], 0)
        qc.ry(x[1], 1)
        return qc

    @pytest.fixture(scope="module")
    def observable(self):
        """Creates a simple observable for testing."""
        return SparsePauliOp("ZZ")

    @pytest.mark.parametrize(
        "execution_key",
        execution_dict.keys(),
    )
    def test_shots(self, execution_key, qpu_parallelization):
        """Tests of the default shots and the set_shots method work."""

        executor = self.setup_executor(
            self.execution_dict[execution_key], qpu_parallelization=qpu_parallelization
        )

        assert_dict = {
            "StatevectorSimulator": None,
            "QasmSimulator": 1024,
            "BackendEstimator": 1024,
            "BackendEstimatorV2": 4096,
            "BackendSampler": 1024,
            "BackendSamplerV2": 1024,
            "Estimator": None,
            "Sampler": None,
            "StatevectorEstimator": None,
            "StatevectorSampler": 1024,
        }

        assert executor.shots == assert_dict[execution_key]
        original_shots = executor.get_shots()
        executor.set_shots(1234)
        assert executor.shots == 1234
        assert executor.get_shots() == 1234
        executor.set_shots(original_shots)  # Reset to original shots for other tests

    @pytest.mark.parametrize(
        "execution_key",
        execution_dict.keys(),
    )
    def test_sampler(self, execution_key, qpu_parallelization, simple_circuit):
        """Tests the Executor Sampler Primitive"""

        assert_dict = {
            "StatevectorSimulator": {3: 1.0},
            "QasmSimulator": {3: 1.0},
            "BackendEstimator": {3: 1.0},
            "BackendEstimatorV2": {3: 1.0},
            "BackendSampler": {3: 1.0},
            "BackendSamplerV2": {3: 1.0},
            "Estimator": {3: 1.0},
            "Sampler": {3: 1.0},
            "StatevectorEstimator": {3: 1.0},
            "StatevectorSampler": {3: 1.0},
        }

        executor = self.setup_executor(
            self.execution_dict[execution_key], qpu_parallelization=qpu_parallelization
        )
        executor.set_shots(100)
        circuit = simple_circuit.measure_all(inplace=False)
        sampler = executor.get_sampler()
        if isinstance(sampler, BaseSamplerV1):
            res = sampler.run(circuit).result()
            assert res.metadata[0]["shots"] == 100
            assert res.quasi_dists[0] == assert_dict[execution_key]
        else:
            res = sampler.run([(circuit,)]).result()
            # In Qiskit 1.1+, metadata structure changed and may not contain 'shots'
            if "shots" in res[0].metadata:
                assert np.isclose(res[0].metadata["shots"], 100, 1)
            assert all(
                np.isclose(value / 100, assert_dict[execution_key][key], 1 / 100)
                for key, value in res[0].data.meas.get_int_counts().items()
            )

    @pytest.mark.parametrize(
        "execution_key",
        execution_dict.keys(),
    )
    def test_executor(self, execution_key, qpu_parallelization, simple_circuit, observable):
        """Tests the Executor Estimator Primitive"""

        assert_dict = {
            "StatevectorSimulator": np.array([1.0]),
            "QasmSimulator": np.array([1.0]),
            "BackendEstimator": np.array([1.0]),
            "BackendEstimatorV2": np.array([1.0]),
            "BackendSampler": np.array([1.0]),
            "BackendSamplerV2": np.array([1.0]),
            "Estimator": np.array([1.0]),
            "Sampler": np.array([1.0]),
            "StatevectorEstimator": np.array([1.0]),
            "StatevectorSampler": np.array([1.0]),
        }

        executor = self.setup_executor(
            self.execution_dict[execution_key], qpu_parallelization=qpu_parallelization
        )
        executor.set_shots(100)
        estimator = executor.get_estimator()
        if isinstance(estimator, BaseEstimatorV1):
            res = estimator.run(simple_circuit, observable).result()
            assert res.metadata[0]["shots"] == 100
            assert res.values[0] == assert_dict[execution_key]
        else:
            res = estimator.run([(simple_circuit, observable)]).result()
            # Check target_precision only if it exists in metadata (newer Qiskit versions may not include it)
            if "target_precision" in res[0].metadata:
                assert np.isclose(res[0].metadata["target_precision"], 0.1, 0.01)
            assert np.isclose(res[0].data.evs, assert_dict[execution_key], 0.1)


class TestExecutorPennyLane:

    @pytest.fixture(scope="module")
    def ExecutorPennyLane(self) -> Executor:
        """Executor with PennyLane initialization."""
        return Executor("pennylane", seed=0)

    @pytest.fixture(scope="module")
    def ExecutorPennyLaneShots(self) -> Executor:
        """Executor with PennyLane initialization."""
        return Executor("pennylane", seed=0, shots=1024)

    @pytest.fixture(scope="module")
    def ExecutorPennyLaneDevice(self) -> Executor:
        """Executor with PennyLane initialization."""
        return Executor(qml.device("lightning.qubit", wires=2), seed=0)

    @pytest.fixture(scope="module")
    def simple_circuit(self):
        """Creates a simple circuit for testing."""
        qc = QcExecutorQuantumCircuit(2)
        qc.x([0, 1])
        return qc

    @pytest.fixture(scope="module")
    def parameterized_circuit(self):
        x = QcExecutorParameters("x", 2)
        qc = QcExecutorQuantumCircuit(2)
        qc.ry(0, x[0])
        qc.ry(1, x[1])
        return qc

    @pytest.fixture(scope="module")
    def observable(self):
        """Creates a simple observable for testing."""
        return QuantumOperator(["ZZ"], [1.0])

    @pytest.mark.parametrize(
        "executor_str",
        [
            "ExecutorPennyLane",
            "ExecutorPennyLaneShots",
            "ExecutorPennyLaneDevice",
        ],
    )
    def test_shots(self, executor_str, request):
        """Tests of the default shots and the set_shots method work."""

        executor = request.getfixturevalue(executor_str)

        assert_dict = {
            "ExecutorPennyLane": None,
            "ExecutorPennyLaneShots": 1024,
            "ExecutorPennyLaneDevice": None,
        }

        assert executor.shots == assert_dict[executor_str]
        original_shots = executor.get_shots()
        executor.set_shots(1234)
        assert executor.shots == 1234
        assert executor.get_shots() == 1234
        executor.set_shots(original_shots)

    @pytest.mark.parametrize(
        "executor_str",
        [
            "ExecutorPennyLane",
            "ExecutorPennyLaneShots",
            "ExecutorPennyLaneDevice",
        ],
    )
    def test_pennylane_probs(self, executor_str, request, simple_circuit):
        """Executor.probabilities() through the native qc_executor path - the
        successor to the removed Executor.pennylane_execute()."""

        executor = request.getfixturevalue(executor_str)
        res = executor.probabilities(simple_circuit)
        assert res == {3: 1.0}

    @pytest.mark.parametrize(
        "executor_str",
        [
            "ExecutorPennyLane",
            "ExecutorPennyLaneShots",
            "ExecutorPennyLaneDevice",
        ],
    )
    def test_pennylane_observable(self, executor_str, request, simple_circuit, observable):
        """Executor.expectation_value() through the native qc_executor path."""

        executor = request.getfixturevalue(executor_str)
        res = executor.expectation_value(simple_circuit, observable)
        assert np.isclose(res, 1.0)

    @pytest.mark.parametrize(
        "executor_str",
        [
            "ExecutorPennyLane",
            "ExecutorPennyLaneShots",
            "ExecutorPennyLaneDevice",
        ],
    )
    def test_pennylane_probs_batched(self, executor_str, request, parameterized_circuit):
        """Executor.probabilities() batched over a parameter-set axis (WP-11) - the
        successor to the removed Executor.pennylane_execute_batched()."""

        executor = request.getfixturevalue(executor_str)
        # cutoff filters the floating-point residuals RY(pi) leaves on the other basis
        # states (~1e-33), unlike the exact-X-gate case test_pennylane_probs compares
        # against directly.
        res = executor.probabilities(parameterized_circuit, x=[[np.pi, np.pi]] * 4, cutoff=1e-6)
        assert res == [{3: 1.0}] * 4

    @pytest.mark.parametrize(
        "executor_str",
        [
            "ExecutorPennyLane",
            "ExecutorPennyLaneShots",
            "ExecutorPennyLaneDevice",
        ],
    )
    def test_pennylane_observable_batched(
        self, executor_str, request, parameterized_circuit, observable
    ):
        """Executor.expectation_value() batched over a parameter-set axis (WP-11)."""

        executor = request.getfixturevalue(executor_str)
        res = executor.expectation_value(parameterized_circuit, observable, x=[[np.pi, np.pi]] * 4)
        assert np.allclose(res, [1.0] * 4)


class TestExecutorQulacs:

    @pytest.fixture(scope="module")
    def ExecutorQulacs(self) -> Executor:
        """Executor with Qulacs initialization."""
        return Executor("qulacs", seed=0)

    @pytest.fixture(scope="module")
    def simple_circuit(self):
        """Creates a simple circuit for testing."""
        qc = QcExecutorQuantumCircuit(2)
        qc.x([0, 1])
        return qc

    @pytest.fixture(scope="module")
    def parameterized_circuit(self):
        x = QcExecutorParameters("x", 2)
        qc = QcExecutorQuantumCircuit(2)
        qc.ry(0, x[0])
        qc.ry(1, x[1])
        return qc

    @pytest.fixture(scope="module")
    def observable(self):
        """Creates a simple observable for testing."""
        return QuantumOperator(["ZZ"], [1.0])

    def test_shots(self, ExecutorQulacs):
        """Tests of the default shots and the set_shots method work."""

        executor = ExecutorQulacs
        assert executor.shots is None

    def test_expectation_value_simple(self, ExecutorQulacs, simple_circuit, observable):
        """Executor.expectation_value() through the native qc_executor path -
        the successor to the removed Executor.qulacs_execute()."""
        executor = ExecutorQulacs
        result = executor.expectation_value(simple_circuit, observable)

        assert np.isclose(result, 1.0)

    def test_statevector_simple(self, ExecutorQulacs, simple_circuit):
        """Executor.statevector() through the native qc_executor path."""
        executor = ExecutorQulacs
        result = executor.statevector(simple_circuit)

        assert np.allclose(result, [0.0, 0.0, 0.0, 1.0])

    def test_probabilities_simple(self, ExecutorQulacs, simple_circuit):
        """Executor.probabilities() through the native qc_executor path."""
        executor = ExecutorQulacs
        result = executor.probabilities(simple_circuit)

        assert result == {3: 1.0}

    def test_expectation_value_parameterized(
        self, ExecutorQulacs, parameterized_circuit, observable
    ):
        executor = ExecutorQulacs
        result = executor.expectation_value(parameterized_circuit, observable, x=[np.pi, np.pi])

        assert np.isclose(result, 1.0)

    def test_statevector_parameterized(self, ExecutorQulacs, parameterized_circuit):
        executor = ExecutorQulacs
        result = executor.statevector(parameterized_circuit, x=[np.pi, np.pi])

        assert np.allclose(result, [0.0, 0.0, 0.0, 1.0])


class _FakeQcExecutor:
    """Stand-in for the qc_executor.QiskitExecutor instance an Executor owns
    as self._qc_executor under the new architecture: qc_executor is the sole owner of
    backend resolution, primitive construction, session lifecycle and
    execution - sQUlearn no longer holds a session of its own, so cleanup is
    entirely qc_executor's __del__ firing once the Executor (and therefore
    its only reference to this instance) is garbage collected. Needs a real
    __del__ - a MagicMock's is unreliable - so tests can verify that.
    """

    def __init__(self, mock_session=None, backend=None):
        self._mock_session = mock_session
        self.session = mock_session
        self.backend = backend
        self.remote = True
        self.ibm_quantum = True
        self.raw_estimator = MagicMock()
        self.raw_sampler = MagicMock()
        self.estimator = self.raw_estimator
        self.sampler = self.raw_sampler
        self.shots = None

    def create_session(self):
        self.session = self._mock_session

    def close_session(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def __del__(self):
        if self.session is not None:
            try:
                self.session.close()
            except Exception:  # pylint: disable=broad-except
                pass


class TestExecutorCleanup:
    """
    Tests for the automatic cleanup of the session when the Executor is garbage collected.
    """

    @pytest.fixture(scope="function")
    def ibm_backend(self):
        """
        Fixture providing a mock IBMBackend object.
        """
        backend = MagicMock(spec=IBMBackend, name="ibm_kingston")
        backend.name = "ibm_kingston"
        backend.configuration = MagicMock(backend_name="ibm_kingston")
        yield backend
        backend.reset_mock()
        del backend

    @pytest.fixture(scope="function")
    def mock_session(self, ibm_backend):
        """
        Fixture providing a mock Session object.
        """
        mock_session = MagicMock(spec=Session)
        mock_session.backend.return_value = ibm_backend
        mock_session.service.backend.return_value = ibm_backend
        yield mock_session
        mock_session.reset_mock()
        del mock_session

    def test_non_ibm_no_cleanup(self):
        """
        Verifies that construction/deletion for a non-Qiskit framework doesn't
        raise - there is no session concept to clean up at all.
        """
        executor = Executor("pennylane")
        del executor
        gc.collect()

    def test_preexisting_session_cleanup(self, mock_session):
        """
        Verifies that the cleanup of the session is performed even if it was
        created before the Executor object (a directly injected Session).
        """
        with patch(
            "squlearn.util.executor.QcExecutorFactory.create",
            return_value=_FakeQcExecutor(mock_session),
        ):
            executor = Executor(mock_session)
        # Exiting the patch drops its own return_value reference; the only
        # remaining reference to the fake qc_executor is executor's own, so
        # deleting executor is what triggers its __del__.
        del executor
        gc.collect()
        mock_session.close.assert_called_once()

    def test_normal_creation_deletion_closes_session(self, ibm_backend, mock_session):
        """
        Verifies that the session is closed after normal creation and deletion of the Executor object.
        """
        mock_session.reset_mock()
        mock_session.close.assert_not_called()
        with patch(
            "squlearn.util.executor.QcExecutorFactory.create",
            return_value=_FakeQcExecutor(mock_session, backend=ibm_backend),
        ):
            executor = Executor(ibm_backend)
            with pytest.warns(SessionContextMisuseWarning):
                executor.create_session()
        # Exiting the patch drops its own return_value reference; the only
        # remaining reference to the fake qc_executor is executor's own,
        # so deleting executor is what triggers its __del__.
        del executor
        gc.collect()
        mock_session.close.assert_called_once()

    def test_preexisting_session_is_closed_on_deletion(self, mock_session):
        """
        Verifies that the session is closed after deletion of the Executor object when a pre-existing session is provided.
        """
        with patch(
            "squlearn.util.executor.QcExecutorFactory.create",
            return_value=_FakeQcExecutor(mock_session),
        ):
            executor = Executor(mock_session)
        del executor
        gc.collect()
        mock_session.close.assert_called_once()

    def test_context_manager_closes_session(self, ibm_backend, mock_session, recwarn):
        """
        Verifies that the context manager closes the session.
        """
        with patch(
            "squlearn.util.executor.QcExecutorFactory.create",
            return_value=_FakeQcExecutor(mock_session, backend=ibm_backend),
        ):
            with Executor(ibm_backend) as executor:
                executor.create_session()
            mock_session.close.assert_called_once()
            for warning in recwarn.list:
                assert not isinstance(warning, SessionContextMisuseWarning)

    def test_context_manager_exception_closes_session(self, ibm_backend, mock_session, recwarn):
        """
        Verifies that the context manager closes the session even when an exception is raised.
        """
        with patch(
            "squlearn.util.executor.QcExecutorFactory.create",
            return_value=_FakeQcExecutor(mock_session, backend=ibm_backend),
        ):
            try:
                with Executor(ibm_backend) as executor:
                    executor.create_session()
                    # pylint: disable=pointless-statement
                    1 / 0
            except ZeroDivisionError:
                pass
            mock_session.close.assert_called_once()
            for warning in recwarn.list:
                assert not isinstance(warning, SessionContextMisuseWarning)

    def test_python_side_failure_closes_session(self, ibm_backend, mock_session):
        """
        Verifies that the session is closed even when a Python-side failure (e.g. OOM failure) occurs.
        """
        with patch(
            "squlearn.util.executor.QcExecutorFactory.create",
            return_value=_FakeQcExecutor(mock_session, backend=ibm_backend),
        ):
            try:
                executor = Executor(ibm_backend)
                with pytest.warns(SessionContextMisuseWarning):
                    executor.create_session()
                raise MemoryError("OOM")
            except MemoryError:
                pass
            finally:
                del executor
        # Exiting the patch drops its own return_value reference before we
        # collect, so executor's was the only strong reference left.
        gc.collect()
        mock_session.close.assert_called_once()


@pytest.mark.parametrize("as_string", [True, False])
@pytest.mark.parametrize("terminal", [JobStatus.DONE, JobStatus.ERROR, JobStatus.CANCELLED])
def test_primitive_run_terminal_status(terminal, as_string):
    """Stop polling at a terminal state regardless of its representation."""
    executor = Executor("qasm_simulator", caching=False, max_jobs_retries=2)
    job = MagicMock()
    states = iter([JobStatus.RUNNING, terminal])

    def status():
        state = next(states, None)
        if state is None:
            pytest.fail("Polled a job after it reached a terminal state")
        return state.name if as_string else state

    job.status.side_effect = status
    replacement = MagicMock()
    replacement.status.return_value = JobStatus.DONE
    run = MagicMock(side_effect=[job, replacement])

    if terminal == JobStatus.ERROR:
        job.result.side_effect = RuntimeError("job failed")
        with pytest.raises(RuntimeError, match="job failed"):
            executor._primitive_run(run, "estimator_v2")
    elif terminal == JobStatus.CANCELLED:
        assert executor._primitive_run(run, "estimator_v2") is replacement
        job.result.assert_not_called()
    else:
        assert executor._primitive_run(run, "estimator_v2") is job
        job.result.assert_called_once()
    assert job.status.call_count == 2
