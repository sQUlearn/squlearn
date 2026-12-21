"""Fidelity Quantum Kernel class"""

import warnings
from typing import Union
import numpy as np

from qiskit_machine_learning.kernels import (
    FidelityQuantumKernel,
    FidelityStatevectorKernel,
    TrainableFidelityQuantumKernel,
    TrainableFidelityStatevectorKernel,
)
from qiskit_algorithms.state_fidelities import ComputeUncompute

from qc_executor.parameters import Parameters

from .kernel_matrix_base import KernelMatrixBase
from ...encoding_circuit.encoding_circuit_base import EncodingCircuitBase
from ...util.executor import BaseSamplerV2, Executor
from ...util.data_preprocessing import convert_to_float64, extract_num_features

from .fidelity_kernel_expectation_value import FidelityKernelExpectationValue
from .fidelity_kernel_statevector import FidelityKernelStatevector


def _training_parameters(qiskit_circuit) -> list:
    """Return the trainable ("p") parameters of a converted encoding circuit.

    Ordered by the index inside the vector rather than by the circuit's own
    parameter order, which sorts plain Qiskit ``Parameter`` objects
    lexicographically and would place ``p[10]`` before ``p[2]``.

    Args:
        qiskit_circuit (QuantumCircuit): The Qiskit circuit to read from.

    Returns:
        The ``p[i]`` parameter objects of the circuit, in index order.
    """
    return sorted(
        (prm for prm in qiskit_circuit.parameters if prm.name.startswith("p[")),
        key=lambda prm: int(prm.name.split("[")[1].rstrip("]")),
    )


class FidelityKernel(KernelMatrixBase):
    r"""
    Fidelity Quantum Kernel.

    The Fidelity Quantum Kernel is a based on the overlap of the quantum states.
    These quantum states
    can be defined by a parameterized quantum circuit. The Fidelity Quantum Kernel is defined as:

    .. math::

        K(x,y) = |\langle \phi(x) | \phi(y) \rangle|^2

    This class wraps to the respective Quantum Kernel implementations from `Qiskit Machine Learning
    <https://qiskit.org/ecosystem/machine-learning/apidocs/qiskit_machine_learning.kernels.html>`_.
    Depending on the choice of the backend and the choice of trainable parameters, the appropriate
    Quantum Kernel implementation is chosen.

    Args:
        encoding_circuit (EncodingCircuitBase): PQC encoding circuit.
        executor (Executor): Executor object.
        evaluate_duplicates (str), default='off_diagonal':
            Option for evaluating duplicates ('all', 'off_diagonal', 'none').
        mit_depol_noise (Union[str, None]), default=None:
            Option for mitigating depolarizing noise (``"msplit"`` or ``"mmean"``) after
            Ref. [4]. Only meaningful for
            FQKs computed on a real backend.
        initial_parameters (Union[np.ndarray, None], default=None):
            Initial parameters for the encoding circuit.
        parameter_seed (Union[int, None], default=0):
            Seed for the random number generator for the parameter initialization, if
            initial_parameters is None.
        regularization  (Union[str, None], default=None):
            Option for choosing different regularization techniques (``"thresholding"`` or
            ``"tikhonov"``) after Ref. [4] for the training kernel matrix, prior to  solving the
            linear system in the ``fit()``-procedure.
        use_expectation (bool, default=False):
            Option for using the expectation value of a QNN circuit that computes the fidelity
            as the expectation value of the observable
            :math:`P_0 = |0\rangle\langle0|^{\otimes n}`.
            This is not very efficient in simulation, but allows the computation of
            derivatives of the kernel.

    References:
        [1]: `Havlicek et al., Supervised learning with quantum-enhanced feature spaces,
        Nature 567, 209-212 (2019).
        <https://www.nature.com/articles/s41586-019-0980-2>`_

        [2]: `Schuld et al., Quantum Machine Learning in Feature Hilbert Spaces,
        Phys. Rev. Lett. 122, 040504 (2019).
        <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.122.040504>`_

        [3]: `Schuld et al., Quantum Machine Learning Models are Kernel Methods:
        Noise-Enhanced Quantum Embeddings, arXiv:2105.02276 (2021).
        <https://arxiv.org/abs/2105.02276>`_

        [4]: `T. Hubregtsen et al.,
        "Training Quantum Embedding Kernels on Near-Term Quantum Computers",
        arXiv:2105.02276v1 (2021)
        <https://arxiv.org/abs/2105.02276>`_


    """

    def __init__(
        self,
        encoding_circuit: EncodingCircuitBase,
        executor: Executor,
        evaluate_duplicates: str = "off_diagonal",
        mit_depol_noise: Union[str, None] = None,
        initial_parameters: Union[np.ndarray, None] = None,
        parameter_seed: Union[int, None] = 0,
        regularization: Union[str, None] = None,
        use_expectation: bool = False,
        caching: bool = False,
    ) -> None:
        super().__init__(
            encoding_circuit, executor, initial_parameters, parameter_seed, regularization
        )
        self._evaluate_duplicates = evaluate_duplicates
        self._mit_depol_noise = mit_depol_noise
        self._is_initialized = False
        self._use_expectation = use_expectation
        self._caching = caching

    def get_params(self, deep: bool = True) -> dict:
        """
        Returns hyper-parameters and their values of the fidelity kernel.

        Args:
            deep (bool): If True, also the parameters for
                         contained objects are returned (default=True).

        Return:
            Dictionary with hyper-parameters and values.
        """
        params = super().get_params(deep=False)
        params["evaluate_duplicates"] = self._evaluate_duplicates
        params["mit_depol_noise"] = self._mit_depol_noise
        params["regularization"] = self._regularization
        params["encoding_circuit"] = self._encoding_circuit
        if deep:
            params.update(self._encoding_circuit.get_params())
        return params

    def set_params(self, **params):
        """
        Sets value of the fidelity kernel hyper-parameters.

        Args:
            params: Hyper-parameters and their values, e.g. ``num_qubits=2``
        """
        num_parameters_backup = self.num_parameters
        parameters_backup = self._parameters

        # Check if all parameters are valid
        valid_params = self.get_params()
        for key in params.keys():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key!r}. "
                    f"Valid parameters are {sorted(valid_params)!r}."
                )

        if "encoding_circuit" in params:
            self._encoding_circuit = params["encoding_circuit"]
            params.pop("encoding_circuit")

        dict_encoding_circuit = {}
        for key in params.keys():
            if key in self._encoding_circuit.get_params().keys():
                dict_encoding_circuit[key] = params[key]
        for key in dict_encoding_circuit.keys():
            params.pop(key)

        self._encoding_circuit.set_params(**dict_encoding_circuit)

        if "evaluate_duplicates" in params.keys():
            self._evaluate_duplicates = params["evaluate_duplicates"].lower()
            params.pop("evaluate_duplicates")
        if "mit_depol_noise" in params.keys():
            self._mit_depol_noise = params["mit_depol_noise"]
            params.pop("mit_depol_noise")
        if "regularization" in params.keys():
            self._regularization = params["regularization"]
            params.pop("regularization")

        self.__init__(
            self._encoding_circuit,
            self._executor,
            self._evaluate_duplicates,
            self._mit_depol_noise,
            None,
            self._parameter_seed,
            self._regularization,
        )

        if self.num_parameters == num_parameters_backup:
            self._parameters = parameters_backup

        if len(params) > 0:
            raise ValueError("The following parameters could not be assigned:", params)

    def _prepare_evaluation(self, num_features: int) -> None:
        """Initialize the backend and assign the current training parameters.

        Args:
            num_features (int): Number of features per input sample.

        Returns:
            None: Updates the underlying kernel in place.

        Raises:
            ValueError: The circuit requires training parameters but none are set.
        """
        self._initialize_kernel(num_features=num_features)

        if self._parameter_vector is not None:
            if self._parameters is None:
                raise ValueError(
                    "Parameters have to been set with assign_parameters or as initial parameters!"
                )
            self._quantum_kernel.assign_training_parameters(self._parameters)

    def evaluate_diag(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the fidelity kernel diagonal.

        The expectation path evaluates only self-pairs unless regularization or noise
        mitigation requires the full matrix. Other backends use the full matrix.

        Args:
            x (np.ndarray): Input samples of shape (n_samples, n_features).

        Returns:
            np.ndarray: Self-kernel values of shape (n_samples,), in input order.
        """
        if (
            not self._use_expectation
            or self._regularization is not None
            or self._mit_depol_noise is not None
        ):
            return super().evaluate_diag(x)

        self._prepare_evaluation(extract_num_features(x))
        return self._quantum_kernel.evaluate_diag(convert_to_float64(x))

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
        num_features = extract_num_features(x)

        if y is None:
            y = x

        x = convert_to_float64(x)
        y = convert_to_float64(y)

        self._prepare_evaluation(num_features)
        kernel_matrix = self._quantum_kernel.evaluate(x, y)

        if self._mit_depol_noise is not None:
            warnings.warn(
                "Depolarizing noise mitigation is an advanced option. "
                "Do not use it within an squlearn.kernel workflow.",
                stacklevel=2,
            )
            if not np.array_equal(x, y):
                raise ValueError(
                    "Mitigating depolarizing noise works only for square matrices computed on real"
                    " backend"
                )
            else:
                if self._mit_depol_noise == "msplit":
                    kernel_matrix = self._get_msplit_kernel(kernel_matrix)
                elif self._mit_depol_noise == "mmean":
                    kernel_matrix = self._get_mmean_kernel(kernel_matrix)

        if (self._regularization is not None) and (
            kernel_matrix.shape[0] == kernel_matrix.shape[1]
        ):
            kernel_matrix = self._regularize_matrix(kernel_matrix)
        return kernel_matrix

    def evaluate_derivatives(
        self, x: np.ndarray, y: np.ndarray = None, values: Union[str, tuple] = "dKdx"
    ) -> dict:
        """Evaluates the Fidelity Kernel and its derivatives for the given data points x and y.

        Args:
            x (np.ndarray): Data points x
            y (np.ndarray): Data points y, if None y = x is used
            values (Union[str, tuple]): Values to evaluate. Can be a string or a tuple of strings.
                Possible values are:
                ``dKdx``, ``dKdy``, ``dKdxdx``, ``dKdydy``, ``dKdxdy``, ``dKdydx``, ``dKdp``
                and ``jacobian``.
        Returns:
            Dictionary with the evaluated values
        """

        if self._parameter_vector is not None:
            if self._parameters is None:
                raise ValueError(
                    "Parameters have to been set with assign_parameters or as initial parameters!"
                )
            self._quantum_kernel.assign_training_parameters(self._parameters)

        if self._use_expectation:
            return self._quantum_kernel.evaluate_derivatives(x, y, values)
        else:
            raise NotImplementedError(
                "Derivatives are only implemented for the option use expectation=True"
            )

    def _get_msplit_kernel(self, kernel: np.ndarray) -> np.ndarray:
        """Function to mitigate depolarizing noise using msplit method.

        Mitigating depolarizing noise after http://arxiv.org/abs/2105.02276v1

        Args:
            kernel (np.ndarray): Quantum kernel matrix as 2D numpy array.

        Returns:
            np.ndarray: Mitigated Quantum kernel matrix as 2D numpy array.
        """

        msplit_kernel_matrix = np.zeros((kernel.shape[0], kernel.shape[1]))
        survival_prob = self._survival_probability(kernel)
        for i in range(kernel.shape[0]):
            for j in range(kernel.shape[1]):
                msplit_kernel_matrix[i, j] = (
                    kernel[i, j]
                    - 2 ** (-1.0 * self._num_qubits) * (1 - survival_prob[i] * survival_prob[j])
                ) / (survival_prob[i] * survival_prob[j])
        return msplit_kernel_matrix

    def _get_mmean_kernel(self, kernel: np.ndarray) -> np.ndarray:
        """
        Function to mitigate depolarizing noise using mmean method.

        Args:
            kernel (np.ndarray): Quantum kernel matrix as 2D numpy array.

        Returns:
            np.ndarray: Mitigated Quantum kernel matrix as 2D numpy array.
        """
        mmean_kernel_matrix = np.zeros((kernel.shape[0], kernel.shape[1]))
        survival_prob_mean = self._survival_probability_mean(kernel)
        mmean_kernel_matrix = (
            kernel - 2 ** (-1.0 * self._num_qubits) * (1 - survival_prob_mean**2)
        ) / survival_prob_mean**2
        return mmean_kernel_matrix

    def _survival_probability(self, kernel: np.ndarray) -> np.ndarray:
        """Function to calculate the survival probability.

        Args:
            kernel (np.ndarray): Quantum kernel matrix as 2D numpy array.

        Returns:
            np.ndarray: Survival probability as 1D numpy array.
        """
        kernel_diagonal = np.diag(kernel)
        surv_prob = np.sqrt(
            (kernel_diagonal - 2 ** (-1.0 * self._num_qubits))
            / (1 - 2 ** (-1.0 * self._num_qubits))
        )
        return surv_prob

    def _survival_probability_mean(self, kernel: np.ndarray) -> float:
        """
        Function to calculate the mean survival probability.

        Args:
            kernel (np.ndarray): Quantum kernel matrix as 2D numpy array.

        Returns:
            float: Mean survival probability.
        """
        surv_prob = self._survival_probability(kernel)
        return np.mean(surv_prob)

    def _initialize_kernel(self, num_features: int) -> None:
        """Initializes the quantum kernel."""

        self._quantum_framework = self._executor.quantum_framework

        if not self._is_initialized:
            super()._initialize_kernel(num_features=num_features)

            # Do all the nessacary initialization logic here
            if self.num_parameters > 0:
                self._parameter_vector = Parameters("p", self.num_parameters)
            else:
                self._parameter_vector = None
            if self._use_expectation:
                self._quantum_kernel = FidelityKernelExpectationValue(
                    encoding_circuit=self._encoding_circuit,
                    executor=self._executor,
                    evaluate_duplicates=self._evaluate_duplicates,
                    caching=self._caching,
                )
            else:
                if self._executor.quantum_framework in [
                    "pennylane",
                    "qulacs",
                    "pauli_propagation",
                ] or (
                    self._executor.quantum_framework == "qiskit"
                    and self._executor._n_jobs != 1
                    and self._executor.is_statevector
                    and not self._executor.remote
                ):

                    self._quantum_kernel = FidelityKernelStatevector(
                        encoding_circuit=self._encoding_circuit,
                        executor=self._executor,
                        evaluate_duplicates=self._evaluate_duplicates,
                        num_features=num_features,
                    )

                elif self._executor.quantum_framework == "qiskit":

                    # Underscore necessary to avoid name conflicts with the Qiskit quantum kernel
                    self._feature_vector = Parameters("x_", num_features)

                    self._enc_circ = self._encoding_circuit.get_circuit(
                        self._feature_vector, self._parameter_vector
                    )

                    # Automatic select backend if not chosen
                    if not self._executor.backend_chosen:
                        self._enc_circ, _ = self._executor.select_backend(
                            self._enc_circ, num_features
                        )

                    qiskit_circ = self._enc_circ.qiskit_circuit

                    if self._executor.is_statevector:
                        if self._parameter_vector is None:
                            self._quantum_kernel = FidelityStatevectorKernel(
                                feature_map=qiskit_circ,
                                shots=self._executor.get_shots(),
                                enforce_psd=False,
                            )
                        else:
                            self._quantum_kernel = TrainableFidelityStatevectorKernel(
                                feature_map=qiskit_circ,
                                training_parameters=_training_parameters(qiskit_circ),
                                shots=self._executor.get_shots(),
                                enforce_psd=False,
                            )
                    else:
                        sampler = self._executor.get_sampler()
                        if isinstance(sampler, BaseSamplerV2):
                            raise ValueError(
                                "Incompatible Qiskit version for Fidelity-Kernel calculation with Qiskit "
                                "Algorithms. Please downgrade to Qiskit 1.0 or consider using PennyLane."
                            )
                        fidelity = ComputeUncompute(sampler=self._executor.get_sampler())
                        if self._parameter_vector is None:
                            self._quantum_kernel = FidelityQuantumKernel(
                                feature_map=qiskit_circ,
                                fidelity=fidelity,
                                evaluate_duplicates=self._evaluate_duplicates,
                                enforce_psd=False,
                            )
                        else:
                            self._quantum_kernel = TrainableFidelityQuantumKernel(
                                feature_map=qiskit_circ,
                                fidelity=fidelity,
                                training_parameters=_training_parameters(qiskit_circ),
                                evaluate_duplicates=self._evaluate_duplicates,
                                enforce_psd=False,
                            )
                else:
                    raise RuntimeError("Invalid quantum framework!")
            self._is_initialized = True

    def __setstate__(self, state):
        """
        Set _is_initialized to False to ensure re-initialization to avoid issues with pickling
        """
        self.__dict__.update(state)
        if self._quantum_framework != self._executor.quantum_framework:
            self._is_initialized = False
