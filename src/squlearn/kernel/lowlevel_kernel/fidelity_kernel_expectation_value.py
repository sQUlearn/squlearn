"""Fidelity Quantum Kernel class"""

import itertools
import warnings
import numpy as np
from typing import Union

from squlearn.observables import CustomObservable

from .kernel_matrix_base import KernelMatrixBase

from ...encoding_circuit.encoding_circuit_base import EncodingCircuitBase
from ...util.executor import Executor
from ...util.data_preprocessing import to_tuple

from ...qnn.lowlevel_qnn import LowLevelQNN


class FidelityKernelExpectationValue(KernelMatrixBase):
    r"""
    Fidelity Quantum Kernel evaluation based on quantum circuit and expectation values.

    Fidelity Quantum Kernel based on the expectation value of the quantum circuit constructed by
    evaluating the expectation value of the observable :math:`P_0 = |0\rangle\langle0|^{\otimes n}`
    with the quantum circuit :math:`U(y)^{\dagger} U(x) |0\rangle`.

    For identical datasets, evaluate one triangle and mirror the results.
    For different datasets, evaluate all pairs regardless of matrix shape.

    Args:
        encoding_circuit (EncodingCircuitBase): The encoding circuit.
        executor (Executor): The executor for the quantum circuit.
        evaluate_duplicates (str): The evaluation mode for duplicates. Options are:
            - "all": Measure the diagonal and all duplicate pairs.
            - "off_diagonal": Set the diagonal to one.
            - "none": Set all pairs of identical samples to one.
    """

    def __init__(
        self,
        encoding_circuit: EncodingCircuitBase,
        executor: Executor,
        evaluate_duplicates: str = "none",
        caching: bool = True,
    ) -> None:
        self._encoding_circuit = encoding_circuit
        self._executor = executor
        self._evaluate_duplicates = evaluate_duplicates
        self._parameters = None
        self._qnn = None
        self._derivative_cache = {}
        self._caching = caching

    def assign_training_parameters(self, parameters: np.ndarray) -> None:
        """Assigns trainable parameters to the encoding circuit.

        Args:
            parameters (np.ndarray): Array of trainable parameters.
        """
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
        kernel_matrix = self.evaluate_derivatives(x, y, values="K")
        return kernel_matrix

    def evaluate_diag(self, x: np.ndarray) -> np.ndarray:
        """Return cached or measured self-pairs in "all" mode and ones otherwise.

        Args:
            x (np.ndarray): Input samples of shape (n_samples, n_features).

        Returns:
            np.ndarray: Self-kernel values of shape (n_samples,), in input order.

        Raises:
            ValueError: Invalid duplicate mode or missing training parameters.
        """
        if self._evaluate_duplicates in ("none", "off_diagonal"):
            return np.ones(len(x))
        if self._evaluate_duplicates != "all":
            raise ValueError("Invalid evaluate_duplicates option.")
        if not len(x):
            return np.empty(0)
        coef = self._prepare_qnn(x)
        if self._caching:
            cached = self._derivative_cache.setdefault(self._cache_key(x, x, coef), {})
            if "K" in cached:
                return np.diag(cached["K"])
            if "diag" in cached:
                return cached["diag"]

        pairs = np.hstack((x, x))
        measured = self._qnn.evaluate(pairs, self._parameters, coef, "f")["f"]
        diagonal = np.asarray(measured).reshape(-1)
        if self._caching:
            cached["diag"] = diagonal
        return diagonal

    def _cache_key(self, x, y, param_op):
        """Identify cached results for an ordered pair of datasets.

        Args:
            x (np.ndarray): Input samples of shape (n_samples, n_features).
            y (np.ndarray): Second dataset of shape (n_other, n_features).
            param_op (np.ndarray): Pauli coefficients of the zero-state projector.

        Returns:
            tuple: Datasets, duplicate mode, circuit parameters, projector coefficients
                and whether the shot count is unset.
        """
        return (
            to_tuple(x),
            to_tuple(y),
            self._evaluate_duplicates,
            to_tuple(self._parameters),
            to_tuple(param_op),
            self._executor.shots is None,
        )

    def _prepare_qnn(self, x: np.ndarray) -> np.ndarray:
        """Build the overlap circuit and its zero-state projector.

        Args:
            x (np.ndarray): Input samples of shape (n_samples, n_features).

        Returns:
            np.ndarray: One coefficient per Pauli term, each equal to 2 ** (-num_qubits).

        Raises:
            ValueError: Required training parameters have not been set.
        """

        def P0_operator(num_qubits):
            r"""
            Construct the projector onto the all-zero state.

            Each qubit contributes the factor :math:`|0\rangle\langle 0| = (I + Z)/2`.

            Args:
                num_qubits (int): Number of qubits in the encoding circuit.

            Returns:
                CustomObservable: Pauli terms of the parameterized projector.
            """
            pauli_str = ["".join(s) for s in itertools.product("ZI", repeat=num_qubits)]
            return CustomObservable(num_qubits, pauli_str, parameterized=True)

        if self._parameters is None and self.num_parameters == 0:
            self._parameters = []
        if self._parameters is None:
            raise ValueError("Parameters have not been set yet!")
        coef = np.array(
            [
                1 / 2**self.encoding_circuit.num_qubits
                for i in range(2**self.encoding_circuit.num_qubits)
            ]
        )

        num_features = x.shape[1]

        # _qnn that implements a circuit U(y)^\dagger U(x) |0>
        # and then expectation value of P0=|0><0|^\otimes n, such that tr(\rho(x), \rho(y))
        # is obtained.
        # we use squlearn's circuit compose and inverse
        self._qnn = LowLevelQNN(
            (self.encoding_circuit).compose(
                self.encoding_circuit.inverse(),
                concatenate_features=True,
                num_circuit_features=(num_features, num_features),
            ),
            P0_operator(self.encoding_circuit.num_qubits),
            executor=self._executor,
            num_features=2 * num_features,
        )

        return coef

    def evaluate_derivatives(
        self, x: np.ndarray, y: np.ndarray = None, values: Union[str, tuple] = "dKdx"
    ) -> dict:
        """
        Evaluates the Fidelity Kernel and its derivatives for the given data points x and y.

        Args:
            x (np.ndarray): Data points x
            y (np.ndarray): Data points y, if None y = x is used
            values (Union[str, tuple]): Values to evaluate. Can be a string or a tuple of strings.
                Possible values are ``K`` for the kernel matrix,
                ``dKdx``, ``dKdy``, ``dKdxdx``, ``dKdydy``, ``dKdxdy``, ``dKdydx``, ``dKdp``
                and ``jacobian``.
        Returns:
            np.ndarray or dict: A single array for a string or a dictionary of results
                for a tuple of requested values.

        """

        if y is None:
            y = x
        num_features = x.shape[1]
        param_op = self._prepare_qnn(x)
        param = self._parameters

        if self._caching:
            caching_tuple = self._cache_key(x, y, param_op)
            value_dict = self._derivative_cache.get(caching_tuple, {})
        else:
            value_dict = {}

        symmetric = np.array_equal(x, y)
        # Derivatives require ordered pairs even when the kernel is symmetric.
        if not symmetric or values != "K":
            value_dict["x"] = np.hstack((np.repeat(x, len(y), axis=0), np.tile(y, (len(x), 1))))

        value_dict["param"] = param  # Parameters of Quantum Kernel
        value_dict["param_op"] = param_op  # Constant coefficients for the observable P0

        def eval_helper(x, todo):
            return self._qnn.evaluate(x, param, param_op, todo)[todo]

        mutiple_values = True
        if isinstance(values, str):
            mutiple_values = False
            values = [values]

        for todo in values:
            if todo in value_dict:
                continue
            else:
                if self._evaluate_duplicates != "all" and todo != "K":
                    warnings.warn(
                        f"evaluate_duplicates={self._evaluate_duplicates!r} is not supported "
                        f"for {todo}. All pairs will be evaluated.",
                        stacklevel=2,
                    )
                if todo == "K":
                    if symmetric:
                        kernel_matrix = self._evaluate_symmetric_kernel(x, param, param_op)
                    else:
                        kernel_matrix = eval_helper(value_dict["x"], "f").reshape(len(x), len(y))
                elif todo == "dKdx" or todo == "dKdy":
                    dKdx = eval_helper(value_dict["x"], "dfdx").reshape(
                        x.shape[0], y.shape[0], 2 * num_features
                    )  # shape (len(x), len(y), 2*num_features)
                    # For consistency with the PQK derivatives:
                    # we transpose the dKdx matrix to be of shape (2*num_features, len(x), len(y))
                    dKdx = dKdx.transpose(2, 0, 1)
                    if num_features == 1:
                        if todo[2:] == "dx":
                            kernel_matrix = dKdx[0]
                        elif todo[2:] == "dy":
                            kernel_matrix = dKdx[1]
                    else:
                        if todo[2:] == "dx":
                            kernel_matrix = dKdx[:num_features]
                        elif todo[2:] == "dy":
                            kernel_matrix = dKdx[num_features:]
                elif todo == "dKdp":
                    dKdp = eval_helper(value_dict["x"], "dfdp").reshape(
                        x.shape[0], y.shape[0], self.num_parameters
                    )  # shape (len(x), len(y), num_parameters)
                    # For consistency with the PQK derivatives:
                    # we transpose the dKdp matrix to be of shape (num_parameters, len(x), len(y))
                    kernel_matrix = dKdp.transpose(2, 0, 1)
                elif (
                    todo == "dKdxdx"
                    or todo == "dKdydy"
                    or todo == "dKdxdy"
                    or todo == "dKdydx"
                    or todo == "dKdxdy"
                    or todo == "jacobian"
                ):
                    jacobian = eval_helper(value_dict["x"], "dfdxdx").reshape(
                        x.shape[0], y.shape[0], 2 * num_features, 2 * num_features
                    )  # shape (len(x), len(y), 2*num_features, 2*num_features)
                    # For consistency with the PQK derivatives:
                    # we transpose the jacobian matrix to be of shape
                    # (2*num_features, 2*num_features, len(x), len(y))
                    jacobian = jacobian.transpose(2, 3, 0, 1)
                    if num_features == 1:
                        if todo[2:] == "dxdx":
                            kernel_matrix = jacobian[0, 0]  # shape (len(x), len(x))
                        elif todo[2:] == "dydy":
                            kernel_matrix = jacobian[1, 1]  # shape (len(y), len(y))
                        elif todo[2:] == "dxdy":
                            kernel_matrix = jacobian[0, 1]  # shape (len(x), len(y))
                        elif todo[2:] == "dydx":
                            kernel_matrix = jacobian[1, 0]  # shape (len(y), len(x))
                        elif todo == "jacobian":
                            kernel_matrix = jacobian
                    else:
                        if todo[2:] == "dxdx":
                            kernel_matrix = jacobian[
                                :num_features, :num_features
                            ]  # shape (num_features, num_features, len(x), len(x))
                        elif todo[2:] == "dydy":
                            kernel_matrix = jacobian[
                                num_features:, num_features:
                            ]  # shape (num_features, num_features, len(y), len(y))
                        elif todo[2:] == "dxdy":
                            kernel_matrix = jacobian[
                                :num_features, num_features:
                            ]  # shape (num_features, num_features, len(x), len(y))
                        elif todo[2:] == "dydx":
                            kernel_matrix = jacobian[
                                num_features:, :num_features
                            ]  # shape (num_features, num_features, len(y), len(x))
                        elif todo == "jacobian":
                            kernel_matrix = (
                                jacobian  # shape (2*num_features, 2*num_features, len(x), len(y))
                            )
                else:
                    raise NotImplementedError(f"Derivative {todo} not implemented.")

                value_dict[todo] = kernel_matrix

        if self._caching:
            self._derivative_cache[caching_tuple] = value_dict

        if mutiple_values:
            return value_dict
        else:
            return value_dict[values[0]]

    def _evaluate_symmetric_kernel(self, x, param, param_op):
        """Measure the required lower-triangle pairs and mirror them.

        Args:
            x (np.ndarray): Input samples of shape (n_samples, n_features).
            param (array-like): Current training parameters of the encoding circuit.
            param_op (np.ndarray): Pauli coefficients of the zero-state projector.

        Returns:
            np.ndarray: Symmetric matrix of shape (n_samples, n_samples). Pairs skipped
                by the duplicate policy have value one.

        Raises:
            ValueError: The duplicate evaluation mode is invalid.
        """
        mode = self._evaluate_duplicates
        if mode not in ("all", "off_diagonal", "none"):
            raise ValueError(
                "Invalid evaluate_duplicates option. Use 'off_diagonal', 'none', or 'all'."
            )

        rows, cols = np.tril_indices(len(x), k=0 if mode == "all" else -1)
        if mode == "none":
            distinct = np.any(x[rows] != x[cols], axis=1)
            rows, cols = rows[distinct], cols[distinct]

        kernel = np.ones((len(x), len(x)))
        if rows.size:
            pairs = np.hstack((x[rows], x[cols]))
            measured = self._qnn.evaluate(pairs, param, param_op, "f")["f"]
            kernel[rows, cols] = kernel[cols, rows] = np.asarray(measured).reshape(-1)
        return kernel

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
