import copy
import re
from typing import Callable, Union

import numpy as np
import sympy as sp
from qc_executor import Parameters, QuantumCircuit

from squlearn.util.data_preprocessing import extract_num_features
from squlearn.util.circuit_utils import compose_keep_parameters
from squlearn.util.symbolic_math import symbolic_aware

from .encoding_circuit_base import EncodingCircuitBase

#: NumPy function names that differ from SymPy's, for the string encoding of gates.
_NUMPY_TO_SYMPY = {
    "arccos": sp.acos,
    "arcsin": sp.asin,
    "arctan": sp.atan,
    "arccosh": sp.acosh,
    "arcsinh": sp.asinh,
    "arctanh": sp.atanh,
}


class VariableGroup:
    """
    class for one variable group e.g. x1, x2, p1,..., which saves the dimension of one variable
    """

    def __init__(self, variable_name: str, size=None):
        """
        Args:
            variable_name [String]: the name of the variable type, which one can see, if he draws the circuit of a encoding circuit with this variable group
            size (int): The dimension of the variable group
            index (int): The index of the variable group (only important for creating the circuit)
            Only if size is not given:
            total_variables_used (int): counter, which saves the number of variables used (only important, if size not given, so the dimension can potentially be infinity)
        """
        self.variable_name = variable_name
        self.size = size
        self.index = 0
        if size is None:
            self.total_variables_used = 0

    def __hash__(self):
        """
        creates a hash with the name of the variable
        """
        return hash(self.variable_name)

    @property
    def num_variables(self):
        """
        returns the total number of variables that have been used;
        if number of size counts until infinity, cause size is not given, than return counter, else return size
        """
        if self.size is None:
            return self.total_variables_used
        return self.size

    def get_param_vector(self):
        """Creates a parameter vector by qiskit"""
        return Parameters(self.variable_name, self.num_variables)

    def increase_used_number_of_variables(self, number_of_used_variables: int):
        """Increases total number of variables , if size not given
        (this is important for initializing the parameter vectors of qiskit with get_number_of_variables)
        Note that it's possible to substract numbers (with negative integers) too.
        """
        if self.size is None:
            self.total_variables_used += number_of_used_variables
        pass

    def increase_index(self, number_of_used_variables: int):
        """Only for get_circuit: Building the circuit, it increases the index of the variable group"""
        self.index += number_of_used_variables

    def set_index_to_zero(self):
        """Sets the index to zero"""
        self.index = 0


class _operation:
    """
    parent class for a quantum operation. Each gate layer stands for one operation.
    """

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, map=None):
        """
        Attributes:
        -----------

        Attributes:
            num_qubits: The number of all qubits
            variablegroup_tuple: A tuple with every variable group used in this operation
            ent_strategy: the entangling strategy: if None, than the program knows, that this is not an entangling layer
            map: A default map, that is used, if the operation has exactly 2 variable groups and no given map (by user)
            default_map: A boolean, that checks, if the user initializes his own map

        Methods:
        --------
        """
        self.num_qubits = num_qubits
        self.variablegroup_tuple = variablegroup_tuple
        self.ent_strategy = None
        if map is None:
            # Default: Set map to x*y (if two arguments given, if there are more than two arguments for one operation without any given map, an error will be raised)
            self.map = lambda x, y: x * y
            self.default_map = True
        else:
            # A NumPy function such as np.arccos cannot take the SymPy symbols the circuit
            # is built with; swap in its symbolic-aware counterpart.
            self.map = symbolic_aware(map)
            self.default_map = False

    def get_circuit(self, var_param_assignment: dict):
        return None


class _H_operation(_operation):
    """class for a H operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.h(range(self.num_qubits))
        return QC


class _X_operation(_operation):
    """class for a X operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.x(range(self.num_qubits))
        return QC


class _Y_operation(_operation):
    """class for a Y operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.y(range(self.num_qubits))
        return QC


class _Z_operation(_operation):
    """class for a Z operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.z(range(self.num_qubits))
        return QC


class _Id_operation(_operation):
    """class for an identity operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.i(range(self.num_qubits))
        return QC


class _S_operation(_operation):
    """class for a S operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.s(range(self.num_qubits))
        return QC


class _S_conjugate_operation(_operation):
    """class for a conjugated S operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.sdag(range(self.num_qubits))
        return QC


class _T_operation(_operation):
    """class for a conjugated S operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.t(range(self.num_qubits))
        return QC


class _T_conjugate_operation(_operation):
    """class for a conjugated T operation"""

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC.tdag(range(self.num_qubits))
        return QC


class _rot_operation(_operation):
    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, gate_name: str, map=None):
        if gate_name not in QuantumCircuit.available_gates():
            raise ValueError(
                f"'{gate_name}' is not a recognized gate name. "
                f"Available gates: {sorted(QuantumCircuit.available_gates())}"
            )

        super().__init__(num_qubits, variablegroup_tuple, map)
        self.gate_name = gate_name

    def apply_param_vectors(self, QC: QuantumCircuit, var_param_assignment: dict):
        """
        Applies the param vectors creating a quantum circuit with the given gate.
        Contains an algorithm for Rx, Ry and Rz gates, which distinguish between the following cases:
        First: The user sets no map so a default map is given and the number of variable groups used exceeds 2, than raise an error because the default map needs exactly two arguments.
        Second: The user sets no map so a default map is given and the number of variable groups used is 1, than apply the gate_method (stands for rx, ry or rz) gate with the given variable but without the map.
        Third: The user sets a map with some variable groups or there are exactly 2 variable groups given.
        Args:
            QC: the quantum circuit by qc-executor
            var_param_assignment: a dictionary, that assigns hash values of variable groups with their parameter vectors (by qc-executor)
        Returns:
            QuantumCircuit
        Raises:
            ValueError, if the first case occurs.

        """
        gate_method = getattr(QC, self.gate_name)
        if self.default_map and (len(self.variablegroup_tuple) > 2):
            raise ValueError(
                "There are too many variable groups given without a map. There can only be one or two parameters without any given map."
            )
        elif self.default_map and (len(self.variablegroup_tuple) == 1):
            if self.variablegroup_tuple[0].size is None:
                for qubit in range(self.num_qubits):
                    gate_method(
                        qubit,
                        var_param_assignment[hash(self.variablegroup_tuple[0])][
                            self.variablegroup_tuple[0].index
                        ],
                    )
                    self.variablegroup_tuple[0].increase_index(1)
            else:
                for qubit in range(self.num_qubits):
                    gate_method(
                        qubit,
                        var_param_assignment[hash(self.variablegroup_tuple[0])][
                            self.variablegroup_tuple[0].index % self.variablegroup_tuple[0].size
                        ],
                    )
                    self.variablegroup_tuple[0].increase_index(1)
        else:
            # So there is either two variable groups given or a given map. In the first case without given map it multiplies the variables together (using of the default map)
            for qubit in range(self.num_qubits):
                buffer_param_vectors_list = []
                for variablegroup in self.variablegroup_tuple:
                    if variablegroup.size is None:
                        buffer_param_vectors_list.append(
                            var_param_assignment[hash(variablegroup)][variablegroup.index]
                        )
                    else:
                        buffer_param_vectors_list.append(
                            var_param_assignment[hash(variablegroup)][
                                variablegroup.index % variablegroup.size
                            ]
                        )
                    variablegroup.increase_index(1)
                gate_method(qubit, self.map(*buffer_param_vectors_list))
        return QC


class _Rx_operation(_rot_operation):
    """class for a Rx operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, map=None):
        super().__init__(num_qubits, variablegroup_tuple, "rx", map)

    def get_circuit(self, var_param_assignment: dict):
        """
        Args:
            var_param_assignment: a dictionary, that assigns hash values of variable groups with their parameter vectors (by qiskit)
        returns:
            QuantumCircuit (by qiskit)
        """
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _Ry_operation(_rot_operation):
    """class for a Ry operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, map=None):
        super().__init__(num_qubits, variablegroup_tuple, "ry", map)

    def get_circuit(self, var_param_assignment: dict):
        """
        Args:
            var_param_assignment: a dictionary, that assigns hash values of variable groups with their parameter vectors (by qiskit)
        returns:
            QuantumCircuit (by qiskit)
        """
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _Rz_operation(_rot_operation):
    """class for a Rz operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, map=None):
        super().__init__(num_qubits, variablegroup_tuple, "rz", map)

    def get_circuit(self, var_param_assignment: dict):
        """
        Args:
            var_param_assignment: a dictionary, that assigns hash values of variable groups with their parameter vectors (by qiskit)
        returns:
            QuantumCircuit (by qiskit)
        """
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _P_operation(_rot_operation):
    """class for a P operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, map=None):
        super().__init__(num_qubits, variablegroup_tuple, "p", map)

    def get_circuit(self, var_param_assignment: dict):
        """
        Args:
            var_param_assignment: a dictionary, that assigns hash values of variable groups with their parameter vectors (by qiskit)
        returns:
            QuantumCircuit (by qiskit)
        """
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _U_operation(_operation):
    """class for an U operation"""

    def get_circuit(self, var_param_assignment: dict):
        """
        Args:
            var_param_assignment: a dictionary, that assigns hash values of variable groups with their parameter vectors (by qiskit)
        returns:
            QuantumCircuit (by qiskit)
        """
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC

    def apply_param_vectors(self, QC: QuantumCircuit, var_param_assignment: dict):
        """
        Applies the param vectors creating a quantum circuit with the given gate.
        works much like the apply_param_vectors function in rot_operation but without maps
        """
        for qubit in range(self.num_qubits):
            buffer_param_vectors_list = []
            for variablegroup in self.variablegroup_tuple:
                if variablegroup.size is None:
                    buffer_param_vectors_list.append(
                        var_param_assignment[hash(variablegroup)][variablegroup.index]
                    )
                else:
                    buffer_param_vectors_list.append(
                        var_param_assignment[hash(variablegroup)][
                            variablegroup.index % variablegroup.size
                        ]
                    )
                variablegroup.increase_index(1)
            QC.u(qubit, *buffer_param_vectors_list)
        return QC


class _two_qubit_operation(_operation):
    """
    parent class for any two-qubit operation
    """

    def __init__(
        self,
        num_qubits: int,
        variablegroup_tuple: tuple,
        ent_strategy: str,
        gate_name: str,
        map=None,
    ):
        if gate_name not in QuantumCircuit.available_gates():
            raise ValueError(
                f"'{gate_name}' is not a recognized gate name. "
                f"Available gates: {sorted(QuantumCircuit.available_gates())}"
            )
        super().__init__(num_qubits, variablegroup_tuple, map)
        self.ent_strategy = ent_strategy
        self.gate_name = gate_name

    def apply_param_vectors(self, QC: QuantumCircuit, var_param_assignment: dict):
        """
        Applies the param vectors creating a quantum circuit with the given gate.
        We have to distinguish between the following cases:
        1st: Default map exists (or not)
        2nd: NN or AA
        3rd: Variable group is given
        4th: Dimension (size) is finite (or infinite)
        """
        gate_method = getattr(QC, self.gate_name)

        if self.variablegroup_tuple is None:
            if self.ent_strategy == "AA":
                for first_qubit in range(self.num_qubits - 1):
                    for second_qubit in range(first_qubit + 1, self.num_qubits):
                        gate_method(first_qubit, second_qubit)
            elif self.ent_strategy == "NN":
                for first_qubit in range(0, self.num_qubits - 1, 2):
                    gate_method(first_qubit, first_qubit + 1)
                for first_qubit in range(1, self.num_qubits - 1, 2):
                    gate_method(first_qubit, first_qubit + 1)
            else:
                raise ValueError("Wrong entangling strategy input.")
        elif self.default_map and len(self.variablegroup_tuple) > 2:
            raise ValueError(
                "In two qubit operation: There are too many variable groups given without a map. There can only be one or two parameters without any given map."
            )
        elif self.default_map and len(self.variablegroup_tuple) == 1:
            if self.ent_strategy == "AA":
                if self.variablegroup_tuple[0].size is None:
                    for first_qubit in range(self.num_qubits - 1):
                        for second_qubit in range(first_qubit + 1, self.num_qubits):
                            gate_method(
                                first_qubit,
                                second_qubit,
                                var_param_assignment[hash(self.variablegroup_tuple[0])][
                                    self.variablegroup_tuple[0].index
                                ],
                            )
                            self.variablegroup_tuple[0].increase_index(1)
                else:
                    for first_qubit in range(self.num_qubits - 1):
                        for second_qubit in range(first_qubit + 1, self.num_qubits):
                            gate_method(
                                first_qubit,
                                second_qubit,
                                var_param_assignment[hash(self.variablegroup_tuple[0])][
                                    self.variablegroup_tuple[0].index
                                    % self.variablegroup_tuple[0].size
                                ],
                            )
                            self.variablegroup_tuple[0].increase_index(1)
            elif self.ent_strategy == "NN":
                if self.variablegroup_tuple[0].size is None:
                    for first_qubit in range(0, self.num_qubits - 1, 2):
                        gate_method(
                            first_qubit,
                            first_qubit + 1,
                            var_param_assignment[hash(self.variablegroup_tuple[0])][
                                self.variablegroup_tuple[0].index
                            ],
                        )
                        self.variablegroup_tuple[0].increase_index(1)
                    for first_qubit in range(1, self.num_qubits - 1, 2):
                        gate_method(
                            first_qubit,
                            first_qubit + 1,
                            var_param_assignment[hash(self.variablegroup_tuple[0])][
                                self.variablegroup_tuple[0].index
                            ],
                        )
                        self.variablegroup_tuple[0].increase_index(1)
                else:
                    for first_qubit in range(0, self.num_qubits - 1, 2):
                        gate_method(
                            first_qubit,
                            first_qubit + 1,
                            var_param_assignment[hash(self.variablegroup_tuple[0])][
                                self.variablegroup_tuple[0].index
                                % self.variablegroup_tuple[0].size
                            ],
                        )
                        self.variablegroup_tuple[0].increase_index(1)
                    for first_qubit in range(1, self.num_qubits - 1, 2):
                        gate_method(
                            first_qubit,
                            first_qubit + 1,
                            var_param_assignment[hash(self.variablegroup_tuple[0])][
                                self.variablegroup_tuple[0].index
                                % self.variablegroup_tuple[0].size
                            ],
                        )
                        self.variablegroup_tuple[0].increase_index(1)
            else:
                raise ValueError("Wrong entangling strategy input.")
        else:
            if self.ent_strategy == "AA":
                for first_qubit in range(self.num_qubits - 1):
                    for second_qubit in range(first_qubit + 1, self.num_qubits):
                        buffer_param_vectors_list = []
                        for variablegroup in self.variablegroup_tuple:
                            if variablegroup.size is None:
                                buffer_param_vectors_list.append(
                                    var_param_assignment[hash(variablegroup)][variablegroup.index]
                                )
                            else:
                                buffer_param_vectors_list.append(
                                    var_param_assignment[hash(variablegroup)][
                                        variablegroup.index % variablegroup.size
                                    ]
                                )
                            variablegroup.increase_index(1)
                        gate_method(
                            first_qubit, second_qubit, self.map(*buffer_param_vectors_list)
                        )
            elif self.ent_strategy == "NN":
                for first_qubit in range(0, self.num_qubits - 1, 2):
                    buffer_param_vectors_list = []
                    for variablegroup in self.variablegroup_tuple:
                        if variablegroup.size is None:
                            buffer_param_vectors_list.append(
                                var_param_assignment[hash(variablegroup)][variablegroup.index]
                            )
                        else:
                            buffer_param_vectors_list.append(
                                var_param_assignment[hash(variablegroup)][
                                    variablegroup.index % variablegroup.size
                                ]
                            )
                        variablegroup.increase_index(1)
                    gate_method(first_qubit, first_qubit + 1, self.map(*buffer_param_vectors_list))
                for first_qubit in range(1, self.num_qubits - 1, 2):
                    buffer_param_vectors_list = []
                    for variablegroup in self.variablegroup_tuple:
                        if variablegroup.size is None:
                            buffer_param_vectors_list.append(
                                var_param_assignment[hash(variablegroup)][variablegroup.index]
                            )
                        else:
                            buffer_param_vectors_list.append(
                                var_param_assignment[hash(variablegroup)][
                                    variablegroup.index % variablegroup.size
                                ]
                            )
                        variablegroup.increase_index(1)
                    gate_method(first_qubit, first_qubit + 1, self.map(*buffer_param_vectors_list))
            else:
                raise ValueError("Wrong entangling strategy input.")
        return QC


class _CH_entangle_operation(_two_qubit_operation):
    """Default class for a controlled x entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "ch", map)

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CX_entangle_operation(_two_qubit_operation):
    """Default class for a controlled x entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "cx", map)

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CY_entangle_operation(_two_qubit_operation):
    """Default class for a controlled y entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "cy", map)

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CZ_entangle_operation(_two_qubit_operation):
    """Default class for a controlled z entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "cz", map)

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _SWAP_operation(_two_qubit_operation):
    """class for a SWAP operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "swap", map)

    def get_circuit(self, var_param_assignment=None):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CRX_operation(_two_qubit_operation):
    """class for a controlled rx entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "crx", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CRY_operation(_two_qubit_operation):
    """class for a controlled ry entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "cry", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CRZ_operation(_two_qubit_operation):
    """class for a controlled rz entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "crz", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CP_operation(_two_qubit_operation):
    """class for a controlled phase entangling operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "cp", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _RXX_operation(_two_qubit_operation):
    """class for a RXX operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "rxx", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _RYY_operation(_two_qubit_operation):
    """class for a RYY operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "ryy", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _RZX_operation(_two_qubit_operation):
    """class for a RZX operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "rzx", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _RZZ_operation(_two_qubit_operation):
    """class for a RZZ operation"""

    def __init__(self, num_qubits: int, variablegroup_tuple: tuple, ent_strategy: str, map=None):
        super().__init__(num_qubits, variablegroup_tuple, ent_strategy, "rzz", map)

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        QC = self.apply_param_vectors(QC, var_param_assignment)
        return QC


class _CU_operation(_two_qubit_operation):
    """class for a controlled u entangling operation"""

    def get_circuit(self, var_param_assignment: dict):
        QC = QuantumCircuit(self.num_qubits)
        return self.apply_param_vectors(QC, var_param_assignment)

    def apply_param_vectors(self, QC: QuantumCircuit, var_param_assignment: dict):
        """
        Applies the param vectors creating a quantum circuit with the given gate.
        Works much like the apply_param_vectors function in two_qubit_operation, but without distinguishing of maps (or variable groups because is there no variable groups given, it will raise an error).
        We have to distinguish between the following cases:
        1st: NN or AA
        2nd: Dimension (size) is finite (or infinite)
        """
        if self.ent_strategy == "AA":
            for first_qubit in range(self.num_qubits - 1):
                for second_qubit in range(first_qubit + 1, self.num_qubits):
                    buffer_param_vectors_list = []
                    for variablegroup in self.variablegroup_tuple:
                        if variablegroup.size is None:
                            buffer_param_vectors_list.append(
                                var_param_assignment[hash(variablegroup)][variablegroup.index]
                            )
                        else:
                            buffer_param_vectors_list.append(
                                var_param_assignment[hash(variablegroup)][
                                    variablegroup.index % variablegroup.size
                                ]
                            )
                        variablegroup.increase_index(1)
                    QC.cu(first_qubit, second_qubit, *buffer_param_vectors_list)
        elif self.ent_strategy == "NN":
            for first_qubit in range(0, self.num_qubits - 1, 2):
                buffer_param_vectors_list = []
                for variablegroup in self.variablegroup_tuple:
                    if variablegroup.size is None:
                        buffer_param_vectors_list.append(
                            var_param_assignment[hash(variablegroup)][variablegroup.index]
                        )
                    else:
                        buffer_param_vectors_list.append(
                            var_param_assignment[hash(variablegroup)][
                                variablegroup.index % variablegroup.size
                            ]
                        )
                    variablegroup.increase_index(1)
                QC.cu(first_qubit, first_qubit + 1, *buffer_param_vectors_list)
            for first_qubit in range(1, self.num_qubits - 1, 2):
                buffer_param_vectors_list = []
                for variablegroup in self.variablegroup_tuple:
                    if variablegroup.size is None:
                        buffer_param_vectors_list.append(
                            var_param_assignment[hash(variablegroup)][variablegroup.index]
                        )
                    else:
                        buffer_param_vectors_list.append(
                            var_param_assignment[hash(variablegroup)][
                                variablegroup.index % variablegroup.size
                            ]
                        )
                    variablegroup.increase_index(1)
                QC.cu(first_qubit, first_qubit + 1, *buffer_param_vectors_list)
        else:
            raise ValueError("Wrong entangling strategy input.")
        return QC


class LayeredPQC:
    """The main class. Contains a list of operations. With that one can build his circuit."""

    def __init__(self, num_qubits: int, variable_groups=None):
        """
        Takes number of qubits.
        Attributes:
        -----------

        Attributes:
            num_qubits (int): Number of qubits in this encoding circuit
            operation_list [list]: List of objects of the class operation or/and of the class _operation_layer, e.g. [H_operation, Rx_operation, layer1, Ry_operation, layer2,...]
            variable_groups [tuple]: Tuple of all variable groups used in this encoding circuit; ATTENTION: If there is only one variable group, be sure to type in "(x,)" and not "(x)" initializing the encoding circuit
            Only if variable_groups is not None:
            variable_name_tuple [tuple]: Tuple of variable names of each variablegroup e.g. variablegroup x_var, x_var2, p_var; variable_name_tuple = (x,x2,p);
                this is only used to create encoding circuits with Strings
            variable_groups_string_tuple [tuple]: Tuple of the hash values for each variable group, with that, you can search the position of each variable_group,
                e.g. variable_groups = (x_var, x_var2,...) with type(x_var) = variable_group and variable_string_list = (hash(x_var),hash(x_var2),...)
            layer_counter [int]: counts the number of different layers of the layer class used

        Methods:
        --------
        """
        self._num_qubits = num_qubits
        self.operation_list = []
        self.variable_groups = variable_groups
        if variable_groups is not None:
            variable_groups_string_list = []
            variable_name_list = []
            for i in range(len(variable_groups)):
                variable_name_list.append(variable_groups[i].variable_name)
                variable_groups_string_list.append(hash(variable_groups[i]))
            self.variable_name_tuple = tuple(variable_name_list)
            self.variable_groups_string_tuple = tuple(variable_groups_string_list)
        self.layer_counter = 0

    @property
    def num_qubits(self):
        return self._num_qubits

    def add_operation(self, operation):
        # TODO: we need an other name for operation because operation could be a layer too. Also the name "Layer" is a bit confusing,
        # because the file is already named layered encoding circuit but in that sense it means blocks of gates,
        # which are applied to every qubit (if it's a single qubit gate). But in the sense of the class LayerPQC it means a horizontal layer of vertical layers(in the file name sense).
        """
        adds an operation to the operation_list
        Args:
            operation [_operation, _operation_layer]: an operation of the operation class or a layer of operations of the operation_layer class
        """
        if isinstance(operation, _operation_layer):
            self.operation_list.append(operation)
            for layer_operation in operation.layer.operation_list:
                variablegroup_tuple = layer_operation.variablegroup_tuple
                if variablegroup_tuple is not None:
                    if layer_operation.ent_strategy is None:
                        number_of_variables = self.num_qubits
                    elif layer_operation.ent_strategy == "NN":
                        number_of_variables = self.num_qubits - 1
                    else:  # This should be the "AA" case:
                        number_of_variables = sum(x for x in range(1, self.num_qubits))
                    variable_num_list = [
                        operation.num_layers * number_of_variables
                        for i in range(len(variablegroup_tuple))
                    ]
                    iteration_counter = 0
                    for variablegroup in variablegroup_tuple:
                        variablegroup.increase_used_number_of_variables(
                            variable_num_list[iteration_counter]
                        )
                        iteration_counter += 1
        else:
            self.operation_list.append(operation)
            variablegroup_tuple = operation.variablegroup_tuple
            if variablegroup_tuple is not None:
                # creates the variable_num_list, which gives information about how often a parameter (the variable group) is used in each operation;
                #   for example in a 5 qubit system with R_x-Layers: There are 5 (number of qubits) R_x-Gates used,
                #   whereas in nearest neighbour entangling there are only 4 (number of qubits - 1) variables per group used.
                if operation.ent_strategy is None:
                    number_of_variables = self.num_qubits
                elif operation.ent_strategy == "NN":
                    number_of_variables = self.num_qubits - 1
                else:  # This should be the "AA" case:
                    number_of_variables = sum(x for x in range(1, self.num_qubits))
                variable_num_list = [
                    number_of_variables for i in range(len(variablegroup_tuple))
                ]  # TODO: it doesn't need to be such complicated,
                # cause every entry in the list is the same, but maybe in the future,
                # if there are some new entangling strategies it could be important.
                # increases how often one variable group is used:
                iteration_counter = 0
                for variablegroup in variablegroup_tuple:
                    variablegroup.increase_used_number_of_variables(
                        variable_num_list[iteration_counter]
                    )
                    iteration_counter += 1

    def add_layer(self, layer, num_layers=1):
        """adds a layer of gates to the given encoding circuit"""
        new_layer = copy.copy(
            layer
        )  # normal copy of the layer, otherwise in the case of two or more equal layers set_params would increase (or decrease) the variable_groups only once;
        # but deepcopy is wrong, because we need the same variable_groups objects
        self.layer_counter += 1  # counting of layers should begin with 1
        operation_layer = _operation_layer(new_layer, num_layers, self.layer_counter)
        self.add_operation(operation_layer)

    def get_params(self, deep: bool = True) -> dict:
        """
        Returns a dictonary of the number of qubits and the number of layers.
        E.g.: There are four qubits and two layers one with 2 applications and the other one with 4. The output looks like that:
        {'num_qubits': 4,'num_layers_1': 2, 'num_layers_2': 4}.
        If there is only one layer, there is no enumeration in num_layers:
        E.g.: 4 qubits, one layer with 3 applications:
        {'num_qubits': 4,'num_layers': 3}.
        """
        param = {}
        param["num_qubits"] = self._num_qubits
        layer_counter = 0
        for iter_layer in self.operation_list:
            if isinstance(iter_layer, _operation_layer):
                layer_counter += 1
                param["num_layers_{}".format(iter_layer.layer_number)] = iter_layer.num_layers
                # only important, if there is only one layer:
                number_of_applications = iter_layer.num_layers
                num_layer_name = iter_layer.layer_number
        if layer_counter == 1:
            param.pop("num_layers_{}".format(num_layer_name))
            param["num_layers"] = number_of_applications
        elif layer_counter == 0:
            param["num_layers"] = 1

        return param

    def set_params(self, **params):
        """
        Sets the number of qubits or/and number of application of one or more layers:
        Possible params:
        num_qubits
        num_layers (if there is only one layer)
        num_layers_{i} (but {i} represents the i-th layer and this is only possible, if there are two or more layers)
        """

        valid_params = self.get_params()
        for key, value in params.items():
            if key not in valid_params:
                raise ValueError(
                    f"Invalid parameter {key!r}. "
                    f"Valid parameters are {sorted(valid_params)!r}."
                )
            # increases or decreases how often variable groups are used depending on the entangling strategy:
            if key == "num_qubits":
                if value == self.num_qubits:
                    pass
                else:
                    for operation in self.operation_list:
                        if isinstance(operation, _operation_layer):
                            operation.change_qubits(value)
                        else:
                            var_group_tuple = operation.variablegroup_tuple
                            operation.num_qubits = value
                            if var_group_tuple is not None:
                                if operation.ent_strategy is None:
                                    for var_group in var_group_tuple:
                                        var_group.increase_used_number_of_variables(
                                            value - self.num_qubits
                                        )
                                elif operation.ent_strategy == "NN":
                                    for var_group in var_group_tuple:
                                        var_group.increase_used_number_of_variables(
                                            value - self.num_qubits
                                        )
                                else:  # That should be the "AA" case:
                                    for var_group in var_group_tuple:
                                        old_num_of_variables = sum(
                                            x for x in range(1, self.num_qubits)
                                        )
                                        new_num_of_variables = sum(x for x in range(1, value))
                                        var_group.increase_used_number_of_variables(
                                            new_num_of_variables - old_num_of_variables
                                        )
                    self._num_qubits = value

            else:  # This is the case, if the user wants to change the number of applications of one layer (num_layers, num_layers_1, num_layers_2 etc.)
                if key == "num_layers":
                    layer_number = 1
                else:
                    layer_number = int(key[11])
                op_iter = -1
                on_right_layer = False
                while not on_right_layer and op_iter < len(self.operation_list):
                    op_iter += 1
                    if op_iter >= len(self.operation_list):
                        break
                    if isinstance(self.operation_list[op_iter], _operation_layer):
                        if self.operation_list[op_iter].layer_number == layer_number:
                            on_right_layer = True
                            self.operation_list[op_iter].change_num_layers(value)

                if not on_right_layer:
                    # no layer found, take the whole circuit as the initial layer
                    self_layer = LayerPQC(self)
                    self_layer.operation_list = copy.copy(self.operation_list)
                    self.operation_list = []

                    for var in self.variable_groups:
                        if var.size is None:
                            var.total_variables_used = 0

                    self.add_layer(self_layer, value)

    def get_number_of_variables(self, variablegroup: VariableGroup):
        """get how often the variable group was used (required for building parameter vectors by qiskit)"""
        return variablegroup.num_variables

    def get_circuit(self, *args):
        """
        returns the quantum circuit
        Args:
            *args: is a tuple with parameter vectors as its entries
        """

        # To avoid errors, we set the indices of all variable groups to zero first
        if self.variable_groups is not None:
            for i in range(len(self.variable_groups)):
                self.variable_groups[i].set_index_to_zero()

        # Create assignment between variable groups and parameter vectors, e.g. {hash(x_var1):paramvec(x_var1),hash(x_var2):paramvec(x_var2),...}
        var_param_assignment = {hash(self.variable_groups[i]): args[i] for i in range(len(args))}
        QC = QuantumCircuit(self.num_qubits)
        for operation in self.operation_list:
            if isinstance(operation, _operation_layer):
                operation_layer = operation
                for i in range(operation_layer.num_layers):
                    for op in operation_layer.layer.operation_list:
                        if op.variablegroup_tuple is None:
                            QC = compose_keep_parameters(
                                QC, op.get_circuit(), list(range(QC.num_qubits))
                            )
                        else:
                            QC = compose_keep_parameters(
                                QC,
                                op.get_circuit(var_param_assignment),
                                list(range(QC.num_qubits)),
                            )
            else:
                if operation.variablegroup_tuple is None:
                    QC = compose_keep_parameters(
                        QC, operation.get_circuit(), list(range(QC.num_qubits))
                    )
                else:
                    QC = compose_keep_parameters(
                        QC, operation.get_circuit(var_param_assignment), list(range(QC.num_qubits))
                    )
        return QC

    def H(self):
        """Adds a Hadamard gate layer"""
        self.add_operation(_H_operation(self.num_qubits, None))

    def X(self):
        """Adds a Pauli X gate layer"""
        self.add_operation(_X_operation(self.num_qubits, None))

    def Y(self):
        """Adds a Pauli Y gate layer"""
        self.add_operation(_Y_operation(self.num_qubits, None))

    def Z(self):
        """Adds a Pauli Z gate layer"""
        self.add_operation(_Z_operation(self.num_qubits, None))

    def I(self):
        """Adds a identity gate layer"""
        self.add_operation(_Id_operation(self.num_qubits, None))

    def S(self):
        """Adds a S gate layer"""
        self.add_operation(_S_operation(self.num_qubits, None))

    def S_conjugate(self):
        """Adds a S conjugate gate layer"""
        self.add_operation(_S_conjugate_operation(self.num_qubits, None))

    def T(self):
        """Adds a T gate layer"""
        self.add_operation(_T_operation(self.num_qubits, None))

    def T_conjugate(self):
        """Adds a T conjugate gate layer"""
        self.add_operation(_T_conjugate_operation(self.num_qubits, None))

    def Rx(self, *variablegroup_tuple, map=None):
        """
        Adds a Rx gate layer.

        Args:
            variablegroup_tuple:  is a tuple of variable types (x1,x2 etc.)
        """
        if map is None:
            self.add_operation(_Rx_operation(self.num_qubits, variablegroup_tuple))
        else:
            self.add_operation(_Rx_operation(self.num_qubits, variablegroup_tuple, map))

    def Ry(self, *variablegroup_tuple, map=None):
        """
        Adds a Ry gate layer.

        Args:
            variablegroup_tuple:  is a tuple of variable types (x1,x2 etc.)
        """
        if map is None:
            self.add_operation(_Ry_operation(self.num_qubits, variablegroup_tuple))
        else:
            self.add_operation(_Ry_operation(self.num_qubits, variablegroup_tuple, map))

    def Rz(self, *variablegroup_tuple, map=None):
        """
        Adds a Rz gate layer.

        Args:
            variablegroup_tuple:  is a tuple of variable types (x1,x2 etc.)
        """
        if map is None:
            self.add_operation(_Rz_operation(self.num_qubits, variablegroup_tuple))
        else:
            self.add_operation(_Rz_operation(self.num_qubits, variablegroup_tuple, map))

    def P(self, *variablegroup_tuple, map=None):
        """
        Adds a P gate layer.

        Args:
            variablegroup_tuple:  is a tuple of variable types (x1,x2 etc.)
        """
        if map is None:
            if len(variablegroup_tuple) != 1:
                raise ValueError("There must be one variable group for a P gate.")
            self.add_operation(_P_operation(self.num_qubits, variablegroup_tuple))
        else:
            self.add_operation(_P_operation(self.num_qubits, variablegroup_tuple, map))

    def U(self, *variablegroup_tuple):
        """
        Adds a U gate layer.

        Args:
            variablegroup_tuple:  is a tuple of variable types (x1,x2 etc.)
        """
        map = None
        if isinstance(variablegroup_tuple[0], tuple):
            variablegroup_tuple = variablegroup_tuple[0]
        if map is None:
            if len(variablegroup_tuple) != 3:
                raise ValueError("There must be three variable groups for a U gate.")
            self.add_operation(_U_operation(self.num_qubits, variablegroup_tuple))
        else:
            self.add_operation(_U_operation(self.num_qubits, variablegroup_tuple, map))

    def ch_entangling(self, ent_strategy="NN"):
        """
        Adds a controlled x entangling layer.
        Args:
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CH_entangle_operation(self.num_qubits, None, ent_strategy, map=None))

    def cx_entangling(self, ent_strategy="NN"):
        """
        Adds a controlled x entangling layer.
        args:
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CX_entangle_operation(self.num_qubits, None, ent_strategy, map=None))

    def cy_entangling(self, ent_strategy="NN"):
        """
        Adds a controlled y entangling layer.
        args:
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CY_entangle_operation(self.num_qubits, None, ent_strategy, map=None))

    def cz_entangling(self, ent_strategy="NN"):
        """
        Adds a controlled z entangling layer.
        args:
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CZ_entangle_operation(self.num_qubits, None, ent_strategy, map=None))

    def swap(self, ent_strategy="NN"):
        """
        Adds a swap gate layer.
        args:
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_SWAP_operation(self.num_qubits, None, ent_strategy, map=None))

    def cp_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a controlled phase entangling gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CP_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def crx_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a controlled rx gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CRX_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def cry_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a controlled ry gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CRY_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def crz_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a controlled rz gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_CRZ_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def rxx_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds rxx gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_RXX_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def ryy_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a ryy gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_RYY_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def rzx_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a rzx gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_RZX_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def rzz_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a rzz gate layer.
        args:
            *variablegroup_tuple: should be an empty tuple, because there are no variable groups needed
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: a function for one or more variable groups
        """
        self.add_operation(_RZZ_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    def cu_entangling(self, *variablegroup_tuple, ent_strategy="NN", map=None):
        """
        Adds a controlled unitary gate layer.
        args:
            *variablegroup_tuple: should be tuple with 4 entries
            Optional:
                ent_strategy: the entangling strategy (NN or AA)
                    Default ("NN"): Adds a controlled x nearest neighbor entangling operation
                    otherwise ("AA"): Adds a controlled x all in all entangling operation
                map: is not provided for a controlled unitary gate (raises Error if user gives a map)
        """
        if isinstance(variablegroup_tuple[0], tuple):
            variablegroup_tuple = variablegroup_tuple[0]
        if map is not None:
            raise AttributeError("There must be no map for a cu entangling layer.")
        self.add_operation(_CU_operation(self.num_qubits, variablegroup_tuple, ent_strategy, map))

    @classmethod
    def from_string(cls, num_qubits: int, gate_layers: str, variable_groups=None):
        """initializes a encoding circuit through a given string of gates"""

        def generate_function(map_string, args):
            """Function for creating a callable function from a string

            Args:
                map_string (str): The string representation of the function
                args (str): The string representation of the arguments of the function

            Returns:
                callable_function (function): The function that can be called with the arguments
            """
            # Split the argument string into individual variable names
            arg_names = args.split(",")

            # Remove "np." prefix
            map_string = map_string.replace("np.", "")

            # Create symbols for each variable
            symbols = [sp.Symbol(arg) for arg in arg_names]

            # Parse the map_string into a SymPy expression. NumPy's inverse-function names
            # are unknown to SymPy (it would build an undefined ``arccos``), so map them
            # onto the SymPy functions.
            expr = sp.sympify(map_string, locals=_NUMPY_TO_SYMPY, evaluate=False)

            # Compile against SymPy, not NumPy: the function is called with qc_executor
            # Parameters (SymPy symbols) as well as with numbers, and NumPy's ufuncs only
            # accept the latter.
            callable_function = sp.lambdify(symbols, expr, modules="sympy")

            return callable_function

        def get_closing_bracket_index(word, index):
            """gives to an open round bracket '(' the location of the closing bracket. This works especially, if there are more than one open brackets."""
            if word[index] != "(":
                raise ValueError("There must be an open bracket at index ", index)
            bracket_open_counter = 0
            for k in range(index, len(word)):
                if word[k] == ")":
                    bracket_open_counter -= 1
                elif word[k] == "(":
                    bracket_open_counter += 1

                if bracket_open_counter == 0:
                    return k
            raise ValueError("At least one closed bracket is missing.")

        def make_digit_list_to_number(digit_list):
            """Transforms a list of digit into a number"""
            number_string = "".join(digit_list)
            return int(number_string)

        encoding_circuit = cls(num_qubits, variable_groups)
        gate_layers = gate_layers.replace(" ", "")
        string_iterator = 0
        encoding_circuit_active = encoding_circuit
        # Variable that detects, if all brackets "[" are closed (is needed for layers e.g. 3[H-X] etc.):
        closed_brackets = True
        while string_iterator < len(gate_layers):
            character_iter = gate_layers[string_iterator]
            if character_iter == "-":
                string_iterator += 1
            # ///////////////////////////////////////////////////////////////////////
            # To make layers of operations:
            elif character_iter.isdigit():
                # For the case that the layer number is in double digits or more, we use the following routine:
                digit_list = []
                while gate_layers[string_iterator].isdigit():
                    digit_list.append(gate_layers[string_iterator])
                    string_iterator += 1
                if gate_layers[string_iterator] != "[":
                    raise ValueError('To create different layers we need "[".')
                number_of_layers = make_digit_list_to_number(digit_list)
                encoding_circuit_active = LayerPQC(encoding_circuit)
            elif character_iter == "[":
                closed_brackets = False
                string_iterator += 1
            elif character_iter == "]":
                if closed_brackets:
                    raise ValueError("There are to many closed brackets.")
                closed_brackets = True
                encoding_circuit.add_layer(encoding_circuit_active, num_layers=number_of_layers)
                encoding_circuit_active = encoding_circuit
                string_iterator += 1
            # \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
            # ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
            # Operations without parameters:
            elif character_iter == "H":
                encoding_circuit_active.H()
                string_iterator += 1
            elif character_iter == "X":
                encoding_circuit_active.X()
                string_iterator += 1
            elif character_iter == "Y":
                encoding_circuit_active.Y()
                string_iterator += 1
            elif character_iter == "Z":
                encoding_circuit_active.Z()
                string_iterator += 1
            elif character_iter == "I":
                encoding_circuit_active.I()
                string_iterator += 1
            # For the two following operations S and T there exists also the conjugated version: s_conjugated and t_conjugated ("Sc" and "Tc" not to be confused with "cs", which stands for the swap operation)
            elif character_iter == "S":
                # check first, if the entry gate_layers[string_iterator+1] exists, otherwise it will raise an error
                if string_iterator + 1 < len(gate_layers):
                    character_iter_1 = gate_layers[string_iterator + 1]
                    if character_iter_1 == "c":
                        encoding_circuit_active.S_conjugate()
                        string_iterator += 2
                    else:
                        encoding_circuit_active.S()
                        string_iterator += 1
                else:
                    encoding_circuit_active.S()
                    string_iterator += 1
            elif character_iter == "T":
                # check first, if the entry gate_layers[string_iterator+1] exists, otherwise it will raise an error
                if string_iterator + 1 < len(gate_layers):
                    character_iter_1 = gate_layers[string_iterator + 1]
                    if character_iter_1 == "c":
                        encoding_circuit_active.T_conjugate()
                        string_iterator += 2
                    else:
                        encoding_circuit_active.T()
                        string_iterator += 1
                else:
                    encoding_circuit_active.T()
                    string_iterator += 1
            # -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
            # Operations with parameters
            elif character_iter == "R":
                character_iter_1 = gate_layers[string_iterator + 1]

                # stores the index of the first open bracket in the word (e.g. Rx(...) so the index is 2)
                open_bracket_index = string_iterator + 2
                end_word = get_closing_bracket_index(gate_layers, open_bracket_index)

                # Now check, if there is a semicolon (the semicolon separates parameters from the map)
                semicolon1 = ";" in gate_layers[string_iterator:end_word]
                if semicolon1:
                    semicolon1_index = gate_layers.index(";", string_iterator)
                    # Store the parameters in a list:
                    param_vector_word_with_commas = gate_layers[
                        (string_iterator + 3) : semicolon1_index
                    ]
                    param_vector_name_list = param_vector_word_with_commas.split(",")
                    param_vector_list = []
                    # Assigning the parameter names to the right parameters:
                    for param_vector_name in param_vector_name_list:
                        param_index = encoding_circuit.variable_name_tuple.index(param_vector_name)
                        param_vector_list.append(encoding_circuit.variable_groups[param_index])
                    if gate_layers[semicolon1_index + 1] == "=":
                        # Evaluates all variables, that are stored in the brackets "{}", and creates a map with the given string of a function
                        map_comma_index = gate_layers.index(",", semicolon1_index)
                        map_string = gate_layers[semicolon1_index + 2 : map_comma_index]
                        bra = gate_layers.index("{", map_comma_index)
                        cket = gate_layers.index("}", map_comma_index)
                        map_args = gate_layers[bra + 1 : cket]
                        map_from_string = generate_function(map_string, map_args)
                    else:
                        raise ValueError("Wrong input 2.")

                    if character_iter_1 == "x":
                        encoding_circuit_active.Rx(*param_vector_list, map=map_from_string)
                    elif character_iter_1 == "y":
                        encoding_circuit_active.Ry(*param_vector_list, map=map_from_string)
                    elif character_iter_1 == "z":
                        encoding_circuit_active.Rz(*param_vector_list, map=map_from_string)
                    else:
                        raise ValueError("Unknown rotation gate.")
                else:
                    # There is no semicolon so there is no given map. That means there must be exactly one parameter vector name, which will be assigned to its parameter vector in the following step:
                    param_vector_name = gate_layers[(string_iterator + 3) : end_word]
                    param_index = encoding_circuit.variable_name_tuple.index(param_vector_name)
                    param_vector = encoding_circuit.variable_groups[param_index]
                    if character_iter_1 == "x":
                        encoding_circuit_active.Rx(param_vector)
                    elif character_iter_1 == "y":
                        encoding_circuit_active.Ry(param_vector)
                    elif character_iter_1 == "z":
                        encoding_circuit_active.Rz(param_vector)
                    else:
                        raise ValueError("Unknown rotation gate.")
                string_iterator = end_word + 1

            elif character_iter == "P":
                # stores the index of the first open bracket in the word (e.g. P(...) so the index is 1)
                open_bracket_index = string_iterator + 1
                end_word = get_closing_bracket_index(gate_layers, open_bracket_index)

                # Now check, if there is a semicolon (the semicolon separates parameters from the map)
                semicolon1 = ";" in gate_layers[string_iterator:end_word]
                if semicolon1:
                    semicolon1_index = gate_layers.index(";", string_iterator)
                    # Store the parameters in a list:
                    param_vector_word_with_commas = gate_layers[
                        (string_iterator + 2) : semicolon1_index
                    ]
                    param_vector_name_list = param_vector_word_with_commas.split(",")
                    param_vector_list = []
                    # Assigning the parameter names to the right parameters:
                    for param_vector_name in param_vector_name_list:
                        param_index = encoding_circuit.variable_name_tuple.index(param_vector_name)
                        param_vector_list.append(encoding_circuit.variable_groups[param_index])
                    if gate_layers[semicolon1_index + 1] == "=":
                        # Evaluates all variables, that are stored in the brackets "{}", and creates a map with the given string of a function
                        map_comma_index = gate_layers.index(",", semicolon1_index)
                        map_string = gate_layers[semicolon1_index + 2 : map_comma_index]
                        bra = gate_layers.index("{", map_comma_index)
                        cket = gate_layers.index("}", map_comma_index)
                        map_args = gate_layers[bra + 1 : cket]
                        map_from_string = generate_function(map_string, map_args)
                    else:
                        raise ValueError("Wrong input 2.")
                    encoding_circuit_active.P(*param_vector_list, map=map_from_string)
                else:
                    # There is no semicolon so there is no given map. That means there must be exactly one parameter vector name, which will be assigned to its parameter vector in the following step:
                    param_vector_name = gate_layers[(string_iterator + 2) : end_word]
                    param_index = encoding_circuit.variable_name_tuple.index(param_vector_name)
                    param_vector = encoding_circuit.variable_groups[param_index]
                    encoding_circuit_active.P(param_vector)
                string_iterator = end_word + 1
            elif character_iter == "U":
                open_bracket_index = string_iterator + 1
                end_word = get_closing_bracket_index(gate_layers, open_bracket_index)
                param_vector_word_with_commas = gate_layers[(string_iterator + 2) : end_word]
                param_vector_name_list = param_vector_word_with_commas.split(",")
                if len(param_vector_name_list) != 3:
                    raise ValueError("There must be exactly three parameters for an U gate.")
                param_vector_list = []
                for param_vector_name in param_vector_name_list:
                    param_index = encoding_circuit.variable_name_tuple.index(param_vector_name)
                    param_vector_list.append(encoding_circuit.variable_groups[param_index])
                encoding_circuit_active.U(*param_vector_list)
                string_iterator = end_word + 1
            # -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
            # Beginning of the entangling layers:
            elif character_iter == "c" or character_iter == "r":
                character_iter_1 = gate_layers[string_iterator + 1]
                # //////////////////////////////////////////////////////////////////////////////////////////////
                # simple entangling layers (that don't require parameter vectors)
                # h, x, y, z, s gates work in the same way, we use a function pointer to handle all those gates at once:
                function_pointer = None
                if character_iter_1 == "h":
                    function_pointer = encoding_circuit_active.ch_entangling
                elif character_iter_1 == "x":
                    function_pointer = encoding_circuit_active.cx_entangling
                elif character_iter_1 == "y":
                    function_pointer = encoding_circuit_active.cy_entangling
                elif character_iter_1 == "z":
                    function_pointer = encoding_circuit_active.cz_entangling
                elif character_iter_1 == "s":
                    function_pointer = encoding_circuit_active.swap

                # overwrite function pointer for rxx,ryy,... gates
                if character_iter == "r":
                    function_pointer = None

                if function_pointer is not None:
                    if string_iterator + 2 < len(gate_layers):
                        character_iter_2 = gate_layers[string_iterator + 2]
                        if character_iter_2 == "(":
                            character_iter_3 = gate_layers[string_iterator + 3]
                            character_iter_4 = gate_layers[string_iterator + 4]
                            character_iter_5 = gate_layers[string_iterator + 5]
                            if character_iter_5 != ")":
                                raise ValueError("Unknown entangling strategy.")
                            if character_iter_3 == character_iter_4 == "A":
                                function_pointer(ent_strategy="AA")
                            elif character_iter_3 == character_iter_4 == "N":
                                function_pointer(ent_strategy="NN")
                            else:
                                raise ValueError("Unknown entangling strategy.")
                            string_iterator += 6
                        else:
                            function_pointer()
                            string_iterator += 2
                    else:
                        function_pointer()
                        string_iterator += 2
                # \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
                # Entangling layers, that require parameter vectors
                else:
                    if character_iter_1 in ("r", "x", "y", "z"):
                        if string_iterator + 2 < len(gate_layers):
                            character_iter_2 = gate_layers[string_iterator + 2]
                        else:
                            raise ValueError("Wrong rotation entangling input.")

                        func = None
                        if character_iter_1 == "r" and character_iter_2 == "x":
                            func = encoding_circuit_active.crx_entangling
                        elif character_iter_1 == "r" and character_iter_2 == "y":
                            func = encoding_circuit_active.cry_entangling
                        elif character_iter_1 == "r" and character_iter_2 == "z":
                            func = encoding_circuit_active.crz_entangling
                        elif character_iter_1 == "x" and character_iter_2 == "x":
                            func = encoding_circuit_active.rxx_entangling
                        elif character_iter_1 == "y" and character_iter_2 == "y":
                            func = encoding_circuit_active.ryy_entangling
                        elif character_iter_1 == "z" and character_iter_2 == "z":
                            func = encoding_circuit_active.rzz_entangling
                        elif character_iter_1 == "z" and character_iter_2 == "x":
                            func = encoding_circuit_active.rzx_entangling
                        else:
                            raise ValueError("Unknown rotation gate.")

                        # set entangling strategy to "NN" and there is no map given (on default)
                        ent_strategy = "NN"
                        given_map = False
                        # stores the index of the first open bracket in the word (e.g. crx(...) so the index is 3)
                        open_bracket_index = string_iterator + 3
                        end_word = get_closing_bracket_index(gate_layers, open_bracket_index)

                        # Now check, if there are semicolons (semicolons separate parameters from the map and from the entangling strategy)
                        # So that means we have to check three different cases:
                        # 1st: There is no semicolon: So there is no map and no given strategy
                        # 2nd: There is one semicolon: That can either mean, there is a given strategy or a given map
                        # 3nd: There are two semicolons: So there is a given map and a given strategy
                        semicolon1 = ";" in gate_layers[string_iterator:end_word]
                        if semicolon1:
                            semicolon1_index = gate_layers.index(";", string_iterator)
                            # Store the parameters in a list:
                            param_vector_word_with_commas = gate_layers[
                                (string_iterator + 4) : semicolon1_index
                            ]
                            param_vector_name_list = param_vector_word_with_commas.split(",")
                            param_vector_list = []
                            # Assigning the parameter names to the right parameters:
                            for param_vector_name in param_vector_name_list:
                                param_index = encoding_circuit.variable_name_tuple.index(
                                    param_vector_name
                                )
                                param_vector_list.append(
                                    encoding_circuit.variable_groups[param_index]
                                )

                            # if the second semicolon exists, you have to put the map (with "=") first and then the entangling strategy like this: crx(x1,p;=x*y,{x,y};AA)
                            # if the second semicolon doesn't exist, you can also write the entangling strategy without a map
                            semicolon2 = ";" in gate_layers[semicolon1_index + 1 : end_word]
                            if semicolon2:
                                semicolon2_index = gate_layers.index(";", semicolon1_index + 1)
                                if (
                                    gate_layers[semicolon2_index + 1 : semicolon2_index + 3]
                                    == "AA"
                                ):
                                    ent_strategy = "AA"
                                elif (
                                    gate_layers[semicolon2_index + 1 : semicolon2_index + 3]
                                    == "NN"
                                ):
                                    ent_strategy = "NN"
                                else:
                                    raise ValueError("Wrong input1.")
                            if gate_layers[semicolon1_index + 1] == "=":
                                # Evaluates all variables, that are stored in the brackets "{}", and creates a map with the given string of a function
                                given_map = True
                                map_comma_index = gate_layers.index(",", semicolon1_index)
                                map_string = gate_layers[semicolon1_index + 2 : map_comma_index]
                                bra = gate_layers.index("{", map_comma_index)
                                cket = gate_layers.index("}", map_comma_index)
                                map_args = gate_layers[bra + 1 : cket]
                                map_from_string = generate_function(map_string, map_args)
                            elif (
                                gate_layers[semicolon1_index + 1 : semicolon1_index + 3] == "AA"
                                and not semicolon2
                            ):
                                ent_strategy = "AA"
                            elif (
                                gate_layers[semicolon1_index + 1 : semicolon1_index + 3] == "NN"
                                and not semicolon2
                            ):
                                ent_strategy = "NN"
                            else:
                                raise ValueError("Wrong input2.")

                            if given_map:
                                func(
                                    *param_vector_list,
                                    map=map_from_string,
                                    ent_strategy=ent_strategy,
                                )
                            else:
                                func(*param_vector_list, ent_strategy=ent_strategy)

                        else:
                            # So there is no semicolon. That means there must be exactly one parameter vector and the default entangling strategy is NN:
                            param_vector_name = gate_layers[(string_iterator + 4) : end_word]
                            param_index = encoding_circuit.variable_name_tuple.index(
                                param_vector_name
                            )
                            param_vector = encoding_circuit.variable_groups[param_index]
                            func(param_vector)
                        string_iterator = end_word + 1
                    elif character_iter_1 == "p":
                        if string_iterator + 2 < len(gate_layers):
                            character_iter_2 = gate_layers[string_iterator + 2]
                        else:
                            raise ValueError("Wrong phase entangling input.")
                        # set entangling strategy to "NN" and there is no map given (on default)
                        ent_strategy = "NN"
                        given_map = False
                        # stores the index of the first open bracket in the word (e.g. cp(...) so the index is 2)
                        open_bracket_index = string_iterator + 2
                        end_word = get_closing_bracket_index(gate_layers, open_bracket_index)

                        # Now check, if there are semicolons (semicolons separate parameters from the map and from the entangling strategy)
                        # So that means we have to check three different cases:
                        # 1st: There is no semicolon: So there is no map and no given strategy
                        # 2nd: There is one semicolon: That can either mean, there is a given strategy or a given map
                        # 3nd: There are two semicolons: So there is a given map and a given strategy
                        semicolon1 = ";" in gate_layers[string_iterator:end_word]
                        if semicolon1:
                            semicolon1_index = gate_layers.index(";", string_iterator)
                            # Store the parameters in a list:
                            param_vector_word_with_commas = gate_layers[
                                (string_iterator + 3) : semicolon1_index
                            ]
                            param_vector_name_list = param_vector_word_with_commas.split(",")
                            param_vector_list = []
                            # Assigning the parameter names to the right parameters:
                            for param_vector_name in param_vector_name_list:
                                param_index = encoding_circuit.variable_name_tuple.index(
                                    param_vector_name
                                )
                                param_vector_list.append(
                                    encoding_circuit.variable_groups[param_index]
                                )

                            # if the second semicolon exists, you have to put the map (with "=") first and then the entangling strategy like this: cp(x1,p;=x*y,{x,y};AA)
                            # if the second semicolon doesn't exist, you can also write the entangling strategy without a map
                            semicolon2 = ";" in gate_layers[semicolon1_index + 1 : end_word]
                            if semicolon2:
                                semicolon2_index = gate_layers.index(";", semicolon1_index + 1)
                                if (
                                    gate_layers[semicolon2_index + 1 : semicolon2_index + 3]
                                    == "AA"
                                ):
                                    ent_strategy = "AA"
                                elif (
                                    gate_layers[semicolon2_index + 1 : semicolon2_index + 3]
                                    == "NN"
                                ):
                                    ent_strategy = "NN"
                                else:
                                    raise ValueError("Wrong input1.")

                            if gate_layers[semicolon1_index + 1] == "=":
                                # Evaluates all variables, that are stored in the brackets "{}", and creates a map with the given string of a function
                                given_map = True
                                map_comma_index = gate_layers.index(",", semicolon1_index)
                                map_string = gate_layers[semicolon1_index + 2 : map_comma_index]
                                bra = gate_layers.index("{", map_comma_index)
                                cket = gate_layers.index("}", map_comma_index)
                                map_args = gate_layers[bra + 1 : cket]
                                map_from_string = generate_function(map_string, map_args)
                            elif (
                                gate_layers[semicolon1_index + 1 : semicolon1_index + 3] == "AA"
                                and not semicolon2
                            ):
                                ent_strategy = "AA"
                            elif (
                                gate_layers[semicolon1_index + 1 : semicolon1_index + 3] == "NN"
                                and not semicolon2
                            ):
                                ent_strategy = "NN"
                            else:
                                raise ValueError("Wrong input2.")

                            if given_map:
                                encoding_circuit_active.cp_entangling(
                                    *param_vector_list,
                                    map=map_from_string,
                                    ent_strategy=ent_strategy,
                                )
                            else:
                                encoding_circuit_active.cp_entangling(
                                    *param_vector_list, ent_strategy=ent_strategy
                                )
                        else:
                            # So there is no semicolon. That means there must be exactly one parameter vector and the default entangling strategy is NN:
                            param_vector_name = gate_layers[(string_iterator + 3) : end_word]
                            param_index = encoding_circuit.variable_name_tuple.index(
                                param_vector_name
                            )
                            param_vector = encoding_circuit.variable_groups[param_index]
                            encoding_circuit_active.cp_entangling(param_vector)
                        string_iterator = end_word + 1
                    elif character_iter_1 == "u":
                        if string_iterator + 2 < len(gate_layers):
                            character_iter_2 = gate_layers[string_iterator + 2]
                        else:
                            raise ValueError("Wrong phase entangling input.")
                        # stores the index of the first open bracket in the word (e.g. cu(...) so the index is 2)
                        open_bracket_index = string_iterator + 2
                        end_word = get_closing_bracket_index(gate_layers, open_bracket_index)
                        semicolon1 = ";" in gate_layers[string_iterator:end_word]
                        if semicolon1:
                            semicolon1_index = gate_layers.index(";", string_iterator)
                            # Store the parameters in a list:
                            param_vector_word_with_commas = gate_layers[
                                (string_iterator + 3) : semicolon1_index
                            ]
                            param_vector_name_list = param_vector_word_with_commas.split(",")
                            param_vector_list = []
                            # Assigning the parameter names to the right parameters:
                            for param_vector_name in param_vector_name_list:
                                param_index = encoding_circuit.variable_name_tuple.index(
                                    param_vector_name
                                )
                                param_vector_list.append(
                                    encoding_circuit.variable_groups[param_index]
                                )
                            if gate_layers[semicolon1_index + 1 : semicolon1_index + 3] == "AA":
                                encoding_circuit_active.cu_entangling(
                                    *param_vector_list, ent_strategy="AA"
                                )
                            elif gate_layers[semicolon1_index + 1 : semicolon1_index + 3] == "NN":
                                encoding_circuit_active.cu_entangling(
                                    *param_vector_list, ent_strategy="NN"
                                )
                            else:
                                raise ValueError("Unknown entangling strategy input.")
                        else:
                            param_vector_word_with_commas = gate_layers[
                                (string_iterator + 3) : end_word
                            ]
                            param_vector_name_list = param_vector_word_with_commas.split(",")
                            param_vector_list = []
                            # Assigning the parameter names to the right parameters:
                            for param_vector_name in param_vector_name_list:
                                param_index = encoding_circuit.variable_name_tuple.index(
                                    param_vector_name
                                )
                                param_vector_list.append(
                                    encoding_circuit.variable_groups[param_index]
                                )
                            encoding_circuit_active.cu_entangling(*param_vector_list)
                        string_iterator = end_word + 1
                    else:
                        raise ValueError("Unknown entangling operation.")
            else:
                raise ValueError(
                    character_iter + " is an unknown operation input or an unknown character."
                )
        return encoding_circuit

    def to_encoding_circuit(
        self,
        feature_variable_group: Union[VariableGroup, list],
        parameters_variable_group: Union[VariableGroup, list],
    ):
        return ConvertedLayeredEncodingCircuit(
            self, feature_variable_group, parameters_variable_group
        )


class LayerPQC(LayeredPQC):
    """
    default class for a layer: the user is able to build his one list of operations and this list can be added to the main class LayeredEncodingCircuit
    """

    def __init__(self, encoding_circuit: LayeredPQC):
        super().__init__(encoding_circuit.num_qubits, encoding_circuit.variable_groups)

    def add_operation(self, operation: _operation):
        """
        like the parent add_operation method with the exception, that we mustn't count the variable groups up, otherwise it would count once too much
        """
        self.operation_list.append(operation)


class ConvertedLayeredEncodingCircuit(EncodingCircuitBase):
    """
    Data structure for converting a LayeredPQC structure into sqlearn encoding circuit structure.
    The programmer specifies, which variable groups are considered as features
    and which are parameters

    Args:
        layered_pqc [LayeredPQC]: Layered PQC that should be converted
        feature_variable_group Union[VariableGroup,list]: List of variable groups that
            are considered as the feature variable.
        parameters_variable_group Union[VariableGroup,list]: List of variable groups that
            are considered as the parameter variable.
    """

    def __init__(
        self,
        layered_pqc: LayeredPQC,
        feature_variable_group: Union[VariableGroup, list],
        parameters_variable_group: Union[VariableGroup, list],
    ) -> None:
        self._layered_pqc = layered_pqc

        if isinstance(feature_variable_group, VariableGroup):
            self._feature_variable_group = [feature_variable_group]
        else:
            self._feature_variable_group = feature_variable_group

        if isinstance(parameters_variable_group, VariableGroup):
            self._parameters_variable_group = [parameters_variable_group]
        else:
            self._parameters_variable_group = parameters_variable_group

    @property
    def num_qubits(self) -> int:
        """Returns number of qubits of the Layered Encoding Circuit"""
        return self._layered_pqc.num_qubits

    @property
    def num_features(self) -> int:
        """Returns number of features of the Layered Encoding Circuit"""
        num_features = 0
        for vg in self._feature_variable_group:
            num_features += self._layered_pqc.get_number_of_variables(vg)
        return num_features

    @property
    def num_parameters(self) -> int:
        """Returns number of parameters of the Layered Encoding Circuit"""
        num_parameters = 0
        for vg in self._parameters_variable_group:
            num_parameters += self._layered_pqc.get_number_of_variables(vg)
        return num_parameters

    def get_circuit(
        self,
        features: Union[Parameters, np.ndarray],
        parameters: Union[Parameters, np.ndarray],
    ) -> QuantumCircuit:
        """
        Returns the circuit of the Layered Encoding Circuit

        Args:
            features Union[Parameters,np.ndarray]: Input vector of the features
                from which the gate inputs are obtained
            param_vec Union[Parameters,np.ndarray]: Input vector of the parameters
                from which the gate inputs are obtained

        Return:
            Returns the circuit in qiskit QuantumCircuit format
        """
        split = []
        feature_name = []
        index_offset = 0
        for vg in self._feature_variable_group:
            index_offset += self._layered_pqc.get_number_of_variables(vg)
            split.append(index_offset)
            feature_name.append(vg.variable_name)
        split_features = np.split(features, split)

        split = []
        parameter_name = []
        index_offset = 0
        for vg in self._parameters_variable_group:
            index_offset += self._layered_pqc.get_number_of_variables(vg)
            split.append(index_offset)
            parameter_name.append(vg.variable_name)
        split_parameters = np.split(parameters, split)

        vg_dict = dict(zip(feature_name, split_features))
        vg_dict.update(dict(zip(parameter_name, split_parameters)))

        input_list = []
        for name in self._layered_pqc.variable_name_tuple:
            input_list.append(vg_dict[name])

        return self._layered_pqc.get_circuit(*input_list)


class LayeredEncodingCircuit(EncodingCircuitBase):
    r"""
    A class for a simple creation of layered encoding circuits.

    Gates are added to all qubits by calling the associated function similar to Qiskit's circuits.
    Single qubit gates are added to all qubits, while two qubits gates can be added with different
    entanglement patterns. The implemented one and two qubit gates are listed below.

    Some gates have a input variable, as for example rotation gates, that can be set by supplying
    the string ``"x"`` for feature or ``"p"`` for parameter. Non-linear mapping can
    be added by setting the map variable ``map=``. Two qubit gates can be placed either
    in a nearest-neighbor ``NN`` or a all to all entangling pattern ``AA``.

    **Simple Layered Encoding Circuit**

    .. jupyter-execute::

        from squlearn.encoding_circuit import LayeredEncodingCircuit
        encoding_circuit = LayeredEncodingCircuit(num_qubits=4)
        encoding_circuit.H()
        encoding_circuit.Rz("x")
        encoding_circuit.Ry("p")
        encoding_circuit.cx_entangling("NN")
        encoding_circuit.draw("mpl", num_features=2)


    **Create a layered encoding circuit with non-linear input encoding**

    It is also possible to define a non-linear function for encoding variables in gates by
    supplying a function for the encoding as the second argument. Since the circuit is built
    with symbolic parameters, custom functions must use symbolic-aware functions
    (e.g. from :mod:`squlearn.util.symbolic_math` or ``sympy``) instead of ``np.*`` calls.
    Passing a NumPy function directly, e.g. ``encoding=np.arccos``, is still supported.

    .. jupyter-execute::

        from squlearn.encoding_circuit import LayeredEncodingCircuit
        from squlearn.util.symbolic_math import arccos

        def func(a,b):
            return a*arccos(b)

        encoding_circuit = LayeredEncodingCircuit(num_qubits=4)
        encoding_circuit.H()
        encoding_circuit.Rz("p","x",encoding=func)
        encoding_circuit.cx_entangling("NN")
        encoding_circuit.draw("mpl", num_features=2)


    **Create a layered encoding circuit with layers**

    Furthermore, it is possible to define layers and repeat them.

    .. jupyter-execute::

        from squlearn.encoding_circuit import LayeredEncodingCircuit
        from squlearn.encoding_circuit.layered_encoding_circuit import Layer
        encoding_circuit = LayeredEncodingCircuit(num_qubits=4)
        encoding_circuit.H()
        layer = Layer(encoding_circuit)
        layer.Rz("x")
        layer.Ry("p")
        layer.cx_entangling("NN")
        encoding_circuit.add_layer(layer,num_layers=3)
        encoding_circuit.draw("mpl", num_features=2)


    **Create a layered encoding circuit from string**

    Another very useful feature is the creation from encoding circuits from strings.
    This can be achieved by the function ``LayeredEncodingCircuit.from_string()``.

    Gates are separated by ``-``, layers can be specified by ``N[...]`` where ``N`` is the
    number of repetitions. The entangling strategy can be set by adding ``NN`` or ``AA``.
    Adding a encoding function is possible by adding a ``=`` and the function definition as a
    string. The variables used in the function are given within curly brackets,
    e.g. ``crz(p;=a*np.arccos(b),{y,x};NN)``.

    The following strings are used for the gates:

    .. list-table:: Single qubit gates and their string representation
        :widths: 15 25 15 25 15 25
        :header-rows: 1

        * - String
          - Function
          - String
          - Function
          - String
          - Function
        * - ``"H"``
          - :meth:`H`
          - ``"I"``
          - :meth:`I`
          - ``"P"``
          - :meth:`P`
        * - ``"Rx"``
          - :meth:`Rx`
          - ``"Ry"``
          - :meth:`Ry`
          - ``"Rz"``
          - :meth:`Rz`
        * - ``"S"``
          - :meth:`S`
          - ``"Sc"``
          - :meth:`S_conjugate`
          - ``"T"``
          - :meth:`T`
        * - ``"Tc"``
          - :meth:`T_conjugate`
          - ``"U"``
          - :meth:`U`
          - ``"X"``
          - :meth:`X`
        * - ``"Y"``
          - :meth:`Y`
          - ``"Z"``
          - :meth:`Z`
          -
          -

    .. list-table:: Two qubit gates and their string representation
        :widths: 25 25 25 25 25 25
        :header-rows: 1

        * - String
          - Function
          - String
          - Function
          - String
          - Function
        * - ``"ch"``
          - :meth:`ch_entangling`
          - ``"cx"``
          - :meth:`cx_entangling`
          - ``"cy"``
          - :meth:`cy_entangling`
        * - ``"cz"``
          - :meth:`cz_entangling`
          - ``"s"``
          - :meth:`swap`
          - ``"cp"``
          - :meth:`cp_entangling`
        * - ``"crx"``
          - :meth:`crx_entangling`
          - ``"cry"``
          - :meth:`cry_entangling`
          - ``"crz"``
          - :meth:`crz_entangling`
        * - ``"rxx"``
          - :meth:`rxx_entangling`
          - ``"ryy"``
          - :meth:`ryy_entangling`
          - ``"rzz"``
          - :meth:`rzz_entangling`
        * - ``"rzx"``
          - :meth:`rzx_entangling`
          - ``"cu"``
          - :meth:`cu_entangling`
          -
          -

    .. jupyter-execute::

        from squlearn.encoding_circuit import LayeredEncodingCircuit
        encoding_circuit = LayeredEncodingCircuit.from_string(
            "Ry(p)-3[Rx(p,x;=y*np.arccos(x),{y,x})-crz(p)]-Ry(p)", num_qubits=4)
        encoding_circuit.draw("mpl", num_features=1)

    Args:
        num_qubits (int): Number of qubits of the encoding circuit
        num_features (int): Dimension of the feature vector (default: None)
        feature_str (str): Label for identifying the feature variable group (default: ``"x"``).
        parameter_str (str): Label for identifying the parameter variable group (default: ``"p"``).
    """

    def __init__(
        self,
        num_qubits: int,
        num_features: int = None,
        feature_str: str = "x",
        parameter_str: str = "p",
        **kwargs,
    ) -> None:
        super().__init__(num_qubits, num_features)
        self._feature_str = feature_str
        self._parameter_str = parameter_str
        self._encoding_circuit_str = ""
        self._num_params = None
        self._num_encoding_slots = 0

        self._stored_operations = []
        self._stored_layers = []
        self._layered_pqc_params = {}

        if kwargs:
            self.set_params(**kwargs)

    @property
    def num_parameters(self) -> int:
        """Returns number of parameters of the Layered Encoding Circuit"""
        if self._num_params is not None:
            return self._num_params
        raise ValueError("LayeredPQC is not initialized.")

    @property
    def num_encoding_slots(self) -> int:
        """Returns number of encoding slots of the Layered Encoding Circuit"""
        if self._num_encoding_slots is not None:
            return self._num_encoding_slots
        raise ValueError("LayeredPQC is not initialized.")

    @property
    def feature_str(self) -> str:
        """Returns the feature string"""
        return self._feature_str

    @property
    def parameter_str(self) -> str:
        """Returns the parameter string"""
        return self._parameter_str

    def __sklearn_clone__(self):
        """Preserve the circuit definition when cloning with scikit-learn.

        Gates and repeated layers can be added after construction, so constructor
        parameters alone cannot reconstruct the circuit.

        Returns:
            LayeredEncodingCircuit: An independent copy of the circuit and its layers.
        """
        return copy.deepcopy(self)

    def get_params(self, deep: bool = True) -> dict:
        params = {
            "num_qubits": self._num_qubits,
            "num_features": self._num_features,
            "feature_str": self._feature_str,
            "parameter_str": self._parameter_str,
        }
        if deep:
            params.update(self._layered_pqc_params)

        return params

    def set_params(self, **params):
        super().set_params(**params)

        dict_layered_pqc = {}
        for key in params.keys():
            if key in self._layered_pqc_params.keys():
                dict_layered_pqc[key] = params[key]
        self._layered_pqc_params.update(**dict_layered_pqc)

        return self

    def generate_initial_parameters(self, num_features, seed=None):
        # build the LayeredPQC to set the number of parameters
        if self._num_params is None:
            self._build_layered_pqc(num_features)
        return super().generate_initial_parameters(num_features, seed)

    def get_circuit(
        self,
        features: Union[Parameters, np.ndarray],
        parameters: Union[Parameters, np.ndarray],
    ) -> QuantumCircuit:
        """
        Returns the circuit of the Layered Encoding Circuit

        Args:
            features Union[Parameters,np.ndarray]: Input vector of the features
                from which the gate inputs are obtained
            param_vec Union[Parameters,np.ndarray]: Input vector of the parameters
                from which the gate inputs are obtained

        Return:
            Returns the circuit in qc_executor QuantumCircuit format
        """
        num_features = extract_num_features(features)
        layered_pqc = self._build_layered_pqc(num_features)
        self._check_feature_consistency(features)

        return layered_pqc.get_circuit(features, parameters)

    def _build_layered_pqc(self, num_features: int) -> LayeredPQC:
        """
        Build the LayeredPQC. Apply all stored operations to it and return the LayeredPQC

        Args:
            num_features (int): Number of features of the encoding circuit

        Returns:
            LayeredPQC: LayeredPQC object that contains the encoding circuit
        """
        x = VariableGroup(self._feature_str, size=num_features)
        p = VariableGroup(self._parameter_str)
        self._num_encoding_slots = 0

        if self._encoding_circuit_str != "":
            layered_pqc = LayeredPQC.from_string(
                self._num_qubits, self._encoding_circuit_str, (x, p)
            )
            self._num_encoding_slots = self._parse_circuit_string() * self.num_qubits
        else:
            layered_pqc = LayeredPQC(self._num_qubits, (x, p))
            variable_groups = {self._feature_str: x, self._parameter_str: p}

            if len(self._stored_operations) != 0:
                # apply all stored operations to the LayeredPQC
                for op, args, kwargs in self._stored_operations:
                    resolved_args = [self._resolve_arg(arg, variable_groups) for arg in args]
                    self._count_encoding_slots(resolved_args)
                    getattr(layered_pqc, op)(*resolved_args, **kwargs)

            # apply all stored layers with their respective operations stored in the layer and the number of repetitions
            if len(self._stored_layers) != 0:
                for layer, num_layers in self._stored_layers:
                    layer_pqc = layer._build_layer_pqc(layered_pqc, variable_groups)
                    # add the num_encoding_slots of the layer to the total number of encoding slots
                    self._num_encoding_slots += layer.num_encoding_slots * num_layers
                    layered_pqc.add_layer(layer_pqc, num_layers)

        # update the number of parameters
        self._num_params = layered_pqc.get_number_of_variables(p)

        # update the LayeredPQC parameters
        layered_pqc.set_params(**self._layered_pqc_params)
        self._layered_pqc_params = layered_pqc.get_params()

        return layered_pqc

    @classmethod
    def from_string(
        cls,
        encoding_circuit_str: str,
        num_qubits: int,
        num_features: int = None,
        feature_str: str = "x",
        parameter_str: str = "p",
        num_layers: int = 1,
    ):
        """
        Constructs a Layered Encoding Circuit through a given string of gates.

        Args:
            encoding_circuit_str (str): String that specifies the encoding circuit
            num_qubits (int): Number of qubits in the encoding circuit
            num_features (int): Dimension of the feature vector. (default: None)
            feature_str (str): String that is used in encoding_circuit_str to label features (default: 'x')
            parameter_str (str): String that is used in encoding_circuit_str to label parameters (default: 'p')
            num_layers (int): Number of layers, i.e., the number of repetitions of the encoding circuit (default: 1)

        Returns:
            Returns a LayeredEncodingCircuit object that contains the specified encoding circuit.

        """

        layered_encoding_circuit = cls(num_qubits, num_features, feature_str, parameter_str)
        if num_layers > 1:
            layered_encoding_circuit._layered_pqc_params["num_layers"] = num_layers
        layered_encoding_circuit._encoding_circuit_str = encoding_circuit_str

        return layered_encoding_circuit

    def add_layer(self, layer, num_layers=1) -> None:
        """
        Add a layer `num_layers` times.

        Args:
            layer: Layer structure
            num_layers (int): Number of times that the layer is repeated

        """
        self._stored_layers.append((layer, num_layers))

    def _count_encoding_slots(self, *variable):
        """
        Internal function to count the number of encoding slots
        """
        for var in variable:
            if isinstance(var, VariableGroup):
                if var.variable_name == self._feature_str:
                    self._num_encoding_slots += self.num_qubits

            elif isinstance(var, list):
                for v in var:
                    if isinstance(v, VariableGroup):
                        if v.variable_name == self._feature_str:
                            self._num_encoding_slots += self.num_qubits

    def _parse_circuit_string(self) -> int:
        """
        Parse a circuit string and return the number of encoding slots per qubit.
        """
        return self._parse_circuit_string_part(self._encoding_circuit_str, self._feature_str)

    def _parse_circuit_string_part(self, s: str, feature_str: str) -> int:
        """
        Recursively parses a segment of the circuit string and returns the total count
        of encoding slots found. The string is split by '-' except when inside square brackets.

        Args:
            s (str): The circuit string segment to parse.
            feature_str (str): The feature variable name to look for in gate parameters.

        Returns:
            int: The total number of encoding slots found in this string segment.
        """
        # Remove whitespace for easier processing
        s = s.replace(" ", "")
        tokens = []
        token = ""
        bracket_level = 0
        # Split by '-' but ignore '-' inside square brackets
        for char in s:
            if char == "[":
                bracket_level += 1
                token += char
            elif char == "]":
                bracket_level -= 1
                token += char
            elif char == "-" and bracket_level == 0:
                if token:
                    tokens.append(token)
                token = ""
            else:
                token += char
        if token:
            tokens.append(token)

        total = 0
        for token in tokens:
            total += self._parse_circuit_string_token(token, feature_str)
        return total

    def _parse_circuit_string_token(self, token: str, feature_str: str) -> int:
        """
        Parses a single token from the circuit string and returns the count of encoding slots
        from that token. A token can represent:
        - A gate call (e.g., "Rx(p,x;=y*np.arccos(x),{y,x})")
        - A repeated layer block (e.g., "3[ ... ]")
        - A simple layer block (e.g., "[ ... ]")

        An encoding slot is counted if the gate's parameter list contains exactly the feature_str.

        Args:
            token (str): The token string to parse.
            feature_str (str): The feature variable name to count.

        Returns:
            int: The count of encoding slots from this token.
        """
        # Check for a repetition layer, e.g., "3[ ... ]"
        rep_match = re.fullmatch(r"(\d+)\[(.*)\]", token)
        if rep_match:
            rep = int(rep_match.group(1))
            inner = rep_match.group(2)
            count_inner = self._parse_circuit_string_part(inner, feature_str)
            return rep * count_inner

        # Check if the entire token is enclosed in square brackets: "[ ... ]"
        bracket_match = re.fullmatch(r"\[(.*)\]", token)
        if bracket_match:
            inner = bracket_match.group(1)
            return self._parse_circuit_string_part(inner, feature_str)

        # Otherwise, assume the token is a gate call with parentheses, e.g., "GateName(...)".
        paren_index = token.find("(")
        if paren_index == -1 or not token.endswith(")"):
            # kein gültiger Gate-Aufruf, daher 0
            return 0

        # Extract the gate parameter list
        params_str = token[paren_index + 1 : -1]

        # Split the parameter list by comma or semicolon
        parts = re.split(r"[;,]", params_str)
        for p in parts:
            if p.strip() == feature_str:
                return 1
        return 0

    def _str_to_variable_group(
        self, input_string: Union[tuple, str], variable_groups: dict
    ) -> VariableGroup:
        """
        Internal function to convert a string to the
        feature or parameter variable group

        Args:
            input_string (str): String that is either feature_str or parameter_str

        Returns:
            Associated variable group
        """

        if input_string == self._feature_str:
            return variable_groups[self._feature_str]
        elif input_string == self._parameter_str:
            return variable_groups[self._parameter_str]
        elif isinstance(input_string, tuple):
            return tuple(
                [self._str_to_variable_group(str, variable_groups) for str in input_string]
            )
        else:
            raise ValueError("Unknown variable type!")

    def _resolve_arg(self, arg, variable_groups: dict):
        """
        Internal function to resolve the argument of the delayed operations
        """
        if isinstance(arg, str):
            return self._str_to_variable_group(arg, variable_groups)
        elif isinstance(arg, tuple):
            return tuple(self._resolve_arg(a, variable_groups) for a in arg)
        else:
            return arg

    def _param_gate(self, *variable, gate_name, encoding: Union[Callable, None] = None):
        """
        Internal conversion routine for one qubit gates that calls the LayeredPQC routines with the correct
        variable group data
        """
        self._count_encoding_slots(*variable)
        self._stored_operations.append((gate_name, variable, {"map": encoding}))

    def _param_gate_U(self, *variable, gate_name):
        """
        Internal conversion routine for one qubit gates that calls the LayeredPQC routines with the correct
        variable group data
        """
        self._count_encoding_slots(*variable)
        self._stored_operations.append((gate_name, variable, {}))

    def _two_param_gate(
        self, *variable, gate_name, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """
        Internal conversion routine for two qubit gates that calls the LayeredPQC routines with the correct
        variable group data
        """
        self._count_encoding_slots(*variable)
        self._stored_operations.append(
            (gate_name, variable, {"ent_strategy": ent_strategy, "map": encoding})
        )

    def H(self):
        """Adds a layer of H gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("H", [], {}))

    def X(self):
        """Adds a layer of X gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("X", [], {}))

    def Y(self):
        """Adds a layer of Y gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("Y", [], {}))

    def Z(self):
        """Adds a layer of Z gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("Z", [], {}))

    def I(self):
        """Adds a layer of I gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("I", [], {}))

    def S(self):
        """Adds a layer of S gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("S", [], {}))

    def S_conjugate(self):
        """Adds a layer of conjugated S gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("S_conjugate", [], {}))

    def T(self):
        """Adds a layer of T gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("T", [], {}))

    def T_conjugate(self):
        """Adds a layer of conjugated T gates to the Layered Encoding Circuit"""
        self._stored_operations.append(("T_conjugate", [], {}))

    def Rx(self, *variable_str: str, encoding: Union[Callable, None] = None):
        """Adds a layer of Rx gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._param_gate(*variable_str, gate_name="Rx", encoding=encoding)

    def Ry(self, *variable_str, encoding: Union[Callable, None] = None):
        """Adds a layer of Ry gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._param_gate(*variable_str, gate_name="Ry", encoding=encoding)

    def Rz(self, *variable_str, encoding: Union[Callable, None] = None):
        """Adds a layer of Rz gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._param_gate(*variable_str, gate_name="Rz", encoding=encoding)

    def P(self, *variable_str, encoding: Union[Callable, None] = None):
        """Adds a layer of P gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._param_gate(*variable_str, gate_name="P", encoding=encoding)

    def U(self, *variable_str):
        """Adds a layer of U gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._param_gate_U(*variable_str, gate_name="U")

    def ch_entangling(self, ent_strategy="NN"):
        """Adds a layer of controlled H gates to the Layered Encoding Circuit

        Args:
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
        """
        self._stored_operations.append(("ch_entangling", [], {"ent_strategy": ent_strategy}))

    def cx_entangling(self, ent_strategy="NN"):
        """Adds a layer of controlled X gates to the Layered Encoding Circuit

        Args:
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
        """
        self._stored_operations.append(("cx_entangling", [], {"ent_strategy": ent_strategy}))

    def cy_entangling(self, ent_strategy="NN"):
        """Adds a layer of controlled Y gates to the Layered Encoding Circuit

        Args:
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
        """
        self._stored_operations.append(("cy_entangling", [], {"ent_strategy": ent_strategy}))

    def cz_entangling(self, ent_strategy="NN"):
        """Adds a layer of controlled Z gates to the Layered Encoding Circuit

        Args:
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
        """
        self._stored_operations.append(("cz_entangling", [], {"ent_strategy": ent_strategy}))

    def swap(self, ent_strategy="NN"):
        """Adds a layer of swap gates to the Layered Encoding Circuit

        Args:
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
        """
        self._stored_operations.append(("swap", [], {"ent_strategy": ent_strategy}))

    def cp_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of controlled P gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """

        self._two_param_gate(
            *variable_str,
            gate_name="cp_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def crx_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of controlled Rx gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="crx_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def cry_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of controlled Ry gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="cry_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def crz_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of controlled Rz gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="crz_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def rxx_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of Rxx gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="rxx_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def ryy_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of Ryy gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="ryy_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def rzx_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of Rzx gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="rzx_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def rzz_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of Rzz gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="rzz_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )

    def cu_entangling(
        self, *variable_str, ent_strategy="NN", encoding: Union[Callable, None] = None
    ):
        """Adds a layer of controlled U gates to the Layered Encoding Circuit

        Args:
            variable_str (str): Labels of variables that are used in the gate
            ent_strategy (str): Entanglement strategy that is used to determine the entanglement,
                                either ``"NN"`` or ``"AA"``.
            encoding (Callable): Encoding function that is applied to the variables, input in the
                                 same order as the given labels in variable_str
        """
        self._two_param_gate(
            *variable_str,
            gate_name="cu_entangling",
            ent_strategy=ent_strategy,
            encoding=encoding,
        )


class Layer(LayeredEncodingCircuit):
    """Class for defining a Layer of the Layered Encoding Circuit"""

    def __init__(self, encoding_circuit: LayeredEncodingCircuit):
        super().__init__(
            encoding_circuit.num_qubits,
            encoding_circuit.num_features,
            encoding_circuit._feature_str,
            encoding_circuit._parameter_str,
        )

    def _build_layer_pqc(
        self, layered_pqc: LayeredPQC, variable_groups: tuple[VariableGroup, VariableGroup]
    ) -> LayerPQC:
        layer_pqc = LayerPQC(layered_pqc)
        if len(self._stored_operations) != 0:
            # apply all stored operations to the LayerPQC
            for op, args, kwargs in self._stored_operations:
                resolved_args = [self._resolve_arg(arg, variable_groups) for arg in args]
                getattr(layer_pqc, op)(*resolved_args, **kwargs)

        return layer_pqc


class _operation_layer:
    """
    class for the operation_list in LayeredPQC. Stores layers of operations, which are created by the Layer class.
    """

    def __init__(self, layer: LayerPQC, num_layers: int = 1, layer_number: int = 1) -> None:
        self.layer = layer
        self.num_layers = num_layers
        self.layer_number = layer_number

    def change_qubits(self, value):
        """
        This method is called by the set_params method, if the user changes the number of qubits of the whole encoding circuit.
        """
        # increases or decreases how often variable groups are used depending on the entangling strategy:
        # for i in range(self.num_layers):
        for operation in self.layer.operation_list:
            var_group_tuple = operation.variablegroup_tuple
            operation.num_qubits = value
            if var_group_tuple is not None:
                if operation.ent_strategy is None:
                    for var_group in var_group_tuple:
                        var_group.increase_used_number_of_variables(
                            self.num_layers * (value - self.layer.num_qubits)
                        )
                elif operation.ent_strategy == "NN":
                    for var_group in var_group_tuple:
                        var_group.increase_used_number_of_variables(
                            self.num_layers * (value - self.layer.num_qubits)
                        )
                else:  # That should be the "AA" case:
                    for var_group in var_group_tuple:
                        old_num_of_variables = sum(x for x in range(1, self.layer.num_qubits))
                        new_num_of_variables = sum(x for x in range(1, value))
                        var_group.increase_used_number_of_variables(
                            self.num_layers * (new_num_of_variables - old_num_of_variables)
                        )
        self.layer._num_qubits = value

    def change_num_layers(self, value):
        """
        This method is called by the set_params method, if the user changes the number of layers of the layer attribute of this operation_layer object (self).
        """
        # It's simliar to the algorithm in add_operation but with the exception that we multiply the number of variables with the difference between the new and the old number of layers:
        num_layers_difference = value - self.num_layers
        num_qubits = self.layer.num_qubits
        for layer_operation in self.layer.operation_list:
            variablegroup_tuple = layer_operation.variablegroup_tuple
            if variablegroup_tuple is not None:
                if layer_operation.ent_strategy is None:
                    number_of_variables = num_qubits
                elif layer_operation.ent_strategy == "NN":
                    number_of_variables = num_qubits - 1
                else:  # This should be the "AA" case:
                    number_of_variables = sum(x for x in range(1, num_qubits))
                variable_num_list = [
                    num_layers_difference * number_of_variables
                    for i in range(len(variablegroup_tuple))
                ]
                iteration_counter = 0
                for variablegroup in variablegroup_tuple:
                    variablegroup.increase_used_number_of_variables(
                        variable_num_list[iteration_counter]
                    )
                    iteration_counter += 1
        self.num_layers = value
