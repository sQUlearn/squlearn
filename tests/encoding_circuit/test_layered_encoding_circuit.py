import numpy as np
import pytest
from sklearn.base import clone
from qc_executor import QuantumCircuit, Parameters

from squlearn.encoding_circuit import LayeredEncodingCircuit, ChebyshevPQC
from squlearn.encoding_circuit.layered_encoding_circuit import Layer
from squlearn.kernel import FidelityKernel
from squlearn import Executor
from squlearn.kernel import QGPR
from squlearn.util.symbolic_math import arccos


class TestLayeredEncodingCircuit:
    """Test class for LayeredEncodingCircuit."""

    def test_layered_encoding_circuit_gates(self):
        """Test the non-parameterized gates of the LayeredEncodingCircuit."""

        lfm = LayeredEncodingCircuit(num_qubits=4)

        # Test the H gate
        lfm.H()
        expected_circuit = QuantumCircuit(4)
        expected_circuit.h(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the X gate
        lfm.X()
        expected_circuit.x(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the Y gate
        lfm.Y()
        expected_circuit.y(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the Z gate
        lfm.Z()
        expected_circuit.z(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the I gate
        lfm.I()
        expected_circuit.i(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the S gate
        lfm.S()
        expected_circuit.s(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the Sdg gate
        lfm.S_conjugate()
        expected_circuit.sdag(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the T gate
        lfm.T()
        expected_circuit.t(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        # Test the Tdg gate
        lfm.T_conjugate()
        expected_circuit.tdag(range(4))
        assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        kernel = FidelityKernel(lfm, Executor()).evaluate(np.array([[]]), np.array([[]]))
        assert np.allclose(kernel, np.array([1.0]))

    def test_layered_encoding_circuit_param_gates(self):
        """Test the parameterized gates of the LayeredEncodingCircuit."""

        lfm = LayeredEncodingCircuit(num_qubits=4)
        expected_circuit = QuantumCircuit(4)
        p = Parameters("p", 16)
        x = Parameters("x", 2)

        # Test the RX gate
        lfm.Rx("p", encoding=np.arccos)
        for i in range(4):
            expected_circuit.rx(i, arccos(p[i]))

        assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        # Test the RY gate
        lfm.Ry("p", encoding=np.arccos)
        for i in range(4):
            expected_circuit.ry(i, arccos(p[i + 4]))
        assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        # Test the RZ gate
        lfm.Rz("p", encoding=np.arccos)
        for i in range(4):
            expected_circuit.rz(i, arccos(p[i + 8]))
        assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        # Test the Phase gate
        lfm.P("p", encoding=np.arccos)
        for i in range(4):
            expected_circuit.p(i, arccos(p[i + 12]))
        assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        # Test the U gate
        lfm.U(("x", "x", "x"))
        ioff = 0
        for i in range(4):
            expected_circuit.u(i, x[ioff % 2], x[(ioff + 1) % 2], x[(ioff + 2) % 2])
            ioff += 3

        assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        kernel = FidelityKernel(lfm, Executor(), initial_parameters=0.5 * np.ones(16)).evaluate(
            np.ones((1, 2)), np.ones((1, 2))
        )
        assert np.allclose(kernel, np.array([1.0]))

    def test_layered_encoding_circuit_entangling_gates(self):
        """Test the entangling gates of the LayeredEncodingCircuit."""

        def add_NN(gate_function):
            gate_function(0, 1)
            gate_function(2, 3)
            gate_function(1, 2)

        def add_AA(gate_function):
            gate_function(0, 1)
            gate_function(0, 2)
            gate_function(0, 3)
            gate_function(1, 2)
            gate_function(1, 3)
            gate_function(2, 3)

        # Create a LayeredEncodingCircuit with 2 layers and 3 features per layer
        lfm = LayeredEncodingCircuit(num_qubits=4)
        expected_circuit = QuantumCircuit(4)

        lfm_list = [
            lfm.ch_entangling,
            lfm.cx_entangling,
            lfm.cy_entangling,
            lfm.cz_entangling,
            lfm.swap,
        ]
        qiskit_list = [
            expected_circuit.ch,
            expected_circuit.cx,
            expected_circuit.cy,
            expected_circuit.cz,
            expected_circuit.swap,
        ]

        for lfm_gate, qiskit_gate in zip(lfm_list, qiskit_list):
            lfm_gate("NN")
            add_NN(qiskit_gate)
            assert str(lfm.get_circuit([], [])) == str(expected_circuit)

            lfm_gate("AA")
            add_AA(qiskit_gate)
            assert str(lfm.get_circuit([], [])) == str(expected_circuit)

        kernel = FidelityKernel(lfm, Executor()).evaluate(np.array([[]]), np.array([[]]))
        assert np.allclose(kernel, np.array([1.0]))

    def test_layered_encoding_circuit_param_entangling_gates(self):
        """Test the parameterized entangling gates of the LayeredEncodingCircuit."""

        def add_NN(gate_function, p, offset=0):
            gate_function(0, 1, arccos(p[offset]))
            gate_function(2, 3, arccos(p[offset + 1]))
            gate_function(1, 2, arccos(p[offset + 2]))
            return offset + 3

        def add_AA(gate_function, p, offset=0):
            gate_function(0, 1, arccos(p[offset]))
            gate_function(0, 2, arccos(p[offset + 1]))
            gate_function(0, 3, arccos(p[offset + 2]))
            gate_function(1, 2, arccos(p[offset + 3]))
            gate_function(1, 3, arccos(p[offset + 4]))
            gate_function(2, 3, arccos(p[offset + 5]))
            return offset + 6

        # Create a LayeredEncodingCircuit with 2 layers and 3 features per layer
        lfm = LayeredEncodingCircuit(num_qubits=4)
        expected_circuit = QuantumCircuit(4)
        p = Parameters("p", 72)
        x = Parameters("x", 2)
        offset = 0

        lfm_list = [
            lfm.cp_entangling,
            lfm.crx_entangling,
            lfm.cry_entangling,
            lfm.crz_entangling,
            lfm.rxx_entangling,
            lfm.ryy_entangling,
            lfm.rzz_entangling,
            lfm.rzx_entangling,
        ]
        qiskit_list = [
            expected_circuit.cp,
            expected_circuit.crx,
            expected_circuit.cry,
            expected_circuit.crz,
            expected_circuit.rxx,
            expected_circuit.ryy,
            expected_circuit.rzz,
            expected_circuit.rzx,
        ]

        for lfm_gate, qiskit_gate in zip(lfm_list, qiskit_list):
            lfm_gate("p", ent_strategy="NN", encoding=np.arccos)
            offset = add_NN(qiskit_gate, p, offset)
            assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

            lfm_gate("p", ent_strategy="AA", encoding=np.arccos)
            offset = add_AA(qiskit_gate, p, offset)
            assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        kernel = FidelityKernel(lfm, Executor(), initial_parameters=0.5 * np.ones(72)).evaluate(
            np.array([[]]), np.array([[]])
        )
        assert np.allclose(kernel, np.array([1.0]))

        # Won't run because of a bug in qiskit
        # See https://github.com/Qiskit/qiskit/issues/8723

        # ioff = 0
        # lfm.cu_entangling(("x", "x", "x", "x"), ent_strategy="NN")
        # expected_circuit.cu(
        #     x[ioff % 2], x[(ioff + 1) % 2], x[(ioff + 2) % 2], x[(ioff + 3) % 2], 0, 1
        # )
        # expected_circuit.cu(
        #     x[(ioff + 4) % 2], x[(ioff + 5) % 2], x[(ioff + 6) % 2], x[(ioff + 7) % 2], 2, 3
        # )
        # expected_circuit.cu(
        #     x[(ioff + 8) % 2], x[(ioff + 9) % 2], x[(ioff + 10) % 2], x[(ioff + 11) % 2], 1, 2
        # )
        # assert str(lfm.get_circuit(x, p)) == str(expected_circuit)

        # kernel = FidelityKernel(
        #     lfm, Executor("statevector_simulator"), initial_parameters=0.5 * np.ones(72)
        # ).evaluate(np.ones((1, 2)), np.ones((1, 2)))
        # assert np.allclose(kernel, np.array([1.0]))

    def test_from_string(self):
        """Test the from_string method of the LayeredEncodingCircuit."""

        lfm = LayeredEncodingCircuit.from_string(
            "Ry(p)-3[Rx(p,x;=y*np.arccos(x),{y,x})-crz(p)]-Ry(p)", num_qubits=4, num_features=1
        )

        cpqc = ChebyshevPQC(num_qubits=4, num_features=1, num_layers=3, closed=False)

        assert str(lfm.draw(output="text", num_features=1)) == str(
            cpqc.draw(output="text", num_features=1)
        )

        kernel = FidelityKernel(lfm, Executor(), initial_parameters=0.5 * np.ones(29)).evaluate(
            np.array([0.5]), np.array([0.5])
        )
        assert np.allclose(kernel, np.array([1.0]))

    def test_init(self):
        circuit = LayeredEncodingCircuit(num_qubits=2)
        assert circuit.num_qubits == 2

    def test_minimal_fit(self):
        circuit = LayeredEncodingCircuit(num_qubits=2)
        circuit.H()
        layer = Layer(circuit)
        layer.Rz("x")
        layer.Ry("p")
        layer.cx_entangling("NN")
        circuit.add_layer(layer, num_layers=2)

        X_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]])
        y_train = np.array([5, 7, 9, 11, 13])

        kernel = FidelityKernel(encoding_circuit=circuit, executor=Executor())
        estimator = QGPR(quantum_kernel=kernel)

        estimator.fit(X_train, y_train)
        result = estimator.predict(X_train)

        assert np.allclose(result, y_train, atol=1e-3)

    def test_feature_consistency(self):
        circuit = LayeredEncodingCircuit(num_qubits=4, num_features=3)
        circuit.H()
        layer = Layer(circuit)
        layer.Rz("x")
        layer.Ry("p")
        layer.cx_entangling("NN")
        circuit.add_layer(layer)

        features = np.array([0.5, -0.5])

        with pytest.raises(ValueError):
            circuit.get_circuit(features, [])

    def test_set_params_feature_str(self):
        """Test that set_params correctly sets feature_str."""
        circuit = LayeredEncodingCircuit(num_qubits=4)

        # Test setting feature_str
        circuit.set_params(feature_str="y")
        assert circuit.feature_str == "y"
        assert circuit.get_params()["feature_str"] == "y"

    def test_set_params_parameter_str(self):
        """Test that set_params correctly sets parameter_str."""
        circuit = LayeredEncodingCircuit(num_qubits=4)

        # Test setting parameter_str
        circuit.set_params(parameter_str="theta")
        assert circuit.parameter_str == "theta"
        assert circuit.get_params()["parameter_str"] == "theta"

    def test_properties_are_read_only(self):
        """Test that the properties are read-only and cannot be set directly."""
        circuit = LayeredEncodingCircuit(num_qubits=4)

        # Test that feature_str property is read-only
        with pytest.raises(AttributeError):
            circuit.feature_str = "test"

        # Test that parameter_str property is read-only
        with pytest.raises(AttributeError):
            circuit.parameter_str = "test"


def test_clone_preserves_layered_kernel():
    """Cloning a kernel must preserve the circuit specified by its gate string."""
    circuit = LayeredEncodingCircuit.from_string("Ry(x)-cz-Rx(x)", num_qubits=2, num_features=2)
    x = np.array([[0.1, 0.2], [0.4, -0.3], [-0.5, 0.6]])
    kernel = FidelityKernel(circuit, Executor("pennylane"))
    expected = kernel.evaluate(x)
    assert not np.allclose(expected, 1)
    np.testing.assert_allclose(clone(kernel).evaluate(x), expected)


def test_clone_preserves_independent_layers():
    """Clone a circuit built from individual gates and a repeated trainable layer."""
    circuit = LayeredEncodingCircuit(num_qubits=2, num_features=2)
    circuit.H()
    layer = Layer(circuit)
    layer.Rz("x")
    layer.Ry("p")
    circuit.add_layer(layer, num_layers=2)

    cloned = clone(circuit)
    x = np.array([0.1, 0.2])
    params = np.array([0.3, 0.4, 0.5, 0.6])
    expected = circuit.get_circuit(x, params).qiskit_circuit
    assert cloned.get_circuit(x, params).qiskit_circuit == expected
    assert cloned.num_parameters == circuit.num_parameters == 4

    cloned.X()
    assert cloned.get_circuit(x, params).qiskit_circuit != expected
    assert circuit.get_circuit(x, params).qiskit_circuit == expected
