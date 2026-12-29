.. _kernel_batching:

Fidelity kernel batching
========================

For PennyLane, Qulacs and Pauli-propagation statevector simulators, the fidelity
kernel sends all feature rows to ``qc-executor`` in one statevector call per
input dataset. Qiskit statevector simulators use this path when ``n_jobs != 1``;
the default Qiskit Machine Learning kernel remains unchanged.
When both datasets are identical, it reuses the same statevectors. It then
computes all state overlaps with a NumPy matrix multiplication. This replaces
individual cached statevector calls and Python loops over statevector pairs.

Caching
-------

Result caching is handled transparently by qc-executor when ``caching=True``
is passed to the Executor. The batched statevector evaluation submits all
samples in a single executor call, allowing the executor's built-in result
cache to work effectively across the entire batch. No explicit caching
configuration is needed in FidelityKernel.

Parallelization
---------------

The batch interface does not itself guarantee concurrent execution. The
local qc-executor changes accompanying PR 106 run eligible statevector batches
for all four backends in multiple processes when ``n_jobs`` resolves to more
than one. Qiskit workers perform local statevector simulation, not hardware
execution. PennyLane devices and circuits must be serializable for workers;
some third-party devices may not be. PennyLane shot-based fidelity circuits
use a different execution path.
Changes to expectation-value batch execution can also change the order of
random draws, so seeded finite-shot training results may differ from those
obtained with the released executor.

Using statevector workers
-------------------------

.. code-block:: python

    import numpy as np
    from squlearn.encoding_circuit import ChebyshevPQC
    from squlearn.kernel import FidelityKernel
    from squlearn.util import Executor

    def main():
        executor = Executor("qulacs", n_jobs=4)
        circuit = ChebyshevPQC(num_qubits=4, num_features=2, num_layers=1)
        kernel = FidelityKernel(circuit, executor)
        x = np.random.default_rng(42).uniform(-1, 1, (32, 2))
        matrix = kernel.evaluate(x)
        print(matrix.shape)

    if __name__ == "__main__":
        main()

Replace ``"qulacs"`` with ``"pennylane"``, ``"qiskit"`` or
``"pauli_propagation"`` to use the other supported statevector paths.
Pauli propagation uses an exponentially sized NumPy statevector for fidelity;
its advantage for sparse expectation values does not remove that cost.
Its sQUlearn integration supports exact expectation values, first-order QNN
derivatives and variance, but not finite shots or higher-order QNN derivatives.
Its batched QNN derivatives currently run one parameter row at a time.
Circuits and observables must also be supported by qc-executor's Pauli
propagation backend; not every circuit or measurement supported by other
backends is necessarily supported.

``n_jobs=1`` is the default; ``-1`` uses all detected logical CPUs. Worker
processes are started only for at least 16 parameter combinations, the
qc-executor default threshold. Use the main guard shown above for spawned
workers. Limit workers to the resources allocated to each trial and benchmark
your own workload: process startup and memory costs can outweigh benefits for
small workloads. Statevector storage scales with the number of samples and
``2**num_qubits``, and the output matrix scales with both dataset sizes.
For non-Qulacs workers, limit BLAS/OpenMP thread counts externally (for example
with ``OMP_NUM_THREADS=1`` and ``OPENBLAS_NUM_THREADS=1``) to avoid
oversubscribing CPUs. Qulacs workers apply their own native thread limit.

Development dependency
----------------------

This development branch temporarily depends on the
``feature/batched-parallelism`` branch of qc-executor. The statevector worker
changes in the local qc-executor checkout must first be committed and pushed
to that branch before a fresh Git-based installation can use them. For local
development, install the local qc-executor checkout in the same environment
after installing sQUlearn::

    python -m pip install --no-deps -e /path/to/executor

Alternatively, put its ``src`` directory on ``PYTHONPATH`` while running
sQUlearn.

After qc-executor is released, replace the Git dependency in
``pyproject.toml`` with the released version before publishing sQUlearn.
