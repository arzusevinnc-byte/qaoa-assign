"""Hardware module: preparing and running QAOA circuits on real backends."""

from __future__ import annotations

import numpy as np
from qiskit import transpile


def prepare_circuit(ansatz, backend=None, optimization_level: int = 3, **transpile_kwargs):
    """Add measurements to the LOGICAL qubits, then transpile.

    Measuring before transpilation keeps the classical register at n^2 bits
    in logical order, regardless of how the transpiler maps qubits onto the
    physical device.
    """
    circuit = ansatz.copy()
    circuit.measure_all()
    return transpile(circuit, backend=backend, optimization_level=optimization_level,
                     **transpile_kwargs)


def sample_batch(sampler, circuit, parameter_sets, shots: int = 1000) -> list[dict]:
    """Run several parameter sets in ONE job (one PUB with a parameter array)
    and return a list of counts dictionaries, one per parameter set."""
    values = np.atleast_2d(np.asarray(parameter_sets, dtype=float))
    result = sampler.run([(circuit, values)], shots=shots).result()
    bit_array = result[0].data.meas
    return [bit_array.get_counts(i) for i in range(len(values))]


def circuit_stats(circuit, two_qubit_gates=("rxx", "rzz", "cz", "cx", "ecr")) -> dict:
    ops = circuit.count_ops()
    return dict(depth=circuit.depth(),
                two_qubit=int(sum(ops.get(g, 0) for g in two_qubit_gates)),
                ops={k: int(v) for k, v in ops.items()})
