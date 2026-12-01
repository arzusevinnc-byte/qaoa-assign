"""Ansatz module: penalty-based and XY-mixer QAOA circuits."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QAOAAnsatz, StatePreparation
from qiskit.quantum_info import SparsePauliOp

from .problem import var_index


def penalty_qaoa(model: dict, reps: int = 1) -> QAOAAnsatz:
    """Standard QAOA: cost unitary exp(-i*gamma*H) and transverse-field
    mixer exp(-i*beta*sum X), starting from the uniform superposition.

    Parameter order (circuit.parameters): beta[0..p-1], gamma[0..p-1].
    """
    return QAOAAnsatz(cost_operator=model["operator"], reps=reps)


def row_xy_mixer(n: int) -> SparsePauliOp:
    """XY mixer acting within each row: sum over pairs (j<k) in row i of
    (X X + Y Y)/2. It preserves the number of ones in each row, so the row
    constraints are satisfied exactly throughout the evolution."""
    terms = []
    for i in range(n):
        for j in range(n):
            for k in range(j + 1, n):
                a, b = var_index(i, j, n), var_index(i, k, n)
                for pauli in ("X", "Y"):
                    label = ["I"] * (n * n)
                    label[a] = label[b] = pauli
                    terms.append(("".join(reversed(label)), 0.5))
    return SparsePauliOp.from_list(terms)


def row_w_initial_state(n: int) -> QuantumCircuit:
    """Each row prepared in a W state: an equal superposition of the n
    one-hot states. All row constraints hold, and every assignment
    (permutation) has non-zero amplitude, so QAOA does not start trapped
    in a single basis state."""
    amplitudes = np.zeros(2**n)
    amplitudes[[2**j for j in range(n)]] = 1 / np.sqrt(n)
    qc = QuantumCircuit(n * n)
    for i in range(n):
        qubits = [var_index(i, j, n) for j in range(n)]
        qc.append(StatePreparation(amplitudes), qubits)
    return qc


def xy_qaoa(model: dict, reps: int = 1) -> QAOAAnsatz:
    """Constraint-preserving QAOA: row constraints are enforced by the XY
    mixer and a row-wise W initial state; column constraints remain as penalties in the
    cost operator. (Row penalty terms are constant within the row-feasible
    subspace and only contribute a global phase.)"""
    n = model["n"]
    return QAOAAnsatz(cost_operator=model["operator"], reps=reps,
                      mixer_operator=row_xy_mixer(n),
                      initial_state=row_w_initial_state(n))


def build_ansatz(model: dict, reps: int = 1, mixer: str = "x") -> QAOAAnsatz:
    if mixer == "x":
        return penalty_qaoa(model, reps)
    if mixer == "xy":
        return xy_qaoa(model, reps)
    raise ValueError(f"unknown mixer '{mixer}' (use 'x' or 'xy')")
