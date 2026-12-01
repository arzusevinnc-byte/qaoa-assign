"""Problem module: assignment instances, QUBO and Ising formulations."""

from __future__ import annotations

import itertools

import numpy as np
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.translators import to_ising

# 3x3 benchmark instance used throughout the project
BENCHMARK_3X3 = np.array([[4, 2, 7], [3, 5, 1], [8, 6, 3]])


def random_instance(n: int, seed: int = 42, low: int = 1, high: int = 9) -> np.ndarray:
    """Random integer cost matrix with entries in [low, high]."""
    return np.random.default_rng(seed).integers(low, high + 1, size=(n, n))


def var_name(i: int, j: int) -> str:
    return f"x_{i}_{j}"


def var_index(i: int, j: int, n: int) -> int:
    """Index of variable x_i_j (and of its qubit) in the QUBO/Ising model."""
    return i * n + j


def build_program(cost: np.ndarray) -> QuadraticProgram:
    """Linear assignment problem: each agent (row) gets exactly one task
    (column) and each task is assigned to exactly one agent."""
    cost = np.asarray(cost)
    n = cost.shape[0]
    qp = QuadraticProgram(f"assignment_{n}x{n}")
    for i in range(n):
        for j in range(n):
            qp.binary_var(var_name(i, j))
    qp.minimize(linear={var_name(i, j): float(cost[i, j]) for i in range(n) for j in range(n)})
    for i in range(n):
        qp.linear_constraint({var_name(i, j): 1 for j in range(n)}, "==", 1, f"row_{i}")
    for j in range(n):
        qp.linear_constraint({var_name(i, j): 1 for i in range(n)}, "==", 1, f"col_{j}")
    return qp


def build_model(cost: np.ndarray, penalty: float = 10.0) -> dict:
    """Build the full model: quadratic program, QUBO and Ising operator.

    The QUBO value of any bitstring equals  <z|H|z> + offset.
    """
    qp = build_program(cost)
    qubo = QuadraticProgramToQubo(penalty=penalty).convert(qp)
    operator, offset = to_ising(qubo)
    return dict(cost=np.asarray(cost), n=len(cost), penalty=penalty,
                qp=qp, qubo=qubo, operator=operator, offset=float(offset))


def brute_force_optimum(cost: np.ndarray) -> tuple[float, tuple[int, ...]]:
    """Exact optimum by enumerating all n! permutations (small n only)."""
    n = len(cost)
    best = min(itertools.permutations(range(n)),
               key=lambda perm: sum(cost[i, perm[i]] for i in range(n)))
    return float(sum(cost[i, best[i]] for i in range(n))), best


def state_tables(model: dict) -> tuple[np.ndarray, np.ndarray]:
    """QUBO value and feasibility of every computational basis state.

    Index k of the returned arrays follows Qiskit's convention: variable
    (qubit) v corresponds to bit v of k. Memory grows as 2^(n^2); intended
    for n <= 4.
    """
    n = model["n"]
    num_vars = n * n
    if num_vars > 20:
        raise ValueError("state_tables is limited to n <= 4")
    qubo = model["qubo"]
    lin = qubo.objective.linear.to_array()
    quad = qubo.objective.quadratic.to_array()
    const = qubo.objective.constant
    idx = np.arange(2**num_vars, dtype=np.int64)
    x = ((idx[:, None] >> np.arange(num_vars)) & 1).astype(np.float64)
    values = const + x @ lin + np.einsum("ki,ij,kj->k", x, quad, x)
    m = x.reshape(-1, n, n)
    feasible = np.all(m.sum(axis=2) == 1, axis=1) & np.all(m.sum(axis=1) == 1, axis=1)
    return values, feasible
