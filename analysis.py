"""Analysis module: decoding bitstrings and computing solution-quality metrics."""

from __future__ import annotations

import numpy as np


def decode(bitstring: str, n: int) -> np.ndarray:
    """Convert a measured Qiskit bitstring into an n x n assignment matrix.

    Qiskit prints qubit 0 as the rightmost character, so the string is
    reversed before mapping qubit i*n + j to x_i_j.
    """
    bits = bitstring.replace(" ", "")[::-1]
    if len(bits) != n * n:
        raise ValueError(f"expected {n * n} bits, got {len(bits)}; "
                         "measure the logical circuit before transpiling")
    return np.array([int(b) for b in bits]).reshape(n, n)


def is_feasible(x: np.ndarray) -> bool:
    return bool(np.all(x.sum(axis=0) == 1) and np.all(x.sum(axis=1) == 1))


def qubo_value(model: dict, x: np.ndarray) -> float:
    return float(model["qubo"].objective.evaluate(x.reshape(-1).tolist()))


def summarize_counts(model: dict, counts: dict, optimum: float) -> dict:
    """Metrics from measured counts (hardware or shot-based simulation)."""
    n = model["n"]
    shots = sum(counts.values())
    feasible_shots = optimal_shots = 0
    energy = 0.0
    best = None
    for bitstring, c in counts.items():
        x = decode(bitstring, n)
        value = qubo_value(model, x)
        energy += c * value
        if is_feasible(x):
            feasible_shots += c
            cost = float((model["cost"] * x).sum())
            if cost == optimum:
                optimal_shots += c
            if best is None or cost < best[0]:
                best = (cost, x)
    return dict(shots=shots, energy=energy / shots,
                p_feasible=feasible_shots / shots, p_optimal=optimal_shots / shots,
                best_feasible_cost=None if best is None else best[0],
                best_feasible_assignment=None if best is None else best[1].tolist())


def summarize_probabilities(probs: np.ndarray, values: np.ndarray,
                            feasible: np.ndarray, optimum: float) -> dict:
    """Exact metrics from a full probability vector (emulation)."""
    optimal = feasible & np.isclose(values, optimum)
    return dict(energy=float(probs @ values),
                p_feasible=float(probs[feasible].sum()),
                p_optimal=float(probs[optimal].sum()))


def random_baseline(feasible: np.ndarray, values: np.ndarray, optimum: float) -> dict:
    """Metrics of uniform random sampling, for comparison."""
    probs = np.full(len(values), 1.0 / len(values))
    return summarize_probabilities(probs, values, feasible, optimum)
