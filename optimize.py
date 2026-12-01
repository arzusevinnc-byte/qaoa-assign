"""Optimization module: objective evaluators and variational optimization."""

from __future__ import annotations

import time

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from .analysis import summarize_counts, summarize_probabilities
from .problem import state_tables


EMULATION_BASIS = ["rz", "rx", "ry", "h", "x", "sx", "cx", "rzz", "rxx", "ryy"]


class StatevectorEvaluator:
    """Exact (noiseless) evaluation of a QAOA circuit by statevector emulation.

    The returned energy is the expected QUBO value, i.e. <H> + offset,
    so it is directly comparable with the assignment cost.
    """

    def __init__(self, model: dict, ansatz, optimum: float):
        self.model, self.ansatz, self.optimum = model, ansatz, optimum
        # Synthesize the evolution gates once; much faster per evaluation.
        self.circuit = transpile(ansatz, basis_gates=EMULATION_BASIS, optimization_level=1)
        self.values, self.feasible = state_tables(model)
        self.calls = 0

    def probabilities(self, params) -> np.ndarray:
        return Statevector(self.circuit.assign_parameters(params)).probabilities()

    def metrics(self, params) -> dict:
        return summarize_probabilities(self.probabilities(params), self.values,
                                       self.feasible, self.optimum)

    def __call__(self, params) -> float:
        self.calls += 1
        return self.metrics(params)["energy"]


class SamplerEvaluator:
    """Shot-based evaluation with a Qiskit SamplerV2 (hardware or simulator).

    `circuit` must already contain measurements on the logical qubits and be
    transpiled for the target backend (see hardware.prepare_circuit).
    """

    def __init__(self, model: dict, circuit, sampler, optimum: float, shots: int = 1000):
        self.model, self.circuit, self.sampler = model, circuit, sampler
        self.optimum, self.shots = optimum, shots
        self.calls = 0
        self.last = None

    def counts(self, params) -> dict:
        job = self.sampler.run([(self.circuit, params)], shots=self.shots)
        return job.result()[0].data.meas.get_counts()

    def metrics(self, params) -> dict:
        return summarize_counts(self.model, self.counts(params), self.optimum)

    def __call__(self, params) -> float:
        self.calls += 1
        self.last = self.metrics(params)
        return self.last["energy"]


def _random_start(rng, reps: int) -> np.ndarray:
    betas = rng.uniform(0, np.pi / 2, reps)
    gammas = rng.uniform(0, 0.5, reps)
    return np.concatenate([betas, gammas])


def pad_parameters(prev: np.ndarray) -> np.ndarray:
    """Warm start for depth p from depth p-1: append a zero layer, which
    reproduces the depth p-1 state exactly (energy cannot get worse)."""
    p_prev = len(prev) // 2
    return np.concatenate([prev[:p_prev], [0.0], prev[p_prev:], [0.0]])


def optimize_qaoa(evaluator, reps: int, starts: int = 10, warm_start=None,
                  maxiter: int = 200, seed: int = 0) -> dict:
    """Multi-start COBYLA optimization. Parameter layout: [betas, gammas]."""
    rng = np.random.default_rng(seed)
    initial_points = []
    if warm_start is not None:
        initial_points.append(np.asarray(warm_start, dtype=float))
    initial_points += [_random_start(rng, reps) for _ in range(starts)]

    best, best_history = None, None
    calls_before = evaluator.calls
    t0 = time.time()
    for x0 in initial_points:
        history = []

        def objective(x):
            e = evaluator(x)
            history.append(e)
            return e

        res = minimize(objective, x0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.1})
        if best is None or res.fun < best.fun:
            best, best_history = res, history

    return dict(reps=reps, params=best.x.tolist(), energy=float(best.fun),
                history=best_history, evaluations=evaluator.calls - calls_before,
                seconds=time.time() - t0)
