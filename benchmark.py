"""Emulator benchmark for QAOA on the assignment problem.

Examples:
    python benchmark.py                       # 3x3 instance, X mixer, p = 1..3
    python benchmark.py --mixer xy            # constraint-preserving XY mixer
    python benchmark.py --n 4 --starts 3      # random 4x4 instance (16 qubits)
"""

import argparse
import json

import numpy as np
from qiskit import transpile

from qaoa_assign.analysis import random_baseline
from qaoa_assign.ansatz import build_ansatz
from qaoa_assign.hardware import circuit_stats
from qaoa_assign.optimize import StatevectorEvaluator, optimize_qaoa, pad_parameters
from qaoa_assign.problem import BENCHMARK_3X3, brute_force_optimum, build_model, random_instance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, choices=[3, 4])
    ap.add_argument("--mixer", default="x", choices=["x", "xy"])
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--starts", type=int, default=10)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--penalty", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cost = BENCHMARK_3X3 if args.n == 3 else random_instance(args.n, seed=42)
    model = build_model(cost, penalty=args.penalty)
    optimum, perm = brute_force_optimum(cost)
    print(f"Cost matrix:\n{cost}")
    print(f"Optimal cost {optimum:g}, assignment (agent -> task): {perm}")
    print(f"Qubits: {args.n ** 2}, Pauli terms: {len(model['operator'].paulis)}")

    results = dict(n=args.n, mixer=args.mixer, cost=cost.tolist(), optimum=optimum, runs={})
    prev = None
    for p in args.reps:
        ansatz = build_ansatz(model, reps=p, mixer=args.mixer)
        evaluator = StatevectorEvaluator(model, ansatz, optimum)
        if p == args.reps[0]:
            base = random_baseline(evaluator.feasible, evaluator.values, optimum)
            results["random_baseline"] = base
            print(f"Random sampling: p_feasible={base['p_feasible']:.4f}, "
                  f"p_optimal={base['p_optimal']:.4f}")
        warm = pad_parameters(np.array(prev)) if prev is not None and len(prev) == 2 * (p - 1) else None
        run = optimize_qaoa(evaluator, p, starts=args.starts, warm_start=warm,
                            maxiter=args.maxiter, seed=args.seed)
        run.update(evaluator.metrics(run["params"]))
        isa = transpile(ansatz, basis_gates=["rz", "r", "rxx"],
                        optimization_level=3, seed_transpiler=1)
        run["circuit_all_to_all"] = circuit_stats(isa)
        results["runs"][p] = run
        prev = run["params"]
        print(f"p={p}: E={run['energy']:.3f}  p_feasible={run['p_feasible']:.4f}  "
              f"p_optimal={run['p_optimal']:.4f}  2q gates={run['circuit_all_to_all']['two_qubit']}  "
              f"depth={run['circuit_all_to_all']['depth']}  ({run['evaluations']} evals, {run['seconds']:.1f}s)")

    out = args.out or f"results_n{args.n}_{args.mixer}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
