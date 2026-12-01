# qaoa-assign

Benchmarking the Quantum Approximate Optimization Algorithm (QAOA) on
QUBO-encoded **assignment problems**: n agents (e.g. delivery drones,
emergency-response teams) are assigned one-to-one to n tasks at minimum
total cost. The project studies how well QAOA preserves hard constraints,
comparing a penalty formulation with a constraint-preserving XY mixer, in
exact emulation and on real quantum hardware.

## Structure

| File | Purpose |
|------|---------|
| `problem.py` | Instances, quadratic program, QUBO and Ising model |
| `ansatz.py` | Penalty QAOA (X mixer) and row-wise XY-mixer QAOA |
| `optimize.py` | Statevector and sampler evaluators, multi-start COBYLA with warm starts |
| `analysis.py` | Bitstring decoding, feasibility, solution-quality metrics |
| `hardware.py` | Measurement-before-transpilation, batched sampling, circuit statistics |
| `benchmark.py` | Exact emulator benchmark (command line) |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python benchmark.py                    # 3x3 instance, penalty QAOA, p = 1..3
python benchmark.py --mixer xy         # XY-mixer QAOA
python benchmark.py --n 4 --starts 3   # random 4x4 instance (16 qubits)
```

## Formulation

Variables `x_i_j = 1` if agent `i` performs task `j`; qubit index `i*n + j`.
Row and column one-hot constraints are added as quadratic penalties (weight 10).
Any infeasible bitstring violates at least two constraints (penalty >= 20),
which exceeds the optimal cost of the 3x3 benchmark (8), so the QUBO ground
state is the optimal assignment.

Measured Qiskit bitstrings list qubit 0 on the right; `analysis.decode`
handles this. Energies reported by the code are expected QUBO values
(`<H> + offset`), directly comparable to assignment costs.

## License

Apache License 2.0
