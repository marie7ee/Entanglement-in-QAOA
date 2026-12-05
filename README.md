# Entanglement in QAOA

CS 198 Quantum Algorithms DeCal, Fall 2026 final project.
Authors: Marie Lee, Yara Abu Saude

How does entanglement change across the layers of QAOA for Max-Cut, and does training
with CVaR instead of the mean objective change it?
Main reference: Dupont et al., Phys. Rev. A 106, 022423 (2022).

## Agreed settings

| Setting | Value |
|---|---|
| Graphs | 3-regular, `networkx.random_regular_graph(3, n, seed=s)` |
| Sizes | n = 8, 12, 16 |
| Graph seeds | s = 0, 1, 2 (3 graphs per size) |
| Depth | p = 8 (record entropy after each of the 8 layers) |
| Objectives | mean, and CVaR with alpha = 0.25 |
| Probabilities | exact, from `Statevector.probabilities()` (no shots) |
| Optimizer | `scipy.optimize.minimize`, COBYLA, linear-ramp starting parameters |
| Entropy | half-cut von Neumann entropy in bits, qubits 0 to n/2-1 vs. the rest |
| Symmetry | not removed; plots show a dashed line at 1 bit |

## Max-cut check values (brute force)


| n | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 8 | 10 | 10 | 10 |
| 12 | 16 | 16 | 16 |
| 16 | 21 | 22 | 21 |

## Results format

One CSV row per (graph, objective, layer), saved in `results/`:

`n, seed, objective, alpha, layer, entropy_bits, approx_ratio, expected_cut, max_cut`

`approx_ratio` and `expected_cut` are for the final trained state and repeat on every
row for that run. Layer 0 is the starting |+> state.

## Note on bit order

Qiskit is little-endian: in a statevector index k, qubit i's bit is `(k >> i) & 1`.
Use this when computing cut values from probabilities.
