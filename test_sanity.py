"""Sanity checks for qaoa.py. Run with `pytest` or `python test_sanity.py`."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from graphs import SEEDS, SIZES, make_graph
from qaoa import half_cut_entropy, qaoa_states

TOL = 1e-9


def bell_pairs(n, pairs):
    """n-qubit state with a Bell pair (|00> + |11>)/sqrt(2) on each (a, b) in pairs."""
    qc = QuantumCircuit(n)
    for a, b in pairs:
        qc.h(a)
        qc.cx(a, b)
    return Statevector(qc)


def test_layer0_entropy_is_zero():
    """|+>^n is a product state, so it has no entanglement, for every graph."""
    rng = np.random.default_rng(0)
    for n in SIZES:
        for seed in SEEDS:
            states = qaoa_states(make_graph(n, seed), rng.uniform(0, np.pi, 2), rng.uniform(0, np.pi, 2))
            assert abs(half_cut_entropy(states[0])) < TOL, (n, seed)


def test_bell_state_is_one_bit():
    assert abs(half_cut_entropy(bell_pairs(2, [(0, 1)])) - 1) < TOL


def test_bell_pair_across_cut_is_one_bit():
    """In 8 qubits the cut is 0-3 | 4-7, so a pair on qubits 3 and 4 crosses it."""
    assert abs(half_cut_entropy(bell_pairs(8, [(3, 4)])) - 1) < TOL


def test_bell_pairs_inside_halves_are_zero():
    assert abs(half_cut_entropy(bell_pairs(8, [(0, 1), (2, 3), (4, 5), (6, 7)]))) < TOL


def test_entropy_is_within_bounds():
    """0 <= S <= n/2 bits after every layer."""
    rng = np.random.default_rng(1)
    for n in SIZES:
        G = make_graph(n, 0)
        for state in qaoa_states(G, rng.uniform(0, np.pi, 8), rng.uniform(0, np.pi, 8)):
            s = half_cut_entropy(state)
            assert -TOL <= s <= n / 2 + TOL, (n, s)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"passed  {name}")
