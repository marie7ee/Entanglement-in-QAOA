"""Fixed-seed 3-regular graphs and brute-force Max-Cut values.

Run `python graphs.py` to print the max-cut table, check it against the README,
and write it to results/max_cut_table.csv.
"""

import csv
from pathlib import Path

import networkx as nx
import numpy as np

SIZES = (8, 12, 16)
SEEDS = (0, 1, 2)

# Brute-force check values from the README, keyed by (n, seed).
README_MAX_CUT = {
    (8, 0): 10, (8, 1): 10, (8, 2): 10,
    (12, 0): 16, (12, 1): 16, (12, 2): 16,
    (16, 0): 21, (16, 1): 22, (16, 2): 21,
}


def make_graph(n, seed):
    """The 3-regular graph on n nodes used for (n, seed)."""
    return nx.random_regular_graph(3, n, seed=seed)


def cut_values(G):
    """Cut value of every computational basis state, indexed like a Qiskit statevector.

    Qiskit is little-endian: in index k, qubit i's bit is (k >> i) & 1.
    """
    n = G.number_of_nodes()
    k = np.arange(2**n, dtype=np.int64)
    cuts = np.zeros(2**n, dtype=np.int64)
    for i, j in G.edges():
        cuts += ((k >> i) ^ (k >> j)) & 1
    return cuts


def max_cut(G):
    return int(cut_values(G).max())


def max_cut_table():
    """Rows of (n, seed, num_edges, max_cut) for every agreed graph."""
    rows = []
    for n in SIZES:
        for seed in SEEDS:
            G = make_graph(n, seed)
            rows.append((n, seed, G.number_of_edges(), max_cut(G)))
    return rows


if __name__ == "__main__":
    rows = max_cut_table()

    print(f"{'n':>3} {'seed':>4} {'edges':>5} {'max_cut':>7}")
    for n, seed, m, mc in rows:
        print(f"{n:>3} {seed:>4} {m:>5} {mc:>7}")

    mismatches = [(n, s, mc) for n, s, _, mc in rows if mc != README_MAX_CUT[(n, s)]]
    if mismatches:
        raise SystemExit(f"Does not match README check values: {mismatches}")
    print("All values match the README.")

    out = Path(__file__).parent / "results" / "max_cut_table.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "seed", "num_edges", "max_cut"])
        writer.writerows(rows)
    print(f"Wrote {out.relative_to(Path(__file__).parent)}")
