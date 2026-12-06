"""QAOA states for Max-Cut and the half-cut entanglement entropy.

Conventions:
- Cost layer exp(-i γ C) with C = Σ_edges (1 - Z_i Z_j)/2. Up to a global phase this is
  RZZ(-γ) on every edge, so larger γ pushes toward larger cuts.
- Mixer layer exp(-i β Σ X_i) = RX(2β) on every qubit.
- Layer 0 is the starting |+>^n state.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def qaoa_layer(G, gamma, beta):
    """One QAOA layer (cost then mixer) as a circuit."""
    qc = QuantumCircuit(G.number_of_nodes())
    for i, j in G.edges():
        qc.rzz(-gamma, i, j)
    qc.rx(2 * beta, range(G.number_of_nodes()))
    return qc


def qaoa_states(G, gammas, betas):
    """The state after each layer: [|+>, after layer 1, ..., after layer p].

    Returns a list of p + 1 Statevectors. The last one is the full QAOA state, so its
    probabilities() line up with graphs.cut_values(G).
    """
    if len(gammas) != len(betas):
        raise ValueError(f"got {len(gammas)} gammas but {len(betas)} betas")
    n = G.number_of_nodes()
    state = Statevector.from_label("+" * n)
    states = [state]
    for gamma, beta in zip(gammas, betas):
        state = state.evolve(qaoa_layer(G, gamma, beta))
        states.append(state)
    return states


def mean_cut(probs, cuts):
    """Expected cut value <C> under the distribution probs."""
    return float(np.asarray(probs) @ np.asarray(cuts))


def cvar_cut(probs, cuts, alpha):
    """CVaR_alpha of the cut: the mean cut over the best alpha fraction of the distribution.

    Since we maximize the cut, the "best" tail is the highest cut values. The probability
    mass at the boundary cut value is split so the tail holds exactly alpha. alpha = 1
    gives the mean; alpha -> 0 gives the largest cut with nonzero probability.
    `cuts` must be non-negative integers, as from graphs.cut_values.
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    probs = np.asarray(probs, dtype=float)
    cuts = np.asarray(cuts)
    if not np.issubdtype(cuts.dtype, np.integer):
        raise TypeError("cuts must be integers")
    mass = np.bincount(cuts, weights=probs / probs.sum())[::-1]  # mass at each cut value, best first
    values = np.arange(len(mass))[::-1]
    mass_before = np.cumsum(mass) - mass
    in_tail = np.clip(alpha - mass_before, 0, mass)
    return float(in_tail @ values / alpha)


def objective(params, G, cuts, kind="mean", alpha=0.25):
    """Value to minimize with COBYLA: minus the mean or CVaR cut of the final QAOA state.

    params is [gamma_1..gamma_p, beta_1..beta_p]; cuts is graphs.cut_values(G).
    """
    p = len(params) // 2
    probs = qaoa_states(G, params[:p], params[p:])[-1].probabilities()
    if kind == "mean":
        return -mean_cut(probs, cuts)
    if kind == "cvar":
        return -cvar_cut(probs, cuts, alpha)
    raise ValueError(f"kind must be 'mean' or 'cvar', got {kind!r}")


def half_cut_entropy(state):
    """Von Neumann entropy in bits of qubits 0..n/2-1 against qubits n/2..n-1.

    Uses the Schmidt decomposition: with Qiskit's little-endian order, index
    k = high * 2**(n/2) + low, so reshaping the amplitudes to (2**(n - n/2), 2**(n/2))
    puts the high qubits on the rows and the low qubits (0..n/2-1) on the columns.
    """
    psi = np.asarray(state.data if isinstance(state, Statevector) else state)
    n = int(np.log2(psi.size))
    if 2**n != psi.size:
        raise ValueError(f"state length {psi.size} is not a power of 2")
    k = n // 2
    schmidt = np.linalg.svd(psi.reshape(2 ** (n - k), 2**k), compute_uv=False)
    p = schmidt**2
    p = p[p > 1e-15] / p.sum()
    return max(0.0, float(-(p * np.log2(p)).sum()))  # max() turns -0.0 into 0.0
