"""Checks for the mean and CVaR objectives. Run with `pytest` or `python test_objectives.py`."""

import numpy as np
import pytest

from graphs import SEEDS, SIZES, cut_values, make_graph
from qaoa import cvar_cut, mean_cut, objective, qaoa_states

TOL = 1e-9


def cvar_by_sorting(probs, cuts, alpha):
    """Slow reference: sort every basis state by cut, best first, and fill the tail to alpha."""
    order = np.argsort(-cuts, kind="stable")
    total, mass = 0.0, 0.0
    for k in order:
        take = min(probs[k], alpha - mass)
        if take <= 0:
            break
        total += take * cuts[k]
        mass += take
    return total / alpha


def random_qaoa_probs(n, seed, rng, p=3):
    G = make_graph(n, seed)
    probs = qaoa_states(G, rng.uniform(0, np.pi, p), rng.uniform(0, np.pi, p))[-1].probabilities()
    return G, probs, cut_values(G)


def test_alpha_one_matches_mean():
    rng = np.random.default_rng(0)
    for n in SIZES:
        for seed in SEEDS:
            G, probs, cuts = random_qaoa_probs(n, seed, rng)
            assert abs(cvar_cut(probs, cuts, 1.0) - mean_cut(probs, cuts)) < TOL, (n, seed)
            params = rng.uniform(0, np.pi, 4)
            assert abs(objective(params, G, cuts, "cvar", alpha=1.0) - objective(params, G, cuts, "mean")) < TOL


def test_hand_example_splits_boundary_mass():
    # P(cut=3) = 0.1, P(cut=2) = 0.3, P(cut=1) = 0.6. The best 25% is all of cut 3 and 0.15 of cut 2.
    probs = np.array([0.1, 0.3, 0.6])
    cuts = np.array([3, 2, 1])
    assert abs(cvar_cut(probs, cuts, 0.25) - (0.1 * 3 + 0.15 * 2) / 0.25) < TOL
    assert abs(cvar_cut(probs, cuts, 0.1) - 3) < TOL
    assert abs(cvar_cut(probs, cuts, 1.0) - (0.3 + 0.6 + 0.6)) < TOL


def test_matches_sorting_reference():
    rng = np.random.default_rng(1)
    for n in (8, 12):
        for alpha in (0.01, 0.1, 0.25, 0.5, 0.9):
            _, probs, cuts = random_qaoa_probs(n, 0, rng)
            assert abs(cvar_cut(probs, cuts, alpha) - cvar_by_sorting(probs, cuts, alpha)) < 1e-8, (n, alpha)


def test_cvar_decreases_with_alpha_and_bounds():
    rng = np.random.default_rng(2)
    _, probs, cuts = random_qaoa_probs(12, 1, rng)
    alphas = np.linspace(0.01, 1, 50)
    vals = [cvar_cut(probs, cuts, a) for a in alphas]
    assert all(a >= b - TOL for a, b in zip(vals, vals[1:]))
    assert mean_cut(probs, cuts) - TOL <= vals[-1] and vals[0] <= cuts.max() + TOL


def test_bad_inputs():
    with pytest.raises(ValueError):
        cvar_cut([1.0], [0], 0)
    with pytest.raises(ValueError):
        cvar_cut([1.0], [0], 1.5)
    with pytest.raises(TypeError):
        cvar_cut([1.0], [0.5], 0.5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"passed  {name}")
