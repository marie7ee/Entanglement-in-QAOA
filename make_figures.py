"""Make Fig. 1-3 from results/all_runs.csv. Run from the repo folder: python make_figures.py"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZES, SEEDS = (8, 12, 16), (0, 1, 2)
UNTRAINED = {(8, 0), (8, 1), (8, 2), (12, 0)}  # CVaR was already maxed at the start
COLOR = {"mean": "tab:blue", "cvar": "tab:orange"}
NAME = {"mean": "mean", "cvar": "CVaR"}

with open("results/all_runs.csv") as f:
    rows = list(csv.DictReader(f))

def run(n, seed, kind):
    r = sorted((x for x in rows if int(x["n"]) == n and int(x["seed"]) == seed
                and x["objective"] == kind), key=lambda x: int(x["layer"]))
    if len(r) != 9:
        raise SystemExit(f"Missing run: n={n}, seed={seed}, {kind}")
    return np.array([float(x["entropy_bits"]) for x in r]), float(r[-1]["approx_ratio"])

def baseline(ax):
    ax.axhline(1, ls="--", color="gray", label="symmetry baseline")

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"results/{name}.png", dpi=200)

layers = range(9)

# Fig. 1: entropy by layer, mean training
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, n in zip(axes, SIZES):
    for s in SEEDS:
        ax.plot(layers, run(n, s, "mean")[0], marker="o", label=f"seed {s}")
    baseline(ax)
    ax.set(title=f"n = {n}", xlabel="layer")
axes[0].set_ylabel("half-cut entropy (bits)")
axes[0].legend(fontsize=8)
save(fig, "fig1")

# Fig. 2: mean vs CVaR (thick = average of the 3 seeds, thin = each graph)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, n in zip(axes, SIZES):
    for kind in COLOR:
        curves = np.array([run(n, s, kind)[0] for s in SEEDS])
        ax.plot(layers, curves.T, color=COLOR[kind], alpha=0.3, lw=1)
        ax.plot(layers, curves.mean(axis=0), color=COLOR[kind], marker="o", label=NAME[kind])
    baseline(ax)
    ax.set(title=f"n = {n}", xlabel="layer")
axes[0].set_ylabel("half-cut entropy (bits)")
axes[0].legend(fontsize=8)
save(fig, "fig2")

# Fig. 3: final entropy vs approximation ratio
fig, ax = plt.subplots(figsize=(6, 4))
for n, marker in zip(SIZES, "os^"):
    for s in SEEDS:
        for kind in COLOR:
            ent, ratio = run(n, s, kind)
            hollow = kind == "cvar" and (n, s) in UNTRAINED
            ax.scatter(ratio, ent[-1], marker=marker, s=50, edgecolors=COLOR[kind],
                       facecolors="none" if hollow else COLOR[kind])
for n, marker in zip(SIZES, "os^"):
    ax.scatter([], [], marker=marker, color="black", label=f"n = {n}")
for kind in COLOR:
    ax.scatter([], [], color=COLOR[kind], label=NAME[kind])
ax.scatter([], [], facecolors="none", edgecolors=COLOR["cvar"], label="CVaR, not trainable")
baseline(ax)
ax.set(xlabel="approximation ratio", ylabel="final half-cut entropy (bits)")
ax.legend(fontsize=8)
save(fig, "fig3")
print("Saved results/fig1.png, fig2.png, fig3.png")
