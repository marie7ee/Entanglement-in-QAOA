"""Train QAOA with COBYLA from a linear-ramp start and record the entropy after each layer.

Examples:
    python train.py --n 8 --seed 0 --objective mean
    python train.py --n 12 --seed 1 --objective cvar --alpha 0.25
    python train.py --all            # every (n, seed, objective) in the README
    python train.py --all --objective mean   # all 9 graphs, mean objective only

Each run writes results/runs/n{n}_s{seed}_{objective}.csv (one row per layer, README
format) and a matching .json with the trained parameters and optimizer details. Runs
whose CSV already exists are skipped, so an interrupted --all can be restarted.
--all finishes by joining every run into results/all_runs.csv.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from graphs import SEEDS, SIZES, cut_values, make_graph
from qaoa import half_cut_entropy, mean_cut, objective, qaoa_states

P = 8
ALPHA = 0.25
RAMP_DT = 0.75
MAXITER = 1000
RHOBEG = 0.1
COLUMNS = ["n", "seed", "objective", "alpha", "layer", "entropy_bits", "approx_ratio", "expected_cut", "max_cut"]
RESULTS = Path(__file__).parent / "results"


def linear_ramp(p, dt=RAMP_DT):
    """Starting [gammas, betas]: gamma ramps up from 0 to dt, beta ramps down from dt to 0."""
    frac = (np.arange(p) + 0.5) / p
    return np.concatenate([frac * dt, (1 - frac) * dt])


def train(n, seed, kind, alpha=ALPHA, p=P, dt=RAMP_DT, maxiter=MAXITER, rhobeg=RHOBEG):
    """Train one QAOA instance. kind is 'mean' or 'cvar'; alpha is only used for 'cvar'.

    Returns (rows, info): rows are the per-layer CSV rows for the trained state, info has
    the parameters and optimizer details.
    """
    G = make_graph(n, seed)
    cuts = cut_values(G)
    best = int(cuts.max())
    x0 = linear_ramp(p, dt)

    start = time.time()
    res = minimize(objective, x0, args=(G, cuts, kind, alpha), method="COBYLA",
                   options={"maxiter": maxiter, "rhobeg": rhobeg})
    seconds = time.time() - start

    gammas, betas = res.x[:p], res.x[p:]
    states = qaoa_states(G, gammas, betas)
    exp_cut = mean_cut(states[-1].probabilities(), cuts)
    row_alpha = alpha if kind == "cvar" else 1.0  # the mean is CVaR with alpha = 1
    rows = [
        {"n": n, "seed": seed, "objective": kind, "alpha": row_alpha, "layer": layer,
         "entropy_bits": half_cut_entropy(state), "approx_ratio": exp_cut / best,
         "expected_cut": exp_cut, "max_cut": best}
        for layer, state in enumerate(states)
    ]
    info = {
        "n": n, "seed": seed, "objective": kind, "alpha": row_alpha, "p": p,
        "gammas": gammas.tolist(), "betas": betas.tolist(),
        "start_gammas": x0[:p].tolist(), "start_betas": x0[p:].tolist(),
        "ramp_dt": dt, "rhobeg": rhobeg, "maxiter": maxiter,
        "final_objective": -float(res.fun), "start_expected_cut": mean_cut(
            qaoa_states(G, x0[:p], x0[p:])[-1].probabilities(), cuts),
        "nfev": int(res.nfev), "success": bool(res.success), "message": str(res.message),
        "seconds": round(seconds, 2),
    }
    return rows, info


def write_run(rows, info, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"n{info['n']}_s{info['seed']}_{info['objective']}"
    with (out_dir / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=2) + "\n")


def combine(runs_dir, out_path):
    files = sorted(runs_dir.glob("n*_s*_*.csv"), key=lambda f: (int(f.stem.split("_")[0][1:]), f.stem))
    with out_path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        for f in files:
            with f.open() as inp:
                writer.writerows(csv.DictReader(inp))
    return len(files)


def run_one(n, seed, kind, args, runs_dir):
    stem = f"n{n}_s{seed}_{kind}"
    if (runs_dir / f"{stem}.csv").exists() and not args.overwrite:
        print(f"{stem}: already done, skipping")
        return
    rows, info = train(n, seed, kind, args.alpha, args.p, args.dt, args.maxiter, args.rhobeg)
    write_run(rows, info, runs_dir)
    ents = " ".join(f"{r['entropy_bits']:.2f}" for r in rows)
    print(f"{stem}: <C> {info['start_expected_cut']:.3f} -> {rows[0]['expected_cut']:.3f} "
          f"(r = {rows[0]['approx_ratio']:.3f}), nfev {info['nfev']}, {info['seconds']}s, "
          f"{'' if info['success'] else 'hit maxiter, '}S by layer: {ents}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--objective", choices=["mean", "cvar"])
    ap.add_argument("--all", action="store_true", help="run every agreed (n, seed); both objectives unless --objective is given")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--p", type=int, default=P)
    ap.add_argument("--dt", type=float, default=RAMP_DT, help="linear-ramp height")
    ap.add_argument("--maxiter", type=int, default=MAXITER)
    ap.add_argument("--rhobeg", type=float, default=RHOBEG, help="COBYLA initial step size")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    runs_dir = args.out / "runs"
    if args.all:
        for n in SIZES:
            for seed in SEEDS:
                for kind in [args.objective] if args.objective else ["mean", "cvar"]:
                    run_one(n, seed, kind, args, runs_dir)
        count = combine(runs_dir, args.out / "all_runs.csv")
        print(f"Wrote {args.out / 'all_runs.csv'} from {count} runs")
    elif None in (args.n, args.seed, args.objective):
        ap.error("give --n, --seed and --objective, or --all")
    else:
        run_one(args.n, args.seed, args.objective, args, runs_dir)


if __name__ == "__main__":
    main()
