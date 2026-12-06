# Handoff: running the CVaR trainings

Status as of Dec 5: the code is done and tested, and the 9 mean-trained runs are in
`results/`. The 9 CVaR runs (α = 0.25) are next.

## Setup

```bash
git clone https://github.com/marie7ee/Entanglement-in-QAOA
cd Entanglement-in-QAOA
pip install qiskit qiskit-aer scipy networkx matplotlib pytest
pytest -q          # 12 tests, about 2 s
```

Tested with Python 3, Qiskit 2.6.3, Qiskit Aer 0.18.4, SciPy 1.18.1, NetworkX 3.7.

## Running CVaR

All 9 graphs (3 sizes × 3 seeds), α = 0.25, p = 8:

```bash
python train.py --all --objective cvar
```

One graph only:

```bash
python train.py --n 12 --seed 1 --objective cvar
python train.py --n 12 --seed 1 --objective cvar --alpha 0.1    # another alpha
```

Useful flags: `--alpha` (default 0.25), `--p` (8), `--maxiter` (1000), `--rhobeg`
(COBYLA's first step size, 0.1), `--dt` (linear-ramp height, 0.75), `--out` (folder,
default `results/`), `--overwrite` (redo a run that already has a CSV).

Finished runs are skipped, so if `--all` is interrupted, run the same command again and
it picks up where it stopped. **Changing `--alpha` does not change the file name**, so to
try another α, use `--out` with a new folder (e.g. `--out results_alpha0.1`) or
`--overwrite`.

Time: n = 8 and 12 take seconds each; n = 16 takes 30 s to 2.5 min each. Expect under
10 minutes for all 9.

Each run prints one line, for example:

```
n16_s0_cvar: <C> 18.839 -> 19.846 (r = 0.945), nfev 221, 29.58s, S by layer: 0.00 0.87 0.79 2.13 2.92 2.85 3.33 3.53 3.65
```

That is the mean cut at the ramp start → after training, the approximation ratio, the
number of objective evaluations, the time, and the half-cut entropy after layers 0–8.
`hit maxiter` in the line means COBYLA used all 1000 evaluations without settling (all
9 mean runs did this).

## What the output looks like

```
results/
  max_cut_table.csv            brute-force max cut per graph (from python graphs.py)
  all_runs.csv                 every run joined, rebuilt at the end of each --all
  runs/n{n}_s{seed}_{objective}.csv    one per run: 9 rows, layers 0-8
  runs/n{n}_s{seed}_{objective}.json   trained parameters and optimizer details
```

Each CSV follows the README format, one row per layer:

```
n,seed,objective,alpha,layer,entropy_bits,approx_ratio,expected_cut,max_cut
12,1,mean,1.0,0,0.0,0.967767216811652,15.484275468986432,16
12,1,mean,1.0,1,1.419868964159857,0.967767216811652,15.484275468986432,16
...
```

- `entropy_bits` is the half-cut entropy (qubits 0 to n/2-1 vs. the rest) of the trained
  circuit after that many layers. Layer 0 is |+> and is always 0.
- `expected_cut` and `approx_ratio` = `expected_cut / max_cut` are for the final trained
  state and repeat on every row. **For CVaR runs these are still the mean cut**, so they
  compare directly with the mean runs. The CVaR value the optimizer reached is
  `final_objective` in the JSON.
- `alpha` is 0.25 for CVaR runs and 1.0 for mean runs (the mean is CVaR with α = 1).

The JSON holds `gammas`, `betas`, the starting ramp values, `start_expected_cut`,
`final_objective`, `nfev`, `success`, COBYLA's `message`, and `seconds`. With the
trained parameters you can rebuild any state:

```python
import json
from graphs import make_graph
from qaoa import qaoa_states
d = json.load(open("results/runs/n12_s1_mean.json"))
states = qaoa_states(make_graph(12, 1), d["gammas"], d["betas"])   # 9 statevectors
```

## Things to know before reading the results

1. **CVaR at α = 0.25 has nothing to improve on 4 of the 9 graphs.** The linear-ramp start
   already puts 48% of the probability on the max cut for all n = 8 graphs and 26% for
   n = 12 seed 0. So CVaR₀.₂₅ already equals the max cut, the objective cannot get better,
   and COBYLA stops after about 30 evaluations. For those graphs the CVaR "trained" state
   is just the starting state. The other two n = 12 graphs and all n = 16 graphs are fine.
   We need to decide whether to keep this and say so in the write-up, or use a smaller α
   for small graphs.
2. **The three n = 8 graphs are the same graph** with the nodes numbered differently
   (seeds 0, 1, 2 give isomorphic graphs). Their entropies differ only because the 0-3 | 4-7
   cut falls in a different place. The n = 12 and n = 16 graphs are all different.
3. **COBYLA's step size is set to 0.1, not SciPy's default 1.0.** With 1.0, the n = 8 CVaR
   run ended worse than it started (mean cut 9.18 → 7.96). The README doesn't set this, so
   it's ours to agree on.
4. **Mean runs did not fully converge in 1000 evaluations.** For n = 8, 4000 evaluations
   raised the mean cut only from 9.954 to 9.970, so it's a small effect.

## Where things are

| File | What it has |
|---|---|
| `graphs.py` | `make_graph(n, seed)`, `cut_values(G)` (cut of every basis state, Qiskit bit order), `max_cut(G)` |
| `qaoa.py` | `qaoa_states(G, gammas, betas)`, `half_cut_entropy(state)`, `mean_cut`, `cvar_cut`, `objective` |
| `train.py` | the training script above |
| `test_*.py` | sanity checks: layer-0 entropy is 0, a Bell state gives 1 bit, CVaR at α = 1 equals the mean |
| `qaoa_check.ipynb` | small end-to-end check that Qiskit and Aer work |

The circuit convention is `RZZ(-γ)` on each edge, then `RX(2β)` on each qubit, so a larger γ
favours larger cuts.
