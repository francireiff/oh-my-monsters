# Oh My Monsters! — Surviving Lucca Comics

A computational study of a two-player cooperative board game, using heuristic Monte Carlo simulations and deep reinforcement learning (masked PPO).

**Author:** Francesco Reiff · December 2026

The project investigates game balance, learning difficulty and the emergence of cooperative energy-recovery behavior. A centralized agent controls both characters, with no explicit reward for social interactions.

## Results

Three independent training seeds per difficulty, 50,000 training episodes per seed (approximately, due to rollout completion), and 5,000 final test games per seed.

| Difficulty | Required demos | Crowd loss threshold | Mean test win rate | Mean normalized AUC | Talks/game |
|---|---:|---:|---:|---:|---:|
| Relax | 12 | 8 | 98.99% | 0.853 | 2.91 |
| Standard (`current`) | 14 | 8 | 98.12% | 0.747 | 3.42 |
| Hard | 16 | 7 | 90.13% | 0.513 | 1.63 |

![Mean learning curves](reports/experiment2/mean_learning_curves.png)

![Cooperative behavior](reports/experiment2/cooperative_behavior.png)

The harder configuration was slower to learn and showed fewer conversations than Standard. This is an observational comparison, not a causal demonstration: the target number of demonstrations and crowd threshold both change. The three seeds per configuration limit statistical generalization. Relax also has fewer conversations than Standard, so the relationship is not monotonic.

## Repository structure

```text
oh_my_monsters/
  game.py          # Game state, board graph, cards and legal actions
  model.py         # Actor-critic neural network
  training.py      # PPO, rollout collection and GAE
  evaluation.py    # Greedy policy evaluation and Wilson intervals
legacy/
  simulazione.py   # Historical deck comparison (heuristic)
  playtest.py      # Historical four-strategy comparison (heuristic)
tests/             # Game rule and model regression tests
data/              # Original configs, CSV logs, test JSONs and weights
reports/           # Regenerated summaries and plots
train.py           # Training CLI
evaluate.py        # Saved checkpoint evaluation CLI
summarize.py       # Analysis CLI
```

## Installation

Python 3.10+ and a CPU installation of PyTorch are sufficient. GPU acceleration is optional. From the repository root:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on Linux/macOS with `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

If activation is restricted on Windows, use `.\.venv\Scripts\python.exe` instead of `python` in the commands below. For platform-specific PyTorch installation instructions, see https://pytorch.org/get-started/locally/.

## Reproducing the experiments

### Quick smoke test

```bash
python train.py --episodes 8 --eval-every 8 --eval-games 4 --test-games 4 --envs 2 --rollout 16 --out results/smoke
```

This only checks the execution pipeline; it is not intended to produce a strong agent.

### Historical heuristic studies

```bash
python legacy/simulazione.py
python legacy/playtest.py
```

The first compares two chaos decks (3,000 games per deck); the second compares four heuristic policies (1,500 games each). Their decision rules and card handling are intentionally kept separate from the PPO environment because they are historical preliminary simulators, not identical implementations.

### Experiment 1: extended Standard run

```bash
python train.py --configs current --seeds 1 --episodes 100000 --eval-every 1000 --eval-games 1000 --test-games 5000 --out results/experiment1
```

### Experiment 2: comparison of difficulties

```bash
python train.py --configs relax current hard --seeds 1 2 3 --episodes 50000 --eval-every 1000 --eval-games 1000 --test-games 5000 --out results/experiment2
```

The original data are in `data/experiment1` and `data/experiment2`. Use distinct output directories for new runs: training overwrites artifacts in an existing run directory. Configuration files preserve the original arguments. Exact retraining reproducibility is not guaranteed across Python, NumPy, PyTorch and hardware versions; the original training environment's exact package versions are unknown.

### Evaluate a saved model without retraining

```bash
python evaluate.py data/experiment2/current_new_seed1 --games 5000
```

The default test seed stream matches the historical evaluation. Use `--seed 900000002` for a different stream. The saved files are state dictionaries, loaded with `weights_only=True`. Treat externally obtained model files as untrusted.

### Regenerate the figures and statistics

```bash
python summarize.py --results data/experiment1 --out analysis_results/experiment1
python summarize.py --results data/experiment2 --out analysis_results/experiment2
```

The script outputs per-seed metrics, aggregate statistics, individual and mean learning curves, and a comparison of talks/rests. It uses trapezoidal integration for normalized AUC, and first observed threshold crossings for T50–T100. Unreached thresholds are reported as null and excluded from threshold means; the number of reaching seeds is recorded. Shading in mean curves is one sample standard deviation across seeds, not a confidence interval. The raw `energy` metric is average final energy **per character**, not combined energy. The original metric names are retained for compatibility.

## Model and implementation

- Eight rounds, two characters, 11 table nodes and one warehouse node, 18 undirected edges.
- 121 state features, 78 fixed action indices (illegal actions masked before sampling).
- Shared network: 128, 128 and 64 hidden units, ReLU; separate policy and value heads.
- PPO: Adam (3e-4), 16 environments, 128-step rollouts, 4 update epochs, 256-sample minibatches, gamma=1, GAE lambda=0.95, clip=0.2, entropy coefficient=0.01, value coefficient=0.5, gradient norm clip=0.5.
- Sparse terminal reward: +1 for winning, -1 for losing, 0 otherwise. Optional historical shaping is disabled in the reported experiments.
- Validation seed stream 800000001; test seed stream 900000001; draws are separate from training and shared across evaluation configurations.

The physical board game's rules and the software abstraction should not be assumed identical in every edge case. The agent can end a round early; the environment filters some redundant actions and resolves card choices through dedicated phases. No human playtest is implied. The original public-facing game/paper graphics and personal narrative are not included in this code repository.

## Verification

During refactoring, all seven original tests passed; 500 seeded random trajectories matched the original environment exactly across five configurations and two decks. A short training run completed, both historical heuristic scripts ran, both data archives were analyzed and the original Standard seed 1 checkpoint reproduced all recorded test metrics on 5,000 games (4,846 wins). The full ten training runs were not repeated. The original experiment files have been copied unchanged.

## License and attribution

This independent project is not affiliated with or endorsed by Ravensburger or Lucca Comics & Games. No third-party artwork is included. 
If you wanna see or play the board game, feel free to contact me on my email francescoreiff@gmail.com, and i will gladly send you the pdfs. 
