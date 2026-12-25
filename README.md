# SmartEnergy-RL

**Building energy management with deep reinforcement learning**

An original, research-oriented Python project for learning how to dispatch a
solar-powered building's battery under time-of-use electricity tariffs. The
building, PV output, electricity demand, and battery are simulated independently
of existing energy-management environments.

> Status: initial research implementation. The simulator and baseline evaluation
> have been run; deep-policy training has not been executed in the authoring
> environment because PyTorch, Gymnasium and Stable-Baselines3 were unavailable.
> Results are synthetic, not measured building savings.

## Features

- Independent hourly battery and grid energy-balance simulation.
- Seeded synthetic load, solar generation, and electricity prices.
- DQN (five discrete battery settings), continuous PPO, discrete PPO, and SAC,
  using Stable-Baselines3/PyTorch implementations.
- No-battery-use and rule-based baselines.
- Evaluation on identical held-out scenarios, CSV metrics and hourly dispatch.
- Cost, peak power, battery throughput, and episode reward comparisons.
- Learning curves, tests and a GitHub Actions smoke-test workflow.

## Installation

Python 3.11 recommended. From the extracted project directory:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Quick baseline demo (does not require PyTorch or Gymnasium)

```bash
python -m pip install numpy matplotlib
python evaluate.py --baseline-only --out results
python plot.py
```

A precomputed example of this demo is included in `example_results/`. It
contains **only** the two non-learning baselines, not DQN/PPO/SAC results.

![Baseline comparison](example_results/comparison.png)

## Train deep reinforcement-learning agents

Smoke test (small run, not a meaningful performance benchmark):

```bash
python train.py --algo dqn --steps 1024 --days 1
python train.py --algo ppo --steps 1024 --days 1
python train.py --algo sac --steps 1024 --days 1
python evaluate.py --days 1 --scenarios 2
python plot.py
```

For the default 30-day experiments, use a clean output directory. Repeat each
algorithm with independent training seeds to assess variability.

```bash
python train.py --algo dqn --steps 100000 --seed 42 --out runs_full
python train.py --algo ppo --steps 100000 --seed 42 --out runs_full
python train.py --algo ppo-discrete --steps 100000 --seed 42 --out runs_full
python train.py --algo sac --steps 100000 --seed 42 --out runs_full
# Repeat with --seed 43 and --seed 44, for example.
python evaluate.py --runs runs_full --days 30 --scenarios 10 --out results_full
python plot.py --runs runs_full --results results_full
```

PPO collects full rollout batches so its actual interaction count may round
up; each run records requested and actual steps, as well as elapsed seconds.
Do not treat 100,000 interactions as a guarantee of convergence.

## Model specification

| Parameter | Default |
|---|---:|
| Battery capacity | 13.5 kWh |
| Charge/discharge power limit | 5 kW |
| PV rated power | 6 kW |
| Charge/discharge efficiency (each direction) | 95% |
| Time step | 1 hour |
| Episode | 30 days |
| Initial charge | 50% |
| Import tariff | 0.10 / 0.21 / 0.36 currency units per kWh |
| Export tariff | 0.04 currency units per kWh |
| Peak charge | 0.80 currency units per kW of maximum import |
| Battery throughput wear proxy | 0.025 currency units per kWh |

The observation includes hour sine/cosine, demand, PV output, current tariff,
state of charge, running peak and time remaining. The action is the requested
battery power fraction in [-1, 1]; positive is charging and negative is
discharging. Physical limits are enforced by clipping feasible energy flow.
DQN and discrete PPO select from [-1, -0.5, 0, 0.5, 1].

Reward per hour is the negative of electricity purchase cost minus export
revenue, incremental peak charge, battery wear and (at episode end) a linear
credit/debit for final stored energy relative to the starting reserve. The
terminal adjustment reduces the incentive to empty the battery just before
the horizon ends. See [technical details](docs/MDP.md).

## Outputs

| Path | Meaning |
|---|---|
| runs/<algorithm>/<seed>/model.zip | Trained SB3 model |
| runs/<algorithm>/<seed>/metadata.json | Settings, actual timesteps, elapsed training time |
| runs/<algorithm>/<seed>/train.monitor.csv | Episode learning history |
| results/metrics.csv | One row per policy, seed and test scenario |
| results/dispatch.csv | Hourly trajectory for first held-out scenario |
| results/comparison.png | Mean ± SD objective cost and peak |
| results/dispatch.png | First 72 hours of battery state and grid import |
| results/learning.png | Episode returns over training interactions (if logs exist) |

The training scenario seed range is [0, 1 billion); evaluation uses seeds
starting at 2 billion. All policies see the same evaluation scenarios. Use
discrete PPO versus DQN and continuous PPO versus SAC for matched action spaces.
The plotted SD is descriptive dispersion across runs/scenarios, not a
confidence interval.

## Repository layout

```text
smartenergy/
  simulator.py       independent building and battery physics
  env.py             Gymnasium adapter
train.py             train deep agents
evaluate.py          held-out evaluation and baselines
plot.py              comparison and learning plots
tests/               simulator and Gymnasium tests
docs/MDP.md          equations and limitations
example_results/     executed baseline demonstration
.github/workflows/   CI checks and training smoke tests
requirements.txt
```

## Limitations and research extensions

All profiles and tariffs are illustrative synthetic assumptions; they are not
utility rates, real weather or measured consumption. No battery thermal model,
network voltage constraints, HVAC, outages, or forecasting errors are modeled.
The no-battery baseline keeps the initial energy unused; the rule-based baseline
is a heuristic, not an optimal controller. Compare against a model-predictive
or mathematical optimization baseline before making strong superiority claims.
The wear proxy does not predict real battery lifespan. The simulator is not a
production control system. Do not connect it directly to live electrical
equipment.

Future extensions could use validated measured demand/PV/tariff data and
additional weather scenarios, and compare optimization methods under matched
budgets. No patient information or previously uploaded personal datasets are
used here.

## References

- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed.
- Mnih et al. (2015), Human-level control through deep reinforcement learning.
  https://doi.org/10.1038/nature14236
- Schulman et al. (2017), Proximal Policy Optimization Algorithms.
  https://arxiv.org/abs/1707.06347
- Haarnoja et al. (2018), Soft Actor-Critic.
  https://arxiv.org/abs/1801.01290
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Gymnasium: https://gymnasium.farama.org/

This repository contains original simulator and experiment orchestration code.
The deep RL algorithm implementations are provided by Stable-Baselines3, not
reimplemented from scratch. Choose an appropriate repository license before
public distribution; dependencies retain their respective licenses.
