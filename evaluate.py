"""Evaluate frozen policies on identical, held-out synthetic scenarios."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from smartenergy.simulator import Config, Simulator, rule_action

FIELDS = ["policy", "training_seed", "scenario_seed", "energy_cost", "peak_cost",
          "wear_cost", "terminal_cost", "objective_cost", "peak_kw", "import_kwh",
          "export_kwh", "battery_throughput_kwh", "reward"]

def rollout(sim, policy, scenario):
    obs = sim.reset(scenario)
    trace = []
    done = False
    while not done:
        obs, reward, done, info = sim.step(policy(sim, obs))
        trace.append(info)
    total = {k: sum(x[k] for x in trace) for k in
             ["energy_cost","peak_cost","wear_cost","terminal_cost","objective_cost","import_kwh","export_kwh"]}
    total.update(peak_kw=trace[-1]["peak_kw"],
                 battery_throughput_kwh=sum(x["charge_kwh"]+x["discharge_kwh"] for x in trace),
                 reward=-total["objective_cost"])
    return total, trace

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--scenarios", type=int, default=10)
    p.add_argument("--baseline-only", action="store_true")
    args = p.parse_args()
    if args.scenarios < 1:
        p.error("At least one scenario required")
    agents = [("no-battery", "", lambda s,o: 0.), ("rule-based","",lambda s,o: rule_action(s))]
    if not args.baseline_only:
        from stable_baselines3 import DQN, PPO, SAC
        from smartenergy.env import GRID
        models = sorted(args.runs.glob("*/*/model.zip"))
        if not models:
            p.error("No trained models found. Run train.py or use --baseline-only.")
        for file in models:
            meta = json.loads((file.parent/"metadata.json").read_text())
            algo, seed = meta["algo"], meta["seed"]
            if meta["days"] != args.days:
                p.error(f"Horizon mismatch for {file}")
            cls = {"dqn":DQN,"ppo":PPO,"ppo-discrete":PPO,"sac":SAC}[algo]
            model = cls.load(file, device="cpu")
            discrete = algo in ("dqn","ppo-discrete")
            def act(s, o, m=model, d=discrete):
                a, _ = m.predict(o, deterministic=True)
                return float(GRID[int(a)]) if d else float(np.asarray(a).item())
            agents.append((algo, seed, act))
    args.out.mkdir(parents=True, exist_ok=True)
    rows=[]
    with (args.out/"dispatch.csv").open("w", newline="") as f:
        writer = None
        for name, seed, policy in agents:
            for scenario in range(2_000_000_000, 2_000_000_000+args.scenarios):
                totals, trace = rollout(Simulator(Config(days=args.days)), policy, scenario)
                identity = dict(policy=name, training_seed=seed, scenario_seed=scenario)
                rows.append({**identity, **totals})
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=[*identity, *trace[0]])
                    writer.writeheader()
                if scenario == 2_000_000_000:
                    writer.writerows([{**identity, **r} for r in trace])
    with (args.out/"metrics.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for name in sorted(set(r["policy"] for r in rows)):
        vals=[r["objective_cost"] for r in rows if r["policy"]==name]
        print(f"{name}: mean objective cost {np.mean(vals):.2f}, SD {np.std(vals):.2f} (n={len(vals)})")

if __name__ == "__main__":
    main()
