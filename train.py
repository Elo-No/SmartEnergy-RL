"""Train DQN, continuous/discrete PPO, or SAC on a shared simulator."""
import argparse
from pathlib import Path
import json
import time

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=["dqn","ppo","ppo-discrete","sac"], required=True)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    from stable_baselines3 import DQN, PPO, SAC
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.env_checker import check_env
    from smartenergy.env import EnergyEnv
    from smartenergy.simulator import Config
    import torch
    torch.set_num_threads(1)
    path = args.out / args.algo / str(args.seed)
    path.mkdir(parents=True, exist_ok=True)
    discrete = args.algo in ("dqn", "ppo-discrete")
    env = EnergyEnv(discrete, Config(days=args.days))
    check_env(env, warn=True)
    env = Monitor(env, str(path / "train"))
    common = dict(policy="MlpPolicy", env=env, seed=args.seed, verbose=1,
                  device="cpu", gamma=.995, policy_kwargs={"net_arch":[64,64]})
    if args.algo == "dqn":
        model = DQN(**common, learning_rate=3e-4, buffer_size=100_000,
                    learning_starts=500, batch_size=64, target_update_interval=1000,
                    exploration_fraction=.3, train_freq=4)
    elif args.algo.startswith("ppo"):
        model = PPO(**common, learning_rate=3e-4, n_steps=1024, batch_size=64)
    else:
        model = SAC(**common, learning_rate=3e-4, buffer_size=100_000,
                    learning_starts=500, batch_size=64, train_freq=1)
    start = time.perf_counter()
    model.learn(total_timesteps=args.steps)
    model.save(path / "model")
    (path / "metadata.json").write_text(json.dumps(dict(algo=args.algo, seed=args.seed,
        days=args.days, requested_steps=args.steps, actual_steps=model.num_timesteps,
        train_seconds=time.perf_counter()-start), indent=2))
    env.close()

if __name__ == "__main__":
    main()
