"""Gymnasium adapter for Stable-Baselines3."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .simulator import Config, Simulator

GRID = np.array([-1., -.5, 0., .5, 1.], dtype=np.float32)

class EnergyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, discrete=False, config=Config()):
        super().__init__()
        self.sim = Simulator(config)
        self.discrete = discrete
        self.action_space = spaces.Discrete(len(GRID)) if discrete else spaces.Box(-1., 1., (1,), np.float32)
        self.observation_space = spaces.Box(-1., 1., (8,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = int(self.np_random.integers(0, 1_000_000_000))
        if options and "scenario_seed" in options:
            scenario = int(options["scenario_seed"])
        return self.sim.reset(scenario), {"scenario_seed": scenario}

    def step(self, action):
        value = float(GRID[int(action)]) if self.discrete else float(np.asarray(action).item())
        obs, reward, done, info = self.sim.step(value)
        return obs, reward, done, False, info
