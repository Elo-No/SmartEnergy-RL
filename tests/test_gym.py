import importlib.util
import unittest
@unittest.skipUnless(importlib.util.find_spec("stable_baselines3") and importlib.util.find_spec("gymnasium"), "RL dependencies not installed")
class GymTests(unittest.TestCase):
    def test_both_spaces(self):
        from stable_baselines3.common.env_checker import check_env
        from smartenergy.env import EnergyEnv
        from smartenergy.simulator import Config
        for discrete in (False, True):
            env=EnergyEnv(discrete,Config(days=1))
            check_env(env)
            env.close()
