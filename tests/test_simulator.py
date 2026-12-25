import unittest
import numpy as np
from smartenergy.simulator import Simulator, Config, rule_action
from evaluate import rollout

class SimulatorTests(unittest.TestCase):
    def test_reproducible(self):
        s=Simulator(Config(days=1))
        a=s.reset(7).copy(); profile=s.profile.copy()
        np.testing.assert_array_equal(a,s.reset(7))
        np.testing.assert_array_equal(profile,s.profile)

    def test_energy_balance_and_limits(self):
        s=Simulator(Config(days=2))
        s.reset(5)
        r=np.random.default_rng(8)
        peak_cost=0.
        for _ in range(s.horizon):
            old=s.soc
            o,reward,done,i=s.step(float(r.uniform(-1,1)))
            self.assertAlmostEqual(i["import_kwh"]+i["solar_kwh"]+i["discharge_kwh"],
                i["export_kwh"]+i["load_kwh"]+i["charge_kwh"])
            self.assertAlmostEqual(s.soc, old+i["charge_kwh"]*s.cfg.efficiency-i["discharge_kwh"]/s.cfg.efficiency)
            self.assertTrue(0 <= s.soc <= s.cfg.capacity)
            self.assertTrue(np.all(np.abs(o)<=1))
            self.assertAlmostEqual(reward,-i["objective_cost"])
            peak_cost+=i["peak_cost"]
        self.assertTrue(done)
        self.assertAlmostEqual(peak_cost,s.peak*s.cfg.peak_charge)
        with self.assertRaises(RuntimeError): s.step(0.)

    def test_charge_discharge_clipping(self):
        s=Simulator(Config(days=1)); s.reset(0)
        for _ in range(5): s.step(1.)
        self.assertAlmostEqual(s.soc,s.cfg.capacity)
        for _ in range(5): s.step(-1.)
        self.assertAlmostEqual(s.soc,0.)
        with self.assertRaises(ValueError): s.step(float("nan"))

    def test_rollout(self):
        s=Simulator(Config(days=1))
        a,t=rollout(s,lambda sim,obs: rule_action(sim),12)
        self.assertEqual(len(t),24)
        self.assertAlmostEqual(a["objective_cost"],sum(a[k] for k in ("energy_cost","peak_cost","wear_cost","terminal_cost")))
        self.assertAlmostEqual(a["reward"],-a["objective_cost"])

if __name__=="__main__":
    unittest.main()
