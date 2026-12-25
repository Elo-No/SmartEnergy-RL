"""Independent, hourly building energy simulator. All energy flows are kWh."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Config:
    days: int = 30
    capacity: float = 13.5
    max_power: float = 5.0
    solar_power: float = 6.0
    efficiency: float = 0.95
    export_price: float = 0.04
    peak_charge: float = 0.80
    wear_charge: float = 0.025
    terminal_energy_value: float = 0.20

    def __post_init__(self):
        if self.days < 1 or self.capacity <= 0 or self.max_power <= 0:
            raise ValueError("Invalid horizon or battery dimensions")
        if not 0 < self.efficiency <= 1 or self.solar_power < 0:
            raise ValueError("Invalid efficiency or solar power")

def make_profile(seed: int, cfg: Config):
    """Synthetic demand, weather and TOU prices; no external data required."""
    rng = np.random.default_rng(seed)
    h = np.arange(cfg.days * 24) % 24
    day = np.arange(cfg.days * 24) // 24
    weather = rng.uniform(0.35, 1.0, cfg.days)[day]
    morning = np.exp(-((h - 7) / 2.4) ** 2)
    evening = np.exp(-((h - 19) / 3.2) ** 2)
    load = np.clip(0.7 + 1.5 * morning + 2.7 * evening +
                   rng.normal(0, .22, len(h)), .2, 5.5)
    solar = cfg.solar_power * weather * np.maximum(0, np.sin(np.pi * (h - 6) / 12))
    price = np.where((h >= 17) & (h < 22), .36,
                     np.where((h < 7) | (h >= 23), .10, .21))
    return np.stack([load, solar, price], axis=1)

class Simulator:
    """Positive action charges the battery; negative action discharges it."""
    def __init__(self, config=Config()):
        self.cfg = config
        self.horizon = config.days * 24

    def reset(self, seed=0):
        self.profile = make_profile(seed, self.cfg)
        self.t = 0
        self.soc = self.initial_soc = self.cfg.capacity * .5
        self.peak = 0.
        return self.observation()

    def observation(self):
        if self.t == self.horizon:
            return np.zeros(8, dtype=np.float32)
        load, solar, price = self.profile[self.t]
        theta = 2 * np.pi * (self.t % 24) / 24
        return np.asarray([np.sin(theta), np.cos(theta), load / 6,
                           solar / max(self.cfg.solar_power, 1), price,
                           self.soc / self.cfg.capacity, self.peak / (6 + self.cfg.max_power),
                           (self.horizon-self.t)/self.horizon], dtype=np.float32)

    def step(self, action):
        if self.t >= self.horizon:
            raise RuntimeError("Episode ended; reset before stepping.")
        if not np.isfinite(action) or not -1 <= action <= 1:
            raise ValueError("Action must be finite and in [-1, 1].")
        c = self.cfg
        load, solar, price = map(float, self.profile[self.t])
        before = self.soc
        charge = min(max(action, 0) * c.max_power, (c.capacity - before) / c.efficiency)
        discharge = min(max(-action, 0) * c.max_power, before * c.efficiency)
        self.soc = float(np.clip(before + c.efficiency * charge - discharge / c.efficiency, 0, c.capacity))
        net = load - solar + charge - discharge
        imported, exported = max(net, 0), max(-net, 0)
        energy_cost = imported * price - exported * c.export_price
        peak_increment = max(0., imported - self.peak)
        self.peak = max(self.peak, imported)
        peak_cost = c.peak_charge * peak_increment
        wear_cost = c.wear_charge * (charge + discharge)
        self.t += 1
        done = self.t == self.horizon
        # Credit leftover stored energy and charge for depletion vs initial SOC.
        terminal_cost = c.terminal_energy_value * (self.initial_soc - self.soc) if done else 0.
        objective = energy_cost + peak_cost + wear_cost + terminal_cost
        info = dict(hour=self.t-1, load_kwh=load, solar_kwh=solar, price=price,
                    charge_kwh=charge, discharge_kwh=discharge, soc_kwh=self.soc,
                    import_kwh=imported, export_kwh=exported, peak_kw=self.peak,
                    energy_cost=energy_cost, peak_cost=peak_cost, wear_cost=wear_cost,
                    terminal_cost=terminal_cost, objective_cost=objective)
        return self.observation(), -float(objective), done, info

def rule_action(sim):
    """Charge surplus solar/cheap energy, discharge during high-price demand."""
    load, solar, price = sim.profile[sim.t]
    if solar > load:
        return float(min(1., (solar-load)/sim.cfg.max_power))
    if price <= .10:
        return .5
    if price >= .36:
        return float(-min(1., (load-solar)/sim.cfg.max_power))
    return 0.
