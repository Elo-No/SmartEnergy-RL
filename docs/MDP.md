# Mathematical formulation

A finite-horizon control problem with hourly actions. The simulator resets
to the same initial SOC and zero peak at each 30-day episode. A random
synthetic scenario is generated independently at reset. Observations expose
the current load, PV, price, SOC, clock, running peak and remaining horizon;
future weather/load is not disclosed. Hidden daily weather conditions can
make the observation partially observable rather than strictly Markov.

Let E be stored battery energy, B capacity, P maximum power, eta efficiency,
u the requested fraction, L load, S PV output, q purchase tariff.

At each one-hour step:

- Charge c = min(max(u,0) P, (B-E)/eta).
- Discharge d = min(max(-u,0) P, E eta).
- Stored energy E' = E + eta c - d/eta.
- Signed grid flow g = L - S + c - d.
- Import i = max(g,0); export e = max(-g,0).
- Updated peak m' = max(m,i).
- Energy charge C = q i - q_export e.
- Incremental demand charge D = k_peak (m'-m).
- Wear proxy W = k_wear (c+d).
- Terminal debit T = v (E_initial-E_final) only at the final step.

Reward = -(C+D+W+T). A fixed discount factor of 0.995 is used by the deep
agents, so the discounted learning objective is not exactly the undiscounted
reported total cost. The peak increments sum to the final demand charge in
the undiscounted evaluation. Initial/final SOC differences are explicitly
valued; this is a simplified valuation, not a hard terminal equality.

The tariff is per kWh and the demand charge is per kW. Grid energy per
one-hour interval is numerically equal to average power over that interval.
Solar energy not used or stored is exported. Battery discharge may export as
well; no export limit is modeled. Battery charge and discharge cannot occur
simultaneously. No curtailment or unserved demand is modeled because the grid
is assumed available at all times.

## Evaluation
Compare cost excluding and including auxiliary charges, peak import,
electricity imported/exported, and battery throughput. Use matching
holdout scenarios. Record multiple independently trained agents, compare
matched action spaces, and report per-seed performance. A baseline-only
example is included; no deep RL superiority or measured real-world savings
has been established.
