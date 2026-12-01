# Models (Sections 1.2–1.6)

## 1.2 Power balance and storage

Active-power balance, Eq. (1.2), and BESS state of charge and limits, Eqs. (1.4)–(1.5):

$$P^{DG}_t + P^{PV}_t + P^{WT}_t + P^{dis}_t + P^{imp}_t = P^{L}_t + P^{ch}_t + P^{exp}_t + P^{curt}_t$$

$$\mathrm{SOC}_{t+1} = \mathrm{SOC}_t + \left(\frac{\eta_{ch}P^{ch}_t}{E_B} - \frac{P^{dis}_t}{\eta_{dis}E_B}\right)\Delta t,
\qquad \mathrm{SOC}^{min} \le \mathrm{SOC}_t \le \mathrm{SOC}^{max}$$

Forecast error of each uncertain quantity, Eqs. (1.7) and (1.11): $q_t = \hat q_t + \varepsilon^q_t$, $q \in \{P^{PV}, P^{WT}, P^{L}, \lambda\}$.

| Part | Code |
|---|---|
| planning model | `src/s1_4_milp_core.py::solve_ems` |
| plant and real-time controller | `src/s1_7_6_realtime_controller.py` |
| forecasts and residuals | `src/s1_7_3_forecast.py`, `src/s1_7_3_calibration.py` |

## 1.3 Uncertainty representations

Budgeted uncertainty set, Eq. (1.20), with normalized budget $\gamma = \Gamma/T$:

$$\mathcal{U}_\Gamma = \left\{\boldsymbol{\xi} : \xi_t = \hat\xi_t + z_t\,\Delta\xi_t,\ |z_t| \le 1,\ \sum_{t=1}^{T}|z_t| \le \Gamma\right\}$$

Wasserstein ambiguity set and DRO problem, Eqs. (1.22)–(1.23):

$$\mathcal{P} = \{P : d(P,\hat P) \le \theta\}, \qquad \min_x \sup_{P \in \mathcal{P}} \mathbb{E}_P[J(x,\xi)]$$

| Part | Code |
|---|---|
| 95 % bounds $\Delta\xi_t$ | `src/s1_7_3_calibration.py` |
| design scenarios (Gaussian copula, k-means to 30) | `src/s1_7_4_scenarios.py::scenario_set` |
| robust counterpart of the budgeted set | `src/s1_4_milp_core.py::_robust_layer` |
| Wasserstein radius θ | `src/runner.py::dro_theta` |

## 1.4 Formulation

Objective, Eq. (1.26):

$$J = C^{DG} + C^{grid} + C^{BESS} + C^{DR} + C^{curt} + C^{shed} + C^{risk}$$

Uncertain balance with demand response and shedding, Eq. (1.30), shedding bound, Eq. (1.32):

$$P^{DG}_t + P^{dis}_t + P^{imp}_t + P^{PV}_t(\xi) + P^{WT}_t(\xi) = P^{L}_t(\xi) + P^{ch}_t + P^{exp}_t + P^{curt}_t - P^{DR}_t - P^{shed}_t$$

$$0 \le P^{shed}_t \le P^{L}_t(\xi) - P^{DR}_t - \chi^{crit}P^{crit}_t \qquad (\chi^{crit} = 0 \text{ in the benchmark})$$

Generator limits and ramps (1.33)–(1.36), BESS and grid limits with availability $a_{i,t}$ (1.37)–(1.40), energy-neutral load
shifting (1.41), and the cost terms (1.27)–(1.29), (1.42)–(1.44) are in `src/s1_4_milp_core.py::solve_ems`. The quadratic fuel cost is a
piecewise-linear approximation in the plan and exact in the plant. The benchmark has no separate reserve constraint.

## 1.5 Decision strategies

| Method | Model | Code (`MethodSpec.kind`) |
|---|---|---|
| SO | $\min_x C(x) + \sum_s p_s Q(x,\xi_s)$, Eq. (1.45) | `src/s1_5_stochastic.py` (`saa`) |
| CVaR | $\min_x \mathbb{E}[J] + \beta\,\mathrm{CVaR}_\alpha(J)$, Eqs. (1.48)–(1.49), $\alpha = 0.95$, $\beta = 0.5$ | `src/s1_5_stochastic.py` (`cvar`) |
| CCO | $\Pr\{g(x,\xi) \le 0\} \ge 1-\delta$, Eq. (1.46), in the CVaR form (1.47) applied to the scenario SOC envelopes (Section 1.7.2), $\delta = 0.05$ | `src/s1_5_stochastic.py` (`cc`) |
| DRO | Eq. (1.23) over the scenario support, finite-support Wasserstein dual (Section 1.7.2) | `src/s1_5_dro.py` (`dro`) |
| RO | budgeted set, predetermined recourse, Eq. (1.50) | `src/s1_5_robust.py` (`robust`, `ldr=False`) |
| ARO | two-stage RO (1.51) with the affine rule (1.52) | `src/s1_5_robust.py` (`robust`, `ldr=True`) |

Affine recourse, Eq. (1.52): the net-load deviation is shared among the recourse resources by participation
factors that are optimized with the schedule,

$$y_{i,t}(\xi) = y^0_{i,t} + \varphi_{i,t}(\xi_t - \hat\xi_t), \qquad \sum_{i \in \mathcal{R}} \varphi_{i,t} = 1,\ \varphi_{i,t} \ge 0$$

with separate factors for a deficit (grid, BESS, generator, shedding) and a surplus (grid, BESS, generator,
curtailment, dump load). The robust counterpart of every constraint follows from linear-programming duality over
the budgeted set.

## 1.6 Robust MPC

RMPC, Eq. (1.55), solves the ARO model every 15 min from the measured state to 24:00 with the latest hourly forecast.
The budget is $\Gamma_k = \gamma N_p$ over the $N_p$ remaining intervals, and the same terminal treatment (soft band at
24:00 and a linear value $v_E$ of the stored energy) is used in every planning model.

| Part | Code |
|---|---|
| receding horizon, shrinking to 24:00 | `src/s1_6_rmpc.py` |
| deterministic MPC (RMPC with γ = 0) | `src/s1_6_rmpc.py` with `gamma = 0` (`DMPC`) |
| cumulative budgets $\Gamma(i)$ by lead time, Eq. (1.57) (set cum95) | `MethodSpec.gamma_prefix` in `src/s1_4_milp_core.py::_robust_layer` |
