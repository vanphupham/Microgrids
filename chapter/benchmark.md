# Benchmark (Section 1.7)

## System (Section 1.7.1, Tables 1.5–1.6, `config/system.yaml`, `config/costs.yaml`, `src/s1_7_1_config.py`)

| Component | Rating | Main constraint or cost |
|---|---|---|
| PV | 250 kW | available power, curtailment 0.03 USD/kWh |
| Wind | 150 kW | available power |
| Generator | 30–300 kW, ramp 100 kW per 15 min | fuel cost 6·10⁻⁵ USD/(kW²h), 0.080 USD/kWh, 4.0 USD/h |
| BESS | 500 kWh, 200 kW, SOC 0.10–0.90, η = 0.95/0.95 | degradation 0.015 USD/kWh, terminal SOC 0.50, value of stored energy 0.0774 USD/kWh |
| Grid | ±300 kW, unavailable during islanding | real-time price + network charge 0.010/0.025/0.050 USD/kWh |
| Load | 200–450 kW, flexible share ±20 % | demand response 0.03 USD/kWh, VOLL 5 USD/kWh |
| EMS | 24 h, 15-min intervals | MPC and RMPC every 15 min, day-ahead plans at 00:00 |

## Data (Section 1.7.2, `src/s1_7_2_data.py`, [`data/README.md`](../data/README.md))

Hourly 2015–2017 data, scaled to the ratings above and disaggregated to 15 min by a mean-preserving interpolation.
Chronological split by whole days: calibration (1 Jan 2015 – 18 Oct 2016), validation (19 Oct 2016 – 25 May 2017),
test (26 May – 31 Dec 2017, 220 days). The wind record repeats one year, so the results characterize this composite
benchmark, not a site.

## Forecasts and bounds (Section 1.7.3, `src/s1_7_3_forecast.py`, `src/s1_7_3_calibration.py`)

A ridge-regression forecaster issues a day-ahead forecast at 00:00 and rolling forecasts every hour. Residuals and
95 % bounds per lead time $h$, Eqs. (1.61)–(1.62):

$$e^q_{t,h} = q_{t+h} - \hat q_{t+h|t}, \qquad \Delta^q_h = Q_{0.95}\left(|e^q_{t,h}|\right)$$

The robust methods protect the net load $P^L - P^{PV} - P^{WT}$ with its own bound $\Delta^{NL}_h$.

## Scenarios and test trajectories (Sections 1.7.4–1.7.5, `src/s1_7_4_scenarios.py`)

| Set | Construction |
|---|---|
| design scenarios | Gaussian copula of the calibration residuals, 2000 samples per day, k-means to 30 |
| test trajectories | 1000: forecast of a test day combined with the residuals of a test day within ±45 days, 30 % with an announced islanding event of 2–4 h |
| validation trajectories | 200, built the same way from validation days, used only to select the budget |
| error scaling | residuals × κ, κ ∈ {0.5, 1, 1.5, 2, 3} |
| stress cases (Table 1.7) | 100 test days per case, `config/scenarios.yaml` |

| Case | Stress applied to the realization |
|---|---|
| S1 | none |
| S2 | PV × 0.75 (09:00–16:00) with cloud dips to × 0.35 and × 0.40 |
| S3 | correlated wind error 0.40·forecast (3-h correlation time) |
| S4, S4b | load × 1.08 and × 1.15 (17:00–21:00) |
| S5 | PV × 0.80, wind × 0.75, load × 1.10 |
| S6 | buy price × 1.5 (17:00–20:00), sell price × 0.5 (11:00–14:00) |
| S7 | plant BESS energy × 0.80, round-trip efficiency −0.05 (EMS model unchanged) |
| S8 | islanding 17:00–21:00, announced at 00:00 |
| S9 | PV × 0.75, wind × 0.70, load × 1.15, BESS × 0.80, islanding 17:00–21:00, buy price × 1.5 (15:00–17:00) |
| S10 | residuals × 1.5, PV bias −5 % of clear sky, load bias +3 % |

## Methods (Section 1.7.6, Table 1.8)

See the method table in [README.md](README.md). All methods share one MILP core, one forecasting system, and one
real-time controller (`src/s1_7_6_realtime_controller.py`), which applies the set-points and participation shares to the
realization, enforces the plant limits, and resolves any remaining imbalance in a fixed order (deficit: grid,
generator, BESS, postponed demand recovery, shedding; surplus: grid, BESS, generator, curtailment, cancelled demand
reduction, dump load).

## Metrics (Section 1.7.7, Table 1.9, `src/s1_7_7_metrics.py`, `analysis/ems_results.py`)

Realized cost with the terminal-energy correction, Eqs. (1.66)–(1.67):

$$C^{op,adj}_n = C^{op}_n + v_E\,E^{plant}_B\left(\mathrm{SOC}^{target} - \mathrm{SOC}_{T,n}\right)$$

| Metric | Meaning |
|---|---|
| EENS | expected energy not served (kWh/day) |
| $r_{shed}$ | share of days with any load shedding |
| $r_{override}$ | share of days on which the real-time controller changed an EMS set-point |
| $r_{viol}$ | share of days with a hard-limit violation (zero by construction) |
| P95, CVaR<sub>0.95</sub> | upper tail of the realized cost |

Intervals are percentile bootstraps over trajectories (2000 resamples) and, in Section 1.8.4, two-way bootstraps
over the source forecast days and residual days. The budget γ* is selected on the validation trajectories by the
lowest mean $C^{op,adj}$.

## Additional experiments (Section 1.7.8, `scripts/s1_7_8_run_additional.py`)

| Experiment | Setting |
|---|---|
| historical test days | 220 test days with their own forecasts and realizations, no islanding |
| trajectory-level sets | box95: bounds × 1.76, Eq. (1.72). cum95: bounds × 2.16 with cumulative budgets Γ(i), Γ(T) = 0.44 T, Eq. (1.73). Both contain 95 % of the calibration trajectories |
| sensitivity | 300 test trajectories: VOLL 2/10/20 USD/kWh, BESS 250/750 kWh, SO 10/100 scenarios, CCO δ 0.01/0.10, CVaR β 0.25/1, DRO radius × 0.5/× 2 |

Settings that the chapter does not list are in [implementation-settings.md](implementation-settings.md).
