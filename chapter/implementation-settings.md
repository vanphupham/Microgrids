# Implementation settings of the benchmark

This document completes Section 1.7 of the chapter *Uncertainty Modeling and Robust Control in Microgrid Operation*. Together with Tables 1.5–1.9 of the chapter, it specifies the benchmark completely. The frozen machine-readable configuration is `results/guide/config/config_frozen.yaml`.

## Data and forecasts

| Item | Setting |
|---|---|
| Source data | Hourly 2015–2017 dataset from the author's previous study: PV and wind power, inflexible and flexible load, real-time price, global horizontal irradiance, 2-m temperature. It is a composite scenario because the wind record repeats one year. It is not redistributed and is available from the author on request. |
| Time convention | Local standard time, interval-start timestamps, no daylight-saving shifts. |
| Scaling | PV and wind normalized by the ratings of the source plants and multiplied by 250 kW and 150 kW. Load scaled linearly to a 450 kW peak. Prices unchanged. |
| Gaps and quality | Gaps of up to 2 h interpolated linearly. Longer gaps and constant runs of 24 h flagged and excluded. |
| Disaggregation | Synthetic and mean preserving: linear interpolation between hour mid-points plus a per-hour shift that restores each hourly mean within the physical bounds. Price held constant within the hour. |
| Split | Whole days, chronological. Calibration 2015-01-01 to 2016-10-18 (60%, 646 valid days), validation 2016-10-19 to 2017-05-25 (20%), test 2017-05-26 to 2017-12-31 (20%, 220 days). |
| Forecaster | Direct ridge regression for each variable and hourly lead (1–25 h) on completed hourly averages. Features: last value, same hour of the previous day and week, 3-h and 24-h means, month–weekday–hour climatology, clear-sky PV output and clear-sky indices (PV), temperature and its square (load). Penalty 1e-3·n on RMS-scaled features (n samples). Re-issued hourly and downscaled with the same disaggregation. |
| Uncertainty bounds | Empirical 95% quantile of the absolute residual per lead time, target time of day (±1 h), and season. Symmetric, non-decreasing in the lead time, calibration data only. |

## Scenarios, sets, and methods

| Item | Setting |
|---|---|
| Scenario model | Gaussian copula of the day-ahead residual trajectories (4 variables × 96 lead times), normalized by the clear-sky PV output, the wind rating, and the load and price forecasts. Seasonal empirical marginals, Ledoit–Wolf shrinkage correlation of the normal scores, 2000 samples per day. |
| Scenario reduction | k-means (30 clusters, 3 initializations) on standardized net-load and price deviation trajectories. Representative: sample nearest to each centroid. Probability: cluster share. |
| DRO radius | θ = 0.705 in the scenario metric (root-mean-square distance of the standardized deviation trajectories). It is the mean distance from the residual trajectories of 44 validation days (every fifth day) to the nearest of 30 design scenarios built from 500 samples. |
| Robust layer | Net-load bounds only. Single-interval limits protected against min(Γ,1)·Δ. SOC limits protected over every prefix of the horizon. Worst-case recourse cost by linear-programming duality. A small expected-recourse term (weight 0.1) and a tie-break toward the default recourse (weight 0.01) remove degenerate solutions. |
| Trajectory-level sets (revision) | box95: bounds × 1.758 (95% quantile of the daily maximum of the normalized error on the calibration days), Γ = T. cum95: bounds × 2.160 (97.5% quantile) and cumulative budgets Γ(i) = empirical 0.986-quantile of the cumulative normalized error, which gives 95% joint coverage on the calibration days and Γ(T) = 0.44 T. The values are stored in `results/guide/config/revision_sets.json` and produced by `scripts/s1_7_8_run_additional.py --stage calibrate`. |
| Soft constraints | Terminal band, SOC lower limit, and daily DR neutrality are softened in the plan with the penalties of Table 1.7. Every planning objective contains the terminal value v_E·E_B·SOC_T. |

## Evaluation and solver

| Item | Setting |
|---|---|
| Evaluation trajectories | Forecast day d uniform over the test days. Residual day d' uniform over the test days within ±45 days of d. Islanding with probability 0.3, duration 2, 3, or 4 h (uniform), start uniform between 06:00 and 20:00. |
| Stress days | 100 test days evenly spaced over the test period, identical for every case and method. |
| Historical days (revision) | The 220 test days with their own forecasts and realizations, no residual transfer and no islanding. |
| Sensitivity (revision) | First 300 test trajectories. VOLL 2, 10, 20 USD/kWh. BESS 250 and 750 kWh. SO with 10 and 100 scenarios. CCO δ = 0.01 and 0.10. CVaR β = 0.25 and 1. DRO radius × 0.5 and × 2. The PCC groups (200 and 400 kW) are defined in `scripts/s1_7_8_run_additional.py` but were stopped before completion and are not reported. |
| Calibrated sets (revision) | RO, ARO, and RMPC with box95 and cum95 on the 1000 test trajectories, except RMPC with cum95 on the first 300 (solver time per trajectory: median 2.5 min, maximum 21 min, 3.7% of the solves at the 30-s limit). |
| Quality checks (revision) | The structural checks of the main campaign (power balance, SOC recursion, exclusive charging and import, no exchange while islanded, bounds, identical exogenous data for every method) applied to all 18 900 simulated days of the revision runs: no failure, maximum balance residual 5e-8 kW, no dump load (`results/guide/qa/qa_revision.csv`, `python -m analysis.additional --part qa`). |
| Interrupted runs (revision) | Solves whose wall-clock time exceeded 1.2 times their limit, with the same value on all concurrent workers, were caused by sleep of the computer during the parallel runs. Every (method, trajectory) pair with such a solve (240 pairs) was re-run with `scripts/s1_7_8_run_additional.py --stage repair`, and the re-run rows (`rerun_rev_*`) supersede the original rows in the analysis. |
| Random seeds | Test trajectories 1, validation trajectories 11, design scenarios 1 (per day), S3 wind process 10 000 + d, bootstrap 0. |
| Solver | Gurobi 13.0.2, one thread, relative MIP gap 1e-3, feasibility and optimality tolerances 1e-6. Time limits of 30 s (MPC/RMPC) and 300 s (day-ahead plans and PF). At the limit, the best solution found is used. An infeasible day-ahead robust plan falls back to the DET plan. |
| Real-time controller | Set-points and participation shares applied to the realization, with the physical limits enforced. Deficit fallback order: grid, generator, BESS, postponement of DR recovery, load shedding. Surplus fallback order: grid, BESS, generator, curtailment, cancellation of DR reduction, dump load. |
| Statistics | Percentile bootstrap, 2000 resamples, seed 0, paired by trajectory. Two-way (pigeonhole) resampling over source forecast days and residual days. Wilson intervals for stress-case shedding rates. |
