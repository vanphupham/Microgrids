# Uncertainty modeling and robust control in microgrid operation

Companion code and results for the book chapter "Uncertainty Modeling and Robust Control in Microgrid Operation" (Pham Van Phu). The repository contains the illustrative example of Section 1.8. A deterministic schedule (DET), stochastic optimization (SO), adjustable robust optimization (ARO), model predictive control (MPC), and robust MPC (RMPC) are compared with a perfect-forecast reference (PF) on a single microgrid model with the data of two sites, using the same forecasts, a single MILP core, and a single real-time controller. Robust optimization with predetermined recourse (RO) appears in Fig. 1.24.

| Site | Data | Test |
|---|---|---|
| 1 | hourly load, PV, wind, and prices of 2015-2017, interpolated to 15 min | 220 days |
| 2 | measured 15-min load and PV of the UC San Diego campus, 2015-2018, and California day-ahead prices | 293 days |

The equipment, the cost coefficients, and the islanding events of Site 2 are assumed equal to those of Site 1. The example
is not a field validation.

## Tables and figure of Section 1.8

No solver and no dataset are needed. The script reads the stored trajectory results in `results/`.

```bash
git clone https://github.com/vanphupham/Microgrids.git && cd Microgrids
pip install -r requirements.txt
python scripts/s1_8_results.py
```

| Chapter | Output in `results/` | Trajectory results |
|---|---|---|
| Table 1.10, strategies at both sites | `Table_1.10.csv` | `site1/test`, `site2/test` |
| Fig. 1.24, forecast-error scale | `Figure_1.24.png` | `site2/kappa`, `site2/test` |
| Table 1.11, VOLL, BESS, and grid connection | `Table_1.11.csv` | `site2/sensitivity` |
| Table 1.12, marginal and trajectory-level sets | `Table_1.12.csv` | `site1/joint_sets`, `site2/joint_sets` |
| Numbers quoted in the text | `text_numbers.csv` | the files above, `unannounced`, and `site2/minimal_controller` |

`python -m pytest` checks that the stored results give the numbers printed in the chapter.

Each row of a trajectory file is one strategy on one day: realized cost (USD/day, with the value of the final stored
energy), energy not served, whether the real-time controller changed the plan, the corrected energy, and the forecast day
and error day used for the confidence intervals. For Site 1, the corrected energy of the main test was not recorded.

## Code

| Chapter | File |
|---|---|
| Section 1.4, formulation | `src/s1_4_milp_core.py` |
| Section 1.5, strategies | `src/s1_5_deterministic.py` (PF, DET), `src/s1_5_stochastic.py` (SO), `src/s1_5_robust.py` (RO, ARO) |
| Section 1.6, predictive control | `src/s1_6_rmpc.py` (MPC, RMPC) |
| Section 1.8.1, data, forecasts, and bounds | `src/s1_8_data.py`, `src/s1_8_forecast.py`, `src/s1_8_calibration.py`, `src/s1_8_scenarios.py` |
| Section 1.8.1, controller and metrics | `src/s1_8_inputs.py`, `src/s1_8_realtime_controller.py`, `src/s1_8_metrics.py` |
| Section 1.8.4, trajectory-level sets | `src/s1_8_joint_sets.py` |
| Table 1.9, parameters | `config/site1/`, `config/site2/` |

CVaR, chance-constrained, and distributionally robust optimization are reviewed in the chapter but are not part of the
example.

The budgets of RO and ARO have the lowest mean cost on 200 validation trajectories (`budget_selection.csv`). RMPC uses
0.50 at both sites. At Site 1 the validation selected a budget of 0, which is MPC.

## Run the simulations

The simulations need the datasets (`data/README.md`) and a full Gurobi installation, because the models exceed the size
limit of the version installed by pip.

```bash
export MICROGRID_SITE=2                                            # 1 or 2
python scripts/prepare_data.py                                     # forecasts, bounds, trajectory-level sets
python scripts/run_experiments.py --stage test --n 20              # quick check on 20 trajectories
python scripts/run_experiments.py --stage all                      # all experiments, several days on one computer
python scripts/s1_8_results.py --results results_reproduced        # tables from your own runs of both sites
```

`prepare_data.py` rewrites `results/site<k>/uncertainty_sets.json`, which the runs read. Copy this file to
`results_reproduced/site<k>/` before the last command. The solver stops at a relative gap of 0.1 % or at a
time limit, so single trajectories can differ slightly between computers. The scenarios of SO at Site 1 also depend on the
versions of the libraries. A repeated run of SO on 300 trajectories changed the cost of single days,
but the mean cost by only -1.7 USD/day (standard error 1.7).

The stored results were computed with Python 3.13.14, numpy 2.5.1, pandas 3.0.3, scipy 1.18.0, scikit-learn 1.9.0, and
Gurobi 13.0.2.

## Citation

`CITATION.cff` contains the reference of the chapter and of this code.
