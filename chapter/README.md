# Chapter guide

Companion material for **"Uncertainty Modeling and Robust Control in Microgrid Operation"**. Each page follows the
chapter and points to the code and the stored results. Equation, table, figure, and section numbers are those of the
chapter (version of December 2026).

| Chapter | Content | Page | Code |
|---|---|---|---|
| 1.2 | power balance, storage, sources of uncertainty | [models.md](models.md#12-power-balance-and-storage) | `src/s1_4_milp_core.py`, `src/s1_7_6_realtime_controller.py` |
| 1.3 | point forecasts, scenarios, budgeted and ambiguity sets | [models.md](models.md#13-uncertainty-representations) | `src/s1_7_3_calibration.py`, `src/s1_7_4_scenarios.py` |
| 1.4 | MILP objective and constraints | [models.md](models.md#14-formulation) | `src/s1_4_milp_core.py::solve_ems` |
| 1.5 | SO, CCO, CVaR, RO, ARO, DRO | [models.md](models.md#15-decision-strategies) | `src/s1_5_*.py` |
| 1.6 | robust MPC | [models.md](models.md#16-robust-mpc) | `src/s1_6_rmpc.py` |
| 1.7 | benchmark system, data, scenarios, methods, metrics, additional experiments | [benchmark.md](benchmark.md) | `config/`, `src/s1_7_*.py`, `scripts/s1_7_*.py` |
| 1.7.3 | solver and implementation settings | [implementation-settings.md](implementation-settings.md) | |
| 1.8 | all result tables and figures | [results.md](results.md) | `scripts/s1_8_*.py`, `analysis/` |

Method names of the chapter and codes of the package:

| Chapter | Code | Description |
|---|---|---|
| PF | `ORACLE` | perfect-forecast reference (realized data) |
| DET | `DET` | deterministic day-ahead schedule |
| MPC | `DMPC` | deterministic MPC, re-solved every 15 min |
| SO, CVaR, CCO | `SO`, `CVaR`, `CC` | stochastic, mean-CVaR, chance-constrained EMS on 30 design scenarios |
| DRO | `DRO` | Wasserstein distributionally robust EMS |
| RO<sub>γ</sub> | `RO-B@Gγ` | budgeted robust schedule with predetermined recourse |
| ARO<sub>γ</sub> | `RO-2S@Gγ` | adjustable robust schedule with affine recourse |
| RMPC<sub>γ</sub> | `RMPC@Gγ` | ARO in a receding horizon |

The subscript γ = Γ/T is the normalized budget, for example ARO<sub>0.50</sub> = `RO-2S@G0.50`.
