# Microgrid EMS under uncertainty

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24667292.svg)](https://doi.org/10.5281/zenodo.24667292)

Companion code and results of the book chapter **"Uncertainty Modeling and Robust Control in Microgrid Operation"**
(Pham Van Phu). Nine EMS strategies and a perfect-forecast reference are compared on one microgrid with the same
forecasts, one MILP core, and one real-time controller, so every difference in outcome comes from the EMS decision.

The files follow the chapter: `src/s1_4_*.py` is Section 1.4, `src/s1_5_*.py` Section 1.5, and so on, and every
table and figure of Section 1.8 has its own script in `scripts/`.

## Requirements

| Software | Minimum | Tested |
|---|---|---|
| Python | 3.11 | 3.13.14 |
| numpy | 2.0 | 2.5.1 |
| pandas | 2.2 | 3.0.3 |
| scipy | 1.13 | 1.18.0 |
| scikit-learn | 1.5 | 1.9.0 |
| matplotlib | 3.9 | 3.11.0 |
| PyYAML | 6.0 | 6.0.3 |
| joblib | 1.4 | 1.5.3 |
| gurobipy | 11.0 | 13.0.2 |
| pytest | 8.0 | 9.2.0 |
| jupyter (notebook example only) | 1.0 | – |

**Gurobi.** `pip install gurobipy` comes with a licence limited to 2000 variables. That is enough for the tests and
for all scripts that work on the stored results (they need no solver at all). Simulating days needs a full licence;
academic licences are free (<https://www.gurobi.com/academia/>, then `grbgetkey <key>`).

## Install

```bash
git clone https://github.com/vanphupham/Microgrids.git && cd Microgrids
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt           # minimum versions; env/requirements-lock.txt has the exact ones
python bench.py check                     # what is available on this machine
python bench.py test                      # tests that need the dataset or a full licence are skipped
```

Conda: `conda env create -f env/environment.yml && conda activate microgrids`.

## Chapter section → file

| Section | File | Tables / figures |
|---|---|---|
| 1.4 MILP formulation | `src/s1_4_milp_core.py` | Eqs. (1.26)–(1.44) |
| 1.5 decision strategies | `src/s1_5_deterministic.py` (PF, DET), `src/s1_5_stochastic.py` (SO, CCO, CVaR), `src/s1_5_robust.py` (RO, ARO), `src/s1_5_dro.py` (DRO) | Table 1.8 |
| 1.6 robust MPC | `src/s1_6_rmpc.py` (RMPC, MPC) | |
| 1.7.1 benchmark system | `src/s1_7_1_config.py`, `config/*.yaml` | Tables 1.5–1.6 |
| 1.7.2 dataset and preprocessing | `src/s1_7_2_data.py`, `scripts/s1_7_2_prepare_data.py` | |
| 1.7.3 forecast and uncertainty calibration | `src/s1_7_3_forecast.py`, `src/s1_7_3_calibration.py` | Eqs. (1.61)–(1.62) |
| 1.7.4–1.7.5 scenarios, stress cases | `src/s1_7_4_scenarios.py`, `config/scenarios.yaml` | Table 1.7 |
| 1.7.6 compared methods, real-time controller | `src/s1_7_6_inputs.py`, `src/s1_7_6_realtime_controller.py`, `scripts/s1_7_6_verify_model.py` | Table 1.8 |
| 1.7.7 metrics, main campaign | `src/s1_7_7_metrics.py`, `analysis/ems_results.py`, `scripts/s1_7_7_run_campaign.py` | Table 1.9 |
| 1.7.8 additional experiments | `scripts/s1_7_8_run_additional.py` | |
| 1.8.1 coverage | `scripts/s1_8_01_coverage.py` | Table 1.10, Fig. 1.8 |
| 1.8.2 out-of-sample performance | `scripts/s1_8_02_out_of_sample.py` | Tables 1.11–1.12, Fig. 1.9 |
| 1.8.3 value of feedback and robustness | `scripts/s1_8_03_feedback_robustness.py` | Table 1.13 |
| 1.8.4 resampling scheme | `scripts/s1_8_04_resampling.py` | Table 1.14 |
| 1.8.5 historical test days | `scripts/s1_8_05_historical_days.py` | Table 1.15 |
| 1.8.6 price of robustness | `scripts/s1_8_06_price_of_robustness.py` | Table 1.16, Fig. 1.10 |
| 1.8.7 trajectory-level calibration | `scripts/s1_8_07_trajectory_calibration.py` | Table 1.17, Fig. 1.11 |
| 1.8.8 forecast-error scale κ | `scripts/s1_8_08_error_scale.py` | Table 1.18, Figs. 1.12–1.13 |
| 1.8.9 system and method parameters | `scripts/s1_8_09_parameters.py` | Tables 1.19–1.20, Fig. 1.14 |
| 1.8.10 stress scenarios | `scripts/s1_8_10_stress.py` | Tables 1.21–1.23, Figs. 1.15–1.16 |
| 1.8.11 computation | `scripts/s1_8_11_computation.py` | Table 1.24, Fig. 1.17 |

Other folders: `analysis/` (statistics, table and figure code used by the scripts), `src/runner.py` and `src/api.py`
(experiment engine and reader API), `results/guide/` (stored results: per-trajectory metrics, tables, figures
`Figure_1.8.png` … `Figure_1.17.png`, QA, frozen configuration), `chapter/` (reader guide with every result table:
[chapter/README.md](chapter/README.md)), `examples/`, `tests/`.

## Run

**Tables and figures of Section 1.8** (fresh clone, no solver, no dataset):

```bash
python scripts/s1_8_02_out_of_sample.py   # prints Tables 1.11-1.12, redraws results/guide/figures/Figure_1.9.png
python bench.py results                   # all eleven s1_8 scripts
```

Figures are written at 600 dpi. Fig. 1.17 needs the run logs (see below); without them the stored figure is kept.

**One day** (needs the dataset, see [data/README.md](data/README.md), and a full Gurobi licence):

```bash
python bench.py prepare                   # once: forecasts and bounds (scripts/s1_7_2_prepare_data.py)
python bench.py day --scenario S9 --date 2017-09-05 --methods DET,RO-2S@0.5,DMPC,RMPC@0.5
```

```python
from src import api
day = api.case("S9", date="2017-09-05")
summary, dispatch = api.compare(day, ["DET", "RO-2S@0.5", "DMPC", "RMPC@0.5"])
df = api.evaluate(["DET", "DMPC", "RMPC@0.5"], n=50)
api.paired(df, "RMPC@0.5", "DMPC")
```

A custom EMS method is a function `(case, bundle, P) -> schedule`; see `examples/02_custom_method.py`.

**Full campaign** (about 12–15 h on 12 cores, writes to `results/guide_reproduced/`):

```bash
python bench.py reproduce --yes                          # scripts/s1_7_7_run_campaign.py --stage all, then the analysis
python scripts/s1_7_8_run_additional.py --stage all      # additional experiments of Section 1.7.8
python bench.py analyze                                  # rebuild results/guide from the run logs (scripts/s1_8_rebuild_from_logs.py)
```

The run logs of the published campaign (`Microgrids-run-logs-v1.1.zip`, attached to the release) go to
`results/guide/raw/`. `python bench.py demo` runs the whole campaign at a tiny scale.

## Method names

| Chapter | Code |
|---|---|
| PF | `ORACLE` |
| DET | `DET` |
| MPC | `DMPC` |
| SO, CVaR | `SO`, `CVaR` |
| CCO | `CC` |
| DRO | `DRO` |
| RO<sub>γ</sub> | `RO-B@γ` (tables: `RO-B@G0.50`) |
| ARO<sub>γ</sub> | `RO-2S@γ` (tables: `RO-2S@G0.50`) |
| RMPC<sub>γ</sub> | `RMPC@γ` (tables: `RMPC@G0.50`) |

γ = Γ/T is the normalized budget in [0, 1].

## Citation and licence

If you use this code, please cite the book chapter and the archived code version. GitHub's "Cite this repository"
button reads both from `CITATION.cff`.

```bibtex
@incollection{Pham2026Uncertainty,
  author = {Pham, Van Phu},
  title  = {Uncertainty Modeling and Robust Control in Microgrid Operation},
  year   = {2026},
  note   = {Book chapter, bibliographic details to be completed on publication}
}

@software{Pham2026MicrogridsCode,
  author    = {Pham, Van Phu},
  title     = {Microgrid EMS under uncertainty: companion code},
  version   = {1.2.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24667292},
  url       = {https://doi.org/10.5281/zenodo.24667292}
}
```

The code is released under the MIT licence (`LICENSE`). The stored results in `results/` are covered by the same
licence. The source dataset is not included and is available from the author on request (`data/README.md`).
Changes are listed in `CHANGELOG.md`.
