# Microgrids

This is the implementation of energy management strategies for a grid-connected microgrid under uncertainty, based on stochastic optimization, robust optimization, and model predictive control.


## System

```mermaid
flowchart LR
    G[Main grid] <--> B((AC bus))
    PV[PV] --> B
    WT[Wind turbine] --> B
    DG[Dispatchable generator] --> B
    B <--> ES[Battery energy storage]
    B --> L[Inflexible and flexible loads]
```


## Proposed framework

```mermaid
flowchart TD
    A[Historical load, PV, wind, and price data] --> F[Forecasts]
    A --> U[Uncertainty bounds and scenarios]
    F --> S[Energy management strategy]
    U --> S
    S --> R[Real-time controller, 15 min]
    R --> M[Cost and energy not served]
    R -. battery state, predictive control only .-> S
```

| Strategy | Description |
|---|---|
| `PF` | Perfect-forecast reference |
| `DET` | Deterministic day-ahead schedule |
| `SO` | Two-stage stochastic optimization |
| `RO` | Robust optimization with predetermined recourse |
| `ARO` | Adjustable robust optimization with affine recourse |
| `MPC` | Model predictive control |
| `RMPC` | Robust model predictive control |


## Setup

```bash
git clone https://github.com/vanphupham/Microgrids.git
cd Microgrids
pip install -r requirements.txt
```

The code was tested with Python 3.13 and [Gurobi](https://www.gurobi.com) 13. A full Gurobi licence (free for academics) is required for the simulations.


## Structure

```
.
├── config/
│   ├── site1/
│   └── site2/
├── data/
│   ├── README.md
│   ├── site1/raw/historical_data.csv
│   └── site2/raw/historical_data.csv
├── scripts/
│   ├── prepare_raw_site2.py
│   ├── prepare_data.py
│   └── run_experiments.py
├── src/
│   ├── s1_4_milp_core.py
│   ├── s1_5_deterministic.py
│   ├── s1_5_stochastic.py
│   ├── s1_5_robust.py
│   ├── s1_6_rmpc.py
│   ├── s1_8_*.py
│   └── runner.py
└── tests/
```


## Data sources

| Site | Data | Source |
|---|---|---|
| 1 | Hourly load, PV, wind, price, and weather, 2015-2017 | [Huy et al., Journal of Energy Storage, 2024](https://doi.org/10.1016/j.est.2024.111506) |
| 2 | Measured 15-min load and PV of the UC San Diego campus, 2015-2018 | [Silwal et al., Journal of Renewable and Sustainable Energy, 2021](https://doi.org/10.1063/5.0038650), [UCSD-Microgrid-Database](https://github.com/sushilsilwal3/UCSD-Microgrid-Database) |
| 2 | Hourly day-ahead price of the California market (CAISO) | [Brown and O'Sullivan, Zenodo, 2019](https://doi.org/10.5281/zenodo.3562896) |
| 2 | Hourly irradiance and temperature | [ERA5, Copernicus Climate Change Service](https://doi.org/10.24381/cds.adbb2d47), through [Open-Meteo](https://open-meteo.com) |

The data of Site 2 were merged and scaled for the simulations. Please cite the original sources when you use the data. More details are in [data/README.md](data/README.md).


## How to run

The input data of both sites are in [data/](data); the columns are described in [data/README.md](data/README.md). The parameters of each site are in [config/](config).

### Data preparation

```bash
export MICROGRID_SITE=2  # 1 or 2
python scripts/prepare_data.py
```

### Simulation

```bash
python scripts/run_experiments.py --stage test --n 20  # 20 daily trajectories
```

The output is saved in `results_reproduced/`. Run `python scripts/run_experiments.py --help` for the other options.

A single strategy can also be called directly:

```python
from scripts.run_experiments import trajectories
from src.runner import simulate, strategy

days = trajectories(1)
print(simulate(days, strategy("MPC")))
print(simulate(days, strategy("ARO", 0.50)))  # normalized budget = 0.50
```

### Tests

```bash
python -m pytest
```
