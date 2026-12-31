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
│   └── README.md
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


## How to run

The input data are not distributed. Save the hourly or 15-min data of a site as `data/site1/raw/historical_data.csv` or `data/site2/raw/historical_data.csv`, following [data/README.md](data/README.md). The parameters of each site are in [config/](config).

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
