# Data

## Source dataset (not included)

The hourly dataset of 2015-2017 comes from a previous study of the author and is available on request.
Place it at `data/raw/historical_data.csv`. The columns are mapped in `config/system.yaml` (`data.columns`):

| Column | Content | Unit |
|---|---|---|
| `DateTime` | start of the hour, local standard time | - |
| `Inflexible Load`, `Flexible Load 1`, `Flexible Load 2` | demand | kW |
| `RTP` | real-time price | USD/kWh |
| `GHI`, `T2m` | irradiance, temperature | W/m², °C |
| `PV Power`, `Wind Power` | generation | kW |

Another site works the same way: provide these columns (or edit the mapping) and run `python bench.py prepare`.

## Derived data (generated, not tracked)

`python bench.py prepare` writes:

| Path | Content |
|---|---|
| `data/processed/timeseries_15min.csv.gz` | audited, scaled 15-min series with the calibration/validation/test split |
| `data/forecasts/` | day-ahead and hourly rolling forecasts |
| `data/residuals/` | forecast residuals and the 95 % bounds of the calibration period |

## Published data of the chapter

`results/guide/data/` holds the forecast archive of every day, the test residuals, the uncertainty bounds, and the
design scenarios used in the chapter. `results/guide/metrics/traj_metrics.csv.gz` holds every evaluated
trajectory. The 15-min run logs (0.6 GB) are attached to the release as `Microgrids-run-logs-v1.1.zip`; unzip them
into `results/guide/raw/`.
