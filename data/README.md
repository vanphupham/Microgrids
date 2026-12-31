# Data

The source data are not included. Place them at `data/site1/raw/historical_data.csv` and
`data/site2/raw/historical_data.csv`, then run `MICROGRID_SITE=<k> python scripts/prepare_data.py`. The prepared series,
forecasts, and bounds are written to `data/site<k>/` and are not tracked.

## Site 1

Hourly data of 2015-2017 from an earlier study of the author (T. H. B. Huy et al., Journal of Energy Storage 88, 2024,
111506), available from the author on request. The wind series repeats one year three times.

| Column | Content | Unit |
|---|---|---|
| `DateTime` | start of the hour, local standard time | - |
| `Inflexible Load`, `Flexible Load 1`, `Flexible Load 2` | demand | kW |
| `RTP` | real-time price | USD/kWh |
| `GHI`, `T2m` | irradiance, temperature | W/m², °C |
| `PV Power`, `Wind Power` | generation | kW |

## Site 2

| Series | Source | Resolution |
|---|---|---|
| Load | UC San Diego: Galbraith Hall, Mandeville, Otterson Hall, Pepper Canyon, Rady Hall | 15 min, measured |
| PV | UC San Diego: CUP, Leichtag, Mayer Hall, SDSC | 15 min, measured |
| Price | California day-ahead market, node LAJOLLA_6_N001 | 1 h |
| Irradiance, temperature | ERA5 through Open-Meteo, 32.88 N 117.23 W | 1 h, reanalysis |

Sources: S. Silwal et al., Journal of Renewable and Sustainable Energy 13 (2021) 025301, doi 10.1063/5.0038650, files at
github.com/sushilsilwal3/UCSD-Microgrid-Database; P. R. Brown and F. O'Sullivan, doi 10.5281/zenodo.3562896. Please obtain
the data from these publishers.

```bash
python scripts/prepare_raw_site2.py --downloads DOWNLOADS --out data/site2/raw/historical_data.csv
```

One factor scales load and PV to the 450-kW peak load of Site 1. The flexible share of the load (0.38), the equipment, the
cost coefficients, the network charge added to the price, and the islanding events are assumptions. There is no wind
generation.
