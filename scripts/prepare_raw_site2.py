#!/usr/bin/env python3
"""Second site: measured UC San Diego campus data -> data/site2/raw/historical_data.csv (15 min, 2015-2018, PST).

    python scripts/prepare_raw_site2.py --downloads DIR --out data/site2/raw/historical_data.csv

DIR holds the public sources (not redistributed here, see data/README.md):
    ucsd/BuildingLoad__<name>.csv, ucsd/PVGenerator__<name>.csv     Silwal et al. 2021, doi 10.1063/5.0038650
    caiso/caiso-lmp-da-<year>.gz                                    Brown and O'Sullivan 2019, doi 10.5281/zenodo.3562896
    era5/era5.json                                                  ERA5 through Open-Meteo (GHI, 2-m temperature)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# the buildings and PV plants whose record is complete (< 0.3 % missing) over the four years
LOADS = ["GalbraithHall", "Mandeville", "OttersonHall", "PepperCanyon", "RadyHall"]
PVS = ["CUP_PV", "LeichtagPV", "MayerHallPV", "SDSC_PV"]
YEARS = (2015, 2016, 2017, 2018)
PRICE_NODE = "LAJOLLA_6_N001"  # day-ahead LMP of the pricing node next to the campus
FLEX_SHARE = 0.38  # assumption (no flexible load is sub-metered): the energy share of the first site
TZ, STD = "America/Los_Angeles", "Etc/GMT+8"
INDEX = pd.date_range("2015-01-01", "2018-12-31 23:45", freq="15min")
HOURS = INDEX[::4]


def meter(path: Path) -> pd.Series:
    # wall-clock time with DST (02:00 missing in March, 01:00-01:45 twice in November) -> Pacific Standard Time
    d = pd.read_csv(path, encoding="utf-8-sig")
    t = pd.to_datetime(d["DateTime"], format="mixed")
    s = pd.Series(pd.to_numeric(d["RealPower"], errors="coerce").to_numpy(), index=pd.DatetimeIndex(t))[::-1]
    if not s.index.is_monotonic_increasing:
        s = s.sort_index(kind="stable")
    first = ~s.index.duplicated(keep="first")  # of the repeated hour, the first pass is still on DST
    loc = s.index.tz_localize(TZ, ambiguous=first, nonexistent="NaT")
    s = s[~loc.isna()]
    s.index = loc[~loc.isna()].tz_convert(STD).tz_localize(None)
    return s[~s.index.duplicated()].reindex(INDEX)


def price(folder: Path) -> pd.Series:
    # hourly day-ahead LMP, USD/MWh -> USD/kWh; the time stamps carry their UTC offset
    out = []
    for y in YEARS:
        d = pd.read_csv(folder / f"caiso-lmp-da-{y}.gz", compression="gzip", usecols=lambda c: c in ("", "Unnamed: 0", PRICE_NODE))
        t = pd.to_datetime(d.iloc[:, 0], utc=True)
        out.append(pd.Series(d[PRICE_NODE].to_numpy(float) / 1000.0, index=pd.DatetimeIndex(t).tz_convert(STD).tz_localize(None)))
    s = pd.concat(out).sort_index()
    return s[~s.index.duplicated()].reindex(HOURS)


def weather(path: Path) -> pd.DataFrame:
    # ERA5 hourly, UTC; radiation is the mean of the preceding hour, so its value belongs to the hour that starts 1 h earlier
    h = json.load(open(path))["hourly"]
    t = pd.DatetimeIndex(pd.to_datetime(h["time"]), tz="UTC").tz_convert(STD).tz_localize(None)
    ghi = pd.Series(h["shortwave_radiation"], index=t - pd.Timedelta(hours=1), dtype=float).reindex(HOURS)
    t2m = pd.Series(h["temperature_2m"], index=t, dtype=float)
    return pd.DataFrame({"GHI": ghi.reindex(INDEX, method="ffill"), "T2m": t2m.reindex(t2m.index.union(INDEX)).interpolate("time").reindex(INDEX)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--downloads", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    parts = {n: meter(a.downloads / "ucsd" / f"BuildingLoad__{n}.csv") for n in LOADS}
    parts |= {n: meter(a.downloads / "ucsd" / f"PVGenerator__{n}.csv") for n in PVS}
    m = pd.DataFrame(parts)
    load = m[LOADS].sum(axis=1, skipna=False)
    pv = m[PVS].clip(lower=0.0).sum(axis=1, skipna=False)
    lmp, w = price(a.downloads / "caiso"), weather(a.downloads / "era5" / "era5.json")
    out = pd.DataFrame({"DateTime": INDEX, "Inflexible Load": (load * (1 - FLEX_SHARE)).to_numpy(),
                        "RTP": lmp.reindex(INDEX, method="ffill", limit=3).to_numpy(), "Flexible Load": (load * FLEX_SHARE).to_numpy(),
                        "GHI": w.GHI.to_numpy(), "T2m": w.T2m.to_numpy(), "PV Power": pv.to_numpy(), "Wind Power": 0.0})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.round(5).to_csv(a.out, index=False)
    q = {"missing_pct": (m.isna().mean() * 100).round(3).to_dict(), "price_missing_h": int(lmp.isna().sum()),
         "price_negative_h": int((lmp < 0).sum()), "price_min_mean_max": [round(float(x), 4) for x in (lmp.min(), lmp.mean(), lmp.max())],
         "load_kw_mean_max": [round(float(x), 1) for x in (load.mean(), load.max())],
         "load_kw_top5": load.nlargest(5).round(1).to_dict().__repr__(), "pv_kw_max": round(float(pv.max()), 1),
         "pv_kw_q9999": round(float(pv.quantile(0.9999)), 1), "pv_ghi_corr": round(float(np.corrcoef(pv.fillna(0), w.GHI.fillna(0))[0, 1]), 3)}
    print(json.dumps(q, indent=1))


if __name__ == "__main__":
    main()
