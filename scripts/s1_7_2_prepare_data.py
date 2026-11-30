"""Sections 1.7.2-1.7.3: prepare the data, fit the forecaster, and calibrate the 95 % bounds (needs the dataset)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import s1_7_2_data as data
from src.s1_7_1_config import DATA_DIR, RESULTS_DIR, load_config
from src.s1_7_3_calibration import bounds_summary, calibrate, coverage_table, residual_arrays, write_residual_csvs
from src.s1_7_3_forecast import Forecaster, evaluate_forecasts, write_dayahead_csvs


def main() -> None:
    cfg = load_config()
    t0 = time.time()
    ts, audit = data.run(cfg)
    print(f"[1] preprocessing done ({time.time() - t0:.1f}s): {audit['split_days']}; wind repeats across years: {audit['wind_repeats_across_years']}")
    fc = Forecaster(cfg, ts).fit()
    F = fc.forecast_all()
    (DATA_DIR / "forecasts").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_DIR / "forecasts" / "F15h.npz", **F)
    with open(DATA_DIR / "forecasts" / "forecaster.pkl", "wb") as fh:
        pickle.dump(fc, fh)
    write_dayahead_csvs(F, ts)
    tabdir = RESULTS_DIR / "tables"
    tabdir.mkdir(parents=True, exist_ok=True)
    r2 = evaluate_forecasts(F, ts, splits=("train", "val", "test"))
    r2.to_csv(tabdir / "R2_forecast_performance.csv", index=False)
    print(f"[2] forecasts done ({time.time() - t0:.1f}s)")
    print(r2[r2.split == "test"].round(4).to_string(index=False))
    E = residual_arrays(F, ts)
    cal = calibrate(E, ts, cfg)
    cal.save(DATA_DIR / "residuals" / "calibration.npz")
    cov = coverage_table(E, cal, ts)
    cov.to_csv(tabdir / "coverage.csv", index=False)
    bounds_summary(cal).to_csv(tabdir / "uncertainty_bounds.csv", index=False)
    write_residual_csvs(E, F, ts)
    print(f"[3] calibration done ({time.time() - t0:.1f}s)")
    c95 = cov[(cov.coverage_target == 0.95)]
    print(c95.pivot_table(index=["variable", "horizon"], columns="split", values="empirical_coverage").round(3).to_string())
    with open(DATA_DIR / "processed" / "data_audit.json") as fh:
        json.load(fh)


if __name__ == "__main__":
    main()
