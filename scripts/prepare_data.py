"""Section 1.8.1: 15-min data, forecasts, 95 % bounds, and trajectory-level sets of one site (needs its dataset, no solver).

    MICROGRID_SITE=2 python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import s1_8_data as data
from src.runner import bundle
from src.s1_8_calibration import calibrate, residual_arrays
from src.s1_8_config import DATA_DIR, RESULTS_DIR, SITE, load_config
from src.s1_8_forecast import Forecaster
from src.s1_8_joint_sets import calibrate_all


def net_load_errors(split: str) -> tuple[np.ndarray, np.ndarray]:
    # day-ahead net-load errors (kW) and the same errors divided by their 95 % bounds, one row per day
    b = bundle()
    signs = (("load", 1), ("pv", -1), ("wind", -1))
    err, z = [], []
    for d in range(8, b.n_days):
        if b.split_day[d] != split or not b.valid_day[d]:
            continue
        k = 96 * d
        f = sum(s * b.F[v][24 * d, 0:96].astype(float) for v, s in signs)
        y = sum(s * b.y[v][k:k + 96].astype(float) for v, s in signs)
        bound, _ = b.um.bounds(k, 96, "net")
        err.append(y - f)
        z.append((y - f) / np.maximum(bound, 1e-9))
    return np.asarray(err), np.asarray(z)


def main() -> None:
    cfg = load_config()
    ts, audit = data.run(cfg)
    print(f"Site {SITE}: days {audit['split_days']}")
    fc = Forecaster(cfg, ts).fit()
    F = fc.forecast_all()
    for d in ("forecasts", "residuals"):
        (DATA_DIR / d).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_DIR / "forecasts" / "F15h.npz", **F)
    with open(DATA_DIR / "forecasts" / "forecaster.pkl", "wb") as fh:
        pickle.dump(fc, fh)
    calibrate(residual_arrays(F, ts), ts, cfg).save(DATA_DIR / "residuals" / "calibration.npz")
    (_, zc), (err, zt) = net_load_errors("train"), net_load_errors("test")
    res = calibrate_all(zc, zt, levels=(0.90,))
    res["test_mean_net_load_error_kw"] = float(err.mean())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "uncertainty_sets.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"mean net-load forecast error of the test days: {err.mean():.1f} kW")
    for k, v in res["sets"].items():
        print(f"{k:10s} coverage of the test trajectories {100 * v['coverage_test']:.1f} %")


if __name__ == "__main__":
    main()
