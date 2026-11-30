"""Section 1.7.3: forecast residuals (1.61) and the 95 % bounds Delta_h (1.62) of the calibration period."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .s1_7_1_config import DATA_DIR, Cfg
from .s1_7_3_forecast import COL15, VARS, residual_by_target

UVARS = ("pv", "wind", "load", "price", "net")


def residual_arrays(F15h: dict, ts15: pd.DataFrame) -> dict:
    # the net load gets its own residual and bound (not the sum of the PV, wind and load bounds)
    E = {}
    for var in VARS:
        y = ts15[COL15[var]].to_numpy()
        E[var] = np.stack([residual_by_target(F15h[var], y, h) for h in range(1, 97)]).astype(np.float32)
    E["net"] = (E["load"] - E["pv"] - E["wind"]).astype(np.float32)
    return E


def _pool_tod(M: np.ndarray, half: int) -> np.ndarray:
    return np.concatenate([np.roll(M, s, axis=1) for s in range(-half, half + 1)], axis=0)


@dataclass
class Calibration:
    coverage: list
    sym: dict
    lo: dict
    hi: dict
    static: dict
    mean_pos: dict
    mean_neg: dict

    def save(self, path) -> None:
        arrs = {}
        for name in ("sym", "lo", "hi", "static"):
            for var, d in getattr(self, name).items():
                for c, a in d.items():
                    arrs[f"{name}__{var}__{c:.2f}"] = a
        for name in ("mean_pos", "mean_neg"):
            for var, a in getattr(self, name).items():
                arrs[f"{name}__{var}"] = a
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path) -> "Calibration":
        z = np.load(path)
        sym, lo, hi, static, mp, mn = {}, {}, {}, {}, {}, {}
        covs = set()
        for key in z.files:
            parts = key.split("__")
            if parts[0] in ("sym", "lo", "hi", "static"):
                var, c = parts[1], float(parts[2])
                covs.add(c)
                {"sym": sym, "lo": lo, "hi": hi, "static": static}[parts[0]].setdefault(var, {})[c] = z[key]
            else:
                {"mean_pos": mp, "mean_neg": mn}[parts[0]][parts[1]] = z[key]
        return cls(sorted(covs), sym, lo, hi, static, mp, mn)


def calibrate(E: dict, ts15: pd.DataFrame, cfg: Cfg) -> Calibration:
    # quantiles per lead time, season and time of day (pooled +-1 h), training days only, non-decreasing in the lead
    uc = cfg.uncertainty.calibration
    covs = [float(c) for c in uc.coverage_levels]
    half = int(uc.tod_pooling_steps)
    n_days = len(ts15) // 96
    split_day = ts15.groupby("day")["split"].first().to_numpy()
    valid = ts15.groupby("day")["day_valid"].first().to_numpy().astype(bool)
    season_day = ts15.groupby("day")["season"].first().to_numpy()
    cal_days = (split_day == "train") & valid
    sym = {v: {c: np.zeros((96, 4, 96), np.float32) for c in covs} for v in UVARS}
    lo = {v: {c: np.zeros((96, 4, 96), np.float32) for c in covs} for v in UVARS}
    hi = {v: {c: np.zeros((96, 4, 96), np.float32) for c in covs} for v in UVARS}
    static = {v: {c: np.zeros((4, 96), np.float32) for c in covs} for v in UVARS}
    mpos = {v: np.zeros((96, 4, 96), np.float32) for v in UVARS}
    mneg = {v: np.zeros((96, 4, 96), np.float32) for v in UVARS}
    for var in UVARS:
        pooled_all = {s: [] for s in range(4)}
        for h in range(1, 97):
            M = E[var][h - 1].reshape(n_days, 96).astype(float)
            ok_rows = cal_days & ~np.isnan(M).any(axis=1)
            for s in range(4):
                rows = ok_rows & (season_day == s)
                P = _pool_tod(M[rows], half)
                qa = np.quantile(np.abs(P), covs, axis=0)
                qs = np.quantile(P, [(1 - c) / 2 for c in covs] + [(1 + c) / 2 for c in covs], axis=0)
                for i, c in enumerate(covs):
                    sym[var][c][h - 1, s] = qa[i]
                    lo[var][c][h - 1, s] = np.maximum(-qs[i], 0)
                    hi[var][c][h - 1, s] = np.maximum(qs[len(covs) + i], 0)
                mpos[var][h - 1, s] = np.maximum(P, 0).mean(axis=0)
                mneg[var][h - 1, s] = np.maximum(-P, 0).mean(axis=0)
                pooled_all[s].append(M[rows])
        if uc.monotone_in_horizon:
            for c in covs:
                for d in (sym, lo, hi):
                    d[var][c] = np.maximum.accumulate(d[var][c], axis=0)
        for s in range(4):
            Pall = np.abs(_pool_tod(np.concatenate(pooled_all[s], axis=0), half))
            qa = np.quantile(Pall, covs, axis=0)
            for i, c in enumerate(covs):
                static[var][c][s] = qa[i]
    return Calibration(covs, sym, lo, hi, static, mpos, mneg)


class UncertaintyModel:
    def __init__(self, cal: Calibration, ts15: pd.DataFrame, coverage: float = 0.95,
                 symmetric: bool = True, horizon_dependent: bool = True, scale: float = 1.0):
        self.cal = cal
        self.cov = float(coverage)
        self.sym = symmetric
        self.dyn = horizon_dependent
        self.scale = float(scale)
        self.season = ts15["season"].to_numpy()
        self.tod = ts15["tod"].to_numpy()

    def _table(self, var: str, kind: str):
        if not self.dyn:
            st = self.cal.static[var][self.cov]
            return lambda h, s, t: st[s, t]
        tab = {"sym": self.cal.sym, "lo": self.cal.lo, "hi": self.cal.hi}[kind][var][self.cov]
        return lambda h, s, t: tab[h, s, t]

    def bounds(self, k: int, n: int, var: str = "net") -> tuple[np.ndarray, np.ndarray]:
        j = np.arange(k, k + n)
        h = np.arange(n)
        s = self.season[j]
        t = self.tod[j]
        if self.sym:
            d = self._table(var, "sym")(h, s, t)
            return self.scale * d.astype(float), self.scale * d.astype(float)
        dp = self._table(var, "hi")(h, s, t)
        dm = self._table(var, "lo")(h, s, t)
        return self.scale * dp.astype(float), self.scale * dm.astype(float)

    def expected_abs(self, k: int, n: int, var: str = "net") -> tuple[np.ndarray, np.ndarray]:
        j = np.arange(k, k + n)
        h = np.arange(n)
        return (self.cal.mean_pos[var][h, self.season[j], self.tod[j]].astype(float),
                self.cal.mean_neg[var][h, self.season[j], self.tod[j]].astype(float))


def coverage_table(E: dict, cal: Calibration, ts15: pd.DataFrame, splits=("train", "val", "test")) -> pd.DataFrame:
    n_days = len(ts15) // 96
    split_day = ts15.groupby("day")["split"].first().to_numpy()
    valid = ts15.groupby("day")["day_valid"].first().to_numpy().astype(bool)
    season_day = ts15.groupby("day")["season"].first().to_numpy()
    buckets = [(1, 4, "0-1 h"), (5, 16, "1-4 h"), (17, 48, "4-12 h"), (49, 96, "12-24 h")]
    rows = []
    for var in UVARS:
        for c in cal.coverage:
            for sp in splits:
                days = (split_day == sp) & valid
                for h0, h1, lab in buckets:
                    hits, tot = 0, 0
                    for h in range(h0, h1 + 1):
                        M = E[var][h - 1].reshape(n_days, 96)[days]
                        D = cal.sym[var][c][h - 1][season_day[days]]
                        ok = ~np.isnan(M)
                        if var == "pv":
                            ok &= D > 0
                        hits += int((np.abs(M[ok]) <= D[ok] + 1e-9).sum())
                        tot += int(ok.sum())
                    rows.append({"variable": var, "coverage_target": c, "split": sp, "horizon": lab,
                                 "empirical_coverage": hits / max(tot, 1), "n": tot})
    return pd.DataFrame(rows)


def bounds_summary(cal: Calibration, cov: float = 0.95) -> pd.DataFrame:
    rows = []
    for var in UVARS:
        tab = cal.sym[var][cov]
        for s, sname in enumerate(["DJF", "MAM", "JJA", "SON"]):
            for h in (1, 4, 16, 48, 96):
                rows.append({"variable": var, "season": sname, "horizon_step": h,
                             "mean_delta": float(tab[h - 1, s].mean()), "max_delta": float(tab[h - 1, s].max())})
    return pd.DataFrame(rows)


def write_residual_csvs(E: dict, F15h: dict, ts15: pd.DataFrame, out_dir=DATA_DIR / "residuals") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = ts15.index
    n_days = len(idx) // 96
    split_day = ts15.groupby("day")["split"].first().to_numpy()
    valid = ts15.groupby("day")["day_valid"].first().to_numpy()
    issue = idx[::96][:n_days].strftime("%Y-%m-%d %H:%M:%S")
    for var in UVARS:
        for h in range(1, 97):
            j = np.arange(n_days) * 96 + h - 1
            e = E[var][h - 1][j]
            if var == "net":
                y = (ts15["load_kw"] - ts15["pv_kw"] - ts15["wind_kw"]).to_numpy()[j]
            else:
                y = ts15[COL15[var]].to_numpy()[j]
            df = pd.DataFrame({"forecast_issue_time": issue,
                               "target_time": (idx[j] + pd.Timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S"),
                               "actual": np.round(y, 5), "forecast": np.round(y - e, 5), "residual": np.round(e, 5),
                               "split": split_day, "day_valid": valid})
            df.dropna().to_csv(out_dir / f"{var}_h{h:02d}.csv", index=False)
