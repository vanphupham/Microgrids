"""Section 1.7.1: ridge-regression forecaster, issued at 00:00 (day-ahead) and at every hour (rolling)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .s1_7_1_config import DATA_DIR, Cfg
from .s1_7_2_data import upsample_mean_preserving

VARS = ("pv", "wind", "load", "price")
COL15 = {"pv": "pv_kw", "wind": "wind_kw", "load": "load_kw", "price": "rtp"}
N_LEAD = 25
QPH = 4


def _circ_window_quantile(values_by_doy: np.ndarray, doys: np.ndarray, q: float, half_window: int) -> np.ndarray:
    out = np.zeros((367, values_by_doy.shape[1]))
    for d in range(1, 367):
        dist = np.abs(doys - d)
        dist = np.minimum(dist, 366 - dist)
        sel = dist <= half_window
        out[d] = np.quantile(values_by_doy[sel], q, axis=0)
    out[0] = out[1]
    return out


@dataclass
class HourlyCalendar:
    hod: np.ndarray
    doy: np.ndarray
    month: np.ndarray
    weekend: np.ndarray


class Forecaster:
    # one direct ridge regression per variable and hourly lead (1-25 h) on completed hourly averages

    def __init__(self, cfg: Cfg, ts15: pd.DataFrame):
        self.cfg = cfg
        self.pv_cap = float(cfg.system.pv.capacity_kw)
        self.wind_cap = float(cfg.system.wind.capacity_kw)
        hourly = ts15[["pv_kw", "wind_kw", "load_kw", "load_flex_kw", "rtp", "t2m"]].resample("h").mean()
        self.h_index = hourly.index
        self.series = {
            "pv": hourly["pv_kw"].to_numpy(), "wind": hourly["wind_kw"].to_numpy(),
            "load": hourly["load_kw"].to_numpy(), "price": hourly["rtp"].to_numpy(),
            "t2m": hourly["t2m"].to_numpy(),
        }
        idx = self.h_index
        self.cal = HourlyCalendar(hod=np.asarray(idx.hour), doy=np.asarray(idx.dayofyear),
                                  month=np.asarray(idx.month), weekend=np.asarray(idx.dayofweek >= 5, dtype=int))
        split_day = ts15.groupby("day")["split"].first().to_numpy()
        valid_day = ts15.groupby("day")["day_valid"].first().to_numpy().astype(bool)
        hday = np.arange(len(idx)) // 24
        self.h_split = split_day[hday]
        self.h_valid = valid_day[hday]
        self.n_hours = len(idx)
        self.coef: dict[str, list[np.ndarray]] = {}
        self.ts15 = ts15

    def fit_climatology(self) -> None:
        tr = (self.h_split == "train") & self.h_valid
        cal = self.cal
        nday = self.n_hours // 24
        pv = self.series["pv"].reshape(nday, 24)
        doy_d = cal.doy.reshape(nday, 24)[:, 0]
        trd = tr.reshape(nday, 24)[:, 0]
        self.pvcs_h = _circ_window_quantile(pv[trd], doy_d[trd], 0.98, 15)
        pv15 = self.ts15["pv_kw"].to_numpy().reshape(nday, 96)
        self.pvcs_15 = _circ_window_quantile(pv15[trd], doy_d[trd], 0.98, 15)
        self.pvcs_15 = np.minimum(self.pvcs_15, self.pv_cap)
        self.clim = {}
        for v in ("wind", "load", "price"):
            tab = np.zeros((13, 2, 24))
            s = pd.DataFrame({"y": self.series[v][tr], "m": cal.month[tr], "w": cal.weekend[tr], "h": cal.hod[tr]})
            g = s.groupby(["m", "w", "h"])["y"].mean()
            for (m, w, h), val in g.items():
                tab[m, w, h] = val
            if v == "wind":
                g2 = s.groupby(["m", "h"])["y"].mean()
                for (m, h), val in g2.items():
                    tab[m, :, h] = val
            self.clim[v] = tab
        csi = np.full(self.n_hours, np.nan)
        cs = self.pvcs_h[cal.doy, cal.hod]
        ok = cs > 0.05 * self.pv_cap
        csi[ok] = self.series["pv"][ok] / cs[ok]
        s = pd.DataFrame({"c": csi[tr], "m": cal.month[tr], "h": cal.hod[tr]}).dropna()
        tab = np.ones((13, 24))
        for (m, h), val in s.groupby(["m", "h"])["c"].mean().items():
            tab[m, h] = val
        self.csi_clim = np.clip(tab, 0, 1.2)
        t = self.ts15
        trm = (t["split"] == "train") & (t["day_valid"] == 1)
        share = (t.loc[trm, "load_flex_kw"] / t.loc[trm, "load_kw"]).groupby(
            [t.loc[trm, "month"], t.loc[trm, "weekend"], t.loc[trm, "tod"]]).mean()
        tab = np.full((13, 2, 96), float(share.mean()))
        for (m, w, k), val in share.items():
            tab[m, w, k] = val
        self.flex_share = tab

    def _aux(self, s: dict) -> dict:
        cal = self.cal
        cs = self.pvcs_h[cal.doy, cal.hod]
        csi = np.full(self.n_hours, np.nan)
        ok = cs > 0.05 * self.pv_cap
        csi[ok] = s["pv"][ok] / cs[ok]
        csi_ff = pd.Series(csi).ffill().fillna(1.0).clip(0, 1.2).to_numpy()
        out = {"cs": cs, "csi_ff": csi_ff}
        for v in ("pv", "wind", "load", "price"):
            out["cum_" + v] = np.concatenate([[0.0], np.cumsum(s[v])])
        out["cum_cs"] = np.concatenate([[0.0], np.cumsum(cs)])
        return out

    def _features(self, var: str, s: dict, aux: dict, H: np.ndarray, lead: int) -> np.ndarray:
        cal = self.cal
        t = np.minimum(H + lead - 1, self.n_hours - 1)
        last = H - 1
        m_back = 24 * int(np.ceil(lead / 24))
        yday = t - m_back
        y = s[var]

        def mean_back(v, n):
            c = aux["cum_" + v]
            return (c[H] - c[H - n]) / n

        if var == "pv":
            cs_t = aux["cs"][t]
            csi_last = aux["csi_ff"][last]
            c24 = aux["cum_cs"]
            den = c24[H] - c24[H - 24]
            csi_day = np.clip((aux["cum_pv"][H] - aux["cum_pv"][H - 24]) / np.maximum(den, 1e-6), 0, 1.2)
            X = np.column_stack([cs_t, cs_t * csi_last, cs_t * csi_day, y[yday],
                                 cs_t * self.csi_clim[cal.month[t], cal.hod[t]]])
        elif var == "wind":
            X = np.column_stack([np.ones_like(H, float), y[last], mean_back("wind", 3), y[yday],
                                 self.clim["wind"][cal.month[t], cal.weekend[t], cal.hod[t]], mean_back("wind", 24)])
        elif var == "load":
            T = s["t2m"][last]
            X = np.column_stack([np.ones_like(H, float), y[last], y[yday], y[t - 168],
                                 self.clim["load"][cal.month[t], cal.weekend[t], cal.hod[t]],
                                 mean_back("load", 24), T, T * T,
                                 y[last] - self.clim["load"][cal.month[last], cal.weekend[last], cal.hod[last]]])
        elif var == "price":
            X = np.column_stack([np.ones_like(H, float), y[last], y[yday], y[t - 168],
                                 self.clim["price"][cal.month[t], cal.weekend[t], cal.hod[t]], mean_back("price", 24)])
        else:
            raise KeyError(var)
        return X

    def _clip(self, var: str, f: np.ndarray, t: np.ndarray, aux: dict) -> np.ndarray:
        if var == "pv":
            return np.where(aux["cs"][t] <= 0, 0.0, np.clip(f, 0.0, self.pv_cap))
        if var == "wind":
            return np.clip(f, 0.0, self.wind_cap)
        if var == "load":
            return np.maximum(f, 0.0)
        return np.maximum(f, 1e-4)

    def fit(self, ridge: float = 1e-3) -> "Forecaster":
        self.fit_climatology()
        s = self.series
        aux = self._aux(s)
        H_all = np.arange(24 * 8, self.n_hours - N_LEAD)
        for var in VARS:
            coefs = []
            for lead in range(1, N_LEAD + 1):
                t = H_all + lead - 1
                sel = (self.h_split[t] == "train") & self.h_valid[t] & self.h_valid[H_all - 1]
                if var == "pv":
                    sel &= aux["cs"][t] > 0
                H = H_all[sel]
                X = self._features(var, s, aux, H, lead)
                y = s[var][H + lead - 1]
                sc = np.sqrt((X ** 2).mean(axis=0)) + 1e-9
                Xs = X / sc
                A = Xs.T @ Xs + ridge * len(y) * np.eye(X.shape[1])
                beta = np.linalg.solve(A, Xs.T @ y) / sc
                coefs.append(beta)
            self.coef[var] = coefs
        return self

    def predict_hourly(self, s: dict, H: np.ndarray, aux: dict | None = None) -> dict:
        aux = aux or self._aux(s)
        out = {}
        for var in VARS:
            F = np.empty((len(H), N_LEAD))
            for lead in range(1, N_LEAD + 1):
                X = self._features(var, s, aux, H, lead)
                F[:, lead - 1] = self._clip(var, X @ self.coef[var][lead - 1],
                                            np.minimum(H + lead - 1, self.n_hours - 1), aux)
            out[var] = F
        return out

    def forecast15_for_hours(self, s: dict, H: np.ndarray, aux: dict | None = None) -> dict:
        aux = aux or self._aux(s)
        FH = self.predict_hourly(s, H, aux)
        return {v: self._fast_downscale(v, s[v][H - 1], FH[v]) for v in VARS}

    def forecast_all(self) -> dict:
        # F15h[var][H] = 15-min forecast issued at hour H for the next 25 h (100 steps)
        s = self.series
        aux = self._aux(s)
        H = np.arange(24 * 8, self.n_hours)
        FH = self.predict_hourly(s, H, aux)
        out = {}
        for v in VARS:
            full = np.full((self.n_hours, QPH * N_LEAD), np.nan, dtype=np.float32)
            full[H] = self._fast_downscale(v, s[v][H - 1], FH[v])
            out[v] = full
        return out

    def _fast_downscale(self, var: str, last_actual: np.ndarray, FH: np.ndarray) -> np.ndarray:
        # same mean-preserving disaggregation as the data (Section 1.7.1), anchored at the last hourly actual
        if var == "price":
            return np.repeat(FH, QPH, axis=1)
        hi = {"pv": self.pv_cap, "wind": self.wind_cap}.get(var, np.inf)
        seq = np.concatenate([last_actual[:, None], FH], axis=1)
        n, L = seq.shape
        centres = np.arange(L) + 0.5
        sub = (np.arange(L * QPH) + 0.5) / QPH
        pos = np.clip(np.searchsorted(centres, sub) - 1, 0, L - 2)
        wgt = np.clip((sub - centres[pos]) / (centres[pos + 1] - centres[pos]), 0.0, 1.0)
        w = seq[:, pos] * (1 - wgt) + seq[:, pos + 1] * wgt
        w = w.reshape(n, L, QPH)
        x = seq
        lo_d = np.minimum(0.0 - w.max(axis=2), x - w.mean(axis=2) - 1.0)
        hi_d = (hi - w.min(axis=2)) if np.isfinite(hi) else (x - w.mean(axis=2) + 1.0)
        for _ in range(50):
            mid = 0.5 * (lo_d + hi_d)
            val = np.clip(w + mid[..., None], 0.0, hi).mean(axis=2)
            low = val < x
            lo_d = np.where(low, mid, lo_d)
            hi_d = np.where(low, hi_d, mid)
        res = np.clip(w + 0.5 * (lo_d + hi_d)[..., None], 0.0, hi).reshape(n, L * QPH)
        return res[:, QPH:]

    def pvcs15_for(self, doy: np.ndarray, tod: np.ndarray) -> np.ndarray:
        return self.pvcs_15[doy, tod]

    def flex_share_for(self, month: np.ndarray, weekend: np.ndarray, tod: np.ndarray) -> np.ndarray:
        return self.flex_share[month, weekend, tod]


def forecast_at(F15h: np.ndarray, k: int, n_steps: int) -> np.ndarray:
    H, r = divmod(k, QPH)
    return F15h[H, r:r + n_steps]


def residual_by_target(F15h: np.ndarray, y15: np.ndarray, h: int) -> np.ndarray:
    # forecast residual at lead h: e_h[j] = y[j] - forecast issued at k = j - h + 1
    N = len(y15)
    j = np.arange(N)
    k = j - h + 1
    ok = k >= 0
    H, r = np.divmod(np.where(ok, k, 0), QPH)
    f = F15h[H, r + h - 1].astype(float)
    f[~ok] = np.nan
    return y15 - f


def evaluate_forecasts(F15h: dict, ts15: pd.DataFrame, splits=("val", "test")) -> pd.DataFrame:
    rows = []
    caps = {"pv": 250.0, "wind": 150.0}
    for var in VARS:
        y = ts15[COL15[var]].to_numpy()
        n_days = len(y) // 96
        E = np.full((n_days, 96), np.nan)
        Fd = np.full((n_days, 96), np.nan)
        for d in range(n_days):
            Fd[d] = F15h[var][24 * d, 0:96]
        Y = y.reshape(n_days, 96)
        E = Y - Fd
        split_day = ts15.groupby("day")["split"].first().to_numpy()
        valid = ts15.groupby("day")["day_valid"].first().to_numpy().astype(bool)
        for sp in splits:
            sel = (split_day == sp) & valid & ~np.isnan(Fd).any(axis=1)
            e = E[sel].ravel()
            yy = Y[sel].ravel()
            row = {"variable": var, "split": sp, "n_days": int(sel.sum()),
                   "MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)), "P95_abs_error": np.quantile(np.abs(e), 0.95),
                   "bias": np.mean(e), "mean_actual": np.mean(yy)}
            if var in caps:
                row["nRMSE_pct_cap"] = 100 * row["RMSE"] / caps[var]
                row["MAPE_pct"] = np.nan
            else:
                row["nRMSE_pct_cap"] = np.nan
                row["MAPE_pct"] = 100 * np.mean(np.abs(e) / np.maximum(np.abs(yy), 1e-6))
            rows.append(row)
    return pd.DataFrame(rows)


def write_dayahead_csvs(F15h: dict, ts15: pd.DataFrame, out_dir=DATA_DIR) -> None:
    # target_time is the END of the 15-min interval
    idx = ts15.index
    n_days = len(idx) // 96
    names = {"pv": "pv_forecast_kw", "wind": "wind_forecast_kw", "load": "load_forecast_kw", "price": "rtp_forecast"}
    issue = np.repeat(idx[::96][:n_days], 96)
    target_end = idx[: n_days * 96] + pd.Timedelta(minutes=15)
    hstep = np.tile(np.arange(1, 97), n_days)
    for var in VARS:
        vals = np.concatenate([F15h[var][24 * d, 0:96] for d in range(n_days)])
        df = pd.DataFrame({"forecast_issue_time": issue.strftime("%Y-%m-%d %H:%M:%S"),
                           "target_time": target_end.strftime("%Y-%m-%d %H:%M:%S"),
                           "horizon_step": hstep, names[var]: np.round(vals, 5)})
        df = df.dropna()
        fname = {"price": "price_forecast.csv"}.get(var, f"{var}_forecast.csv")
        df.to_csv(out_dir / fname, index=False)
