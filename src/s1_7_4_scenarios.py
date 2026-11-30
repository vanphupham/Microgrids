"""Sections 1.7.4-1.7.5: day cases, Monte Carlo test trajectories, design scenarios, and stress cases S1-S10."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf

from .s1_7_1_config import DATA_DIR, Cfg, Params, load_config, params_from_cfg
from .s1_7_2_data import load_processed
from .s1_7_3_calibration import Calibration, UncertaintyModel
from .s1_7_3_forecast import COL15, VARS

QPH = 4


class _Unpickler(pickle.Unpickler):
    # forecaster.pkl files written before version 1.2 refer to the earlier module names
    RENAMED = {"src.forecast": "src.s1_7_3_forecast", "src.config": "src.s1_7_1_config"}

    def find_class(self, module, name):
        return super().find_class(self.RENAMED.get(module, module), name)


def hhmm_to_step(s: str) -> int:
    h, m = s.split(":")
    return (int(h) * 60 + int(m)) // 15


@dataclass
class DayCase:
    day: int
    label: str
    pv: np.ndarray
    wind: np.ndarray
    load: np.ndarray
    load_flex: np.ndarray
    rtp: np.ndarray
    buy: np.ndarray
    sell: np.ndarray
    grid: np.ndarray
    tou: np.ndarray
    f_da: dict
    F15_day: dict | None = None
    bess_energy_factor: float = 1.0
    bess_rte_drop: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def k0(self) -> int:
        return 96 * self.day


class DataBundle:
    def __init__(self, cfg: Cfg | None = None):
        self.cfg = cfg or load_config()
        self.ts = load_processed()
        with open(DATA_DIR / "processed" / "data_audit.json") as fh:
            self.audit = json.load(fh)
        self.P: Params = params_from_cfg(self.cfg, v_E=self.audit["v_E_mean_buy_price_train"])
        self.F = {k: v for k, v in np.load(DATA_DIR / "forecasts" / "F15h.npz").items()}
        with open(DATA_DIR / "forecasts" / "forecaster.pkl", "rb") as fh:
            self.fc = _Unpickler(fh).load()
        self.cal = Calibration.load(DATA_DIR / "residuals" / "calibration.npz")
        uc = self.cfg.uncertainty.calibration
        self.um = UncertaintyModel(self.cal, self.ts, coverage=uc.coverage, symmetric=uc.symmetric)
        t = self.ts
        self.n_days = len(t) // 96
        self.split_day = t.groupby("day")["split"].first().to_numpy()
        self.valid_day = t.groupby("day")["day_valid"].first().to_numpy().astype(bool)
        self.season_day = t.groupby("day")["season"].first().to_numpy()
        self.doy_day = t.groupby("day")["doy"].first().to_numpy()
        self.y = {v: t[COL15[v]].to_numpy() for v in VARS}
        self.flex = t["load_flex_kw"].to_numpy()
        self.tou_all = t["tou_charge"].to_numpy()
        self.tod = t["tod"].to_numpy()
        self.month = t["month"].to_numpy()
        self.weekend = t["weekend"].to_numpy()
        self.doy = t["doy"].to_numpy()
        first_fc_day = 8
        self.test_days = np.array([d for d in range(first_fc_day, self.n_days)
                                   if self.split_day[d] == "test" and self.valid_day[d]])
        self.train_days = np.array([d for d in range(first_fc_day, self.n_days)
                                    if self.split_day[d] == "train" and self.valid_day[d]])
        self.val_days = np.array([d for d in range(first_fc_day, self.n_days)
                                  if self.split_day[d] == "val" and self.valid_day[d]])
        self._da_res = None
        self._iqr = None

    def da_forecast(self, day: int) -> dict:
        H = 24 * day
        k0 = 96 * day
        f = {v: self.F[v][H, 0:96].astype(float) for v in VARS}
        sl = slice(k0, k0 + 96)
        f["load_flex"] = f["load"] * self.fc.flex_share_for(self.month[sl], self.weekend[sl], self.tod[sl])
        f["buy"] = f["price"] + self.tou_all[sl]
        f["sell"] = f["price"].copy()
        f["pvcs"] = self.fc.pvcs15_for(self.doy[sl], self.tod[sl])
        return f

    def rolling_real(self, day: int) -> dict:
        H0 = 24 * day
        return {v: self.F[v][H0:H0 + 24].astype(float) for v in VARS}

    def rolling_synthetic(self, day: int, act15: dict) -> dict:
        # synthetic days: the hourly rolling forecasts of MPC/RMPC are re-issued from the synthetic realization
        s = {k: v.copy() for k, v in self.fc.series.items()}
        H0 = 24 * day
        for v in VARS:
            s[v][H0:H0 + 24] = act15[v].reshape(24, QPH).mean(axis=1)
        H = np.arange(H0, H0 + 24)
        return self.fc.forecast15_for_hours(s, H)

    def da_residuals(self) -> dict:
        if self._da_res is None:
            out = {}
            for v in VARS:
                Fd = np.stack([self.F[v][24 * d, 0:96] for d in range(self.n_days)]).astype(float)
                out[v] = self.y[v].reshape(self.n_days, 96) - Fd
            self._da_res = out
        return self._da_res

    def central_band(self) -> dict:
        if self._iqr is None:
            E = self.da_residuals()
            band = {}
            for v in VARS:
                q = np.zeros((2, 4, 96))
                for s in range(4):
                    rows = [d for d in self.train_days if self.season_day[d] == s]
                    q[:, s] = np.nanquantile(E[v][rows], [0.25, 0.75], axis=0)
                band[v] = q
            self._iqr = band
        return self._iqr

    def _finish(self, day, label, act, grid=None, rolling="synthetic", **kw) -> DayCase:
        k0 = 96 * day
        sl = slice(k0, k0 + 96)
        tou = self.tou_all[sl]
        f = self.da_forecast(day)
        rtp = np.maximum(act["price"], 1e-4)
        case = DayCase(day=day, label=label, pv=act["pv"], wind=act["wind"], load=act["load"],
                       load_flex=act["load_flex"], rtp=rtp, buy=rtp + tou, sell=rtp.copy(),
                       grid=np.ones(96) if grid is None else grid, tou=tou, f_da=f, **kw)
        if rolling == "real":
            case.F15_day = self.rolling_real(day)
        else:
            case.F15_day = None
            case.meta["_act15"] = {"pv": act["pv"], "wind": act["wind"], "load": act["load"], "price": rtp}
        return case

    def ensure_rolling(self, case: DayCase) -> DayCase:
        if case.F15_day is None:
            case.F15_day = self.rolling_synthetic(case.day, case.meta["_act15"])
        return case

    def real_case(self, day: int, grid=None, label: str | None = None, **kw) -> DayCase:
        sl = slice(96 * day, 96 * day + 96)
        act = {v: self.y[v][sl].astype(float) for v in VARS}
        act["load_flex"] = self.flex[sl].astype(float)
        return self._finish(day, label or f"real_d{day}", act, grid=grid, rolling="real", **kw)

    def _apply_errors(self, day: int, e: dict) -> dict:
        # realization = day-ahead forecast + residuals, clipped to the physical range
        f = self.da_forecast(day)
        P = self.P
        act = {
            "pv": np.clip(f["pv"] + e["pv"], 0.0, P.pv_cap),
            "wind": np.clip(f["wind"] + e["wind"], 0.0, P.wind_cap),
            "load": np.maximum(f["load"] + e["load"], 0.0),
            "price": np.maximum(f["price"] + e["price"], 1e-4),
        }
        sl = slice(96 * day, 96 * day + 96)
        share = self.flex[sl] / np.maximum(self.y["load"][sl], 1e-6)
        act["load_flex"] = act["load"] * share
        return act

    def transfer_residuals(self, day: int, rday: int, scale: float = 1.0) -> dict:
        # residuals of day rday transferred to day `day`: PV in clear-sky units, load and price relative, wind absolute
        E = self.da_residuals()
        fd, fr = self.da_forecast(day), self.da_forecast(rday)
        cs_d, cs_r = fd["pvcs"], fr["pvcs"]
        thr = 0.02 * self.P.pv_cap
        pv_norm = np.where(cs_r > thr, E["pv"][rday] / np.maximum(cs_r, thr), 0.0)
        e = {
            "pv": scale * pv_norm * cs_d,
            "wind": scale * E["wind"][rday],
            "load": scale * E["load"][rday] / np.maximum(fr["load"], 1e-6) * fd["load"],
            "price": scale * E["price"][rday] / np.maximum(fr["price"], 1e-6) * fd["price"],
        }
        return e

    def mc_case(self, day: int, rday: int, island: tuple | None = None, scale: float = 1.0, label: str = "") -> DayCase:
        e = self.transfer_residuals(day, rday, scale)
        act = self._apply_errors(day, e)
        grid = np.ones(96)
        if island is not None:
            grid[island[0]:island[1]] = 0.0
        return self._finish(day, label or f"mc_d{day}_r{rday}", act, grid=grid,
                            meta={"residual_day": int(rday), "island": island, "error_scale": scale})

    def mc_trajectories(self, seed: int, n: int, island_probability: float | None = None,
                        durations_h=None, start_window=None, season_window: int | None = None,
                        force_island: bool | None = None, pool: str = "test") -> list[dict]:
        # forecast day d and residual day within +-season_window days; pool "test" for evaluation, "val" for tuning
        mc = self.cfg.experiment.monte_carlo
        p_isl = mc.island_probability if island_probability is None else island_probability
        durs = mc.island_duration_h if durations_h is None else durations_h
        win = mc.island_start_window if start_window is None else start_window
        sw = mc.season_window_days if season_window is None else season_window
        rng = np.random.default_rng(seed)
        days = {"test": self.test_days, "val": self.val_days}[pool]
        doy = self.doy_day
        out = []
        s0, s1 = hhmm_to_step(win[0]), hhmm_to_step(win[1])
        for i in range(n):
            d = int(rng.choice(days))
            dist = np.abs(doy[days] - doy[d])
            dist = np.minimum(dist, 366 - dist)
            pool = days[dist <= sw]
            r = int(rng.choice(pool))
            isl = None
            has = rng.random() < p_isl if force_island is None else force_island
            if has:
                dur = int(rng.choice(durs)) * 4
                st = int(rng.integers(s0, s1 + 1))
                isl = (st, min(96, st + dur))
            out.append({"id": i, "seed": seed, "day": d, "rday": r, "island": isl})
        return out

    def stress_days(self, n: int | None = None) -> np.ndarray:
        n = n or int(self.cfg.scenarios.stress_days.n_days)
        idx = np.unique(np.round(np.linspace(0, len(self.test_days) - 1, n)).astype(int))
        return self.test_days[idx]

    def stress_case(self, name: str, day: int, seed: int = 0) -> DayCase:
        sc = self.cfg.scenarios[name]
        f = self.da_forecast(day)
        E = self.da_residuals()
        band = self.central_band()
        s = self.season_day[day]
        # base: realized residual of the day clipped to the calibration inter-quartile band, then the stress of Table 1.7
        base = {v: np.clip(E[v][day], band[v][0, s], band[v][1, s]) for v in VARS}
        e = {v: base[v].copy() for v in VARS}
        grid = np.ones(96)
        kw = {}
        steps = np.arange(96)

        def window(w):
            return (steps >= hhmm_to_step(w[0])) & (steps < hhmm_to_step(w[1]))

        rtp_override = None
        if name == "S2":
            m = window(sc.window)
            e["pv"][m] = (sc.pv_factor - 1.0) * f["pv"][m]
            for ramp in sc.cloud_ramps:
                a = hhmm_to_step(ramp.start)
                b = a + int(ramp.minutes) // 15
                e["pv"][a:b] = (ramp.factor - 1.0) * f["pv"][a:b]
        elif name == "S3":
            rng = np.random.default_rng(10_000 + day + 7919 * seed)
            phi = np.exp(-0.25 / float(sc.correlation_hours))
            x = np.zeros(96)
            x[0] = rng.normal()
            for t in range(1, 96):
                x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
            x = x / max(np.abs(x).max(), 1e-9)
            e["wind"] = sc.wind_rel_amplitude * x * f["wind"]
        elif name in ("S4", "S4b"):
            m = window(sc.window)
            e["load"][m] = (sc.load_factor - 1.0) * f["load"][m]
        elif name == "S5":
            e["pv"] = (sc.pv_factor - 1.0) * f["pv"]
            e["wind"] = (sc.wind_factor - 1.0) * f["wind"]
            e["load"] = (sc.load_factor - 1.0) * f["load"]
        elif name == "S6":
            rtp_override = f["price"] + base["price"]
            m = window(sc.window)
            rtp_override[m] = sc.buy_factor * f["buy"][m] - self.tou_all[96 * day:96 * day + 96][m]
            m2 = window(sc.sell_window)
            rtp_override[m2] = sc.sell_factor * f["sell"][m2]
        elif name == "S7":
            kw = {"bess_energy_factor": float(sc.energy_factor), "bess_rte_drop": float(sc.rte_drop)}
        elif name == "S8":
            grid[window(sc.island_window)] = 0.0
        elif name == "S9":
            e["pv"] = (sc.pv_factor - 1.0) * f["pv"]
            e["wind"] = (sc.wind_factor - 1.0) * f["wind"]
            e["load"] = (sc.load_factor - 1.0) * f["load"]
            grid[window(sc.island_window)] = 0.0
            kw = {"bess_energy_factor": float(sc.bess_energy_factor)}
            rtp_override = f["price"] + base["price"]
            m = window(sc.price_window)
            rtp_override[m] = sc.price_factor * f["buy"][m] - self.tou_all[96 * day:96 * day + 96][m]
        elif name == "S10":
            for v in VARS:
                e[v] = float(sc.sigma_factor) * E[v][day]
            e["pv"] = e["pv"] + sc.pv_bias_clear_sky * f["pvcs"]
            e["load"] = e["load"] + sc.load_bias_rel * f["load"]
        elif name != "S1":
            raise KeyError(name)
        act = self._apply_errors(day, e)
        if rtp_override is not None:
            act["price"] = np.maximum(rtp_override, 1e-4)
        return self._finish(day, f"{name}_d{day}", act, grid=grid, meta={"stress": name}, **kw)

    def fit_copula(self) -> None:
        # Gaussian copula of the normalised day-ahead residuals, seasonal empirical marginals, Ledoit-Wolf correlation
        E = self.da_residuals()
        days = self.train_days
        Z = self._normalise(E, days)
        seasons = self.season_day[days]
        self.cop_marg = {}
        U = np.zeros_like(Z)
        for s in range(4):
            rows = seasons == s
            srt = np.sort(Z[rows], axis=0)
            self.cop_marg[s] = srt
            ranks = np.argsort(np.argsort(Z[rows], axis=0), axis=0)
            U[rows] = (ranks + 1) / (rows.sum() + 1)
        G = norm.ppf(U)
        live = Z.std(axis=0) > 1e-9
        lw = LedoitWolf().fit(G[:, live])
        C = lw.covariance_
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)
        self.cop_live = live
        self.cop_chol = np.linalg.cholesky(C + 1e-9 * np.eye(C.shape[0]))

    def _normalise(self, E: dict, days: np.ndarray) -> np.ndarray:
        out = []
        thr = 0.02 * self.P.pv_cap
        for d in days:
            f = self.da_forecast(d)
            pv = np.where(f["pvcs"] > thr, E["pv"][d] / np.maximum(f["pvcs"], thr), 0.0)
            out.append(np.concatenate([pv, E["wind"][d] / self.P.wind_cap,
                                       E["load"][d] / np.maximum(f["load"], 1e-6),
                                       E["price"][d] / np.maximum(f["price"], 1e-6)]))
        return np.asarray(out)

    def scenario_set(self, day: int, n_design: int, seed: int, n_raw: int | None = None,
                     grid: np.ndarray | None = None) -> dict:
        # n_raw copula samples reduced by k-means to n_design medoids with the cluster shares as probabilities
        if not hasattr(self, "cop_chol"):
            self.fit_copula()
        n_raw = n_raw or int(self.cfg.uncertainty.scenarios.n_raw)
        rng = np.random.default_rng(1_000_003 * seed + day)
        s = self.season_day[day]
        live = self.cop_live
        g = rng.standard_normal((n_raw, live.sum())) @ self.cop_chol.T
        u = norm.cdf(g)
        srt = self.cop_marg[s]
        n_s = srt.shape[0]
        Zs = np.zeros((n_raw, live.size))
        pos = u * (n_s - 1)
        lo = np.floor(pos).astype(int)
        w = pos - lo
        cols = np.where(live)[0]
        hi = np.minimum(lo + 1, n_s - 1)
        Zs[:, cols] = srt[lo, cols] * (1 - w) + srt[hi, cols] * w
        f = self.da_forecast(day)
        P = self.P
        e_pv = Zs[:, 0:96] * f["pvcs"]
        e_w = Zs[:, 96:192] * P.wind_cap
        e_l = Zs[:, 192:288] * f["load"]
        e_p = Zs[:, 288:384] * f["price"]
        pv = np.clip(f["pv"] + e_pv, 0, P.pv_cap)
        wd = np.clip(f["wind"] + e_w, 0, P.wind_cap)
        ld = np.maximum(f["load"] + e_l, 0)
        pr = np.maximum(f["price"] + e_p, 1e-4)
        xi = (ld - f["load"]) - (pv - f["pv"]) - (wd - f["wind"])
        dpr = pr - f["price"]
        feats = np.concatenate([xi / max(xi.std(), 1e-6), dpr / max(dpr.std(), 1e-9)], axis=1)
        k = min(n_design, n_raw)
        km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(feats)
        reps, prob = [], []
        for c in range(k):
            members = np.where(km.labels_ == c)[0]
            dist = ((feats[members] - km.cluster_centers_[c]) ** 2).sum(axis=1)
            reps.append(members[np.argmin(dist)])
            prob.append(len(members) / n_raw)
        reps = np.asarray(reps)
        fr = feats[reps]
        D = np.sqrt(((fr[:, None, :] - fr[None, :, :]) ** 2).mean(axis=2))
        return {"xi": xi[reps], "dprice": dpr[reps], "prob": np.asarray(prob), "dist": D,
                "pv_err": (pv - f["pv"])[reps], "wind_err": (wd - f["wind"])[reps],
                "load_err": (ld - f["load"])[reps], "feat_scale": (xi.std(), dpr.std())}

    def dro_radius(self, seed: int = 1, n_design: int = 30) -> float:
        # Wasserstein radius theta: mean distance from validation residual trajectories to the nearest design scenario
        vals = []
        for d in self.val_days[:: max(1, len(self.val_days) // 40)]:
            sset = self.scenario_set(d, n_design, seed, n_raw=500)
            E = self.da_residuals()
            f = self.da_forecast(d)
            xi_v = E["load"][d] - E["pv"][d] - E["wind"][d]
            dp_v = E["price"][d]
            sx, sp = sset["feat_scale"]
            fv = np.concatenate([xi_v / sx, dp_v / sp])
            fr = np.concatenate([sset["xi"] / sx, sset["dprice"] / sp], axis=1)
            vals.append(np.sqrt(((fr - fv) ** 2).mean(axis=1)).min())
            _ = f
        return float(np.mean(vals))


def write_scenario_config(cfg: Cfg, out=DATA_DIR / "scenario_config.csv") -> None:
    rows = []
    for k in ("S1", "S2", "S3", "S4", "S4b", "S5", "S6", "S7", "S8", "S9", "S10"):
        sc = dict(cfg.scenarios[k])
        name = sc.pop("name")
        rows.append({"scenario": k, "name": name, "definition": json.dumps(sc)})
    pd.DataFrame(rows).to_csv(out, index=False)


def write_outage_events(bundle: DataBundle, seeds, n: int, out=DATA_DIR / "outage_events.csv") -> None:
    rows = [{"source": "S8", "seed": "", "trajectory": "", "start": "17:00", "end": "21:00", "announced": True},
            {"source": "S9", "seed": "", "trajectory": "", "start": "17:00", "end": "21:00", "announced": True}]
    for sd in seeds:
        for tr in bundle.mc_trajectories(sd, n):
            if tr["island"] is not None:
                a, b = tr["island"]
                rows.append({"source": "monte_carlo", "seed": sd, "trajectory": tr["id"],
                             "start": f"{a // 4:02d}:{(a % 4) * 15:02d}", "end": f"{b // 4:02d}:{(b % 4) * 15:02d}",
                             "announced": True})
    pd.DataFrame(rows).to_csv(out, index=False)


def write_scenario_csv(bundle: DataBundle, day: int, n_design: int, seed: int, out_dir=DATA_DIR / "scenarios") -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    s = bundle.scenario_set(day, n_design, seed)
    cols = {"scenario_id": [f"S{i + 1:03d}" for i in range(len(s["prob"]))], "probability": np.round(s["prob"], 6)}
    for name, key in (("pv", "pv_err"), ("wind", "wind_err"), ("load", "load_err"), ("price", "dprice")):
        for h in range(96):
            cols[f"{name}_error_{h + 1}"] = np.round(s[key][:, h], 6)
    df = pd.DataFrame(cols)
    assert abs(df["probability"].sum() - 1.0) < 1e-6
    path = out_dir / f"scenarios_day{day}_{str(bundle.ts.index[96 * day].date())}_N{n_design}_seed{seed}.csv"
    df.to_csv(path, index=False)
    return str(path)
