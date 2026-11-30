"""Sections 1.8.4, 1.8.10, 1.8.11: two-way bootstrap, Wilson intervals, and solver outcomes from the run logs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import analysis.campaign as GA

B, SEED, ALPHA = 2000, 0, 0.95
PAIRS = [("DMPC", "DET"), ("RO-2S@G0.50", "DET"), ("RO-B@G0.50", "DET"), ("SO", "DET"), ("RMPC@G0.50", "DMPC"),
         ("DMPC", "RO-2S@G0.50"), ("RMPC@G0.50", "RO-2S@G0.50")]


def wcvar(x: np.ndarray, W: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    # weighted empirical CVaR (1.48) of x for every row of the weight matrix W
    o = np.argsort(x)
    xs, Ws = x[o], W[:, o]
    tot = Ws.sum(axis=1, keepdims=True)
    F = np.cumsum(Ws, axis=1) / tot
    j = np.minimum((F < alpha).sum(axis=1), len(x) - 1)
    eta = xs[j][:, None]
    return eta[:, 0] + (Ws * np.maximum(xs[None, :] - eta, 0)).sum(axis=1) / (tot[:, 0] * (1 - alpha))


def weights(d: np.ndarray, r: np.ndarray, how: str, rng: np.random.Generator) -> np.ndarray:
    # bootstrap multiplicities (B x n); two-way (pigeonhole): product of forecast-day and residual-day multiplicities
    n = len(d)
    if how == "trajectory":
        idx = rng.integers(0, n, (B, n))
        return np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)

    def cluster(keys):
        u, inv = np.unique(keys, return_inverse=True)
        cnt = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)])
        return cnt[:, inv].astype(float)

    if how == "forecast_day":
        return cluster(d)
    if how == "residual_day":
        return cluster(r)
    if how == "two_way":
        return cluster(d) * cluster(r)
    raise ValueError(how)


def clustered(tm: pd.DataFrame, rm: pd.DataFrame) -> pd.DataFrame:
    # Table 1.14
    t = tm[(tm.scenario == "TEST") & (tm.kappa == 1.0)]
    src = rm[(rm.scenario == "TEST")][["traj", "case_day", "case_rday"]].drop_duplicates("traj").set_index("traj")
    piv = {c: t.pivot(index="traj", columns="method", values=c) for c in ("C_op_adj", "shed_event")}
    trajs = piv["C_op_adj"].index.intersection(src.index)
    d = src.loc[trajs, "case_day"].to_numpy(int)
    r = src.loc[trajs, "case_rday"].to_numpy(int)
    rows = []
    for how in ("trajectory", "forecast_day", "residual_day", "two_way"):
        W = weights(d, r, how, np.random.default_rng(SEED))
        wm = lambda x: (W @ x) / W.sum(axis=1)
        for m in GA.sort_methods(piv["C_op_adj"].columns):
            if m not in GA.main_labels():
                continue
            c = piv["C_op_adj"].loc[trajs, m].to_numpy(float)
            s = piv["shed_event"].loc[trajs, m].to_numpy(float)
            for stat, v in (("mean_Cadj", wm(c)), ("cvar95_Cadj", wcvar(c, W)), ("r_shed", 100 * wm(s))):
                lo, hi = np.percentile(v, [2.5, 97.5])
                rows.append({"resampling": how, "kind": "level", "method": m, "baseline": "", "stat": stat,
                             "ci_lo": lo, "ci_hi": hi})
        for m, b in PAIRS:
            ca, cb = (piv["C_op_adj"].loc[trajs, x].to_numpy(float) for x in (m, b))
            sa, sb = (piv["shed_event"].loc[trajs, x].to_numpy(float) for x in (m, b))
            for stat, v in (("mean_Cadj", wm(ca - cb)), ("cvar95_Cadj", wcvar(ca, W) - wcvar(cb, W)),
                            ("r_shed", 100 * wm(sa - sb))):
                lo, hi = np.percentile(v, [2.5, 97.5])
                rows.append({"resampling": how, "kind": "paired", "method": m, "baseline": b, "stat": stat,
                             "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rows)
    out.attrs["n_forecast_days"] = int(len(np.unique(d)))
    out.attrs["n_residual_days"] = int(len(np.unique(r)))
    return out


def wilson(k: int, n: int, z: float = norm.ppf(0.975)) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def stress_shed(tm: pd.DataFrame) -> pd.DataFrame:
    # Table 1.22
    s = tm[tm.scenario.str.match(r"^S\d")]
    rows = []
    for (sc, m), g in s.groupby(["scenario", "method"]):
        k, n = int(g.shed_event.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"scenario": sc, "method": m, "N": n, "n_shed_days": k, "r_shed": 100 * k / n,
                     "wilson_lo": 100 * lo, "wilson_hi": 100 * hi, "EENS_kWh": g.ENS_kWh.mean(),
                     "Cadj_mean": g.C_op_adj.mean()})
    return pd.DataFrame(rows)


def stress_paired(tm: pd.DataFrame) -> pd.DataFrame:
    pairs = [("RMPC@G0.50", "DMPC"), ("RO-2S@G0.50", "DET"), ("RO-2S@G0.50", "DMPC"), ("RMPC@G0.50", "RO-2S@G0.50")]
    rows = []
    for sc in ("S4b", "S5", "S8", "S9", "S10"):
        sub = tm[tm.scenario == sc]
        for m, b in pairs:
            for col, scale in (("shed_event", 100.0), ("C_op_adj", 1.0)):
                p = sub.pivot(index="traj", columns="method", values=col)[[m, b]].dropna().astype(float)
                dd = scale * (p[m] - p[b]).to_numpy()
                rng = np.random.default_rng(SEED)
                means = dd[rng.integers(0, len(dd), (B, len(dd)))].mean(axis=1)
                lo, hi = np.percentile(means, [2.5, 97.5])
                rows.append({"scenario": sc, "method": m, "baseline": b, "metric": col, "N": len(dd),
                             "mean_diff": dd.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def solver_outcomes() -> dict:
    sl = GA.load("test_k1_", "solver_log")
    rm = GA.load("test_k1_", "run_metrics")
    out = {}
    tl = sl[sl.status.astype(str).str.contains("time", case=False)]
    out["time_limit"] = (tl.groupby("method").mip_gap.agg(["size", "min", "median", "max"]).reset_index()
                         .to_dict(orient="records"))
    out["time_limit_solves"] = tl[["method", "traj", "k", "solve_time_s", "mip_gap"]].to_dict(orient="records")
    for m in ("RO-B@G0.50",):
        a = sl[(sl.method == m) & (sl.k == 0)]
        r = rm[rm.method == m]
        failed = a[a.status.astype(str).str.startswith("failed")]
        plan = r.case_day.astype(int).astype(str) + "|" + r.case_island.where(r.case_island.notna(), "none").astype(str)
        fb = r.fallback_plan.astype(str).str.lower().eq("true")
        out[m] = {"trajectories": int(len(r)), "distinct_plans": int(plan.nunique()),
                  "distinct_failed_plans": int(plan[fb].nunique()), "plan_solves_ok": int(len(a) - len(failed)),
                  "failed_plans": int(len(failed)), "trajectories_on_failed_plans": int(failed.n_traj_sharing.sum()),
                  "fallback_trajectories": int(r.fallback_plan.astype(str).str.lower().eq("true").sum()),
                  "plan_solves_logged": int(len(a)), "status_counts": a.status.astype(str).value_counts().to_dict()}
    return out


def spill(tm: pd.DataFrame) -> pd.DataFrame:
    s = tm[tm.spill_kWh > 1e-9][["method", "scenario", "kappa", "traj", "spill_kWh", "C_spill", "E_curt_kWh"]]
    return s.sort_values(["scenario", "kappa", "method"])


def spill_detail(sp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sc, k), g in sp.groupby(["scenario", "kappa"]):
        prefix = ("test_k1_" if k == 1.0 else "kappa_") if sc == "TEST" else "stress_"
        dl = GA.load(prefix)
        key = g[["method", "scenario", "kappa", "traj"]]
        x = dl.merge(key, on=["method", "scenario", "kappa", "traj"])
        rows.append(x[x.P_spill > 1e-9])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def pv_daylight() -> dict:
    t = pd.read_csv(GA.ROOT / "data" / "residuals_test.csv.gz")
    pv = t[t.q == "PV"]
    cov = np.where(pv.Delta > 0, pv.e.abs() <= pv.Delta, pv.e.abs() <= 1e-9)
    day = (pv.forecast > 1e-6) | (pv.actual > 1e-6)
    by_h = pd.DataFrame({"h": pv.h, "cov": cov, "day": day})
    dl = by_h[by_h.day]
    return {"all_intervals": float(cov.mean()), "daylight_intervals": float(cov[day].mean()),
            "daylight_share": float(day.mean()),
            "daylight_min_over_h": float(dl.groupby("h")["cov"].mean().min())}


def dro_radius() -> float:
    # without the dataset, the published radius is reused
    from src.runner import dro_theta
    try:
        return float(dro_theta())
    except FileNotFoundError:
        return float(json.load(open(GA.ROOT / "metrics" / "supplement.json"))["dro_radius"])


def main() -> None:
    if len(sys.argv) > 1:
        GA.set_root(Path(sys.argv[1]))
    out = GA.D("metrics")
    tm = pd.read_csv(GA.ROOT / "metrics" / "traj_metrics.csv.gz")
    rm = GA.load("test_k1_", "run_metrics")
    cl = clustered(tm, rm)
    cl.to_csv(out / "supplement_clustered_bootstrap.csv", index=False)
    st = stress_shed(tm)
    st.to_csv(out / "supplement_stress_rshed.csv", index=False)
    stress_paired(tm).to_csv(out / "supplement_stress_paired.csv", index=False)
    sp = spill(tm)
    sp.to_csv(out / "supplement_spill.csv", index=False)
    spd = spill_detail(sp)
    if len(spd):
        spd.to_csv(out / "supplement_spill_intervals.csv", index=False)
    res = {"clustered_bootstrap": {"B": B, "seed": SEED, **cl.attrs}, "solver": solver_outcomes(),
           "pv_coverage": pv_daylight(), "dro_radius": dro_radius()}
    with open(out / "supplement.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:4000])
    print(sp.to_string())


if __name__ == "__main__":
    main()
