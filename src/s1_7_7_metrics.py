"""Section 1.7.7: per-day metrics of a simulated day (Eqs. 1.66-1.70) and paired statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .s1_7_1_config import Params
from .s1_7_6_realtime_controller import EVENTS, DayResult

POLICY_EVENTS = ("soc_lo", "soc_hi", "bess_p", "dg_hi", "dg_lo", "dg_ramp", "grid_imp", "grid_exp")


def day_metrics(r: DayResult, P: Params, plan_time: float | None = None) -> dict:
    a, c, ev = r.arrays, r.costs, r.events
    dt = P.dt
    comp = {f"cost_{k}": float(v.sum()) for k, v in c.items()}
    raw = sum(comp.values())
    soc_final = float(a["soc_next"][-1])
    E_act = r.B.E if r.B is not None else P.E
    adj = P.v_E * E_act * (P.soc_T - soc_final) if P.has_bess else 0.0
    ens = float(a["shed"].sum() * dt)
    demand = float(a["load"].sum() * dt)
    curt = float(a["curt"].sum() * dt)
    res_av = float(a["res"].sum() * dt)
    thr = float(np.abs(a["pb"]).sum() * dt)
    socs = np.concatenate([a["soc"], [soc_final]])
    # cost = C_op (1.66) + terminal-energy correction = C_op_adj (1.67)
    out = {
        "label": r.label, "method": r.method, **{k: v for k, v in r.meta.items() if not k.startswith("_")},
        **comp, "cost_raw": raw, "cost_terminal_adj": adj, "cost": raw + adj,
        "ens_kwh": ens, "lpsp": ens / max(demand, 1e-9), "demand_kwh": demand,
        "curt_kwh": curt, "res_kwh": res_av, "res_util": 1 - curt / res_av if res_av > 0 else 1.0,
        "spill_kwh": float(a["spill"].sum() * dt),
        "bess_throughput_kwh": thr, "soc_min": float(socs.min()), "soc_max": float(socs.max()),
        "soc_final": soc_final, "terminal_soc_error": abs(soc_final - P.soc_T),
        "terminal_band_violation": bool(abs(soc_final - P.soc_T) > P.soc_T_tol + 1e-6),
        "dg_kwh": float(a["pdg"].sum() * dt), "dg_on_steps": int(a["u"].sum()),
        "grid_import_kwh": float(np.maximum(a["grid"], 0).sum() * dt),
        "grid_export_kwh": float(np.maximum(-a["grid"], 0).sum() * dt),
        "peak_import_kw": float(a["grid"].max()),
    }
    for e in EVENTS:
        out[f"ev_{e}"] = int(ev[e].sum())
    out["viol_any"] = bool(any(ev[e].any() for e in EVENTS))
    out["viol_policy"] = bool(any(ev[e].any() for e in POLICY_EVENTS))
    out["viol_reliability"] = bool(ens > 1e-6 or out["spill_kwh"] > 1e-6)
    out["shed_event"] = bool(ens > 1e-6)
    st = np.asarray(r.solve_times, float)
    if st.size:
        out.update(solve_mean=float(np.nanmean(st)), solve_max=float(np.nanmax(st)), n_solves=int(st.size),
                   solve_total=float(np.nansum(st)), solver_failures=int(r.solver_failures),
                   solve_p50=float(np.nanquantile(st, 0.5)), solve_p95=float(np.nanquantile(st, 0.95)))
    elif plan_time is not None:
        out.update(solve_mean=float(plan_time), solve_max=float(plan_time), n_solves=1, solve_total=float(plan_time),
                   solver_failures=0, solve_p50=float(plan_time), solve_p95=float(plan_time))
    out.update({f"model_{k}": v for k, v in r.model_size.items()})
    return out


def cvar(x: np.ndarray, alpha: float = 0.95) -> tuple[float, float]:
    x = np.sort(np.asarray(x, float))
    var = float(np.quantile(x, alpha))
    tail = x[x >= var - 1e-12]
    return var, float(tail.mean())


def summarize(df: pd.DataFrame, group: str = "method", alpha: float = 0.95) -> pd.DataFrame:
    rows = []
    for m, g in df.groupby(group, sort=False):
        c = g["cost"].to_numpy()
        var, cv = cvar(c, alpha)
        row = {group: m, "n": len(g), "mean_cost": c.mean(), "median_cost": np.median(c), "std_cost": c.std(ddof=1) if len(c) > 1 else 0.0,
               "p95_cost": var, "cvar95_cost": cv, "worst_cost": c.max(),
               "mean_ens_kwh": g["ens_kwh"].mean(), "p_shed": g["shed_event"].mean(), "lpsp": g["ens_kwh"].sum() / g["demand_kwh"].sum(),
               "mean_curt_kwh": g["curt_kwh"].mean(), "res_util": 1 - g["curt_kwh"].sum() / max(g["res_kwh"].sum(), 1e-9),
               "viol_rate": g["viol_any"].mean(), "viol_policy_rate": g["viol_policy"].mean(),
               "viol_reliability_rate": g["viol_reliability"].mean(),
               "mean_throughput_kwh": g["bess_throughput_kwh"].mean(), "mean_soc_min": g["soc_min"].mean(),
               "mean_terminal_soc_error": g["terminal_soc_error"].mean(), "terminal_band_viol_rate": g["terminal_band_violation"].mean(),
               "mean_deg_cost": g["cost_deg"].mean()}
        for e in EVENTS:
            row[f"rate_{e}"] = (g[f"ev_{e}"] > 0).mean()
        if "solve_mean" in g:
            row.update(solve_mean=g["solve_mean"].mean(), solve_max=g["solve_max"].max(),
                       solver_failures=int(g.get("solver_failures", pd.Series(0)).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(df: pd.DataFrame, baseline: str, metric: str = "cost", key: str = "traj",
                 methods: list | None = None, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    # method - baseline on identical trajectories, t and bootstrap intervals, Wilcoxon signed-rank test
    piv = df.pivot_table(index=key, columns="method", values=metric, aggfunc="first")
    rng = np.random.default_rng(seed)
    rows = []
    for m in (methods or [c for c in piv.columns if c != baseline]):
        if m == baseline or m not in piv:
            continue
        d = (piv[m] - piv[baseline]).dropna().to_numpy()
        n = len(d)
        if n < 2:
            continue
        se = d.std(ddof=1) / np.sqrt(n)
        tq = stats.t.ppf(0.975, n - 1)
        boots = rng.choice(d, (n_boot, n), replace=True).mean(axis=1)
        try:
            w = stats.wilcoxon(d, zero_method="zsplit") if np.any(d != 0) else None
            p = float(w.pvalue) if w is not None else 1.0
        except ValueError:
            p = np.nan
        rows.append({"method": m, "baseline": baseline, "metric": metric, "n": n, "mean_diff": d.mean(), "sd_diff": d.std(ddof=1),
                     "ci95_lo_t": d.mean() - tq * se, "ci95_hi_t": d.mean() + tq * se,
                     "ci95_lo_boot": np.quantile(boots, 0.025), "ci95_hi_boot": np.quantile(boots, 0.975),
                     "wilcoxon_p": p, "share_better": float((d < 0).mean())})
    return pd.DataFrame(rows)


def reserve_up(s: dict, P) -> np.ndarray:
    # upward reserve (kW): DG headroom within one ramp step + BESS discharge headroom
    u = np.asarray(s["u"]) > 0.5
    dg = np.where(u, np.minimum(P.dg_pmax - s["pdg"], P.dg_rup), 0.0)
    E, eta_d = float(s["bess_E"]), float(s["bess_eta_d"])
    lim = np.minimum(P.pdis_max, np.maximum(s["soc"] - P.soc_min, 0.0) * E * eta_d / P.dt) if E > 1e-9 else np.zeros_like(s["pb"])
    bess = np.maximum(lim - s["pb"], 0.0)
    return np.maximum(dg, 0.0) + bess
