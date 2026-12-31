"""Section 1.8.1: per-day metrics of a simulated day and paired statistics."""
from __future__ import annotations

import numpy as np

from .s1_8_config import Params
from .s1_8_realtime_controller import EVENTS, DayResult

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
    # cost = C_op + terminal-energy correction = C_op_adj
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
    if "override_kw" in a:
        # magnitude of the real-time corrections (kWh): clipping of the set-points plus re-dispatch beyond the PCC
        out["override_kwh"] = float(a["override_kw"].sum() * dt)
        out["override_steps"] = int((a["override_kw"] > 1e-6).sum())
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


def holm(pvals) -> np.ndarray:
    # Holm-Bonferroni adjusted p-values (family-wise error rate), NaN entries left as NaN
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q[order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out
