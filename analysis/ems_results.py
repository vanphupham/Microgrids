"""Sections 1.7.2-1.8: quality checks, trajectory metrics, and bootstrap statistics of the simulated days."""
import re

import numpy as np
import pandas as pd

KEY = ["method", "scenario", "kappa", "traj"]
COST_COLS = ["C_DG", "C_grid", "C_BESS", "C_DR", "C_curt", "C_shed"]
EXO_COLS = ["PV_av", "WT_av", "L", "lam_buy", "lam_sell", "a_grid"]


def read_table(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def split_method(m):
    # 'RMPC@G0.50' -> ('RMPC', 0.5); 'DET' -> ('DET', nan)
    mt = re.match(r"^(.*?)(?:@G([0-9.]+))?$", m)
    return mt.group(1), (float(mt.group(2)) if mt.group(2) else np.nan)


def scenario_cfg(cfg, scenario):
    # plant parameters may differ from the EMS model (derated BESS in S7 and S9)
    return {**cfg, **cfg.get("scenario_override", {}).get(scenario, {})}


def qa_checks(df, cfg):
    tol, tol_soc, dt = cfg["tol_kW"], cfg["tol_soc"], cfg["dt_h"]
    out = []

    def rec(name, mask):
        bad = df[mask]
        if len(bad):
            out.append({"check": name, "n_rows": int(len(bad)),
                        "first_row": bad.iloc[0][KEY + ["t"]].to_dict()})

    bal = (df.P_DG + df.PV_av + df.WT_av + df.P_dis + df.P_imp) \
        - (df.L + df.P_ch + df.P_exp + df.P_curt - df.P_DR - df.P_shed)
    rec("power_balance_(1.2)", bal.abs() > tol)
    soc_pred = df.SOC + (cfg["eta_ch"] * df.P_ch / cfg["E_B"]
                         - df.P_dis / (cfg["eta_dis"] * cfg["E_B"])) * dt
    rec("soc_recursion_(1.25)", (soc_pred - df.SOC_next).abs() > tol_soc)
    rec("simultaneous_charge_discharge", np.minimum(df.P_ch, df.P_dis) > tol)
    rec("simultaneous_import_export", np.minimum(df.P_imp, df.P_exp) > tol)
    rec("exchange_while_islanded", (df.a_grid == 0) & ((df.P_imp > tol) | (df.P_exp > tol)))
    nonneg = ["P_DG", "P_ch", "P_dis", "P_imp", "P_exp", "P_curt", "P_shed"]
    rec("negative_power_variable", (df[nonneg] < -tol).any(axis=1))
    rec("curtailment_exceeds_RES", df.P_curt > df.PV_av + df.WT_av + tol)
    rec("shedding_exceeds_load", df.P_shed > df.L + tol)
    return pd.DataFrame(out)


def qa_pairing(df, cfg):
    # same trajectories and the same exogenous data for every method (paired comparison)
    out = []
    for (s, k), d in df.groupby(["scenario", "kappa"]):
        sets = {m: frozenset(x.traj.unique()) for m, x in d.groupby("method")}
        if len(set(sets.values())) > 1:
            out.append({"check": "trajectory_sets_differ", "scenario": s, "kappa": k,
                        "n_by_method": {m: len(v) for m, v in sets.items()}})
        g = d.groupby(["traj", "t"])[EXO_COLS]
        spread = (g.max() - g.min()).max()
        for c, v in spread.items():
            if v > cfg["tol_kW"]:
                out.append({"check": f"exogenous_{c}_differs_across_methods",
                            "scenario": s, "kappa": k, "max_spread": float(v)})
    return pd.DataFrame(out)


def hard_violations(df, cfg):
    # hard limit violations behind r_viol (Section 1.7.2); load shedding is a permitted recourse, not a violation
    tol, tol_soc = cfg["tol_kW"], cfg["tol_soc"]
    v = pd.DataFrame(index=df.index)
    v["soc"] = (df.SOC_next < cfg["SOC_min"] - tol_soc) | (df.SOC_next > cfg["SOC_max"] + tol_soc)
    v["bess_power"] = (df.P_ch > cfg["P_ch_max"] + tol) | (df.P_dis > cfg["P_dis_max"] + tol)
    v["dg_limits"] = (df.P_DG > cfg["P_DG_max"] * df.u_DG + tol) | (df.P_DG < cfg["P_DG_min"] * df.u_DG - tol)
    v["grid_limits"] = (df.P_imp > cfg["P_G_max"] * df.a_grid + tol) | (df.P_exp > cfg["P_G_max"] * df.a_grid + tol)
    dP = df.groupby(KEY, sort=False).P_DG.diff()
    both_on = (df.u_DG == 1) & (df.groupby(KEY, sort=False).u_DG.shift() == 1)
    v["dg_ramp"] = both_on & ((dP > cfg["r_up"] + tol) | (dP < -cfg["r_dn"] - tol))
    return v


def traj_metrics(df, cfg):
    # one row per trajectory: C_op, ENS and shedding flag, violation flag, E_curt, E_through (Section 1.7.2)
    dt = cfg["dt_h"]
    parts = []
    for s, d in df.groupby("scenario", sort=False):
        c = scenario_cfg(cfg, s)
        d = d.copy()
        d["viol_row"] = hard_violations(d, c).any(axis=1)
        g = d.groupby(KEY, sort=False)
        m = pd.DataFrame({
            "C_op": g[COST_COLS].sum().sum(axis=1),
            "ENS_kWh": g.P_shed.sum() * dt,
            "load_kWh": g.L.sum() * dt,
            "shed_event": g.P_shed.max() > cfg["tol_shed_kW"],
            "hard_viol": g.viol_row.any(),
            "E_curt_kWh": g.P_curt.sum() * dt,
            "E_through_kWh": (g.P_ch.sum() + g.P_dis.sum()) * dt,
            "SOC_min_obs": g.SOC_next.min(),
            "SOC_term_dev": g.SOC_next.last() - cfg["SOC_target"],
            "C_DG": g.C_DG.sum(), "C_grid": g.C_grid.sum(), "C_BESS": g.C_BESS.sum(),
            "RES_kWh": (g.PV_av.sum() + g.WT_av.sum()) * dt,
        })
        if {"R_req", "R_avail"} <= set(d.columns):
            d["short"] = (d.R_req - d.R_avail) > cfg["tol_kW"]
            m["reserve_short_event"] = d.groupby(KEY, sort=False).short.any()
        parts.append(m.reset_index())
    return pd.concat(parts, ignore_index=True)


def cvar(x, alpha=0.95):
    # empirical CVaR in the Rockafellar-Uryasev form (1.48), exact for a finite sample
    x = np.sort(np.asarray(x, float))
    vals = x + np.maximum(x[None, :] - x[:, None], 0.0).mean(axis=1) / (1 - alpha)
    return float(vals.min())


def aggregate(tm, alpha=0.95):
    # Tables 1.10-1.11: aggregation per (method, scenario, kappa)
    rows = []
    for (m, s, k), d in tm.groupby(["method", "scenario", "kappa"], sort=False):
        rows.append({
            "method": m, "scenario": s, "kappa": k, "N": len(d),
            "C_mean": d.C_op.mean(), "C_median": d.C_op.median(),
            "C_P95": d.C_op.quantile(0.95), f"C_CVaR{int(round(alpha * 100))}": cvar(d.C_op, alpha),
            "EENS_kWh": d.ENS_kWh.mean(),
            "LPSP": d.ENS_kWh.sum() / d.load_kWh.sum(),
            "r_shed": d.shed_event.mean(), "r_viol": d.hard_viol.mean(),
            "E_curt_mean_kWh": d.E_curt_kWh.mean(), "E_through_mean_kWh": d.E_through_kWh.mean(),
            "RES_util": 1 - d.E_curt_kWh.sum() / d.RES_kWh.sum(),
            "SOC_min_worst": d.SOC_min_obs.min(), "SOC_term_dev_mean": d.SOC_term_dev.mean(),
            "C_fuel_mean": d.C_DG.mean(), "C_grid_mean": d.C_grid.mean(), "C_degr_mean": d.C_BESS.mean(),
        })
        if "reserve_short_event" in d:
            rows[-1]["r_reserve_short"] = d.reserve_short_event.mean()
    return pd.DataFrame(rows)


def solve_time_stats(sl, T_update_s, margin=0.5, ok_status=("optimal",)):
    # Table 1.23: solve-time statistics and the 450-s online deadline; the stored column keeps its old name "meets_(1.53)"
    rows = []
    for (m, s), d in sl.groupby(["method", "scenario"], sort=False):
        rows.append({
            "method": m, "scenario": s, "n_solves": len(d),
            "t_median_s": d.solve_time_s.median(), "t_p95_s": d.solve_time_s.quantile(0.95),
            "t_max_s": d.solve_time_s.max(), "mip_gap_max": d.mip_gap.max(),
            "n_failures": int((~d.status.isin(ok_status)).sum()),
            "fallback_rate": d.fallback_used.mean(),
            "meets_(1.53)": bool(d.solve_time_s.max() < margin * T_update_s),
        })
    return pd.DataFrame(rows)


def paired_diff(tm, scenario, kappa, method, baseline, col="C_op", B=2000, seed=0):
    # Table 1.12: method - baseline on identical trajectories, percentile bootstrap CI
    sub = tm[(tm.scenario == scenario) & (tm.kappa == kappa)]
    p = sub.pivot(index="traj", columns="method", values=col)
    d = (p[method] - p[baseline]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"method": method, "baseline": baseline, "scenario": scenario, "kappa": kappa, "n_pairs": len(d),
            "mean_diff": d.mean(), "ci95_lo": lo, "ci95_hi": hi,
            "rel_diff_pct": 100 * d.mean() / p[baseline].mean()}


def mean_ci_by(tm, by, col, B=1000, seed=0):
    # bootstrap mean and 95 % CI per group (Figs. 1.10, 1.12, 1.13)
    rng = np.random.default_rng(seed)
    rows = []
    for key, d in tm.groupby(by, sort=False):
        x = d[col].to_numpy(float)
        bm = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "mean": x.mean(),
                     "lo": np.percentile(bm, 2.5), "hi": np.percentile(bm, 97.5), "N": len(x)})
    return pd.DataFrame(rows)


def coverage_tables(res, Delta, Gamma=None):
    # Table 1.9: marginal coverage per (q, h) of the residuals by the 95 % bounds (Section 1.7.1), joint daily coverage of
    # the box and, with Gamma, of a budgeted set applied interval by interval
    r = res.merge(Delta, on=["q", "h"])
    r["z"] = r.e.abs() / r.Delta
    r["in_box"] = r.z <= 1
    marginal = r.groupby(["q", "h"]).in_box.mean().rename("marginal_coverage").reset_index()
    out = {"marginal": marginal,
           "joint_box": float(r.groupby("issue_time").in_box.all().mean())}
    if Gamma is not None:
        s = r.groupby(["issue_time", "h"]).agg(sumz=("z", "sum"), maxz=("z", "max")).reset_index()
        s["in_budget"] = (s.maxz <= 1) & (s.sumz <= Gamma)
        out["interval_budget"] = float(s.in_budget.mean())
        out["joint_budget"] = float(s.groupby("issue_time").in_budget.all().mean())
    return out


def check_oracle_bound(tm, oracle="ORACLE", rel_tol=1e-6):
    # plausibility check: PF should not cost more than any method on a trajectory (a failure is inspected, not patched)
    p = tm.pivot_table(index=["scenario", "kappa", "traj"], columns="method", values="C_op")
    if oracle not in p.columns:
        return pd.DataFrame()
    bad = []
    for m in p.columns.drop(oracle):
        n = int(((p[oracle] - p[m]) > rel_tol * p[m].abs() + 1e-9).sum())
        if n:
            bad.append({"method": m, "n_trajectories_where_oracle_is_worse": n})
    return pd.DataFrame(bad)


def fmt_ci(mean, lo, hi, nd=2):
    return f"{mean:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def to_booktabs(df, caption, label, colfmt=None, nd=3):
    cols = list(df.columns)
    colfmt = colfmt or "l" + "r" * (len(cols) - 1)
    esc = lambda x: str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    cell = lambda v: f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else esc(v)
    lines = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(cell(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def make_manifest(cfg_path, out_path, extra=None):
    import hashlib, json, platform, subprocess, sys, datetime
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = None
    man = {"config_sha256": hashlib.sha256(open(cfg_path, "rb").read()).hexdigest(), "git_commit": commit,
           "python": sys.version.split()[0], "platform": platform.platform(),
           "pandas": pd.__version__, "numpy": np.__version__,
           "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(), **(extra or {})}
    with open(out_path, "w") as f:
        json.dump(man, f, indent=2)
    return man
