"""Section 1.8: metrics, tables, figures, and quality checks of the main campaign from the run logs (results/guide/raw)."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import analysis.ems_results as R
from src.s1_7_1_config import RESULTS_DIR

ROOT = RESULTS_DIR / "guide"


def set_root(p: Path) -> None:
    global ROOT
    ROOT = Path(p)


def frozen() -> dict:
    with open(ROOT / "config" / "config_frozen.yaml") as fh:
        return yaml.safe_load(fh)


def cfg_dict() -> dict:
    f = frozen()
    keys = ("dt_h", "E_B", "eta_ch", "eta_dis", "SOC_min", "SOC_max", "SOC_target", "P_ch_max", "P_dis_max", "P_G_max",
            "P_DG_min", "P_DG_max", "r_up", "r_dn", "tol_kW", "tol_soc", "tol_shed_kW", "margin", "alpha_cvar", "n_bootstrap")
    c = {k: f[k] for k in keys}
    c["scenario_override"] = f["scenario_override"]
    c["v_E"] = f["v_E"]
    return c


RERUN = {"val_": "rerun_val", "test_k1_": "rerun_test", "stress_": "rerun_stress", "kappa_": "rerun_kappa", "timing": "rerun_timing",
         "rev_cal_": "rerun_rev_cal", "rev_real": "rerun_rev_real", "rev_sens_": "rerun_rev_sens"}


def load(prefix: str, table: str = "dispatch_long", base_only: bool = False) -> pd.DataFrame:
    # completed shards of one stage; re-simulated runs (rerun_<stage>) supersede the earlier rows run by run,
    # the solver log keeps the original plan solves (re-runs re-solve identical plans)
    ext = ".csv.gz" if table in ("dispatch_long", "solver_log") else ".csv"
    files = sorted(glob.glob(str(ROOT / "raw" / table / f"{prefix}*{ext}")))
    done = ROOT / "raw" / "_done"
    files = [f for f in files if (done / (Path(f).name.split(".csv")[0] + ".json")).exists()]
    if not files:
        raise FileNotFoundError(f"no {table} shards for '{prefix}'")
    df = pd.concat([R.read_table(f) for f in files], ignore_index=True)
    rr = RERUN.get(prefix)
    f = ROOT / "raw" / table / f"{rr}{ext}" if rr else None
    if base_only or table == "solver_log" or f is None or not f.exists() or not (done / f"{rr}.json").exists():
        return df
    new = R.read_table(f)
    k = R.KEY
    hit = df[k].merge(new[k].drop_duplicates(), on=k, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    return pd.concat([df[~hit], new], ignore_index=True)


def traj_metrics_ext(df: pd.DataFrame, run_metrics: pd.DataFrame | None = None) -> pd.DataFrame:
    # trajectory metrics (1.66)-(1.70) plus C_spill (dump load, part of C_op), C_op_adj (1.67), and the override flag
    cfg = cfg_dict()
    tm = R.traj_metrics(df, cfg)
    g = df.groupby(R.KEY, sort=False)
    ext = pd.DataFrame({
        "C_spill": g.C_spill.sum(), "C_curt_sum": g.C_curt.sum(), "C_DR": g.C_DR.sum(), "C_shed": g.C_shed.sum(),
        "override": g.rtc_override.max() > 0, "shed_emergency": g.shed_emergency.max() > 0,
        "SOC_final": g.SOC_next.last(), "SOC_max_obs": g.SOC_next.max(),
        "R_avail_mean": g.R_avail.mean(), "R_avail_min": g.R_avail.min(),
        "P_dis_peak": g.P_dis.max(), "P_ch_peak": g.P_ch.max(), "P_imp_peak": g.P_imp.max(),
        "spill_kWh": g.P_spill.sum() * cfg["dt_h"],
    }).reset_index()
    tm = tm.merge(ext, on=R.KEY, how="left")
    tm["C_op"] = tm["C_op"] + tm["C_spill"]
    if run_metrics is None:
        E = pd.Series(cfg["E_B"], index=tm.index)
    else:
        rm = run_metrics[R.KEY + ["plant_E"]].drop_duplicates(R.KEY)
        E = tm[R.KEY].merge(rm, on=R.KEY, how="left")["plant_E"].fillna(cfg["E_B"])
    tm["C_term"] = cfg["v_E"] * E.to_numpy() * (cfg["SOC_target"] - tm["SOC_final"].to_numpy())
    tm["C_op_adj"] = tm["C_op"] + tm["C_term"]
    return tm


import json

import analysis.ems_plots as PL
import matplotlib.pyplot as plt

PL.STYLE["RO-2S"] = ("#882255", "<")
PL.STYLE["CC"] = ("#999933", "h")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
ORDER = ["ORACLE", "DET", "DMPC", "SO", "CVaR", "CC", "DRO", "RO-B", "RO-2S", "RMPC"]
STAGES = {"VAL": "val_", "TEST": "test_k1_", "STRESS": "stress_", "KAPPA": "kappa_", "TIMING": "timing"}


def D(sub: str) -> Path:
    p = ROOT / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def available(prefix: str) -> bool:
    files = glob.glob(str(ROOT / "raw" / "dispatch_long" / f"{prefix}*.csv.gz"))
    return any((ROOT / "raw" / "_done" / (Path(f).name.split(".csv")[0] + ".json")).exists() for f in files)


def gstar() -> dict:
    return json.load(open(ROOT / "config" / "gamma_star.json"))["gamma_star"]


def main_labels() -> list[str]:
    gs = gstar()
    out = ["ORACLE", "DET", "DMPC", "SO", "CVaR", "CC", "DRO", f"RO-B@G{gs['RO-B']:.2f}", f"RO-2S@G{gs['RO-2S']:.2f}"]
    out.append("DMPC" if gs["RMPC"] == 0 else f"RMPC@G{gs['RMPC']:.2f}")
    if gs["RMPC"] != SECONDARY_GAMMA:
        out.append(secondary_label())
    return list(dict.fromkeys(out))


SECONDARY_GAMMA = 0.5


def secondary_label() -> str:
    # RMPC at the predeclared budget 0.5, run as a secondary variant because the validation rule selected gamma* = 0
    return f"RMPC@G{SECONDARY_GAMMA:.2f}"


def sort_methods(ms) -> list[str]:
    def key(m):
        b, g = R.split_method(m)
        return (ORDER.index(b) if b in ORDER else 99, 0 if np.isnan(g) else g)
    return sorted(set(ms), key=key)


def cvar_fast(xs: np.ndarray, alpha: float) -> np.ndarray:
    # empirical CVaR (1.48) of every sorted row
    xs = np.atleast_2d(xs)
    n = xs.shape[1]
    k = int(np.ceil(n * alpha)) - 1
    vals = []
    for j in (max(k, 0), min(k + 1, n - 1)):
        eta = xs[:, j:j + 1]
        vals.append(eta[:, 0] + np.maximum(xs - eta, 0).sum(axis=1) / (n * (1 - alpha)))
    return np.minimum(*vals)


def boot_stat(x, stat, B=2000, seed=0, alpha=0.95):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    xs = np.sort(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    if stat == "cvar":
        v = cvar_fast(xs, alpha)
    elif stat == "p95":
        v = np.quantile(xs, alpha, axis=1)
    else:
        v = xs.mean(axis=1)
    return np.percentile(v, [2.5, 97.5])


def paired_stat_diff(tm, scenario, kappa, method, baseline, col="C_op_adj", stat="cvar", B=2000, seed=0, alpha=0.95):
    sub = tm[(tm.scenario == scenario) & (tm.kappa == kappa)]
    p = sub.pivot(index="traj", columns="method", values=col)[[method, baseline]].dropna()
    a, b = p[method].to_numpy(), p[baseline].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (B, len(a)))
    f = (lambda z: cvar_fast(np.sort(z, axis=1), alpha)) if stat == "cvar" else (lambda z: np.quantile(z, alpha, axis=1))
    pt = (R.cvar(a, alpha) - R.cvar(b, alpha)) if stat == "cvar" else (np.quantile(a, alpha) - np.quantile(b, alpha))
    lo, hi = np.percentile(f(a[idx]) - f(b[idx]), [2.5, 97.5])
    return {"method": method, "baseline": baseline, "scenario": scenario, "kappa": kappa, "metric": f"{stat}_{col}",
            "n_pairs": len(a), "mean_diff": pt, "ci95_lo": lo, "ci95_hi": hi,
            "rel_diff_pct": 100 * pt / (R.cvar(b, alpha) if stat == "cvar" else np.quantile(b, alpha))}


def export_data() -> dict:
    # without the source dataset, the published exports in <root>/data are read instead of being rebuilt
    from src.runner import bundle
    out = D("data")
    try:
        b = bundle()
    except FileNotFoundError:
        if not (out / "residuals_test.csv.gz").exists():
            raise
        print(f"source dataset not available: reading the published exports in {out}", flush=True)
        return {"fa": None, "test": pd.read_csv(out / "residuals_test.csv.gz")}
    qmap = {"PV": "pv", "WT": "wind", "L": "load", "lam": "price"}
    rows = []
    days = np.arange(8, b.n_days)
    for d in days:
        k0 = 96 * int(d)
        f = {q: b.F[v][24 * int(d), 0:96].astype(float) for q, v in qmap.items()}
        y = {q: b.y[v][k0:k0 + 96].astype(float) for q, v in qmap.items()}
        f["NL"], y["NL"] = f["L"] - f["PV"] - f["WT"], y["L"] - y["PV"] - y["WT"]
        for q in ("PV", "WT", "L", "lam", "NL"):
            v = {"NL": "net"}.get(q, qmap.get(q))
            dp, dm = b.um.bounds(k0, 96, v)
            rows.append(pd.DataFrame({"issue_time": str(b.ts.index[k0]), "day": int(d), "split": b.split_day[d], "q": q,
                                      "h": np.arange(1, 97), "forecast": f[q], "actual": y[q], "e": y[q] - f[q],
                                      "Delta": dp, "Delta_minus": dm}))
    fa = pd.concat(rows, ignore_index=True)
    fa["valid_day"] = fa.day.map(lambda d: bool(b.valid_day[d]))
    fa.drop(columns=["Delta", "Delta_minus"]).to_csv(out / "forecast_archive.csv.gz", index=False, float_format="%.6g")
    test = fa[(fa.split == "test") & fa.valid_day]
    test[["issue_time", "day", "q", "h", "forecast", "actual", "e", "Delta"]].to_csv(out / "residuals_test.csv.gz", index=False,
                                                                                     float_format="%.6g")
    test[["issue_time", "q", "h", "Delta", "Delta_minus"]].to_csv(out / "Delta_test.csv.gz", index=False, float_format="%.6g")
    tdays = sorted(set(load("test_k1_", "run_metrics").case_day.dropna().astype(int))) if available("test_k1_") else []
    ds = []
    for d in tdays:
        s = b.scenario_set(int(d), int(b.cfg.uncertainty.scenarios.n_design), 1)
        xi = s["xi"]
        ds.append(pd.DataFrame({"day": d, "scenario_id": np.arange(len(s["prob"])), "probability": s["prob"],
                                "xi_energy_kWh": xi.sum(axis=1) * 0.25, "xi_max_kW": xi.max(axis=1), "xi_min_kW": xi.min(axis=1),
                                "reduction": "k-means medoids, n_raw=2000 Gaussian-copula samples -> 30 (seed 1)",
                                "tail_retained": "none explicitly (medoids; cluster share as probability)"}))
    if ds:
        pd.concat(ds).to_csv(out / "design_scenarios.csv", index=False, float_format="%.6g")
    assert np.allclose(test.Delta, test.Delta_minus), "asymmetric bounds: coverage code assumes symmetric Delta"
    return {"fa": fa, "test": test}


def coverage(test: pd.DataFrame) -> dict:
    # Table 1.10: marginal and joint coverage of the calibrated bounds on the test residuals
    z = np.where(test.Delta > 0, test.e / test.Delta.where(test.Delta > 0, 1.0), np.where(test.e.abs() <= 1e-9, 0.0, np.inf))
    res = test.assign(e=z)[["issue_time", "q", "h", "e"]]
    unit = res[["q", "h"]].drop_duplicates().assign(Delta=1.0)
    rows, marg = [], []
    for q in ("PV", "WT", "L", "lam", "NL"):
        cv = R.coverage_tables(res[res.q == q], unit)
        m = cv["marginal"]
        marg.append(m)
        rows.append({"q": q, "marginal_mean": m.marginal_coverage.mean(), "marginal_min_h": m.marginal_coverage.min(),
                     "marginal_max_h": m.marginal_coverage.max(), "joint_box_day": cv["joint_box"]})
    three = res[res.q.isin(["PV", "WT", "L"])]
    bud = []
    for G in (1.0, 2.0, 3.0):
        cv = R.coverage_tables(three, unit, Gamma=G)
        bud.append({"set": "guide form: PV/WT/L per interval, sum_q z <= Gamma", "Gamma": G,
                    "interval_coverage": cv["interval_budget"], "joint_day_coverage": cv["joint_budget"]})
    rows.append({"q": "PV+WT+L (joint)", "marginal_mean": np.nan, "marginal_min_h": np.nan, "marginal_max_h": np.nan,
                 "joint_box_day": R.coverage_tables(three, unit)["joint_box"]})
    nl = res[res.q == "NL"].assign(z=lambda d: d.e.abs())
    g = nl.groupby("issue_time").agg(maxz=("z", "max"), sumz=("z", "sum"), T=("z", "size"))
    for gam in [0.25, 0.5, 0.75, 1.0]:
        ok = (g.maxz <= 1) & (g.sumz <= gam * g["T"])
        bud.append({"set": "EMS set: net load, |z_t|<=1, sum_t z_t <= gamma*T (T=96)", "Gamma": gam,
                    "interval_coverage": float((nl.z <= 1).mean()), "joint_day_coverage": float(ok.mean())})
    out = D("metrics")
    pd.concat(marg).to_csv(out / "coverage_marginal.csv", index=False)
    cov = pd.DataFrame(rows)
    budt = pd.DataFrame(bud)
    cov.to_csv(out / "coverage.csv", index=False)
    budt.to_csv(out / "coverage_budget.csv", index=False)
    return {"cov": cov, "budget": budt, "n_issue": int(res.issue_time.nunique())}


def qa_stage(name: str, df: pd.DataFrame, rm: pd.DataFrame, cfg: dict) -> tuple[list, list]:
    qa, pair = [], []
    for s, d in df.groupby("scenario"):
        c = R.scenario_cfg(cfg, s)
        r = rm[rm.scenario == s]
        if "plant_E" in r and len(r):
            assert np.allclose(r.plant_E.dropna(), c["E_B"]), (s, "plant E differs from config")
        q = R.qa_checks(d, c)
        bal = (d.P_DG + d.PV_av + d.WT_av + d.P_dis + d.P_imp) - (d.L + d.P_ch + d.P_exp + d.P_curt - d.P_DR - d.P_shed)
        qa.append({"stage": name, "scenario": s, "rows": len(d), "n_failed_checks": len(q),
                   "failed": "; ".join(f"{x.check}: {x.n_rows}" for x in q.itertuples()) if len(q) else "",
                   "max_balance_residual_kW": float(bal.abs().max()),
                   "ext_balance_with_spill_fail": int(((bal - d.P_spill).abs() > c["tol_kW"]).sum()),
                   "ext_shed_le_L_minus_PDR_fail": int((d.P_shed > d.L - d.P_DR + c["tol_kW"]).sum()),
                   "rows_with_spill": int((d.P_spill > c["tol_kW"]).sum()), "P_spill_max_kW": float(d.P_spill.max())})
    p = R.qa_pairing(df, cfg)
    pair.append({"stage": name, "n_issues": len(p), "issues": p.to_dict("records") if len(p) else ""})
    return qa, pair


def plausibility(name: str, tm: pd.DataFrame, cp: pd.DataFrame, rm: pd.DataFrame, sl: pd.DataFrame, reg: pd.DataFrame) -> list:
    out = []
    if "ORACLE" in set(tm.method):
        for col, tol in (("C_op", 1e-6), ("C_op_adj", 1e-6), ("C_op_adj", 1e-3)):
            ob = R.check_oracle_bound(tm.assign(C_op=tm[col]), rel_tol=tol)
            out.append({"stage": name, "check": f"oracle <= every method on each trajectory ({col}, rel_tol {tol:g})",
                        "result": "pass" if ob.empty else "; ".join(f"{r.method}: {r.n_trajectories_where_oracle_is_worse}"
                                                                     for r in ob.itertuples())})
        band = frozen()["SOC_target_band"]
        k = ["scenario", "kappa", "traj"]
        o = tm[tm.method == "ORACLE"].set_index(k)
        n_exc = n_below = 0
        excess = []
        for m, d in tm[tm.method != "ORACLE"].groupby("method"):
            d = d.set_index(k).reindex(o.index)
            gap = o.C_op_adj - d.C_op_adj
            bad = gap > 1e-3 * d.C_op_adj.abs()
            n_exc += int(bad.sum())
            n_below += int((bad & (d.SOC_final < cfg_dict()["SOC_target"] - band - 1e-6)).sum())
            excess += list(gap[bad])
        if n_exc:
            out.append({"stage": name, "check": "diagnosis of the oracle exceptions (C_op_adj, rel_tol 1e-3)",
                        "result": f"{n_below} of {n_exc} method-trajectory pairs end the day below the terminal band "
                                  f"({cfg_dict()['SOC_target'] - band:.2f}) that binds the oracle; excess mean {np.mean(excess):.2f}, "
                                  f"max {np.max(excess):.2f} USD"})
    if "DET" in set(cp.method):
        pv = cp.pivot_table(index=["scenario", "kappa", "traj"], columns="method", values="C_plan_adj")
        bad = []
        for m in pv.columns:
            if m in ("DET", "ORACLE") or m.startswith(("RMPC", "DMPC")):
                continue
            n = int((pv["DET"] > pv[m] + 1e-3 * pv[m].abs() + 1e-6).sum())
            if n:
                bad.append(f"{m}: {n}")
        out.append({"stage": name, "check": "DET planned cost (C_plan_adj) <= other day-ahead plans (rel_tol 1e-3)",
                    "result": "pass" if not bad else "; ".join(bad)})
        fbk = cp.pivot_table(index=["scenario", "kappa", "traj"], columns="method", values="fallback_plan", aggfunc="max")
        for fam in ("RO-B", "RO-2S", "RMPC"):
            cols = sorted([c for c in pv.columns if c.startswith(fam + "@")], key=lambda c: R.split_method(c)[1])
            if fam == "RMPC" and "DMPC" in pv.columns:
                cols = ["DMPC"] + cols
            if len(cols) > 1:
                ok = ~fbk[cols].fillna(False).astype(bool).any(axis=1).reindex(pv.index).fillna(False)
                v = pv.loc[ok, cols].to_numpy()
                rel = np.diff(v, axis=1) / np.abs(v[:, 1:])
                dec = rel < -1e-3
                res = "pass" if not dec.any() else (f"{int(dec.any(axis=1).sum())} of {len(v)} trajectories with a decrease "
                                                     f"(largest {100 * -rel.min():.2f} %)")
                out.append({"stage": name, "check": f"{fam} planned cost non-decreasing in Gamma (per trajectory, rel_tol 1e-3, "
                                                     f"DET-fallback plans excluded: {int((~ok).sum())})", "result": res})
    n = tm.groupby("method").size()
    out.append({"stage": name, "check": "equal number of trajectories for every method",
                "result": "pass" if n.nunique() == 1 else str(n.to_dict())})
    nan = int(tm[["C_op", "SOC_min_obs", "SOC_term_dev"]].isna().sum().sum())
    out.append({"stage": name, "check": "no NaN in cost/SOC metrics", "result": "pass" if nan == 0 else f"{nan} NaN"})
    errs = int((rm.get("error", pd.Series("", index=rm.index)).fillna("") != "").sum())
    st = sl.status.value_counts().to_dict() if len(sl) else {}
    fb = rm[rm.get("fallback_plan", pd.Series(False, index=rm.index)).fillna(False).astype(bool)]
    isl = fb.case_island.notna() & (fb.case_island.astype(str) != "None") if "case_island" in fb else pd.Series(False, index=fb.index)
    out.append({"stage": name, "check": "solver failures counted, runs never dropped",
                "result": f"run errors {errs}; solver statuses {st}; day-ahead DET fallbacks {len(fb)} "
                          f"({fb.groupby('method').size().to_dict() if len(fb) else {}}; on announced-islanding days: {int(isl.sum())})"})
    if len(reg):
        nreg = int(reg[reg.run_id.str.startswith(STAGES.get(name, name.lower()))].n_runs.sum())
        out.append({"stage": name, "check": "runs in raw logs = runs in registry", "result": "pass" if nreg == len(tm) else f"{len(tm)} vs {nreg}"})
    m = tm.merge(rm[R.KEY + ["cost_raw", "ens_kwh", "viol_policy"]], on=R.KEY, how="left")
    dc, de = float((m.C_op - m.cost_raw).abs().max()), float((m.ENS_kWh - m.ens_kwh).abs().max())
    dv = int((m.override != m.viol_policy.astype(bool)).sum())
    out.append({"stage": name, "check": "metrics recomputed from dispatch_long = engine per-day metrics (cost, ENS, override flag)",
                "result": f"max |dC| {dc:.2e} USD, max |dENS| {de:.2e} kWh, override mismatches {dv}"})
    out.append({"stage": name, "check": "hard violations recomputed from dispatch_long (simulator logs no hard-violation flag)",
                "result": f"r_viol = {tm.hard_viol.mean():.4f} over {len(tm)} trajectories"})
    return out


def aggregate_ext(tm: pd.DataFrame, cp: pd.DataFrame, B: int, seed: int, alpha: float) -> pd.DataFrame:
    ag = R.aggregate(tm, alpha)
    rows = []
    for (m, s, k), d in tm.groupby(["method", "scenario", "kappa"], sort=False):
        lo, hi = boot_stat(d.C_op, "mean", B, seed)
        alo, ahi = boot_stat(d.C_op_adj, "mean", B, seed)
        clo, chi = boot_stat(d.C_op_adj, "cvar", B, seed, alpha)
        c = cp[(cp.method == m) & (cp.scenario == s) & (cp.kappa == k)]
        rows.append({"method": m, "scenario": s, "kappa": k, "C_lo": lo, "C_hi": hi, "Cadj_mean": d.C_op_adj.mean(),
                     "Cadj_lo": alo, "Cadj_hi": ahi, "Cadj_P95": d.C_op_adj.quantile(alpha), "Cadj_CVaR95": R.cvar(d.C_op_adj, alpha),
                     "Cadj_CVaR_lo": clo, "Cadj_CVaR_hi": chi, "C_worst": d.C_op.max(), "r_override": d.override.mean(),
                     "r_shed_emergency": d.shed_emergency.mean(), "C_plan_mean": c.C_plan.mean(), "C_plan_adj_mean": c.C_plan_adj.mean(),
                     "R_avail_mean": d.R_avail_mean.mean(), "P_dis_peak_mean": d.P_dis_peak.mean(), "spill_kWh": d.spill_kWh.sum()})
    return ag.merge(pd.DataFrame(rows), on=["method", "scenario", "kappa"])


def fmt_pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def tex(df: pd.DataFrame, name: str, caption: str, label: str, nd: int = 2) -> None:
    D("tables")
    df.to_csv(ROOT / "tables" / f"{name}.csv", index=False)
    with open(ROOT / "tables" / f"{name}.tex", "w") as fh:
        fh.write(R.to_booktabs(df, caption, label, nd=nd) + "\n")


def _save_both(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if str(path).endswith(".pdf"):
        fig.savefig(str(path)[:-4] + ".png", dpi=600, bbox_inches="tight")
    plt.close(fig)


PL._save = _save_both


LINESTYLE = {"ORACLE": "-", "DET": "-", "DMPC": (0, (5, 2)), "SO": (0, (1, 1)), "CVaR": (0, (5, 1, 1, 1)),
             "CC": (0, (3, 1, 1, 1, 1, 1)), "DRO": (0, (2, 2)), "RO-B": (0, (6, 2, 2, 2)), "RO-2S": (0, (4, 1)),
             "RMPC": "-"}
LINEWIDTH = {"ORACLE": 1.4, "RMPC": 1.4}
RATE_LABEL = {"r_shed": "$r_{\\mathrm{shed}}$ (%)", "r_override": "$r_{\\mathrm{override}}$ (%)"}
CHAPTER_NAME = {"ORACLE": "PF", "DMPC": "MPC", "RO-B": "RO", "RO-2S": "ARO", "CC": "CCO"}
COST_LABEL = "$C^{\\mathrm{op,adj}}$ (USD/day)"


def disp(m: str) -> str:
    # chapter label of a method code: 'RO-2S@G0.50' -> 'ARO$_{0.50}$', 'ORACLE' -> 'PF'
    b, g = R.split_method(m)
    name = CHAPTER_NAME.get(b, b)
    return name if np.isnan(g) else f"{name}$_{{{g:.2f}}}$"


def _band_handle():
    from matplotlib.patches import Patch
    return Patch(color="#999999", alpha=0.3, lw=0)


def _ls(m: str):
    b = R.split_method(m)[0]
    return LINESTYLE.get(b, "-"), LINEWIDTH.get(b, 1.0)


def _lines(ax, tab, xcol, ycol="mean", band=True, methods=None, scale=1.0):
    for m in methods or sort_methods(tab.method):
        d = tab[tab.method == m].sort_values(xcol)
        if d.empty:
            continue
        c, mk = PL._style(m)
        ls, lw = _ls(m)
        ax.plot(d[xcol], scale * d[ycol], color=c, marker=mk, ms=3.5, lw=lw, ls=ls, label=disp(m))
        if band and "lo" in d:
            ax.fill_between(d[xcol], scale * d["lo"], scale * d["hi"], color=c, alpha=0.15, lw=0)


def _legend_above(fig, h, lab, ncol=6):
    fig.legend(h, lab, ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.6)


def fig_e2(tab, path, kappas):
    # Fig. 1.12
    fig, ax = plt.subplots(figsize=(PL.TEXT_W_IN, 2.6))
    _lines(ax, tab, "kappa")
    ax.set_xticks(kappas)
    ax.set_xticklabels([f"{k:g}" for k in kappas])
    ax.set_xlabel("$\\kappa$")
    ax.set_ylabel(COST_LABEL)
    h, lab = ax.get_legend_handles_labels()
    _legend_above(fig, h + [_band_handle()], lab + [PL.CI_LABEL])
    PL._save(fig, path)


def fig_e3(tabs: dict, path, kappas):
    # Fig. 1.13
    fig, axes = plt.subplots(1, len(tabs), figsize=(PL.TEXT_W_IN, 2.5))
    for i, (ax, (lab, t)) in enumerate(zip(axes, tabs.items())):
        pct = lab in RATE_LABEL
        _lines(ax, t, "kappa", scale=100.0 if pct else 1.0)
        ax.set_xticks(kappas)
        ax.set_xticklabels([f"{k:g}" for k in kappas])
        ax.set_xlabel("$\\kappa$")
        ax.set_ylabel(RATE_LABEL.get(lab, lab))
        PL.panel(ax, i)
    h, lab = axes[0].get_legend_handles_labels()
    _legend_above(fig, h + [_band_handle()], lab + [PL.CI_LABEL])
    PL._save(fig, path)


def fig_e4(tabs: dict, det: dict, path, gammas, gstar_: dict, secondary: dict | None = None):
    # Fig. 1.10
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, len(tabs), figsize=(PL.TEXT_W_IN, 2.5))
    for i, (ax, (lab, t)) in enumerate(zip(axes, tabs.items())):
        tt = t.copy()
        tt["method"] = tt.family
        sc = 100.0 if lab in RATE_LABEL else 1.0
        _lines(ax, tt, "Gamma", methods=[f for f in ("RO-B", "RO-2S", "RMPC") if f in set(tt.family)], scale=sc)
        ax.axhline(sc * det[lab], color=PL.STYLE["DET"][0], ls="--", lw=0.8)
        for f, g in gstar_.items():
            y = t[(t.family == f) & (np.isclose(t.Gamma, g))]["mean"]
            if len(y):
                ax.plot([g], [sc * float(y.iloc[0])], marker="o", ms=7, mfc="none", mec=PL.STYLE[f][0], mew=1.0, lw=0,
                        zorder=5)
        for f, g in (secondary or {}).items():
            y = t[(t.family == f) & (np.isclose(t.Gamma, g))]["mean"]
            if len(y):
                ax.plot([g], [sc * float(y.iloc[0])], marker="s", ms=7, mfc="none", mec=PL.STYLE[f][0], mew=1.0, lw=0,
                        zorder=5)
        ax.set_xticks(gammas)
        ax.set_xlabel("$\\gamma=\\Gamma/T$")
        ax.set_ylabel(RATE_LABEL.get(lab, COST_LABEL if "adj" in lab else lab))
        PL.panel(ax, i)
    h, lab = axes[0].get_legend_handles_labels()
    lab = [{"RMPC": "RMPC ($\\gamma=0$: MPC)"}.get(x, x) for x in lab]
    h += [Line2D([], [], color=PL.STYLE["DET"][0], ls="--", lw=0.8),
          Line2D([], [], marker="o", ms=6, mfc="none", mec="k", lw=0)]
    lab += ["DET", "$\\gamma^*$"]
    if secondary:
        h.append(Line2D([], [], marker="s", ms=6, mfc="none", mec="k", lw=0))
        lab.append("RMPC$_{0.50}$")
    h.append(_band_handle())
    lab.append(PL.CI_LABEL)
    _legend_above(fig, h, lab, ncol=4)
    PL._save(fig, path)


def fig_e5_grid(day: pd.DataFrame, methods, path, soc_min, soc_max):
    # Fig. 1.16: supply stacked above zero, charging, export, curtailment and dump below; hatched band = unserved demand
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    n = len(methods)
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(PL.TEXT_W_IN, 1.45 * rows + 0.8), sharex=True, sharey=True)
    axes = axes.ravel()
    sup = [("P_DG", "$P^{DG}$", "#4D4D4D"), ("PV_av", "$P^{PV,av}$", "#F0E442"), ("WT_av", "$P^{WT,av}$", "#56B4E9"),
           ("P_dis", "$P^{dis}$", "#009E73"), ("P_imp", "$P^{imp}$", "#0072B2")]
    dem = [("P_ch", "$P^{ch}$", "#009E73"), ("P_exp", "$P^{exp}$", "#0072B2"), ("P_curt", "$P^{curt}$", "#E69F00"),
           ("P_spill", "$P^{dump}$", "#AA4499")]
    for i, (ax, m) in enumerate(zip(axes, methods)):
        d = day[day.method == m].sort_values("t")
        t = np.r_[d.t.to_numpy(), d.t.to_numpy()[-1] + 1] * 0.25

        def stairs(v):
            v = np.asarray(v, float)
            return np.r_[v, v[-1]]

        ax.stackplot(t, *[stairs(d[c]) for c, _, _ in sup], colors=[c for _, _, c in sup], step="post", alpha=0.85, lw=0)
        ax.stackplot(t, *[-stairs(d[k]) for k, _, _ in dem], colors=[c for _, _, c in dem], step="post", alpha=0.45, lw=0)
        req = stairs(d.L - d.P_DR)
        served = stairs(d.L - d.P_DR - d.P_shed)
        ax.fill_between(t, served, req, step="post", facecolor="none", edgecolor="#D55E00", hatch="/////", lw=0.0)
        ax.step(t, req, where="post", color="k", lw=0.8)
        isl = d.a_grid.to_numpy() < 0.5
        if isl.any():
            ti = np.where(isl)[0]
            ax.axvspan(ti.min() * 0.25, (ti.max() + 1) * 0.25, color="#999999", alpha=0.18, lw=0)
        ax.axhline(0, color="k", lw=0.4)
        PL.panel(ax, i, f"{disp(m)}, ENS = {d.P_shed.sum() * 0.25:.0f} kWh", inside=True)
        ax.set_xticks([0, 6, 12, 18, 24])
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[-2:]:
        ax.set_xlabel("Time (h)")
    for ax in axes[::2]:
        ax.set_ylabel("Power (kW)")
    h = [Patch(color=c, alpha=0.85) for _, _, c in sup] + [Patch(color=c, alpha=0.45) for _, _, c in dem]
    lab = [x for _, x, _ in sup] + [x for _, x, _ in dem]
    h += [Line2D([], [], color="k", lw=0.8), Patch(facecolor="none", edgecolor="#D55E00", hatch="/////"),
          Patch(color="#999999", alpha=0.18)]
    lab += ["$P^{L}-P^{DR}$", "$P^{shed}$", "Islanding"]
    _legend_above(fig, h, lab, ncol=6)
    PL._save(fig, path)


def fig_e5_soc(day, methods, path, soc_min, soc_max):
    # Fig. 1.15
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(PL.TEXT_W_IN, 2.3), sharey=True)
    half = int(np.ceil(len(methods) / 2))
    for i, (ax, ms) in enumerate(zip(axes, (methods[:half], methods[half:]))):
        for m in ms:
            d = day[day.method == m].sort_values("t")
            c, mk = PL._style(m)
            ls, lw = _ls(m)
            ax.plot(np.r_[0, d.t.to_numpy() + 1] * 0.25, np.r_[d.SOC.iloc[0], d.SOC_next.to_numpy()], color=c, lw=lw,
                    ls=ls, label=disp(m))
        isl = day[day.method == methods[0]].sort_values("t").a_grid.to_numpy() < 0.5
        if isl.any():
            ti = np.where(isl)[0]
            ax.axvspan(ti.min() * 0.25, (ti.max() + 1) * 0.25, color="#999999", alpha=0.18, lw=0)
        ax.axhline(soc_min, color="#999999", ls=":", lw=0.8)
        ax.axhline(soc_max, color="#999999", ls=":", lw=0.8)
        ax.set_xlabel("Time (h)")
        ax.set_xticks([0, 6, 12, 18, 24])
        PL.panel(ax, i)
    axes[0].set_ylabel("$\\mathrm{SOC}_t$")
    h = sum((ax.get_legend_handles_labels()[0] for ax in axes), [])
    lab = sum((ax.get_legend_handles_labels()[1] for ax in axes), [])
    h += [Patch(color="#999999", alpha=0.18, lw=0), Line2D([], [], color="#999999", ls=":", lw=0.8)]
    lab += ["Islanding", "$\\mathrm{SOC}^{min}$, $\\mathrm{SOC}^{max}$"]
    _legend_above(fig, h, lab, ncol=6)
    PL._save(fig, path)


def fig_e6(tm, methods, path, col="C_op_adj"):
    # Fig. 1.9: ECDF on a log cost axis (body) and exceedance probability 1 - F on a log axis (tail)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(PL.TEXT_W_IN, 2.6))
    for m in methods:
        x = np.sort(tm[tm.method == m][col].to_numpy())
        c, _ = PL._style(m)
        ls, lw = _ls(m)
        F = np.arange(1, len(x) + 1) / len(x)
        a1.step(x, F, where="post", color=c, lw=lw, ls=ls, label=disp(m))
        a2.step(x, 1 - F + 1 / len(x), where="post", color=c, lw=lw, ls=ls)
    a1.set_xscale("log")
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    lo_x, hi_x = a1.get_xlim()
    a1.set_xticks([v for v in (100, 200, 300, 500, 1000, 2000) if lo_x <= v <= hi_x])
    a1.xaxis.set_major_formatter(ScalarFormatter())
    a1.xaxis.set_minor_formatter(NullFormatter())
    a1.axhline(0.95, color="#999999", lw=0.6, ls=":")
    a1.text(a1.get_xlim()[0] * 1.05, 0.955, "$F=0.95$", fontsize=7, color="#555555", va="bottom")
    a1.set_xlabel("$C^{\\mathrm{op,adj}}$ (USD/day)")
    a1.set_ylabel("$F$")
    a2.set_yscale("log")
    a2.axhline(0.05, color="#999999", lw=0.6, ls=":")
    a2.set_ylim(min(0.8 / len(x), 0.05), 0.2)
    a2.text(a2.get_xlim()[1], 0.053, "$1-F=0.05$", fontsize=7, color="#555555", va="bottom", ha="right")
    a2.set_xlabel("$C^{\\mathrm{op,adj}}$ (USD/day)")
    a2.set_ylabel("$1-F$")
    PL.panel(a1, 0)
    PL.panel(a2, 1)
    h, lab = a1.get_legend_handles_labels()
    _legend_above(fig, h, lab, ncol=5)
    PL._save(fig, path)


def fig_e1(test, issue, path, caps):
    # Fig. 1.8: forecast, realization, and bounds of PV, wind and load for one day-ahead issue
    fig, axes = plt.subplots(3, 1, figsize=(PL.TEXT_W_IN, 4.6), sharex=True)
    rows = (("PV", "$P^{PV,av}$ (kW)"), ("WT", "$P^{WT,av}$ (kW)"), ("L", "$P^{L}$ (kW)"))
    for i, (ax, (q, lab)) in enumerate(zip(axes, rows)):
        d = test[(test.issue_time == issue) & (test.q == q)].sort_values("h")
        h = d.h.to_numpy()
        lo, hi = d.forecast - d.Delta, d.forecast + d.Delta
        if q in caps:
            lo, hi = lo.clip(0, caps[q]), hi.clip(0, caps[q])
        ax.fill_between(h, lo, hi, color="#BBBBBB", alpha=0.6, lw=0, label="$\\hat{q}_t\\pm\\Delta^q_h$")
        ax.plot(h, d.forecast, color="#0072B2", lw=1.0, ls=(0, (4, 1.5)), label="$\\hat{q}_t$")
        ax.plot(h, d.actual, color="#000000", lw=1.0, label="$q_t$")
        inside = np.mean((d.e.abs() <= d.Delta + 1e-9))
        ax.set_ylabel(lab)
        PL.panel(ax, i, f"{100 * inside:.0f}% inside", inside=True)
    axes[-1].set_xlabel("Lead time $h$ (15-min intervals after the 00:00 issue)")
    h_, l_ = axes[0].get_legend_handles_labels()
    _legend_above(fig, h_, l_, ncol=3)
    PL._save(fig, path)


def time_limit_hits(sl: pd.DataFrame) -> dict:
    t = sl[(sl.stage == "TEST") & (sl.kappa == 1.0) & sl.status.astype(str).str.contains("time", case=False)]
    return {m: int(n) for m, n in t.groupby("method").size().items()}


def fig_e7(path, sl, T_update_s, margin, limit_hits: dict | None = None, time_limit_s: float = 30.0):
    # Fig. 1.17: timing-sample percentiles per method; time-limit hits of the complete test set marked separately
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(PL.TEXT_W_IN * 0.78, 2.8))
    methods = list(dict.fromkeys(sl.method))
    for i, m in enumerate(methods):
        x = sl[sl.method == m].solve_time_s.to_numpy()
        c, _ = PL._style(m)
        q50, q95, mx = np.percentile(x, 50), np.percentile(x, 95), x.max()
        ax.plot([i, i], [q50, mx], color=c, lw=0.9)
        ax.plot(i, q50, "o", color=c, ms=3.5)
        ax.plot(i, q95, "s", color=c, ms=3.5)
        ax.plot(i, mx, "^", color=c, ms=3.5)
        k = (limit_hits or {}).get(m, 0)
        if k:
            ax.plot(i, time_limit_s, "x", color="#D55E00", ms=5, mew=1.2)
            ax.annotate(f"{k} hits at {time_limit_s:g} s", (i, time_limit_s), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7, color="#D55E00")
    ax.axhline(margin * T_update_s, color="#D55E00", lw=0.8, ls="--")
    ax.text(len(methods) - 0.6, margin * T_update_s * 1.15,
            f"${margin:g}\\,T_{{\\mathrm{{update}}}}$ = {margin * T_update_s:.0f} s (MPC, RMPC)",
            fontsize=7, color="#D55E00", va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(top=margin * T_update_s * 4)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([disp(m) for m in methods], rotation=45, ha="right")
    ax.set_ylabel("Solve time (s)")
    h = [Line2D([], [], marker=mk, color="#4D4D4D", lw=0, ms=4) for mk in ("o", "s", "^")]
    lab = ["Median", "P95", "Maximum"]
    if limit_hits:
        h.append(Line2D([], [], marker="x", color="#D55E00", lw=0, ms=5, mew=1.2))
        lab.append("Time-limit hit (test set)")
    _legend_above(fig, h, lab, ncol=4)
    PL._save(fig, path)


def main() -> None:
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    fz, cfg = frozen(), cfg_dict()
    B, seed, alpha = int(cfg["n_bootstrap"]), int(fz["bootstrap_seed"]), float(cfg["alpha_cvar"])
    gs = gstar()
    main_ms = main_labels()
    reg = pd.read_csv(ROOT / "registry.csv") if (ROOT / "registry.csv").exists() else pd.DataFrame()
    for sub in ("qa", "metrics", "tables", "figures", "data"):
        D(sub)
    S = {"gs": gs, "main": main_ms, "fz": fz}

    print("data exports and coverage ...", flush=True)
    dat = export_data()
    S["cov"] = coverage(dat["test"])

    tms, cps, qa_rows, pair_rows, pl_rows, sls, rms = [], [], [], [], [], [], []
    for name, pre in STAGES.items():
        if not available(pre):
            print(f"stage {name}: no data yet", flush=True)
            continue
        print(f"stage {name}: loading ...", flush=True)
        df = load(pre)
        rm, cp, sl = load(pre, "run_metrics"), load(pre, "cost_planned"), load(pre, "solver_log")
        q, p = qa_stage(name, df, rm, cfg)
        qa_rows += q
        pair_rows += p
        tm = traj_metrics_ext(df, rm)
        tm = tm.merge(cp[R.KEY + ["C_plan", "C_plan_adj"]], on=R.KEY, how="left")
        tm["stage"] = name
        pl_rows += plausibility(name, tm, cp, rm, sl, reg)
        if name == "STRESS":
            S["stress_df"] = df[df.scenario == "S9"].copy()
        tms.append(tm)
        cps.append(cp.assign(stage=name))
        sls.append(sl.assign(stage=name))
        rms.append(rm.assign(stage=name))
        del df
    tm = pd.concat(tms, ignore_index=True)
    cp = pd.concat(cps, ignore_index=True)
    sl = pd.concat(sls, ignore_index=True)
    rm = pd.concat(rms, ignore_index=True)
    pd.DataFrame(qa_rows).to_csv(ROOT / "qa" / "qa_report.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(ROOT / "qa" / "qa_pairing.csv", index=False)
    pd.DataFrame(pl_rows).to_csv(ROOT / "qa" / "plausibility.csv", index=False)
    tm.to_csv(ROOT / "metrics" / "traj_metrics.csv.gz", index=False, float_format="%.10g")
    S.update(qa=pd.DataFrame(qa_rows), pair=pd.DataFrame(pair_rows), plaus=pd.DataFrame(pl_rows))

    print("aggregate ...", flush=True)
    ag = aggregate_ext(tm, cp, B, seed, alpha)
    ag.to_csv(ROOT / "metrics" / "aggregate.csv", index=False)
    S["ag"] = ag

    print("paired comparisons ...", flush=True)
    ro_b, ro_2s = f"RO-B@G{gs['RO-B']:.2f}", f"RO-2S@G{gs['RO-2S']:.2f}"
    rmpc = "DMPC" if gs["RMPC"] == 0 else f"RMPC@G{gs['RMPC']:.2f}"
    pairs = [("DMPC", "DET", "registered"), (rmpc, "DMPC", "registered"), (ro_b, "DET", "registered"),
             (ro_2s, "DET", "registered"), (rmpc, ro_2s, "registered (information advantage of RMPC)")]
    sec = secondary_label()
    if sec != rmpc:
        pairs += [(sec, "DMPC", "secondary RMPC (protocol-default Gamma)"), (sec, ro_2s, "secondary RMPC (protocol-default Gamma)"),
                  (sec, "DET", "secondary RMPC (protocol-default Gamma)")]
    pairs += [(m, "ORACLE", "registered (regret)") for m in main_ms if m != "ORACLE"]
    pairs += [(m, "DET", "exploratory") for m in ("SO", "CVaR", "CC", "DRO")]
    rows = []
    scen_k = [("TEST", 1.0)] + [(s, 1.0) for s in sorted(set(tm[tm.stage == "STRESS"].scenario))] + \
             [("TEST", k) for k in sorted(set(tm[tm.stage == "KAPPA"].kappa))]
    for s, k in scen_k:
        sub = tm[(tm.scenario == s) & (tm.kappa == k)].copy()
        sub["shed_f"] = sub.shed_event.astype(float)
        sub["override_f"] = sub.override.astype(float)
        have = set(sub.method)
        for a, b, kind in pairs:
            if a not in have or b not in have or a == b:
                continue
            if s != "TEST" and kind == "exploratory":
                continue
            if k != 1.0 and b == "ORACLE":
                continue
            for col in ("C_op_adj", "C_op", "ENS_kWh", "shed_f", "override_f", "C_plan_adj"):
                r = R.paired_diff(sub, s, k, a, b, col=col, B=B, seed=seed)
                rows.append({**r, "metric": col, "kind": kind})
            if s == "TEST" and k == 1.0:
                for st in ("p95", "cvar"):
                    rows.append({**paired_stat_diff(sub, s, k, a, b, "C_op_adj", st, B, seed, alpha), "kind": kind})
    pdiff = pd.DataFrame(rows)
    pdiff.to_csv(ROOT / "metrics" / "paired.csv", index=False)
    S["paired"] = pdiff

    T_up = fz["T_update_s"]
    st_rows = []
    for name, d in sl.groupby("stage"):
        d = d.assign(base=d.method.map(lambda m: "RMPC" if m.startswith(("RMPC", "DMPC")) else "DA"))
        for base, dd in d.groupby("base"):
            Tu = T_up["RMPC"] if base == "RMPC" else T_up["day_ahead"]
            t = R.solve_time_stats(dd.assign(scenario=name), Tu, cfg["margin"], ok_status=("optimal", "time_limit"))
            t["n_time_limit"] = t.method.map(dd.groupby("method").status.apply(lambda s: int((s == "time_limit").sum())))
            t["T_update_s"] = Tu
            st_rows.append(t)
    stt = pd.concat(st_rows, ignore_index=True) if st_rows else pd.DataFrame()
    stt.to_csv(ROOT / "metrics" / "solve_time.csv", index=False)
    S["solve"] = stt

    print("tables ...", flush=True)
    t1 = ag[(ag.scenario == "TEST") & (ag.kappa == 1.0) & ag.method.isin(main_ms)].copy()
    t1 = t1.set_index("method").loc[[m for m in sort_methods(main_ms) if m in set(t1.method)]].reset_index()
    N = int(t1.N.max()) if len(t1) else 0
    if len(t1):
        tex(pd.DataFrame({"method": t1.method, "C_op mean [95% CI]": [R.fmt_ci(a, b, c) for a, b, c in zip(t1.C_mean, t1.C_lo, t1.C_hi)],
                          "C_op_adj mean [95% CI]": [R.fmt_ci(a, b, c) for a, b, c in zip(t1.Cadj_mean, t1.Cadj_lo, t1.Cadj_hi)],
                          "P95 (adj)": t1.Cadj_P95.round(1),
                          "CVaR95 (adj) [95% CI]": [R.fmt_ci(a, b, c, 1) for a, b, c in zip(t1.Cadj_CVaR95, t1.Cadj_CVaR_lo, t1.Cadj_CVaR_hi)]}),
            "R1a_test_cost", f"Out-of-sample realized cost (USD/day), TEST set, $N_{{test}}={N}$, $\\kappa=1$. C\\_op: sum of the realized "
            "cost terms; C\\_op\\_adj: with the registered terminal-energy correction. Brackets: 95\\% bootstrap CI (2000 resamples, seed 0).",
            "tab:R1a")
        tex(pd.DataFrame({"method": t1.method, "EENS (kWh/day)": t1.EENS_kWh.round(2), "LPSP (%)": (100 * t1.LPSP).round(3),
                          "r_shed (%)": (100 * t1.r_shed).round(1), "r_override (%)": (100 * t1.r_override).round(1)}),
            "R1b_test_reliability", f"Reliability on the TEST set ($N_{{test}}={N}$, $\\kappa=1$). r\\_shed: share of days with any load "
            "shedding; r\\_override: share of days on which the real-time safety layer had to change an EMS set-point. The hard-violation "
            "rate r\\_viol is 0 for every method.", "tab:R1b")
        tex(pd.DataFrame({"method": t1.method, "r_viol (%)": (100 * t1.r_viol).round(2), "SOC min (worst)": t1.SOC_min_worst.round(3),
                          "SOC_term_dev (mean)": t1.SOC_term_dev_mean.round(3), "E_through (kWh/day)": t1.E_through_mean_kWh.round(0),
                          "RES util (%)": (100 * t1.RES_util).round(2)}),
            "R1c_test_storage", f"Hard violations, storage and renewable use on the TEST set ($N_{{test}}={N}$, $\\kappa=1$).", "tab:R1c")
    st = ag[(ag.scenario.str.match(r"^S\d")) & ag.method.isin(main_ms)].copy()
    if len(st):
        st["order"] = st.scenario.str.extract(r"S(\d+)")[0].astype(int) + st.scenario.str.endswith("b") * 0.5
        st = st.sort_values(["order", "method"])
        st[["scenario", "method", "N", "C_mean", "Cadj_mean", "Cadj_CVaR95", "EENS_kWh", "LPSP", "r_shed", "r_override", "r_viol",
            "SOC_min_worst"]].to_csv(ROOT / "tables" / "R1S_stress_long.csv", index=False)
        core = list(dict.fromkeys(["DET", "SO", ro_2s, rmpc, secondary_label()]))
        for metric, lab, nd in (("Cadj_mean", "mean C_op_adj (USD/day)", 1), ("EENS_kWh", "EENS (kWh/day)", 1), ("r_shed", "r_shed (%)", 0)):
            pv = st.pivot_table(index=["order", "scenario"], columns="method", values=metric).reset_index().drop(columns="order")
            pv = pv[["scenario"] + [c for c in core if c in pv.columns]]
            if metric == "r_shed":
                pv[pv.columns[1:]] = 100 * pv[pv.columns[1:]]
            tex(pv.round(nd), f"R1S_{metric}", f"Stress scenarios S1--S10 (100 test days each, $\\kappa=1$): {lab}. Full table "
                "with every method in R1S\\_stress\\_long.csv.", f"tab:R1S-{metric}", nd=nd)
    g = ag[(ag.scenario == "TEST") & (ag.kappa == 1.0)].copy()
    g["family"] = g.method.map(lambda m: "RMPC" if m == "DMPC" else R.split_method(m)[0])
    g["Gamma"] = g.method.map(lambda m: 0.0 if m == "DMPC" else R.split_method(m)[1])
    g = g[g.family.isin(["RO-B", "RO-2S", "RMPC"]) | (g.method == "DET")].sort_values(["family", "Gamma"])
    pc = pdiff[(pdiff.scenario == "TEST") & (pdiff.kappa == 1.0) & (pdiff.metric == "C_plan_adj") & (pdiff.baseline == "DET")]
    if len(g) > 1:
        rows2 = []
        tt = tm[(tm.scenario == "TEST") & (tm.kappa == 1.0)]
        for r in g.itertuples():
            if r.method == "DET":
                rel = "0 (reference)"
            else:
                x = R.paired_diff(tt, "TEST", 1.0, r.method, "DET", col="C_plan_adj", B=B, seed=seed)
                base = tt[tt.method == "DET"].C_plan_adj.mean()
                rel = R.fmt_ci(100 * x["mean_diff"] / base, 100 * x["ci95_lo"] / base, 100 * x["ci95_hi"] / base)
            rows2.append({"method": r.method, "C_plan_adj": round(r.C_plan_adj_mean, 1), "dC_plan vs DET (%) [CI]": rel,
                          "C_op_adj [CI]": R.fmt_ci(r.Cadj_mean, r.Cadj_lo, r.Cadj_hi, 1)})
        r2a = pd.DataFrame(rows2)
        tex(r2a, "R2a_gamma_cost", f"Price of robustness on the TEST set ($N_{{test}}={N}$, $\\kappa=1$): planned (nominal) cost under "
            "the forecast and realized cost by budget $\\Gamma$ (fraction of the horizon). DMPC is RMPC at $\\Gamma=0$; RO-B/RO-2S at "
            "$\\Gamma=0$ coincide with DET up to MIP tolerance. $\\Gamma^*$ was selected on the validation set.", "tab:R2a")
        tex(pd.DataFrame({"method": g.method, "EENS (kWh/day)": g.EENS_kWh.round(2), "r_shed (%)": (100 * g.r_shed).round(1),
                          "r_override (%)": (100 * g.r_override).round(1), "r_viol (%)": (100 * g.r_viol).round(1)}),
            "R2b_gamma_reliability", f"Reliability by budget $\\Gamma$ on the TEST set ($N_{{test}}={N}$, $\\kappa=1$).", "tab:R2b")
        S["r2a"], S["r2"] = r2a, g
    vs = pd.read_csv(ROOT / "metrics" / "gamma_selection_val.csv")
    tex(vs[["method", "N", "C_op_adj_mean", "EENS_kWh", "r_override"]].round(3), "R2c_gamma_selection_val",
        f"Selection of $\\Gamma^*$ on the validation set (N = {int(vs.N.max())} trajectories from validation days, $\\kappa=1$): "
        "lowest mean C\\_op\\_adj per family.", "tab:R2c")
    S["val"] = vs
    if "stress_df" in S and len(S["stress_df"]) and ((tm.scenario == "S9") & (tm.method == "DET")).any():
        s9 = tm[(tm.scenario == "S9") & tm.method.isin(main_ms)]
        det = s9[s9.method == "DET"][["traj", "ENS_kWh"]]
        med = det.ENS_kWh.median()
        day = int(det.iloc[(det.ENS_kWh - med).abs().argsort().iloc[0]].traj)
        r3 = s9[s9.traj == day].set_index("method").loc[[m for m in sort_methods(main_ms) if m in set(s9.method)]].reset_index()
        tex(pd.DataFrame({"method": r3.method, "C_op_adj (USD)": r3.C_op_adj.round(1), "ENS (kWh)": r3.ENS_kWh.round(1),
                          "SOC min": r3.SOC_min_obs.round(3), "SOC final": r3.SOC_final.round(3)}),
            "R3_s9_day", f"Compound-stress day (S9, test day index {day}, selected by the registered rule: DET ENS closest to the median "
            "of the 100 S9 days). Same day for every method.", "tab:R3")
        S["r3"], S["s9_day"] = r3, day
        dd = S["stress_df"]
        dd = dd[(dd.traj == day) & dd.method.isin(main_ms)]
        dd.to_csv(ROOT / "tables" / "R3_s9_day_dispatch.csv", index=False)
        S["s9_dispatch"] = dd
    if len(stt):
        tim = stt[stt.scenario == "TIMING"] if "TIMING" in set(stt.scenario) else stt[stt.scenario == "TEST"]
        src = "sequential benchmark (one task at a time)" if "TIMING" in set(stt.scenario) else "TEST runs (12 parallel workers)"
        tim = tim.set_index("method").loc[[m for m in sort_methods(tim.method)]].reset_index()
        tex(pd.DataFrame({"method": tim.method, "median (s)": tim.t_median_s.round(3), "P95 (s)": tim.t_p95_s.round(3),
                          "max (s)": tim.t_max_s.round(3), "meets (1.53)": tim["meets_(1.53)"]}),
            "R4a_solve_time", f"Solve times per solver call, {src}; Gurobi {fz['solver'].get('mip_gap', '')} MIP gap, "
            "single thread. (1.53): max < 0.5 x T\\_update (900 s for RMPC/DMPC, 24 h for day-ahead plans).", "tab:R4a", nd=3)
        full = stt[stt.scenario == "TEST"]
        full = full.set_index("method").loc[[m for m in sort_methods(full.method)]].reset_index()
        tex(pd.DataFrame({"method": full.method, "n_solves": full.n_solves, "MIP gap max": full.mip_gap_max.map(lambda x: f"{x:.1e}"),
                          "failures": full.n_failures, "time-limit hits": full.n_time_limit, "fallback rate": full.fallback_rate.round(4)}),
            "R4b_solver_health", "Solver outcomes over all TEST runs (kappa = 1). Failures: no feasible solution; time-limit hits: "
            "incumbent accepted at the limit (30 s RMPC/DMPC, 300 s day-ahead).", "tab:R4b", nd=3)
        S["r4"], S["r4_src"] = tim, src
    cv = S["cov"]
    tex(cv["cov"].assign(**{c: (100 * cv["cov"][c]).round(1) for c in ("marginal_mean", "marginal_min_h", "marginal_max_h", "joint_box_day")})
        .rename(columns={"marginal_mean": "marginal (%)", "marginal_min_h": "min over h (%)", "marginal_max_h": "max over h (%)",
                         "joint_box_day": "joint 24 h (%)"}),
        "R5a_coverage", f"Empirical coverage of the calibrated 95\\% intervals on the TEST residuals ({cv['n_issue']} day-ahead issues, "
        "96 lead times): marginal by lead time and joint over the 24-h horizon (box).", "tab:R5a", nd=1)
    tex(cv["budget"].assign(interval_coverage=(100 * cv["budget"].interval_coverage).round(1),
                            joint_day_coverage=(100 * cv["budget"].joint_day_coverage).round(1)),
        "R5b_coverage_budget", "Coverage of budgeted sets on the TEST residuals: guide form (per interval across PV/WT/L) and the "
        "net-load set used by RO-B/RO-2S/RMPC (budget over the 24-h horizon).", "tab:R5b", nd=1)

    print("figures ...", flush=True)
    fdir = ROOT / "figures"
    test = dat["test"]
    nl = test[test.q == "NL"].groupby("issue_time").e.apply(lambda e: e.abs().mean())
    e1_issue = nl.sort_values(kind="stable").index[(len(nl) - 1) // 2]
    S["e1"] = e1_issue
    fp = frozen()["project_config"]["system"]
    fig_e1(test, e1_issue, fdir / "Figure_1.8.png", {"PV": fp["pv"]["capacity_kw"], "WT": fp["wind"]["capacity_kw"]})
    kap = tm[(tm.scenario == "TEST") & tm.method.isin(main_ms)]
    kap = kap[kap.kappa.isin(set(tm[tm.stage == "KAPPA"].kappa) | {1.0})]
    if kap.kappa.nunique() > 1:
        ks = sorted(kap.kappa.unique())
        e2 = R.mean_ci_by(kap, ["method", "kappa"], "C_op_adj", B=B, seed=seed)
        e2.to_csv(ROOT / "metrics" / "E2_cost_by_kappa.csv", index=False)
        fig_e2(e2, fdir / "Figure_1.12.png", ks)
        e3 = {"EENS (kWh/day)": R.mean_ci_by(kap, ["method", "kappa"], "ENS_kWh", B=B, seed=seed),
              "r_shed": R.mean_ci_by(kap.assign(x=kap.shed_event.astype(float)), ["method", "kappa"], "x", B=B, seed=seed),
              "r_override": R.mean_ci_by(kap.assign(x=kap.override.astype(float)), ["method", "kappa"], "x", B=B, seed=seed)}
        pd.concat([v.assign(metric=k) for k, v in e3.items()]).to_csv(ROOT / "metrics" / "E3_reliability_by_kappa.csv", index=False)
        fig_e3(e3, fdir / "Figure_1.13.png", ks)
        S["e2"], S["e3"], S["kappas"] = e2, e3, ks
    gt = tm[(tm.scenario == "TEST") & (tm.kappa == 1.0)].copy()
    gt["family"] = gt.method.map(lambda m: "RMPC" if m == "DMPC" else R.split_method(m)[0])
    gt["Gamma"] = gt.method.map(lambda m: 0.0 if m == "DMPC" else R.split_method(m)[1])
    gg = gt[gt.family.isin(["RO-B", "RO-2S", "RMPC"])]
    if len(gg):
        e4 = {}
        for col, lab in (("C_op_adj", "mean $C^{op}_{adj}$ (USD/day)"), ("override", "r_override"), ("ENS_kWh", "EENS (kWh/day)")):
            t = R.mean_ci_by(gg.assign(x=gg[col].astype(float)), ["family", "Gamma"], "x", B=B, seed=seed)
            e4[lab] = t
        det = gt[gt.method == "DET"]
        detv = {"mean $C^{op}_{adj}$ (USD/day)": det.C_op_adj.mean(), "r_override": det.override.mean(), "EENS (kWh/day)": det.ENS_kWh.mean()}
        pd.concat([v.assign(metric=k) for k, v in e4.items()]).to_csv(ROOT / "metrics" / "E4_by_gamma.csv", index=False)
        sec_g = {"RMPC": SECONDARY_GAMMA} if not np.isclose(gs.get("RMPC", SECONDARY_GAMMA), SECONDARY_GAMMA) else None
        fig_e4(e4, detv, fdir / "Figure_1.10.png", GAMMAS_FIG, gs, sec_g)
    if "s9_dispatch" in S:
        dd = S["s9_dispatch"]
        ms = [m for m in sort_methods(main_ms) if m in set(dd.method)]
        fig_e5_grid(dd, ms, fdir / "Figure_1.16.png", cfg["SOC_min"], cfg["SOC_max"])
        fig_e5_soc(dd, ms, fdir / "Figure_1.15.png", cfg["SOC_min"], cfg["SOC_max"])
    if len(t1):
        fig_e6(tm[(tm.scenario == "TEST") & (tm.kappa == 1.0)], [m for m in sort_methods(main_ms)], fdir / "Figure_1.9.png")
    tsl = sl[sl.stage == "TIMING"] if (sl.stage == "TIMING").any() else pd.DataFrame()
    if len(tsl):
        tsl = tsl[tsl.solve_time_s.notna()]
        tsl = tsl.set_index("method").loc[sort_methods(tsl.method)].reset_index()
        fig_e7(fdir / "Figure_1.17.png", tsl, T_up["RMPC"], cfg["margin"], time_limit_hits(sl))
    with open(ROOT / "metrics" / "summary_state.json", "w") as fh:
        json.dump({"gamma_star": gs, "main_methods": main_ms, "e1_issue": S.get("e1"), "s9_day": S.get("s9_day"),
                   "n_test": N, "stages": sorted(set(tm.stage))}, fh, indent=1)
    from analysis.report import write_report
    write_report(S, tm, ROOT)
    print("done", flush=True)


GAMMAS_FIG = [0.0, 0.25, 0.5, 0.75, 1.0]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        set_root(Path(sys.argv[1]))
    main()
