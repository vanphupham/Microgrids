"""Section 1.8: every table and figure of the chapter from the stored results in results/guide (no solver, no run logs)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import analysis.additional as RA
import analysis.campaign as GA

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "results" / "guide"
FIG = G / "figures"
OUT = ROOT / "chapter" / "results.md"

NAMES = {"ORACLE": "PF", "DMPC": "MPC", "CC": "CCO"}


def name(x) -> str:
    s = str(x)
    m = re.fullmatch(r"(RO-B|RO-2S|RMPC)@G(\d\.\d\d)(.*)", s)
    if m:
        s = {"RO-B": "RO", "RO-2S": "ARO", "RMPC": "RMPC"}[m.group(1)] + f"<sub>{m.group(2)}</sub>" + m.group(3)
    head, _, tail = s.partition(" ")
    s = NAMES.get(head, head) + (" " + tail if tail else "")
    s = s.replace("meets (1.53)", "meets Eq. (1.71)")
    return re.sub(r"\$_\{([^}]*)\}\$", r"<sub>\1</sub>", s)


def fmt(v, d: int = 1) -> str:
    if isinstance(v, float):
        if pd.isna(v):
            return ""
        a = abs(v)
        return f"{v:.3g}" if 0 < a < 1 else (f"{v:.2f}".rstrip("0").rstrip(".") if a < 10 else f"{v:.{d}f}")
    return "" if pd.isna(v) else name(v)


def table(df: pd.DataFrame, d: int = 1) -> str:
    cols = [name(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v, d) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def plain(s: str) -> str:
    return s.replace("<sub>", "_").replace("</sub>", "")


def ci(m, lo, hi, d: int = 1) -> str:
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def csv(path: str) -> pd.DataFrame:
    return pd.read_csv(G / path, dtype=str, keep_default_na=False) if path.startswith("tables/") else pd.read_csv(G / path)


def table_1_10() -> pd.DataFrame:
    a = pd.read_csv(G / "tables/R5a_coverage.csv").set_index("q")
    b = pd.read_csv(G / "tables/R5b_coverage_budget.csv")
    pv = json.load(open(G / "metrics/supplement.json"))["pv_coverage"]
    cols = ["marginal (%)", "min over h (%)", "joint 24 h (%)"]
    rows = [("PV", *a.loc["PV", cols]),
            ("PV, daylight intervals only", 100 * pv["daylight_intervals"], 100 * pv["daylight_min_over_h"], a.loc["PV", cols[2]]),
            *[(lab, *a.loc[q, cols]) for q, lab in (("WT", "Wind"), ("L", "Load"), ("lam", "Price"), ("NL", "Net load"),
                                                     ("PV+WT+L (joint)", "PV, wind, and load jointly"))]]
    ems = b[b.set.str.startswith("EMS set")].set_index("Gamma")
    rows += [(f"Net load, budget γ = {g:g}", np.nan, np.nan, ems.loc[g, "joint_day_coverage"]) for g in (0.25, 0.5, 1.0)]
    out = pd.DataFrame(rows, columns=["variable", "marginal, mean over h (%)", "marginal, minimum over h (%)",
                                      "joint over 24 h (%)"])
    return out.round(1)


def table_1_11() -> pd.DataFrame:
    return csv("tables/R1a_test_cost.csv")


def table_1_12() -> pd.DataFrame:
    c = csv("tables/R1c_test_storage.csv")[["method", "E_through (kWh/day)", "SOC_term_dev (mean)"]]
    return csv("tables/R1b_test_reliability.csv").merge(c.rename(columns={"SOC_term_dev (mean)": "ΔSOC_T (mean)"}), on="method")


def table_1_13() -> pd.DataFrame:
    paired = csv("metrics/paired.csv")
    pt = paired[(paired.scenario == "TEST") & (paired.kappa == 1.0)]
    comps = [("DMPC", "DET", "value of feedback"), ("RO-2S@G0.50", "DET", "robustness, day ahead"),
             ("RO-B@G0.50", "DET", "predetermined recourse"), ("SO", "DET", "stochastic, day ahead"),
             ("RMPC@G0.50", "DMPC", "robustness with feedback"), ("DMPC", "RO-2S@G0.50", "feedback vs. robust plan"),
             ("RMPC@G0.50", "RO-2S@G0.50", "information advantage")]
    rows = []
    for m, b, q in comps:
        r = {k: pt[(pt.method == m) & (pt.baseline == b) & (pt.metric == k)].iloc[0] for k in ("C_op_adj", "shed_f", "cvar_C_op_adj")}
        rows.append({"comparison": f"{name(m)} − {name(b)}", "question addressed": q,
                     "ΔC (USD/day) [95% CI]": ci(r["C_op_adj"].mean_diff, r["C_op_adj"].ci95_lo, r["C_op_adj"].ci95_hi),
                     "ΔC (%)": f"{r['C_op_adj'].rel_diff_pct:.1f}",
                     "Δr_shed (pp) [95% CI]": ci(100 * r["shed_f"].mean_diff, 100 * r["shed_f"].ci95_lo, 100 * r["shed_f"].ci95_hi),
                     "ΔCVaR<sub>0.95</sub> [95% CI]": ci(r["cvar_C_op_adj"].mean_diff, r["cvar_C_op_adj"].ci95_lo,
                                                         r["cvar_C_op_adj"].ci95_hi)})
    return pd.DataFrame(rows)


def table_1_14() -> pd.DataFrame:
    cb = csv("metrics/supplement_clustered_bootstrap.csv")
    cb = cb[(cb.kind == "paired") & cb.resampling.isin(["trajectory", "two_way"]) & (cb.stat != "cvar95_Cadj")]
    t = cb.assign(interval=lambda d: d.apply(lambda r: f"[{r.ci_lo:.1f}, {r.ci_hi:.1f}]", axis=1),
                  comparison=lambda d: d.method.map(name) + " − " + d.baseline.map(name))
    t = t.pivot_table(index="comparison", columns=["stat", "resampling"], values="interval", aggfunc="first", sort=False)
    t.columns = [f"{'ΔC' if s == 'mean_Cadj' else 'Δr_shed'} {r.replace('_', '-')}" for s, r in t.columns]
    return t.reset_index()


def table_1_15() -> pd.DataFrame:
    real = csv("metrics/revision_real.csv")
    return pd.DataFrame({"method": real.label, "C_op_adj [95% CI]": [ci(*v) for v in zip(real.C_op_adj, real.C_lo, real.C_hi)],
                         "CVaR<sub>0.95</sub>": real.CVaR95.map("{:.1f}".format), "EENS (kWh/day)": real.EENS.map("{:.2f}".format),
                         "r_shed (%)": real.r_shed.map("{:.1f}".format), "r_override (%)": real.r_override.map("{:.1f}".format)})


def table_1_16() -> pd.DataFrame:
    return csv("tables/R2a_gamma_cost.csv").merge(csv("tables/R2b_gamma_reliability.csv"), on="method")


def table_1_17() -> pd.DataFrame:
    cal, calp = csv("metrics/revision_cal.csv"), csv("metrics/revision_cal_paired.csv")
    sets = {"marg0.50": "marginal, γ = 0.5", "marg1.00": "marginal, γ = 1", "box95": "box95", "cum95": "cum95"}
    rows = []
    for _, r in cal.iterrows():
        q = calp[(calp.family == r.family) & (calp.set == r.set) & (calp.metric == "C_op_adj")]
        rows.append({"method": r.family, "set": sets[r.set] + ("†" if r.N < 1000 else ""), "coverage (%)": f"{r.coverage_test:.1f}",
                     "ΔC_plan vs DET (%)": f"{r.dC_plan_pct:.2f}", "C_op_adj": f"{r.C_op_adj:.1f}",
                     "ΔC_op_adj [two-way CI]": "–" if q.empty else ci(q["diff"].iloc[0], q.lo.iloc[0], q.hi.iloc[0]),
                     "r_shed (%)": f"{r.r_shed:.1f}", "r_override (%)": f"{r.r_override:.1f}"})
    return pd.DataFrame(rows)


def table_1_18() -> pd.DataFrame:
    e2 = csv("metrics/E2_cost_by_kappa.csv")
    order = list(dict.fromkeys(csv("tables/R1a_test_cost.csv").method))
    t = e2.pivot_table(index="method", columns="kappa", values="mean").reindex(order).reset_index()
    t.columns = ["method"] + [f"κ = {k:g}" for k in t.columns[1:]]
    return t


def table_1_19() -> pd.DataFrame:
    sens = csv("metrics/revision_sens.csv")
    sens["cell"] = sens.apply(lambda r: f"{r.C_op_adj:.1f} ({r.r_shed:.1f})", axis=1)
    sens["setting"] = sens.group.str.split(" ").str[0] + " " + sens.value.map(lambda v: f"{v:g}")
    return sens.pivot_table(index="setting", columns="label", values="cell", aggfunc="first", sort=False).reset_index()


def so_minus_aro() -> pd.DataFrame:
    # SO - ARO_0.50 for every VOLL and BESS setting, two-way intervals (written by analysis.additional part_sens)
    pr = csv("metrics/revision_sens_paired.csv")
    q = pr[(pr.method == "SO") & (pr.baseline == "RO-2S@G0.50") & pr.two_way.astype(str).eq("True")]
    if q.empty:
        return q
    q = q.assign(setting=q.group.str.split(" ").str[0] + " " + q.value.map(lambda v: f"{v:g}"),
                 cell=[ci(*v) for v in zip(q["diff"], q.lo, q.hi)])
    t = q.pivot_table(index="setting", columns="metric", values="cell", aggfunc="first", sort=False).reset_index()
    return t.rename(columns={"C_op_adj": "ΔC (USD/day) [two-way CI]", "shed_event": "Δr_shed (pp) [two-way CI]"})


def show_so_minus_aro() -> None:
    t = so_minus_aro()
    print("\nSO − ARO_0.50, paired differences with two-way intervals (Section 1.8.9 text)\n")
    if t.empty:
        print("   not in the stored results/guide/metrics/revision_sens_paired.csv; rebuild it from the run logs with\n"
              "   python scripts/s1_8_rebuild_from_logs.py (needs results/guide/raw)")
    else:
        print(t.to_string(index=False))


def table_1_20() -> pd.DataFrame:
    sm = csv("metrics/revision_sens_methods.csv")
    return pd.DataFrame({"method": sm.family, "setting": sm.setting, "C_op_adj": sm.C_op_adj.map("{:.1f}".format),
                         "ΔC [two-way CI]": [("–" if pd.isna(a) else ci(a, b, c)) for a, b, c in zip(sm.dC, sm.dC_lo, sm.dC_hi)],
                         "CVaR<sub>0.95</sub>": sm.CVaR95.map("{:.1f}".format), "r_shed (%)": sm.r_shed.map("{:.1f}".format),
                         "Δr_shed [two-way CI]": [("–" if pd.isna(a) else ci(a, b, c)) for a, b, c in
                                                  zip(sm.dshed, sm.dshed_lo, sm.dshed_hi)],
                         "r_override (%)": sm.r_override.map("{:.1f}".format)})


def _stress_order(cases) -> list:
    return sorted(cases, key=lambda c: (int(re.sub(r"\D", "", c)), c))


STRESS = ["ORACLE", "DET", "SO", "RO-B@G0.50", "RO-2S@G0.50", "DMPC", "RMPC@G0.50"]


def table_1_21() -> pd.DataFrame:
    ag = csv("metrics/aggregate.csv")
    ag = ag[ag.scenario.str.match(r"^S\d") & ag.method.isin(STRESS)].copy()
    ag["cell"] = ag.apply(lambda r: f"{r.Cadj_mean:.1f} ({r.EENS_kWh:.1f})", axis=1)
    t = ag.pivot_table(index="scenario", columns="method", values="cell", aggfunc="first")
    return t.loc[_stress_order(t.index), STRESS].reset_index()


def table_1_22() -> pd.DataFrame:
    s = csv("metrics/supplement_stress_rshed.csv")
    s["cell"] = s.apply(lambda r: f"{r.r_shed:.0f} [{r.wilson_lo:.0f}, {r.wilson_hi:.0f}]", axis=1)
    t = s.pivot_table(index="scenario", columns="method", values="cell", aggfunc="first")
    return t.loc[_stress_order(t.index), STRESS].reset_index()


def table_1_23() -> pd.DataFrame:
    return csv("tables/R3_s9_day.csv")


def table_1_24() -> pd.DataFrame:
    return csv("tables/R4a_solve_time.csv").merge(csv("tables/R4b_solver_health.csv"), on="method")


TABLES = {
    "1.10": ("Marginal and joint coverage of calibrated uncertainty bounds", table_1_10,
             "tables/R5a_coverage.csv, tables/R5b_coverage_budget.csv, metrics/supplement.json"),
    "1.11": ("Out-of-sample operating cost (N_test = 1000)", table_1_11, "tables/R1a_test_cost.csv"),
    "1.12": ("Out-of-sample reliability, robustness, and BESS use", table_1_12,
             "tables/R1b_test_reliability.csv, tables/R1c_test_storage.csv"),
    "1.13": ("Paired method differences with 95% bootstrap intervals", table_1_13, "metrics/paired.csv"),
    "1.14": ("Trajectory and source-day bootstrap confidence intervals", table_1_14,
             "metrics/supplement_clustered_bootstrap.csv"),
    "1.15": ("Performance on the 220 historical test days", table_1_15, "metrics/revision_real.csv"),
    "1.16": ("Operating cost and reliability versus robustness budget", table_1_16,
             "tables/R2a_gamma_cost.csv, tables/R2b_gamma_reliability.csv"),
    "1.17": ("Marginal and trajectory-level uncertainty sets († first 300 trajectories)", table_1_17,
             "metrics/revision_cal.csv, metrics/revision_cal_paired.csv"),
    "1.18": ("Realized cost (USD/day) versus forecast-error scale κ", table_1_18, "metrics/E2_cost_by_kappa.csv"),
    "1.19": ("Realized cost (USD/day) and shedding rate (%) for different VOLL and BESS capacity", table_1_19,
             "metrics/revision_sens.csv"),
    "1.20": ("Sensitivity to the parameters of the scenario-based methods", table_1_20, "metrics/revision_sens_methods.csv"),
    "1.21": ("Cost and unserved energy under stress scenarios: mean C_op_adj (USD/day) with EENS (kWh/day)", table_1_21,
             "metrics/aggregate.csv"),
    "1.22": ("Load-shedding frequency (%) and Wilson intervals under stress", table_1_22, "metrics/supplement_stress_rshed.csv"),
    "1.23": ("Operation on the representative S9 stress day (5 September 2017)", table_1_23, "tables/R3_s9_day.csv"),
    "1.24": ("Solver-time statistics and test-set outcomes", table_1_24, "tables/R4a_solve_time.csv, tables/R4b_solver_health.csv"),
}


def _test_k1() -> pd.DataFrame:
    tm = pd.read_csv(G / "metrics" / "traj_metrics.csv.gz")
    return tm[(tm.scenario == "TEST") & (tm.kappa == 1.0)]


def figure_1_8(path):
    st = json.load(open(G / "metrics" / "summary_state.json"))
    fp = GA.frozen()["project_config"]["system"]
    test = pd.read_csv(G / "data" / "residuals_test.csv.gz")
    GA.fig_e1(test, st["e1_issue"], path, {"PV": fp["pv"]["capacity_kw"], "WT": fp["wind"]["capacity_kw"]})


def figure_1_9(path):
    GA.fig_e6(_test_k1(), GA.sort_methods(GA.main_labels()), path)


def figure_1_10(path):
    gt, gs = _test_k1(), GA.gstar()
    e4l = pd.read_csv(G / "metrics" / "E4_by_gamma.csv")
    e4 = {k: e4l[e4l.metric == k].drop(columns="metric") for k in ("mean $C^{op}_{adj}$ (USD/day)", "r_override", "EENS (kWh/day)")}
    det = gt[gt.method == "DET"]
    detv = {"mean $C^{op}_{adj}$ (USD/day)": det.C_op_adj.mean(), "r_override": det.override.astype(float).mean(),
            "EENS (kWh/day)": det.ENS_kWh.mean()}
    sec = {"RMPC": GA.SECONDARY_GAMMA} if not np.isclose(gs.get("RMPC", GA.SECONDARY_GAMMA), GA.SECONDARY_GAMMA) else None
    GA.fig_e4(e4, detv, path, GA.GAMMAS_FIG, gs, sec)


def figure_1_11(path):
    RA.fig_cal(pd.read_csv(G / "metrics" / "revision_cal.csv"))


def figure_1_12(path):
    e2 = pd.read_csv(G / "metrics" / "E2_cost_by_kappa.csv")
    GA.fig_e2(e2, path, sorted(e2.kappa.unique()))


def figure_1_13(path):
    e3l = pd.read_csv(G / "metrics" / "E3_reliability_by_kappa.csv")
    e3 = {k: e3l[e3l.metric == k].drop(columns="metric") for k in ("EENS (kWh/day)", "r_shed", "r_override")}
    GA.fig_e3(e3, path, sorted(pd.read_csv(G / "metrics" / "E2_cost_by_kappa.csv").kappa.unique()))


def figure_1_14(path):
    RA.fig_sens(pd.read_csv(G / "metrics" / "revision_sens_paired.csv"))


def _s9_day():
    cfg = GA.cfg_dict()
    dd = pd.read_csv(G / "tables" / "R3_s9_day_dispatch.csv")
    return dd, [m for m in GA.sort_methods(GA.main_labels()) if m in set(dd.method)], cfg["SOC_min"], cfg["SOC_max"]


def figure_1_15(path):
    day, methods, soc_min, soc_max = _s9_day()
    GA.fig_e5_soc(day, methods, path, soc_min, soc_max)


def figure_1_16(path):
    day, methods, soc_min, soc_max = _s9_day()
    GA.fig_e5_grid(day, methods, path, soc_min, soc_max)


def figure_1_17(path):
    # needs the solver logs of the run logs (results/guide/raw); without them the stored figure is kept
    if not (GA.available("timing") and GA.available("test_k1_")):
        print("   run logs (results/guide/raw) not found: the stored figure is kept, Table 1.24 holds its numbers")
        return
    fz, cfg = GA.frozen(), GA.cfg_dict()
    tsl = GA.load("timing", "solver_log").assign(stage="TIMING")
    tsl = tsl[tsl.solve_time_s.notna()]
    tsl = tsl.set_index("method").loc[GA.sort_methods(tsl.method)].reset_index()
    hits = GA.time_limit_hits(GA.load("test_k1_", "solver_log").assign(stage="TEST"))
    GA.fig_e7(path, tsl, fz["T_update_s"]["RMPC"], cfg["margin"], hits)


FIGURES = {
    8: ("Day-ahead forecasts, realizations, and 95% prediction bounds for 24 September 2017", figure_1_8),
    9: ("Empirical distribution and upper-tail exceedance of realized operating cost", figure_1_9),
    10: ("Realized cost, override rate, and expected unserved energy versus normalized robustness budget", figure_1_10),
    11: ("Joint coverage, realized cost, load shedding, and overrides with marginal and trajectory-level sets", figure_1_11),
    12: ("Mean realized operating cost versus forecast-error scale κ", figure_1_12),
    13: ("Reliability metrics versus forecast-error scale κ", figure_1_13),
    14: ("Paired method differences for different VOLL and BESS capacity", figure_1_14),
    15: ("BESS state of charge on the representative S9 compound-stress day", figure_1_15),
    16: ("Realized dispatch and unserved demand on the representative S9 compound-stress day", figure_1_16),
    17: ("Solver runtime statistics and complete-test time-limit hits", figure_1_17),
}

SECTIONS = [
    ("1.8.1", "Forecast uncertainty and empirical coverage", ["1.10"], [8]),
    ("1.8.2", "Out-of-sample economic and reliability performance", ["1.11", "1.12"], [9]),
    ("1.8.3", "Value of feedback and of robustness", ["1.13"], []),
    ("1.8.4", "Sensitivity of the confidence intervals to the resampling scheme", ["1.14"], []),
    ("1.8.5", "Historical test days", ["1.15"], []),
    ("1.8.6", "Price of robustness and choice of the budget", ["1.16"], [10]),
    ("1.8.7", "Trajectory-level calibration of the uncertainty set", ["1.17"], [11]),
    ("1.8.8", "Sensitivity to the magnitude of forecast errors", ["1.18"], [12, 13]),
    ("1.8.9", "Sensitivity to system and method parameters", ["1.19", "1.20"], [14]),
    ("1.8.10", "Stress scenarios", ["1.21", "1.22", "1.23"], [15, 16]),
    ("1.8.11", "Computational performance", ["1.24"], [17]),
]


def show_table(number: str) -> pd.DataFrame:
    cap, build, src = TABLES[number]
    df = build()
    txt = df.copy()
    txt.columns = [plain(name(c)) for c in df.columns]
    for c in txt.columns:
        txt[c] = [plain(fmt(v)) for v in txt[c]]
    print(f"\nTable {number}. {cap}\n")
    print(txt.to_string(index=False))
    print(f"(source: results/guide/{src})")
    return df


def draw_figure(number: int) -> Path:
    cap, draw = FIGURES[number]
    path = FIG / f"Figure_1.{number}.png"
    FIG.mkdir(parents=True, exist_ok=True)
    print(f"\nFig. 1.{number}. {cap}\n   {path.relative_to(ROOT)}")
    draw(path)
    return path


def write_results_page() -> None:
    out = ["# Results (Section 1.8)", "",
           "Generated by `python -m analysis.chapter_results` from `results/guide/`. Each subsection has a script "
           "`scripts/s1_8_*.py` that prints its tables and redraws its figures. Method names as in the chapter. "
           "Brackets: 95 % bootstrap intervals.", ""]
    for sec, title, tabs, figs in SECTIONS:
        out += [f"## {sec} {title}", ""]
        for t in tabs:
            cap, build, src = TABLES[t]
            out += [f"**Table {t}.** {cap}", "", table(build()), "", f"<sub>Source: `results/guide/{src}`</sub>", ""]
        for f in figs:
            out += [f"**Fig. 1.{f}.** {FIGURES[f][0]}", "", f"![Fig. 1.{f}](../results/guide/figures/Figure_1.{f}.png)", ""]
    OUT.write_text("\n".join(out))
    print("written", OUT.relative_to(ROOT))


if __name__ == "__main__":
    write_results_page()
