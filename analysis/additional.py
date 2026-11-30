"""Sections 1.8.5, 1.8.7, 1.8.9: tables and figures of the additional experiments (1.7.8) from the run logs."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import analysis.campaign as GA
import analysis.ems_results as R
import analysis.supplement as GS

B, SEED = 2000, 0
plt = GA.plt
PL = GA.PL
NAME = {"ORACLE": "PF", "DET": "DET", "DMPC": "MPC", "SO": "SO", "CVaR": "CVaR", "CC": "CCO", "DRO": "DRO",
        "RO-B": "RO", "RO-2S": "ARO", "RMPC": "RMPC"}


def label(m: str) -> str:
    # chapter label, including the variants of the additional runs: 'RO-2S|box95' -> 'ARO (box95)'
    base, _, tag = m.partition("|")
    name = GA.disp(base)
    return f"{name} ({tag})" if tag else name


def tm_of(prefix: str) -> pd.DataFrame:
    df = GA.load(prefix)
    rm = GA.load(prefix, "run_metrics")
    tm = GA.traj_metrics_ext(df, rm)
    cp = GA.load(prefix, "cost_planned")
    tm = tm.merge(cp[R.KEY + ["C_plan", "C_plan_adj"]], on=R.KEY, how="left")
    src = rm[["traj", "case_day", "case_rday"]].drop_duplicates("traj")
    return tm.merge(src, on="traj", how="left")


def solver_log(prefix: str) -> pd.DataFrame:
    # solves of the re-run (sleep-interrupted) pairs replace the original solves
    sl = GA.load(prefix, "solver_log")
    rr = GA.RERUN.get(prefix)
    f = GA.ROOT / "raw" / "solver_log" / f"{rr}.csv.gz"
    if rr and f.exists() and (GA.ROOT / "raw" / "_done" / f"{rr}.json").exists():
        new = R.read_table(f)
        hit = sl[["method", "traj"]].merge(new[["method", "traj"]].drop_duplicates(), how="left", indicator=True)
        sl = pd.concat([sl[~hit["_merge"].eq("both").to_numpy()], new], ignore_index=True)
    return sl


def solver_stats(prefix: str, methods: list[str]) -> pd.DataFrame:
    sl = solver_log(prefix)
    rows = []
    for m in methods:
        a = sl[sl.method == m]
        for kind, x in (("plan", a[a.k == 0]), ("receding", a[a.k > 0])):
            if x.empty:
                continue
            per = x.groupby("traj").solve_time_s.sum()
            tl = x.status.astype(str).str.contains("time")
            rows.append({"method": m, "kind": kind, "n_solves": len(x), "n_traj": x.traj.nunique(),
                         "median_s": x.solve_time_s.median(), "p95_s": x.solve_time_s.quantile(0.95), "max_s": x.solve_time_s.max(),
                         "time_limit_hits": int(tl.sum()), "gap_tl_median": x[tl].mip_gap.replace(np.inf, np.nan).median(),
                         "gap_tl_max": x[tl].mip_gap.replace(np.inf, np.nan).max(), "no_incumbent": int(np.isinf(x[tl].mip_gap).sum()),
                         "failed": int(x.status.astype(str).str.startswith("failed").sum()),
                         "inflated": int((x.solve_time_s > 1.2 * x.time_limit_s.astype(float)).sum()),
                         "per_traj_median_s": per.median(), "per_traj_p90_s": per.quantile(0.9), "per_traj_max_s": per.max()})
    return pd.DataFrame(rows)


def base_tm() -> pd.DataFrame:
    tm = pd.read_csv(GA.ROOT / "metrics" / "traj_metrics.csv.gz")
    return tm[(tm.scenario == "TEST") & (tm.kappa == 1.0)].copy()


def mean_ci(x: np.ndarray, W: np.ndarray | None = None) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if W is None:
        idx = np.random.default_rng(SEED).integers(0, len(x), (B, len(x)))
        v = x[idx].mean(axis=1)
    else:
        v = (W @ x) / W.sum(axis=1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def summary(tm: pd.DataFrame, m: str) -> dict:
    d = tm[tm.method == m]
    c = mean_ci(d.C_op_adj.to_numpy())
    s = mean_ci(100 * d.shed_event.astype(float).to_numpy())
    return {"method": m, "label": label(m), "N": len(d), "C_plan_adj": d.C_plan_adj.mean(), "C_op_adj": c[0],
            "C_lo": c[1], "C_hi": c[2], "CVaR95": R.cvar(d.C_op_adj.to_numpy(), 0.95), "EENS": d.ENS_kWh.mean(),
            "r_shed": s[0], "r_shed_lo": s[1], "r_shed_hi": s[2], "r_override": 100 * d.override.astype(float).mean()}


def paired(tm: pd.DataFrame, m: str, b: str, col: str, scale: float = 1.0, two_way: bool = False) -> dict:
    p = tm.pivot_table(index="traj", columns="method", values=col, aggfunc="first")[[m, b]].dropna().astype(float)
    x = scale * (p[m] - p[b]).to_numpy()
    W = None
    if two_way:
        src = tm[["traj", "case_day", "case_rday"]].drop_duplicates("traj").set_index("traj").loc[p.index]
        W = GS.weights(src.case_day.to_numpy(int), src.case_rday.to_numpy(int), "two_way", np.random.default_rng(SEED))
    mu, lo, hi = mean_ci(x, W)
    return {"method": m, "baseline": b, "metric": col, "N": len(x), "diff": mu, "lo": lo, "hi": hi, "two_way": two_way}


def part_cal() -> None:
    # Table 1.17 and Fig. 1.11
    sets = json.load(open(GA.ROOT / "config" / "revision_sets.json"))
    cov = {"marg0.50": 100 * sets["marginal_bounds_test_coverage"]["gamma0.50"],
           "marg1.00": 100 * sets["marginal_bounds_test_coverage"]["gamma1.00"],
           "box95": 100 * sets["box95"]["coverage_test"], "cum95": 100 * sets["cum95"]["coverage_test"]}
    cal = tm_of("rev_cal_").assign(scenario="TEST")
    base = base_tm()
    keep = set(cal.traj)
    rows, prs = [], []
    for fam in ("RO-B", "RO-2S", "RMPC"):
        variants = {"marg0.50": f"{fam}@G0.50", "marg1.00": f"{fam}@G1.00", "box95": f"{fam}|box95", "cum95": f"{fam}|cum95"}
        tmf = pd.concat([base[base.method.isin([variants["marg0.50"], variants["marg1.00"], "DET"]) & base.traj.isin(keep)],
                         cal[cal.method.isin([variants["box95"], variants["cum95"]])]], ignore_index=True)
        src = cal[["traj", "case_day", "case_rday"]].drop_duplicates("traj")
        tmf = tmf.drop(columns=[c for c in ("case_day", "case_rday") if c in tmf]).merge(src, on="traj", how="left")
        det_plan = tmf[tmf.method == "DET"].C_plan_adj.mean()
        for v, m in variants.items():
            r = summary(tmf, m)
            r.update(family=NAME[fam], set=v, coverage_test=cov[v], dC_plan_pct=100 * (r["C_plan_adj"] / det_plan - 1))
            rows.append(r)
            if v != "marg0.50":
                for col, sc in (("C_op_adj", 1.0), ("shed_event", 100.0), ("override", 100.0)):
                    tmf[col] = tmf[col].astype(float)
                    q = paired(tmf, m, variants["marg0.50"], col, sc, two_way=True)
                    q.update(family=NAME[fam], set=v)
                    prs.append(q)
    out = pd.DataFrame(rows)
    pr = pd.DataFrame(prs)
    out.to_csv(GA.ROOT / "metrics" / "revision_cal.csv", index=False)
    pr.to_csv(GA.ROOT / "metrics" / "revision_cal_paired.csv", index=False)
    print(out[["family", "set", "coverage_test", "C_plan_adj", "dC_plan_pct", "C_op_adj", "C_lo", "C_hi", "EENS", "r_shed",
               "r_shed_lo", "r_shed_hi", "r_override"]].round(2).to_string(index=False))
    print(pr[["family", "set", "metric", "diff", "lo", "hi"]].round(2).to_string(index=False))
    st = solver_stats("rev_cal_", [f"{f}|{v}" for f in ("RO-B", "RO-2S", "RMPC") for v in ("box95", "cum95")])
    st.to_csv(GA.ROOT / "metrics" / "revision_cal_solver.csv", index=False)
    print(st.round(3).to_string(index=False))
    fig_cal(out)


def fig_cal(out: pd.DataFrame) -> None:
    # Fig. 1.11
    sets = ["marg0.50", "marg1.00", "box95", "cum95"]
    names = {"marg0.50": "$\\gamma=0.5$", "marg1.00": "$\\gamma=1$", "box95": "box95", "cum95": "cum95"}
    fams = ["RO", "ARO", "RMPC"]
    col = {"RO": PL.STYLE["RO-B"][0], "ARO": PL.STYLE["RO-2S"][0], "RMPC": PL.STYLE["RMPC"][0]}
    mk = {"RO": PL.STYLE["RO-B"][1], "ARO": PL.STYLE["RO-2S"][1], "RMPC": PL.STYLE["RMPC"][1]}
    hatch = {"RO": "", "ARO": "////", "RMPC": "...."}
    fig, axes = plt.subplots(1, 4, figsize=(PL.TEXT_W_IN, 2.4))
    x = np.arange(len(sets))
    cov = out.drop_duplicates("set").set_index("set").coverage_test.reindex(sets)
    axes[0].bar(x, cov.values, color="#BBBBBB", width=0.6, edgecolor="k", linewidth=0.4)
    axes[0].axhline(95, color="#4D4D4D", ls="--", lw=0.8)
    axes[0].text(-0.45, 96.5, "95% target", fontsize=7, color="#4D4D4D", va="bottom")
    axes[0].set_ylabel("Joint coverage (%)")
    axes[0].set_ylim(0, 108)
    w = 0.26
    for i, f in enumerate(fams):
        d = out[out.family == f].set_index("set").reindex(sets)
        axes[1].errorbar(x + (i - 1) * w, d.C_op_adj.values, yerr=[d.C_op_adj - d.C_lo, d.C_hi - d.C_op_adj],
                         fmt=mk[f], color=col[f], ms=3.5, elinewidth=0.8, capsize=1.5, label=f)
    axes[1].set_ylabel("$C^{\\mathrm{op,adj}}$ (USD/day)")
    for ax, metric, ylab in ((axes[2], "r_shed", "$r_{\\mathrm{shed}}$ (%)"), (axes[3], "r_override", "$r_{\\mathrm{override}}$ (%)")):
        for i, f in enumerate(fams):
            d = out[out.family == f].set_index("set").reindex(sets)
            ax.bar(x + (i - 1) * w, d[metric].values, width=w, color=col[f], edgecolor="k", linewidth=0.4,
                   hatch=hatch[f], label=f)
            if metric == "r_shed":
                ax.errorbar(x + (i - 1) * w, d[metric].values, yerr=[d[metric] - d.r_shed_lo, d.r_shed_hi - d[metric]],
                            fmt="none", ecolor="#4D4D4D", elinewidth=0.6, capsize=1.5)
        ax.set_ylabel(ylab)
    for i, ax in enumerate(axes):
        ax.set_xticks(x)
        ax.set_xticklabels([names[s] for s in sets], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(sets) - 0.4)
        PL.panel(ax, i)
    h, lab = axes[2].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    GA._save_both(fig, GA.ROOT / "figures" / "Figure_1.11.png")


def part_real() -> None:
    # Table 1.15
    tm = tm_of("rev_real")
    ms = GA.sort_methods(set(tm.method))
    rows = [summary(tm, m) for m in ms]
    out = pd.DataFrame(rows)
    pairs = [("DMPC", "DET"), ("RO-2S@G0.50", "DET"), ("SO", "DET"), ("RMPC@G0.50", "DMPC"), ("RMPC@G0.50", "RO-2S@G0.50")]
    prs = []
    for m, b in pairs:
        for col, sc in (("C_op_adj", 1.0), ("shed_event", 100.0), ("override", 100.0)):
            tm[col] = tm[col].astype(float)
            prs.append(paired(tm, m, b, col, sc))
    out.to_csv(GA.ROOT / "metrics" / "revision_real.csv", index=False)
    pd.DataFrame(prs).to_csv(GA.ROOT / "metrics" / "revision_real_paired.csv", index=False)
    print(out[["label", "N", "C_op_adj", "C_lo", "C_hi", "CVaR95", "EENS", "r_shed", "r_override"]].round(2).to_string(index=False))
    print(pd.DataFrame(prs)[["method", "baseline", "metric", "diff", "lo", "hi"]].round(2).to_string(index=False))


SENS_GROUPS = {"VOLL (USD/kWh)": ("voll", {"voll=2": 2, "": 5, "voll=10": 10, "voll=20": 20}),
               "BESS energy (kWh)": ("bess", {"E=250": 250, "": 500, "E=750": 750}),
               "PCC rating (kW)": ("pcc", {"pcc=200": 200, "": 300, "pcc=400": 400})}


def part_sens() -> None:
    # Tables 1.19-1.20 and Fig. 1.14
    sens = tm_of("rev_sens_")
    keep = set(sens.traj)
    base = base_tm()
    base = base[base.traj.isin(keep)]
    src = sens[["traj", "case_day", "case_rday"]].drop_duplicates("traj")
    rows, prs = [], []
    main = ["ORACLE", "DET", "SO", "RO-2S@G0.50", "DMPC", "RMPC@G0.50"]
    for gname, (key, vals) in SENS_GROUPS.items():
        if not any(sens.method.str.endswith("|" + t).any() for t in vals if t):
            continue
        for tag, v in vals.items():
            if tag:
                d = sens[sens.method.str.endswith("|" + tag)].copy()
                if d.empty:
                    continue
                d["method"] = d.method.str.split("|").str[0]
            else:
                d = base[base.method.isin(main)].drop(columns=["case_day", "case_rday"], errors="ignore").merge(src, on="traj")
            for col in ("shed_event", "override"):
                d[col] = d[col].astype(float)
            for m in main:
                r = summary(d, m)
                r.update(group=gname, value=v)
                rows.append(r)
            for m, b, col, sc in (("DMPC", "DET", "C_op_adj", 1.0), ("RO-2S@G0.50", "DET", "shed_event", 100.0),
                                  ("RMPC@G0.50", "DMPC", "shed_event", 100.0), ("RMPC@G0.50", "DMPC", "C_op_adj", 1.0),
                                  ("RO-2S@G0.50", "DET", "C_op_adj", 1.0), ("SO", "RO-2S@G0.50", "C_op_adj", 1.0),
                                  ("SO", "RO-2S@G0.50", "shed_event", 100.0)):
                for tw in (False, True):
                    q = paired(d, m, b, col, sc, two_way=tw)
                    q.update(group=gname, value=v, base_mean=d[d.method == b][col].mean() * sc)
                    prs.append(q)
    mrows = []
    for fam, tags in (("SO", ["ns=10", "", "ns=100"]), ("CC", ["eps=0.01", "", "eps=0.1"]), ("CVaR", ["beta=0.25", "", "beta=1"]),
                      ("DRO", ["theta=x0.5", "", "theta=x2"])):
        for tag in tags:
            m = f"{fam}|{tag}" if tag else fam
            d = sens if tag else base.drop(columns=["case_day", "case_rday"], errors="ignore").merge(src, on="traj")
            d = d.copy()
            d["shed_event"] = d.shed_event.astype(float)
            d["override"] = d.override.astype(float)
            if (d.method == m).any():
                r = summary(d, m)
                r.update(family=NAME[fam], setting=tag or "base")
                if tag:
                    b0 = base[base.method == fam].drop(columns=["case_day", "case_rday"], errors="ignore").merge(src, on="traj")
                    both = pd.concat([d[d.method == m], b0], ignore_index=True)
                    for col, sc, key in (("C_op_adj", 1.0, "dC"), ("shed_event", 100.0, "dshed")):
                        both[col] = both[col].astype(float)
                        q = paired(both, m, fam, col, sc, two_way=True)
                        r.update({key: q["diff"], key + "_lo": q["lo"], key + "_hi": q["hi"]})
                mrows.append(r)
    out, pr, mo = pd.DataFrame(rows), pd.DataFrame(prs), pd.DataFrame(mrows)
    out.to_csv(GA.ROOT / "metrics" / "revision_sens.csv", index=False)
    pr.to_csv(GA.ROOT / "metrics" / "revision_sens_paired.csv", index=False)
    mo.to_csv(GA.ROOT / "metrics" / "revision_sens_methods.csv", index=False)
    print(out[["group", "value", "label", "C_op_adj", "EENS", "r_shed", "r_override"]].round(2).to_string(index=False))
    print(pr[["group", "value", "method", "baseline", "metric", "two_way", "diff", "lo", "hi", "base_mean"]].round(2).to_string(index=False))
    print(mo[["family", "setting", "C_op_adj", "CVaR95", "EENS", "r_shed", "r_override"]].round(2).to_string(index=False))
    fig_sens(pr)


def fig_sens(pr: pd.DataFrame) -> None:
    # Fig. 1.14
    from matplotlib.lines import Line2D
    panels = [("DMPC", "DET", "C_op_adj", "$\\Delta C^{\\mathrm{op,adj}}$ (USD/day)", "MPC $-$ DET"),
              ("RO-2S@G0.50", "DET", "shed_event", "$\\Delta r_{\\mathrm{shed}}$ (pp)", "ARO$_{0.50}$ $-$ DET"),
              ("RMPC@G0.50", "DMPC", "shed_event", "$\\Delta r_{\\mathrm{shed}}$ (pp)", "RMPC$_{0.50}$ $-$ MPC")]
    rows = []
    for gname, (_, vals) in SENS_GROUPS.items():
        for v in vals.values():
            if ((pr.group == gname) & (pr.value == v)).any():
                rows.append((gname, v))
    fig, axes = plt.subplots(1, 3, figsize=(PL.TEXT_W_IN, 2.5), sharey=True)
    y = np.arange(len(rows))[::-1]
    base_val = {g: vals[""] for g, (_, vals) in SENS_GROUPS.items()}
    for k, (ax, (m, b, col, xlab, title)) in enumerate(zip(axes, panels)):
        for yi, (g, v) in zip(y, rows):
            q = pr[(pr.group == g) & (pr.value == v) & (pr.method == m) & (pr.baseline == b) & (pr.metric == col)
                   & pr.two_way].iloc[0]
            base = v == base_val[g]
            ax.errorbar(q["diff"], yi, xerr=[[q["diff"] - q["lo"]], [q["hi"] - q["diff"]]], fmt="o" if base else "s",
                        color="#000000" if base else "#0072B2", mfc="#000000" if base else "white", ms=3.5,
                        elinewidth=0.8, capsize=2)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_xlabel(xlab)
        PL.panel(ax, k, title)
    sym = {"VOLL (USD/kWh)": ("$c^{VOLL}$", "USD/kWh"), "BESS energy (kWh)": ("$E_B$", "kWh")}
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{sym[g][0]} = {v:g} {sym[g][1]}" for g, v in rows])
    h = [Line2D([], [], marker="o", color="k", mfc="k", lw=0.8, ms=3.5),
         Line2D([], [], marker="s", color="#0072B2", mfc="white", lw=0.8, ms=3.5)]
    fig.legend(h, ["Base case", "Varied parameter"], ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    GA._save_both(fig, GA.ROOT / "figures" / "Figure_1.14.png")


def part_qa() -> None:
    # the structural checks of the main campaign applied to every simulated day of the additional runs
    cfg = GA.cfg_dict()
    rows = []
    for pre in ("rev_cal_", "rev_real", "rev_sens_"):
        df = GA.load(pre)
        for m, d in df.groupby("method"):
            c = R.scenario_cfg(cfg, d.scenario.iloc[0])
            if "|E=" in m:
                c = dict(c, E_B=float(m.split("|E=")[1]))
            q = R.qa_checks(d, c)
            bal = (d.P_DG + d.PV_av + d.WT_av + d.P_dis + d.P_imp) - (d.L + d.P_ch + d.P_exp + d.P_curt - d.P_DR - d.P_shed)
            rows.append({"stage": pre.rstrip("_"), "method": m, "days": d.traj.nunique(), "rows": len(d),
                         "n_failed_checks": len(q),
                         "failed": "; ".join(f"{x.check}: {x.n_rows}" for x in q.itertuples()) if len(q) else "",
                         "max_balance_residual_kW": float(bal.abs().max()),
                         "rows_with_dump": int((d.P_spill > c["tol_kW"]).sum())})
        p = R.qa_pairing(df, cfg)
        rows.append({"stage": pre.rstrip("_"), "method": "(pairing of exogenous data)", "n_failed_checks": len(p),
                     "failed": "; ".join(str(x) for x in p.to_dict("records")) if len(p) else ""})
    out = pd.DataFrame(rows)
    out.to_csv(GA.ROOT / "qa" / "qa_revision.csv", index=False)
    print(out.groupby("stage")[["days", "rows", "n_failed_checks", "rows_with_dump"]].sum().to_string())
    print("max balance residual (kW):", out.max_balance_residual_kW.max())


def part_kappa() -> None:
    # RMPC_0.50 - MPC at every error scale kappa, trajectory-level and two-way intervals (Section 1.8.8)
    tm = pd.read_csv(GA.ROOT / "metrics" / "traj_metrics.csv.gz")
    src = GA.load("test_k1_", "run_metrics")[["traj", "case_day", "case_rday"]].drop_duplicates("traj")
    rows = []
    for k in sorted(tm[tm.scenario == "TEST"].kappa.unique()):
        t = tm[(tm.scenario == "TEST") & (tm.kappa == k)].merge(src, on="traj", how="left")
        for col, sc in (("shed_event", 100.0), ("C_op_adj", 1.0), ("ENS_kWh", 1.0)):
            t[col] = t[col].astype(float)
            for tw in (False, True):
                q = paired(t, "RMPC@G0.50", "DMPC", col, sc, two_way=tw)
                q.update(kappa=k)
                rows.append(q)
    out = pd.DataFrame(rows)
    out.to_csv(GA.ROOT / "metrics" / "revision_kappa_rmpc_mpc.csv", index=False)
    print(out[["kappa", "metric", "two_way", "diff", "lo", "hi"]].round(2).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["cal", "real", "sens", "kappa", "qa", "all"])
    a = ap.parse_args()
    for p in (["kappa", "cal", "real", "sens", "qa"] if a.part == "all" else [a.part]):
        print(f"=== {p} ===")
        {"cal": part_cal, "real": part_real, "sens": part_sens, "kappa": part_kappa, "qa": part_qa}[p]()


if __name__ == "__main__":
    main()
