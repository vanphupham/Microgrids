"""Reader API (not a chapter section): simulate one day, compare methods, evaluate them on the test trajectories."""
from __future__ import annotations

import re
from typing import Callable, Iterable

import numpy as np
import pandas as pd

METHODS = {
    "ORACLE": "hindsight MILP on the realized data (reference only, not deployable)",
    "DET": "deterministic day-ahead schedule from point forecasts",
    "DMPC": "deterministic MPC: re-solved every 15 min with rolling forecasts (Gamma = 0)",
    "SO": "two-stage stochastic EMS, 30 design scenarios, affine recourse",
    "CVaR": "mean-CVaR EMS (beta = 0.5, alpha = 0.95)",
    "CC": "chance constraints on the SOC limits (eps = 0.05), CVaR approximation",
    "DRO": "Wasserstein distributionally robust EMS over the design scenarios",
    "RO-B@G": "static budgeted robust schedule, fixed default recourse",
    "RO-2S@G": "two-stage budgeted robust schedule with affine participation-factor recourse",
    "RMPC@G": "the RO-2S model re-solved every 15 min (robust MPC)",
}
SCENARIOS = ("REAL", "S1", "S2", "S3", "S4", "S4b", "S5", "S6", "S7", "S8", "S9", "S10")
Planner = Callable[..., object]


def _b():
    from src.runner import bundle
    return bundle()


def list_methods() -> pd.DataFrame:
    """Method codes with a one-line description."""
    return pd.DataFrame({"code": list(METHODS), "description": list(METHODS.values())})


def method_spec(code: str) -> dict:
    """'RMPC@0.5' -> engine spec; also accepts the result-table spelling 'RMPC@G0.50'."""
    from scripts.s1_7_7_run_campaign import mspec
    mt = re.fullmatch(r"(ORACLE|DET|DMPC|SO|CVaR|CC|DRO|RO-B|RO-2S|RMPC)(?:@G?([0-9.]+))?", code.strip())
    if not mt:
        raise ValueError(f"unknown method '{code}'. Known: {', '.join(METHODS)} (e.g. RO-2S@0.5)")
    base, g = mt.group(1), mt.group(2)
    if base in ("RO-B", "RO-2S", "RMPC"):
        if g is None:
            raise ValueError(f"{base} needs a budget, e.g. {base}@0.5 (fraction of the horizon, 0..1)")
        g = float(g)
        if not 0 <= g <= 1:
            raise ValueError("the budget G is a fraction of the horizon length and must lie in [0, 1]")
        return mspec(base, g)
    if g is not None:
        raise ValueError(f"{base} has no budget")
    return mspec(base)


def day_index(date: str) -> int:
    """Index of a calendar day in the dataset (2015-01-01 = 0)."""
    b = _b()
    d = (pd.Timestamp(date).normalize() - b.ts.index[0].normalize()).days
    if not 8 <= d < b.n_days:
        raise ValueError(f"{date} is outside the usable range {b.ts.index[8 * 96].date()} .. {b.ts.index[-1].date()}")
    return int(d)


def day_date(day: int) -> str:
    return str(_b().ts.index[96 * int(day)].date())


def test_days() -> list[str]:
    """Calendar dates of the out-of-sample test period."""
    return [day_date(d) for d in _b().test_days]


def case(scenario: str = "REAL", date: str = "2017-09-05", island: tuple[int, int] | None = None) -> dict:
    """A one-day case."""
    d = day_index(date)
    if scenario == "REAL":
        return {"kind": "real", "day": d, "island": island, "seed": 1, "traj": d, "scenario": "REAL"}
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if island is not None:
        raise ValueError("islanding windows of stress cases are fixed by the scenario definition")
    return {"kind": "stress", "name": scenario, "day": d, "seed": 1, "traj": d}


def test_trajectories(n: int = 50, seed: int = 1, kappa: float = 1.0, pool: str = "test") -> list[dict]:
    """Out-of-sample Monte Carlo trajectories of Section 1.7.4 (seed 1 = the chapter's test set)."""
    from scripts.s1_7_7_run_campaign import mc_cases
    scen = "TEST" if pool == "test" else "VAL"
    base = seed * 100000 if pool == "test" else 0
    return mc_cases(seed, n, pool, scen, base, scale=kappa)


def _label(method) -> str:
    return method if isinstance(method, str) else getattr(method, "__name__", "custom")


def _run(cs: dict, method):
    import scripts.s1_7_7_run_campaign as G
    if isinstance(method, str):
        ms = method_spec(method)
        out = G.run_job([cs], ms, lambda c: c.get("name") or c.get("scenario", "TEST"), lambda c: float(c.get("scale", 1.0)))
        ok = [x for kind, x in out if kind == "ok"]
        if not ok:
            err = [x for kind, x in out if kind == "error"]
            raise RuntimeError(err[0]["error"] if err else "simulation failed")
        key, disp, plan, met, _ = ok[0]
        met = {**met, "C_plan": plan["C_plan"]}
    else:
        from src.s1_7_7_metrics import day_metrics
        from src.runner import build_case
        from src.s1_7_6_realtime_controller import OpenLoop, simulate_day
        b = _b()
        c = build_case(cs)
        out = method(c, b, b.P)
        sched, fc_used = out if isinstance(out, tuple) else (out, c.f_da)
        r = simulate_day(c, OpenLoop(sched, fc_used), b.P, _label(method))
        met = day_metrics(r, b.P, plan_time=getattr(sched, "runtime", np.nan))
        disp = G._dispatch(r, c, b.P)
        key = {"method": _label(method), "traj": int(cs["traj"])}
    d = pd.DataFrame(disp)
    d.insert(0, "method", _label(method))
    return met, d


def _tidy(met: dict, label: str, cs: dict) -> dict:
    return {"method": label, "traj": int(cs["traj"]), "kappa": float(cs.get("scale", 1.0)),
            "date": day_date(int(cs["day"])), "cost_usd": met["cost"], "cost_raw_usd": met["cost_raw"],
            "ens_kwh": met["ens_kwh"], "shed_day": bool(met["shed_event"]), "override_day": bool(met["viol_policy"]),
            "soc_min": met["soc_min"], "soc_final": met["soc_final"], "throughput_kwh": met["bess_throughput_kwh"],
            "curtailed_kwh": met["curt_kwh"]}


def simulate(cs: dict, method) -> tuple[dict, pd.DataFrame]:
    """One day with one method. Returns (summary dict, 15-min dispatch table in the guide's dispatch_long format)."""
    met, d = _run(cs, method)
    return _tidy(met, _label(method), cs), d


def compare(cs: dict, methods: Iterable) -> tuple[pd.DataFrame, dict]:
    """Same day, several methods. Returns (summary table, {method: dispatch table})."""
    rows, disp = [], {}
    for m in methods:
        s, d = simulate(cs, m)
        rows.append(s)
        disp[_label(m)] = d
    return pd.DataFrame(rows).drop(columns=["traj", "kappa"]), disp


def evaluate(methods: Iterable, n: int = 50, kappa: float = 1.0, seed: int = 1, workers: int = 4,
             cases: list[dict] | None = None) -> pd.DataFrame:
    """Evaluate methods on the same n out-of-sample trajectories (paired comparison)."""
    from joblib import Parallel, delayed
    cases = cases or test_trajectories(n, seed, kappa)
    methods = list(methods)
    jobs = [(cs, m) for m in methods for cs in cases]
    res = Parallel(n_jobs=workers, backend="loky")(delayed(_run)(cs, m) for cs, m in jobs) if workers > 1 else \
        [_run(cs, m) for cs, m in jobs]
    return pd.DataFrame([_tidy(met, _label(m), cs) for (cs, m), (met, _) in zip(jobs, res)])


def _boot(x: np.ndarray, B: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(df: pd.DataFrame, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean cost with a 95% bootstrap CI, EENS, share of days with shedding and with real-time overrides."""
    rows = []
    for m, d in df.groupby("method", sort=False):
        lo, hi = _boot(d.cost_usd.to_numpy(), B, seed)
        rows.append({"method": m, "N": len(d), "cost_usd": d.cost_usd.mean(), "cost_ci95": f"[{lo:.1f}, {hi:.1f}]",
                     "EENS_kwh": d.ens_kwh.mean(), "r_shed_%": 100 * d.shed_day.mean(),
                     "r_override_%": 100 * d.override_day.mean(), "soc_final": d.soc_final.mean()})
    return pd.DataFrame(rows).round(3)


def paired(df: pd.DataFrame, method: str, baseline: str, col: str = "cost_usd", B: int = 2000, seed: int = 0) -> dict:
    """Paired difference method - baseline on identical trajectories, with a 95% bootstrap CI."""
    p = df.pivot_table(index=["traj", "kappa"], columns="method", values=col, aggfunc="first")
    d = (p[method].astype(float) - p[baseline].astype(float)).dropna().to_numpy()
    lo, hi = _boot(d, B, seed)
    base = p[baseline].astype(float).mean()
    return {"method": method, "baseline": baseline, "metric": col, "n_pairs": len(d), "mean_diff": float(d.mean()),
            "ci95": (lo, hi), "rel_%": float(100 * d.mean() / base) if base else float("nan"),
            "ci_excludes_0": bool(lo > 0 or hi < 0)}


def plot_day(dispatch: dict, path: str = "day") -> list[str]:
    """Small multiples of the 15-min dispatch and the SOC for the methods of compare() (style of Figs. 1.15-1.16)."""
    import analysis.campaign as ga
    long = pd.concat(dispatch.values(), ignore_index=True)
    methods = list(dispatch)
    stem = str(path)
    for ext in (".png", ".pdf"):
        stem = stem[:-len(ext)] if stem.endswith(ext) else stem
    P = _b().P
    ga.fig_e5_grid(long, methods, stem + "_dispatch.pdf", P.soc_min, P.soc_max)
    ga.fig_e5_soc(long, methods, stem + "_soc.pdf", P.soc_min, P.soc_max)
    return [stem + "_dispatch.png", stem + "_soc.png"]
