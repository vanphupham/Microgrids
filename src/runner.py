"""Experiment engine (not a chapter section): method registry and parallel evaluation on identical trajectories."""
from __future__ import annotations

import os
import time
import traceback
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .s1_7_1_config import load_config
from .s1_7_7_metrics import day_metrics

_BUNDLE = None


def bundle():
    global _BUNDLE
    if _BUNDLE is None:
        from .s1_7_4_scenarios import DataBundle
        _BUNDLE = DataBundle()
    return _BUNDLE


def method_specs(names: list[str] | None = None, cfg=None) -> list[dict]:
    # internal codes: M0 PF, M1 DET, M2 SO, M3a CVaR, M3b CCO, M4 RO/ARO, M5 RMPC (MPC at gamma = 0), M6 DRO
    cfg = cfg or load_config()
    u = cfg.uncertainty
    g = float(u.robust.gamma_default)
    H = float(u.rmpc.horizon_default_h)
    n = int(u.scenarios.n_design)
    reg = {
        "M0": {"method": "M0", "label": "Oracle"},
        "M1": {"method": "M1", "label": "Deterministic"},
        "M2": {"method": "M2", "label": "Stochastic", "n_design": n},
        "M3a": {"method": "M3a", "label": "CVaR", "beta": float(u.cvar.beta_default), "alpha": float(u.cvar.alpha), "n_design": n},
        "M3b": {"method": "M3b", "label": "Chance-constrained", "eps": float(u.chance_constraint.epsilon_default), "n_design": n},
        "M4": {"method": "M4", "label": "Robust", "gamma": g},
        "M5": {"method": "M5", "label": "RMPC", "gamma": g, "horizon_h": H},
        "M6": {"method": "M6", "label": "DRO", "theta": "auto", "n_design": n},
    }
    names = names or list(reg)
    return [reg[k] for k in names]


OPEN_LOOP = ("M1", "M2", "M3a", "M3b", "M4", "M6")


def _make_plan(case, ms: dict, P, seed: int):
    from .s1_5_deterministic import plan_deterministic, plan_oracle
    from .s1_5_dro import plan_dro
    from .s1_6_rmpc import RMPC
    from .s1_5_robust import plan_robust
    from .s1_5_stochastic import plan_cvar, plan_chance, plan_stochastic
    b = bundle()
    m = ms["method"]
    solver = dict(b.cfg.experiment.solver)
    if m != "M5":
        solver["time_limit_s"] = solver.get("time_limit_dayahead_s", solver["time_limit_s"])
    t0 = time.perf_counter()
    sched = None
    if m == "M0":
        ctrl, sched, _ = plan_oracle(case, b, P, solver)
    elif m == "M1":
        ctrl, sched = plan_deterministic(case, b, P, solver)
    elif m == "M2":
        ctrl, sched = plan_stochastic(case, b, P, ms.get("n_design", 30), seed, solver)
    elif m == "M3a":
        ctrl, sched = plan_cvar(case, b, P, ms.get("beta", 0.5), ms.get("alpha", 0.95), ms.get("n_design", 30), seed, solver)
    elif m == "M3b":
        ctrl, sched = plan_chance(case, b, P, ms.get("eps", 0.05), ms.get("n_design", 30), seed, solver)
    elif m == "M4":
        ctrl, sched = plan_robust(case, b, P, ms.get("gamma", 0.5), ms.get("horizon_dependent", True),
                                  ms.get("price_robust", bool(b.cfg.uncertainty.robust.price_uncertainty)), solver,
                                  ldr=ms.get("ldr", True), bound_scale=ms.get("bound_scale", 1.0),
                                  gamma_prefix=ms.get("gamma_prefix"))
    elif m == "M5":
        ctrl = RMPC(case, b, P, ms.get("horizon_h", 24.0), ms.get("gamma", 0.5), ms.get("horizon_dependent", True),
                    ms.get("price_robust", bool(b.cfg.uncertainty.robust.price_uncertainty)), solver,
                    bound_scale=ms.get("bound_scale", 1.0), gamma_prefix=ms.get("gamma_prefix"))
    elif m == "M6":
        theta = ms.get("theta", "auto")
        if theta == "auto":
            theta = dro_theta()
        ctrl, sched = plan_dro(case, b, P, float(theta), ms.get("n_design", 30), seed, solver)
    else:
        raise KeyError(m)
    return sched, ctrl, time.perf_counter() - t0


def _simulate(case, ms: dict, P, sched, ctrl, plan_time: float, keep_series: bool):
    from .s1_7_6_realtime_controller import OpenLoop, simulate_day
    m = ms["method"]
    if m in OPEN_LOOP:
        ctrl = OpenLoop(sched, case.f_da)
    r = simulate_day(case, ctrl, P, ms["label"])
    met = day_metrics(r, P, plan_time=None if m == "M5" else (sched.runtime if sched is not None else plan_time))
    if sched is not None:
        from .s1_4_milp_core import nominal_plan_cost
        met.update(model_nvars=sched.nvars, model_nbin=sched.nbin, model_ncons=sched.ncons, plan_wall=plan_time,
                   mipgap=sched.mipgap, plan_time_limit=int(sched.info.get("hit_time_limit", False)))
        buy, sell = (case.buy, case.sell) if m == "M0" else (case.f_da["buy"], case.f_da["sell"])
        met["plan_nominal_cost"] = nominal_plan_cost(sched, buy, sell, P)
    elif m == "M5":
        met["plan_nominal_cost"] = getattr(ctrl, "first_plan_nominal", float("nan"))
    series = None
    if keep_series:
        series = {k: v.copy() for k, v in r.arrays.items()}
        series.update({f"ev_{k}": v.copy() for k, v in r.events.items()})
        series.update({"buy": case.buy, "sell": case.sell, "grid_avail": case.grid, "pv": case.pv, "wind": case.wind,
                       "f_load": case.f_da["load"], "f_pv": case.f_da["pv"], "f_wind": case.f_da["wind"],
                       "f_buy": case.f_da["buy"], "f_sell": case.f_da["sell"], "day": case.day,
                       "bess_E": r.B.E, "bess_eta_c": r.B.eta_c, "bess_eta_d": r.B.eta_d})
        if sched is not None:
            series.update({"plan_soc": sched.soc[1:], "plan_pdg": sched.pdg, "plan_pb": sched.pdis - sched.pch,
                           "plan_grid": sched.pimp - sched.pexp, "plan_u": sched.u})
            if sched.alpha is not None:
                series.update({f"alpha_{k}": v for k, v in sched.alpha.items()})
    return met, series


def _plan_and_simulate(case, ms: dict, P, seed: int, keep_series: bool):
    sched, ctrl, tp = _make_plan(case, ms, P, seed)
    return _simulate(case, ms, P, sched, ctrl, tp, keep_series)


_THETA = None


def dro_theta() -> float:
    global _THETA
    if _THETA is None:
        _THETA = bundle().dro_radius(seed=1, n_design=int(bundle().cfg.uncertainty.scenarios.n_design))
    return _THETA


def build_case(cs: dict):
    b = bundle()
    k = cs["kind"]
    if k == "mc":
        return b.mc_case(cs["day"], cs["rday"], cs.get("island"), cs.get("scale", 1.0), label=cs.get("label", ""))
    if k == "stress":
        return b.stress_case(cs["name"], cs["day"], cs.get("seed", 0))
    if k == "real":
        grid = np.ones(96)
        if cs.get("island"):
            grid[cs["island"][0]:cs["island"][1]] = 0
        return b.real_case(cs["day"], grid=grid)
    raise KeyError(k)


def announced_island(cs: dict):
    # islanding window announced at 00:00; day-ahead plans are shared by trajectories with the same day and window
    if cs["kind"] == "stress":
        sc = bundle().cfg.scenarios[cs["name"]]
        w = sc.get("island_window")
        return tuple(w) if w else None
    isl = cs.get("island")
    return tuple(isl) if isl else None


def _tag(met: dict, cs: dict, ms: dict, param_overrides: dict | None) -> dict:
    met.update({f"case_{k}": v for k, v in cs.items() if k not in ("label",)})
    met.update({"method": ms["label"], "method_id": ms["method"]})
    for k, v in ms.items():
        if k not in ("method", "label"):
            met[f"m_{k}"] = v
    if param_overrides:
        met.update({f"p_{k}": v for k, v in param_overrides.items()})
    met["error"] = ""
    return met


def run_group(css: list[dict], ms: dict, param_overrides: dict | None = None, keep: set | None = None):
    b = bundle()
    P = b.P if not param_overrides else replace(b.P, **param_overrides)
    out = []
    try:
        sched, ctrl, tp = _make_plan(build_case(css[0]), ms, P, int(css[0].get("seed", 1)))
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        return [({"method": ms["label"], "method_id": ms["method"], **{f"case_{k}": v for k, v in cs.items()},
                  "error": msg, "trace": traceback.format_exc()[-800:]}, None) for cs in css]
    for cs in css:
        try:
            case = build_case(cs)
            met, ser = _simulate(case, ms, P, sched, ctrl, tp, bool(keep and cs.get("traj") in keep))
            met["plan_shared_by"] = len(css)
            out.append((_tag(met, cs, ms, param_overrides), ser))
        except Exception as exc:
            out.append(({"method": ms["label"], "method_id": ms["method"], **{f"case_{k}": v for k, v in cs.items()},
                         "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-800:]}, None))
    return out


def run_task(cs: dict, ms: dict, param_overrides: dict | None = None, keep_series: bool = False):
    b = bundle()
    P = b.P if not param_overrides else replace(b.P, **param_overrides)
    try:
        case = build_case(cs)
        met, series = _plan_and_simulate(case, ms, P, int(cs.get("seed", 1)), keep_series)
        return _tag(met, cs, ms, param_overrides), series
    except Exception as exc:
        return {"method": ms["label"], "method_id": ms["method"], **{f"case_{k}": v for k, v in cs.items()},
                "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-800:]}, None


def run_grid(cases: list[dict], methods: list[dict], workers: int | None = None, param_overrides: dict | None = None,
             keep_series_for: set | None = None, verbose: int = 0, backend: str = "loky") -> tuple[pd.DataFrame, dict]:
    workers = workers or int(load_config().experiment.parallel.workers)
    cases = [dict(cs, traj=cs.get("traj", i)) for i, cs in enumerate(cases)]
    keep = keep_series_for or set()
    jobs = []
    for ms in methods:
        if ms["method"] in OPEN_LOOP:
            groups: dict = {}
            for cs in cases:
                key = (cs["day"], announced_island(cs), int(cs.get("seed", 1)) if ms["method"] in ("M2", "M3a", "M3b", "M6") else 0)
                groups.setdefault(key, []).append(cs)
            rank = 1 if ms["method"] in ("M2", "M3a", "M3b", "M6") else 2
            for css in groups.values():
                jobs.append((rank, "group", (css, ms)))
        else:
            rank = 0 if ms["method"] == "M5" else 3
            for cs in cases:
                jobs.append((rank, "task", (cs, ms)))
    jobs.sort(key=lambda j: j[0])

    def call(kind, payload):
        if kind == "group":
            css, ms = payload
            return delayed(run_group)(css, ms, param_overrides, keep)
        cs, ms = payload
        return delayed(run_task)(cs, ms, param_overrides, cs["traj"] in keep)

    if workers == 1:
        results = [run_group(p[0], p[1], param_overrides, keep) if k == "group"
                   else run_task(p[0], p[1], param_overrides, p[0]["traj"] in keep) for _, k, p in jobs]
    else:
        results = Parallel(n_jobs=workers, backend=backend, verbose=verbose, batch_size=1)(call(k, p) for _, k, p in jobs)
    rows, series = [], {}
    for (_, kind, payload), res in zip(jobs, results):
        items = res if kind == "group" else [res]
        css = payload[0] if kind == "group" else [payload[0]]
        ms = payload[1]
        for cs, (met, ser) in zip(css, items):
            rows.append(met)
            if ser is not None:
                series[(cs["traj"], ms["label"])] = ser
    df = pd.DataFrame(rows)
    if "case_traj" in df:
        df["traj"] = df["case_traj"]
    return df, series


def set_threads_env():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
