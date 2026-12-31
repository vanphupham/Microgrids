"""Experiment engine of Section 1.8: strategies, planning, and simulation of one trajectory."""
from __future__ import annotations

import json
import traceback

import numpy as np

from .s1_5_deterministic import plan_deterministic, plan_oracle
from .s1_5_robust import plan_robust
from .s1_5_stochastic import plan_stochastic
from .s1_6_rmpc import RMPC
from .s1_8_config import CONFIG_DIR, RESULTS_DIR
from .s1_8_metrics import day_metrics
from .s1_8_realtime_controller import OpenLoop, simulate_day

DAY_AHEAD = ("DET", "SO", "RO", "ARO")
_BUNDLE = None
_SETS: dict = {}


def bundle():
    global _BUNDLE
    if _BUNDLE is None:
        from .s1_8_scenarios import DataBundle
        _BUNDLE = DataBundle()
    return _BUNDLE


def strategy(name: str, gamma: float | None = None, **options) -> dict:
    # options: P (parameter overrides), elastic, set (name of a trajectory-level set), rtc ("full" or "minimal")
    label = name if gamma is None else f"{name}_{gamma:.2f}"
    return {"name": name, "gamma": gamma, "label": label, **options}


def uncertainty_sets() -> dict:
    if not _SETS:
        with open(RESULTS_DIR / "uncertainty_sets.json") as fh:
            _SETS.update(json.load(fh)["sets"])
    return _SETS


def _robust_options(ms: dict) -> dict:
    out = {"gamma": ms["gamma"] or 0.0, "elastic": ms.get("elastic", False)}
    if ms.get("set"):
        e = uncertainty_sets()[ms["set"]]
        out["bound_scale"] = e["bound_scale"]
        if e["kind"] in ("box", "bonferroni"):
            out["gamma"] = 1.0  # every lead time at its (scaled) bound
        elif e["kind"] == "dynamic":
            out["soc_set"] = {"kind": "dynamic", "phi": float(e["phi"]), "sigma": np.asarray(e["sigma"], float),
                              "u_max": float(e["u_max"]), "budget": float(e["budget"])}
        elif e["kind"] == "ellipsoid":
            out["soc_set"] = {"kind": "ellipsoid", "F": np.asarray(e["factor"], float), "d": np.asarray(e["diag"], float),
                              "rho": float(e["rho"])}
    return out


def make_controller(case, ms: dict, P, seed: int = 1):
    b = bundle()
    solver = dict(b.cfg.experiment.solver)
    name = ms["name"]
    if name in ("MPC", "RMPC"):
        return RMPC(case, b, P, solver=solver, **_robust_options(ms)), None
    solver["time_limit_s"] = solver["time_limit_dayahead_s"]
    if name == "PF":
        return plan_oracle(case, b, P, solver)[:2]
    if name == "DET":
        return plan_deterministic(case, b, P, solver)
    if name == "SO":
        return plan_stochastic(case, b, P, int(b.cfg.uncertainty.scenarios.n_design), seed, solver)
    try:
        return plan_robust(case, b, P, solver=solver, ldr=name == "ARO", **_robust_options(ms))
    except RuntimeError:  # no feasible robust plan: the deterministic plan is used
        return plan_deterministic(case, b, P, solver)


def _group_key(tr: dict, ms: dict):
    # day-ahead plans are shared by the trajectories with the same forecast day and announced islanding window
    isl, n = tr["island"], tr.get("notice")
    hidden = isl is not None and n is not None and isl[0] - n > 0
    return tr["day"], None if hidden else isl


def group(trajectories: list[dict], ms: dict) -> list[list[dict]]:
    if ms["name"] not in DAY_AHEAD:
        return [[t] for t in trajectories]
    out: dict = {}
    for t in trajectories:
        out.setdefault(_group_key(t, ms), []).append(t)
    return list(out.values())


def simulate(trs: list[dict], ms: dict) -> list[dict]:
    """One row per trajectory; the trajectories of a day-ahead strategy share one plan."""
    b = bundle()
    P = b.P.with_(**ms["P"]) if ms.get("P") else b.P
    rows, plan = [], None
    for tr in trs:
        row = {"strategy": ms["label"], "trajectory": tr["id"], "forecast_day": tr["day"], "error_day": tr["rday"],
               "islanding": tr["island"] is not None}
        try:
            case = b.mc_case(tr["day"], tr["rday"], tr["island"], tr.get("kappa", 1.0), notice_steps=tr.get("notice"))
            if plan is None:
                ctrl, plan = make_controller(case, ms, P, tr["seed"])
            else:
                ctrl = OpenLoop(plan, case.f_da)
            m = day_metrics(simulate_day(case, ctrl, P, ms["label"], rtc=ms.get("rtc", "full")), P)
            rows.append({**row, "cost": m["cost"], "ens_kwh": m["ens_kwh"], "override": m["override_steps"] > 0,
                         "override_kwh": m["override_kwh"], "time_limit_hits": m.get("time_limit_hits", 0), "error": ""})
        except Exception as exc:
            rows.append({**row, "error": f"{type(exc).__name__}: {exc} {traceback.format_exc()[-300:]}"})
    return rows


def budgets() -> dict:
    import yaml
    with open(CONFIG_DIR / "budgets.yaml") as fh:
        return yaml.safe_load(fh)
