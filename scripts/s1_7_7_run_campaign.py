"""Sections 1.7.4-1.7.7: simulations of the main campaign (stages freeze, val, select, test, stress, kappa, secondary, timing)."""
from __future__ import annotations

import argparse
import datetime as dt_
import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runner import OPEN_LOOP, _make_plan, announced_island, build_case, bundle, method_specs
from src.s1_7_1_config import CONFIG_DIR, RESULTS_DIR
from src.s1_7_7_metrics import POLICY_EVENTS, day_metrics, reserve_up

GUIDE = RESULTS_DIR / "guide"
RAW = GUIDE / "raw"
CFG_DIR = GUIDE / "config"
TABLES = ("dispatch_long", "cost_planned", "solver_log", "run_metrics")

GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
KAPPAS = [0.5, 1.0, 1.5, 2.0, 3.0]
N_TEST, TEST_SEED = 1000, 1
N_VAL, VAL_SEED = 200, 11
N_TIMING = 30
FAMILIES = ("RO-B", "RO-2S", "RMPC")
MAIN_FIXED = ("ORACLE", "DET", "DMPC", "SO", "CVaR", "CC", "DRO")
STATUS = {2: "optimal", 9: "time_limit", 13: "suboptimal"}
SECONDARY_GAMMA = 0.5


def mspec(code: str, gamma: float | None = None) -> dict:
    # method codes of the results -> engine specs; chapter names: ORACLE = PF, DMPC = MPC, CC = CCO, RO-B = RO, RO-2S = ARO
    reg = {m["method"]: m for m in method_specs()}
    if code == "ORACLE":
        return dict(reg["M0"], label="ORACLE")
    if code == "DET":
        return dict(reg["M1"], label="DET")
    if code == "SO":
        return dict(reg["M2"], label="SO")
    if code == "CVaR":
        return dict(reg["M3a"], label="CVaR")
    if code == "CC":
        return dict(reg["M3b"], label="CC")
    if code == "DRO":
        return dict(reg["M6"], label="DRO")
    if code == "DMPC":
        return dict(reg["M5"], label="DMPC", gamma=0.0)
    if code == "RO-B":
        return dict(reg["M4"], label=f"RO-B@G{gamma:.2f}", gamma=float(gamma), ldr=False)
    if code == "RO-2S":
        return dict(reg["M4"], label=f"RO-2S@G{gamma:.2f}", gamma=float(gamma), ldr=True)
    if code == "RMPC":
        if gamma == 0:
            return mspec("DMPC")
        return dict(reg["M5"], label=f"RMPC@G{gamma:.2f}", gamma=float(gamma))
    raise KeyError(code)


def gamma_star() -> dict:
    with open(CFG_DIR / "gamma_star.json") as fh:
        return json.load(fh)["gamma_star"]


def main_methods() -> list[dict]:
    gs = gamma_star()
    return [mspec(c) for c in MAIN_FIXED] + [mspec(f, gs[f]) for f in FAMILIES if not (f == "RMPC" and gs[f] == 0)]


def _status(code) -> str:
    try:
        code = int(code)
    except (TypeError, ValueError):
        return "failed"
    return STATUS.get(code, f"failed_{code}")


def _plan(case, ms, P, seed):
    # registered fallback: a failed day-ahead plan (e.g. no robust RO plan) is replaced by the DET plan
    rows = []
    try:
        sched, ctrl, tp = _make_plan(case, ms, P, seed)
        return sched, ctrl, tp, False, rows
    except RuntimeError as exc:
        mt = re.search(r"status (\d+)", str(exc))
        rows.append({"k": 0, "solve_time_s": np.nan, "status": f"failed_{mt.group(1) if mt else 'x'}", "mip_gap": np.nan,
                     "n_int": np.nan, "n_cont": np.nan, "fallback_used": False})
        if ms["method"] in ("M0", "M5"):
            raise
        sched, ctrl, tp = _make_plan(case, mspec("DET"), P, seed)
        return sched, ctrl, tp, True, rows


def _dispatch(r, case, P) -> dict:
    a, c, ev = r.arrays, r.costs, r.events
    pb, G = a["pb"], a["grid"]
    s = {**a, "grid_avail": case.grid, "bess_E": r.B.E, "bess_eta_d": r.B.eta_d}
    pol = np.zeros(len(pb), bool)
    for e in POLICY_EVENTS:
        pol |= ev[e]
    return {
        "t": np.arange(len(pb)), "P_DG": a["pdg"], "u_DG": a["u"], "P_ch": np.maximum(-pb, 0.0), "P_dis": np.maximum(pb, 0.0),
        "P_imp": np.maximum(G, 0.0), "P_exp": np.maximum(-G, 0.0), "P_DR": a["drdn"] - a["drup"],
        "P_curt": a["curt"], "P_shed": a["shed"], "P_spill": a["spill"], "SOC": a["soc"], "SOC_next": a["soc_next"],
        "PV_av": case.pv, "WT_av": case.wind, "L": case.load, "lam_buy": case.buy, "lam_sell": case.sell, "a_grid": case.grid,
        "C_DG": c["dg"], "C_grid": c["grid"], "C_BESS": c["deg"], "C_DR": c["dr"], "C_curt": c["curt"], "C_shed": c["shed"],
        "C_spill": c["spill"], "R_avail": reserve_up(s, P), "rtc_override": pol.astype(int), "shed_emergency": ev["shed"].astype(int),
    }


def _one(case, cs, ms, P, sched, ctrl, tp, fallback, scen, kappa):
    from src.s1_7_6_inputs import oracle_params
    from src.s1_4_milp_core import plan_cost_parts
    from src.s1_7_6_realtime_controller import OpenLoop, simulate_day
    m = ms["method"]
    if m in OPEN_LOOP:
        ctrl = OpenLoop(sched, case.f_da)
    r = simulate_day(case, ctrl, P, ms["label"])
    met = day_metrics(r, P, plan_time=None if m == "M5" else sched.runtime)
    key = {"method": ms["label"], "scenario": scen, "kappa": float(kappa), "traj": int(cs["traj"])}
    if m == "M5":
        s, buy, sell = ctrl.first_plan if ctrl.first_plan else (None, None, None)
        src, Pp = "RMPC solve at 00:00 (24-h horizon)", P
    elif m == "M0":
        s, buy, sell, src, Pp = sched, case.buy, case.sell, "hindsight plan (actual data, true BESS)", oracle_params(case, P)
    else:
        s, buy, sell = sched, case.f_da["buy"], case.f_da["sell"]
        src, Pp = ("DET fallback plan" if fallback else "day-ahead plan at 00:00"), P
    c_plan, c_term = plan_cost_parts(s, buy, sell, Pp) if s is not None else (np.nan, np.nan)
    plan = {**key, "C_plan": c_plan, "C_plan_term": c_term, "C_plan_adj": c_plan + c_term, "plan_source": src,
            "fallback_plan": bool(fallback)}
    met.update(key, plant_E=r.B.E, plant_eta_c=r.B.eta_c, plant_eta_d=r.B.eta_d, fallback_plan=bool(fallback),
               case_day=int(case.day), case_rday=cs.get("rday", np.nan), case_island=str(cs.get("island")), error="")
    solves = []
    if m == "M5":
        for x in r.solve_log:
            solves.append({**key, "k": x["k"], "solve_time_s": x["solve_time_s"], "status": _status(x["status"]),
                           "mip_gap": x["mip_gap"], "n_int": x["nbin"], "n_cont": x["nvars"] - x["nbin"],
                           "fallback_used": bool(x["failed"]), "n_traj_sharing": 1, "time_limit_s": 30.0})
    return key, _dispatch(r, case, P), plan, met, solves


def _plan_row(key, sched, fallback, shared, m):
    return {**key, "k": 0, "solve_time_s": sched.runtime, "status": _status(sched.status), "mip_gap": sched.mipgap,
            "n_int": sched.nbin, "n_cont": sched.nvars - sched.nbin, "fallback_used": bool(fallback),
            "n_traj_sharing": shared, "time_limit_s": 30.0 if m == "M5" else 300.0}


def run_job(css: list[dict], ms: dict, scen_of, kappa_of) -> list:
    # one job: a day-ahead plan shared by its trajectories, or one MPC/RMPC/PF trajectory
    b = bundle()
    P = b.P.with_(**ms["P_override"]) if ms.get("P_override") else b.P
    out = []
    try:
        case0 = build_case(css[0])
        sched, ctrl, tp, fb, pre = _plan(case0, ms, P, int(css[0].get("seed", 1)))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        return [("error", {"method": ms["label"], "scenario": scen_of(cs), "kappa": kappa_of(cs), "traj": int(cs["traj"]),
                           "error": err, "trace": traceback.format_exc()[-600:]}) for cs in css]
    solves = []
    key0 = {"method": ms["label"], "scenario": scen_of(css[0]), "kappa": kappa_of(css[0]), "traj": int(css[0]["traj"])}
    for p in pre:
        solves.append({**key0, **p, "n_traj_sharing": len(css), "time_limit_s": 300.0})
    if ms["method"] != "M5":
        solves.append(_plan_row(key0, sched, fb, len(css), ms["method"]))
    for i, cs in enumerate(css):
        try:
            case = case0 if i == 0 else build_case(cs)
            if ms["method"] == "M5" and i > 0:
                sched, ctrl, tp, fb, _ = _plan(case, ms, P, int(cs.get("seed", 1)))
            out.append(("ok", _one(case, cs, ms, P, sched, ctrl, tp, fb, scen_of(cs), kappa_of(cs))))
        except Exception as exc:
            out.append(("error", {"method": ms["label"], "scenario": scen_of(cs), "kappa": kappa_of(cs), "traj": int(cs["traj"]),
                                  "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-600:]}))
    if solves:
        out.append(("solves", solves))
    return out


def _jobs(cases: list[dict], methods: list[dict]) -> list:
    jobs = []
    for ms in methods:
        if ms["method"] in OPEN_LOOP:
            groups: dict = {}
            for cs in cases:
                key = (cs["day"], announced_island(cs), cs.get("name"),
                       int(cs.get("seed", 1)) if ms["method"] in ("M2", "M3a", "M3b", "M6") else 0)
                groups.setdefault(key, []).append(cs)
            jobs += [(2, css, ms) for css in groups.values()]
        else:
            jobs += [(0 if ms["method"] == "M5" and ms.get("gamma", 0) > 0 else 1, [cs], ms) for cs in cases]
    jobs.sort(key=lambda j: j[0])
    return jobs


def _fmt(df: pd.DataFrame, path) -> None:
    tmp = path.with_name(path.name + ".part")
    df.to_csv(tmp, index=False, float_format="%.12g", compression="gzip" if path.name.endswith(".gz") else None)
    tmp.replace(path)


def run_shard(name: str, cases: list[dict], methods: list[dict], workers: int, note: str = "") -> None:
    done = RAW / "_done" / f"{name}.json"
    if done.exists():
        print(f"[{name}] already done, skipped", flush=True)
        return
    for t in TABLES:
        (RAW / t).mkdir(parents=True, exist_ok=True)
    done.parent.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(cases, methods)
    print(f"[{name}] {len(cases)} cases x {len(methods)} methods = {len(jobs)} jobs, workers={workers}", flush=True)
    _execute(name, jobs, workers, note, n_traj=len({c["traj"] for c in cases}), labels=[m["label"] for m in methods],
             n_cases=len(cases))


def run_pairs(name: str, pairs: list[tuple[dict, dict]], workers: int, note: str = "") -> None:
    done = RAW / "_done" / f"{name}.json"
    if done.exists():
        print(f"[{name}] already done, skipped", flush=True)
        return
    for t in TABLES:
        (RAW / t).mkdir(parents=True, exist_ok=True)
    done.parent.mkdir(parents=True, exist_ok=True)
    jobs = sorted([(0 if ms["method"] == "M5" else 2, [cs], ms) for cs, ms in pairs], key=lambda j: j[0])
    print(f"[{name}] {len(jobs)} (case, method) pairs, workers={workers}", flush=True)
    _execute(name, jobs, workers, note, n_traj=len({(c["traj"], c.get("scale", 1.0), c.get("name")) for c, _ in pairs}),
             labels=sorted({m["label"] for _, m in pairs}), n_cases=len({id(c) for c, _ in pairs}))


def _execute(name, jobs, workers, note, n_traj, labels, n_cases) -> None:
    done = RAW / "_done" / f"{name}.json"
    scen_of = lambda cs: cs.get("name") or cs.get("scenario", "TEST")
    kappa_of = lambda cs: float(cs.get("scale", 1.0))
    t0, load0 = time.time(), os.getloadavg()[0]
    if workers == 1:
        results = (run_job(css, ms, scen_of, kappa_of) for _, css, ms in jobs)
    else:
        results = Parallel(n_jobs=workers, backend="loky", batch_size=1, return_as="generator_unordered")(
            delayed(run_job)(css, ms, scen_of, kappa_of) for _, css, ms in jobs)
    disp, plans, mets, solves, errs = [], [], [], [], []
    n_done = 0
    for res in results:
        n_done += 1
        for kind, x in res:
            if kind == "ok":
                key, d, plan, met, sv = x
                n = len(d["t"])
                disp.append(pd.DataFrame({**{k: [v] * n for k, v in key.items()}, **d}))
                plans.append(plan)
                mets.append(met)
                solves += sv
            elif kind == "solves":
                solves += x
            else:
                errs.append(x)
        if n_done % max(1, len(jobs) // 10) == 0:
            print(f"[{name}] {n_done}/{len(jobs)} jobs ({time.time() - t0:.0f}s, load {os.getloadavg()[0]:.1f})", flush=True)
    _fmt(pd.concat(disp, ignore_index=True), RAW / "dispatch_long" / f"{name}.csv.gz")
    _fmt(pd.DataFrame(plans), RAW / "cost_planned" / f"{name}.csv")
    _fmt(pd.DataFrame(solves), RAW / "solver_log" / f"{name}.csv.gz")
    met = pd.DataFrame(mets)
    if errs:
        met = pd.concat([met, pd.DataFrame(errs)], ignore_index=True)
    _fmt(met.drop(columns=[c for c in met.columns if c.startswith("model_") or c == "trace"], errors="ignore"),
         RAW / "run_metrics" / f"{name}.csv")
    wall = time.time() - t0
    info = {"shard": name, "n_cases": n_cases, "methods": labels, "n_runs": len(mets),
            "n_errors": len(errs), "wall_s": round(wall), "workers": workers, "load_start": round(load0, 1),
            "load_end": round(os.getloadavg()[0], 1), "note": note}
    registry_add(info, n_traj=n_traj)
    with open(done, "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[{name}] done in {wall:.0f}s, {len(mets)} runs, {len(errs)} errors", flush=True)


def _sha(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(glob.glob("src/*.py")) + ["scripts/s1_7_7_run_campaign.py"]:
        h.update(open(f, "rb").read())
    return h.hexdigest()


def _git() -> tuple[str, bool]:
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "src", "scripts", "analysis", "config"]).strip())
        return c, dirty
    except Exception:
        return "", True


def hardware() -> str:
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode()) / 2 ** 30
        return f"{cpu}, {os.cpu_count()} cores, {mem:.0f} GB, {platform.platform()}"
    except Exception:
        return platform.platform()


def registry_add(info: dict, n_traj: int) -> None:
    import gurobipy
    commit, dirty = _git()
    row = {"run_id": f"{info['shard']}-{dt_.datetime.now(dt_.timezone.utc):%Y%m%dT%H%M%SZ}",
           "utc_time": dt_.datetime.now(dt_.timezone.utc).isoformat(timespec="seconds"),
           "config_sha256": _sha(CFG_DIR / "config_frozen.yaml"), "git_commit": commit + ("+dirty" if dirty else ""),
           "code_sha256": code_hash(), "solver": "gurobi", "solver_version": ".".join(map(str, gurobipy.gurobi.version())),
           "hardware": hardware(), "n_traj": n_traj, "seed": info.get("seed", ""), "n_runs": info["n_runs"],
           "n_errors": info["n_errors"], "wall_s": info["wall_s"], "workers": info["workers"],
           "load_avg_start": info["load_start"], "load_avg_end": info["load_end"], "note": info.get("note", "")}
    f = GUIDE / "registry.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


def freeze() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    f = CFG_DIR / "config_frozen.yaml"
    if f.exists():
        print("config_frozen.yaml exists; frozen configs are never rewritten")
        return
    b = bundle()
    P, cfg = b.P, b.cfg
    from src.s1_7_6_realtime_controller import ActualBess
    days = pd.Series(b.ts.index[::96].date, index=range(b.n_days))
    per = {name: [str(days[b.split_day == key].min()), str(days[b.split_day == key].max())]
           for name, key in (("training", "train"), ("validation", "val"), ("final", "test"))}
    over = {}
    for s in ("S7", "S9"):
        sc = cfg.scenarios[s]
        B = ActualBess.from_params(P, float(sc.get("energy_factor", sc.get("bess_energy_factor", 1.0))), float(sc.get("rte_drop", 0.0)))
        over[s] = {"E_B": float(B.E), "eta_ch": float(B.eta_c), "eta_dis": float(B.eta_d)}
    raw = {p.stem: yaml.safe_load(open(p)) for p in sorted(CONFIG_DIR.glob("*.yaml"))}
    frozen = {
        "_note": "Frozen before the guide runs. Do not edit; a change requires a new run_id and a registry note.",
        "dt_h": P.dt, "E_B": P.E, "eta_ch": P.eta_c, "eta_dis": P.eta_d, "SOC_min": P.soc_min, "SOC_max": P.soc_max,
        "SOC_0": P.soc0, "SOC_target": P.soc_T, "SOC_target_band": P.soc_T_tol, "v_E": float(P.v_E),
        "P_ch_max": P.pch_max, "P_dis_max": P.pdis_max, "P_G_max": P.imp_max, "P_G_max_export": P.exp_max,
        "P_DG_min": P.dg_pmin, "P_DG_max": P.dg_pmax, "r_up": P.dg_rup, "r_dn": P.dg_rdn,
        "tol_kW": 1.0e-6, "tol_soc": 1.0e-9, "tol_shed_kW": 1.0e-6,
        "T_update_s": {"RMPC": 900.0, "DMPC": 900.0, "day_ahead": 86400.0}, "margin": 0.5,
        "alpha_cvar": 0.95, "n_bootstrap": 2000, "bootstrap_seed": 0, "seed": TEST_SEED,
        "splits": {"calibration": per.get("training", []), "validation": per.get("validation", []), "test": per.get("final", [])},
        "grids": {"Gamma": GAMMAS, "Gamma_unit": "fraction of the horizon length T (Gamma_abs = Gamma * T)", "kappa": KAPPAS},
        "scenario_override": over,
        "terminal_soc_handling": ("soft band constraint SOC_T +/- 0.05 in every planning model; realised cost reported both "
                                  "uncorrected (C_op) and with the registered terminal-energy correction "
                                  "C_op_adj = C_op + v_E * E_B,plant * (SOC_target - SOC_final), v_E = %.4f USD/kWh" % P.v_E),
        "trajectories": {"N_test": N_TEST, "test_seed": TEST_SEED, "test_traj_id": "100000 + id (Monte Carlo seed 1 of the campaign)",
                         "N_val": N_VAL, "val_seed": VAL_SEED, "val_pool": "validation days 2016-10-19 .. 2017-05-25",
                         "stress_days_per_scenario": int(cfg.scenarios.stress_days.n_days), "N_timing": N_TIMING},
        "methods": {
            "ORACLE": "M0 hindsight MILP on realised data and true BESS (reference only)",
            "DET": "M1 deterministic day-ahead schedule, default real-time recourse",
            "DMPC": "deterministic MPC: RMPC engine with Gamma = 0 (15-min re-solve, shrinking 24-h horizon)",
            "SO": "M2 two-stage stochastic (SAA, 30 reduced scenarios)", "CVaR": "M3a mean-CVaR (beta 0.5, alpha 0.95)",
            "CC": "M3b chance-constrained via CVaR approximation (eps 0.05) - extra method, not in the guide list",
            "RO-B": "static budgeted robust: Gamma-budget net-load set, fixed default recourse (PCC when connected, BESS when islanded)",
            "RO-2S": "two-stage budgeted robust with affine participation-factor recourse (campaign M4)",
            "DRO": "M6 Wasserstein DRO, radius from the train->validation residual shift",
            "RMPC": "M5 robust MPC, same set as RO-2S, 15-min re-solve, shrinking 24-h horizon",
        },
        "gamma_star_rule": ("For each family F in {RO-B, RO-2S, RMPC}: Gamma*_F = the Gamma of the grid with the lowest mean "
                            "C_op_adj on the VAL trajectories at kappa = 1 (unserved energy priced at VOLL); exact ties -> "
                            "smaller Gamma. Chosen because r_viol (hard plant violation) is identically 0 by construction of the "
                            "real-time safety layer, so a threshold rule on r_viol would be degenerate."),
        "violation_definitions": {
            "hard_viol": "guide hard_violations() on dispatch_long with plant parameters (scenario_override)",
            "shed_event": "any P_shed > tol_shed_kW in the day",
            "rtc_override": ("any interval in which the real-time safety layer had to change an EMS set-point or participation "
                             "share to respect a physical limit (SOC, BESS power, DG limits/ramp, PCC) - reported as r_override"),
        },
        "registered_pairs": [["DMPC", "DET"], ["RMPC", "DMPC"], ["RO-B", "DET"], ["RO-2S", "DET"], ["RMPC", "RO-2S"],
                             ["*", "ORACLE"]],
        "selection_rules": {
            "E1": "test day at the median of the daily mean |net-load day-ahead error| over all test days",
            "E5_R3": "S9 day whose DET energy-not-served is closest to the median over the 100 S9 days (same day for every method)",
        },
        "solver": dict(cfg.experiment.solver), "units": {"currency": "USD", "power": "kW", "energy": "kWh"},
        "data": {"source": "historical_data.csv (Stage-1 dataset of the author), hourly, 2015-01-01 .. 2017-12-31, "
                           "downscaled to 15 min (mean preserving)",
                 "label": "SYNTHETIC/COMPOSITE scenario: the wind column repeats one year three times (data audit); results provisional"},
        "project_config": raw,
    }
    with open(f, "w") as fh:
        yaml.safe_dump(frozen, fh, sort_keys=False, allow_unicode=True, width=120)
    import gurobipy
    commit, dirty = _git()
    man = {"config_sha256": _sha(f), "git_commit": commit, "git_dirty": dirty, "code_sha256": code_hash(),
           "python": platform.python_version(), "platform": platform.platform(), "pandas": pd.__version__,
           "numpy": np.__version__, "solver": "gurobi " + ".".join(map(str, gurobipy.gurobi.version())),
           "hardware": hardware(), "utc_time": dt_.datetime.now(dt_.timezone.utc).isoformat(timespec="seconds")}
    with open(CFG_DIR / "manifest.json", "w") as fh:
        json.dump(man, fh, indent=2)
    print("frozen:", f, man["config_sha256"][:12])


def check_frozen() -> None:
    man = json.load(open(CFG_DIR / "manifest.json"))
    if _sha(CFG_DIR / "config_frozen.yaml") != man["config_sha256"]:
        raise SystemExit("config_frozen.yaml changed after freezing - aborting")


def mc_cases(seed, n, pool, scen, base, scale=1.0):
    tr = bundle().mc_trajectories(seed=seed, n=n, pool=pool)
    return [{"kind": "mc", "day": t["day"], "rday": t["rday"], "island": t["island"], "seed": seed, "traj": base + t["id"],
             "scenario": scen, "scale": scale} for t in tr]


def chunks(xs, k):
    return [xs[i:i + k] for i in range(0, len(xs), k)]


def stage_val(a):
    cases = mc_cases(VAL_SEED, a.n_val, "val", "VAL", 0)
    ms = [mspec("DET")] + [mspec(f, g) for f in FAMILIES for g in GAMMAS]
    for i, c in enumerate(chunks(cases, 100)):
        run_shard(f"val_c{i:02d}", c, ms, a.workers, "Gamma selection on validation trajectories")


def stage_select(a):
    import analysis.ems_results as R
    from analysis.campaign import load, traj_metrics_ext
    df = load("val_")
    tm = traj_metrics_ext(df, load("val_", "run_metrics"))
    rows = []
    for m, d in tm.groupby("method"):
        base, g = R.split_method(m)
        rows.append({"method": m, "family": base, "Gamma": g, "N": len(d), "C_op_adj_mean": d.C_op_adj.mean(),
                     "C_op_mean": d.C_op.mean(), "EENS_kWh": d.ENS_kWh.mean(), "r_shed": d.shed_event.mean(),
                     "r_override": d.override.mean(), "r_viol": d.hard_viol.mean()})
    t = pd.DataFrame(rows)
    dm = t[t.method == "DMPC"].assign(family="RMPC", Gamma=0.0)
    t = pd.concat([t[t.method != "DMPC"], dm], ignore_index=True)
    star = {}
    for f in FAMILIES:
        d = t[t.family == f].sort_values(["C_op_adj_mean", "Gamma"])
        star[f] = float(d.iloc[0].Gamma)
    out = {"gamma_star": star, "rule": yaml.safe_load(open(CFG_DIR / "config_frozen.yaml"))["gamma_star_rule"],
           "utc_time": dt_.datetime.now(dt_.timezone.utc).isoformat(timespec="seconds"), "n_val": int(t.N.max())}
    with open(CFG_DIR / "gamma_star.json", "w") as fh:
        json.dump(out, fh, indent=2)
    (GUIDE / "metrics").mkdir(parents=True, exist_ok=True)
    t.sort_values(["family", "Gamma"]).to_csv(GUIDE / "metrics" / "gamma_selection_val.csv", index=False)
    print(t.sort_values(["family", "Gamma"]).round(3).to_string(index=False))
    print("Gamma*:", star)


def stage_test(a):
    cases = mc_cases(TEST_SEED, a.n_test, "test", "TEST", TEST_SEED * 100000)
    ms = [mspec(c) for c in MAIN_FIXED] + [mspec(f, g) for f in ("RO-B", "RO-2S") for g in GAMMAS] + \
         [mspec("RMPC", g) for g in GAMMAS if g > 0]
    for i, c in enumerate(chunks(cases, 200)):
        run_shard(f"test_k1_c{i:02d}", c, ms, a.workers, "TEST set, kappa = 1, all methods and Gamma values")


def stage_stress(a):
    b = bundle()
    days = b.stress_days(a.n_stress)
    names = [k for k in b.cfg.scenarios if re.fullmatch(r"S\d+b?", str(k))]
    for s in names:
        cases = [{"kind": "stress", "name": s, "day": int(d), "seed": 1, "traj": int(d)} for d in days]
        run_shard(f"stress_{s}", cases, main_methods(), a.workers, f"stress scenario {s}, kappa = 1, Gamma*")


def stage_kappa(a):
    for k in [x for x in KAPPAS if x != 1.0]:
        cases = mc_cases(TEST_SEED, a.n_test, "test", "TEST", TEST_SEED * 100000, scale=k)
        for i, c in enumerate(chunks(cases, 250)):
            run_shard(f"kappa_k{k:g}_c{i:02d}", c, main_methods(), a.workers, f"TEST set at kappa = {k:g}, Gamma*")


def secondary_methods() -> list[dict]:
    gs = gamma_star()
    return [] if gs["RMPC"] == SECONDARY_GAMMA else [mspec("RMPC", SECONDARY_GAMMA)]


def stage_secondary(a):
    ms = secondary_methods()
    if not ms:
        return
    note = (f"secondary RMPC@G{SECONDARY_GAMMA:.2f} (protocol default Gamma, fixed before any run); added after Gamma* "
            "selection because Gamma*_RMPC = 0 coincides with DMPC")
    b = bundle()
    days = b.stress_days(a.n_stress)
    for s in [k for k in b.cfg.scenarios if re.fullmatch(r"S\d+b?", str(k))]:
        cases = [{"kind": "stress", "name": s, "day": int(d), "seed": 1, "traj": int(d)} for d in days]
        run_shard(f"stress_{s}_sec", cases, ms, a.workers, note)
    for k in [x for x in KAPPAS if x != 1.0]:
        cases = mc_cases(TEST_SEED, a.n_test, "test", "TEST", TEST_SEED * 100000, scale=k)
        for i, c in enumerate(chunks(cases, 250)):
            run_shard(f"kappa_k{k:g}_c{i:02d}_sec", c, ms, a.workers, note)


def stage_timing(a):
    cases = mc_cases(TEST_SEED, a.n_timing, "test", "TIMING", TEST_SEED * 100000)
    run_shard("timing", cases, main_methods() + secondary_methods(), 1, "sequential solve-time benchmark (one task at a time)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["freeze", "val", "select", "test", "stress", "kappa", "secondary", "timing", "all"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--small", action="store_true", help="tiny sizes (pipeline check); default output demo_output/")
    ap.add_argument("--root", default=None, help="output folder (default results/guide, or demo_output with --small)")
    a = ap.parse_args()
    a.n_val, a.n_test, a.n_stress, a.n_timing = N_VAL, N_TEST, None, N_TIMING
    global GUIDE, RAW, CFG_DIR
    if a.small:
        GUIDE = RESULTS_DIR.parent / "demo_output"
        a.n_val, a.n_test, a.n_stress, a.n_timing = 4, 4, 2, 1
    if a.root:
        GUIDE = Path(a.root).resolve()
    RAW, CFG_DIR = GUIDE / "raw", GUIDE / "config"
    import analysis.campaign as ga
    ga.set_root(GUIDE)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    stages = ["freeze", "val", "select", "test", "stress", "kappa", "secondary", "timing"] if a.stage == "all" else [a.stage]
    for s in stages:
        if s != "freeze":
            check_frozen()
        if s in ("stress", "kappa", "secondary", "timing") and not (CFG_DIR / "gamma_star.json").exists():
            raise SystemExit("run --stage select first")
        t0 = time.time()
        print(f"=== stage {s} ===", flush=True)
        {"freeze": freeze, "val": stage_val, "select": stage_select, "test": stage_test, "stress": stage_stress,
         "kappa": stage_kappa, "secondary": stage_secondary, "timing": stage_timing}[s](*([] if s == "freeze" else [a]))
        print(f"=== stage {s} done in {time.time() - t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
