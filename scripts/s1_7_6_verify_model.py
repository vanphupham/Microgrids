"""Section 1.7.6: checks V1-V7 of the MILP core and the real-time controller (needs the dataset and Gurobi)."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.s1_4_milp_core import MethodSpec, solve_ems
from src.s1_5_deterministic import plan_deterministic, plan_oracle
from src.s1_5_robust import plan_robust
from src.s1_7_1_config import RESULTS_DIR
from src.s1_7_4_scenarios import DataBundle
from src.s1_7_6_inputs import day_ahead_input
from src.s1_7_6_realtime_controller import OpenLoop, simulate_day

POLICY = ("soc_lo", "soc_hi", "bess_p", "dg_hi", "dg_lo", "dg_ramp", "grid_imp", "grid_exp")
verbose = False


def check_physics(r, P, grid):
    a = r.arrays
    dt = P.dt
    bal = a["pdg"] + a["pb"] + a["grid"] + (a["res"] - a["curt"]) - (a["load"] - a["drdn"] + a["drup"] - a["shed"] + a["spill"])
    B = r.B
    pred = np.where(a["pb"] >= 0, a["soc"] - a["pb"] * dt / (B.eta_d * B.E), a["soc"] + B.eta_c * (-a["pb"]) * dt / B.E)
    soc_err = np.abs(pred - a["soc_next"]).max()
    on = a["pdg"] > 1e-6
    dg_ok = np.all(a["pdg"][on] >= P.dg_pmin - 1e-6) and np.all(a["pdg"] <= P.dg_pmax + 1e-6)
    ramp = np.diff(np.concatenate([[0.0], a["pdg"]]))
    ramp_ok = np.all(ramp <= max(P.dg_rup, P.dg_pmin) + 1e-6) and np.all(-ramp <= P.dg_rdn + 1e-6)
    g_on = grid > 0.5
    grid_ok = (np.all(a["grid"][g_on] <= P.imp_max + 1e-6) and np.all(a["grid"][g_on] >= -P.exp_max - 1e-6)
               and np.all(np.abs(a["grid"][~g_on]) <= 1e-6))
    soc_ok = np.all(a["soc_next"] >= P.soc_min - 1e-6) and np.all(a["soc_next"] <= P.soc_max + 1e-6)
    bess_ok = np.all(a["pb"] <= P.pdis_max + 1e-6) and np.all(a["pb"] >= -P.pch_max - 1e-6)
    return {"max_balance_error_kw": float(np.abs(bal).max()), "max_soc_dynamics_error": float(soc_err),
            "dg_limits_ok": bool(dg_ok), "dg_ramp_ok": bool(ramp_ok), "grid_limits_ok": bool(grid_ok),
            "soc_limits_ok": bool(soc_ok), "bess_limits_ok": bool(bess_ok)}


def vertex_case(bundle, case, sched_inp, gamma, rng):
    # realization at a random vertex of the budgeted set (1.20); the load carries the net-load deviation
    T = 96
    Gam = gamma * T
    k = int(np.floor(Gam))
    frac = Gam - k
    z = np.zeros(T)
    idx = rng.permutation(T)
    sign = rng.choice([-1.0, 1.0], size=T)
    if rng.random() < 0.5:
        sign[:] = rng.choice([-1.0, 1.0])
    z[idx[:k]] = sign[idx[:k]]
    if k < T:
        z[idx[k]] = frac * sign[idx[k]]
    dev = np.where(z > 0, z * sched_inp.dplus, z * sched_inp.dminus)
    c = copy.copy(case)
    c.load = np.maximum(case.f_da["load"] + dev, 0.0)
    c.pv = case.f_da["pv"].copy()
    c.wind = case.f_da["wind"].copy()
    c.load_flex = c.load * case.f_da["load_flex"] / np.maximum(case.f_da["load"], 1e-9)
    c.buy, c.sell = case.f_da["buy"].copy(), case.f_da["sell"].copy()
    c.meta = {}
    return c


EXACT = {"mip_gap": 1e-7, "time_limit_s": 120}


def main() -> None:
    bundle = DataBundle()
    P = bundle.P
    rows = []
    days = bundle.stress_days(12)
    rng = np.random.default_rng(7)
    t0 = time.time()
    for i, d in enumerate(days):
        isl = None if i % 2 == 0 else (68, 84)
        grid = np.ones(96)
        if isl:
            grid[isl[0]:isl[1]] = 0.0
        case = bundle.real_case(int(d), grid=grid)
        ctrl, s_or, Po = plan_oracle(case, bundle, P, EXACT)
        r = simulate_day(case, ctrl, P, "oracle")
        phys = check_physics(r, Po, grid)
        n_events = int(sum(r.events[e].sum() for e in r.events))
        traj_err = float(max(np.abs(r.arrays["pdg"] - s_or.pdg).max(), np.abs(r.arrays["soc_next"] - s_or.soc[1:]).max(),
                             np.abs(r.arrays["grid"] - (s_or.pimp - s_or.pexp)).max()))
        pf = copy.copy(case)
        pf.f_da = dict(case.f_da, load=case.load, pv=case.pv, wind=case.wind, load_flex=case.load_flex,
                       buy=case.buy, sell=case.sell)
        _, s_pf = plan_deterministic(pf, bundle, Po, EXACT)
        _, s_det = plan_deterministic(case, bundle, P, EXACT)
        _, s_r0 = plan_robust(case, bundle, P, gamma=0.0, solver=EXACT)
        inp = day_ahead_input(case, bundle, P)
        z = np.zeros((3, 96))
        inp0 = copy.copy(inp)
        inp0.xi, inp0.buy_s, inp0.sell_s, inp0.prob = z, np.tile(inp.buy, (3, 1)), np.tile(inp.sell, (3, 1)), np.ones(3) / 3
        s_saa0 = solve_ems(inp0, MethodSpec("saa"), P, EXACT)
        tie = 0.01 * 96 * 2
        res = case.f_da["pv"] + case.f_da["wind"]
        plan_bal = np.abs(s_det.pdg + s_det.pdis - s_det.pch + s_det.pimp - s_det.pexp + res - s_det.curt
                          - (case.f_da["load"] - s_det.drdn + s_det.drup - s_det.shed)).max()
        row = {"day": int(d), "date": str(bundle.ts.index[96 * d].date()), "islanded": bool(isl),
               "V1_events": n_events, "V1_traj_err": traj_err,
               "V1_cost_plan_minus_sim": float(s_or.obj + Po.v_E * Po.E * s_or.soc[-1]
                                               - sum(v.sum() for v in r.costs.values())),
               "V2_obj_gap": float(abs(s_pf.obj - s_or.obj)), **phys,
               "V3_plan_balance_err": float(plan_bal),
               "V6_robust0_minus_det": float(s_r0.obj + tie - s_det.obj), "V6_saa0_minus_det": float(s_saa0.obj + tie - s_det.obj)}
        for gam in (0.25, 0.5, 1.0):
            ctrl_r, s_r = plan_robust(case, bundle, P, gamma=gam)
            bad = 0
            nv = 20
            for _ in range(nv):
                vc = vertex_case(bundle, case, inp, gam, rng)
                rr = simulate_day(vc, OpenLoop(s_r, case.f_da), P, "robust", literal_policy=True)
                if any(rr.events[e].any() for e in POLICY + ("shed", "spill")):
                    bad += 1
                    if verbose:
                        print("      V7 violation G=%.2f:" % gam, {e: int(rr.events[e].sum()) for e in rr.events if rr.events[e].any()},
                              "first steps", {e: list(np.where(rr.events[e])[0][:4]) for e in rr.events if rr.events[e].any()})
            row[f"V7_viol_in_set_G{gam:.2f}"] = bad / nv
        rows.append(row)
        print(f"day {d} ({row['date']}, island={bool(isl)}): events={n_events} traj_err={traj_err:.2e} "
              f"bal={phys['max_balance_error_kw']:.1e} socdyn={phys['max_soc_dynamics_error']:.1e} "
              f"V2gap={row['V2_obj_gap']:.2e} V6r={row['V6_robust0_minus_det']:.2e} V6s={row['V6_saa0_minus_det']:.2e} "
              f"V7={[row[k] for k in row if k.startswith('V7')]} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "verification.csv", index=False)
    summary = {
        "V1 events (oracle replay)": int(df.V1_events.sum()),
        "V1 max trajectory error": float(df.V1_traj_err.max()),
        "V1 max |plan cost - simulated cost| ($, PWL vs exact DG cost)": float(df.V1_cost_plan_minus_sim.abs().max()),
        "V2 max |det(perfect) - oracle| objective": float(df.V2_obj_gap.max()),
        "V3 max power-balance error (kW)": float(max(df.max_balance_error_kw.max(), df.V3_plan_balance_err.max())),
        "V4 max SOC dynamics error": float(df.max_soc_dynamics_error.max()),
        "V5 all limits respected": bool(df[["dg_limits_ok", "dg_ramp_ok", "grid_limits_ok", "soc_limits_ok", "bess_limits_ok"]].all().all()),
        "V6 max |robust(G=0) - det|": float(df.V6_robust0_minus_det.abs().max()),
        "V6 max |SAA(0) - det|": float(df.V6_saa0_minus_det.abs().max()),
        **{f"V7 share of in-set draws with a violation, {c[-5:]}": float(df[c].max()) for c in df.columns if c.startswith("V7")},
    }
    pd.Series(summary).to_csv(out / "verification_summary.csv", header=["value"])
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
