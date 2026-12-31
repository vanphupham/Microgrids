"""Section 1.8.1: plant and common real-time controller, identical for every EMS method."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .s1_4_milp_core import ALPHA_M, ALPHA_P
from .s1_8_config import Params

EVENTS = ("soc_lo", "soc_hi", "bess_p", "dg_hi", "dg_lo", "dg_ramp", "grid_imp", "grid_exp", "shed", "spill")
TOL = 1e-6


@dataclass
class PlantState:
    soc: float
    p_prev: float = 0.0
    u_prev: int = 0
    dr_balance: float = 0.0


@dataclass
class ActualBess:
    E: float
    eta_c: float
    eta_d: float

    @classmethod
    def from_params(cls, P: Params, energy_factor: float = 1.0, rte_drop: float = 0.0) -> "ActualBess":
        rte = P.eta_c * P.eta_d - rte_drop
        s = np.sqrt(max(rte, 1e-6) / (P.eta_c * P.eta_d))
        return cls(E=P.E * energy_factor, eta_c=P.eta_c * s, eta_d=P.eta_d * s)


def _default_alpha(grid_on: bool, has_bess: bool) -> dict:
    a = {k: 0.0 for k in ALPHA_P + ALPHA_M}
    if grid_on:
        a["Gp"] = a["Gm"] = 1.0
    else:
        r = "B" if has_bess else "D"
        a[r + "p"] = a[r + "m"] = 1.0
    return a


CONTROLLERS = ("full", "minimal")


def rtc_step(dec: dict, act: dict, fc: dict, st: PlantState, P: Params, B: ActualBess,
             literal_policy: bool = False, controller: str = "full") -> tuple[dict, PlantState]:
    # literal_policy=True executes the planned shed/dump shares (only to verify the robust counterparts);
    # controller="minimal" (ablation) enforces the plant limits but does not re-dispatch the DG, the BESS or DR:
    # a remaining deficit is shed and a remaining surplus curtailed or dumped
    if controller not in CONTROLLERS:
        raise ValueError(controller)
    dt = P.dt
    ev = dict.fromkeys(EVENTS, False)
    g_on = act["grid"] > 0.5
    hasB = P.has_bess and B.E > 1e-9
    drdn = min(dec["drdn"], act["load_flex"])
    drup = dec["drup"]
    Ld = act["load"] - drdn + drup
    res = act["pv"] + act["wind"]
    shed = min(dec["shed"], Ld)
    curt = min(dec["curt"], res)
    net_hat = (fc["load"] - dec["drdn"] + dec["drup"]) - dec["shed"] - (fc["pv"] + fc["wind"] - dec["curt"])
    net_act = Ld - shed - (res - curt)
    xi = net_act - net_hat
    if xi > 0 and curt > 0:
        r = min(xi, curt)
        curt -= r
        xi -= r
    elif xi < 0 and shed > 0:
        r = min(-xi, shed)
        shed -= r
        xi += r
    if hasB:
        pdis_lim = max(0.0, min(P.pdis_max, (st.soc - P.soc_min) * B.E * B.eta_d / dt))
        pch_lim = max(0.0, min(P.pch_max, (P.soc_max - st.soc) * B.E / (B.eta_c * dt)))
    else:
        pdis_lim = pch_lim = 0.0
    u = dec["u"]
    if u == 0 and st.p_prev > P.dg_rdn + TOL:
        u = 1
        ev["dg_ramp"] = True
    if u:
        lo, hi = P.dg_pmin, P.dg_pmax
        if st.u_prev:
            lo_r, hi_r = st.p_prev - P.dg_rdn, st.p_prev + P.dg_rup
        else:
            lo_r, hi_r = 0.0, max(P.dg_rup, P.dg_pmin)
        lo_eff, hi_eff = max(lo, lo_r), min(hi, hi_r)
        if lo_eff > hi_eff:
            lo_eff = hi_eff
    else:
        lo = hi = lo_eff = hi_eff = 0.0
    # forecast deviation xi shared by the planned participation shares, then the plant limits are enforced
    a = dec.get("alpha") or _default_alpha(g_on, hasB)
    pb_req, pdg_req = dec["pb"], dec["pdg"] if u else 0.0
    spill = 0.0
    if xi >= 0:
        d = xi
        pb_req += a["Bp"] * d
        pdg_req += a["Dp"] * d if u else 0.0
        shed_req = shed + (a["Sp"] * d if literal_policy else 0.0)
        curt_req = curt
    else:
        s = -xi
        pb_req -= a["Bm"] * s
        pdg_req -= a["Dm"] * s if u else 0.0
        shed_req = shed
        curt_req = curt + a["Cm"] * s
        spill = a["Om"] * s if literal_policy else 0.0
    pb = pb_req
    if pb > pdis_lim + TOL:
        ev["soc_lo" if pdis_lim < P.pdis_max - TOL else "bess_p"] = True
        pb = pdis_lim
    elif pb < -pch_lim - TOL:
        ev["soc_hi" if pch_lim < P.pch_max - TOL else "bess_p"] = True
        pb = -pch_lim
    pdg = pdg_req
    if u:
        if pdg > hi_eff + TOL:
            ev["dg_ramp" if hi_eff < hi - TOL else "dg_hi"] = True
            pdg = hi_eff
        elif pdg < lo_eff - TOL:
            ev["dg_ramp" if lo_eff > lo + TOL else "dg_lo"] = True
            pdg = lo_eff
    else:
        pdg = 0.0
    # set-point changes forced by the plant limits (kW), before any re-dispatch
    override = abs(pb - pb_req) + (abs(pdg - pdg_req) if u else 0.0)
    shed_new = min(max(shed_req, 0.0), Ld)
    curt = min(max(curt_req, 0.0), res)
    shed = shed_new
    shed_policy, spill_policy = shed, spill
    G = Ld - shed + spill - (res - curt) - pdg - pb
    gmax, gmin = (P.imp_max, -P.exp_max) if g_on else (0.0, 0.0)
    # remaining deficit beyond the PCC limit, in this order: generator, BESS, postponed DR recovery, load shedding
    if G > gmax + TOL:
        if g_on:
            ev["grid_imp"] = True
        e = G - gmax
        override += e
        for take in (("dg", "bess", "payback", "shed") if controller == "full" else ("shed",)):
            if e <= TOL:
                break
            if take == "dg" and u:
                r = min(e, hi_eff - pdg)
                pdg += max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "bess":
                r = min(e, pdis_lim - pb)
                pb += max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "payback":
                r = min(e, drup)
                drup -= max(r, 0.0)
                Ld -= max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "shed":
                r = min(e, Ld - shed)
                shed += max(r, 0.0)
                e -= max(r, 0.0)
    # remaining surplus, in this order: BESS charging, generator, curtailment, cancelled DR reduction, dump load
    elif G < gmin - TOL:
        if g_on:
            ev["grid_exp"] = True
        e = gmin - G
        override += e
        for take in (("bess", "dg", "curt", "dr", "spill") if controller == "full" else ("curt", "spill")):
            if e <= TOL:
                break
            if take == "bess":
                r = min(e, pb + pch_lim)
                pb -= max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "dg" and u:
                r = min(e, pdg - lo_eff)
                pdg -= max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "curt":
                r = min(e, res - curt)
                curt += max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "dr":
                r = min(e, drdn)
                drdn -= max(r, 0.0)
                Ld += max(r, 0.0)
                e -= max(r, 0.0)
            elif take == "spill":
                spill += e
                e = 0.0
    G = Ld - shed + spill - (res - curt) - pdg - pb
    if not g_on:
        G = 0.0 if abs(G) < 1e-6 else G
    if shed > shed_policy + 1e-6:
        ev["shed"] = True
    if spill > spill_policy + 1e-6:
        ev["spill"] = True
    soc0 = st.soc
    if hasB:
        if pb >= 0:
            soc1 = soc0 - pb * dt / (B.eta_d * B.E)
        else:
            soc1 = soc0 + B.eta_c * (-pb) * dt / B.E
        soc1 = min(max(soc1, 0.0), 1.0)
    else:
        soc1 = soc0
    u_eff = 1 if (u and pdg > TOL) or u else 0
    cost = {
        "dg": (P.dg_a * pdg ** 2 + P.dg_b * pdg + P.dg_c * u_eff) * dt,
        "grid": (act["buy"] * max(G, 0.0) - act["sell"] * max(-G, 0.0)) * dt,
        "deg": P.c_deg * abs(pb) * dt,
        "curt": P.c_curt * curt * dt,
        "dr": P.c_dr * drdn * dt,
        "shed": P.voll * shed * dt,
        "spill": P.c_spill * spill * dt,
    }
    rec = {"soc": soc0, "soc_next": soc1, "pdg": pdg, "u": u_eff, "pb": pb, "grid": G, "shed": shed, "curt": curt,
           "spill": spill, "drdn": drdn, "drup": drup, "xi": net_act - net_hat, "res": res, "load": act["load"],
           "override_kw": override, "cost": cost, "events": ev}
    new = PlantState(soc=soc1, p_prev=pdg, u_prev=u_eff, dr_balance=st.dr_balance + (drdn - drup) * dt)
    return rec, new


@dataclass
class DayResult:
    label: str
    method: str
    arrays: dict
    events: dict
    costs: dict
    solve_times: list = field(default_factory=list)
    build_times: list = field(default_factory=list)
    solver_failures: int = 0
    model_size: dict = field(default_factory=dict)
    solve_log: list = field(default_factory=list)
    B: ActualBess | None = None
    meta: dict = field(default_factory=dict)


class OpenLoop:
    # day-ahead methods (PF, DET, SO, CVaR, CCO, RO, ARO, DRO): the 00:00 schedule is replayed interval by interval

    def __init__(self, schedule, fc_used: dict):
        self.s = schedule
        self.fc = fc_used

    def decide(self, t: int, st: PlantState):
        return self.s.step(t), {k: float(self.fc[k][t]) for k in ("load", "pv", "wind")}, None


def simulate_day(case, controller, P: Params, method: str = "", literal_policy: bool = False,
                 rtc: str = "full") -> DayResult:
    B = ActualBess.from_params(P, case.bess_energy_factor, case.bess_rte_drop)
    st = PlantState(soc=P.soc0, p_prev=0.0, u_prev=0, dr_balance=0.0)
    n = len(case.load)
    keys = ("soc", "soc_next", "pdg", "u", "pb", "grid", "shed", "curt", "spill", "drdn", "drup", "xi", "res", "load",
            "override_kw")
    arr = {k: np.zeros(n) for k in keys}
    evs = {k: np.zeros(n, bool) for k in EVENTS}
    cst = {k: np.zeros(n) for k in ("dg", "grid", "deg", "curt", "dr", "shed", "spill")}
    res = DayResult(label=case.label, method=method, arrays=arr, events=evs, costs=cst, B=B, meta=dict(case.meta))
    for t in range(n):
        dec, fc_t, info = controller.decide(t, st)
        if info:
            res.solve_times.append(info.get("runtime", np.nan))
            res.build_times.append(info.get("build_time", np.nan))
            res.solver_failures += int(info.get("failed", 0))
            res.meta["time_limit_hits"] = res.meta.get("time_limit_hits", 0) + int(info.get("time_limit", 0))
            if not res.model_size:
                res.model_size = {k: info.get(k) for k in ("nvars", "nbin", "ncons")}
            res.solve_log.append({"k": t, "solve_time_s": info.get("runtime", np.nan), "status": info.get("status", -1),
                                  "mip_gap": info.get("mipgap", np.nan), "nvars": info.get("nvars", np.nan),
                                  "nbin": info.get("nbin", np.nan), "failed": int(info.get("failed", 0)),
                                  "time_limit": int(info.get("time_limit", 0))})
        act = {"load": case.load[t], "load_flex": case.load_flex[t], "pv": case.pv[t], "wind": case.wind[t],
               "buy": case.buy[t], "sell": case.sell[t], "grid": case.grid[t]}
        rec, st = rtc_step(dec, act, fc_t, st, P, B, literal_policy, rtc)
        for k in keys:
            arr[k][t] = rec[k]
        for k in EVENTS:
            evs[k][t] = rec["events"][k]
        for k, v in rec["cost"].items():
            cst[k][t] = v
    res.meta["final_dr_balance"] = st.dr_balance
    return res
