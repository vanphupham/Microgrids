"""Section 1.4: common MILP core of every EMS method, with the scenario and robust layers of Section 1.5."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
import scipy.sparse as sps
from gurobipy import GRB

from .s1_8_config import Params

ALPHA_P = ("Gp", "Bp", "Dp", "Sp")
ALPHA_M = ("Gm", "Bm", "Dm", "Cm", "Om")

_ENV: gp.Env | None = None


def gurobi_env(threads: int = 1) -> gp.Env:
    global _ENV
    if _ENV is None:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", threads)
        env.start()
        _ENV = env
    return _ENV


@dataclass
class HorizonInput:
    T: int
    load: np.ndarray
    load_flex: np.ndarray
    pv: np.ndarray
    wind: np.ndarray
    buy: np.ndarray
    sell: np.ndarray
    grid: np.ndarray
    soc0: float
    p_prev: float = 0.0
    u_prev: int = 0
    dr_balance0: float = 0.0
    end_of_day: bool = True
    dr_recover_cap: float = 0.0
    dplus: np.ndarray | None = None
    dminus: np.ndarray | None = None
    dprice: np.ndarray | None = None
    mplus: np.ndarray | None = None
    mminus: np.ndarray | None = None
    xi: np.ndarray | None = None
    buy_s: np.ndarray | None = None
    sell_s: np.ndarray | None = None
    prob: np.ndarray | None = None
    u_start: np.ndarray | None = None


@dataclass
class MethodSpec:
    kind: str = "det"
    gamma: float = 0.0
    gamma_price: float | None = None
    price_robust: bool = True
    ldr: bool = True
    tie_eps: float = 0.01
    recourse_reg: float = 0.1
    bound_scale: float | tuple = 1.0  # scalar, or one factor per lead time (Bonferroni set)
    gamma_prefix: tuple | None = None
    elastic: bool = False  # robust limits soft at VOLL instead of hard (no infeasible RO plan during islanding)
    # correlated set of the SOC prefix limits by lead time, instead of the budget set:
    # {"kind": "ellipsoid", "F", "d", "rho"} with S = F F' + diag(d), or
    # {"kind": "dynamic", "phi", "sigma", "u_max", "budget"} with z_t = phi z_{t-1} + sigma_t u_t
    soc_set: dict | None = None
    label: str = ""

    @property
    def uses_ldr(self) -> bool:
        return self.ldr and self.kind != "det"


@dataclass
class Schedule:
    u: np.ndarray
    pdg: np.ndarray
    pch: np.ndarray
    pdis: np.ndarray
    pimp: np.ndarray
    pexp: np.ndarray
    drdn: np.ndarray
    drup: np.ndarray
    curt: np.ndarray
    shed: np.ndarray
    soc: np.ndarray
    alpha: dict | None
    obj: float
    status: int
    runtime: float
    build_time: float
    mipgap: float
    nvars: int
    nbin: int
    ncons: int
    info: dict = field(default_factory=dict)

    def step(self, t: int) -> dict:
        a = None
        if self.alpha is not None:
            a = {k: float(v[t]) for k, v in self.alpha.items()}
        return {"u": int(round(self.u[t])), "pdg": float(self.pdg[t]), "pb": float(self.pdis[t] - self.pch[t]),
                "drdn": float(self.drdn[t]), "drup": float(self.drup[t]), "curt": float(self.curt[t]),
                "shed": float(self.shed[t]), "alpha": a}


def default_alpha(grid: np.ndarray, has_bess: bool) -> dict:
    # predetermined recourse (DET, RO): PCC when grid-connected, BESS (DG without BESS) when islanded
    T = len(grid)
    a = {k: np.zeros(T) for k in ALPHA_P + ALPHA_M}
    g = grid > 0.5
    isl_res = "B" if has_bess else "D"
    a["Gp"][g] = 1.0
    a["Gm"][g] = 1.0
    a[isl_res + "p"][~g] = 1.0
    a[isl_res + "m"][~g] = 1.0
    return a


def _pairs(T: int):
    t_idx = np.concatenate([np.full(t, t) for t in range(1, T + 1)])
    tau_idx = np.concatenate([np.arange(t) for t in range(1, T + 1)])
    rows = t_idx - 1
    S = sps.csr_matrix((np.ones(len(t_idx)), (rows, np.arange(len(t_idx)))), shape=(T, len(t_idx)))
    return t_idx, tau_idx, S


def solve_ems(inp: HorizonInput, spec: MethodSpec, P: Params, solver: dict | None = None,
              env: gp.Env | None = None) -> Schedule:
    solver = solver or {}
    tb = time.perf_counter()
    env = env or gurobi_env(solver.get("threads", 1))
    m = gp.Model(env=env)
    m.Params.MIPGap = solver.get("mip_gap", 1e-3)
    m.Params.TimeLimit = solver.get("time_limit_s", 30)
    m.Params.FeasibilityTol = solver.get("feasibility_tol", 1e-6)
    m.Params.OptimalityTol = solver.get("optimality_tol", 1e-6)
    m.Params.Threads = solver.get("threads", 1)
    if spec.soc_set is not None and spec.soc_set["kind"] == "ellipsoid":
        # LP outer approximation of the cones: much faster node relaxations than barrier QCP for these MISOCPs
        m.Params.MIQCPMethod = solver.get("miqcp_method", 1)

    T, dt = inp.T, P.dt
    g = (np.asarray(inp.grid) > 0.5).astype(float)
    res = np.asarray(inp.pv) + np.asarray(inp.wind)
    L = np.asarray(inp.load, float)
    hasB = P.has_bess
    E = P.E if hasB else 1.0
    big = P.voll

    u = m.addMVar(T, vtype=GRB.BINARY, name="u")
    if inp.u_start is not None:
        u.Start = np.asarray(inp.u_start, float)[:T]
    pdg = m.addMVar(T, lb=0.0, ub=P.dg_pmax, name="pdg")
    pch = m.addMVar(T, lb=0.0, ub=P.pch_max if hasB else 0.0, name="pch")
    pdis = m.addMVar(T, lb=0.0, ub=P.pdis_max if hasB else 0.0, name="pdis")
    pimp = m.addMVar(T, lb=0.0, ub=P.imp_max * g, name="pimp")
    pexp = m.addMVar(T, lb=0.0, ub=P.exp_max * g, name="pexp")
    drcap = P.rho_dr * np.asarray(inp.load_flex, float)
    drdn = m.addMVar(T, lb=0.0, ub=drcap, name="drdn")
    drup = m.addMVar(T, lb=0.0, ub=drcap, name="drup")
    curt = m.addMVar(T, lb=0.0, ub=res, name="curt")
    shed = m.addMVar(T, lb=0.0, ub=L, name="shed")
    soc = m.addMVar(T + 1, lb=0.0, ub=1.0, name="soc")
    slo = m.addMVar(T + 1, lb=0.0, name="soc_lo_slack")
    cdg = m.addMVar(T, lb=0.0, name="cdg")

    # power balance (1.30), shedding bound (1.32), SOC dynamics and limits (1.4)-(1.5)
    m.addConstr(pdg + pdis - pch + pimp - pexp - curt + drdn - drup + shed == L - res, name="balance")
    m.addConstr(shed <= L - drdn + drup, name="shed_cap")
    m.addConstr(soc[0] == inp.soc0, name="soc0")
    m.addConstr(soc[1:] == soc[:-1] + (P.eta_c * dt / E) * pch - (dt / (P.eta_d * E)) * pdis, name="soc_dyn")
    m.addConstr(soc[1:] + slo[1:] >= P.soc_min, name="soc_min")
    m.addConstr(soc[1:] <= P.soc_max, name="soc_max")
    # generator limits (1.34) and ramps (1.36)
    m.addConstr(pdg <= P.dg_pmax * u, name="dg_max")
    m.addConstr(pdg >= P.dg_pmin * u, name="dg_min")
    m.addConstr(pdg[0] - inp.p_prev <= P.dg_rup, name="ramp_up0")
    m.addConstr(inp.p_prev - pdg[0] <= P.dg_rdn, name="ramp_dn0")
    if T > 1:
        m.addConstr(pdg[1:] - pdg[:-1] <= P.dg_rup, name="ramp_up")
        m.addConstr(pdg[:-1] - pdg[1:] <= P.dg_rdn, name="ramp_dn")
    # piecewise-linear (tangent) approximation of the quadratic fuel cost (1.27)
    pk = np.linspace(P.dg_pmin, P.dg_pmax, P.dg_segments)
    for k, p0 in enumerate(pk):
        m.addConstr(cdg >= (2 * P.dg_a * p0 + P.dg_b) * pdg + (P.dg_c - P.dg_a * p0 ** 2) * u, name=f"dgcost{k}")
    # energy-neutral load shifting (1.41) and terminal SOC band, both soft with penalised slacks
    drB = inp.dr_balance0 + dt * (drdn.sum() - drup.sum())
    dr_s = m.addMVar(2, lb=0.0, name="dr_slack")
    if inp.end_of_day:
        m.addConstr(drB + dr_s[0] - dr_s[1] == 0, name="dr_neutral")
    else:
        m.addConstr(drB <= inp.dr_recover_cap + dr_s[0], name="dr_cap_hi")
        m.addConstr(drB >= -inp.dr_recover_cap - dr_s[1], name="dr_cap_lo")
    term_s = m.addMVar(2, lb=0.0, name="term_slack")
    if inp.end_of_day and hasB:
        m.addConstr(soc[T] + term_s[0] >= P.soc_T - P.soc_T_tol, name="term_lo")
        m.addConstr(soc[T] - term_s[1] <= P.soc_T + P.soc_T_tol, name="term_hi")

    # objective (1.26): fuel (1.27), grid (1.28), BESS (1.29), curtailment (1.44), DR (1.43), shedding (1.42)
    nominal = (dt * cdg.sum() + dt * (inp.buy @ pimp) - dt * (inp.sell @ pexp)
               + P.c_deg * dt * (pch.sum() + pdis.sum()) + P.c_curt * dt * curt.sum()
               + P.c_dr * dt * drdn.sum() + P.voll * dt * shed.sum())
    penalties = big * E * slo.sum() + big * E * term_s.sum() + big * dr_s.sum()
    terminal_value = -P.v_E * E * soc[T] if hasB else 0.0  # linear value of stored energy at 24:00 (Section 1.8.1)

    alpha = None
    tie = 0.0
    # directional participation factors of the affine recourse (1.52): deficit (p) and surplus (m) shares sum to 1
    if spec.uses_ldr:
        alpha = {k: m.addMVar(T, lb=0.0, ub=1.0, name="a" + k) for k in ALPHA_P + ALPHA_M}
        m.addConstr(sum(alpha[k] for k in ALPHA_P) == 1, name="alpha_p")
        m.addConstr(sum(alpha[k] for k in ALPHA_M) == 1, name="alpha_m")
        m.addConstr(alpha["Gp"] <= g, name="aG_p_grid")
        m.addConstr(alpha["Gm"] <= g, name="aG_m_grid")
        m.addConstr(alpha["Dp"] <= u, name="aD_p_on")
        m.addConstr(alpha["Dm"] <= u, name="aD_m_on")
        if not hasB:
            m.addConstr(alpha["Bp"] == 0)
            m.addConstr(alpha["Bm"] == 0)
        dflt = default_alpha(g, hasB)
        tie = -spec.tie_eps * sum((dflt[k] @ alpha[k]) for k in ALPHA_P + ALPHA_M)
    alpha_used = alpha if alpha is not None else (default_alpha(g, hasB) if spec.kind != "det" else None)

    kind = spec.kind
    info: dict = {}
    if kind in ("det",):
        obj = nominal + penalties + terminal_value
    elif kind == "robust":
        obj = nominal + penalties + terminal_value + tie + _robust_layer(m, inp, spec, P, locals())
    elif kind == "saa":
        obj = penalties + tie + _scenario_layer(m, inp, spec, P, locals(), info)
    else:
        raise ValueError(kind)
    m.setObjective(obj, GRB.MINIMIZE)
    build_time = time.perf_counter() - tb
    m.optimize()
    status = m.Status
    ok = status == GRB.OPTIMAL or (status in (GRB.TIME_LIMIT, GRB.SUBOPTIMAL) and m.SolCount > 0)
    if not ok:
        raise RuntimeError(f"EMS solve failed: status {status} ({spec.kind}, T={T})")

    def X(v):
        return np.asarray(v.X, float)

    al = {k: np.clip(X(v), 0, 1) for k, v in alpha.items()} if alpha is not None else None
    el_vars = info.pop("_elastic_vars", [])
    sched = Schedule(
        u=np.round(X(u)), pdg=X(pdg), pch=X(pch), pdis=X(pdis), pimp=X(pimp), pexp=X(pexp),
        drdn=X(drdn), drup=X(drup), curt=X(curt), shed=X(shed), soc=X(soc), alpha=al,
        obj=float(m.ObjVal), status=status, runtime=float(m.Runtime), build_time=build_time,
        mipgap=float(m.MIPGap) if m.IsMIP else 0.0, nvars=m.NumVars, nbin=m.NumBinVars, ncons=m.NumConstrs,
        info=info,
    )
    sched.info["hit_time_limit"] = bool(status == GRB.TIME_LIMIT)
    sched.info["penalty_slack"] = float(X(slo).sum() + X(term_s).sum() + X(dr_s).sum())
    sched.info["robust_slack"] = float(sum(np.asarray(x.X, float).sum() for x in el_vars))
    return sched


def _robust_layer(m: gp.Model, inp: HorizonInput, spec: MethodSpec, P: Params, v: dict):
    # robust counterpart over the budgeted net-load set (1.20) by LP duality (RO, ARO, RMPC);
    # single-interval limits use min(Gamma, 1), SOC limits every prefix, gamma_prefix gives the budgets Gamma(i) of (1.57)
    T, dt = inp.T, P.dt
    a = v["alpha_used"]
    u, pdg, pch, pdis, pimp, pexp = v["u"], v["pdg"], v["pch"], v["pdis"], v["pimp"], v["pexp"]
    curt, shed, drdn, drup, soc, slo = v["curt"], v["shed"], v["drdn"], v["drup"], v["soc"], v["slo"]
    g, res, L, E, hasB = v["g"], v["res"], v["L"], v["E"], v["hasB"]
    bs = np.asarray(spec.bound_scale, float)
    if bs.ndim:
        bs = np.resize(bs, T) if bs.size < T else bs[:T]  # factors by lead time, truncated to the (shrinking) horizon
    Dp = bs * np.asarray(inp.dplus, float)
    Dm = bs * np.asarray(inp.dminus, float)
    Dp0, Dm0 = np.asarray(inp.dplus, float), np.asarray(inp.dminus, float)  # unit of the normalized errors z
    el, elE = [], []

    def ssE(n, name):
        # elastic slack of a robust SOC limit (kWh, priced at VOLL)
        if not spec.elastic:
            return 0.0
        x = m.addMVar(n, lb=0.0, name=name)
        elE.append(x)
        return x / max(E, 1e-9)

    def ss(n, name):
        # elastic slack of a robust limit (kW, priced at VOLL); 0 when the limit is hard
        if not spec.elastic:
            return 0.0
        x = m.addMVar(n, lb=0.0, name=name)
        el.append(x)
        return x
    if spec.gamma_prefix is None:
        Gam = spec.gamma * T
        G1 = min(Gam, 1.0)
        G1_0, G1_r, Gsoc = G1, G1, Gam
    else:
        Gv = np.asarray(spec.gamma_prefix, float)[:T]
        Gam = float(Gv[-1])
        G1 = np.minimum(Gv, 1.0)
        G1_0, G1_r, Gsoc = float(G1[0]), G1[1:], Gv
    m.addConstr(pdg + G1 * Dp * a["Dp"] <= P.dg_pmax * u + ss(T, "e_dg_max"), name="r_dg_max")
    m.addConstr(pdg - G1 * Dm * a["Dm"] + ss(T, "e_dg_min") >= P.dg_pmin * u, name="r_dg_min")
    m.addConstr(pdg[0] + G1_0 * Dp[0] * a["Dp"][0] - inp.p_prev <= P.dg_rup + ss(1, "e_ramp_up0"), name="r_ramp_up0")
    m.addConstr(inp.p_prev - pdg[0] + G1_0 * Dm[0] * a["Dm"][0] <= P.dg_rdn + ss(1, "e_ramp_dn0"), name="r_ramp_dn0")
    if T > 1:
        m.addConstr(pdg[1:] - pdg[:-1] + G1_r * (Dp[1:] * a["Dp"][1:] + Dm[:-1] * a["Dm"][:-1]) <= P.dg_rup + ss(T - 1, "e_ramp_up"),
                    name="r_ramp_up")
        m.addConstr(pdg[:-1] - pdg[1:] + G1_r * (Dm[1:] * a["Dm"][1:] + Dp[:-1] * a["Dp"][:-1]) <= P.dg_rdn + ss(T - 1, "e_ramp_dn"),
                    name="r_ramp_dn")
    m.addConstr(pdis - pch + G1 * Dp * a["Bp"] <= P.pdis_max + ss(T, "e_b_dis"), name="r_b_dis")
    m.addConstr(pdis - pch - G1 * Dm * a["Bm"] + ss(T, "e_b_ch") >= -P.pch_max, name="r_b_ch")
    m.addConstr(pimp - pexp + G1 * Dp * a["Gp"] <= P.imp_max * g + ss(T, "e_g_imp"), name="r_g_imp")
    m.addConstr(pimp - pexp - G1 * Dm * a["Gm"] + ss(T, "e_g_exp") >= -P.exp_max * g, name="r_g_exp")
    m.addConstr(shed + G1 * Dp * a["Sp"] <= L - drdn + drup + ss(T, "e_shed"), name="r_shed")
    m.addConstr(curt + G1 * Dm * a["Cm"] <= res + ss(T, "e_curt"), name="r_curt")
    if hasB and spec.soc_set is not None and spec.soc_set["kind"] == "ellipsoid":
        # SOC prefix limits over the ellipsoid {z: z' S^-1 z <= rho^2}, S = F F' + diag(d): the worst case of the first t
        # deviations is rho * sqrt(|p_t|^2 + sum_{i<t} d_i c_i^2) with p_t = sum_{i<t} F_i c_i (prefix sums);
        # valid (conservative) because the box and the sign restriction of the deficits are dropped
        Fm = np.asarray(spec.soc_set["F"], float)[:T]
        dd = np.asarray(spec.soc_set["d"], float)[:T]
        rho = float(spec.soc_set["rho"])
        kap = dt / (P.eta_d * E)
        K = Fm.shape[1]
        for side, (Dv, ak) in {"L": (Dp0, "Bp"), "U": (Dm0, "Bm")}.items():
            c = m.addMVar(T, lb=0.0, name=f"ell_c{side}")
            m.addConstr(c == Dv * a[ak], name=f"ell_cdef{side}")
            nrm = m.addMVar(T, lb=0.0, name=f"ell_n{side}")
            pf = m.addMVar((T, K), lb=-GRB.INFINITY, name=f"ell_p{side}")
            # r_t >= ||(r_{t-1}, sqrt(d_t) c_t)||: the diagonal part accumulated by a chain of 3-dimensional cones, so
            # the model stays O(T K) instead of O(T^2) quadratic terms
            r = m.addMVar(T, lb=0.0, name=f"ell_r{side}")
            for t in range(T):
                prev = pf[t - 1, :] if t else 0.0
                m.addConstr(pf[t, :] == prev + Fm[t] * c[t], name=f"ell_pdef{side}{t}")
                rq = float(dd[t]) * c[t] * c[t] + (r[t - 1] * r[t - 1] if t else 0.0)
                m.addConstr(rq <= r[t] * r[t], name=f"ell_rsoc{side}{t}")
                m.addConstr(pf[t, :] @ pf[t, :] + r[t] * r[t] <= nrm[t] * nrm[t], name=f"ell_soc{side}{t}")
            if side == "L":
                m.addConstr(soc[1:] + slo[1:] - kap * rho * nrm >= P.soc_min, name="e_socL")
            else:
                m.addConstr(soc[1:] + kap * rho * nrm <= P.soc_max + ssE(T, "e_socU"), name="e_socU")
    elif hasB and spec.soc_set is not None:
        # dynamic set z_t = phi z_{t-1} + sigma_t u_t, |u_t| <= u_max, sum_t |u_t| <= budget. The first t deviations enter
        # the SOC as sum_i c_i z_i = sum_s w_{t,s} u_s with w_{t,s} = w_{t-1,s} + sigma_s phi^(t-1-s) c_{t-1} >= 0, so the
        # worst case over box and budget is an LP dual like that of the budget set (exact for the dynamic set)
        phi, um, Bu = (float(spec.soc_set[k]) for k in ("phi", "u_max", "budget"))
        sg = np.asarray(spec.soc_set["sigma"], float)[:T]
        t_idx, tau_idx, Ssum = _pairs(T)
        npair = len(t_idx)
        kap = dt / (P.eta_d * E)
        gain = sg[tau_idx] * phi ** (t_idx - 1 - tau_idx)
        old = np.where(tau_idx < t_idx - 1)[0]  # pairs with a predecessor (t - 1, s)
        prev = (t_idx[old] - 1) * (t_idx[old] - 2) // 2 + tau_idx[old]
        step = sps.identity(npair, format="csr") - sps.csr_matrix((np.ones(len(old)), (old, prev)), shape=(npair, npair))
        for side, (Dv, ak) in {"L": (Dp0, "Bp"), "U": (Dm0, "Bm")}.items():
            w = m.addMVar(npair, lb=0.0, name=f"dyn_w{side}")
            m.addConstr(step @ w == (gain * Dv[t_idx - 1]) * a[ak][t_idx - 1], name=f"dyn_wdef{side}")
            lam = m.addMVar(T, lb=0.0, name=f"dyn_lam{side}")
            mu = m.addMVar(npair, lb=0.0, name=f"dyn_mu{side}")
            m.addConstr(lam[t_idx - 1] + mu - w >= 0, name=f"dyn_dual{side}")
            wcs = Bu * lam + um * (Ssum @ mu)
            if side == "L":
                m.addConstr(soc[1:] + slo[1:] - kap * wcs >= P.soc_min, name="d_socL")
            else:
                m.addConstr(soc[1:] + kap * wcs <= P.soc_max + ssE(T, "e_socU"), name="d_socU")
    elif hasB and Gam > 0:
        t_idx, tau_idx, Ssum = _pairs(T)
        npair = len(t_idx)
        kap = dt / (P.eta_d * E)
        lamL = m.addMVar(T, lb=0.0, name="lamL")
        muL = m.addMVar(npair, lb=0.0, name="muL")
        m.addConstr(lamL[t_idx - 1] + muL - Dp[tau_idx] * a["Bp"][tau_idx] >= 0, name="r_socL_dual")
        m.addConstr(soc[1:] + slo[1:] - kap * (Gsoc * lamL + Ssum @ muL) >= P.soc_min, name="r_socL")
        lamU = m.addMVar(T, lb=0.0, name="lamU")
        muU = m.addMVar(npair, lb=0.0, name="muU")
        m.addConstr(lamU[t_idx - 1] + muU - Dm[tau_idx] * a["Bm"][tau_idx] >= 0, name="r_socU_dual")
        m.addConstr(soc[1:] + kap * (Gsoc * lamU + Ssum @ muU) <= P.soc_max + ssE(T, "e_socU"), name="r_socU")
    kp = (inp.buy * a["Gp"] + P.mc_max * a["Dp"] + (P.c_deg + P.v_E / P.eta_d) * a["Bp"] + P.voll * a["Sp"])
    km = (-inp.sell * a["Gm"] - P.mc_min * a["Dm"] + (P.c_deg - P.v_E * P.eta_c) * a["Bm"]
          + P.c_curt * a["Cm"] + P.c_spill * a["Om"])
    lamC = m.addMVar(1, lb=0.0, name="lamC")
    muC = m.addMVar(T, lb=0.0, name="muC")
    m.addConstr(lamC + muC >= dt * Dp * kp, name="r_cost_p")
    m.addConstr(lamC + muC >= dt * Dm * km, name="r_cost_m")
    wc = Gam * lamC.sum() + muC.sum()
    if el or elE:
        # an unprotected kW (per interval) or kWh of SOC margin is priced at VOLL
        wc = wc + P.voll * dt * sum(x.sum() for x in el) + P.voll * sum(x.sum() for x in elE)
        v["info"]["_elastic_vars"] = el + elE
    if spec.recourse_reg > 0 and inp.mplus is not None and Gam > 0:
        wc = wc + spec.recourse_reg * dt * ((np.asarray(inp.mplus) * kp).sum() + (np.asarray(inp.mminus) * km).sum())
    if spec.price_robust and inp.dprice is not None:
        gp_frac = spec.gamma if spec.gamma_price is None else spec.gamma_price
        GamP = gp_frac * T
        lamP = m.addMVar(1, lb=0.0, name="lamP")
        muP = m.addMVar(T, lb=0.0, name="muP")
        m.addConstr(lamP + muP >= dt * np.asarray(inp.dprice) * (pimp + pexp), name="r_price")
        wc = wc + GamP * lamP.sum() + muP.sum()
    return wc


def _scenario_layer(m: gp.Model, inp: HorizonInput, spec: MethodSpec, P: Params, v: dict, info: dict):
    # scenario recourse under the participation policy: SO (Eq. 1.50)
    T, dt = inp.T, P.dt
    a = v["alpha_used"]
    u, pdg, pch, pdis, pimp, pexp = v["u"], v["pdg"], v["pch"], v["pdis"], v["pimp"], v["pexp"]
    curt, shed, drdn, soc = v["curt"], v["shed"], v["drdn"], v["soc"]
    g, E, hasB = v["g"], v["E"], v["hasB"]
    xi = np.asarray(inp.xi, float)
    S = xi.shape[0]
    p = np.asarray(inp.prob, float)
    p = p / p.sum()
    xp = np.maximum(xi, 0.0)
    xm = np.maximum(-xi, 0.0)
    pG = (pimp - pexp) + xp * a["Gp"] - xm * a["Gm"]
    pD = pdg + xp * a["Dp"] - xm * a["Dm"]
    pB = (pdis - pch) + xp * a["Bp"] - xm * a["Bm"]
    viol = m.addMVar((6, S, T), lb=0.0, name="viol")
    m.addConstr(pD - P.dg_pmax * u <= viol[0], name="s_dg_max")
    m.addConstr(P.dg_pmin * u - pD <= viol[1], name="s_dg_min")
    m.addConstr(pB - P.pdis_max <= viol[2], name="s_b_dis")
    m.addConstr(-P.pch_max - pB <= viol[3], name="s_b_ch")
    m.addConstr(pG - P.imp_max * g <= viol[4], name="s_g_imp")
    m.addConstr(-P.exp_max * g - pG <= viol[5], name="s_g_exp")
    cdgS = m.addMVar((S, T), lb=0.0, name="cdgS")
    pk = np.linspace(P.dg_pmin, P.dg_pmax, P.dg_segments)
    for k, p0 in enumerate(pk):
        m.addConstr(cdgS >= (2 * P.dg_a * p0 + P.dg_b) * pD + (P.dg_c - P.dg_a * p0 ** 2) * u, name=f"s_dgcost{k}")
    cG = m.addMVar((S, T), lb=-GRB.INFINITY, name="cG")
    m.addConstr(cG >= dt * np.asarray(inp.buy_s) * pG, name="s_gcost_b")
    m.addConstr(cG >= dt * np.asarray(inp.sell_s) * pG, name="s_gcost_s")
    cost = (dt * cdgS.sum(axis=1) + cG.sum(axis=1)
            + P.c_deg * dt * ((pch + pdis).sum() + (xp * a["Bp"] + xm * a["Bm"]).sum(axis=1))
            + P.c_curt * dt * (curt.sum() + (xm * a["Cm"]).sum(axis=1))
            + P.c_dr * dt * drdn.sum()
            + P.voll * dt * (shed.sum() + (xp * a["Sp"]).sum(axis=1))
            + P.c_spill * dt * (xm * a["Om"]).sum(axis=1)
            + P.voll * dt * viol.sum(axis=0).sum(axis=1))
    if hasB:
        DL = m.addMVar((S, T + 1), lb=-GRB.INFINITY, name="DL")
        DU = m.addMVar((S, T + 1), lb=-GRB.INFINITY, name="DU")
        m.addConstr(DL[:, 0] == 0)
        m.addConstr(DU[:, 0] == 0)
        m.addConstr(DL[:, 1:] - DL[:, :-1] == (dt / E) * ((1 / P.eta_d) * xp * a["Bp"] - P.eta_c * xm * a["Bm"]), name="s_DL")
        m.addConstr(DU[:, 1:] - DU[:, :-1] == (dt / E) * (P.eta_c * xp * a["Bp"] - (1 / P.eta_d) * xm * a["Bm"]), name="s_DU")
        vs = m.addMVar((2, S, T), lb=0.0, name="viol_soc")
        socL = soc[1:] - DL[:, 1:]
        socU = soc[1:] - DU[:, 1:]
        m.addConstr(P.soc_min - socL <= vs[0], name="s_socL")
        m.addConstr(socU - P.soc_max <= vs[1], name="s_socU")
        cost = cost + P.voll * E * vs.sum(axis=0).sum(axis=1) - P.v_E * E * (soc[T] - DL[:, T])
    C = m.addMVar(S, lb=-GRB.INFINITY, name="scen_cost")
    m.addConstr(C == cost, name="scen_cost_def")
    return p @ C


def nominal_plan_cost(s: Schedule, buy: np.ndarray, sell: np.ndarray, P: Params) -> float:
    # planned cost C^plan: the schedule under the forecast, exact quadratic fuel cost, terminal correction (Section 1.8.1)
    dt = P.dt
    n = len(s.pdg)
    c = (P.dg_a * s.pdg ** 2 + P.dg_b * s.pdg + P.dg_c * s.u).sum() * dt
    c += (np.asarray(buy)[:n] * s.pimp - np.asarray(sell)[:n] * s.pexp).sum() * dt
    c += P.c_deg * (s.pch + s.pdis).sum() * dt + P.c_curt * s.curt.sum() * dt + P.c_dr * s.drdn.sum() * dt
    c += P.voll * s.shed.sum() * dt
    if P.has_bess:
        c += P.v_E * P.E * (P.soc_T - s.soc[-1])
    return float(c)
