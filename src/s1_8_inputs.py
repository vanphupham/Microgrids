"""Section 1.8.1: planning inputs shared by all methods (day-ahead issue at 00:00, rolling issue every 15 min)."""
from __future__ import annotations

import numpy as np

from .s1_4_milp_core import HorizonInput
from .s1_8_config import Params
from .s1_8_realtime_controller import ActualBess, PlantState


def _grid_view(case, t):
    from .s1_8_scenarios import grid_view
    return grid_view(case, t)


def day_ahead_input(case, bundle, P: Params, source: str = "forecast", scen: dict | None = None,
                    bounds: bool = True, horizon_dependent: bool = True) -> HorizonInput:
    # source="actual": realized data for PF
    f = case.f_da
    if source == "actual":
        load, flex, pv, wind, buy, sell = case.load, case.load_flex, case.pv, case.wind, case.buy, case.sell
    else:
        load, flex, pv, wind, buy, sell = f["load"], f["load_flex"], f["pv"], f["wind"], f["buy"], f["sell"]
    inp = HorizonInput(T=96, load=np.asarray(load, float), load_flex=np.asarray(flex, float), pv=np.asarray(pv, float),
                       wind=np.asarray(wind, float), buy=np.asarray(buy, float), sell=np.asarray(sell, float),
                       grid=np.asarray(case.grid if source == "actual" else _grid_view(case, 0), float), soc0=P.soc0,
                       p_prev=0.0, u_prev=0, dr_balance0=0.0,
                       end_of_day=True)
    if bounds and source != "actual":
        um = bundle.um
        dyn0 = um.dyn
        um.dyn = horizon_dependent
        inp.dplus, inp.dminus = um.bounds(case.k0, 96, "net")
        inp.dprice, _ = um.bounds(case.k0, 96, "price")
        um.dyn = dyn0
        inp.mplus, inp.mminus = um.expected_abs(case.k0, 96, "net")
    if scen is not None:
        inp.xi = scen["xi"]
        inp.buy_s = inp.buy[None, :] + scen["dprice"]
        inp.sell_s = inp.sell[None, :] + scen["dprice"]
        inp.prob = scen["prob"]
    return inp


def rolling_input(case, bundle, P: Params, t: int, n: int, st: PlantState,
                  horizon_dependent: bool = True) -> tuple[HorizonInput, dict]:
    # MPC/RMPC at quarter-hour t: latest hourly forecast, horizon n <= 96 - t (shrinking to 24:00)
    Hloc, r = divmod(t, 4)
    F = case.F15_day
    sl = slice(r, r + n)
    load = F["load"][Hloc, sl]
    pv = F["pv"][Hloc, sl]
    wind = F["wind"][Hloc, sl]
    price = F["price"][Hloc, sl]
    k = case.k0 + t
    idx = slice(k, k + n)
    share = bundle.fc.flex_share_for(bundle.month[idx], bundle.weekend[idx], bundle.tod[idx])
    tou = case.tou[t:t + n]
    end = t + n >= 96
    rest = 0.0
    if not end:
        rest_load = F["load"][Hloc, r + n:r + (96 - t)]
        k2 = slice(k + n, case.k0 + 96)
        rest_share = bundle.fc.flex_share_for(bundle.month[k2], bundle.weekend[k2], bundle.tod[k2])
        rest = float(P.rho_dr * (rest_load * rest_share).sum() * P.dt)
    inp = HorizonInput(T=n, load=load, load_flex=load * share, pv=pv, wind=wind, buy=price + tou, sell=price.copy(),
                       grid=np.asarray(_grid_view(case, t)[t:t + n], float), soc0=float(st.soc), p_prev=float(st.p_prev),
                       u_prev=int(st.u_prev), dr_balance0=float(st.dr_balance), end_of_day=end, dr_recover_cap=rest)
    um = bundle.um
    dyn0 = um.dyn
    um.dyn = horizon_dependent
    inp.dplus, inp.dminus = um.bounds(k, n, "net")
    inp.dprice, _ = um.bounds(k, n, "price")
    um.dyn = dyn0
    inp.mplus, inp.mminus = um.expected_abs(k, n, "net")
    fc_t = {"load": float(load[0]), "pv": float(pv[0]), "wind": float(wind[0])}
    return inp, fc_t


def oracle_params(case, P: Params) -> Params:
    B = ActualBess.from_params(P, case.bess_energy_factor, case.bess_rte_drop)
    return P.with_(E=B.E, eta_c=B.eta_c, eta_d=B.eta_d)
