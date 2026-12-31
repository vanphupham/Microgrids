"""Section 1.6: robust MPC (RMPC, Eq. 1.61) re-solved every 15 min with a horizon shrinking to 24:00; gamma = 0 gives MPC."""
from __future__ import annotations

import re

import numpy as np

from .s1_4_milp_core import MethodSpec, nominal_plan_cost, solve_ems
from .s1_5_robust import _scale
from .s1_8_config import Params
from .s1_8_inputs import rolling_input
from .s1_8_realtime_controller import PlantState


class RMPC:
    def __init__(self, case, bundle, P: Params, horizon_h: float = 24.0, gamma: float = 0.5,
                 horizon_dependent: bool = True, price_robust: bool = False, solver=None, kind: str = "robust",
                 bound_scale: float = 1.0, gamma_prefix=None, elastic: bool = False, soc_set: dict | None = None):
        self.case = bundle.ensure_rolling(case)
        self.bundle = bundle
        self.P = P
        self.Hs = int(round(horizon_h * 4))
        self.spec = MethodSpec(kind, gamma=gamma, price_robust=price_robust, label="RMPC",
                               bound_scale=_scale(bound_scale),
                               gamma_prefix=None if gamma_prefix is None else tuple(gamma_prefix),
                               elastic=bool(elastic), soc_set=soc_set)
        self.dyn = horizon_dependent
        self.solver = solver
        self.last = None
        self.first_plan_nominal = float("nan")
        self.first_plan = None

    def decide(self, t: int, st: PlantState):
        n = min(self.Hs, 96 - t)
        inp, fc_t = rolling_input(self.case, self.bundle, self.P, t, n, st, self.dyn)
        if self.last is not None:
            prev, t0 = self.last
            shift = prev.u[t - t0:]
            if shift.size:
                inp.u_start = np.concatenate([shift, np.repeat(shift[-1:], max(0, n - shift.size))])[:n]
        info = {"failed": 0}
        try:
            s = solve_ems(inp, self.spec, self.P, self.solver)
            self.last = (s, t)
            if t == 0:
                self.first_plan_nominal = nominal_plan_cost(s, inp.buy, inp.sell, self.P)
                self.first_plan = (s, inp.buy.copy(), inp.sell.copy())
            dec = s.step(0)
            info.update(runtime=s.runtime, build_time=s.build_time, nvars=s.nvars, nbin=s.nbin, ncons=s.ncons,
                        time_limit=int(s.info.get("hit_time_limit", False)), status=int(s.status), mipgap=float(s.mipgap))
        except RuntimeError as exc:
            # failed solve: keep the previous plan shifted by one step, else a zero set-point for the real-time controller
            info["failed"] = 1
            mt = re.search(r"status (\d+)", str(exc))
            info["status"] = int(mt.group(1)) if mt else -1
            if self.last is not None and t - self.last[1] < self.last[0].u.size:
                dec = self.last[0].step(t - self.last[1])
            else:
                dec = {"u": 0, "pdg": 0.0, "pb": 0.0, "drdn": 0.0, "drup": 0.0, "curt": 0.0, "shed": 0.0, "alpha": None}
            info.update(runtime=np.nan, build_time=np.nan)
        return dec, fc_t, info
