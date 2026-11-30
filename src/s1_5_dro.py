"""Section 1.5.5: Wasserstein distributionally robust EMS (DRO) over the support of the design scenarios."""
from __future__ import annotations

from .s1_4_milp_core import MethodSpec, solve_ems
from .s1_7_1_config import Params
from .s1_7_6_inputs import day_ahead_input
from .s1_7_6_realtime_controller import OpenLoop


def plan_dro(case, bundle, P: Params, theta: float, n_design=30, seed=1, solver=None):
    scen = bundle.scenario_set(case.day, n_design, seed, grid=case.grid)
    inp = day_ahead_input(case, bundle, P, scen=scen)
    sched = solve_ems(inp, MethodSpec("dro", theta=theta, label="M6"), P, solver)
    return OpenLoop(sched, case.f_da), sched
