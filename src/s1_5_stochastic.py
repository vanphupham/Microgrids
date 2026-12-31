"""Section 1.5: two-stage stochastic day-ahead EMS (SO) on the design scenarios."""
from __future__ import annotations

from .s1_4_milp_core import MethodSpec, solve_ems
from .s1_8_config import Params
from .s1_8_inputs import day_ahead_input
from .s1_8_scenarios import grid_view
from .s1_8_realtime_controller import OpenLoop


def plan_stochastic(case, bundle, P: Params, n_design: int = 30, seed: int = 1, solver=None):
    scen = bundle.scenario_set(case.day, n_design, seed, grid=grid_view(case, 0))
    inp = day_ahead_input(case, bundle, P, scen=scen)
    sched = solve_ems(inp, MethodSpec("saa", label="SO"), P, solver)
    sched.info["n_scenarios"] = len(scen["prob"])
    return OpenLoop(sched, case.f_da), sched
