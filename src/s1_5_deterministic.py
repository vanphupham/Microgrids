"""Section 1.5 (Table 1.8): perfect-forecast reference PF and deterministic day-ahead EMS DET."""
from __future__ import annotations

from .s1_4_milp_core import MethodSpec, solve_ems
from .s1_7_1_config import Params
from .s1_7_6_inputs import day_ahead_input, oracle_params
from .s1_7_6_realtime_controller import OpenLoop


def plan_oracle(case, bundle, P: Params, solver=None):
    # PF: realized PV, wind, load, prices and the true (plant) BESS; a reference, not deployable
    Po = oracle_params(case, P)
    inp = day_ahead_input(case, bundle, Po, source="actual")
    sched = solve_ems(inp, MethodSpec("det", label="M0"), Po, solver)
    fc_used = {"load": case.load, "pv": case.pv, "wind": case.wind}
    return OpenLoop(sched, fc_used), sched, Po


def plan_deterministic(case, bundle, P: Params, solver=None):
    inp = day_ahead_input(case, bundle, P, bounds=False)
    sched = solve_ems(inp, MethodSpec("det", label="M1"), P, solver)
    return OpenLoop(sched, case.f_da), sched
