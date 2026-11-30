"""Section 1.5.1-1.5.3: stochastic (SO), chance-constrained (CCO), and mean-CVaR (CVaR) EMS on the design scenarios."""
from __future__ import annotations

from .s1_4_milp_core import MethodSpec, solve_ems
from .s1_7_1_config import Params
from .s1_7_6_inputs import day_ahead_input
from .s1_7_6_realtime_controller import OpenLoop


def plan_scenario_method(case, bundle, P: Params, spec: MethodSpec, n_design: int, seed: int, solver=None):
    scen = bundle.scenario_set(case.day, n_design, seed, grid=case.grid)
    inp = day_ahead_input(case, bundle, P, scen=scen)
    sched = solve_ems(inp, spec, P, solver)
    sched.info["n_scenarios"] = len(scen["prob"])
    return OpenLoop(sched, case.f_da), sched


def plan_stochastic(case, bundle, P, n_design=30, seed=1, solver=None):
    return plan_scenario_method(case, bundle, P, MethodSpec("saa", label="M2"), n_design, seed, solver)


def plan_cvar(case, bundle, P, beta=0.5, alpha=0.95, n_design=30, seed=1, solver=None):
    return plan_scenario_method(case, bundle, P, MethodSpec("cvar", beta=beta, alpha_cvar=alpha, label="M3a"),
                                n_design, seed, solver)


def plan_chance(case, bundle, P, eps=0.05, n_design=30, seed=1, solver=None):
    return plan_scenario_method(case, bundle, P, MethodSpec("cc", eps_cc=eps, label="M3b"), n_design, seed, solver)
