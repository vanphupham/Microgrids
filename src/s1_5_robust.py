"""Section 1.5.4: budgeted robust day-ahead EMS with predetermined (RO) or affine (ARO) recourse."""
from __future__ import annotations

from .s1_4_milp_core import MethodSpec, solve_ems
from .s1_7_1_config import Params
from .s1_7_6_inputs import day_ahead_input
from .s1_7_6_realtime_controller import OpenLoop


def plan_robust(case, bundle, P: Params, gamma: float = 0.5, horizon_dependent: bool = True,
                price_robust: bool = False, solver=None, ldr: bool = True, bound_scale: float = 1.0,
                gamma_prefix=None):
    # ldr=True: ARO (code RO-2S), participation factors (1.52) optimised with the schedule;
    # ldr=False: RO (code RO-B), fixed recourse (PCC when connected, BESS when islanded)
    inp = day_ahead_input(case, bundle, P, horizon_dependent=horizon_dependent)
    spec = MethodSpec("robust", gamma=gamma, price_robust=price_robust, ldr=ldr, label=f"M4_G{gamma:.2f}",
                      bound_scale=float(bound_scale), gamma_prefix=None if gamma_prefix is None else tuple(gamma_prefix))
    sched = solve_ems(inp, spec, P, solver)
    return OpenLoop(sched, case.f_da), sched
