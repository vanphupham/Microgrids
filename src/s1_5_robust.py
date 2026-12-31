"""Section 1.5: budgeted robust day-ahead EMS with predetermined (RO) or affine (ARO) recourse."""
from __future__ import annotations

from .s1_4_milp_core import MethodSpec, solve_ems
from .s1_8_config import Params
from .s1_8_inputs import day_ahead_input
from .s1_8_realtime_controller import OpenLoop


def _scale(bound_scale):
    # scalar factor, or one factor per lead time (Bonferroni set)
    return tuple(float(x) for x in bound_scale) if hasattr(bound_scale, "__len__") else float(bound_scale)


def plan_robust(case, bundle, P: Params, gamma: float = 0.5, horizon_dependent: bool = True,
                price_robust: bool = False, solver=None, ldr: bool = True, bound_scale: float = 1.0,
                gamma_prefix=None, elastic: bool = False, soc_set: dict | None = None):
    # ldr=True: ARO, affine recourse (Eq. 1.57) optimised with the schedule;
    # ldr=False: RO, fixed recourse (PCC when connected, BESS when islanded)
    inp = day_ahead_input(case, bundle, P, horizon_dependent=horizon_dependent)
    spec = MethodSpec("robust", gamma=gamma, price_robust=price_robust, ldr=ldr, label="ARO" if ldr else "RO",
                      bound_scale=_scale(bound_scale), gamma_prefix=None if gamma_prefix is None else tuple(gamma_prefix),
                      elastic=bool(elastic), soc_set=soc_set)
    sched = solve_ems(inp, spec, P, solver)
    return OpenLoop(sched, case.f_da), sched
