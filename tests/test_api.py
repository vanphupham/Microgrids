"""Tests of the reader API (src/api.py); the day test reproduces Table 1.23."""
import math

from src import api
from tests._env import needs, run_module


def test_method_codes_parse():
    assert api.method_spec("DET")["label"] == "DET"
    assert api.method_spec("RO-2S@0.5")["label"] == "RO-2S@G0.50"
    assert api.method_spec("RMPC@G0.25")["label"] == "RMPC@G0.25"
    assert api.method_spec("RMPC@0")["label"] == "DMPC"
    for bad in ("RO-2S", "DET@0.5", "RMPC@1.5", "FOO"):
        try:
            api.method_spec(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")


@needs("data", "solver")
def test_day_reproduces_chapter_table():
    """Representative S9 day of the chapter (5 September 2017): DET realized cost 1759.5 USD, 251.7 kWh not served."""
    s, d = api.simulate(api.case("S9", date="2017-09-05"), "DET")
    assert math.isclose(s["cost_usd"], 1759.5, rel_tol=5e-3), s["cost_usd"]
    assert math.isclose(s["ens_kwh"], 251.7, rel_tol=5e-3), s["ens_kwh"]
    assert len(d) == 96 and {"P_DG", "P_shed", "SOC_next"} <= set(d.columns)
    bal = (d.P_DG + d.PV_av + d.WT_av + d.P_dis + d.P_imp) - (d.L + d.P_ch + d.P_exp + d.P_curt - d.P_DR - d.P_shed + d.P_spill)
    assert bal.abs().max() < 1e-6


@needs("data", "solver")
def test_custom_planner_runs():
    from src.s1_7_6_inputs import day_ahead_input
    from src.s1_4_milp_core import MethodSpec, solve_ems

    def planner(case, bundle, P):
        return solve_ems(day_ahead_input(case, bundle, P, bounds=False), MethodSpec("det"), P, dict(bundle.cfg.experiment.solver))

    s_custom, _ = api.simulate(api.case("S1", date="2017-06-19"), planner)
    s_det, _ = api.simulate(api.case("S1", date="2017-06-19"), "DET")
    assert math.isclose(s_custom["cost_usd"], s_det["cost_usd"], rel_tol=2e-3)


if __name__ == "__main__":
    import sys
    sys.exit(1 if run_module(dict(globals())) else 0)
