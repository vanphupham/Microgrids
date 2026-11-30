"""Section 1.8: checks of the stored results in results/guide (no dataset, no solver)."""
import json
import math

import pandas as pd

from tests._env import ROOT, run_module

M = ROOT / "results" / "guide" / "metrics"


def _agg(method: str, scenario: str = "TEST", kappa: float = 1.0) -> pd.Series:
    a = pd.read_csv(M / "aggregate.csv")
    r = a[(a.method == method) & (a.scenario == scenario) & (a.kappa == kappa)]
    assert len(r) == 1, (method, scenario, kappa)
    return r.iloc[0]


def test_main_campaign_headline_numbers():
    """Tables of the out-of-sample evaluation at kappa = 1 (1000 test trajectories)."""
    det, mpc, aro, rmpc = (_agg(m) for m in ("DET", "DMPC", "RO-2S@G0.50", "RMPC@G0.50"))
    assert det.N == mpc.N == aro.N == rmpc.N == 1000
    assert math.isclose(det.Cadj_mean, 409.9, abs_tol=0.05)
    assert math.isclose(mpc.Cadj_mean, 373.7, abs_tol=0.05)
    assert math.isclose(100 * (mpc.Cadj_mean / det.Cadj_mean - 1), -8.8, abs_tol=0.05)
    assert math.isclose(100 * det.r_shed, 11.1, abs_tol=0.05) and math.isclose(100 * aro.r_shed, 1.4, abs_tol=0.05)
    assert math.isclose(100 * mpc.r_override, 87.0, abs_tol=0.05) and math.isclose(100 * rmpc.r_override, 21.8, abs_tol=0.05)
    assert det.r_viol == mpc.r_viol == aro.r_viol == rmpc.r_viol == 0.0


def test_joint_coverage_of_the_uncertainty_sets():
    """Marginal 95 % bounds cover about 60 % of the daily net-load trajectories, the trajectory-level sets 90-92 %."""
    s = json.load(open(ROOT / "results" / "guide" / "config" / "revision_sets.json"))
    assert s["n_calibration_days"] == 646 and s["n_test_days"] == 220
    assert math.isclose(s["marginal_bounds_test_coverage"]["gamma0.50"], 131 / 220)
    assert math.isclose(s["box95"]["coverage_test"], 197 / 220)
    assert math.isclose(s["cum95"]["coverage_test"], 203 / 220)
    assert math.isclose(s["box95"]["bound_scale"], 1.758, abs_tol=5e-4)
    assert math.isclose(s["cum95"]["bound_scale"], 2.160, abs_tol=5e-4)
    assert math.isclose(s["cum95"]["gamma_total_fraction"], 0.437, abs_tol=5e-4)


def test_trajectory_level_calibration_results():
    c = pd.read_csv(M / "revision_cal.csv").set_index(["family", "set"])
    assert math.isclose(c.loc[("ARO", "box95"), "dC_plan_pct"], 10.44, abs_tol=0.005)
    assert math.isclose(c.loc[("ARO", "cum95"), "dC_plan_pct"], 13.92, abs_tol=0.005)
    assert c.loc[("RMPC", "cum95"), "N"] == 300 and c.loc[("RMPC", "box95"), "N"] == 1000
    p = pd.read_csv(M / "revision_cal_paired.csv")
    shed = p[p.metric == "shed_event"]
    assert ((shed.lo <= 0) & (shed.hi >= 0)).all(), "no trajectory-level set changes the shedding rate distinguishably"


def test_historical_days_and_sensitivity():
    r = pd.read_csv(M / "revision_real.csv").set_index("label")
    assert (r.N == 220).all()
    assert math.isclose(r.loc["MPC", "C_op_adj"], 367.39, abs_tol=0.005)
    assert r.loc["RO$_{0.50}$", "r_shed"] == 0.0
    s = pd.read_csv(M / "revision_sens.csv")
    assert set(s.group) == {"VOLL (USD/kWh)", "BESS energy (kWh)"} and (s.N == 300).all()
    for _, d in s.groupby(["group", "value"]):
        x = d.set_index("label").C_op_adj.drop("PF")
        assert set(x.nsmallest(2).index) == {"MPC", "RMPC$_{0.50}$"} and x.idxmax() == "DET"
    m = pd.read_csv(M / "revision_sens_methods.csv")
    so10 = m[(m.family == "SO") & (m.setting == "ns=10")].iloc[0]
    assert so10.dC_lo > 0 and so10.dshed_lo > 0


if __name__ == "__main__":
    import sys
    sys.exit(1 if run_module(dict(globals())) else 0)
