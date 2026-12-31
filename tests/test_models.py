"""Correctness tests of the uncertainty sets, the robust layer, and the statistics (small problems, no dataset)."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.s1_8_joint_sets import bonferroni, calibrate_all, conformal_box, conformal_quantile, ellipsoid, member
from src.s1_8_scenarios import grid_view
from src.s1_8_metrics import holm


def _full_solver() -> bool:
    # the version of gurobipy installed by pip stops at 2000 variables and at small conic models
    try:
        import gurobipy as gp
        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as m:
            m.addVars(2500)
            m.optimize()
        return True
    except Exception:
        return False


needs_solver = pytest.mark.skipif(not _full_solver(), reason="needs a full Gurobi installation")


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    adj = holm(p)
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_conformal_quantile_rank_and_cap():
    v, exact = conformal_quantile(np.arange(1, 20), 0.9)  # n = 19, rank ceil(20 * 0.9) = 18
    assert v == 18 and exact
    v, exact = conformal_quantile(np.arange(1, 10), 0.95)  # rank 10 > n = 9
    assert v == 9 and not exact


def _ar1(n, T, phi, seed):
    rng = np.random.default_rng(seed)
    z = np.zeros((n, T))
    z[:, 0] = rng.normal(size=n)
    for h in range(1, T):
        z[:, h] = phi * z[:, h - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=n)
    return 0.5 * z


def test_joint_sets_reach_target_coverage_out_of_sample():
    zc, zt = _ar1(3000, 24, 0.9, 0), _ar1(3000, 24, 0.9, 1)
    res = calibrate_all(zc, zt, levels=(0.9,))
    for name in ("confbox90", "bonf90", "ell90"):
        st = res["sets"][name]
        assert st["coverage_calibration"] >= 0.9 - 1e-9
        assert abs(st["coverage_test"] - 0.9) < 0.03 or st["coverage_test"] > 0.9
    # Bonferroni is conservative under positive dependence
    assert res["sets"]["bonf90"]["coverage_test"] > res["sets"]["confbox90"]["coverage_test"]


def test_ellipsoid_membership_consistent_with_radius():
    z = _ar1(500, 8, 0.5, 2)
    st = ellipsoid(z, 0.9)
    L = np.asarray(st["chol"])
    q = (np.linalg.solve(L, z.T) ** 2).sum(axis=0)
    box = np.abs(z).max(axis=1) <= st["bound_scale"] + 1e-12
    assert np.array_equal(member(z, st), box & (q <= st["rho"] ** 2 + 1e-12))
    assert conformal_box(z, 0.9)["kind"] == "box" and len(bonferroni(z, 0.9)["bound_scale"]) == 8


def test_grid_view_hides_unannounced_islanding():
    g = np.ones(96)
    g[60:70] = 0
    case = SimpleNamespace(grid=g, island_notice_steps=4)
    assert grid_view(case, 0).min() == 1
    assert grid_view(case, 55).min() == 1
    assert grid_view(case, 56)[60:70].max() == 0
    case.island_notice_steps = None
    assert grid_view(case, 0)[60:70].max() == 0


def _small_input(T=8, island=True):
    from src.s1_4_milp_core import HorizonInput
    g = np.ones(T)
    if island:
        g[2:6] = 0
    return HorizonInput(T=T, load=np.full(T, 300.0), load_flex=np.full(T, 30.0), pv=np.full(T, 50.0),
                        wind=np.full(T, 20.0), buy=np.full(T, 0.1), sell=np.full(T, 0.05), grid=g, soc0=0.5,
                        dplus=np.full(T, 400.0), dminus=np.full(T, 400.0), mplus=np.full(T, 20.0),
                        mminus=np.full(T, 20.0))


def _params():
    from src.s1_8_config import load_config, params_from_cfg
    return params_from_cfg(load_config(), v_E=0.08)


@needs_solver
def test_elastic_ro_solves_where_hard_ro_is_infeasible():
    from src.s1_4_milp_core import MethodSpec, solve_ems
    P, inp = _params(), _small_input()
    hard = MethodSpec("robust", gamma=1.0, ldr=False)
    try:
        solve_ems(inp, hard, P, {"time_limit_s": 30})
        hard_ok = True
    except RuntimeError:
        hard_ok = False
    s = solve_ems(inp, MethodSpec("robust", gamma=1.0, ldr=False, elastic=True), P, {"time_limit_s": 30})
    assert not hard_ok and s.info["robust_slack"] > 0


@needs_solver
def test_ellipsoid_layer_solves_and_tightens_soc():
    from src.s1_4_milp_core import MethodSpec, solve_ems
    P, inp = _params(), _small_input(island=False)
    inp.dplus = inp.dminus = np.full(8, 40.0)
    S = 0.25 * (0.8 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8))))
    from src.s1_8_joint_sets import factor_covariance
    F, d = factor_covariance(S, 3)
    ell = {"kind": "ellipsoid", "F": F, "d": d, "rho": 2.0}
    base = solve_ems(inp, MethodSpec("robust", gamma=0.0, elastic=True), P, {"time_limit_s": 30})
    s = solve_ems(inp, MethodSpec("robust", gamma=0.0, elastic=True, soc_set=ell), P, {"time_limit_s": 30})
    assert s.obj >= base.obj - 1e-6


def test_factor_covariance_keeps_diagonal_and_is_close():
    from src.s1_8_joint_sets import factor_covariance
    S = 0.25 * (0.9 ** np.abs(np.subtract.outer(np.arange(24), np.arange(24))))
    F, d = factor_covariance(S, 8)
    A = F @ F.T + np.diag(d)
    assert np.allclose(np.diag(A), np.diag(S), rtol=1e-6)
    assert np.abs(A - S).max() < 0.05 * S.max()


def test_dynamic_set_coverage_and_shape():
    zc, zt = _ar1(3000, 24, 0.9, 3), _ar1(3000, 24, 0.9, 4)
    st = calibrate_all(zc, zt, levels=(0.9,))["sets"]["dyn90"]
    assert abs(st["phi"] - 0.9) < 0.03
    assert st["coverage_calibration"] >= 0.9 - 1e-9
    assert abs(st["coverage_test"] - 0.9) < 0.03
    assert len(st["bound_scale"]) == 24 and max(st["bound_scale"]) <= st["box"] + 1e-12


def _soc_worst(st, c, t):
    # worst sum_i c_i z_i over the first t lead times
    if st["kind"] == "dynamic":
        from src.s1_8_joint_sets import worst_innovations
        w = [st["sigma"][s] * sum(st["phi"] ** (i - s) * c[i] for i in range(s, t)) for s in range(t)]
        return worst_innovations(np.array(w), st["u_max"], st["budget"])
    S = st["F"] @ st["F"].T + np.diag(st["d"])
    return st["rho"] * np.sqrt(c[:t] @ S[:t, :t] @ c[:t])


@needs_solver
def test_soc_sets_protect_exactly_their_worst_case():
    # islanded, so that the BESS carries the deviations; the set is defined on z = e / dplus, whatever bound_scale is
    from src.s1_4_milp_core import MethodSpec, solve_ems
    from src.s1_8_joint_sets import factor_covariance
    P, T = _params(), 8
    inp = _small_input()
    inp.grid = np.zeros(T)
    inp.dplus = inp.dminus = np.full(T, 60.0)
    F, d = factor_covariance(0.25 * (0.8 ** np.abs(np.subtract.outer(np.arange(T), np.arange(T)))), 3)
    kap = P.dt / (P.eta_d * P.E)
    for st in ({"kind": "ellipsoid", "F": F, "d": d, "rho": 2.5},
               {"kind": "dynamic", "phi": 0.8, "sigma": np.full(T, 0.4), "u_max": 2.0, "budget": 5.0}):
        s = solve_ems(inp, MethodSpec("robust", gamma=0.5, elastic=True, soc_set=st, bound_scale=1.7, ldr=False), P,
                      {"time_limit_s": 30, "mip_gap": 1e-6})
        assert s.info["robust_slack"] < 1e-5 and s.info["penalty_slack"] < 1e-5
        for t in range(1, T + 1):
            assert s.soc[t] - kap * _soc_worst(st, np.full(T, 60.0), t) >= P.soc_min - 1e-5
            assert s.soc[t] + kap * _soc_worst(st, np.full(T, 60.0), t) <= P.soc_max + 1e-5


def test_upsampling_preserves_the_hourly_mean():
    from src.s1_8_data import upsample_mean_preserving
    x = np.clip(np.random.default_rng(0).normal(0.5, 0.4, 200), 0, 1)
    y = upsample_mean_preserving(x, 4, 0.0, 1.0)
    assert np.allclose(y.reshape(-1, 4).mean(axis=1), x, atol=1e-9)
    assert y.min() >= 0 and y.max() <= 1
