"""Sections 1.4-1.7.6: correctness tests of the planning models and the plant (most need the dataset and Gurobi)."""
import copy

import numpy as np

try:
    import pytest
except ImportError:
    pytest = None


def _fixture(fn):
    return pytest.fixture(scope="module")(fn) if pytest else fn

from src.s1_7_2_data import upsample_mean_preserving
from tests._env import needs, run_module


def test_upsampling_preserves_hourly_mean_and_bounds():
    rng = np.random.default_rng(0)
    x = np.clip(rng.normal(0.5, 0.4, 200), 0, 1)
    x[20:30] = 1.0
    x[50:60] = 0.0
    y = upsample_mean_preserving(x, 4, 0.0, 1.0)
    assert np.allclose(y.reshape(-1, 4).mean(axis=1), x, atol=1e-9)
    assert y.min() >= 0 and y.max() <= 1


@_fixture
def bundle():
    from src.s1_7_4_scenarios import DataBundle
    return DataBundle()


@needs("data", "solver")
def test_oracle_replay_is_exact(bundle):
    from src.s1_5_deterministic import plan_oracle
    from src.s1_7_6_realtime_controller import simulate_day
    d = int(bundle.test_days[10])
    grid = np.ones(96)
    grid[68:84] = 0
    case = bundle.real_case(d, grid=grid)
    ctrl, s, Po = plan_oracle(case, bundle, bundle.P)
    r = simulate_day(case, ctrl, bundle.P)
    assert sum(v.sum() for v in r.events.values()) == 0
    assert np.abs(r.arrays["soc_next"] - s.soc[1:]).max() < 1e-7
    assert np.abs(r.arrays["grid"][68:84]).max() < 1e-6


@needs("data", "solver")
def test_zero_scenarios_equal_deterministic(bundle):
    from src.s1_7_6_inputs import day_ahead_input
    from src.s1_4_milp_core import MethodSpec, solve_ems
    case = bundle.real_case(int(bundle.test_days[20]))
    inp = day_ahead_input(case, bundle, bundle.P)
    exact = {"mip_gap": 1e-7, "time_limit_s": 120}
    det = solve_ems(inp, MethodSpec("det"), bundle.P, exact)
    i0 = copy.copy(inp)
    i0.xi, i0.buy_s, i0.sell_s, i0.prob = np.zeros((2, 96)), np.tile(inp.buy, (2, 1)), np.tile(inp.sell, (2, 1)), np.ones(2) / 2
    saa = solve_ems(i0, MethodSpec("saa"), bundle.P, exact)
    rob0 = solve_ems(inp, MethodSpec("robust", gamma=0.0), bundle.P, exact)
    tie = 0.01 * 96 * 2
    assert abs(saa.obj + tie - det.obj) < 1e-3
    assert abs(rob0.obj + tie - det.obj) < 1e-3


@needs("data", "solver")
def test_robust_counterpart_holds_inside_the_set(bundle):
    from scripts.s1_7_6_verify_model import POLICY, vertex_case
    from src.s1_7_6_inputs import day_ahead_input
    from src.s1_5_robust import plan_robust
    from src.s1_7_6_realtime_controller import OpenLoop, simulate_day
    rng = np.random.default_rng(3)
    case = bundle.real_case(int(bundle.test_days[30]))
    inp = day_ahead_input(case, bundle, bundle.P)
    _, s = plan_robust(case, bundle, bundle.P, gamma=0.5)
    for _ in range(10):
        vc = vertex_case(bundle, case, inp, 0.5, rng)
        r = simulate_day(vc, OpenLoop(s, case.f_da), bundle.P, literal_policy=True)
        assert not any(r.events[e].any() for e in POLICY + ("shed", "spill"))


@needs("data", "solver")
def test_oracle_sees_true_derated_bess_once(bundle):
    from src.s1_5_deterministic import plan_oracle
    from src.s1_7_6_realtime_controller import simulate_day
    case = bundle.stress_case("S7", int(bundle.test_days[5]))
    ctrl, s, Po = plan_oracle(case, bundle, bundle.P)
    r = simulate_day(case, ctrl, bundle.P)
    assert abs(Po.E - 0.8 * bundle.P.E) < 1e-9 and abs(r.B.E - Po.E) < 1e-9
    assert sum(v.sum() for v in r.events.values()) == 0


if __name__ == "__main__":
    import sys

    _cache = {}

    def _bundle():
        if "b" not in _cache:
            from src.s1_7_4_scenarios import DataBundle
            _cache["b"] = DataBundle()
        return _cache["b"]
    sys.exit(1 if run_module(dict(globals()), {"bundle": _bundle}) else 0)
