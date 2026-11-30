"""Test environment: tests that need the dataset or a full Gurobi licence are skipped when these are missing."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def has_data() -> bool:
    return (ROOT / "data" / "raw" / "historical_data.csv").exists() and any((ROOT / "data" / "forecasts").glob("*"))


@lru_cache(maxsize=1)
def has_full_solver() -> bool:
    # the pip licence of gurobipy stops at 2000 variables
    try:
        import gurobipy as gp
        with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as m:
            m.addVars(2500)
            m.optimize()
        return True
    except Exception:
        return False


def needs(*what: str):
    checks = {"data": has_data, "solver": has_full_solver}

    def deco(fn):
        missing = [w for w in what if not checks[w]()]
        fn._missing = missing
        try:
            import pytest
        except ImportError:
            return fn
        return pytest.mark.skipif(bool(missing), reason=f"needs {', '.join(missing)} (see data/README.md)")(fn)
    return deco


def run_module(namespace: dict, fixtures: dict | None = None) -> int:
    # built-in runner for `python -m tests.<module>` without pytest
    import inspect
    failed = 0
    for name, fn in list(namespace.items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        if getattr(fn, "_missing", None):
            print(f"SKIP {name}: needs {', '.join(fn._missing)}")
            continue
        args = {k: f() for k, f in (fixtures or {}).items() if k in inspect.signature(fn).parameters}
        try:
            fn(**args)
            print(f"PASS {name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    return failed
