"""Simulations (needs prepared data and a full Gurobi installation).

    MICROGRID_SITE=2 python scripts/run_experiments.py --stage test --workers 10 [--n 20]

Stages: validation (budget selection), test (main comparison), kappa (scale of the forecast errors), sensitivity (system
parameters), joint_sets (trajectory-level uncertainty sets), unannounced (islanding without notice), and minimal_controller
(real-time controller that only sheds and curtails). One file per stage is written to results_reproduced/site<k>/.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runner import budgets, bundle, group, simulate, strategy
from src.s1_8_config import ROOT, SITE

GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
KAPPAS = (0.5, 1.5, 2.0, 3.0)
SYSTEM = {"voll": ("voll", (2.0, 10.0, 20.0)), "bess_kwh": ("E", (250.0, 750.0)), "grid_kw": ("grid", (200.0, 400.0))}
SETS = ("marginal", "confbox90", "bonf90", "ell90", "dyn90")


def trajectories(n: int, pool: str = "test", seed: int = 1, first_id: int = 100000, **kw) -> list[dict]:
    return [{**t, "id": first_id + t["id"], **kw} for t in bundle().mc_trajectories(seed=seed, n=n, pool=pool)]


def main_strategies(**options) -> list[dict]:
    g = budgets()
    return [strategy(s, **options) for s in ("PF", "DET", "SO")] + [strategy(s, g[s], **options) for s in ("RO", "ARO")] + \
        [strategy("MPC", **options), strategy("RMPC", g["RMPC"], **options)]


def sensitivity_strategies(P: dict) -> list[dict]:
    g = budgets()["sensitivity"]
    return [strategy(s, P=P) for s in ("PF", "DET", "SO", "MPC")] + [strategy(s, g[s], P=P) for s in ("ARO", "RMPC")]


def runs(stage: str, n: int | None) -> list[tuple[str, list[dict], list[dict]]]:
    # (setting, trajectories, strategies); the test trajectories are the same in every stage
    if stage == "validation":
        ms = [strategy("DET"), strategy("MPC")] + [strategy(s, g) for s in ("RO", "ARO", "RMPC") for g in GAMMAS if s != "RMPC" or g]
        return [("", trajectories(n or 200, "val", 11, 0), ms)]
    if stage == "test":
        return [("", trajectories(n or 1000), main_strategies())]
    if stage == "kappa":
        return [(f"{k:g}", trajectories(n or 1000, kappa=k), main_strategies()) for k in KAPPAS]
    if stage == "sensitivity":
        out = []
        for name, (key, values) in SYSTEM.items():
            for v in values:
                P = {"imp_max": v, "exp_max": v} if key == "grid" else {key: v}
                out.append((f"{name}={v:g}", trajectories(n or 300), sensitivity_strategies(P)))
        return [("base", trajectories(n or 300), sensitivity_strategies({}))] + out
    if stage == "joint_sets":
        g = budgets()
        return [(s, trajectories(n or 300), [strategy(m, g[m], elastic=True, set=s if s != "marginal" else None) for m in ("ARO", "RMPC")])
                for s in SETS]
    if stage == "unannounced":
        tr = [t for t in trajectories(n or 1000, notice=0) if t["island"] is not None]
        return [("", tr, main_strategies())]
    if stage == "minimal_controller":
        return [("", trajectories(n or 300), main_strategies(rtc="minimal"))]
    raise KeyError(stage)


STAGES = ("validation", "test", "kappa", "sensitivity", "joint_sets", "unannounced", "minimal_controller")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", default=["test"], choices=STAGES + ("all",))
    ap.add_argument("--n", type=int, default=None, help="number of trajectories (default: 1000 for test, kappa, and unannounced, 200 for validation, 300 for the others)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, default=ROOT / "results_reproduced")
    a = ap.parse_args()
    out = a.out / f"site{SITE}"
    out.mkdir(parents=True, exist_ok=True)
    for stage in STAGES if "all" in a.stage else a.stage:
        t0 = time.time()
        jobs = [(setting, g, m) for setting, tr, ms in runs(stage, a.n) for m in ms for g in group(tr, m)]
        res = Parallel(n_jobs=a.workers, batch_size=1)(delayed(simulate)(g, m) for _, g, m in jobs)
        df = pd.DataFrame([{"setting": s, **r} for (s, _, _), rows in zip(jobs, res) for r in rows])
        df.to_csv(out / f"{stage}.csv.gz", index=False, float_format="%.10g")
        print(f"site {SITE}, {stage}: {len(df)} runs, {(df.error != '').sum()} errors, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
