#!/usr/bin/env python3
"""Command-line tool of the chapter "Uncertainty Modeling and Robust Control in Microgrid Operation".

    python bench.py check          # Python packages, Gurobi licence, data
    python bench.py results        # every table and figure of Section 1.8 from the stored results (no solver)
    python bench.py prepare        # forecasts, residuals, and 95 % bounds from data/raw (Sections 1.7.2-1.7.3)
    python bench.py methods        # method codes
    python bench.py day --scenario S9 --date 2017-09-05 --methods DET,RO-2S@0.5,RMPC@0.5
    python bench.py evaluate --methods DET,DMPC,RO-2S@0.5 --n 30 [--kappa 1.5]
    python bench.py demo           # whole campaign at tiny scale (~5-10 min)
    python bench.py analyze        # rebuild the stored results from the run logs in results/guide/raw (no solver)
    python bench.py reproduce      # all chapter simulations (~12-15 h on 12 cores)
    python bench.py test           # tests
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "outputs"
DEMO = ROOT / "demo_output"
GUIDE = ROOT / "results" / "guide"
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}


def say(ok, msg, fix=""):
    mark = {True: "  ok ", False: " FAIL", None: " warn"}[ok]
    print(f"[{mark}] {msg}" + (f"\n         -> {fix}" if fix and ok is not True else ""))
    return ok


def cmd_check(a) -> int:
    bad = 0
    bad += not say(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "Python 3.11 or newer is required")
    for mod in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "yaml", "joblib"):
        try:
            m = importlib.import_module(mod)
            say(True, f"{mod} {getattr(m, '__version__', '')}")
        except ImportError:
            bad += not say(False, f"{mod} missing", "pip install -r requirements.txt")
    try:
        import gurobipy as gp
        say(True, f"gurobipy {'.'.join(map(str, gp.gurobi.version()))}")
        try:
            env = gp.Env(params={"OutputFlag": 0})
            m = gp.Model(env=env)
            x = m.addVars(2100, ub=1.0)
            m.setObjective(x.sum(), gp.GRB.MAXIMIZE)
            m.optimize()
            say(True, "Gurobi licence accepts models of the benchmark size")
        except gp.GurobiError as exc:
            bad += not say(False, f"Gurobi licence: {exc}",
                           "the benchmark MILPs exceed the free size-limited licence; get a free academic licence at "
                           "https://www.gurobi.com/academia/ and run `grbgetkey <key>`. Without a licence you can still "
                           "use `analyze` and examples/03_explore_results.ipynb on the published results")
    except ImportError:
        bad += not say(False, "gurobipy missing", "pip install gurobipy (and an academic licence, see env/README.md)")
    raw = ROOT / "data" / "raw" / "historical_data.csv"
    bad += not say(raw.exists(), f"raw dataset {raw.relative_to(ROOT)}", "place the hourly dataset there (see data/README.md)")
    proc = [ROOT / "data" / "processed" / "timeseries_15min.csv.gz", ROOT / "data" / "forecasts" / "F15h.npz",
            ROOT / "data" / "residuals" / "calibration.npz"]
    say(all(p.exists() for p in proc) or None, "processed data (forecasts, residuals, bounds)",
        "" if all(p.exists() for p in proc) else "run `python bench.py prepare`")
    say((GUIDE / "tables").exists() or None, "published chapter results in results/guide/tables",
        "" if (GUIDE / "tables").exists() else "run `python bench.py reproduce` or download the results package")
    say((GUIDE / "raw").exists() or None, "run logs in results/guide/raw (needed by `analyze`)",
        "" if (GUIDE / "raw").exists() else "download the run logs or regenerate them with `reproduce`")
    print("\nAll set." if not bad else f"\n{bad} problem(s) found; see the hints above.")
    return int(bad > 0)


def cmd_prepare(a) -> int:
    from scripts import s1_7_2_prepare_data
    s1_7_2_prepare_data.main()
    return 0


def cmd_methods(a) -> int:
    from src import api
    print(api.list_methods().to_string(index=False))
    print("\nBudgeted families take a budget G in [0, 1] (fraction of the 24-h horizon), e.g. RO-2S@0.5, RMPC@0.25.")
    print("Scenarios for `day`: REAL (historical day) or the stress cases " + ", ".join(api.SCENARIOS[1:]) + ".")
    return 0


def _methods(s: str) -> list[str]:
    return [m.strip() for m in s.split(",") if m.strip()]


def cmd_day(a) -> int:
    from src import api
    isl = None
    if a.island:
        h0, h1 = (int(x) for x in a.island.split("-"))
        isl = (4 * h0, 4 * h1)
    cs = api.case(a.scenario, a.date, isl)
    t0 = time.time()
    summary, disp = api.compare(cs, _methods(a.methods))
    OUT.mkdir(exist_ok=True)
    stem = OUT / f"day_{a.scenario}_{a.date}"
    summary.to_csv(f"{stem}_summary.csv", index=False)
    import pandas as pd
    pd.concat(disp.values()).to_csv(f"{stem}_dispatch.csv", index=False)
    pngs = api.plot_day(disp, str(stem))
    print(summary.round(3).to_string(index=False))
    print(f"\n({time.time() - t0:.0f} s)  wrote {stem.name}_summary.csv, _dispatch.csv and figures:")
    for p in pngs:
        print("   ", Path(p).relative_to(ROOT))
    return 0


def cmd_evaluate(a) -> int:
    from src import api
    ms = _methods(a.methods)
    t0 = time.time()
    print(f"evaluating {len(ms)} methods on {a.n} identical test trajectories (kappa = {a.kappa}) with {a.workers} workers ...",
          flush=True)
    df = api.evaluate(ms, n=a.n, kappa=a.kappa, seed=a.seed, workers=a.workers)
    OUT.mkdir(exist_ok=True)
    f = OUT / f"evaluate_n{a.n}_k{a.kappa:g}.csv"
    df.to_csv(f, index=False)
    print(api.summarize(df).to_string(index=False))
    base = a.baseline or ms[0]
    print(f"\npaired differences against {base} (same trajectories, 95% bootstrap CI):")
    for m in ms:
        if m == base:
            continue
        for col in ("cost_usd", "shed_day"):
            r = api.paired(df.assign(shed_day=df.shed_day.astype(float)), m, base, col)
            lo, hi = r["ci95"]
            unit = "USD/day" if col == "cost_usd" else "(share of days)"
            print(f"  {m:>12s} - {base:<8s} {col:9s} {r['mean_diff']:+9.3f} [{lo:+.3f}, {hi:+.3f}] {unit}"
                  + ("" if r["ci_excludes_0"] else "   (CI contains 0)"))
    print(f"\n({time.time() - t0:.0f} s)  per-trajectory results: {f.relative_to(ROOT)}")
    return 0


def _py(*args) -> int:
    print("$ python", " ".join(args), flush=True)
    return subprocess.call([sys.executable, *args], env=ENV, cwd=ROOT)


def cmd_demo(a) -> int:
    if a.fresh and DEMO.exists():
        shutil.rmtree(DEMO)
    rc = _py("-m", "scripts.s1_7_7_run_campaign", "--small", "--stage", "all", "--workers", str(a.workers))
    if rc == 0:
        rc = _py("-m", "analysis.campaign", str(DEMO))
    if rc == 0:
        d = DEMO.relative_to(ROOT)
        print(f"\nDemo finished. Outputs in {d}/: tables/ and figures/ (same layout as the chapter results), "
              f"RESULTS_SENTENCES.md (result sentences, English), GUIDE_RESULTS.md (full protocol report, Vietnamese), "
              f"qa/ (quality checks), registry.csv (run log).\n"
              "The numbers come from a few trajectories only and are NOT the chapter results.")
    return rc


def cmd_reproduce(a) -> int:
    if not a.yes:
        print("This runs all chapter simulations: about 82 000 simulated days, roughly 12-15 h on 12 cores\n"
              "(keep the computer awake). Finished stages are skipped, so the run can be resumed.\n"
              "Re-run with --yes to start.")
        return 0
    out = Path(a.root) if a.root else ROOT / "results" / "guide_reproduced"
    print(f"output: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} (the published results/guide is not touched)")
    rc = _py("-m", "scripts.s1_7_7_run_campaign", "--stage", "all", "--workers", str(a.workers), "--root", str(out))
    rc = rc or _py("-m", "analysis.campaign", str(out))
    return rc or _py("-m", "analysis.supplement", str(out))


def cmd_analyze(a) -> int:
    root = Path(a.root) if getattr(a, "root", None) else GUIDE
    return _py("scripts/s1_8_rebuild_from_logs.py", str(root))


def cmd_results(a) -> int:
    rc = 0
    for s in sorted((ROOT / "scripts").glob("s1_8_[01]*.py")):
        rc = _py(str(s.relative_to(ROOT))) or rc
    return rc


def cmd_test(a) -> int:
    # tests that need the dataset or a full Gurobi licence are skipped when these are missing
    if importlib.util.find_spec("pytest"):
        return _py("-m", "pytest", "-rs")
    rc = 0
    for mod in ("tests.test_published_results", "tests.test_api", "tests.test_model"):
        rc = _py("-m", mod) or rc
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check Python packages, Gurobi licence and data")
    sub.add_parser("results", help="tables and figures of Section 1.8 from the stored results (no solver)")
    sub.add_parser("prepare", help="build processed data, forecasts and uncertainty bounds")
    sub.add_parser("methods", help="list method codes and scenarios")
    p = sub.add_parser("day", help="simulate one day with several methods and plot it")
    p.add_argument("--scenario", default="S9", help="REAL or S1..S10, S4b (default S9)")
    p.add_argument("--date", default="2017-09-05", help="calendar day, e.g. 2017-09-05 (test period: 2017-05-26..2017-12-31)")
    p.add_argument("--methods", default="DET,RO-2S@0.5,RMPC@0.5")
    p.add_argument("--island", default=None, help="REAL only: announced islanding hours, e.g. 17-21")
    p = sub.add_parser("evaluate", help="compare methods on N identical out-of-sample days")
    p.add_argument("--methods", default="DET,DMPC,RO-2S@0.5")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--kappa", type=float, default=1.0, help="forecast-error scaling (1 = nominal)")
    p.add_argument("--seed", type=int, default=1, help="1 = the chapter's TEST trajectories")
    p.add_argument("--baseline", default=None, help="baseline for paired differences (default: first method)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p = sub.add_parser("demo", help="run the whole chapter pipeline at tiny scale")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--fresh", action="store_true", help="delete demo_output/ first")
    p = sub.add_parser("reproduce", help="run all chapter simulations and the analysis")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--root", default=None, help="output folder (default results/guide_reproduced)")
    p.add_argument("--yes", action="store_true")
    p = sub.add_parser("analyze", help="rebuild the stored results from the run logs (no solver)")
    p.add_argument("--root", default=None, help="results folder (default results/guide)")
    sub.add_parser("test", help="quick correctness tests")
    a = ap.parse_args()
    return {"check": cmd_check, "prepare": cmd_prepare, "methods": cmd_methods, "day": cmd_day, "evaluate": cmd_evaluate,
            "demo": cmd_demo, "reproduce": cmd_reproduce, "analyze": cmd_analyze, "results": cmd_results,
            "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
