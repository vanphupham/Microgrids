"""Section 1.7.7: re-run of the campaign runs affected by the real-time controller fix of 15 October 2026."""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis.campaign as ga
import scripts.s1_7_7_run_campaign as G

STAGES = {"val": ("val_", G.VAL_SEED), "test": ("test_k1_", G.TEST_SEED), "stress": ("stress_", 1),
          "kappa": ("kappa_", G.TEST_SEED), "timing": ("timing", G.TEST_SEED)}
KEY = ["method", "scenario", "kappa", "traj"]
NOTE = ("re-run after the RTC fix of 2026-10-15 (guide Sec. 6 QA: P_shed <= P_L and balance without spill): deferred DR "
        "payback is postponed before load shedding and a scheduled DR reduction is cancelled before spilling; all runs with "
        "an emergency-shedding or spill interval are re-simulated and supersede the earlier rows")


def method_from_label(lab: str) -> dict:
    import analysis.ems_results as R
    base, g = R.split_method(lab)
    return G.mspec(base) if np.isnan(g) else G.mspec(base, g)


def case_from_row(r, stage: str, seed: int) -> dict:
    if stage == "stress":
        return {"kind": "stress", "name": r.scenario, "day": int(r.case_day), "seed": 1, "traj": int(r.traj)}
    isl = None if pd.isna(r.case_island) or str(r.case_island) == "None" else tuple(ast.literal_eval(str(r.case_island)))
    return {"kind": "mc", "day": int(r.case_day), "rday": int(r.case_rday), "island": isl, "seed": seed, "traj": int(r.traj),
            "scenario": r.scenario, "scale": float(r.kappa)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-check", type=int, default=12, help="unchanged-run sample per stage")
    a = ap.parse_args()
    G.check_frozen()
    rng = np.random.default_rng(20261015)
    checks = []
    for stage, (pre, seed) in STAGES.items():
        d = ga.load(pre, base_only=True)
        rm = ga.load(pre, "run_metrics", base_only=True).set_index(KEY)
        hit = d[(d.shed_emergency > 0) | (d.P_spill > 1e-9)][KEY].drop_duplicates()
        keys = set(map(tuple, hit.to_numpy()))
        pairs = [(case_from_row(rm.loc[k].to_frame().T.assign(**dict(zip(KEY, k))).iloc[0], stage, seed), method_from_label(k[0]))
                 for k in keys]
        G.run_pairs(f"rerun_{stage}", pairs, 1 if stage == "timing" else a.workers, NOTE)
        allk = rm.index.unique()
        rest = [k for k in allk if k not in keys]
        sample = [rest[i] for i in rng.choice(len(rest), min(a.n_check, len(rest)), replace=False)]
        for k in sample:
            cs = case_from_row(rm.loc[k].to_frame().T.assign(**dict(zip(KEY, k))).iloc[0], stage, seed)
            ms = method_from_label(k[0])
            res = G.run_job([cs], ms, lambda c: c.get("name") or c.get("scenario", "TEST"), lambda c: float(c.get("scale", 1.0)))
            met = [x for kind, x in res if kind == "ok"][0][3]
            old = rm.loc[k]
            checks.append({"stage": stage, "method": k[0], "scenario": k[1], "kappa": k[2], "traj": k[3],
                           "d_cost_raw": abs(met["cost_raw"] - float(old.cost_raw)), "d_ens": abs(met["ens_kwh"] - float(old.ens_kwh))})
        print(f"[{stage}] re-run {len(keys)} runs; unchanged-run check max |dC| "
              f"{max(c['d_cost_raw'] for c in checks if c['stage'] == stage):.2e}", flush=True)
    out = pd.DataFrame(checks)
    (ga.ROOT / "qa").mkdir(parents=True, exist_ok=True)
    out.to_csv(ga.ROOT / "qa" / "rtc_fix_unchanged_check.csv", index=False)
    print(out.groupby("stage")[["d_cost_raw", "d_ens"]].max())


if __name__ == "__main__":
    main()
