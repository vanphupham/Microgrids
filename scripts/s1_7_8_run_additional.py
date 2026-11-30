"""Section 1.7.8: additional experiments (trajectory-level sets, historical days, sensitivity, repair of interrupted runs)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.s1_7_7_run_campaign as G
from src.runner import bundle, dro_theta

SETS = G.CFG_DIR / "revision_sets.json"
N_SENS = 300
N_CUM_RMPC = 300
SENS_BASE = [("ORACLE", None), ("DET", None), ("SO", None), ("RO-2S", 0.5), ("DMPC", None), ("RMPC", 0.5)]


def residual_matrix(split: str) -> np.ndarray:
    # normalized absolute day-ahead net-load residuals z[d, h] = |e| / Delta_h (input of box95 and cum95, Eqs. 1.72-1.73)
    b = bundle()
    rows = []
    for d in range(8, b.n_days):
        if b.split_day[d] != split or not b.valid_day[d]:
            continue
        k0 = 96 * d
        f = sum(s * b.F[v][24 * d, 0:96].astype(float) for v, s in (("load", 1), ("pv", -1), ("wind", -1)))
        y = sum(s * b.y[v][k0:k0 + 96].astype(float) for v, s in (("load", 1), ("pv", -1), ("wind", -1)))
        dp, _ = b.um.bounds(k0, 96, "net")
        rows.append(np.abs(y - f) / np.maximum(dp, 1e-9))
    return np.asarray(rows)


def membership(z: np.ndarray, s: float, gam: np.ndarray | None) -> np.ndarray:
    zs = z / s
    ok = zs.max(axis=1) <= 1 + 1e-12
    if gam is not None:
        ok &= (np.cumsum(zs, axis=1) <= gam[None, :] + 1e-12).all(axis=1)
    return ok


def calibrate(a=None) -> dict:
    zc = residual_matrix("train")
    zt = residual_matrix("test")
    mx = zc.max(axis=1)
    s_box = float(np.quantile(mx, 0.95))
    s_cum = float(np.quantile(mx, 0.975))
    cs = np.cumsum(zc / s_cum, axis=1)

    def curve(q):
        return np.quantile(cs, q, axis=0)

    lo, hi = 0.5, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if membership(zc, s_cum, curve(mid)).mean() >= 0.95:
            hi = mid
        else:
            lo = mid
    q = hi
    gam = np.maximum.accumulate(curve(q))
    T = zc.shape[1]
    marg = {f"gamma{g:.2f}": float(((zt.max(axis=1) <= 1) & (zt.sum(axis=1) <= g * T)).mean()) for g in (0.25, 0.5, 1.0)}
    out = {
        "n_calibration_days": int(len(zc)), "n_test_days": int(len(zt)),
        "box95": {"bound_scale": s_box, "gamma": 1.0,
                  "coverage_calibration": float(membership(zc, s_box, None).mean()),
                  "coverage_test": float(membership(zt, s_box, None).mean())},
        "cum95": {"bound_scale": s_cum, "quantile_q": q, "gamma_prefix": gam.tolist(),
                  "gamma_total": float(gam[-1]), "gamma_total_fraction": float(gam[-1] / T),
                  "coverage_calibration": float(membership(zc, s_cum, gam).mean()),
                  "coverage_test": float(membership(zt, s_cum, gam).mean())},
        "marginal_bounds_test_coverage": marg,
        "note": ("z = |e_NL| / Delta_NL (95% marginal bounds, day-ahead issue, lead times 1..96); calibration days only; "
                 "the cumulative budgets are applied by lead time, also in the shrinking RMPC horizon"),
    }
    with open(SETS, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "cum95"}, indent=1))
    print("cum95:", {k: v for k, v in out["cum95"].items() if k != "gamma_prefix"})
    return out


def sets() -> dict:
    if not SETS.exists():
        return calibrate()
    return json.load(open(SETS))


def cal_methods() -> list[dict]:
    st = sets()
    ms = []
    for code in ("RO-B", "RO-2S", "RMPC"):
        base = G.mspec(code, 1.0)
        ms.append(dict(base, label=f"{code}|box95", bound_scale=st["box95"]["bound_scale"]))
        ms.append(dict(base, label=f"{code}|cum95", bound_scale=st["cum95"]["bound_scale"],
                       gamma_prefix=list(st["cum95"]["gamma_prefix"])))
    return ms


def cal_cases() -> list[dict]:
    return G.mc_cases(G.TEST_SEED, G.N_TEST, "test", "CAL", G.TEST_SEED * 100000)


def stage_cal(a):
    ms = cal_methods()
    cases = cal_cases()
    slow = [m for m in ms if m["label"] == "RMPC|cum95"]
    fast = [m for m in ms if m["label"] != "RMPC|cum95"]
    for i, c in enumerate(G.chunks(cases, 250)):
        G.run_shard(f"rev_cal_c{i:02d}", c, ms if i == 0 else fast, a.workers,
                    "trajectory-level calibrated net-load sets (box95, cum95)")
    if N_CUM_RMPC > 250:
        G.run_shard("rev_cal_rmpccum_c01", cases[250:N_CUM_RMPC], slow, a.workers,
                    "RMPC with the cum95 set, trajectories 250..N_CUM_RMPC-1")


def real_cases() -> list[dict]:
    return [{"kind": "real", "day": int(d), "island": None, "seed": 1, "traj": int(d), "scenario": "REAL"} for d in bundle().test_days]


def stage_real(a):
    G.run_shard("rev_real", real_cases(), G.main_methods() + G.secondary_methods(), a.workers,
                "historical test days with their own forecasts and residuals")


def _tag(ms: dict, tag: str, **kw) -> dict:
    return dict(ms, label=f"{ms['label']}|{tag}", **kw)


def sens_cases() -> list[dict]:
    return G.mc_cases(G.TEST_SEED, N_SENS, "test", "SENS", G.TEST_SEED * 100000)


def sens_groups() -> dict[str, list[dict]]:
    base = [G.mspec(c, g) if g is not None else G.mspec(c) for c, g in SENS_BASE]
    groups = {
        "voll2": [_tag(m, "voll=2", P_override={"voll": 2.0}) for m in base],
        "voll10": [_tag(m, "voll=10", P_override={"voll": 10.0}) for m in base],
        "voll20": [_tag(m, "voll=20", P_override={"voll": 20.0}) for m in base],
        "bess250": [_tag(m, "E=250", P_override={"E": 250.0}) for m in base],
        "bess750": [_tag(m, "E=750", P_override={"E": 750.0}) for m in base],
        "pcc200": [_tag(m, "pcc=200", P_override={"imp_max": 200.0, "exp_max": 200.0}) for m in base],
        "pcc400": [_tag(m, "pcc=400", P_override={"imp_max": 400.0, "exp_max": 400.0}) for m in base],
    }
    th = float(dro_theta())
    groups["param"] = ([_tag(G.mspec("SO"), f"ns={n}", n_design=n) for n in (10, 100)] +
                       [_tag(G.mspec("CC"), f"eps={e:g}", eps=e) for e in (0.01, 0.10)] +
                       [_tag(G.mspec("CVaR"), f"beta={bb:g}", beta=bb) for bb in (0.25, 1.0)] +
                       [_tag(G.mspec("DRO"), f"theta=x{f:g}", theta=th * f) for f in (0.5, 2.0)])
    return groups


def stage_sens(a):
    cases = sens_cases()
    for name, ms in sens_groups().items():
        if a.groups and name not in a.groups:
            continue
        G.run_shard(f"rev_sens_{name}", cases, ms, a.workers, f"sensitivity {name} on {N_SENS} TEST trajectories")


REPAIR_NOTE = ("re-run of the (method, trajectory) pairs with a solve whose wall-clock time exceeded 1.2 times its time limit; "
               "these times recur with the same value on all concurrent workers and were caused by interruptions (sleep) of "
               "the computer during the parallel runs, not by the solver; the re-run rows supersede the original rows")


def stage_repair(a):
    # solves longer than 1.2 x their time limit were interrupted by sleep of the computer; their pairs are re-run
    import analysis.campaign as GA
    specs = {"rev_cal_": (cal_cases(), cal_methods()),
             "rev_real": (real_cases(), G.main_methods() + G.secondary_methods()),
             "rev_sens_": (sens_cases(), [m for ms in sens_groups().values() for m in ms])}
    for pre, (cases, ms) in specs.items():
        sl = GA.load(pre, "solver_log")
        bad = sl[sl.solve_time_s > 1.2 * sl.time_limit_s.astype(float)]
        cmap, mmap = {c["traj"]: c for c in cases}, {m["label"]: m for m in ms}
        plan_of = lambda c: (c["day"], str(c.get("island")))
        keys = set()
        for m, t, k in bad[["method", "traj", "k"]].itertuples(index=False):
            keys.add((m, int(t)))
            if k == 0:
                keys |= {(m, c["traj"]) for c in cases if plan_of(c) == plan_of(cmap[int(t)])}
        done = set(map(tuple, GA.load(pre, "run_metrics", base_only=True)[["method", "traj"]].to_numpy()))
        pairs = [(cmap[t], mmap[m]) for m, t in sorted(keys) if (m, t) in done]
        print(f"[repair {pre}] {len(pairs)} pairs", flush=True)
        if pairs:
            G.run_pairs(f"rerun_{pre.rstrip('_')}", pairs, a.workers, REPAIR_NOTE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["calibrate", "cal", "real", "sens", "repair", "all"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--groups", nargs="*", default=None, help="sens stage: run only these groups (e.g. param voll2)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    G.check_frozen()
    stages = ["calibrate", "cal", "real", "sens"] if a.stage == "all" else [a.stage]
    for s in stages:
        t0 = time.time()
        print(f"=== stage {s} ===", flush=True)
        {"calibrate": calibrate, "cal": stage_cal, "real": stage_real, "sens": stage_sens, "repair": stage_repair}[s](a)
        print(f"=== stage {s} done in {time.time() - t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
