"""Example 2: plug in your own EMS method and compare it on the same trajectories."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import api
from src.s1_4_milp_core import MethodSpec, solve_ems
from src.s1_7_6_inputs import day_ahead_input


def det_margin(case, bundle, P, load_up=1.05, res_down=0.90):
    # the deterministic MILP of Section 1.4 solved for a pessimistic forecast
    inp = day_ahead_input(case, bundle, P, bounds=False)
    inp.load = inp.load * load_up
    inp.pv = inp.pv * res_down
    inp.wind = inp.wind * res_down
    sched = solve_ems(inp, MethodSpec("det", label="DET+margin"), P, dict(bundle.cfg.experiment.solver))
    used = {"load": inp.load, "pv": inp.pv, "wind": inp.wind}
    return sched, used


if __name__ == "__main__":
    methods = ["DET", det_margin, "RO-2S@0.5"]
    df = api.evaluate(methods, n=40, workers=4)
    print(api.summarize(df).to_string(index=False))
    for m in ("det_margin", "RO-2S@0.5"):
        r = api.paired(df, m, "DET")
        print(f"{m:>10s} - DET: {r['mean_diff']:+.2f} USD/day, 95% CI [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
              + ("" if r["ci_excludes_0"] else "  (not distinguishable from zero)"))
