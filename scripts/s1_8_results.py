"""Tables 1.10-1.12, Figure 1.24, and the numbers quoted in the text of Section 1.8 (no solver, no dataset).

    python scripts/s1_8_results.py                                  # from the stored results
    python scripts/s1_8_results.py --results results_reproduced     # from your own runs

Differences are paired by trajectory. Their 95 % intervals resample forecast days and error days independently.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.s1_8_metrics import cvar, holm

B = 2000
TOL = 1e-3  # kWh and USD per day: smaller values are solver residue
DAY_AHEAD = ("DET", "SO", "RO", "ARO")
SET_NAMES = {"marginal": "marginal", "confbox90": "conformal box", "bonf90": "Bonferroni", "ell90": "ellipsoid", "dyn90": "dynamic"}
SETTINGS = {"base": "Base", "voll=2": "VOLL 2 USD/kWh", "voll=10": "VOLL 10 USD/kWh", "voll=20": "VOLL 20 USD/kWh",
            "bess_kwh=250": "BESS 250 kWh", "bess_kwh=750": "BESS 750 kWh", "grid_kw=200": "Grid connection 200 kW",
            "grid_kw=400": "Grid connection 400 kW"}


def load(root: Path, site: int, name: str) -> pd.DataFrame:
    d = pd.read_csv(root / f"site{site}" / f"{name}.csv.gz", dtype={"setting": str}, keep_default_na=False,
                    na_values={c: [""] for c in ("cost", "ens_kwh", "override_kwh", "time_limit_hits")})
    if "error" in d:
        bad = d[d.error != ""]
        if len(bad):
            print(f"!! site {site}, {name}: {len(bad)} failed runs are left out")
        d = d[d.error == ""]
    d["ens_kwh"] = d.ens_kwh.where(d.ens_kwh > TOL, 0.0)
    d["override"] = d.override.astype(str).eq("True")
    return d


def interval(x: pd.Series, days: pd.DataFrame) -> tuple[float, float]:
    # two-way bootstrap: a trajectory gets the product of the weights of its forecast day and its error day
    rng = np.random.default_rng(0)
    a, b = (pd.factorize(days.loc[x.index, c])[0] for c in ("forecast_day", "error_day"))
    na, nb = a.max() + 1, b.max() + 1
    W = rng.multinomial(na, np.full(na, 1 / na), B)[:, a] * rng.multinomial(nb, np.full(nb, 1 / nb), B)[:, b]
    return tuple(np.percentile((W @ x.to_numpy()) / np.maximum(W.sum(axis=1), 1), [2.5, 97.5]))


def difference(x: pd.DataFrame, y: pd.DataFrame, column: str = "cost") -> dict:
    """Mean of x - y over the common trajectories with its 95 % interval and Wilcoxon p-value."""
    from scipy.stats import wilcoxon
    x, y = (d.sort_values("trajectory").set_index("trajectory") for d in (x, y))
    d = (x[column] - y[column]).dropna()
    d = d.where(d.abs() > TOL, 0.0)
    lo, hi = interval(d, x)
    p = float(wilcoxon(d, zero_method="zsplit").pvalue) if (d != 0).any() else 1.0
    return {"difference": d.mean(), "lo": lo, "hi": hi, "p": p}


def pick(d: pd.DataFrame, strategy: str, setting: str | None = None) -> pd.DataFrame:
    # strategy without budget ("ARO") or with it ("ARO_0.50")
    d = d if setting is None else d[d.setting == setting]
    s = d.strategy if "_" in strategy else d.strategy.str.split("_").str[0]
    return d[s == strategy]


def table_1_10(root: Path) -> pd.DataFrame:
    rows = []
    for site in (1, 2):
        d = load(root, site, "test")
        for s in ("PF", "DET", "SO", "ARO", "MPC", "RMPC"):
            x = pick(d, s)
            rows.append({"site": site, "strategy": x.strategy.iloc[0], "n": len(x), "cost": x.cost.mean(),
                         "cvar95": cvar(x.cost.to_numpy())[1], "eens_kwh": x.ens_kwh.mean(), "r_override_pct": 100 * x.override.mean()})
    return pd.DataFrame(rows)


def table_1_11(root: Path) -> pd.DataFrame:
    d = load(root, 2, "sensitivity")
    rows = []
    for key, name in SETTINGS.items():
        row = {"setting": name}
        for s in ("DET", "ARO", "MPC", "RMPC"):
            x = pick(d, s, key)
            row |= {f"cost_{s}": x.cost.mean(), f"eens_{s}": x.ens_kwh.mean()}
        r = difference(pick(d, "RMPC", key), pick(d, "MPC", key))
        rows.append(row | {"rmpc_minus_mpc": r["difference"], "lo": r["lo"], "hi": r["hi"]})
    return pd.DataFrame(rows)


def table_1_12(root: Path) -> pd.DataFrame:
    rows = []
    for site in (1, 2):
        d = load(root, site, "joint_sets")
        with open(root / f"site{site}" / "uncertainty_sets.json") as fh:
            sets = json.load(fh)["sets"]
        part = []
        for s in ("ARO", "RMPC"):
            ref = pick(d, s, "marginal")
            for key, name in SET_NAMES.items():
                x = pick(d, s, key)
                row = {"site": site, "strategy": s, "set": name, "coverage_pct": 100 * sets[key]["coverage_test"]}
                if key != "marginal":
                    c, e, o = (difference(x, ref, v) for v in ("cost", "ens_kwh", "override_kwh"))
                    row |= {"cost_difference": c["difference"], "lo": c["lo"], "hi": c["hi"], "p_eens": e["p"],
                            "corrected_lo": o["lo"], "corrected_hi": o["hi"]}
                part.append(row | {"eens_kwh": x.ens_kwh.mean(), "corrected_kwh": x.override_kwh.mean()})
        t = pd.DataFrame(part)
        t["p_eens_holm"] = holm(t.p_eens.to_numpy())
        rows.append(t.drop(columns="p_eens"))
    return pd.concat(rows, ignore_index=True)


def kappa_means(root: Path) -> pd.DataFrame:
    d = pd.concat([load(root, 2, "kappa").astype({"setting": float}), load(root, 2, "test").assign(setting=1.0)])
    return d.groupby(["strategy", "setting"])[["cost", "ens_kwh"]].mean()


def figure_1_24(root: Path, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1, "legend.fontsize": 7, "legend.frameon": False,
                         "xtick.direction": "in", "ytick.direction": "in"})
    k = kappa_means(root)
    style = {"DET": ("k", "-", "o"), "SO": ("#e08214", "--", "s"), "RO": ("#7f7f7f", "-.", "D"), "ARO": ("#b2182b", ":", "^"),
             "MPC": ("#2166ac", "--", "v"), "RMPC": ("#1b7837", "-", "x"), "PF": ("#999999", ":", "")}
    names = {s.split("_")[0]: s for s in k.index.levels[0]}
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
    for s, (color, line, marker) in style.items():
        x = k.loc[names[s]]
        base, _, g = names[s].partition("_")
        kw = {"color": color, "ls": line, "marker": marker, "ms": 3.8, "mfc": "white"}
        ax[0].plot(x.index, x.cost, label=f"{base}$_{{{g}}}$" if g else base, **kw)
        if s != "PF":
            ax[1].semilogy(x.index, x.ens_kwh.where(x.ens_kwh > 1e-3), **kw)
    ax[0].set_ylabel(r"$C^{\mathrm{op,adj}}$ (USD/day)")
    ax[1].set_ylabel("EENS (kWh/day)")
    for i in (0, 1):
        ax[i].set_xlabel(r"Error scale $\kappa$" + f"\n({'ab'[i]})")
        ax[i].grid(alpha=0.3, lw=0.4)
    fig.legend(ncol=7, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=600)
    plt.close(fig)


def text_numbers(root: Path) -> pd.DataFrame:
    """Differences and values quoted in Sections 1.8.2-1.8.5."""
    rows = []

    def add(section, what, value, lo=np.nan, hi=np.nan):
        rows.append({"section": section, "quantity": what, "value": value, "lo": lo, "hi": hi})

    def diff(section, what, x, y):
        r = difference(x, y)
        add(section, what, r["difference"], r["lo"], r["hi"])

    for site in (1, 2):
        d = load(root, site, "test")
        diff("1.8.2", f"Site {site}: cost MPC - DET", pick(d, "MPC"), pick(d, "DET"))
        add("1.8.2", f"Site {site}: cost reduction of MPC relative to DET (%)", 100 * (1 - pick(d, "MPC").cost.mean() / pick(d, "DET").cost.mean()))
        diff("1.8.2", f"Site {site}: cost MPC - ARO", pick(d, "MPC"), pick(d, "ARO"))
        diff("1.8.2", f"Site {site}: cost RMPC - MPC", pick(d, "RMPC"), pick(d, "MPC"))
    k = load(root, 2, "kappa")
    diff("1.8.3", "kappa = 3: cost RMPC - MPC", pick(k, "RMPC", "3"), pick(k, "MPC", "3"))
    for s in ("MPC", "RMPC"):
        add("1.8.3", f"kappa = 3: EENS {s}", pick(k, s, "3").ens_kwh.mean())
    q = load(root, 2, "sensitivity")
    for key in ("voll=2", "voll=20", "bess_kwh=250", "bess_kwh=750"):
        add("1.8.3", f"{SETTINGS[key]}: cost DET - MPC", pick(q, "DET", key).cost.mean() - pick(q, "MPC", key).cost.mean())
    add("1.8.3", "Grid connection 200 kW: trajectories with an RMPC solve at the time limit", (pick(q, "RMPC", "grid_kw=200").time_limit_hits > 0).sum())
    for site in (1, 2):
        u = load(root, site, "unannounced")
        for s in DAY_AHEAD:
            add("1.8.5", f"Site {site}: EENS {s} under unannounced islanding", pick(u, s).ens_kwh.mean())
    m, t = load(root, 2, "minimal_controller"), load(root, 2, "test")
    for s in ("MPC", "RMPC"):
        x = pick(m, s)
        add("1.8.5", f"EENS {s}, common controller", pick(t, s)[lambda d: d.trajectory.isin(x.trajectory)].ens_kwh.mean())
        add("1.8.5", f"EENS {s}, minimal controller", x.ens_kwh.mean())
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    root = ap.parse_args().results.resolve()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for name, fn in (("Table_1.10", table_1_10), ("Table_1.11", table_1_11), ("Table_1.12", table_1_12), ("text_numbers", text_numbers)):
        t = fn(root)
        t.to_csv(root / f"{name}.csv", index=False, float_format="%.6g")
        print(f"\n{name.replace('_', ' ')}\n{t.round(2).to_string(index=False)}")
    figure_1_24(root, root / "Figure_1.24.png")
    print(f"\nwritten to {root}: Table_1.10.csv, Table_1.11.csv, Table_1.12.csv, text_numbers.csv, Figure_1.24.png")


if __name__ == "__main__":
    main()
