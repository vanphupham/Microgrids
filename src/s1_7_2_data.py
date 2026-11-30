"""Section 1.7.2: data audit, cleaning, scaling, 15-min disaggregation, and chronological split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .s1_7_1_config import DATA_DIR, Cfg, load_config

SEASONS = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
SEASON_NAMES = ["DJF", "MAM", "JJA", "SON"]


def load_raw(cfg: Cfg) -> pd.DataFrame:
    s = cfg.system.data
    col = s.columns
    raw = pd.read_csv(Path(DATA_DIR).parent / s.raw_file)
    raw[col.time] = pd.to_datetime(raw[col.time])
    df = pd.DataFrame(
        {
            "load_inflex": raw[col.load_inflexible].astype(float),
            "load_flex": raw[list(col.load_flexible)].astype(float).sum(axis=1),
            "rtp": raw[col.price].astype(float),
            "ghi": raw[col.ghi].astype(float),
            "t2m": raw[col.temperature].astype(float),
            "pv": raw[col.pv].astype(float),
            "wind": raw[col.wind].astype(float),
        }
    )
    df.index = pd.DatetimeIndex(raw[col.time], name="timestamp")
    if s.get("wind_override_file"):
        ov = pd.read_csv(Path(DATA_DIR).parent / s.wind_override_file, parse_dates=["timestamp"])
        ov = ov.set_index("timestamp")["wind_kw"].astype(float)
        df["wind"] = ov.reindex(df.index)
    return df


def _constant_runs(x: pd.Series, min_len: int, ignore_zero: bool = True) -> pd.Series:
    grp = (x != x.shift()).cumsum()
    length = x.groupby(grp).transform("size")
    mask = length >= min_len
    if ignore_zero:
        mask &= x != 0
    return mask


def audit_raw(df: pd.DataFrame, cfg: Cfg) -> dict:
    idx = df.index
    full = pd.date_range(idx.min(), idx.max(), freq="h")
    out: dict = {
        "rows": int(len(df)),
        "start": str(idx.min()),
        "end": str(idx.max()),
        "duplicate_timestamps": int(idx.duplicated().sum()),
        "missing_hours": int(len(full.difference(idx))),
        "nan_values": {k: int(v) for k, v in df.isna().sum().items()},
    }
    q = cfg.system.data.quality
    runs = {}
    for c in ["load_inflex", "load_flex", "rtp", "pv", "wind"]:
        m = _constant_runs(df[c], int(q.constant_run_flag_hours))
        runs[c] = int(m.sum())
    out["hours_in_constant_runs_ge_%dh" % q.constant_run_flag_hours] = runs
    years = sorted(set(idx.year))
    rep = {}
    for c in ["load_inflex", "rtp", "pv", "wind", "t2m"]:
        vals = []
        for y0, y1 in zip(years[:-1], years[1:]):
            a = df.loc[idx.year == y0, c].to_numpy()
            b = df.loc[idx.year == y1, c].to_numpy()
            n = min(len(a), len(b))
            vals.append(float(np.corrcoef(a[:n], b[:n])[0, 1]))
        rep[c] = vals
    out["year_to_year_corr_by_hour_index"] = rep
    out["wind_repeats_across_years"] = bool(min(rep["wind"]) > 0.99)
    return out


def quality_flags_hourly(df: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    q = cfg.system.data.quality
    flags = pd.DataFrame(0, index=df.index, columns=df.columns, dtype=int)
    for c in df.columns:
        na = df[c].isna()
        if na.any():
            grp = (na != na.shift()).cumsum()
            length = na.groupby(grp).transform("size")
            flags.loc[na & (length <= 2), c] = 1
            flags.loc[na & (length > 2), c] = 2
    n = int(q.pv_daylight_zero_flag_hours)
    for c in ["pv", "ghi"]:
        zero = df[c] == 0
        grp = (zero != zero.shift()).cumsum()
        length = zero.groupby(grp).transform("size")
        flags.loc[zero & (length >= n), c] = 2
    for c in ["wind", "load_inflex", "load_flex", "rtp"]:
        m = _constant_runs(df[c], int(q.constant_run_flag_hours))
        flags.loc[m & (flags[c] == 0), c] = 3
    return flags


def upsample_mean_preserving(x: np.ndarray, steps: int, lo: float = 0.0, hi: float = np.inf) -> np.ndarray:
    # mean-preserving disaggregation: linear between hour mid-points, shifted per hour so that every hourly mean
    # is kept exactly within [lo, hi]
    x = np.asarray(x, float)
    n = len(x)
    centres = np.arange(n) + 0.5
    sub = (np.arange(n * steps) + 0.5) / steps
    w = np.interp(sub, centres, x).reshape(n, steps)
    lo_d = lo - w.max(axis=1)
    hi_d = np.where(np.isfinite(hi), hi - w.min(axis=1), (x - w.mean(axis=1)) + 1.0)
    lo_d = np.minimum(lo_d, x - w.mean(axis=1) - 1.0)
    for _ in range(60):
        mid = 0.5 * (lo_d + hi_d)
        val = np.clip(w + mid[:, None], lo, hi).mean(axis=1)
        too_low = val < x
        lo_d = np.where(too_low, mid, lo_d)
        hi_d = np.where(too_low, hi_d, mid)
    out = np.clip(w + 0.5 * (lo_d + hi_d)[:, None], lo, hi)
    return out.reshape(-1)


def tou_charge(tod_hours: np.ndarray, cfg: Cfg) -> np.ndarray:
    g = cfg.costs.grid
    rate = np.zeros_like(tod_hours, dtype=float)
    for band, ranges in g.tou_hours.items():
        for a, b in ranges:
            rate[(tod_hours >= a) & (tod_hours < b)] = g.tou_network_charge_usd_per_kwh[band]
    return rate


def build_15min(df: pd.DataFrame, flags: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    s = cfg.system
    steps = int(s.data.raw_resolution_minutes // s.simulation.dt_minutes)
    sc = s.data.scaling
    idx = pd.date_range(df.index[0], periods=len(df) * steps, freq=f"{s.simulation.dt_minutes}min", name="timestamp")
    load_raw_total = df["load_inflex"] + df["load_flex"]
    k_load = sc.load_peak_kw / load_raw_total.max()
    out = pd.DataFrame(index=idx)
    out["pv_kw"] = upsample_mean_preserving(df["pv"].to_numpy() / sc.pv_reference_kw, steps, 0.0, 1.0) * s.pv.capacity_kw
    out["wind_kw"] = upsample_mean_preserving(df["wind"].to_numpy() / sc.wind_reference_kw, steps, 0.0, 1.0) * s.wind.capacity_kw
    out["load_inflex_kw"] = upsample_mean_preserving(df["load_inflex"].to_numpy() * k_load, steps, 0.0)
    out["load_flex_kw"] = upsample_mean_preserving(df["load_flex"].to_numpy() * k_load, steps, 0.0)
    out["load_kw"] = out["load_inflex_kw"] + out["load_flex_kw"]
    out["rtp"] = np.repeat(df["rtp"].to_numpy(), steps)
    out["ghi"] = upsample_mean_preserving(df["ghi"].to_numpy(), steps, 0.0)
    out["t2m"] = np.interp((np.arange(len(idx)) + 0.5) / steps, np.arange(len(df)) + 0.5, df["t2m"].to_numpy())
    tod_h = idx.hour + idx.minute / 60.0
    out["tou_charge"] = tou_charge(np.asarray(tod_h), cfg)
    out["buy_price"] = out["rtp"] + out["tou_charge"]
    out["sell_price"] = out["rtp"]
    fl = flags[["pv", "wind", "load_inflex", "load_flex", "rtp"]].to_numpy()
    fl2 = np.where((fl == 2).any(axis=1), 2, np.where((fl == 1).any(axis=1), 1, np.where((fl == 3).any(axis=1), 3, 0)))
    out["quality_flag"] = np.repeat(fl2, steps)
    for c, name in [("pv", "pv"), ("wind", "wind"), ("load_inflex", "load"), ("rtp", "price")]:
        out[f"qf_{name}"] = np.repeat(flags[c].to_numpy(), steps)
    out.attrs["load_scale"] = float(k_load)
    return out


def add_calendar(ts: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    n = int(cfg.system.simulation.steps_per_day)
    idx = ts.index
    ts["tod"] = ((idx.hour * 60 + idx.minute) // cfg.system.simulation.dt_minutes).astype(int)
    day0 = idx[0].normalize()
    ts["day"] = ((idx.normalize() - day0).days).astype(int)
    ts["doy"] = idx.dayofyear.astype(int)
    ts["month"] = idx.month.astype(int)
    ts["season"] = idx.month.map(SEASONS).astype(int)
    ts["weekend"] = (idx.dayofweek >= 5).astype(int)
    assert (ts.groupby("day").size() == n).all(), "incomplete days after resampling"
    return ts


def split_days(ts: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    days = np.sort(ts["day"].unique())
    nd = len(days)
    n_tr = int(cfg.system.split.train * nd)
    n_va = int((cfg.system.split.train + cfg.system.split.validation) * nd) - n_tr
    lab = np.array(["train"] * n_tr + ["val"] * n_va + ["test"] * (nd - n_tr - n_va))
    ts["split"] = lab[ts["day"].to_numpy()]
    bad_days = ts.loc[ts["quality_flag"] == 2, "day"].unique()
    ts["day_valid"] = (~ts["day"].isin(bad_days)).astype(int)
    return ts


def write_protocol_csvs(ts: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t = ts.index.strftime("%Y-%m-%d %H:%M:%S")
    base = {"timestamp": t}
    pd.DataFrame({**base, "pv_kw": ts["pv_kw"].round(4), "quality_flag": ts["qf_pv"], "split": ts["split"]}).to_csv(out_dir / "pv_actual.csv", index=False)
    pd.DataFrame({**base, "wind_kw": ts["wind_kw"].round(4), "quality_flag": ts["qf_wind"], "split": ts["split"]}).to_csv(out_dir / "wind_actual.csv", index=False)
    pd.DataFrame({**base, "load_kw": ts["load_kw"].round(4), "load_flexible_kw": ts["load_flex_kw"].round(4),
                  "quality_flag": ts["qf_load"], "split": ts["split"]}).to_csv(out_dir / "load_actual.csv", index=False)
    pd.DataFrame({**base, "rtp": ts["rtp"].round(6), "buy_price": ts["buy_price"].round(6), "sell_price": ts["sell_price"].round(6),
                  "quality_flag": ts["qf_price"], "split": ts["split"]}).to_csv(out_dir / "price_actual.csv", index=False)


def write_parameter_csvs(cfg: Cfg, out_dir: Path) -> None:
    b, g, c = cfg.system.bess, cfg.system.generator, cfg.costs
    rows = [
        ("energy_kwh", b.energy_kwh, "kWh", "protocol"), ("p_charge_max_kw", b.p_charge_max_kw, "kW", "protocol"),
        ("p_discharge_max_kw", b.p_discharge_max_kw, "kW", "protocol"), ("soc_min", b.soc_min, "-", "protocol"),
        ("soc_max", b.soc_max, "-", "protocol"), ("soc_initial", b.soc_initial, "-", "protocol"),
        ("soc_terminal", b.soc_terminal, "-", "protocol"), ("soc_terminal_tolerance", b.soc_terminal_tolerance, "-", "protocol"),
        ("eta_charge", b.eta_charge, "-", "protocol"), ("eta_discharge", b.eta_discharge, "-", "protocol"),
        ("c_deg", c.bess.c_deg_usd_per_kwh, "USD/kWh throughput", "chosen (LFP throughput proxy)"),
    ]
    pd.DataFrame(rows, columns=["parameter", "value", "unit", "source"]).to_csv(out_dir / "bess_parameters.csv", index=False)
    rows = [
        ("p_min_kw", g.p_min_kw, "kW", "protocol"), ("p_max_kw", g.p_max_kw, "kW", "protocol"),
        ("ramp_up_kw_per_step", g.ramp_up_kw_per_step, "kW/15 min", "protocol"),
        ("ramp_down_kw_per_step", g.ramp_down_kw_per_step, "kW/15 min", "protocol"),
        ("a", c.generator.a_usd_per_kw2h, "USD/kW^2h", "chosen"), ("b", c.generator.b_usd_per_kwh, "USD/kWh", "chosen"),
        ("c", c.generator.c_usd_per_h, "USD/h (committed)", "chosen"), ("pwl_segments", c.generator.pwl_segments, "-", "chosen"),
    ]
    pd.DataFrame(rows, columns=["parameter", "value", "unit", "source"]).to_csv(out_dir / "generator_parameters.csv", index=False)


def run(cfg: Cfg | None = None, write: bool = True) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or load_config()
    df = load_raw(cfg)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp")
    df = df.reindex(full)
    audit = audit_raw(df, cfg)
    flags = quality_flags_hourly(df, cfg)
    df = df.interpolate(limit=2, limit_area="inside")
    ts = build_15min(df, flags, cfg)
    ts = add_calendar(ts, cfg)
    ts = split_days(ts, cfg)
    train = ts["split"] == "train"
    audit["load_scale_factor"] = ts.attrs.get("load_scale")
    audit["v_E_mean_buy_price_train"] = float(ts.loc[train, "buy_price"].mean())
    audit["split_days"] = {k: int(v) for k, v in ts.groupby("split")["day"].nunique().items()}
    audit["split_ranges"] = {k: [str(g.index.min()), str(g.index.max())] for k, g in ts.groupby("split")}
    audit["excluded_days"] = sorted(int(d) for d in ts.loc[ts["day_valid"] == 0, "day"].unique())
    audit["excluded_dates"] = sorted({str(i.date()) for i in ts.index[ts["day_valid"] == 0]})
    hourly = ts[["pv_kw", "wind_kw", "load_kw"]].resample("h").mean()
    sc = cfg.system.data.scaling
    ref = pd.DataFrame({"pv_kw": df["pv"] / sc.pv_reference_kw * cfg.system.pv.capacity_kw,
                        "wind_kw": df["wind"] / sc.wind_reference_kw * cfg.system.wind.capacity_kw,
                        "load_kw": (df["load_inflex"] + df["load_flex"]) * audit["load_scale_factor"]})
    audit["downscaling_max_abs_hourly_error_kw"] = {c: float((hourly[c] - ref[c]).abs().max()) for c in ref.columns}
    if write:
        proc = DATA_DIR / "processed"
        proc.mkdir(parents=True, exist_ok=True)
        ts.to_csv(proc / "timeseries_15min.csv.gz", float_format="%.6g")
        with open(proc / "data_audit.json", "w") as fh:
            json.dump(audit, fh, indent=2)
        write_protocol_csvs(ts, DATA_DIR)
        write_parameter_csvs(cfg, DATA_DIR)
    return ts, audit


def load_processed() -> pd.DataFrame:
    ts = pd.read_csv(DATA_DIR / "processed" / "timeseries_15min.csv.gz", index_col="timestamp", parse_dates=True)
    return ts


if __name__ == "__main__":
    _, a = run()
    print(json.dumps(a, indent=2))
