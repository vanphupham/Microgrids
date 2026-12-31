"""Section 1.8.1: configuration of the two sites (config/site1, config/site2) and the parameter set of Table 1.9."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# MICROGRID_SITE = 1 (interpolated hourly data) or 2 (measured UC San Diego data); every site has its own folders
SITE = os.environ.get("MICROGRID_SITE", "1")
CONFIG_DIR = Path(ROOT / "config" / f"site{SITE}")
DATA_DIR = Path(ROOT / "data" / f"site{SITE}")
RESULTS_DIR = ROOT / "results" / f"site{SITE}"


class Cfg(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def __deepcopy__(self, memo):
        return Cfg(copy.deepcopy(dict(self), memo))


def _wrap(obj):
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def load_config(config_dir: Path | str = CONFIG_DIR, overrides: dict | None = None) -> Cfg:
    cfg = Cfg()
    for name in ("system", "costs", "uncertainty", "experiment"):
        with open(Path(config_dir) / f"{name}.yaml") as fh:
            cfg[name] = _wrap(yaml.safe_load(fh))
    if overrides:
        apply_overrides(cfg, overrides)
    return cfg


def apply_overrides(cfg: Cfg, overrides: dict) -> Cfg:
    # dotted-path overrides, e.g. {"system.grid.import_max_kw": 500}
    for key, value in overrides.items():
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = _wrap(value)
    return cfg


@dataclass(frozen=True)
class Params:
    dt: float
    steps_per_day: int
    pv_cap: float
    wind_cap: float
    dg_pmin: float
    dg_pmax: float
    dg_rup: float
    dg_rdn: float
    dg_a: float
    dg_b: float
    dg_c: float
    dg_segments: int
    E: float
    pch_max: float
    pdis_max: float
    soc_min: float
    soc_max: float
    soc0: float
    soc_T: float
    soc_T_tol: float
    eta_c: float
    eta_d: float
    imp_max: float
    exp_max: float
    rho_dr: float
    c_deg: float
    c_curt: float
    c_dr: float
    voll: float
    c_spill: float
    v_E: float

    @property
    def has_bess(self) -> bool:
        return self.E > 1e-9 and (self.pch_max > 0 or self.pdis_max > 0)

    @property
    def mc_max(self) -> float:
        # highest marginal DG cost (USD/kWh), prices upward recourse conservatively in the robust layer
        return self.dg_b + 2 * self.dg_a * self.dg_pmax

    @property
    def mc_min(self) -> float:
        return self.dg_b + 2 * self.dg_a * self.dg_pmin

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


def params_from_cfg(cfg: Cfg, v_E: float | None = None) -> Params:
    s, c = cfg.system, cfg.costs
    if v_E is None:
        v_E = c.get("terminal_energy_value", 0.08)
        if v_E == "auto":
            raise ValueError("terminal_energy_value is 'auto': pass v_E from the data pipeline")
    b = s.bess
    return Params(
        dt=s.simulation.dt_minutes / 60.0,
        steps_per_day=int(s.simulation.steps_per_day),
        pv_cap=float(s.pv.capacity_kw),
        wind_cap=float(s.wind.capacity_kw),
        dg_pmin=float(s.generator.p_min_kw),
        dg_pmax=float(s.generator.p_max_kw),
        dg_rup=float(s.generator.ramp_up_kw_per_step),
        dg_rdn=float(s.generator.ramp_down_kw_per_step),
        dg_a=float(c.generator.a_usd_per_kw2h),
        dg_b=float(c.generator.b_usd_per_kwh),
        dg_c=float(c.generator.c_usd_per_h),
        dg_segments=int(c.generator.pwl_segments),
        E=float(b.energy_kwh),
        pch_max=float(b.p_charge_max_kw),
        pdis_max=float(b.p_discharge_max_kw),
        soc_min=float(b.soc_min),
        soc_max=float(b.soc_max),
        soc0=float(b.soc_initial),
        soc_T=float(b.soc_terminal),
        soc_T_tol=float(b.soc_terminal_tolerance),
        eta_c=float(b.eta_charge),
        eta_d=float(b.eta_discharge),
        imp_max=float(s.grid.import_max_kw),
        exp_max=float(s.grid.export_max_kw),
        rho_dr=float(s.demand_response.max_fraction),
        c_deg=float(c.bess.c_deg_usd_per_kwh),
        c_curt=float(c.curtailment.c_curt_usd_per_kwh),
        c_dr=float(c.demand_response.c_dr_usd_per_kwh),
        voll=float(c.shedding.voll_usd_per_kwh),
        c_spill=float(c.spill.c_spill_usd_per_kwh),
        v_E=float(v_E),
    )
