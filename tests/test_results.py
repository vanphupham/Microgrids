"""The stored results reproduce the numbers printed in Section 1.8 (no dataset, no solver)."""
import math
from pathlib import Path

import pytest

from scripts import s1_8_results as R

ROOT = Path(__file__).resolve().parents[1] / "results"

# Table 1.10: cost, CVaR 0.95, EENS, override rate (%)
TABLE_1_10 = {
    (1, "PF"): (369.8, 532.9, 0.00, 0.0), (1, "DET"): (409.9, 1119.9, 7.72, 88.3), (1, "SO"): (385.2, 729.5, 2.57, 66.3),
    (1, "ARO_0.50"): (382.3, 585.9, 0.53, 15.4), (1, "MPC"): (373.7, 541.0, 0.15, 87.0), (1, "RMPC_0.50"): (374.6, 541.4, 0.03, 21.8),
    (2, "PF"): (371.5, 689.1, 0.01, 0.1), (2, "DET"): (568.0, 2914.6, 35.94, 98.1), (2, "SO"): (452.0, 1737.9, 11.68, 71.5),
    (2, "ARO_0.75"): (433.9, 1285.3, 6.10, 26.7), (2, "MPC"): (385.1, 710.4, 0.28, 98.9), (2, "RMPC_0.50"): (384.8, 707.5, 0.07, 34.9)}
# Table 1.11: DET, ARO, MPC, RMPC cost; RMPC - MPC with its interval
TABLE_1_11 = {
    "Base": (558.8, 425.5, 394.0, 393.2, -0.8, -2.6, 0.7), "VOLL 2 USD/kWh": (459.2, 413.5, 392.8, 393.1, 0.3, -0.8, 1.2),
    "VOLL 10 USD/kWh": (725.0, 444.7, 396.9, 393.7, -3.2, -9.3, 0.0), "VOLL 20 USD/kWh": (1071.8, 483.6, 400.4, 395.5, -4.8, -11.1, -0.6),
    "BESS 250 kWh": (653.1, 449.1, 409.5, 407.5, -2.0, -8.9, 2.1), "BESS 750 kWh": (494.4, 416.3, 388.8, 387.7, -1.1, -3.2, 0.4),
    "Grid connection 200 kW": (915.7, 488.4, 447.5, 443.6, -3.9, -14.9, 2.3), "Grid connection 400 kW": (419.5, 400.2, 388.4, 386.8, -1.6, -4.7, 0.2)}
# Table 1.12: coverage (%), cost difference with its interval, EENS, corrected energy
TABLE_1_12 = {
    (1, "ARO", "conformal box"): (85.0, 16.1, 8.7, 23.8, 0.79, 4.96), (1, "ARO", "Bonferroni"): (99.5, 158.0, 135.2, 189.7, 4.72, 23.35),
    (1, "ARO", "ellipsoid"): (84.1, 28.0, 17.0, 34.1, 0.04, 9.44), (1, "ARO", "dynamic"): (85.0, 41.9, 30.0, 48.6, 0.00, 11.52),
    (1, "RMPC", "conformal box"): (85.0, 4.2, 3.5, 5.0, 0.06, 3.07), (1, "RMPC", "Bonferroni"): (99.5, 27.2, 22.7, 32.0, 0.11, 2.37),
    (1, "RMPC", "ellipsoid"): (84.1, 5.9, 4.2, 7.5, 0.00, 1.38), (1, "RMPC", "dynamic"): (85.0, 6.6, 4.6, 8.7, 0.00, 1.17),
    (2, "ARO", "conformal box"): (84.0, 5.0, -17.0, 17.2, 1.37, 2.73), (2, "ARO", "Bonferroni"): (98.0, 27.8, -0.6, 42.5, 0.46, 3.20),
    (2, "ARO", "ellipsoid"): (82.3, 6.6, -23.1, 21.7, 0.43, 4.65), (2, "ARO", "dynamic"): (79.5, 11.6, -17.5, 25.8, 0.18, 6.28),
    (2, "RMPC", "conformal box"): (84.0, 5.0, 3.1, 7.5, 0.30, 0.31), (2, "RMPC", "Bonferroni"): (98.0, 12.6, 8.6, 19.0, 0.53, 0.01),
    (2, "RMPC", "ellipsoid"): (82.3, 5.1, 1.8, 13.2, 0.59, 0.22), (2, "RMPC", "dynamic"): (79.5, 5.9, 2.2, 16.1, 0.71, 0.06)}


def close(value, printed, digits):
    assert math.isclose(value, printed, abs_tol=0.5 * 10 ** -digits + 1e-6 + 0.02 * 10 ** -digits), (value, printed)


def test_table_1_10():
    t = R.table_1_10(ROOT)
    assert len(t) == len(TABLE_1_10) and (t.n == 1000).all()
    for r in t.itertuples():
        for v, p, d in zip((r.cost, r.cvar95, r.eens_kwh, r.r_override_pct), TABLE_1_10[r.site, r.strategy], (1, 1, 2, 1)):
            close(v, p, d)


def test_table_1_11():
    t = R.table_1_11(ROOT)
    assert len(t) == len(TABLE_1_11)
    for r in t.itertuples():
        for v, p in zip((r.cost_DET, r.cost_ARO, r.cost_MPC, r.cost_RMPC, r.rmpc_minus_mpc, r.lo, r.hi), TABLE_1_11[r.setting]):
            close(v, p, 1)


def test_table_1_12():
    t = R.table_1_12(ROOT)
    t = t[t.set != "marginal"]
    assert len(t) == len(TABLE_1_12)
    for r in t.itertuples():
        printed = TABLE_1_12[r.site, r.strategy, r.set]
        for v, p, d in zip((r.coverage_pct, r.cost_difference, r.lo, r.hi, r.eens_kwh, r.corrected_kwh), printed, (1, 1, 1, 1, 2, 2)):
            close(v, p, d)
    assert (t.p_eens_holm > 0.05).all()


def test_text_numbers():
    t = R.text_numbers(ROOT).set_index("quantity")
    for name, printed in {"Site 1: cost MPC - DET": (-36.2, -60.1, -19.1), "Site 2: cost MPC - DET": (-182.9, -275.9, -117.6),
                          "kappa = 3: cost RMPC - MPC": (-14.6, -25.9, -7.1)}.items():
        for v, p in zip(t.loc[name, ["value", "lo", "hi"]], printed):
            assert v == pytest.approx(p, abs=0.06)
    assert t.value["Grid connection 200 kW: trajectories with an RMPC solve at the time limit"] == 129
    assert t.value["EENS MPC, minimal controller"] == pytest.approx(30.33, abs=0.005)
    assert t.value["EENS RMPC, minimal controller"] == pytest.approx(0.96, abs=0.005)
    assert (t.value[t.index.str.contains("unannounced")] > 110).all()


def test_kappa_means():
    k = R.kappa_means(ROOT)
    assert k.ens_kwh["MPC", 3.0] == pytest.approx(10.5, abs=0.05) and k.ens_kwh["RMPC_0.50", 3.0] == pytest.approx(7.6, abs=0.05)
