"""Example 1: one day, several EMS methods, the same realization (python examples/01_one_day.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import api

day = api.case("S9", date="2017-09-05")
summary, dispatch = api.compare(day, ["DET", "SO", "RO-2S@0.5", "DMPC", "RMPC@0.5"])
print(summary[["method", "cost_usd", "ens_kwh", "soc_min", "soc_final"]].round(2).to_string(index=False))

out = Path(__file__).resolve().parents[1] / "outputs"
out.mkdir(exist_ok=True)
for png in api.plot_day(dispatch, out / "example1_S9"):
    print("figure:", png)

rmpc = dispatch["RMPC@0.5"]
print(rmpc[["t", "P_DG", "P_dis", "P_ch", "P_imp", "P_shed", "SOC_next"]].iloc[68:84].round(1).to_string(index=False))
