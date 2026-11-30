"""Section 1.8: rebuild every stored metric, table, figure, and QA file from the run logs in results/guide/raw (no solver)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis.additional as RA
import analysis.campaign as GA
import analysis.supplement as GS

if len(sys.argv) > 1:
    GA.set_root(Path(sys.argv[1]))
GA.main()
GS.main()
if GA.available("rev_"):
    for part in (RA.part_kappa, RA.part_cal, RA.part_real, RA.part_sens, RA.part_qa):
        part()
