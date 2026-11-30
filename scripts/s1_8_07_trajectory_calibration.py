"""Section 1.8.7, trajectory-level calibration of the set: Table 1.17 and Fig. 1.11 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.17")
C.draw_figure(11)
