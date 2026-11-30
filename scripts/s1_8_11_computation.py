"""Section 1.8.11, computational performance: Table 1.24 and Fig. 1.17 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.24")
C.draw_figure(17)
