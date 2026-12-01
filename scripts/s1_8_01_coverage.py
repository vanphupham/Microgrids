"""Section 1.8.1, forecast uncertainty and empirical coverage: Table 1.9 and Fig. 1.8 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.9")
C.draw_figure(8)
