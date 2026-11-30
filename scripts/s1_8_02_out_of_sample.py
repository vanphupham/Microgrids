"""Section 1.8.2, out-of-sample cost and reliability: Tables 1.11-1.12 and Fig. 1.9 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.11")
C.show_table("1.12")
C.draw_figure(9)
