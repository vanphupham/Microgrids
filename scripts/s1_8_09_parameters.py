"""Section 1.8.9, system and method parameters: Tables 1.19-1.20 and Fig. 1.14 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.19")
C.show_table("1.20")
C.show_so_minus_aro()
C.draw_figure(14)
