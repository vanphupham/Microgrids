"""Section 1.8.10, stress scenarios: Tables 1.21-1.23 and Figs. 1.15-1.16 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.21")
C.show_table("1.22")
C.show_table("1.23")
C.draw_figure(15)
C.draw_figure(16)
