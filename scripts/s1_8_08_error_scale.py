"""Section 1.8.8, magnitude of the forecast errors: Table 1.18 and Figs. 1.12-1.13 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.18")
C.draw_figure(12)
C.draw_figure(13)
