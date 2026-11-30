"""Section 1.8.6, price of robustness and choice of the budget: Table 1.16 and Fig. 1.10 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.16")
C.draw_figure(10)
