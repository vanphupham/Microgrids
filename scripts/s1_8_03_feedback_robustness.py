"""Section 1.8.3, value of feedback and of robustness: Table 1.13 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.13")
