"""Section 1.8.4, sensitivity of the intervals to the resampling scheme: Table 1.14 from the stored results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import chapter_results as C

C.show_table("1.14")
