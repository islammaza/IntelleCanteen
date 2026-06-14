import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.calibration import fit_calibration

if __name__ == "__main__":
    fit_calibration()
