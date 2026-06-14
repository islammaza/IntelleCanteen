import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.post_corrections import fit_corrections

if __name__ == "__main__":
    fit_corrections()
