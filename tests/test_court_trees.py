"""Keep the frozen P7 LightGBM import out of the PyTorch test process."""

import subprocess
import sys
from pathlib import Path


def test_court_trees():
    # Loading both native runtimes together can crash macOS during model load.
    cases = Path(__file__).with_name("court_cases.py")
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(cases)], check=True)
