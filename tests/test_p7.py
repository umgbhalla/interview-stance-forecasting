"""Keep LightGBM's OpenMP runtime separate from TabPFN's torch runtime."""

import os
import subprocess
import sys


def test_p7_isolated():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "scripts/check_p7.py"],
        env={**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
        check=True,
    )
