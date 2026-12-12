"""Build the upstream CORELS sdist with Python 3.13 bindings."""

import hashlib
import io
import subprocess
import sys
import tarfile
import urllib.request
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import build_meta

URL = "https://files.pythonhosted.org/packages/c8/a9/2817e6f465f36ade1fc3a3d29fd8af299bb4fac137ea0885a52259121eb8/corels-1.1.29.tar.gz"
SHA = "a58c33674b337278897d8fa47953a74878660f58b238522048656531df8f3c19"


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("unexpected sdist")
    with TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(tmp, filter="data")
        with chdir(Path(tmp) / "corels-1.1.29"):
            setup = Path("setup.py")
            setup.write_text(
                setup.read_text().replace("__builtins__.__NUMPY_SETUP__ = False", "")
            )
            # predict_wrap reads next_rule uninitialized for a default-only list.
            binding = Path("corels/_corels.pyx")
            binding.write_text(
                binding.read_text().replace(
                    "for s in range(nsamples):\n        for r in range(n_rules):",
                    "for s in range(nsamples):\n        next_rule = 1\n        for r in range(n_rules):",
                )
            )
            subprocess.run(
                [sys.executable, "-m", "cython", "-3", "--cplus", "corels/_corels.pyx"],
                check=True,
            )
            return build_meta.build_wheel(wheel_directory, config_settings)
