"""Build the upstream fasttrees sdist with Python 3.13 bindings."""

import hashlib
import io
import re
import tarfile
import urllib.request
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import build_meta

URL = "https://files.pythonhosted.org/packages/02/19/4ce74bb38cfe345d294745cdbbd7f50e18b7921093f091316482c9eb7a32/fasttrees-1.3.1.tar.gz"
SHA = "235c8523df1b522b69093461bfb30464991afae2881fd009d671eef4e94241c9"


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("unexpected sdist")
    with TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(tmp, filter="data")
        with chdir(Path(tmp) / "fasttrees-1.3.1"):
            setup = Path("setup.py")
            setup.write_text(
                setup.read_text().split("install_requires=")[0]
                + "install_requires=['pandas>=2.2,<3','scikit-learn>=1.6,<1.8','six'])"
            )
            path = Path("fasttrees/fasttrees.py")
            s = path.read_text().replace("labels=[", "codes=[")
            s = s.replace(
                "BaseEstimator, ClassifierMixin):", "ClassifierMixin, BaseEstimator):"
            )
            path.write_text(
                re.sub(
                    r"ret_ser.set_value\(([^,]+), (.*)\)", r"ret_ser.loc[\1] = \2", s
                )
            )
            return build_meta.build_wheel(wheel_directory, config_settings)
