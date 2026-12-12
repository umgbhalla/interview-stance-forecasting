#!/usr/bin/env bash
# Reproduce the full CPU smoke test in an isolated environment under runs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
envdir="$PWD/runs/tabular-env"
if [[ ! -x "$envdir/bin/python" ]]; then uv venv --python 3.13 "$envdir"; fi
source "$envdir/bin/activate"
uv pip install numpy==2.5.5 pandas==2.3.3 scikit-learn==1.6.1 pytest==9.2.0 \
    imodels==3.0.4 six==1.17.0 gosdt==1.0.4 tabpfn==10.3.0 \
    cython==3.0.12 setuptools==84.2.1 wheel==0.48.0

# fasttrees pins a pre-Python-3.13 scientific stack. Update pandas API names
# and sklearn mixin order only. Replace the file atomically to leave uv's cache intact.
uv pip install --no-deps fasttrees==1.3.1
python - <<'PY'
from pathlib import Path
import re, sysconfig
path = Path(sysconfig.get_path("purelib")) / "fasttrees/fasttrees.py"
s = path.read_text().replace("labels=[", "codes=[")
s = s.replace("BaseEstimator, ClassifierMixin):", "ClassifierMixin, BaseEstimator):")
s = re.sub(r"ret_ser.set_value\(([^,]+), (.*)\)", r"ret_ser.loc[\1] = \2", s)
tmp = path.with_suffix(".tmp")
tmp.write_text(s)
tmp.replace(path)
PY

download() {
    if [[ ! -f "$2" ]]; then curl --fail -sSL "$1" -o "$2.part"; mv "$2.part" "$2"; fi
    echo "$3  $2" | shasum -a 256 -c -
}
# Regenerate CORELS bindings for Python 3.13 and remove its obsolete NumPy build flag.
if ! python -c 'import corels' 2>/dev/null; then
    download https://files.pythonhosted.org/packages/c8/a9/2817e6f465f36ade1fc3a3d29fd8af299bb4fac137ea0885a52259121eb8/corels-1.1.29.tar.gz \
        runs/corels.tar.gz a58c33674b337278897d8fa47953a74878660f58b238522048656531df8f3c19
    tar xzf runs/corels.tar.gz -C runs
    (
        cd runs/corels-1.1.29
        sed -i.bak '/__builtins__/d' setup.py
        cython -3 --cplus corels/_corels.pyx
        uv pip install --no-build-isolation .
    )
fi
file=tabpfn-v2-classifier-finetuned-zk73skhh.ckpt
download "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/$file" \
    "runs/$file" cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49
export TABPFN_DISABLE_TELEMETRY=1 DP_TABPFN_CHECKPOINT="$PWD/runs/$file" PYTHONPATH=src
python -m pytest -q tests/test_tabular.py
