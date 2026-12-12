#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TABPFN_DISABLE_TELEMETRY=1
uv run --locked --extra tabular pytest -q tests/test_tabular.py
