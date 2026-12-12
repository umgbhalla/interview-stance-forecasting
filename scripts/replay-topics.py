"""Reproduce the host-only TRAIN comparison."""

import argparse
from pathlib import Path

from decode_predict.topic_replay import replay

parser = argparse.ArgumentParser(description=__doc__)
for name in ("scale", "topics", "folder", "out"):
    parser.add_argument("--" + name, type=Path, required=True)
replay(**vars(parser.parse_args()))
