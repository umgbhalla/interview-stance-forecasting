"""Run the frozen host-topic comparison on TRAIN only."""

import argparse
from pathlib import Path

from decode_predict.topic_resolution import replay

parser = argparse.ArgumentParser(description=__doc__)
for key in ["scale", "occasion", "final", "out"]:
    parser.add_argument("--" + key, type=Path, required=True)
replay(**vars(parser.parse_args()))
