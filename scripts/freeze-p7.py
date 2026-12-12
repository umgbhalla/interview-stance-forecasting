"""Fit M2 exclusively on the original registered TRAIN cohort."""

import argparse
import json
from pathlib import Path

from decode_predict.p7 import freeze, training

parser = argparse.ArgumentParser(description=__doc__)
for key in ["scale", "folder", "topics"]:
    parser.add_argument("--" + key, type=Path, required=True)
print(
    json.dumps(freeze(training(**vars(parser.parse_args()))), indent=2, sort_keys=True)
)
