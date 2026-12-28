"""早期 GRU 只需要颜色顺序、派生目录名和读写位置。"""

import json
import os
from pathlib import Path


TRAIN = Path(__file__).resolve().parent
HERE = Path(os.environ.get("BUTTON_DATA", TRAIN.parents[1] / "Transformer-MEM" / "data"))
OUTPUT = Path(os.environ.get("BUTTON_RUN", "gru-output"))
COLORS = ("pink", "gray", "yellow", "green")
DATASET = "lerobot_buttons_20261213_phase_verified"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
