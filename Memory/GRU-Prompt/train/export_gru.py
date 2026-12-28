"""按早期 ButtonSequence 的数组约定重建转换。仅使用可信的本地训练产物。"""

import argparse
from pathlib import Path

import numpy as np
import torch

from gru_data import COLORS, OUTPUT
from visual_memory import History


def arrays(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if tuple(state["colors"]) != COLORS:
        raise ValueError("Unexpected output class order")
    net = History()
    net.load_state_dict(state["weights"], strict=True)
    vals = {"colors": np.asarray(COLORS, dtype=np.str_),
            "mean": state["mean"].detach().cpu().numpy()}
    vals.update({k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    if vals["mean"].shape != (1920,):
        raise ValueError("Expected the mean image feature to have 1,920 values")
    for name, value in vals.items():
        if name != "colors" and (value.dtype != np.float32 or not np.isfinite(value).all()):
            raise ValueError(f"Unexpected tensor {name}")
    return vals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=OUTPUT / "demo3_gru.pt")
    parser.add_argument("destination", type=Path, nargs="?", default=OUTPUT / "gru.npz")
    args = parser.parse_args()
    packed = arrays(args.checkpoint)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("xb") as stream:
        np.savez(stream, **packed)
    with np.load(args.destination, allow_pickle=False) as reopened:
        if set(reopened.files) != set(packed):
            raise ValueError("Missing arrays")
        for name, values in packed.items():
            np.testing.assert_array_equal(reopened[name], values)
    print(f"Verified {len(packed)} arrays")


if __name__ == "__main__":
    main()
