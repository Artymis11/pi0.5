"""Read Arrow in the current environment and run OpenPI norm in the pinned one."""

import json
import os
import importlib.util
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1]
DATA = Path(os.environ.get("PI05_DATA", MODULE / "data")).resolve()
BUILD = Path(os.environ.get("PI05_BUILD", MODULE / "build")).resolve()
DATASET = DATA / "lerobot_20261203_four_objects_phase_verified/local/pi05_b601rs_train"
NORMALIZER_SHA256 = "6c2cea4946fb07e51801530400d2b2fd94730e195cd290d6b6960114eca9739d"


def load_exact_normalizer(source):
    if sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != NORMALIZER_SHA256:
        raise ValueError("Unexpected OpenPI normalization code")
    spec = importlib.util.spec_from_file_location("pinned_openpi_normalize", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def extract(destination):
    import pyarrow.parquet as pq

    meta = json.loads((DATASET / "meta/info.json").read_text(encoding="utf-8"))
    arrays = {}
    seen = 0
    for i in range(meta["total_episodes"]):
        path = DATASET / meta["data_path"].format(episode_chunk=0, episode_index=i)
        table = pq.read_table(path, columns=["index", "frame_index", "observation.state", "action"])
        length = len(table)
        np.testing.assert_array_equal(table["index"].to_numpy(), np.arange(seen, seen + length))
        np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(length))
        for label, field in (("state", "observation.state"), ("actions", "action")):
            value = np.asarray(table[field].to_pylist(), dtype=np.float32)
            if value.shape != (length, 7) or not np.isfinite(value).all():
                raise ValueError(f"Invalid seven-axis values in {path}")
            arrays[f"{label}_{i}"] = value
        seen += length
    if seen != meta["total_frames"] or meta["total_tasks"] != 4:
        raise ValueError("Training rows or task count do not match the dataset")
    np.savez(destination, **arrays)


def normalize(inputs):
    normalizer = load_exact_normalizer(Path(os.environ["OPENPI_REPO"]) / "src/openpi/shared/normalize.py")
    state_stats, action_stats = normalizer.RunningStats(), normalizer.RunningStats()
    with np.load(inputs, allow_pickle=False) as data:
        for i in range(len(data.files) // 2):
            states, actions = data[f"state_{i}"], data[f"actions_{i}"]
            windows = actions[np.minimum(np.arange(len(actions))[:, None] + np.arange(50), len(actions) - 1)]
            for state, window in zip(states, windows, strict=True):
                state_stats.update(state[None])
                action_stats.update(window)
    plan = json.loads((BUILD / "training_plan.json").read_text(encoding="utf-8"))
    if state_stats._count != plan["train_window_starts"] or action_stats._count != 50 * state_stats._count:
        raise ValueError("Unexpected number of rows in normalization")
    stats = {name: run.get_statistics() for name, run in (("state", state_stats), ("actions", action_stats))}
    for name, value in stats.items():
        if value.mean.shape != (7,) or not (np.all(value.std > 0) and np.all(value.q99 > value.q01)):
            raise ValueError(f"Invalid seven-axis statistics for {name}")
    (BUILD / "norm_stats.json").write_text(normalizer.serialize_json(stats), encoding="utf-8", newline="\r\n")
    print(f"Normalized {state_stats._count} training starts and {action_stats._count} action vectors")


if __name__ == "__main__":
    BUILD.mkdir(parents=True, exist_ok=True)
    operation, archive = sys.argv[1:]
    {"extract": extract, "normalize": normalize}[operation](Path(archive))
