"""Read the training split passed by buttons.build()."""
import json
import numpy as np

DATASET = None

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
