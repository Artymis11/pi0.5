"""本任务数据复核。只读已转换的 v2.1 目录和它引用的 SenseCraft v3.0 数据。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from check_bundle import ROOT, CFG, check_split, expect


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(dataset, shared):
    split = check_split()
    settings = CFG["dataset"]
    manifest = read(dataset / "conversion_manifest.json")
    expect(manifest["task_prompt"] == CFG["prompt"] and manifest["fps"] == settings["fps"], "任务或时基不匹配")
    source = Path(manifest["source"]).resolve(strict=True)
    phase = manifest["phase_verification"]
    log = Path(phase["source_phase_log"])
    expect(read(source / "state.json")["recording_id"] == phase["recording_id"], "采集来源不一致")
    expect(log.parent.name == phase["recording_id"], "阶段日志目录不匹配")
    expect(sha256(log.read_bytes()).hexdigest() == settings["phase_log_sha256"], "原厂阶段日志指纹")
    events = {tuple(e.get(k) for k in ("episode", "phase", "event", "ts_ms"))
              for e in map(json.loads, log.read_text(encoding="utf-8-sig").splitlines())}
    segments = {s["source_episode"]: s for s in phase["saved_recording_segments"]}

    # 公共转换器检查 v3.0 的原始帧序、双摄区间、状态和动作。这里不重写数据。
    sys.path.insert(0, str(shared / "scripts"))
    from convert_sensecraft_v3_openpi import read_source, fields_for_episode, VALUES
    import av
    import numpy as np
    import pyarrow.parquet as parquet
    _, original, source_rows = read_source(source, len(split))
    for spec in split:
        i = int(spec["source_episode"])
        seg = segments[i]
        expect(seg["phase"] == "recording" and seg["saved_frames"] == int(spec["saved_frames"]), i)
        for event, time_key in (("enter", "entered_ms"), ("exit", "exited_ms")):
            expect((i + 1, "recording", event, seg[time_key]) in events, f"第 {i + 1} 条正式段")
        k = int(spec["split_episode"])
        role = spec["split"]
        dest = manifest["splits"][role][k]
        expect(dest["source_episode"] == i and dest["episode"] == k, i)
        expect(dest["source_frame_range"] == [int(spec["raw_begin"]), int(spec["raw_end"])], i)
        expect(dest["frame_range"] == [int(spec["split_begin"]), int(spec["split_end"])], i)
        root = dataset / "local" / f"pi05_b601rs_{role}"
        info = read(root / "meta/info.json")
        fmt = {"episode_chunk": k // info["chunks_size"], "episode_index": k}
        table = parquet.read_table(root / info["data_path"].format(**fmt))
        raw = fields_for_episode(source_rows, original[i])
        expect(len(raw) == seg["saved_frames"], i)
        kept = raw.slice(int(spec["trim_head"]))
        expect(len(kept) == int(spec["retained_frames"]) == len(table), i)
        for name in VALUES:
            np.testing.assert_array_equal(table[name].to_pylist(), kept[name].to_pylist())
        np.testing.assert_array_equal(table["index"].to_numpy(), np.arange(*dest["frame_range"]))
        np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(len(kept)) / 30, atol=1e-5, rtol=0)
        for cam in ("observation.images.front", "observation.images.gripper"):
            path = root / info["video_path"].format(video_key=cam, **fmt)
            with av.open(str(path)) as clip:
                expect(clip.streams.video[0].frames == len(kept), f"第 {i + 1} 条 {cam} 帧数")
    print("通过：原厂阶段、原始/派生数值、采样时基与两路视频声明帧数")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--shared", type=Path, default=ROOT.parent / "公共源码")
    args = parser.parse_args()
    validate(args.dataset.resolve(strict=True), args.shared.resolve(strict=True))
