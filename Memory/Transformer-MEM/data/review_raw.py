"""Verify each SenseCraft recording before assigning manual review labels."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import zlib

import av
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] / "公共源码"
sys.path.insert(0, str(PROJECT / "scripts"))
from recorder_gaps import recorder_gaps
from convert_sensecraft_v3_openpi import CAMERAS, fields_for_episode, read_source, write_json

ROOT = None  # Set to the project that owns the selected dataset by buttons.review().
SAVED_FRAMES = re.compile(r"Map:\s*100%.*?\b(\d+)/(\d+)\s*\[")


def formal_segments(recording, episodes):
    timeline_path = recording / "collection_phase.jsonl"
    payload = timeline_path.read_bytes()
    events = [json.loads(line) for line in payload.splitlines() if line]
    active, last_recording, saving, saved = {}, {}, {}, {}
    for event in events:
        number, stage, change, timestamp = (event[k] for k in ("episode", "phase", "event", "ts_ms"))
        if (stage, change) == ("recording", "enter"):
            active[number] = timestamp
        elif (stage, change) == ("recording", "exit"):
            if number in active:
                last_recording[number] = (active.pop(number), timestamp)
        elif (stage, change) == ("saving", "enter"):
            if number in last_recording:
                saving[number] = last_recording[number]
        elif (stage, change) == ("saving", "exit"):
            if number in saving:
                if number in saved:
                    raise ValueError(f"Multiple saved attempts for {recording.name}/{number}")
                saved[number] = saving.pop(number)
    log = recording / "lerobot_record.log"
    save_ordinals = re.findall(r"\[webui-phase\] enter phase=saving episode=(\d+)[^\n]*\n(.*?)\[webui-phase\] exit phase=saving episode=\1(?:\s|$)",
                               log.read_text(encoding="utf-8-sig"), re.S)
    frames_by_episode = {}
    for ordinal, content in save_ordinals:
        sizes = {int(size) for size, total in SAVED_FRAMES.findall(content) if size == total}
        if len(sizes) != 1 or int(ordinal) in frames_by_episode:
            raise ValueError(f"Ambiguous save log for {recording.name}/{ordinal}: {sizes}")
        frames_by_episode[int(ordinal)] = sizes.pop()
    if set(saved) != set(frames_by_episode) or set(saved) != set(range(1, len(episodes) + 1)):
        raise ValueError(f"Recording, save log and export episode counts disagree for {recording}")
    rows = []
    for episode in episodes:
        index = episode["episode_index"]
        count = episode["length"]
        ordinal = index + 1
        start, stop = saved[ordinal]
        delta = round(count / 30 * 1000 - (stop - start), 3)
        if frames_by_episode[ordinal] != count:
            raise ValueError(f"Saved frame count mismatch: {recording.name}/{ordinal}")
        rows.append({"source_episode": index, "phase": "recording", "entered_ms": start, "exited_ms": stop,
                     "saved_frames": count, "duration_difference_ms": delta})
    return {"recording_id": recording.name, "source_phase_log": str(timeline_path),
            "source_phase_sha256": sha256(payload).hexdigest(), "saved_recording_segments": rows}


def inspect_batch(name, dataset_id, count):
    source = ROOT / "datasets" / dataset_id
    state = json.loads((source / "state.json").read_bytes())
    info, episodes, data = read_source(source, count)
    original_recording = ROOT / "recordings" / state["recording_id"]
    phase = formal_segments(original_recording, episodes)
    loops = recorder_gaps(original_recording / "lerobot_record.log")
    rows, keyframes, picked = [], {}, {}
    for episode in episodes:
        index = episode["episode_index"]
        frames = fields_for_episode(data, episode)
        action = np.asarray(frames["action"].to_pylist())
        obs = np.asarray(frames["observation.state"].to_pylist())
        size = len(frames)
        chosen = [24, round((size - 1) * .34), round((size - 1) * .50),
                  round((size - 1) * .63), round((size - 1) * .76), size - 3]
        for order, local in enumerate(chosen):
            keyframes[episode["dataset_from_index"] + local] = (index, order)
        raw_steps = np.abs(np.diff(action, axis=0))
        state_steps = np.abs(np.diff(obs, axis=0))
        rows.append({"source_episode": index, "length": size, "tasks": episode["tasks"],
                     "keyframes": chosen, "loop": loops.get(index + 1), "videos": {},
                     "action_max_by_axis": np.max(raw_steps, axis=0).tolist(),
                     "action_max_step_frame": (1 + raw_steps.argmax(axis=0)).tolist(),
                     "state_max_by_axis": np.max(state_steps, axis=0).tolist(),
                     "state_max_step_frame": (1 + state_steps.argmax(axis=0)).tolist()})
    for camera in CAMERAS:
        file = source / info["video_path"].format(video_key=camera, chunk_index=0, file_index=0)
        hashes, times = [], []
        with av.open(str(file)) as video:
            stream = video.streams.video[0]
            for frame_id, frame in enumerate(video.decode(stream)):
                times.append(float(frame.pts * frame.time_base))
                hashes.append(zlib.crc32(np.ascontiguousarray(
                    np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(frame.height, -1)[:, :frame.width])))
                if frame_id in keyframes:
                    index, order = keyframes[frame_id]
                    picked[(camera, index, order)] = frame.to_image()
        if len(hashes) != len(data):
            raise ValueError(f"Video length mismatch in {file}")
        np.testing.assert_allclose(times, np.arange(len(data)) / 30, atol=1e-5, rtol=0)
        for row, episode in zip(rows, episodes, strict=True):
            lo, hi = episode["dataset_from_index"], episode["dataset_to_index"]
            block = np.asarray(hashes[lo:hi], dtype=np.int64)
            matches = np.flatnonzero(np.diff(block) == 0)
            row["videos"][camera] = {"frames": len(block), "identical_luma_ending_frames": (matches + 1).tolist()}
    for group_start in range(0, count, 10):
        batch_rows = rows[group_start:group_start + 10]
        for camera, camera_key in zip(CAMERAS, ("front", "wrist"), strict=True):
            sheet = Image.new("RGB", (6 * 212, len(batch_rows) * 177), "#181818")
            draw = ImageDraw.Draw(sheet)
            for row_no, row in enumerate(batch_rows):
                index = row["source_episode"]
                for order, local in enumerate(row["keyframes"]):
                    pic = picked[(camera, index, order)].resize((212, 159), Image.Resampling.LANCZOS)
                    sheet.paste(pic, (212 * order, 177 * row_no))
                    draw.text((212 * order + 5, 177 * row_no + 161),
                              f"{name} {index + 1:02d}  f{local}  {local / 30:.1f}s", fill="white")
            sheet.save(HERE / f"{name}_{group_start + 1:02d}_{camera_key}.jpg", quality=90)
    points = Image.new("RGB", (5 * 320, ((count + 4) // 5) * 260), "#181818")
    draw = ImageDraw.Draw(points)
    for row in rows:
        index = row["source_episode"]
        x, y = (index % 5) * 320, (index // 5) * 260
        points.paste(picked[(CAMERAS[0], index, 0)].resize((320, 240), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 6, y + 243), f"{name} {index + 1:02d}", fill="white")
    points.save(HERE / f"{name}_initial_points.jpg", quality=92)
    return {"source": str(source), "name": state["dataset_name"], "frames": len(data),
            "phase_verification": phase, "episodes": rows}
