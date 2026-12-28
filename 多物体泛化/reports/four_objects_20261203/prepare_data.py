"""Curate the four-object OpenPI train/holdout split and mark cube positions."""

import os
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1]
SHARED = MODULE.parent / "公共源码"
sys.path.insert(0, str(SHARED / "scripts"))
from merge_openpi_recordings import VIDEO_PATH, merge_split, read_json, write_json


DATA = Path(os.environ.get("PI05_DATA", MODULE / "data")).resolve()
BUILD = Path(os.environ.get("PI05_BUILD", MODULE / "build")).resolve()
OUTPUT = DATA / "lerobot_20261203_four_objects_phase_verified"
SOURCE_DIRS = {
    "plush_tissue": "lerobot_20261130_plush85_tissue50_phase_verified",
    "red_blue": "lerobot_20261129_cube_redblue19_phase_verified",
    "red_right": "lerobot_20261129_redcube19_right_phase_verified",
}


def phase_rows(sources):
    lookup = {}
    for item in sources:
        payload = Path(item["source_phase_log"]).read_bytes()
        if sha256(payload).hexdigest() != item["source_phase_sha256"]:
            raise ValueError(f"Source phase log changed for {item['recording_id']}")
        for row in item["saved_recording_segments"]:
            if row["phase"] != "recording":
                raise ValueError(f"Non-recording row in phase audit: {row}")
            lookup[item["recording_id"], row["source_episode"]] = row["saved_frames"]
    return lookup


def cube_point(root, split, episode, color):
    media = root / "local" / f"pi05_b601rs_{split}" / VIDEO_PATH.format(
        episode_chunk=0, video_key="observation.images.front", episode_index=episode)
    with av.open(str(media)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index == 24:
                rgb = frame.to_ndarray(format="rgb24")
                break
        else:
            raise ValueError(f"Missing frame 24 in {media}")
    x0, y0 = 229, 132
    hsv = cv2.cvtColor(rgb[y0:343, x0:535], cv2.COLOR_RGB2HSV)
    if color == "red":
        mask = cv2.inRange(hsv, (0, 90, 35), (12, 255, 255))
        mask |= cv2.inRange(hsv, (167, 90, 35), (179, 255, 255))
    else:
        mask = cv2.inRange(hsv, (82, 85, 24), (132, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    best = sorted([(int(area), x + x0, y + y0) for (_, _, w, h, area), (x, y)
                   in zip(stats[1:], centers[1:], strict=True)
                   if 120 <= area <= 1700 and 12 <= w <= 52 and 12 <= h <= 52], reverse=True)
    if not best or (len(best) > 1 and best[1][0] > best[0][0] * 0.60):
        raise ValueError(f"Could not identify one {color} cube in {media}: {best}")
    _, x, y = best[0]
    return [round(x / 2, 2), round(y / 2, 2)], Image.fromarray(rgb).resize((320, 240))


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    groups = [(label, DATA / name, read_json(DATA / name / "conversion_manifest.json"))
              for label, name in SOURCE_DIRS.items()]
    base = groups[0][2]
    sources = [*base["source_recordings"], *(manifest["phase_verification"] for _, _, manifest in groups[1:])]
    phases = phase_rows(sources)
    tissue = read_json(DATA / "lerobot_20261129_paperbox30_phase_verified" / "conversion_manifest.json")
    trim = tissue["verified_exception_trim"]
    trim_key = tissue["phase_verification"]["recording_id"], trim["source_episode"]
    frames_for_sheet = {}
    for label, dataset, manifest in groups:
        if not manifest["numeric_labels_verified"]:
            raise ValueError(f"Unverified source: {dataset}")
        for split, rows in manifest["splits"].items():
            for row in rows:
                if label != "plush_tissue":
                    phase = manifest["phase_verification"]
                    color = manifest["visual_episode_review"]["color_by_source_ordinal"][str(row["source_episode"] + 1)]
                    point, frame = cube_point(dataset, split, row["episode"], color)
                    row.update(source_recording=phase["recording_id"], source_dataset=Path(manifest["source"]).name,
                               initial_point_camera_320x240_xy=point, initial_point_frame=24,
                               task_prompt=f"Pick up the {color} cube and place it in the marked area.")
                    frames_for_sheet[split, row["source_recording"], row["source_episode"]] = frame
                lo, hi = row["frame_range"]
                source_key = row["source_recording"], row["source_episode"]
                if source_key == trim_key:
                    row["trim_start_frames"] = trim["removed_episode_local_frame_range"][1]
                phase_length = phases[source_key]
                if hi - lo + row.get("trim_start_frames", 0) != phase_length:
                    raise ValueError(f"Derived length does not match the saved recording length: {row}")

    references = [row["initial_point_camera_320x240_xy"] for row in groups[1][2]["splits"]["train"]
                  if "red cube" in row["task_prompt"]]
    selections = set()
    right = groups[2][2]["splits"]["train"]
    while len(selections) < 2:
        candidate = max((row for row in right if row["source_episode"] not in selections),
                        key=lambda row: min(math.dist(row["initial_point_camera_320x240_xy"], ref)
                                            for ref in references))
        selections.add(candidate["source_episode"])
        references.append(candidate["initial_point_camera_320x240_xy"])

    tasks = sorted({row["task_prompt"] for _, _, manifest in groups for row in manifest["splits"]["train"]})
    task_indices = {task: index for index, task in enumerate(tasks)}
    with TemporaryDirectory(prefix="four-object-stage-", dir=DATA) as temporary:
        stage = Path(temporary) / "dataset"
        splits = {split: merge_split(stage, split, groups, task_indices,
                                    include_source_episodes={"red_right": selections} if split == "train" else None)
                  for split in ("train", "val")}
        ids = {split: {(row["source_recording"], row["source_episode"]) for row in rows}
               for split, rows in splits.items()}
        if ids["train"] & ids["val"] or any(len(ids[split]) != len(rows) for split, rows in splits.items()):
            raise ValueError("Repeated or leaking source episodes")
        counts = {split: dict(Counter(row["task_prompt"] for row in rows)) for split, rows in splits.items()}
        cube_counts = {task.split()[3]: n for task, n in counts["train"].items() if " cube " in task}
        if cube_counts != {"red": 10, "blue": 7} or len(splits["train"]) != 124 or len(splits["val"]) != 33:
            raise ValueError(f"The train/holdout counts differ from the approved plan: {counts}")
        manifest = {"task_prompt": None, "task_prompts": tasks, "numeric_labels_verified": True,
                    "formal_recording_only": True, "source_recordings": sources,
                    "split_episode_counts_by_task": counts, "splits": splits,
                    "intentionally_excluded_cubes": {groups[1][2]["phase_verification"]["recording_id"]: [1],
                                                       groups[2][2]["phase_verification"]["recording_id"]: [11]},
                    "extra_red_source_ordinals": sorted(n + 1 for n in selections)}
        write_json(stage / "conversion_manifest.json", manifest)
        stage.rename(OUTPUT)

    marked = [(split, row) for split, rows in splits.items() for row in rows if " cube " in row["task_prompt"]]
    sheet = Image.new("RGB", (5 * 320, math.ceil(len(marked) / 5) * 264), "#202020")
    draw = ImageDraw.Draw(sheet)
    for index, (split, row) in enumerate(marked):
        x, y = index % 5 * 320, index // 5 * 264
        sheet.paste(frames_for_sheet[split, row["source_recording"], row["source_episode"]], (x, y))
        cx, cy = row["initial_point_camera_320x240_xy"]
        draw.ellipse((x + cx - 9, y + cy - 9, x + cx + 9, y + cy + 9), outline="#faff6b", width=2)
        draw.text((x + 6, y + 244), f"{split} {row['source_recording'][-5:]} #{row['source_episode'] + 1}"
                  f" {row['task_prompt'].split()[3]}", fill="white")
    sheet.save(BUILD / "cube_points.jpg", quality=91)
    n = sum(row["frame_range"][1] - row["frame_range"][0] for row in splits["train"])
    updates = math.ceil(n * 6 / 32)
    write_json(BUILD / "training_plan.json", {"train_window_starts": n, "batch_size": 32, "target_epochs": 6,
                                                 "optimizer_updates": updates, "episode_counts": counts})
    print(n, updates, counts, manifest["extra_red_source_ordinals"], flush=True)


if __name__ == "__main__":
    main()
