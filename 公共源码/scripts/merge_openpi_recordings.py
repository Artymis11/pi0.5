"""Combine verified v2.1 OpenPI recordings without reshuffling their holdouts."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet

from convert_sensecraft_v3_openpi import CAMERAS, DATA_PATH, STATS, VIDEO_PATH, write_json, write_jsonl


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def reuse_file(source, destination):
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f"Missing or empty dataset file: {source}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def merge_split(stage, split, recordings, task_indices, *, include_source_episodes=None):
    target = stage / "local" / f"pi05_b601rs_{split}"
    meta = target / "meta"
    meta.mkdir(parents=True)
    (target / "data/chunk-000").mkdir(parents=True)
    for camera in CAMERAS:
        (target / f"videos/chunk-000/{camera}").mkdir(parents=True)

    episodes, statistics, candidates = [], [], []
    frames_total = 0
    contract = None
    for label, dataset_root, manifest in recordings:
        dataset = dataset_root / "local" / f"pi05_b601rs_{split}"
        info = read_json(dataset / "meta/info.json")
        identity = {k: info[k] for k in ("codebase_version", "robot_type", "fps", "features", "data_path", "video_path")}
        if (identity["codebase_version"], identity["fps"], identity["data_path"], identity["video_path"]) != (
                "v2.1", 30, DATA_PATH, VIDEO_PATH):
            raise ValueError(f"Unexpected OpenPI dataset layout in {dataset}")
        if contract is not None and identity != contract:
            raise ValueError(f"Camera or joint contract differs in {dataset}")
        contract = identity

        entries = read_jsonl(dataset / "meta/episodes.jsonl")
        stats = read_jsonl(dataset / "meta/episodes_stats.jsonl")
        provenance = manifest["splits"][split]
        source_tasks = read_jsonl(dataset / "meta/tasks.jsonl")
        source_task_ids = {row["task"]: row["task_index"] for row in source_tasks}
        manifested_tasks = set(manifest.get("task_prompts", [manifest["task_prompt"]]))
        if (not entries or len(entries) != info["total_episodes"] or len(episodes) + len(entries) > 1000
                or len(source_tasks) != info["total_tasks"] or len(source_task_ids) != len(source_tasks)
                or set(source_task_ids) != manifested_tasks
                or sorted(source_task_ids.values()) != list(range(len(source_tasks)))):
            raise ValueError(f"Episode count or task contract differs in {dataset}")

        source_frame = 0
        requested = (include_source_episodes or {}).get(label)
        if requested is not None and not requested <= {row["source_episode"] for row in provenance}:
            raise ValueError(f"Requested source episodes are absent from {dataset}")
        for episode_index, (episode, stat, origin) in enumerate(zip(entries, stats, provenance, strict=True)):
            length = episode["length"]
            (task,) = episode["tasks"]
            if (length <= 0 or task not in source_task_ids or origin.get("task_prompt", task) != task
                    or (episode["episode_index"], stat["episode_index"], origin["episode"]) != (episode_index,) * 3
                    or origin["frame_range"] != [source_frame, source_frame + length]):
                raise ValueError(f"Invalid metadata in {dataset}, episode {episode_index}")
            if requested is not None and origin["source_episode"] not in requested:
                source_frame += length
                continue
            destination_index = len(episodes)
            source_path = dataset / DATA_PATH.format(episode_chunk=0, episode_index=episode_index)
            destination = target / DATA_PATH.format(episode_chunk=0, episode_index=destination_index)
            data = parquet.read_table(source_path)
            if (len(data) != length or not np.array_equal(data["episode_index"].to_numpy(), np.full(length, episode_index))
                    or not np.array_equal(data["index"].to_numpy(), np.arange(source_frame, source_frame + length))
                    or not np.all(data["task_index"].to_numpy() == source_task_ids[task])):
                raise ValueError(f"Noncontiguous labels in {source_path}")
            stat = deepcopy(stat["stats"])
            if (destination_index == episode_index and frames_total == source_frame
                    and source_task_ids[task] == task_indices[task]):
                reuse_file(source_path, destination)
            else:
                updated = data
                for name, values in (("episode_index", np.full(length, destination_index, dtype=np.int64)),
                                     ("index", np.arange(frames_total, frames_total + length, dtype=np.int64)),
                                     ("task_index", np.full(length, task_indices[task], dtype=np.int64))):
                    updated = updated.set_column(updated.schema.get_field_index(name), name, pa.array(values))
                    stat[name] = {key: [float(getattr(np, key)(values))] for key in STATS}
                    stat[name]["count"] = [length]
                parquet.write_table(updated.replace_schema_metadata(None), destination, compression="zstd")
                if not parquet.read_table(destination).equals(updated, check_metadata=False):
                    raise ValueError(f"Merged Parquet verification failed at {destination}")
            for camera in CAMERAS:
                media = VIDEO_PATH.format(episode_chunk=0, video_key=camera, episode_index=episode_index)
                output_video = VIDEO_PATH.format(episode_chunk=0, video_key=camera, episode_index=destination_index)
                reuse_file(dataset / media, target / output_video)
            episodes.append({**episode, "episode_index": destination_index})
            statistics.append({"episode_index": destination_index, "stats": stat})
            candidates.append({**origin, "recording": label, "episode": destination_index,
                               "frame_range": [frames_total, frames_total + length]})
            if len(task_indices) > 1:
                candidates[-1]["task_prompt"] = task
            source_frame += length
            frames_total += length
        if source_frame != info["total_frames"]:
            raise ValueError(f"Source frame count differs in {dataset}")

    count = len(episodes)
    write_json(meta / "info.json", {**contract, "total_episodes": count, "total_frames": frames_total,
                                   "total_tasks": len(task_indices), "total_videos": len(CAMERAS) * count,
                                   "total_chunks": 1, "chunks_size": 1000, "splits": {"train": f"0:{count}"}})
    write_jsonl(meta / "tasks.jsonl", [{"task_index": index, "task": task} for task, index in task_indices.items()])
    write_jsonl(meta / "episodes.jsonl", episodes)
    write_jsonl(meta / "episodes_stats.jsonl", statistics)
    print(f"{split}: {count} episodes, {frames_total} frames", flush=True)
    return candidates


def merge(original, additional, output, *, preserve_episode_tasks=False):
    original, additional = original.resolve(strict=True), additional.resolve(strict=True)
    output = output.resolve()
    if (original == additional or output.exists() or any(root in output.parents for root in (original, additional))):
        raise ValueError("Use separate input recordings and a fresh output directory.")
    recordings = [(label, root, read_json(root / "conversion_manifest.json"))
                  for label, root in (("original", original), ("additional", additional))]
    tasks = {task for _, _, manifest in recordings for task in manifest.get("task_prompts", [manifest["task_prompt"]])}
    if not tasks or any(not isinstance(task, str) or not task.strip() for task in tasks):
        raise ValueError("Each recording must have a natural-language task for every episode.")
    if len(tasks) != 1 and not preserve_episode_tasks:
        raise ValueError("The recordings have different task prompts. Select --preserve-episode-tasks to keep them.")
    task_indices = {task: index for index, task in enumerate(sorted(tasks))}
    for _, _, manifest in recordings:
        if manifest["numeric_labels_verified"] is not True or set(manifest["splits"]) != {"train", "val"}:
            raise ValueError("Each input must have verified labels and separate train/val splits.")
        train, val = ({row["source_episode"] for row in manifest["splits"][split]} for split in ("train", "val"))
        if train & val or (train | val) & set(manifest.get("excluded_source_episodes", [])):
            raise ValueError("A held-out or excluded source episode leaked into another split.")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="pi05-merge-") as directory:
        stage = Path(directory) / "lerobot"
        splits = {split: merge_split(stage, split, recordings, task_indices) for split in ("train", "val")}
        output_manifest = {
            "source_recordings": {label: manifest["source"] for label, _, manifest in recordings},
            "excluded_source_episodes": {label: manifest.get("excluded_source_episodes", [])
                                         for label, _, manifest in recordings},
            "task_prompt": next(iter(task_indices)) if len(task_indices) == 1 else None, "numeric_labels_verified": True,
            "split_method": "preserve each recording's verified train and holdout episodes",
            "splits": splits,
        }
        if len(task_indices) > 1:
            output_manifest["task_prompts"] = list(task_indices)
        write_json(stage / "conversion_manifest.json", output_manifest)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("additional", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preserve-episode-tasks", action="store_true",
                        help="Merge multiple task prompts while preserving the task of every episode.")
    args = parser.parse_args()
    merge(args.original, args.additional, args.output, preserve_episode_tasks=args.preserve_episode_tasks)


if __name__ == "__main__":
    main()
