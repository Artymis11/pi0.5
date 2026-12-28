"""Convert the B601-RS SenseCraft recording into OpenPI's v2.1 dataset layout."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import zip_longest
import json
from pathlib import Path
import random
import tempfile

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet


CAMERAS = ("observation.images.front", "observation.images.gripper")
VALUES = ("observation.state", "action")
PROMPT = "Place the red cube, blue tissue packet, and small white plush item from the table into the white bin."
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
STATS = ("min", "max", "mean", "std")
SEED = 42


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def fields_for_episode(data, episode):
    count = episode["length"]
    start = episode["dataset_from_index"]
    if episode["dataset_to_index"] != start + count:
        raise ValueError(f"Invalid frame range for episode {episode['episode_index']}")
    return data.slice(start, count)


def read_source(source, expected_episode_count):
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    episodes = parquet.read_table(source / "meta/episodes").to_pylist()
    episodes.sort(key=lambda row: row["episode_index"])
    data = parquet.read_table(source / "data").sort_by("index")
    if info["codebase_version"] != "v3.0" or info["fps"] != 30:
        raise ValueError("Expected a SenseCraft v3.0 recording at 30 FPS")
    if ([row["episode_index"] for row in episodes] != list(range(expected_episode_count))
            or info["total_episodes"] != expected_episode_count):
        raise ValueError(f"Expected {expected_episode_count} contiguous source episodes")
    if info["total_frames"] != len(data) or info["total_tasks"] != 1:
        raise ValueError("Source frame or task count disagrees with the manifest")
    for column in VALUES:
        values = np.asarray(data[column].to_pylist(), dtype=np.float32)
        if values.shape != (len(data), 7) or not np.isfinite(values).all():
            raise ValueError(f"Invalid seven-axis values in {column}")
    next_start = 0
    for episode in episodes:
        episode_index = episode["episode_index"]
        frames = fields_for_episode(data, episode)
        count = episode["length"]
        for column, expected in (
            ("frame_index", np.arange(count)),
            ("episode_index", np.full(count, episode_index)),
            ("index", np.arange(next_start, next_start + count)),
            ("task_index", np.zeros(count, dtype=np.int64)),
        ):
            if not np.array_equal(frames[column].to_numpy(), expected):
                raise ValueError(f"Unexpected {column} in episode {episode_index}")
        if not np.allclose(frames["timestamp"].to_numpy(), np.arange(count) / info["fps"], atol=1e-5, rtol=0):
            raise ValueError(f"Unexpected timestamps in episode {episode_index}")
        for camera in CAMERAS:
            prefix = f"videos/{camera}/"
            media = [episode[prefix + name] for name in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
            if media[:2] != [0, 0] or (
                not np.allclose(np.array(media[2:]) * info["fps"], [next_start, next_start + count], atol=1e-6, rtol=0)
            ):
                raise ValueError(f"Unexpected {camera} clip range in episode {episode_index}")
        next_start += count
    if next_start != len(data):
        raise ValueError("Episode manifest does not fully cover the source data")
    return info, episodes, data


def episode_stats(data, source_episode):
    results = {}
    for column in data.column_names:
        values = np.asarray(data[column].to_pylist(), dtype=np.float64)
        results[column] = {name: np.atleast_1d(getattr(np, name)(values, axis=0)).tolist() for name in STATS}
        results[column]["count"] = [len(data)]
    for camera in CAMERAS:
        # The source video statistics are over equal-sized per-frame pixel samples, so
        # frame counts give the same inter-episode weights as the original pixel counts.
        results[camera] = {name: source_episode[f"stats/{camera}/{name}"] for name in STATS}
        for name in STATS:
            if np.shape(results[camera][name]) != (3, 1, 1) or not np.isfinite(results[camera][name]).all():
                raise ValueError(f"Invalid source {camera} {name} statistics")
        results[camera]["count"] = [len(data)]
    return results


def write_split(root, info, episodes, data, episode_prompts, task_indices):
    metadata = root / "meta"
    metadata.mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    for camera in CAMERAS:
        (root / f"videos/chunk-000/{camera}").mkdir(parents=True)
    ep_records = []
    stats_records = []
    manifest = []
    next_index = 0
    for episode_index, episode in enumerate(episodes):
        count = episode["length"]
        frames = fields_for_episode(data, episode)
        prompt = episode_prompts[episode["episode_index"]]
        derived = frames
        for name, values in (
            ("episode_index", np.full(count, episode_index, dtype=np.int64)),
            ("index", np.arange(next_index, next_index + count, dtype=np.int64)),
            ("task_index", np.full(count, task_indices[prompt], dtype=np.int64)),
        ):
            idx = derived.schema.get_field_index(name)
            derived = derived.set_column(idx, name, pa.array(values))
        path = root / DATA_PATH.format(episode_chunk=0, episode_index=episode_index)
        # datasets 3.6.0 infers fixed-width Sequences from the Arrow types. The
        # SenseCraft HF v4 metadata calls them Lists, which the older reader rejects.
        parquet.write_table(derived.replace_schema_metadata(None), path, compression="zstd")
        verified = parquet.read_table(path)
        for column in frames.column_names:
            expected = derived[column] if column in ("episode_index", "index", "task_index") else frames[column]
            if not verified[column].equals(expected):
                raise ValueError(f"Unexpected {column} after writing {path}")
        ep_records.append({"episode_index": episode_index, "length": count, "tasks": [prompt]})
        stats_records.append({"episode_index": episode_index, "stats": episode_stats(derived, episode)})
        manifest.append(
            {
                "episode": episode_index,
                "source_episode": episode["episode_index"],
                "source_frame_range": [episode["dataset_from_index"], episode["dataset_to_index"]],
                "frame_range": [next_index, next_index + count],
            }
        )
        if len(task_indices) > 1:
            manifest[-1]["task_prompt"] = prompt
        next_index += count
    write_json(
        metadata / "info.json",
        {
            "codebase_version": "v2.1",
            "robot_type": info["robot_type"],
            "total_episodes": len(episodes),
            "total_frames": next_index,
            "total_tasks": len(task_indices),
            "total_videos": len(CAMERAS) * len(episodes),
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": info["fps"],
            "splits": {"train": f"0:{len(episodes)}"},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": info["features"],
        },
    )
    write_jsonl(metadata / "tasks.jsonl", [{"task_index": index, "task": task} for task, index in task_indices.items()])
    write_jsonl(metadata / "episodes.jsonl", ep_records)
    write_jsonl(metadata / "episodes_stats.jsonl", stats_records)
    return manifest


def packet_stream(container, stream):
    for packet in container.demux(stream):
        if packet.pts is not None:
            yield packet


def split_video(path, episodes, output_paths, fps):
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        packets = packet_stream(source, stream)
        for episode, destination in zip(episodes, output_paths, strict=True):
            start = episode["dataset_from_index"]
            with ExitStack() as outputs:
                if destination is not None:
                    out = outputs.enter_context(av.open(str(destination), mode="w", options={"movflags": "+faststart"}))
                    target = out.add_stream_from_template(stream)
                for offset in range(episode["length"]):
                    packet = next(packets)
                    if packet.pts * packet.time_base * fps != start + offset:
                        raise ValueError(f"Non-consecutive source PTS at {start + offset} in {path}")
                    if offset == 0 and not packet.is_keyframe:
                        raise ValueError(f"Episode does not begin at a source keyframe: {start} in {path}")
                    origin = start / (packet.time_base * fps)
                    if origin.denominator != 1:
                        raise ValueError(f"Off-grid episode start in {path} at {start}")
                    if destination is None:
                        continue
                    packet.pts -= int(origin)
                    packet.dts -= int(origin)
                    packet.stream = target
                    out.mux(packet)
        if next(packets, None) is not None:
            raise ValueError(f"Unassigned source packets in {path}")


def check_video(path, episodes, destinations, fps):
    count = 0
    with av.open(str(path)) as source:
        original = source.decode(video=0)
        for episode, destination in zip(episodes, destinations, strict=True):
            start = episode["dataset_from_index"]
            if destination is None:
                for offset in range(episode["length"]):
                    frame = next(original)
                    if frame.pts * frame.time_base * fps != start + offset:
                        raise ValueError(f"Source frame timestamp differs in {path} at {start + offset}")
                continue
            with av.open(str(destination)) as converted:
                expected = range(episode["length"])
                for offset, result in zip_longest(expected, converted.decode(video=0)):
                    if offset is None or result is None:
                        raise ValueError(f"Unexpected number of decoded frames in {destination}")
                    frame = next(original)
                    if frame.pts * frame.time_base * fps != start + offset or result.pts * result.time_base * fps != offset:
                        raise ValueError(f"Source or remuxed frame timestamp differs in {destination} at {offset}")
                    if not np.array_equal(frame.to_ndarray(format="rgb24"), result.to_ndarray(format="rgb24")):
                        raise ValueError(f"Decoded pixels differ in {destination} at {offset}")
                    count += 1
        if next(original, None) is not None:
            raise ValueError(f"Unassigned source frames in {path}")
    return count


def convert(source, output, prompt, *, exclude_episodes=(), expected_episode_count=50, holdout_episodes=(),
            episode_prompts=None):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output == source or source in output.parents or output.exists():
        raise ValueError(f"Destination must be fresh and separate from source: {output}")
    info, episodes, data = read_source(source, expected_episode_count)
    excluded = set(exclude_episodes)
    available = {episode["episode_index"] for episode in episodes}
    if excluded - available:
        raise ValueError(f"Unknown source episode indices: {sorted(excluded - available)}")
    retained = [episode for episode in episodes if episode["episode_index"] not in excluded]
    if len(retained) < 2:
        raise ValueError("Keep at least two source episodes for training and validation")
    eligible = {episode["episode_index"] for episode in retained}
    if episode_prompts is None:
        episode_prompts = dict.fromkeys(eligible, prompt)
    if set(episode_prompts) != eligible or any(not isinstance(task, str) or not task.strip()
                                                for task in episode_prompts.values()):
        raise ValueError("Supply one nonempty task prompt for every retained source episode.")
    task_indices = {task: index for index, task in enumerate(sorted(set(episode_prompts.values())))}
    if holdout_episodes:
        holdout = set(holdout_episodes)
        if not holdout < eligible:
            raise ValueError("Explicit holdout must be a proper subset of retained source episodes")
        split_method = "explicit held-out source episodes"
    else:
        rng = random.Random(SEED)
        holdout = {rng.choice(retained[start : start + 10])["episode_index"] for start in range(0, len(retained), 10)}
        split_method = "one seeded holdout per ten consecutive episodes"
    groups = defaultdict(list)
    for episode in retained:
        groups["val" if episode["episode_index"] in holdout else "train"].append(episode)
    if excluded:
        print(f"Retaining {len(retained)} source episodes. Excluded source indices: {sorted(excluded)}", flush=True)
    print(f"Verified source data. Holdout episodes: {sorted(holdout)}", flush=True)

    with tempfile.TemporaryDirectory(dir=output.parent, prefix="pi05-convert-") as temporary:
        stage = Path(temporary) / "lerobot"
        manifests = {}
        by_source = {}
        for split in ("train", "val"):
            group = groups[split]
            root = stage / "local" / f"pi05_b601rs_{split}"
            manifests[split] = write_split(root, info, group, data, episode_prompts, task_indices)
            for new_index, episode in enumerate(group):
                by_source[episode["episode_index"]] = (root, new_index)
        paths_by_camera = {}
        for camera in CAMERAS:
            path = source / info["video_path"].format(video_key=camera, chunk_index=0, file_index=0)
            destinations = []
            for index in range(len(episodes)):
                if index in excluded:
                    destinations.append(None)
                    continue
                root, new_index = by_source[index]
                destinations.append(root / VIDEO_PATH.format(episode_chunk=0, video_key=camera, episode_index=new_index))
            split_video(path, episodes, destinations, info["fps"])
            paths_by_camera[camera] = (path, destinations)
            print(f"Remuxed {camera} without re-encoding", flush=True)

        checked = {}
        for camera, (path, destinations) in paths_by_camera.items():
            checked[camera] = check_video(path, episodes, destinations, info["fps"])
            print(f"Verified {checked[camera]} decoded RGB frames in {camera}", flush=True)
        manifest = {
            "source": str(source),
            "source_format": info["codebase_version"],
            "derived_format": "v2.1",
            "fps": info["fps"],
            "source_task": episodes[0]["tasks"],
            "task_prompt": next(iter(task_indices)) if len(task_indices) == 1 else None,
            "split_seed": None if holdout_episodes else SEED,
            "split_method": split_method,
            "media_method": "copy original H.264 packets at source episode keyframes",
            "decoded_rgb_frames_verified": checked,
            "numeric_labels_verified": True,
            "parquet_schema": "portable Arrow types without Hugging Face v4 metadata",
            "splits": manifests,
        }
        if len(task_indices) > 1:
            manifest["task_prompts"] = list(task_indices)
        if excluded:
            manifest["excluded_source_episodes"] = sorted(excluded)
        write_json(stage / "conversion_manifest.json", manifest)
        stage.rename(output)
    print(f"Verified both OpenPI dataset splits at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--expected-episodes", type=int, default=50)
    parser.add_argument("--holdout-episode", type=int, action="append", default=[],
                        help="Use this zero-based source episode for validation. May be repeated.")
    parser.add_argument("--exclude-episode", type=int, action="append", default=[],
                        help="Exclude a zero-based source episode index. May be repeated.")
    args = parser.parse_args()
    convert(args.source, args.output, args.prompt, exclude_episodes=args.exclude_episode,
            expected_episode_count=args.expected_episodes, holdout_episodes=args.holdout_episode)


if __name__ == "__main__":
    main()
