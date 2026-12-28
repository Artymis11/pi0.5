"""Prepare button data locally. No device, network or billing operations."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "公共源码"
LEGACY = HERE
sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "autodl")]
COLORS = ("pink", "gray", "yellow", "green")
PROMPTS = {color: f"Press the {color} button and return home." for color in COLORS}
DATASET = "lerobot_buttons_20261213_phase_verified"
GOAL = "Press each of the four colored buttons exactly once and return home."


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def plan(frames):
    from openpi_checkpoint_snapshots import plan_inference_updates
    updates = math.ceil(frames * 6 / 32)
    snapshots=sorted(plan_inference_updates(updates))
    if updates == 8810:
        snapshots=[1000,4000,8810]
    return dict(train_window_starts=frames, batch_size=32, target_epochs=6,
                optimizer_updates=updates, snapshots=snapshots)


def history_indices(frame):
    # Absent history is masked. Indices are local to this episode.
    return [frame - offset if frame >= offset else None for offset in (150, 120, 90, 60, 30, 0)]


def transitions(groups):
    """Synthetic high-level supervision only. Never splice raw action sequences."""
    for order in itertools.permutations(COLORS):
        for index in range(min(map(len, groups.values()))):
            done = []
            for color in order:
                event = groups[color][index]
                updated = done + [color]
                valid = [PROMPTS[c] for c in COLORS if c not in updated] or ["STOP"]
                yield dict(goal=GOAL, previous_memory=done, observation=event,
                           target_memory=updated, valid_next=valid, synthetic_sequence=True)
                done = updated


def review(paths, stage):
    import review_raw
    review_raw.HERE = stage
    sources = {}
    seen = set()
    for color, source in zip(COLORS, paths, strict=True):
        source = source.resolve(strict=True)
        review_raw.ROOT = source.parents[1]
        if source.parent.name != "datasets":
            raise ValueError("Expected a SenseCraft project/datasets/ds_* folder")
        report = review_raw.inspect_batch(color, source.name, 30)
        phase = report["phase_verification"]
        if phase["recording_id"] in seen:
            raise ValueError("Repeated recording")
        seen.add(phase["recording_id"])
        sources[color] = report
    save(stage / "review.json", sources)
    rows = [{"color": color, "recording_id": report["phase_verification"]["recording_id"],
             "episode": row["source_episode"], "peak_reach_frame": None, "quality_ok": False}
            for color, report in sources.items() for row in report["episodes"]]
    save(stage / "events.json", rows)


def build(review_path, stage):
    from convert_sensecraft_v3_openpi import convert, read_source
    from merge_openpi_recordings import merge_split, read_json
    from review_raw import formal_segments
    import compute_norm
    reports = read_json(review_path / "review.json")
    events = read_json(review_path / "events.json")
    verified = {(e["recording_id"], e["episode"]): e for e in events}
    if len(verified) != 120 or len(events) != 120:
        raise ValueError("Expected 120 unique reviewed episodes")
    batches = []
    phases = []
    for color in COLORS:
        report = reports[color]
        source = Path(report["source"])
        recording = read_json(source / "state.json")["recording_id"]
        _, episodes, _ = read_source(source, 30)
        phase = formal_segments(source.parents[1] / "recordings" / recording, episodes)
        if phase != report["phase_verification"] or any(p["recording_id"] == recording for p in phases):
            raise ValueError("Source phase evidence changed or repeated")
        phases.append(phase)
        excluded = [1] if color == "yellow" else []
        for ep in episodes:
            event = verified[recording, ep["episode_index"]]
            if ep["episode_index"] in excluded:
                continue
            frame = event["peak_reach_frame"]
            if (event["color"] != color or event["quality_ok"] is not True
                    or type(frame) is not int or not 0 <= frame < ep["length"]):
                raise ValueError(f"Review trigger, clocks, motion and return for {recording} {ep['episode_index']}")
        rng = random.Random("buttons-20261213-" + color)
        val = sorted(rng.sample([i for i in range(30) if i not in excluded], 6))
        dest = stage / color
        convert(source, dest, PROMPTS[color], expected_episode_count=30, holdout_episodes=val, exclude_episodes=excluded)
        manifest = read_json(dest / "conversion_manifest.json")
        for entries in manifest["splits"].values():
            for row in entries:
                row["source_recording"] = recording
        batches.append((color, dest, manifest))
    dataset = stage / DATASET
    tasks = {task: i for i, task in enumerate(PROMPTS.values())}
    splits = {}
    for split in ("train", "val"):
        rows = merge_split(dataset, split, batches, tasks)
        splits[split] = rows
        groups = {c: [] for c in COLORS}
        with (stage / f"{split}_history.jsonl").open("w", encoding="utf-8") as history:
            for row in rows:
                event = verified[row["source_recording"], row["source_episode"]]
                trigger = event["peak_reach_frame"]
                groups[event["color"]].append(dict(episode=row["episode"], end_frame=trigger,
                                                   frames=history_indices(trigger)))
                start, stop = row["frame_range"]
                for frame in range(stop - start):
                    history.write(json.dumps(dict(episode=row["episode"], frame=frame,
                                                  history=history_indices(frame))) + "\n")
        with (stage / f"{split}_memory.jsonl").open("w", encoding="utf-8") as target:
            for sample in transitions(groups):
                target.write(json.dumps(sample) + "\n")
    save(dataset / "conversion_manifest.json", dict(task_prompt=None, task_prompts=list(tasks),
         numeric_labels_verified=True, formal_recording_only=True, source_recordings=phases, splits=splits,
         excluded={phases[COLORS.index("yellow")]["recording_id"]:[1]}, criterion="trajectory reach and return; switch actuation unverified"))
    train = plan(splits["train"][-1]["frame_range"][1])
    save(stage / "training_plan.json", train)
    compute_norm.DATASET = dataset / "local/pi05_b601rs_train"
    compute_norm.extract(stage / "norm_inputs.npz")
    save(stage / "reviewed_events.json", events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    review_cmd = modes.add_parser("review")
    for color in COLORS:
        review_cmd.add_argument("--" + color, type=Path, required=True)
    modes.add_parser("build")
    modes.add_parser("norm")
    modes.add_parser("check")
    args = parser.parse_args()
    if args.mode == "check":
        import review_raw, compute_norm, merge_openpi_recordings
        groups = {c: [dict(episode=i)] for i, c in enumerate(COLORS)}
        samples = list(transitions(groups))
        assert len(samples) == 96 and sum(x["valid_next"] == ["STOP"] for x in samples) == 24
        assert history_indices(0) == [None] * 5 + [0]
        assert history_indices(150) == [0, 30, 60, 90, 120, 150]
        print([plan(96 * 30 * seconds) for seconds in (6, 8)])
        return
    if args.mode == "norm":
        import button_norm
        button_norm.normalize(HERE / "build/norm_inputs.npz")
        return
    output = HERE / args.mode
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp) / args.mode
        stage.mkdir()
        if args.mode == "review":
            review([getattr(args, color) for color in COLORS], stage)
        else:
            build(HERE / "review", stage)
        stage.rename(output)


if __name__ == "__main__":
    main()
