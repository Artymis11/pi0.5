"""Audit a B601-RS LeRobot v2.1 export and its SenseCraft recording evidence."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import zlib

import av
import numpy as np
import pyarrow.parquet as parquet

from openpi_act_bridge import DIRECTIONS, FPS, JOINTS, JOINT_NAMES, verify_coordinate_contract


FIELDS = ("observation.state", "action")
CAMERAS = ("observation.images.front", "observation.images.gripper")
PHASE = re.compile(r"\[webui-phase\] (enter|exit) phase=(recording|saving) episode=(\d+)")
LOOP_GAP = re.compile(r"loop_gap: n=([1-9]\d*) min=([\d.]+) p50=([\d.]+) p95=([\d.]+) max=([\d.]+)ms")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def recorder_gaps(log):
    attempts = {}
    saved = {}
    current = None
    for line in log.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if phase := PHASE.search(line):
            event, name, ordinal_text = phase.groups()
            ordinal = int(ordinal_text)
            if event == "enter" and name == "recording":
                current = attempts[ordinal] = []
            elif event == "exit" and name == "recording":
                current = None
            elif event == "enter" and name == "saving" and ordinal in attempts:
                saved[ordinal] = attempts[ordinal]
        elif current is not None and (gap := LOOP_GAP.search(line)):
            _, minimum, median, p95, maximum = gap.groups()
            current.append((float(minimum), float(median), float(p95), float(maximum)))

    return {
        ordinal: {"rolling_windows": len(values), "min_ms": min(r[0] for r in values),
                  "median_of_window_p50_ms": float(np.median([r[1] for r in values])),
                  "worst_window_p95_ms": max(r[2] for r in values), "max_ms": max(r[3] for r in values)}
        for ordinal, values in saved.items() if values
    }


def video_evidence(path, timestamp, state):
    pts = []
    fingerprints = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        average_rate = float(stream.average_rate)
        for frame in container.decode(stream):
            pts.append(float(frame.pts * frame.time_base))
            luma = frame.planes[0]
            pixels = np.frombuffer(luma, dtype=np.uint8).reshape(frame.height, luma.line_size)[:, :frame.width]
            fingerprints.append(zlib.crc32(np.ascontiguousarray(pixels)))
    pts = np.asarray(pts)
    if len(pts) != len(timestamp) or not np.allclose(pts, timestamp, atol=1e-5, rtol=0):
        raise ValueError(f"Frame count or PTS mismatch in {path}")
    if abs(average_rate - FPS) > 1e-6:
        raise ValueError(f"Video stream is {average_rate:g} Hz, expected {FPS}: {path}")
    repeated = np.flatnonzero(np.diff(np.asarray(fingerprints, dtype=np.int64)) == 0)
    sequences = np.split(repeated, np.flatnonzero(np.diff(repeated) != 1) + 1)
    inspections = []
    for chain in sequences:
        if len(chain) < 2:
            continue
        start, stop = int(chain[0]), int(chain[-1]) + 1
        # Compare native arm feedback only, since the wrist and exterior cameras do not observe J7 identically.
        motion = np.ptp(state[start:stop + 1, :6], axis=0).max()
        if motion >= 1.0:
            inspections.append({"first_frame": start, "last_frame_inclusive": stop,
                                "max_arm_motion_deg": round(float(motion), 5)})
    return {"frames": len(pts), "fps": average_rate,
            "timestamp_error_us": float(np.max(np.abs(pts - timestamp))) * 1e6,
            "luma_duplicate_pairs_hint": len(repeated),
            "luma_duplicate_ending_frames_hint": (repeated + 1).tolist(),
            "longest_equal_luma_run_frames_hint": max(len(chain) for chain in sequences) + 1,
            "equal_luma_while_arm_moves_review": inspections}


def norm_evidence(split_arrays, norm_path):
    stats = read_json(norm_path)["norm_stats"]
    results = {}
    for field, norm_key in zip(FIELDS, ("state", "actions"), strict=True):
        norm = stats[norm_key]
        mean, std, low, high = [np.asarray(norm[key], dtype=np.float32) for key in ("mean", "std", "q01", "q99")]
        if any(item.shape != (7,) for item in (mean, std, low, high)) or not np.isfinite((mean, std, low, high)).all():
            raise ValueError(f"Invalid seven-axis stats in {norm_path} for {norm_key}")
        if (high <= low).any() or (std <= 0).any():
            raise ValueError(f"Degenerate normalization range in {norm_path} for {norm_key}")
        result = {"min_quantile_span": float((high - low).min()), "per_split": {}}
        for split, values in split_arrays.items():
            samples = np.concatenate(values[field])
            # Same quantile transform used by the pinned OpenPI policy for the seven physical axes.
            normalized = (samples - low) / (high - low + 1e-6) * 2.0 - 1.0
            decoded = (normalized + 1.0) / 2.0 * (high - low + 1e-6) + low
            np.testing.assert_allclose(decoded, samples, atol=5e-5, rtol=1e-6)
            result["per_split"][split] = {
                "max_roundtrip_abs_error": float(np.abs(decoded - samples).max()),
                "max_abs_normalized_by_axis": np.max(np.abs(normalized), axis=0).tolist(),
                "outside_q01_q99_percent_by_axis": (100 * ((samples < low) | (samples > high)).mean(axis=0)).tolist(),
                "sample_mean_minus_norm_mean_by_axis": (samples.mean(axis=0) - mean).tolist(),
            }
        results[norm_key] = result
    return results


def audit(dataset, norm, capture_log, *, gripper_free_space_mae_deg=None):
    manifest_path = dataset / "conversion_manifest.json"
    manifest = read_json(manifest_path)
    phase = manifest.get("phase_verification", {})
    phase_segments = {segment["source_episode"]: segment for segment in phase.get("saved_recording_segments", [])}
    phase_log = Path(phase["source_phase_log"]) if "source_phase_log" in phase else None
    phase_verified = bool(phase_log and phase_log.is_file())
    if phase_verified:
        if sha256(phase_log.read_bytes()).hexdigest() != phase["source_phase_sha256"]:
            raise ValueError("Current SenseCraft stage log differs from the verified conversion source.")
        capture_log = capture_log or phase_log.with_name("lerobot_record.log")
        phase_events = {(row["episode"], row["phase"], row["event"], row["ts_ms"]) for row in read_jsonl(phase_log)}
        for src, segment in phase_segments.items():
            for event, time_key in (("enter", "entered_ms"), ("exit", "exited_ms")):
                if (src + 1, "recording", event, segment[time_key]) not in phase_events:
                    raise ValueError(f"No matching recording/{event} for source episode {src + 1}")
    capture = recorder_gaps(capture_log) if capture_log and capture_log.is_file() else {}
    source_path = Path(manifest["source"]) if isinstance(manifest.get("source"), str) else None
    source_data = None
    if source_path and (source_path / "data").is_dir():
        source_data = parquet.read_table(source_path / "data", columns=list(FIELDS) + ["index"]).sort_by("index")
    summaries = {}
    results = []
    all_arrays = defaultdict(lambda: defaultdict(list))
    directions = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
    for split, entries in manifest["splits"].items():
        root = dataset / "local" / f"pi05_b601rs_{split}"
        info = read_json(root / "meta/info.json")
        if info["fps"] != FPS or info["total_episodes"] != len(entries):
            raise ValueError(f"{split} metadata conflicts with its manifest.")
        coordinate = verify_coordinate_contract(info, norm, directions,
                                                gripper_free_space_mae_deg=gripper_free_space_mae_deg)
        total_frames = 0
        for entry in entries:
            source_index = entry["source_episode"]
            ordinal = source_index + 1
            clip = {"episode_chunk": entry["episode"] // info["chunks_size"], "episode_index": entry["episode"]}
            frame_table = parquet.read_table(root / info["data_path"].format(**clip))
            count = len(frame_table)
            total_frames += count
            indices = np.arange(count)
            np.testing.assert_array_equal(frame_table["frame_index"].to_numpy(), indices)
            np.testing.assert_array_equal(frame_table["index"].to_numpy(), np.arange(*entry["frame_range"]))
            lo, hi = entry["source_frame_range"]
            if hi - lo != count or count < 2:
                raise ValueError(f"Invalid source interval for source episode {ordinal}.")
            timestamp = frame_table["timestamp"].to_numpy().astype(np.float64)
            np.testing.assert_allclose(timestamp, indices / FPS, atol=1e-5, rtol=0)
            raw_values = {}
            moves = {}
            for field in FIELDS:
                values = np.asarray(frame_table[field].to_pylist(), dtype=np.float32)
                if values.shape != (count, 7) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {field} in source episode {ordinal}.")
                if source_data is not None:
                    np.testing.assert_array_equal(values, np.asarray(source_data[field].slice(lo, count).to_pylist()))
                raw_values[field] = values
                all_arrays[split][field].append(values)
                step = np.abs(np.diff(values, axis=0))
                moves[field] = {"p99_by_axis": np.quantile(step, 0.99, axis=0).tolist(),
                                "max_by_axis": step.max(axis=0).tolist(),
                                "max_ending_frame_by_axis": (1 + step.argmax(axis=0)).tolist()}
            segment = phase_segments.get(source_index)
            if phase_verified and (segment is None or segment["saved_frames"] < count):
                raise ValueError(f"No usable formal recording interval for source episode {ordinal}.")
            row = {"source_ordinal": ordinal, "split": split, "split_episode": entry["episode"], "frames": count,
                   "formal_phase": segment, "record_loop": capture.get(ordinal), "abs_per_frame_step": moves,
                   "videos": {camera: video_evidence(root / info["video_path"].format(video_key=camera, **clip),
                                                     timestamp, raw_values[FIELDS[0]]) for camera in CAMERAS}}
            results.append(row)
        if total_frames != info["total_frames"]:
            raise ValueError(f"{split} total frame count does not match its metadata.")
        summaries[split] = {"episodes": len(entries), "frames": total_frames}
    if len({row["source_ordinal"] for row in results}) != len(results):
        raise ValueError("Source episode overlaps in the training and holdout splits.")
    return {"dataset": str(dataset), "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
            "fps": FPS, "axis_order": JOINT_NAMES, "splits": summaries,
            "phase_log_verified": phase_verified, "source_state_action_values_verified": source_data is not None,
            "camera_clock_evidence": "Independent exposure timestamps and sequences require raw sensor logs.",
            "training_norm_sha256": sha256(norm.read_bytes()).hexdigest(), "coordinate_contract": coordinate,
            "quantile_roundtrip": norm_evidence(all_arrays, norm), "episodes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--norm", required=True, type=Path)
    parser.add_argument("--checkpoint-norm", type=Path, action="append", default=[])
    parser.add_argument("--deployment-norm", type=Path)
    parser.add_argument("--capture-log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.dataset, args.norm, args.capture_log)
    norm_assets = [("checkpoint", path) for path in args.checkpoint_norm]
    if args.deployment_norm:
        norm_assets.append(("deployment", args.deployment_norm))
    result["compared_norm_assets"] = []
    for role, path in norm_assets:
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != result["training_norm_sha256"]:
            raise ValueError(f"{role} normalization does not match the training asset: {path}")
        result["compared_norm_assets"].append({"role": role, "path": str(path), "sha256": digest})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["splits"]))


if __name__ == "__main__":
    main()
