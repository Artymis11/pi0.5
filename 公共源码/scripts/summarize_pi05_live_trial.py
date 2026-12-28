"""Summarize one recorded π0.5 trial by source step and actual dispatch time."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
from statistics import median, quantiles


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
MULTIPLIERS = (1, 1, -1, -1, -1, 1, 6)
CHUNK_WINDOW_NS = 100_000_000


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def stats(values) -> dict:
    values = [value for value in values if value is not None and math.isfinite(value)]
    if not values:
        return {"count": 0, "p50": None, "p95": None, "max": None}
    p95 = quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]
    return {"count": len(values), "p50": round(median(values), 3),
            "p95": round(p95, 3), "max": round(max(values), 3)}


def by_joint(values):
    return dict(zip(JOINTS, values, strict=True))


def target_delta(before, after):
    return tuple(abs(after[f"{joint}.pos"] - before[f"{joint}.pos"]) for joint in JOINTS)


def summarize(events: list[dict], targets: list[dict], trial: int) -> dict:
    trial_events = [row for row in events if row.get("trial_id") == trial]
    chunks = sorted((row for row in trial_events if row["event"] == "cloud_predicted_chunk" and row.get("actions")),
                    key=lambda row: row["monotonic_ns"])
    episode = next((row["episode_id"] for row in trial_events if row["event"] == "trial_start"), None)
    transport = [row for row in events if episode is not None and row.get("episode_id") == episode]
    replies = [row for row in transport if row["event"] == "openpi_action_reply"]
    reply_keys = {(row["source_timestep"], row["source_timestamp"]): row for row in replies}
    targets = sorted((row for row in targets if row.get("trial_id") == trial
                      and type(row.get("timestep")) is int and row["timestep"] >= 0
                      and all(isinstance((row.get("post_dispatch_target_motor_deg") or {}).get(f"{joint}.pos"),
                                         (int, float)) for joint in JOINTS)),
                     key=lambda row: row["monotonic_ns"])
    times = [row["monotonic_ns"] for row in targets]
    deltas = [target_delta(old["post_dispatch_target_motor_deg"], new["post_dispatch_target_motor_deg"])
              for old, new in zip(targets, targets[1:])]
    timing_keys = sorted({key for row in replies for key in row.get("server_timing", {})})
    transitions = []
    old = {}
    for chunk in chunks:
        source = chunk["source_observation"]
        if source.get("episode_id") != episode:
            raise ValueError("An action block came from another episode.")
        current = {row["timestep"]: tuple(value * scale for value, scale in zip(row["values"], MULTIPLIERS, strict=True))
                   for row in chunk["actions"]}
        index = bisect_left(times, chunk["monotonic_ns"])
        dispatched_through = targets[index - 1]["timestep"] if index else -1
        overlap = sorted(step for step in current.keys() & old.keys() if step > dispatched_through)
        raw_shifts = [tuple(abs(a - b) for a, b in zip(current[step], old[step], strict=True)) for step in overlap]
        reversals = [0] * len(JOINTS)
        for start, end in zip(overlap, overlap[1:]):
            if end != start + 1:
                continue
            for axis, (a, b, c, d) in enumerate(zip(old[start], old[end], current[start], current[end], strict=True)):
                if (b - a) * (d - c) < 0 and min(abs(b - a), abs(d - c)) >= 2:
                    reversals[axis] += 1
        window_end = bisect_left(times, chunk["monotonic_ns"] + CHUNK_WINDOW_NS)
        near_dispatch = deltas[max(0, index - 1):max(0, window_end - 1)]
        reply = reply_keys.get((source["timestep"], source["timestamp"]))
        transitions.append({
            "source_timestep": source["timestep"], "source_timestamp": source["timestamp"],
            "roundtrip_ms": reply["roundtrip_ms"] if reply else None,
            "observation_age_ms": reply["observation_age_ms"] if reply else None,
            "executed_through_before_merge": dispatched_through,
            "future_overlap_steps": len(overlap), "opposite_future_slopes_at_least_2_deg": by_joint(reversals),
            "max_same_step_raw_replan_deg": by_joint(map(max, zip(*raw_shifts))) if raw_shifts else None,
            "max_dispatch_single_tick_delta_first_100ms_deg": (
                by_joint(map(max, zip(*near_dispatch))) if near_dispatch else None),
        })
        old = current
    errors = [row for row in transport if row["event"] == "openpi_transport_error"]
    return {
        "trial_id": trial, "episode_id": episode, "cloud_replies": len(replies), "chunks_merged": len(chunks),
        "chunks_matched_to_replies": sum(row["roundtrip_ms"] is not None for row in transitions),
        "dispatch_samples": len(targets), "socket_roundtrip_ms": stats(row["roundtrip_ms"] for row in replies),
        "reply_wait_after_local_send_ms": stats((row["receive_end_monotonic_ns"] - row["send_end_monotonic_ns"]) / 1e6
                                               for row in replies),
        "local_send_call_ms": stats((row["send_end_monotonic_ns"] - row["send_start_monotonic_ns"]) / 1e6
                                    for row in replies),
        "observation_age_on_reply_ms": stats(row["observation_age_ms"] for row in replies),
        "server_reported_timing": {key: stats(row.get("server_timing", {}).get(key) for row in replies)
                                   for key in timing_keys},
        "dispatch_interval_ms": stats((later - earlier) / 1e6 for earlier, later in zip(times, times[1:])),
        "dispatch_delta_deg": by_joint(map(stats, zip(*deltas))) if deltas else None,
        "chunk_merges": transitions, "transport_errors": errors,
        "timing_scope": "Local socket send return is not a remote upload acknowledgment. Reply wait includes the "
                        "network and server. Dispatch samples are commands, not measured positions.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feedback", type=Path, help="ACT observer directory containing same-trial JSONL files.")
    parser.add_argument("--trial", type=int, default=1)
    args = parser.parse_args()
    events = read_rows(args.feedback / "trial_events.jsonl")
    target_path = args.feedback / "executed_targets.jsonl"
    targets = read_rows(target_path) if target_path.is_file() else []
    print(json.dumps(summarize(events, targets, args.trial), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
