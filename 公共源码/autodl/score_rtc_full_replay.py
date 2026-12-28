"""Compare simulated RTC command traces with a held-out B601-RS demonstration."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from replay_openpi_rtc import AXES, distribution


def load_recording(path):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        time = archive["observation_time_s"].astype(np.float64)
        action = archive["reference_action"].astype(np.float64)
    validate_timeline(time, action)
    return time - time[0], action * AXES, digest


def validate_timeline(time, action):
    if (time.ndim != 1 or len(time) < 2 or action.shape != (len(time), len(AXES))
            or not np.isfinite(time).all() or not np.isfinite(action).all()
            or np.any(np.diff(time) <= 0)):
        raise ValueError("Expected a strictly increasing time vector and seven finite action coordinates.")


def turns(signal, prominence):
    """Keep high and low points separated by an excursion, ignoring small reversals."""
    low = high = 0
    direction = 0
    result = []
    for index in range(1, len(signal)):
        if direction == 0:
            if signal[index] < signal[low]:
                low = index
            if signal[index] > signal[high]:
                high = index
            if signal[high] - signal[low] >= prominence:
                direction = 1 if high > low else -1
                result.append(low if direction == 1 else high)
        elif direction == 1:
            if signal[index] >= signal[high]:
                high = index
            elif signal[high] - signal[index] >= prominence:
                result.append(high)
                low, direction = index, -1
        elif signal[index] <= signal[low]:
            low = index
        elif signal[index] - signal[low] >= prominence:
            result.append(low)
            high, direction = index, 1
    if result:
        result.append(high if direction == 1 else low)
    return result


def crossing(time, signal, valid, direction, level, window):
    """Return a measured crossing or a bound if the crossing cannot be timed."""
    margin = direction * (signal - level)
    first = np.searchsorted(time, window[0], side="left")
    last = np.searchsorted(time, window[1], side="right")
    indices = np.flatnonzero(valid[first:last]) + first
    if not len(indices):
        return {"status": "no_valid_command", "time_s": None}
    first_valid = indices[0]
    if margin[first_valid] >= 0:
        return {"status": "already_beyond_at_window_start", "time_s": None,
                "latest_possible_s": float(time[first_valid])}
    for previous, current in zip(indices[:-1], indices[1:], strict=True):
        if margin[previous] < 0 <= margin[current]:
            if current != previous + 1:
                return {"status": "unknown_within_gap", "time_s": None,
                        "bracket_s": [float(time[previous]), float(time[current])]}
            fraction = -margin[previous] / (margin[current] - margin[previous])
            return {"status": "crossed", "time_s": float(
                time[previous] + fraction * (time[current] - time[previous])
            )}
    return {"status": "no_crossing_observed", "time_s": None}


def detect_cycles(time, j7):
    # The five-point median suppresses command chatter. Prominence is relative
    # to the demonstrated span, rather than a robot-level angular cutoff.
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(j7, 2, mode="edge"), 5), axis=1)
    low, high = np.percentile(smooth, [5, 95])
    prominence = 0.2 * (high - low)
    if prominence <= 0:
        return []
    valid = np.ones(time.shape, dtype=np.bool_)
    points = turns(smooth, prominence)
    cycles = []
    for index, (opened, closed) in enumerate(zip(points[:-1], points[1:], strict=True)):
        excursion = smooth[opened] - smooth[closed]
        if excursion < prominence:
            continue
        close_window = (float(time[opened]), float(time[closed]))
        close_start, close_mid, close_finish = (
            crossing(time, smooth, valid, -1, smooth[opened] - progress * excursion, close_window)["time_s"]
            for progress in (0.2, 0.5, 0.8)
        )
        release = None
        hold_stop = float(time[-1])
        if index + 2 < len(points):
            released = points[index + 2]
            excursion_open = smooth[released] - smooth[closed]
            if excursion_open >= prominence:
                release_window = (float(time[closed]), float(time[released]))
                release_start, release_mid, release_finish = (
                    crossing(time, smooth, valid, 1, smooth[closed] + progress * excursion_open,
                             release_window)["time_s"] for progress in (0.2, 0.5, 0.8)
                )
                release = {
                    "window_s": [release_start, release_finish],
                    "midpoint_motor_deg": float(smooth[closed] + 0.5 * excursion_open),
                    "reference_crossing_s": release_mid,
                    "crossing_search_s": list(release_window),
                }
                hold_stop = release_start
        cycles.append({
            "cycle": len(cycles) + 1,
            "approach_s": [float(time[opened]), close_start],
            "hold_s": [close_finish, hold_stop],
            "close": {
                "window_s": [close_start, close_finish],
                "midpoint_motor_deg": float(smooth[opened] - 0.5 * excursion),
                "reference_crossing_s": close_mid,
                "crossing_search_s": [float(time[opened]), hold_stop],
            },
            "release": release,
        })
    return cycles


def in_window(time, window):
    return (time >= window[0]) & (time <= window[1])


def first_sustained(time, qualifying, window, duration):
    start = None
    for at, inside, allowed in zip(time, qualifying, in_window(time, window), strict=True):
        if not (inside and allowed):
            start = None
        elif start is None:
            start = at
        elif at - start >= duration - 1e-8:
            return float(start)
    return None


def tracking_metrics(time, action, reference, valid, window):
    chosen = in_window(time, window)
    usable = chosen & valid
    error = action[usable] - reference[usable]
    adjacent = usable[:-1] & usable[1:]
    elapsed = np.diff(time)[adjacent]
    speeds = np.max(np.abs(np.diff(action[:, :6], axis=0)[adjacent]), axis=1) / elapsed
    reference_speeds = np.max(np.abs(np.diff(reference[:, :6], axis=0)[adjacent]), axis=1) / elapsed
    return {
        "window_s": window,
        "usable_command_ticks": int(np.count_nonzero(usable)),
        "ticks_in_window": int(np.count_nonzero(chosen)),
        "arm_max_axis_abs_error_deg": distribution(np.max(np.abs(error[:, :6]), axis=1)),
        "simulated_arm_max_axis_speed_deg_s": distribution(speeds),
        "reference_arm_max_axis_speed_deg_s_same_ticks": distribution(reference_speeds),
        "j7_abs_error_motor_deg": distribution(np.abs(error[:, 6])),
        "j7_signed_mean_error_motor_deg": float(np.mean(error[:, 6])) if len(error) else None,
    }


def grasp_pose_proxy(cycle, reference_time, reference_action, time, action, valid):
    close_start, close_stop = cycle["close"]["window_s"]
    end_window = [close_stop - (close_stop - close_start) / 4, close_stop]
    anchor_ticks = in_window(reference_time, end_window)
    anchor_ref = reference_action[anchor_ticks, :6]
    if len(anchor_ref) < 3:
        return None
    center = np.median(anchor_ref, axis=0)
    reference_dist = np.max(np.abs(reference_action[:, :6] - center), axis=1)
    corridor = float(np.max(np.abs(anchor_ref - center)))
    search = [cycle["approach_s"][0], cycle["hold_s"][1]]
    anchor_time = reference_time[anchor_ticks]
    duration = float(anchor_time[-1] - anchor_time[0])
    command_dist = np.max(np.abs(action[:, :6] - center), axis=1)
    near_center = valid & (command_dist <= corridor + 1e-8)
    reference_entry = first_sustained(reference_time, reference_dist <= corridor + 1e-8, search, duration)
    command_entry = first_sustained(time, near_center, search, duration)
    usable = valid & in_window(time, search)
    return {
        "reference_anchor_window_s": end_window,
        "search_window_s": search,
        "data_derived_max_axis_corridor_deg": corridor,
        "sustained_time_s": duration,
        "reference_entry_s": reference_entry,
        "simulated_entry_s": command_entry,
        "entry_delta_s": None if reference_entry is None or command_entry is None
        else command_entry - reference_entry,
        "closest_max_axis_error_deg": float(np.min(command_dist[usable])) if np.any(usable) else None,
    }


def score_run(row, reference_time, reference_action, cycles):
    time = np.asarray(row["dispatch_time_s"], dtype=np.float64)
    action = np.asarray(row["dispatch_motor_deg"], dtype=np.float64)
    valid = np.asarray(row["dispatch_valid"])
    validate_timeline(time, action)
    if valid.shape != time.shape or not np.isin(valid, [0, 1]).all():
        raise ValueError("Each dispatch tick must have a validity flag.")
    valid = valid.astype(np.bool_)
    valid &= in_window(time, [0.0, float(reference_time[-1])])
    reference = np.stack([np.interp(time, reference_time, axis) for axis in reference_action.T], axis=1)
    details = []
    for cycle in cycles:
        close, hold, release = cycle["close"], cycle["hold_s"], cycle["release"]
        row_out = {
            "cycle": cycle["cycle"],
            "approach": tracking_metrics(time, action, reference, valid, cycle["approach_s"]),
            "hold": tracking_metrics(time, action, reference, valid, hold),
            "grasp_pose_proxy": grasp_pose_proxy(cycle, reference_time, reference_action, time, action, valid),
        }
        on_hold = valid & in_window(time, hold)
        row_out["hold"]["extra_opening_vs_demonstration_motor_deg"] = distribution(
            np.maximum(action[on_hold, 6] - reference[on_hold, 6], 0.0)
        )
        adjacent = on_hold[1:] & on_hold[:-1]
        row_out["hold"]["total_reopening_travel_motor_deg"] = (
            float(np.sum(np.maximum(np.diff(action[:, 6])[adjacent], 0.0))) if np.any(adjacent) else None
        )
        for phase, event, direction in (("close", close, -1), ("release", release, 1)):
            if event is None:
                row_out[phase] = None
                continue
            row_out[phase] = tracking_metrics(time, action, reference, valid, event["window_s"])
            timed = crossing(time, action[:, 6], valid, direction, event["midpoint_motor_deg"],
                             event["crossing_search_s"])
            timed["reference_crossing_s"] = event["reference_crossing_s"]
            timed["delta_s"] = None if timed["time_s"] is None else timed["time_s"] - event["reference_crossing_s"]
            row_out[phase]["midpoint_crossing"] = timed
        details.append(row_out)
    return {
        "mode": row["mode"],
        "dispatch_command_coverage": int(np.count_nonzero(valid)),
        "dispatch_ticks": len(time),
        "whole_trace": tracking_metrics(time, action, reference, valid, [0.0, float(reference_time[-1])]),
        "cycles": details,
    }


def score(fixture, result, cycle_labels=None):
    time, reference_action, identity = load_recording(fixture)
    raw = json.loads(result.read_text(encoding="utf-8-sig"))
    cases = [raw] if isinstance(raw, dict) else raw
    if not cases or any(case.get("fixture_sha256") != identity for case in cases):
        raise ValueError("The results must identify the same held-out fixture by SHA-256.")
    cycles = detect_cycles(time, reference_action[:, 6])
    if cycle_labels is not None:
        if len(cycle_labels) != len(cycles):
            raise ValueError("Provide one reviewed label for each detected reference cycle.")
        for cycle, label in zip(cycles, cycle_labels, strict=True):
            cycle["reviewed_label"] = label
    return {
        "fixture_sha256": identity,
        "reference_rows": len(time),
        "duration_s": float(time[-1]),
        "scope": "Frozen observation replay and simulated motor commands. The reference is recorded "
                 "demonstration targets. These metrics do not measure real motion, contact, or task success.",
        "phase_method": "Inferred from demonstration J7 positions, using a five-frame median, excursions "
                        "of 20% of the robust span, and each excursion's 20%/80% edges and 50% midpoint. "
                        "Results use fixture-relative timestamps and motor degrees.",
        "reference_cycles": cycles,
        "checkpoints": [{
            "checkpoint_step": case["checkpoint_step"],
            "checkpoint_sha256": case.get("checkpoint_sha256"),
            "guidance": case.get("guidance"),
            "blend_steps": case.get("blend_steps"),
            "runs": [score_run(row, time, reference_action, cycles) for row in case["runs"]],
        } for case in cases],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cycle-labels", nargs="+", help="Reviewed labels in reference cycle order.")
    args = parser.parse_args()
    report = json.dumps(score(args.fixture, args.result, args.cycle_labels),
                        ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
