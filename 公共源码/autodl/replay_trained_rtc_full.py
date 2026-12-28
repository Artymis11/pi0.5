"""Replay trained RTC on the full held-out B601-RS dual-camera recording."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace


DEFAULT_FIXTURE = Path("/root/autodl-tmp/pi05/runs/rtc_full_20261126/heldout_ep06_full.npz")
ADVANCE = 24
DELAYS = (8, 16, 22)


def simulate(recording, sample, max_delay):
    import numpy as np

    from replay_openpi_rtc import AXES, HORIZON, MODEL_DIM, OUTPUT_HZ, POLICY_HZ, ReplayQueue, distribution

    if not max(DELAYS) <= max_delay < HORIZON:
        raise ValueError("The trained delay support must cover the replay delays.")
    frames = len(recording.time)
    requests = {
        index: DELAYS[request % len(DELAYS)]
        for request, index in enumerate(range(0, frames, ADVANCE))
        if index + DELAYS[request % len(DELAYS)] < frames
    }
    queue = ReplayQueue()
    replies, merges, model_ms = {}, [], []
    dispatch, policy_targets, valid = [], [], []
    motor = recording.state[0].astype(np.float64)
    lower = np.array([-165.0] * 6 + [-45.0]) / OUTPUT_HZ
    upper = np.array([165.0] * 6 + [30.0]) / OUTPUT_HZ
    phases = OUTPUT_HZ // POLICY_HZ
    for tick in range((frames - 1) * phases + 1):
        frame, phase = divmod(tick, phases)
        now = tick / OUTPUT_HZ
        if phase == 0 and frame in replies:
            index, candidate = replies.pop(frame)
            previous = queue.last_target
            # The queue's direct merge bypasses blending. The sampler has already
            # conditioned on the exact committed actions through JAX forward passes.
            seam = queue.merge(candidate, index, frame, float(recording.time[index]), now, guided=True)
            if seam is None or seam["first_executable_step"] != frame:
                raise RuntimeError(f"Misaligned replay splice at frame {frame}.")
            if previous is not None:
                seam["j1_jump_deg"] = float(abs(queue.pending[frame].action[0] - previous.action[0]))
            if previous is None and merges:
                raise RuntimeError(f"Missing committed replay anchor at frame {frame}.")
            merges.append(seam)
        if phase == 0 and frame in requests:
            delay = requests[frame]
            if frame:
                prefix = np.zeros((HORIZON, MODEL_DIM), dtype=np.float32)
                prefix[:delay] = np.stack([queue.pending[index].raw for index in range(frame, frame + delay)])
            else:
                prefix = None
            started = perf_counter()
            raw, action = sample(recording.observation(frame), frame, prefix, delay)
            model_ms.append((perf_counter() - started) * 1000)
            if prefix is not None:
                np.testing.assert_array_equal(raw[:delay], prefix[:delay])
            replies[frame + delay] = frame, SimpleNamespace(raw=raw[None, ...], actions=action)

        action = queue.dispatch(frame, phase)
        if action is not None:
            target = np.asarray(action * AXES, dtype=np.float64)
            target[6] = np.clip(target[6], 0.0, 270.0)
            motor = motor + np.clip(target - motor, lower, upper)
        else:
            target = motor
        dispatch.append(motor.copy())
        policy_targets.append(target.copy())
        valid.append(action is not None)

    first_valid = valid.index(True)
    return {
        "mode": "trained_rtc",
        "request_source_and_delay_steps": list(requests.items()),
        "conditioned_requests": len(requests) - 1,
        "first_conditioning_warmup_ms": model_ms[1],
        "warmed_sample_to_actions_ms": distribution(model_ms[2:]),
        "dispatch_queue_gap_ticks": valid[first_valid:].count(False),
        "j1_splice_jump_deg": distribution(row["j1_jump_deg"] for row in merges[1:]),
        "arm_splice_max_axis_deg": distribution(row["seam_arm_deg"] for row in merges[1:]),
        "dispatch_time_s": (np.arange(len(dispatch)) / OUTPUT_HZ).tolist(),
        "dispatch_motor_deg": np.round(np.stack(dispatch), 4).tolist(),
        "dispatch_policy_target_deg": np.round(np.stack(policy_targets), 4).tolist(),
        "dispatch_valid": valid,
    }


def evaluate(checkpoint, fixture):
    import b601rs_openpi
    from openpi.policies import policy_config
    from openpi.training import config

    from replay_openpi_rtc import Recording
    from score_rtc_full_replay import detect_cycles, load_recording, score_run
    from verify_trained_openpi import NOISE_SEED, sample_rtc_actions

    recording = Recording.load(fixture)
    if len(recording.time) != 815 or int(recording.step[0]) != 0:
        raise ValueError("Expected the complete 815-frame held-out B601-RS episode.")
    reference_time, reference_action, identity = load_recording(fixture)
    cycles = detect_cycles(reference_time, reference_action[:, 6])
    if not cycles:
        raise ValueError("No reference grasp cycles in the complete episode.")

    b601rs_openpi.register_config()
    cfg = config.get_config(b601rs_openpi.CONFIG_NAME)
    policy = policy_config.create_trained_policy(cfg, checkpoint)
    result = simulate(recording, lambda obs, index, prefix, delay: sample_rtc_actions(
        policy, obs, index, prefix=prefix, delay=delay if prefix is not None else None
    ), cfg.model.rtc_max_delay)
    phase_scores = score_run(result, reference_time, reference_action, cycles)
    policy_scores = score_run({**result, "dispatch_motor_deg": result["dispatch_policy_target_deg"]},
                              reference_time, reference_action, cycles)
    manifest = json.loads((checkpoint / "snapshot.json").read_text(encoding="utf-8"))
    return {
        "optimizer_updates": manifest["optimizer_updates"],
        "checkpoint": str(checkpoint),
        "fixture_sha256": identity,
        "frames": len(recording.time),
        "noise_seed_base": NOISE_SEED,
        "reference_cycles": cycles,
        "replay": result,
        "phase_scores": phase_scores,
        "pre_limit_policy_phase_scores": policy_scores,
    }


def crossing_summary(cycles):
    details = {}
    for phase in ("close", "release"):
        crossings = [cycle[phase]["midpoint_crossing"] for cycle in cycles if cycle[phase] is not None]
        details[phase] = {
            "observed_cycles": len(crossings),
            "missed_crossings": sum(crossing["time_s"] is None for crossing in crossings),
            "delta_s_by_cycle": [crossing["delta_s"] for crossing in crossings],
        }
    return details


def summary(result):
    jump = result["replay"]["j1_splice_jump_deg"]
    return {
        "optimizer_updates": result["optimizer_updates"],
        "j1_splice_jump_p95_deg": jump["p95"],
        "j1_splice_jump_max_deg": jump["max"],
        "dispatch_queue_gap_ticks": result["replay"]["dispatch_queue_gap_ticks"],
        "command_crossings_before_rate_limits": crossing_summary(result["pre_limit_policy_phase_scores"]["cycles"]),
        "simulated_crossings_with_rate_limits": crossing_summary(result["phase_scores"]["cycles"]),
    }


def compare_sequence(comparison, output):
    primary = comparison["selection"]
    if primary["status"] != "offline_candidate_selected":
        return {"status": "skipped", "reason": "heldout_comparison_inconclusive"}
    fixture = Path(os.environ.get("OPENPI_TRAIN_RTC_FULL_FIXTURE", DEFAULT_FIXTURE))
    if not fixture.is_file():
        return {"status": "unavailable", "reason": "full_heldout_fixture_missing", "fixture": str(fixture)}

    candidates = {row["optimizer_updates"]: row for row in comparison["candidates"]}
    top_steps = primary["ranked_optimizer_updates"][:2]
    results = []
    with tempfile.TemporaryDirectory(prefix=".training_rtc_full_", dir=output.parent) as temporary:
        for step in top_steps:
            path = Path(temporary) / f"{step}.json"
            print(f"Replaying 815 held-out dual-camera frames at {step} updates", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), candidates[step]["checkpoint"],
                            str(fixture), str(path)], check=True, timeout=900)
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["optimizer_updates"] != step:
                raise ValueError(f"The complete replay did not load its selected checkpoint at {step} updates.")
            results.append(result)

    head, alternate = results
    for key in ("fixture_sha256", "noise_seed_base", "reference_cycles"):
        if head[key] != alternate[key]:
            raise ValueError(f"Complete replays differ in {key}.")
    event_key = "request_source_and_delay_steps"
    if head["replay"][event_key] != alternate["replay"][event_key]:
        raise ValueError("Complete replays have different virtual request and arrival steps.")
    summaries = [summary(row) for row in results]

    def rank(row):
        commands = row["command_crossings_before_rate_limits"]
        return (row["dispatch_queue_gap_ticks"], commands["close"]["missed_crossings"],
                commands["release"]["missed_crossings"], row["j1_splice_jump_p95_deg"],
                row["j1_splice_jump_max_deg"])

    preferred = min(summaries, key=rank)
    close = preferred["command_crossings_before_rate_limits"]["close"]
    preferred_step = preferred["optimizer_updates"] if close["missed_crossings"] < close["observed_cycles"] else None
    supports = None if preferred_step is None else preferred_step == primary["optimizer_updates"]
    report = {
        "fixture": str(fixture),
        "fixture_sha256": head["fixture_sha256"],
        "priority": ["fewer dispatch gap ticks", "fewer missed close target crossings",
                     "fewer missed release target crossings", "lower J1 splice jump P95", "lower worst J1 splice"],
        "scope": "Frozen observations with pre-limit command targets and separate rate-limited simulation. "
                 "Lift or retention can be compared to the demonstrated command path but requires physical validation.",
        "summary": summaries,
        "runs": results,
    }
    report_path = output.with_name("training_rtc_full_replay.json")
    write_json(report_path, report)
    if supports is None:
        note = "Neither full replay reached any demonstrated closing midpoint. Retain the multi-episode ranking as provisional."
    elif supports:
        note = "Full episode supports the multi-episode finalist."
    else:
        note = "The full episode favors the alternate. Retain both for physical validation."
    return {
        "status": "completed",
        "report": str(report_path),
        "preferred_optimizer_updates": preferred_step,
        "supports_primary_selection": supports,
        "selection_note": note,
        "summary": summaries,
    }


def write_json(path, payload):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, evaluate(args.checkpoint, args.fixture))


if __name__ == "__main__":
    main()
