"""Measure the ordinary OpenPI client with archived observations and no robot."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import pickle
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
from websockets.exceptions import WebSocketException

from openpi_act_bridge import (
    ACTION_SHAPE,
    JOINT_NAMES,
    RGB_SHAPE,
    RTC_NORMALIZED_SHAPE,
    OpenPIEpisode,
)


WARMUP_REQUESTS = 3
MINIMUM_INTERVAL_S = 0.350
TARGET_MS = 500.0
COMMITTED_STEPS = 18
STEP_INCREMENT = 15
PROTO = SimpleNamespace(Empty=SimpleNamespace, Actions=SimpleNamespace)
REQUEST_ERRORS = (OSError, RuntimeError, ValueError, WebSocketException)


@dataclass(frozen=True)
class ReplayObservation:
    step: int
    captured: float
    values: dict

    def get_timestep(self):
        return self.step

    def get_timestamp(self):
        return self.captured

    def get_observation(self):
        return self.values


class ReplayTimeline:
    """Feed a fixed archived prefix, without simulating actuator scheduling."""

    def __init__(self, *, use_previous=False):
        self.use_previous = use_previous
        self.reset()

    def prefix_for_observation(self, step, _captured):
        if self.prefix is not None:
            return self.prefix, COMMITTED_STEPS
        if self.previous is not None:
            previous_step, normalized = self.previous
            advance = step - previous_step
            if 0 < advance and advance + COMMITTED_STEPS <= len(normalized):
                return normalized[advance:advance + COMMITTED_STEPS], COMMITTED_STEPS
        return None

    def register_reply(self, step, captured, normalized, _conditioned, *, frozen_prefix_count=0):
        self.delivered = step, captured
        if self.use_previous:
            self.previous = step, normalized

    def wait_for_admission(self, step, captured, _timeout_s):
        # This transport-only replay consumes each reply synchronously.
        return "admitted" if self.delivered == (step, captured) else "timeout"

    def reset(self):
        self.prefix = None
        self.previous = None
        self.delivered = None


def _arrays(path, keys):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            values = {key: archive[key] for key in keys}
    return values, digest


def _read_fixture(path, prompt):
    source, digest = _arrays(path, ("front", "wrist", "state", "prompt", "frame_sequence", "rgb224_sha256"))
    frames = source["frame_sequence"]
    count = frames.size
    state = source["state"]
    if (frames.shape != (count,) or frames.dtype.kind not in "iu" or count < WARMUP_REQUESTS
            or not np.all(np.diff(frames.astype(np.int64)) > 0)
            or state.shape != (count, len(JOINT_NAMES)) or state.dtype != np.float32
            or not np.isfinite(state).all() or source["prompt"].shape != (count,)
            or not np.all(source["prompt"] == prompt)
            or source["rgb224_sha256"].shape != (count, 2)):
        raise ValueError("Expected aligned archived B601-RS state, frame identities and the locked prompt.")
    for axis, field in enumerate(("front", "wrist")):
        images = source[field]
        if images.dtype != np.uint8 or images.shape != (count, *RGB_SHAPE):
            raise ValueError("Expected archived pairs of RGB224 uint8 camera frames.")
        if any(sha256(frame.tobytes()).hexdigest() != expected for frame, expected in
               zip(images, source["rgb224_sha256"][:, axis], strict=True)):
            raise ValueError("An archived camera frame differs from its RGB224 SHA-256.")
    return source, digest


def _read_prefixes(path, digest, count, transport):
    source, prefix_sha = _arrays(path, ("fixture_sha256", "checkpoint_step", "checkpoint_sha256",
                                       "openpi_revision", "seeds", "normalized"))
    expected = transport.expected_metadata
    if (str(source["fixture_sha256"].item()) != digest
            or source["checkpoint_step"].item() != expected["checkpoint_step"]
            or str(source["checkpoint_sha256"].item()) != expected["checkpoint_sha256"]
            or str(source["openpi_revision"].item()) != expected["openpi_revision"]):
        raise ValueError("RTC prefix archive does not match the fixture and pinned OpenPI checkpoint.")
    seeds = source["seeds"]
    normalized = source["normalized"]
    if (seeds.ndim != 1 or not seeds.size or seeds.dtype.kind not in "iu"
            or normalized.shape != (len(seeds), count, *RTC_NORMALIZED_SHAPE)
            or normalized.dtype != np.float32 or not np.isfinite(normalized).all()):
        raise ValueError("Expected one finite float32 model-space RTC prefix per archived observation.")
    return normalized[0], prefix_sha, int(seeds[0])


def _launch_episode(transport, timeline, events):
    episode = OpenPIEpisode(
        transport, uuid4().hex, PROTO, lambda row, captured, step: (step, captured, row),
        events.append, rtc_timeline=timeline,
    )
    start = time.perf_counter()
    try:
        episode.Ready(None)
        episode.SendPolicyInstructions(None)
    except BaseException:
        episode.close()
        raise
    return episode, (time.perf_counter() - start) * 1000


def _validate_delivery(reply, step, captured):
    if not getattr(reply, "data", None):
        raise TimeoutError("No valid action chunk reached the receiver.")
    # GetActions constructs these bytes locally after validating the network reply.
    actions = pickle.loads(reply.data)
    if (len(actions) != ACTION_SHAPE[0]
            or actions[0][:2] != (step, captured)
            or actions[-1][0] != step + ACTION_SHAPE[0] - 1):
        raise ValueError("The reply was not associated with the replay observation.")


def _distribution(values):
    if not values:
        return dict(count=0, mean=None, p50=None, p95=None, max=None)
    return dict(count=len(values), mean=round(float(np.mean(values)), 3),
                p50=round(float(np.percentile(values, 50)), 3),
                p95=round(float(np.percentile(values, 95)), 3),
                max=round(float(np.max(values)), 3))


def _summary(rows):
    valid = [row for row in rows if row["status"] == "ok"]
    slow = sum(row["observation_to_valid_reply_ms"] >= TARGET_MS for row in valid)
    result = {
        "attempts": len(rows),
        "valid_replies": len(valid),
        "guided_replies": sum(row.get("rtc_guided", False) for row in valid),
        "at_or_above_500_ms": slow,
        "under_500_ms": len(valid) - slow,
        "hard_timeouts": sum(row["status"] == "hard_timeout" for row in rows),
        "connect_failures": sum(row["status"] == "connect_failure" for row in rows),
        "other_errors": sum(row["status"] == "transport_failure" for row in rows),
        "metrics_ms": {
            field: _distribution([row[field] for row in valid if row.get(field) is not None])
            for field in ("observation_to_valid_reply_ms", "pre_send_observation_age_ms", "roundtrip_ms",
                          "wire_send_ms", "wire_reply_wait_ms", "server_infer_ms", "rtt_minus_infer_ms")
        },
    }
    if any("requested_conditioning" in row for row in rows):
        result["conditioned_replies"] = sum(row.get("rtc_conditioned", False) for row in valid)
    return result


def measure_latency(transport, *, fixture, prefixes=None, report_path, repeats=3):
    """Run serial archived requests through the pinned production loopback port."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Latency repeats must be a positive integer.")
    report_path = Path(report_path).resolve()
    if report_path.exists():
        raise FileExistsError(report_path)
    fixture = Path(fixture).resolve(strict=True)
    data, fixture_sha = _read_fixture(fixture, transport.prompt)
    count = len(data["frame_sequence"])
    model_prefixes = prefix_evidence = None
    if prefixes is not None:
        if transport.rtc_implementation is None:
            raise ValueError("A fixed RTC prefix requires an RTC-enabled transport.")
        path = Path(prefixes).resolve(strict=True)
        model_prefixes, prefix_sha, seed = _read_prefixes(path, fixture_sha, count, transport)
        prefix_evidence = {"path": str(path), "sha256": prefix_sha, "noise_seed": seed,
                           "committed_steps": COMMITTED_STEPS}

    started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    use_previous = transport.trained_rtc and model_prefixes is None
    timeline = ReplayTimeline(use_previous=use_previous) if transport.rtc_implementation is not None else None
    episode = None
    events, handshakes, warmups, attempts = [], [], [], []
    metadata = None
    next_capture = time.perf_counter()
    try:
        for index in range(WARMUP_REQUESTS + count * repeats):
            warmup = index < WARMUP_REQUESTS
            frame_index = index if warmup else (index - WARMUP_REQUESTS) % count
            frame_sequence = int(data["frame_sequence"][frame_index])
            step = index * STEP_INCREMENT
            use_prefix = model_prefixes is not None and index != 0
            row = {"source_timestep": step, "archive_frame_sequence": frame_sequence,
                   "requested_guidance": use_prefix and not transport.trained_rtc}
            (warmups if warmup else attempts).append(row)
            events.clear()
            if episode is None:
                try:
                    episode, handshake = _launch_episode(transport, timeline, events)
                    current_metadata = events[-1]["metadata"]
                    if metadata is not None and metadata != current_metadata:
                        raise ValueError("The verified endpoint metadata changed during the latency check.")
                    metadata = current_metadata
                    handshakes.append(round(handshake, 3))
                except (OSError, RuntimeError, WebSocketException) as error:
                    row.update(status="connect_failure", error_type=type(error).__name__)
                    if episode is not None:
                        episode.close()
                        episode = None
                    continue
                events.clear()

            if timeline is not None:
                timeline.prefix = model_prefixes[frame_index] if use_prefix else None
            values = dict(zip(JOINT_NAMES, data["state"][frame_index], strict=True))
            values.update(task=transport.prompt, front=data["front"][frame_index],
                          gripper=data["wrist"][frame_index])
            time.sleep(max(0.0, next_capture - time.perf_counter()))
            start = time.perf_counter()
            captured = time.time()
            if transport.trained_rtc:
                row["requested_conditioning"] = timeline.prefix_for_observation(step, captured) is not None
            next_capture = start + MINIMUM_INTERVAL_S
            observation = ReplayObservation(step, captured, values)
            try:
                episode.SendObservations((SimpleNamespace(data=pickle.dumps(observation)),))
                _validate_delivery(episode.GetActions(None), step, captured)
                total_ms = (time.perf_counter() - start) * 1000
                reply = next(event for event in events if event["event"] == "openpi_action_reply")
            except REQUEST_ERRORS as error:
                elapsed_ms = (time.perf_counter() - start) * 1000
                failure_events = [event for event in events if event["event"] != "openpi_action_reply"]
                expired = isinstance(error, TimeoutError) or elapsed_ms >= transport.max_observation_age_s * 1000
                row.update(status="hard_timeout" if expired else "transport_failure",
                           error_type=type(error).__name__, elapsed_ms=elapsed_ms, transport_events=failure_events)
                episode.close()
                episode = None
                continue

            row.update({key: value for key, value in reply.items() if key != "event"})
            infer_ms = reply.get("server_timing", {}).get("infer_ms")
            if type(infer_ms) not in (int, float) or not math.isfinite(infer_ms) or infer_ms < 0:
                infer_ms = None
            row.update(status="ok", observation_to_valid_reply_ms=total_ms, server_infer_ms=infer_ms,
                       rtt_minus_infer_ms=None if infer_ms is None else reply["roundtrip_ms"] - infer_ms)
    finally:
        if episode is not None:
            episode.close()

    report = {
        "schema_version": 1,
        "started_at_utc": started_at,
        "scope": "Archived paired RGB224 pixels and joint state in memory through the production OpenPI client "
                 "and loopback endpoint, one request in flight. Capture timestamps are assigned at replay. "
                 "No camera acquisition, live action queue, CAN, or mechanical motion.",
        "hardware_commands_sent": 0,
        "local_endpoint": transport.address,
        "expected_endpoint_metadata": transport.expected_metadata,
        "verified_endpoint_metadata": metadata,
        "fixture": {"path": str(fixture), "sha256": fixture_sha, "observation_count": count},
        "static_prefixes": prefix_evidence,
        "sampling": (
            "previous reply prefix aligned to the replay step; each session starts unconditioned" if use_previous
            else "fixed archived prefixes; first warm-up is stock" if prefix_evidence else "stock"
        ),
        "repeats": repeats,
        "warmup_requests_excluded": WARMUP_REQUESTS,
        "minimum_capture_interval_ms": MINIMUM_INTERVAL_S * 1000,
        "target_ms": TARGET_MS,
        "observation_deadline_ms": transport.max_observation_age_s * 1000,
        "handshake_ms": handshakes,
        "summary": _summary(attempts),
        "warmup_attempts": warmups,
        "attempts": attempts,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    return report

