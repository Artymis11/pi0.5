"""Capture feedback using the already-owned SenseCraft drivers and caches.

These samplers never create, connect, calibrate or close devices. They are
intended for one local observation reader sharing the existing CAN lock.
"""

from __future__ import annotations

from concurrent.futures import wait
import math
from numbers import Real
import time

import numpy as np

from intervention_dagger import CAMERA_SHAPE, CameraFrame, Observation
from intervention_relative import JointSample
from openpi_act_bridge import JOINTS


MECHANICAL_POSITION = 0x7019
# Exact default zero_eps_deg of MotorBridge Smart Servo v0.0.4 (Rust f32).
ARM102_NEAR_ZERO_DEG = float(np.float32(0.2))


class FeedbackUnavailable(RuntimeError):
    """A complete fresh observation could not be verified."""


def _real(value):
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _positive_seconds(value, name):
    if not _real(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return float(value)


def _read_clock(clock):
    now = clock()
    if not _real(now) or now < 0:
        raise FeedbackUnavailable("The local capture clock is invalid.")
    return float(now)


def _leader_angle(value, bounds):
    if not _real(value):
        raise FeedbackUnavailable("Arm 102 returned a non-finite angle.")
    low, high = bounds
    # Like the stock leader, look for the equivalent angle in its calibrated
    # range. Out-of-range values are rejected instead of silently clamped.
    angle = float(value)
    angle = low + (angle - low) % 360.0 if not low <= angle <= high else angle
    if not low <= angle <= high:
        raise FeedbackUnavailable("Arm 102 angle is outside its calibrated range.")
    return angle


class LeaderFeedback:
    """Read a FashionStar sync cycle without treating cached data as fresh.

    The optional near-zero confirmation requires the pinned v0.0.4 SDK on
    an exclusively owned bus. Setting its in-memory loss threshold to one
    makes a missing packet raise before any cached result is returned. An
    independently verified near-zero raw reading may corroborate an already
    accepted filtered position. It is never used as the command input.
    """

    @classmethod
    def for_arm102(cls, bus, config, *, max_sweep_s, clock=time.monotonic):
        """Use the installed Seeed teleoperator's action conversion on fresh replies."""
        from lerobot_teleoperator_rebot_arm_102 import RebotArm102Leader

        def action_angle(value, bounds):
            if not _real(value):
                raise FeedbackUnavailable("Arm 102 returned a non-finite angle.")
            lower, upper = map(float, bounds)
            unwrapped, _ = RebotArm102Leader._round_to_valid_range(float(value), lower, upper)
            return RebotArm102Leader._clamp(unwrapped, lower, upper)

        return cls(bus, config.joint_ids, config.joint_ranges, max_sweep_s=max_sweep_s, clock=clock,
                   confirm_near_zero=True, action_angle=action_angle)

    def __init__(self, bus, joint_ids, joint_ranges, *, max_sweep_s, clock=time.monotonic,
                 confirm_near_zero=False, action_angle=None):
        if (set(joint_ids) != set(JOINTS) or set(joint_ranges) != set(JOINTS)
                or not callable(getattr(bus, "sync_monitor", None))):
            raise ValueError("Expected the existing Arm 102 bus and reviewed seven-axis configuration.")
        if type(confirm_near_zero) is not bool:
            raise ValueError("Near-zero confirmation must be expressly enabled on the exclusive bus.")
        self._ids = tuple(joint_ids[joint] for joint in JOINTS)
        if any(type(value) is not int for value in self._ids) or set(self._ids) != set(range(7)):
            raise ValueError("Arm 102 servo IDs must contain 0–6 exactly once.")
        try:
            bounds = tuple(tuple(joint_ranges[joint]) for joint in JOINTS)
        except TypeError as error:
            raise ValueError("Arm 102 requires seven calibrated angle ranges.") from error
        if any(len(pair) != 2 or not all(_real(value) for value in pair)
               or not 0 < pair[1] - pair[0] < 360 for pair in bounds):
            raise ValueError("Arm 102 requires finite calibrated ranges narrower than one turn.")
        self._bounds = bounds
        self._bus = bus
        self._clock = clock
        self._max_sweep_s = _positive_seconds(max_sweep_s, "Arm 102 sweep budget")
        self._confirm_near_zero = confirm_near_zero
        self._angle = _leader_angle if action_angle is None else action_angle
        self._vendor_action = action_angle is not None
        self._verified_near_zero = {}
        if confirm_near_zero:
            if not callable(getattr(bus, "set_loss_threshold", None)) or not callable(getattr(bus, "read_angle", None)):
                raise ValueError("Near-zero confirmation requires strict packet reads on the pinned Arm 102 SDK.")
            bus.set_loss_threshold(1)
        self._sequence = 0
        self.failure_reason: str | None = None

    def _check_sweep_time(self, began):
        if not began <= _read_clock(self._clock) <= began + self._max_sweep_s:
            raise FeedbackUnavailable("Arm 102 reply exceeded its capture budget.")

    def _confirm_held_angle(self, servo_id, held, prior, bounds, began):
        self._check_sweep_time(began)
        # v0.0.4 applies the same per-servo filter to read_angle(). With
        # loss_threshold=1 an actual miss raises before its timeout fallback.
        direct = self._bus.read_angle(servo_id, multi_turn=True)
        self._check_sweep_time(began)
        raw, filtered = direct.raw_deg, direct.filtered_deg
        angles = (raw, filtered, held, prior)
        low, high = bounds
        if (type(direct.reliable) is not bool
                or not all(_real(value) and abs(value) <= ARM102_NEAR_ZERO_DEG for value in angles)
                or (not self._vendor_action and not all(low <= value <= high for value in angles))
                or max(angles) - min(angles) > ARM102_NEAR_ZERO_DEG):
            raise FeedbackUnavailable(f"Arm 102 servo {servo_id} did not corroborate its held near-zero angle.")
        return self._angle(prior, bounds)

    def read(self) -> JointSample | None:
        try:
            began = _read_clock(self._clock)
            replies = self._bus.sync_monitor(list(self._ids))
            self._check_sweep_time(began)
            if not isinstance(replies, dict) or set(replies) != set(self._ids):
                raise FeedbackUnavailable("Arm 102 did not return all seven servo identities.")
            values = []
            validated_near_zero = {}
            for servo_id, bounds in zip(self._ids, self._bounds, strict=True):
                reply = replies[servo_id]
                reliable = getattr(reply, "reliable", None)
                prior = self._verified_near_zero.get(servo_id)
                if reliable is True:
                    angle = self._angle(reply.angle_deg, bounds)
                    if (self._confirm_near_zero and abs(reply.angle_deg) <= ARM102_NEAR_ZERO_DEG
                            and (self._vendor_action or angle == reply.angle_deg)):
                        validated_near_zero[servo_id] = reply.angle_deg
                elif reliable is False and self._confirm_near_zero and (
                        prior is not None or (self._vendor_action and _real(reply.angle_deg)
                                              and abs(reply.angle_deg) <= ARM102_NEAR_ZERO_DEG)):
                    prior = reply.angle_deg if prior is None else prior
                    angle = self._confirm_held_angle(servo_id, reply.angle_deg, prior, bounds, began)
                    validated_near_zero[servo_id] = prior
                else:
                    raise FeedbackUnavailable(f"Arm 102 servo {servo_id} did not report a fresh angle.")
                values.append(angle)
            self._check_sweep_time(began)
        except Exception as error:
            self._verified_near_zero.clear()
            self.failure_reason = f"{type(error).__name__}: {error}"
            return None

        self._verified_near_zero = validated_near_zero
        self._sequence += 1
        self.failure_reason = None
        return JointSample(tuple(values), began, self._sequence, True)


class FollowerFeedback:
    """Read each native mechanical-position reply with one shared CAN budget.

    The SDK's get_state() cache exposes no per-motor receipt timestamp or
    sequence. Use individually acknowledged RobStride register reads and
    stamp the pose with the start of the sweep, conservatively bounding age.
    """

    def __init__(self, robot, can_lock, *, max_sweep_s, executor=None, clock=time.monotonic):
        if not callable(getattr(can_lock, "acquire", None)) or not callable(getattr(can_lock, "release", None)):
            raise ValueError("Follower feedback requires the existing owner's shared CAN lock.")
        motors = robot.motors
        identity = robot.config.motor_can_ids
        if set(motors) != set(JOINTS) or set(identity) != set(JOINTS):
            raise ValueError("Follower motor inventory differs from the reviewed B601-RS mapping.")
        self._reads = {}
        for expected_id, joint in enumerate(JOINTS, start=1):
            motor_id, host_id = identity[joint]
            read = getattr(motors[joint], "robstride_get_param_f32_host_id", None)
            if (type(motor_id) is not int or motor_id != expected_id or type(host_id) is not int
                    or not 0 <= host_id <= 255 or not callable(read)):
                raise ValueError(f"Invalid native feedback mapping for {joint}.")
            self._reads[joint] = (joint, host_id, read)
        self._can_lock = can_lock
        self._clock = clock
        self._max_sweep_s = _positive_seconds(max_sweep_s, "Follower sweep budget")
        self._executor = executor
        self._sequence = 0

    def _read_joint(self, joint, host_id, read, began, deadline):
        now = _read_clock(self._clock)
        timeout_ms = int((deadline - now) * 1000)
        if now < began or timeout_ms < 1:
            raise FeedbackUnavailable(f"No fresh CAN read budget remained for {joint}.")
        try:
            radians = read(MECHANICAL_POSITION, host_id, timeout_ms=timeout_ms)
        except Exception as error:
            raise FeedbackUnavailable(f"No fresh native position reply for {joint}.") from error
        if not now <= _read_clock(self._clock) <= deadline:
            raise FeedbackUnavailable(f"Native position reply exceeded the capture budget for {joint}.")
        if not _real(radians) or not math.isfinite(degrees := math.degrees(radians)):
            raise FeedbackUnavailable(f"Invalid native position reply for {joint}.")
        return degrees

    def _parallel_read(self, began, deadline, reads):
        remaining = deadline - _read_clock(self._clock)
        if remaining <= 0 or not self._can_lock.acquire(timeout=remaining):
            raise FeedbackUnavailable("Follower CAN feedback sweep could not acquire the bus.")
        pending = []
        try:
            # The PCAN SDK serializes bus I/O. Independent motor replies can
            # arrive concurrently, avoiding the SDK polling delay per axis.
            for joint, host_id, read in reads:
                pending.append(self._executor.submit(self._read_joint, joint, host_id, read, began, deadline))
            return tuple(future.result() for future in pending)
        finally:
            # No SDK read may run past this lock into a position write or teardown.
            wait(pending)
            self._can_lock.release()

    def read(self, *, joints=JOINTS) -> JointSample:
        joints = tuple(joints)
        if not joints or len(set(joints)) != len(joints) or not set(joints) <= self._reads.keys():
            raise ValueError("Follower feedback requires distinct configured joint names.")
        reads = tuple(self._reads[joint] for joint in joints)
        began = _read_clock(self._clock)
        deadline = began + self._max_sweep_s
        if self._executor is not None:
            values = self._parallel_read(began, deadline, reads)
            self._sequence += 1
            return JointSample(values, began, self._sequence, True)
        values = []
        for joint, host_id, read in reads:
            now = _read_clock(self._clock)
            if not began <= now < deadline or not self._can_lock.acquire(timeout=deadline - now):
                raise FeedbackUnavailable(f"Follower CAN feedback budget exhausted ahead of {joint}.")
            try:
                values.append(self._read_joint(joint, host_id, read, began, deadline))
            finally:
                self._can_lock.release()

        self._sequence += 1
        return JointSample(tuple(values), began, self._sequence, True)


class CameraFeedback:
    """Read the two existing LeRobot RealSense RGB caches without starting streams."""

    def __init__(self, cameras, *, max_age_s, clock=time.monotonic, capture_clock=time.perf_counter):
        self._clock = clock
        self._capture_clock = capture_clock
        self._max_age_s = _positive_seconds(max_age_s, "Camera frame age")
        self._camera_to_monotonic = _read_clock(clock) - _read_clock(capture_clock)
        self._last: dict[str, tuple[float, CameraFrame]] = {}
        self._cameras = []
        for key in ("front", "gripper"):
            camera = cameras.get(key)
            mode = getattr(camera, "color_mode", None)
            if (str(getattr(mode, "value", mode)).lower() != "rgb"
                    or not all(hasattr(camera, name) for name in
                               ("frame_lock", "latest_color_frame", "latest_timestamp", "thread"))):
                raise ValueError(f"{key} requires the pinned SenseCraft RGB camera cache.")
            self._cameras.append((key, camera))

    def _read_camera(self, key, camera):
        if camera.thread is None or not camera.thread.is_alive():
            raise FeedbackUnavailable(f"The {key} camera producer is unavailable.")
        cached = self._last.get(key)
        if camera.frame_lock.acquire(blocking=False):
            try:
                timestamp = camera.latest_timestamp
                frame = camera.latest_color_frame
                if (not _real(timestamp) or not isinstance(frame, np.ndarray)
                        or frame.shape != CAMERA_SHAPE or frame.dtype != np.uint8):
                    raise FeedbackUnavailable(f"The {key} camera cache has no valid RGB frame.")
                if cached is not None and timestamp < cached[0]:
                    raise FeedbackUnavailable(f"The {key} camera capture clock moved backward.")
                if cached is None or timestamp > cached[0]:
                    image = frame.copy()
                    image.setflags(write=False)
                    cached = (timestamp, CameraFrame(image, timestamp + self._camera_to_monotonic))
                    self._last[key] = cached
            finally:
                camera.frame_lock.release()
        return cached

    def read(self) -> tuple[CameraFrame, CameraFrame]:
        pairs = [(key, self._read_camera(key, camera)) for key, camera in self._cameras]
        now = _read_clock(self._capture_clock)
        monotonic_now = _read_clock(self._clock)
        frames = []
        for key, cached in pairs:
            if (cached is None or not now - self._max_age_s <= cached[0] <= now
                    or not monotonic_now - self._max_age_s <= cached[1].captured_at_s <= monotonic_now):
                raise FeedbackUnavailable(f"No fresh {key} RGB frame is available.")
            frames.append(cached[1])
        return frames[0], frames[1]


def read_observation(follower: FollowerFeedback, cameras: CameraFeedback) -> Observation:
    """Collect fresh measurements for the caller's additional cross-source skew gate."""
    measured = follower.read()
    front, wrist = cameras.read()
    return Observation(measured, front, wrist)
