"""Compute native B601-RS targets from explicitly calibrated Arm 102 deltas.

This module never reads or commands devices. The caller owns the follower,
supplies freshness-verified measurements, and retains the last safe hold pose.
"""

from dataclasses import dataclass
import math
from numbers import Real


AXES = 7
GRIPPER = 6


@dataclass(frozen=True)
class JointSample:
    """J1–J7 degrees, a source sequence and capture time on the local clock.

    Reliable means every axis was verified fresh at capture. A reader must
    preserve the original timestamp and sequence if it returns cached data.
    """

    values_deg: tuple[float, ...]
    monotonic_s: float
    sequence: int
    reliable: bool


def _finite(value):
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _joint_vector(values):
    try:
        values = tuple(values)
    except TypeError as exc:
        raise ValueError("Expected seven finite joint values in J1–J7 order.") from exc
    if len(values) != AXES or not all(_finite(value) for value in values):
        raise ValueError("Expected seven finite joint values in J1–J7 order.")
    return tuple(map(float, values))


def _valid_time(value):
    return _finite(value) and value >= 0


def _sample_values(sample, now_s, max_age_s):
    if (not isinstance(sample, JointSample) or sample.reliable is not True
            or type(sample.sequence) is not int or sample.sequence < 0
            or not _valid_time(sample.monotonic_s)
            or not now_s - max_age_s <= sample.monotonic_s <= now_s):
        return None
    try:
        return _joint_vector(sample.values_deg)
    except ValueError:
        return None


class RelativeTakeover:
    """One writer proposes targets and commits their successful dispatches.

    Calibration maps each leader degree to native follower degrees. When
    enabled, J7 uses its own supplied multiplier, limits and rate. By default
    J7 remains at the measured takeover position.

    engage() returns the measured hold reference without scheduling motion.
    target() returns one proposal or None. A fresh duplicate returns None and
    keeps the session active. When inactive, the caller uses its hold path.
    commit() accepts one successful post-dispatch result in native degrees.
    Call pause() if dispatch fails. Do not send a proposal after invalidating
    its session or supply feedback angles as a dispatch result.
    """

    def __init__(self, leader_to_follower, follower_limits_deg, follower_rate_deg_s, *,
                 max_sample_age_s, max_anchor_skew_s, nominal_period_s, follow_gripper=False):
        if type(follow_gripper) is not bool:
            raise ValueError("follow_gripper must be a boolean.")
        self._gain = _joint_vector(leader_to_follower)
        self._rates = _joint_vector(follower_rate_deg_s)
        self._moving_axes = AXES if follow_gripper else GRIPPER
        if (any(value == 0 for value in self._gain[:self._moving_axes])
                or any(value <= 0 for value in self._rates[:self._moving_axes])
                or self._rates[GRIPPER] < 0):
            raise ValueError("Provide calibrated nonzero mappings and positive rates for moving axes.")

        try:
            limits = tuple(tuple(pair) for pair in follower_limits_deg)
        except TypeError as exc:
            raise ValueError("Expected seven finite, increasing follower limit pairs.") from exc
        if len(limits) != AXES or any(
            len(pair) != 2 or not all(_finite(value) for value in pair) or pair[0] >= pair[1]
            for pair in limits
        ):
            raise ValueError("Expected seven finite, increasing follower limit pairs.")
        self._limits = tuple((float(low), float(high)) for low, high in limits)

        if (not all(_finite(value) for value in (max_sample_age_s, max_anchor_skew_s, nominal_period_s))
                or not 0 < nominal_period_s <= max_sample_age_s
                or not 0 <= max_anchor_skew_s <= max_sample_age_s):
            raise ValueError("Provide valid monotonic sample, anchor skew and control period budgets.")
        self._max_age = float(max_sample_age_s)
        self._max_skew = float(max_anchor_skew_s)
        self._period = float(nominal_period_s)
        self._last_tick_s = None
        self._resume_after_s = None
        self.pause()

    @property
    def active(self):
        return self._leader_anchor is not None

    @property
    def hold_reason(self):
        return self._hold_reason


    def pause(self, reason="paused", *, now_s=None):
        """Revoke pending motion and require both samples after the pause."""
        boundaries = (self._resume_after_s, self._last_tick_s, now_s)
        self._resume_after_s = max((value for value in boundaries if _valid_time(value)), default=None)
        self._leader_anchor = None
        self._follower_anchor = None
        self._last_leader = None
        self._last_native = None
        self._last_commit_s = None
        self._last_tick_s = None
        self._pending = None
        self._hold_reason = reason

    def engage(self, leader_sample, follower_sample, *, now_s, hold_target=None):
        """Seed reliable measurements and anchor commands to the verified hold."""
        self.pause("invalid_anchor")
        if not _valid_time(now_s):
            raise ValueError("Takeover requires a valid local monotonic time.")
        leader = _sample_values(leader_sample, now_s, self._max_age)
        follower = _sample_values(follower_sample, now_s, self._max_age)
        if leader is None or follower is None:
            raise ValueError("Takeover requires fresh, reliable leader and follower measurements.")
        if (self._resume_after_s is not None
                and min(leader_sample.monotonic_s, follower_sample.monotonic_s) <= self._resume_after_s):
            raise ValueError("Both anchor measurements must be captured after the preceding hold.")
        if abs(leader_sample.monotonic_s - follower_sample.monotonic_s) > self._max_skew:
            raise ValueError("Leader and follower measurements exceed the anchor skew budget.")
        anchor = follower if hold_target is None else _joint_vector(hold_target)
        if any(not low <= value <= high for value, (low, high) in zip(anchor, self._limits, strict=True)):
            raise ValueError("Follower hold anchor is outside the configured native limits.")
        self._leader_anchor = leader
        self._follower_anchor = anchor
        self._last_leader = (leader_sample.sequence, leader_sample.monotonic_s, leader)
        self._last_native = anchor
        self._last_commit_s = float(now_s)
        self._last_tick_s = float(now_s)
        self._hold_reason = None
        return anchor

    def target(self, leader_sample, *, now_s):
        """Limit a fresh proposal from the last acknowledged native target."""
        if not self.active:
            return None
        if not _valid_time(now_s) or now_s < self._last_tick_s:
            self.pause("invalid_clock")
            return None
        self._last_tick_s = float(now_s)
        leader = _sample_values(leader_sample, now_s, self._max_age)
        last_sequence, last_capture_s, _ = self._last_leader
        if leader is None or last_capture_s < now_s - self._max_age:
            self.pause("stale_or_missing_leader")
            return None

        sample_identity = (leader_sample.sequence, leader_sample.monotonic_s, leader)
        if sample_identity == self._last_leader:
            return None
        if leader_sample.sequence <= last_sequence or leader_sample.monotonic_s <= last_capture_s:
            self.pause("nonmonotonic_leader")
            return None
        if self._pending is not None:
            self.pause("unacknowledged_target")
            return None

        dt = min(now_s - self._last_commit_s, self._period)
        target = list(self._follower_anchor)
        for index in range(self._moving_axes):
            desired = self._follower_anchor[index] + self._gain[index] * (leader[index] - self._leader_anchor[index])
            if not math.isfinite(desired):
                self.pause("invalid_target")
                return None
            low, high = self._limits[index]
            previous = self._last_native[index]
            allowance = self._rates[index] * dt
            target[index] = min(high, previous + allowance, max(low, previous - allowance, desired))

        target = tuple(target)
        self._last_leader = sample_identity
        self._pending = (target, float(now_s), leader_sample.monotonic_s)
        return target

    def commit(self, post_dispatch_native_deg, *, now_s):
        """Acknowledge the exact or more conservative native command returned by the writer."""
        if self._pending is None:
            raise RuntimeError("No takeover target is awaiting dispatch acknowledgement.")
        target, proposed_at, captured_at = self._pending
        try:
            applied = _joint_vector(post_dispatch_native_deg)
            if (not _valid_time(now_s) or now_s < max(proposed_at, self._last_tick_s)
                    or captured_at < now_s - self._max_age):
                raise ValueError("Dispatch acknowledgement has an invalid or expired timestamp.")
            if any(
                not min(previous, proposed) <= actual <= max(previous, proposed)
                for previous, proposed, actual in zip(self._last_native, target, applied, strict=True)
            ):
                raise ValueError("Dispatch acknowledgement is outside the bounded native target.")
        except ValueError:
            self.pause("invalid_dispatch_acknowledgement", now_s=now_s)
            raise

        self._last_native = applied
        self._last_commit_s = float(now_s)
        self._last_tick_s = float(now_s)
        self._pending = None
