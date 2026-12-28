"""Same-owner position hold and return planning for a verified B601-RS writer.

The owner supplies genuine native feedback and dispatch receipts and keeps the
hardware watchdog independent. This module never opens devices or grants bus
ownership. The caller must validate its workspace and stopping envelope on the
bench before enabling a binding. A rejected plan leaves the hardware fault
response to the existing local owner and operator.
"""

from dataclasses import dataclass
from enum import Enum, auto
from threading import get_ident

from intervention_relative import AXES, GRIPPER, _finite, _joint_vector, _sample_values, _valid_time


APPLIED_TOLERANCE_DEG = 0.0001


class MotionReturnStatus(Enum):
    RUNNING = auto()
    VERIFIED = auto()
    FAILED = auto()


@dataclass(frozen=True)
class PositionProposal:
    target_native_deg: tuple[float, ...]
    issued_at_s: float


def _close(left, right, tolerance):
    return all(abs(a - b) <= tolerance for a, b in zip(left, right, strict=True))


class VerifiedPositionMotion:
    """Plan only for the same writer that owns the previous native dispatch.

    Run all methods on that writer thread. Submit each returned proposal at
    most once. A commit uses the actual accepted target and completion time.
    Separate sampling and dispatch preserve the in-flight proposal identity.
    """

    def __init__(self, *, limits_deg, arm_rates_deg_s, nominal_period_s, max_feedback_age_s,
                 max_write_gap_s, tracking_limit_deg, settle_tolerance_deg,
                 gripper_tolerance_deg, settle_s, return_timeout_s, segment_is_allowed,
                 feedback_limit_tolerance_deg=(0.0,) * AXES, settle_at_measured_pose=False):
        limits = tuple(tuple(pair) for pair in limits_deg)
        rates = tuple(arm_rates_deg_s)
        if (len(limits) != AXES or any(len(pair) != 2 or not all(_finite(x) for x in pair)
                                     or pair[0] >= pair[1] for pair in limits)
                or len(rates) != GRIPPER or any(not _finite(x) or x <= 0 for x in rates)):
            raise ValueError("Provide the reviewed native limits and six positive arm rates.")
        budgets = (nominal_period_s, max_feedback_age_s, max_write_gap_s, tracking_limit_deg,
                   settle_tolerance_deg, gripper_tolerance_deg, settle_s, return_timeout_s)
        if (not all(_finite(x) and x > 0 for x in budgets)
                or max_write_gap_s < nominal_period_s or max_feedback_age_s < nominal_period_s
                or tracking_limit_deg < settle_tolerance_deg or return_timeout_s <= settle_s
                or not callable(segment_is_allowed)):
            raise ValueError("Provide reviewed timing, tracking and swept-workspace budgets.")
        self._limits = limits
        self._feedback_limit_tolerance = _joint_vector(feedback_limit_tolerance_deg)
        if any(tolerance < 0 for tolerance in self._feedback_limit_tolerance):
            raise ValueError("Feedback limit tolerance must be nonnegative.")
        self._rates = rates
        self._period = nominal_period_s
        self._feedback_age = max_feedback_age_s
        self._write_gap = max_write_gap_s
        self._tracking = tracking_limit_deg
        self._tolerance = settle_tolerance_deg
        self._j7_tolerance = gripper_tolerance_deg
        self._settle = settle_s
        self._settle_at_measured_pose = settle_at_measured_pose
        self._return_timeout = return_timeout_s
        self._workspace_allows = segment_is_allowed
        self._writer = get_ident()
        self._start_pose = None
        self._fault_reason = None
        self.revoke()

    @property
    def fault_reason(self):
        return self._fault_reason

    def _owner(self):
        if get_ident() != self._writer:
            raise RuntimeError("Position motion must run on the existing writer thread.")

    def revoke(self):
        """Invalidate pending work and hold proof when the owner changes source."""
        self._owner()
        self._target = None
        self._proposal = None
        self._feedback = None
        self._last_applied = None
        self._last_write_s = None
        self._returning_since_s = None
        self._at_start = False
        self._clear_settle()

    def _clear_settle(self):
        self._stable_since_s = None
        self._stable_sweeps = 0
        self._stable_pose = None

    def fail(self, reason):
        """Latch a driver error. The caller retains the independent fault response."""
        self._owner()
        self._fault_reason = self._fault_reason or str(reason)
        self.revoke()

    def _reject(self, reason):
        self.fail(reason)
        raise RuntimeError(reason)

    def _in_limits(self, values):
        return all(low <= angle <= high for angle, (low, high) in zip(values, self._limits, strict=True))

    def _feedback_values(self, follower, now_s):
        if not _valid_time(now_s):
            return None
        values = _sample_values(follower, now_s, self._feedback_age)
        if values is not None and all(
            lower - tolerance <= angle <= upper + tolerance
            for angle, (lower, upper), tolerance in zip(values, self._limits, self._feedback_limit_tolerance, strict=True)
        ):
            return values
        return None

    def _write_is_current(self, now_s):
        return (_valid_time(now_s) and self._last_write_s is not None
                and 0 <= now_s - self._last_write_s <= self._write_gap)

    def _plan_allowed(self, origin, goal):
        try:
            return self._in_limits(goal) and self._workspace_allows(origin, goal) is True
        except Exception:
            return False

    def _follows(self, values, target, arm_tolerance):
        return (_close(values[:GRIPPER], target[:GRIPPER], arm_tolerance)
                and abs(values[GRIPPER] - target[GRIPPER]) <= self._j7_tolerance)

    def _follows_hold(self, values):
        if self._settle_at_measured_pose and self._returning_since_s is None:
            # A loaded arm can hold steady with a position offset inside the
            # normal tracking envelope. Check drift from independent feedback.
            return self._follows(values, self._target, self._tracking) and (
                self._stable_pose is None or _close(values, self._stable_pose, self._tolerance)
            )
        return self._follows(values, self._target, self._tolerance)

    def begin_hold(self, follower, last_applied_native_deg, *, last_applied_s, now_s):
        """Freeze a recent accepted command while new feedback proves the hold."""
        self._owner()
        if self._fault_reason is not None:
            raise RuntimeError("A faulted motion owner requires inspection before reuse.")
        if self._proposal is not None:
            self._reject("A native position command is still in flight.")
        try:
            accepted = _joint_vector(last_applied_native_deg)
        except ValueError:
            self._reject("The previous dispatch acknowledgement is malformed.")
        values = self._feedback_values(follower, now_s)
        if (values is None or not _valid_time(last_applied_s) or not 0 <= now_s - last_applied_s <= self._write_gap
                or not self._plan_allowed(values, accepted) or not self._follows(values, accepted, self._tracking)):
            self._reject("A recent native dispatch and fresh bounded pose are required before hold.")
        self.revoke()
        self._target = self._last_applied = accepted
        self._last_write_s = last_applied_s
        self._feedback = (follower.sequence, follower.monotonic_s, values)

    def propose(self, follower, *, now_s):
        """Return the sole bounded native target, preserving the J7 setpoint."""
        self._owner()
        if self._target is None:
            return None
        if self._proposal is not None or not self._write_is_current(now_s):
            self._reject("Native position dispatch continuity was lost.")
        values = self._feedback_values(follower, now_s)
        if values is None or not self._follows(values, self._last_applied, self._tracking):
            self._reject("Native feedback is stale, invalid or outside its tracking envelope.")
        feedback = (follower.sequence, follower.monotonic_s, values)
        fresh_sweep = feedback != self._feedback
        if fresh_sweep and (feedback[0] <= self._feedback[0] or feedback[1] <= self._feedback[1]):
            self._reject("Native feedback identity did not advance monotonically.")
        self._feedback = feedback
        target = self._target
        if self._returning_since_s is not None:
            if now_s - self._returning_since_s > self._return_timeout:
                self._reject("Verified return exceeded its deadline.")
            current = self._last_applied
            distance = tuple(goal - start for goal, start in zip(target, current, strict=True))
            duration = max(abs(distance[j]) / self._rates[j] for j in range(GRIPPER))
            dt = min(now_s - self._last_write_s, self._period)
            fraction = min(1.0, dt / duration) if duration and fresh_sweep else 0.0
            target = tuple(current[j] + fraction * distance[j] for j in range(GRIPPER)) + (self._target[GRIPPER],)
        if not self._plan_allowed(self._last_applied, target) or not self._plan_allowed(values, target):
            self._reject("The native pose or its swept segment was outside the reviewed workspace.")
        proposal = PositionProposal(target, now_s)
        self._proposal = proposal, fresh_sweep
        return proposal

    def commit(self, proposal, applied_native_deg, *, now_s):
        """Accept only a timely, matching receipt from the same native writer."""
        self._owner()
        try:
            applied = _joint_vector(applied_native_deg)
        except ValueError:
            self._reject("Native dispatch acknowledgement is malformed.")
        if (self._proposal is None or self._proposal[0] is not proposal or not self._write_is_current(now_s)
                or not proposal.issued_at_s <= now_s or now_s - self._feedback[1] > self._feedback_age
                or not self._in_limits(applied) or not _close(proposal.target_native_deg, applied, APPLIED_TOLERANCE_DEG)):
            self._reject("Native dispatch acknowledgement is expired, unexpected or outside the requested target.")
        fresh_sweep = self._proposal[1]
        self._proposal = None
        self._last_applied = applied
        self._last_write_s = now_s
        _, captured_at, values = self._feedback
        if not (_close(applied, self._target, APPLIED_TOLERANCE_DEG)
                and self._follows_hold(values)):
            self._clear_settle()
        elif fresh_sweep:
            if self._stable_pose is None:
                self._stable_pose = values
            self._stable_since_s = captured_at if self._stable_since_s is None else self._stable_since_s
            self._stable_sweeps += 1
        if self._returning_since_s is not None and self._settled():
            self._returning_since_s = None
            self._at_start = True

    def _settled(self):
        return (self._stable_sweeps >= 3 and self._feedback[1] - self._stable_since_s >= self._settle)

    def position_hold_verified(self, follower, *, now_s):
        """Require a continuous position command and recent independent measured agreement."""
        self._owner()
        if (self._target is None or self._returning_since_s is not None or self._proposal is not None
                or not self._write_is_current(now_s) or not self._settled()
                or now_s - self._feedback[1] > self._feedback_age):
            return False
        values = self._feedback_values(follower, now_s)
        if values is None:
            return False
        identity = follower.sequence, follower.monotonic_s, values
        tracked = self._feedback
        return ((identity == tracked or (identity[0] > tracked[0] and identity[1] > tracked[1]))
                and self._follows_hold(values)
                and self._plan_allowed(values, self._target))

    def capture_start(self, follower, *, now_s):
        """Save the independent measured start anchor once, after verified hold."""
        self._owner()
        if self._start_pose is not None or not self.position_hold_verified(follower, now_s=now_s):
            raise RuntimeError("Start pose requires a first verified, independent position hold.")
        self._start_pose = _joint_vector(follower.values_deg)
        self._at_start = True
        return self._start_pose

    def request_return(self, follower, *, now_s):
        """Start an asynchronous return on the same writer, with the current J7 target."""
        self._owner()
        if self._start_pose is None or not self.position_hold_verified(follower, now_s=now_s):
            raise RuntimeError("Return requires an independently saved start anchor and a verified local hold.")
        target = self._start_pose[:GRIPPER] + (self._target[GRIPPER],)
        measured = _joint_vector(follower.values_deg)
        if not self._plan_allowed(self._last_applied, target) or not self._plan_allowed(measured, target):
            self._reject("The full return segment requires a reviewed swept-workspace path.")
        self._target = target
        self._returning_since_s = now_s
        self._at_start = False
        self._clear_settle()

    def return_status(self, *, now_s):
        self._owner()
        if (self._target is None or not self._write_is_current(now_s)
                or now_s - self._feedback[1] > self._feedback_age):
            return MotionReturnStatus.FAILED
        if self._returning_since_s is not None:
            if now_s - self._returning_since_s <= self._return_timeout:
                return MotionReturnStatus.RUNNING
            return MotionReturnStatus.FAILED
        return MotionReturnStatus.VERIFIED if self._at_start and self._settled() else MotionReturnStatus.FAILED
