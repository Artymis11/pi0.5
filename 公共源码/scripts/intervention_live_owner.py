"""Bounded local writer for an already acquired SenseCraft B601-RS.

Bootstrap must verify exclusive CAN ownership, the pinned active position
controller, and the measured workspace. The independent physical fault
response remains required if this thread, the CAN link, or motor power fails.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from threading import Event, Lock, Thread, current_thread
import time

from intervention_dagger import Observation, ReturnStatus
from intervention_live_feedback import FeedbackUnavailable
from intervention_live_motion import APPLIED_TOLERANCE_DEG, VerifiedPositionMotion
from intervention_relative import GRIPPER, _finite, _joint_vector, _sample_values, _valid_time
from openpi_act_bridge import DIRECTIONS, JOINT_NAMES, JOINTS


@dataclass
class _Command:
    native: tuple[float, ...]
    expires_at_s: float
    source: str
    generation: int
    done: Event = field(default_factory=Event)
    applied: tuple[float, ...] | None = None
    rejected: bool = False
    feedback_before_write: tuple[float, ...] | None = None
    previous_target: tuple[float, ...] | None = None
    feedback_age_s: float | None = None


class SenseCraftLiveOwner:
    """One local writer with a positional hold that outlives policy and UI I/O.

    A hold request invalidates queued actions immediately. The one write that
    may already be in flight finishes before its actual receipt anchors hold.
    No caller may send through the acquired follower outside this thread.
    The validated hardware owner must explicitly take over before retirement.
    """

    def __init__(self, robot, *, can_lock, follower_feedback, camera_feedback, leader_feedback,
                 owner_health, rates_deg_s, period_s, max_feedback_age_s,
                 max_write_gap_s, motion_lease_s, tracking_limit_deg, settle_tolerance_deg,
                 gripper_tolerance_deg, settle_s, segment_is_allowed=None,
                 policy_arm_rate_deg_s=None,
                 feedback_limit_tolerance_deg=(0.0,) * len(JOINTS),
                 return_timeout_s=45.0, clock=time.monotonic, settle_at_measured_pose=False):
        if (getattr(robot, "motor_type", None) != "rs" or robot.is_connected is not True
                or getattr(robot, "bus", None) is None or not callable(getattr(robot, "send_action", None))):
            raise ValueError("An already acquired SenseCraft B601-RS follower is required.")
        config = robot.config
        directions = tuple(config.joint_directions[joint] for joint in JOINTS)
        if directions != tuple(float(value) for value in DIRECTIONS):
            raise ValueError("The follower directions and J7 scale differ from the project contract.")
        limits = tuple(tuple(config.joint_limits[joint]) for joint in JOINTS)
        gains = tuple(config.mit_kp.get(joint, 0) for joint in JOINTS[:GRIPPER])
        if (len(limits) != len(JOINTS) or any(len(pair) != 2 or not all(_finite(x) for x in pair)
                                             or pair[0] >= pair[1] for pair in limits)
                or any(not _finite(gain) or gain <= 0 for gain in gains)):
            raise ValueError("The already active native position mode and original limits must be verified.")
        if (not all(callable(adapter) for adapter in (
                can_lock.acquire, can_lock.release, follower_feedback.read, camera_feedback.read,
                leader_feedback.read, owner_health, clock))
                or (segment_is_allowed is not None and not callable(segment_is_allowed))
                or not all(_finite(x) and x > 0 for x in (
                    period_s, max_feedback_age_s, max_write_gap_s, motion_lease_s, tracking_limit_deg,
                    settle_tolerance_deg, gripper_tolerance_deg, settle_s, return_timeout_s))
                or not period_s <= max_write_gap_s <= motion_lease_s <= max_feedback_age_s
                or settle_tolerance_deg > tracking_limit_deg or return_timeout_s <= settle_s):
            raise ValueError("Supply qualified readers, owner proof and reviewed motion timing bounds.")
        rates = _joint_vector(rates_deg_s)
        feedback_tolerance = _joint_vector(feedback_limit_tolerance_deg)
        if any(rate <= 0 for rate in rates):
            raise ValueError("Supply verified positive rates for all native axes.")
        if policy_arm_rate_deg_s is not None and (
                not _finite(policy_arm_rate_deg_s) or policy_arm_rate_deg_s <= 0):
            raise ValueError("Supply a finite positive policy joint rate.")
        self._robot = robot
        self._can_lock = can_lock
        self._follower = follower_feedback
        self._cameras = camera_feedback
        self._leader = leader_feedback
        self._workspace = self._native_segment_is_allowed if segment_is_allowed is None else segment_is_allowed
        self._owner_health = owner_health
        self._directions = directions
        self._limits = limits
        self._gains = gains
        self._rates = rates
        self._policy_rates = (rates if policy_arm_rate_deg_s is None else
                              (policy_arm_rate_deg_s,) * GRIPPER + rates[GRIPPER:])
        self._feedback_limit_tolerance = feedback_tolerance
        self._period = period_s
        self._feedback_age = max_feedback_age_s
        self._write_gap = max_write_gap_s
        self._lease = motion_lease_s
        self._tracking = tracking_limit_deg
        self._gripper_tolerance = gripper_tolerance_deg
        self._return_timeout = return_timeout_s
        self._settle_args = dict(settle_tolerance_deg=settle_tolerance_deg, settle_s=settle_s,
                                 settle_at_measured_pose=settle_at_measured_pose)
        self._clock = clock
        self._state = Lock()
        self._stop = Event()
        self._thread = None
        self._generation = 0
        self._pending = None
        self._sample = None
        self._hold_proofs = deque(maxlen=4)
        self._force_hold = False
        self._source = None
        self._failure = None
        self._return_request = None
        self._at_start = False
        self._logged_policy_dispatch = False
        self._logged_policy_target_change = False

    @property
    def fault_reason(self):
        with self._state:
            return self._failure

    def _within_limits(self, pose):
        return all(lo <= value <= hi for value, (lo, hi) in zip(pose, self._limits, strict=True))

    def _within_feedback_limits(self, pose):
        return all(low - tolerance <= value <= high + tolerance for value, (low, high), tolerance
                   in zip(pose, self._limits, self._feedback_limit_tolerance, strict=True))

    def _native_segment_is_allowed(self, origin, target):
        return self._within_feedback_limits(origin) and self._within_limits(target)

    def _now(self):
        now = self._clock()
        if not _valid_time(now):
            raise RuntimeError("The native writer clock is invalid.")
        return now

    def _prove_active_driver(self):
        robot = self._robot
        config = robot.config
        if (self._owner_health() is not True or robot.is_connected is not True
                or getattr(robot, "bus", None) is None
                or getattr(robot, "_emergency_disable_requested", False)
                or getattr(robot, "_in_safe_zero", False)
                or getattr(robot, "_webui_rs_mit_controller", None) is not None
                or getattr(robot, "_webui_rs_native_csp_active", False)
                or tuple(config.mit_kp.get(joint, 0) for joint in JOINTS[:GRIPPER]) != self._gains
                or tuple(config.joint_directions[joint] for joint in JOINTS) != self._directions
                or tuple(tuple(config.joint_limits[joint]) for joint in JOINTS) != self._limits):
            raise RuntimeError("Exclusive, enabled native position ownership could not be verified.")

    def start(self, last_applied_native_deg, *, last_applied_s):
        """Continue an existing live hold from its own recent native write receipt."""
        accepted = _joint_vector(last_applied_native_deg)
        now = self._now()
        if (not _valid_time(last_applied_s) or not 0 <= now - last_applied_s <= self._write_gap
                or not self._within_limits(accepted)):
            raise ValueError("The existing owner's startup dispatch receipt is invalid or expired.")
        with self._state:
            if self._thread is not None:
                raise RuntimeError("Use a fresh writer session.")
            self._thread = Thread(target=self._run, args=(accepted, last_applied_s), name="pi05-local-position-owner")
            self._thread.start()

    def request_pose_hold(self):
        with self._state:
            self._generation += 1
            if self._source is not None or self._pending is not None or self._return_request is not None:
                self._hold_proofs.clear()
                self._at_start = False
            self._return_request = None
            self._force_hold = True
            self._cancel_pending()

    def _cancel_pending(self):
        if self._pending is not None:
            self._pending.done.set()
            self._pending = None

    def _latch_failure(self, error):
        with self._state:
            self._failure = self._failure or f"{type(error).__name__}: {error}"
            self._hold_proofs.clear()
            self._at_start = False
            self._return_request = None
            self._generation += 1
            self._source = None
            self._cancel_pending()

    def position_hold_verified(self, follower):
        return self.verified_hold_target(follower) is not None

    def verified_hold_target(self, follower):
        """Get the actual accepted setpoint paired with a verified hold sample."""
        now = self._now()
        with self._state:
            if (self._failure is None and self._return_request is None and self._hold_proofs
                    and 0 <= now - self._hold_proofs[-1][1] <= self._write_gap
                    and 0 <= now - follower.monotonic_s <= self._feedback_age):
                return next((applied for sample, _, applied in self._hold_proofs if sample is follower), None)

    def follower_sample(self):
        with self._state:
            follower = self._sample
        if self.fault_reason is not None or _sample_values(follower, self._now(), self._feedback_age) is None:
            raise RuntimeError(self.fault_reason or "No genuinely fresh local follower sample is available.")
        return follower

    def observation(self):
        follower = self.follower_sample()
        front, wrist = self._cameras.read()
        return Observation(follower, front, wrist)

    def leader_sample(self):
        return self._leader.read()

    @property
    def leader_failure_reason(self):
        return getattr(self._leader, "failure_reason", None)

    def dispatch_human(self, native_target, observation):
        command = self._enqueue(_joint_vector(native_target), observation, "human")
        return None if command is None else self._await_dispatch(command)

    def queue_policy(self, action, observation, *, expires_at_s):
        """Queue a valid goal or defer a transiently unavailable policy write."""
        if set(action) != set(JOINT_NAMES) or not _valid_time(expires_at_s):
            return False
        target = _joint_vector(action[key] * direction for key, direction in zip(
            JOINT_NAMES, self._directions, strict=True))
        # Match the vendor's clipping of policy targets at the calibrated
        # limits before the writer applies its rate and swept-path checks.
        target = tuple(max(low, min(high, value)) for value, (low, high) in zip(
            target, self._limits, strict=True))
        command = self._enqueue(target, observation, "policy", policy_deadline_s=expires_at_s)
        if command is None:
            return False if self.fault_reason is not None else None
        return lambda: self._await_policy_dispatch(command)

    def _await_policy_dispatch(self, command):
        if self._await_dispatch(command) is not None:
            self._report_policy_dispatch(command)
            return True
        if command.rejected or self.fault_reason is not None:
            return False
        # An expired target or a source transition never authorizes a retry of
        # this old action. A later fresh policy target may still be admitted.
        return None

    def _report_policy_dispatch(self, command):
        target = command.applied
        feedback = command.feedback_before_write
        change = tuple(value - previous for value, previous in zip(target, command.previous_target, strict=True))
        changed = max(map(abs, change)) >= 0.01
        with self._state:
            if self._logged_policy_dispatch and (not changed or self._logged_policy_target_change):
                return
            event = ("first_policy_target_change" if self._logged_policy_dispatch
                     else "first_policy_dispatch_receipt")
            self._logged_policy_dispatch = True
            self._logged_policy_target_change |= changed
        # Report from the coordinator consuming the receipt, outside the bounded CAN writer.
        event_data = {
            "event": event,
            "target_deg": [round(value, 3) for value in target],
            "feedback_before_write_deg": [round(value, 3) for value in feedback],
            "target_minus_feedback_deg": [round(value - measured, 3)
                                           for value, measured in zip(target, feedback, strict=True)],
            "target_change_deg": [round(value, 3) for value in change],
            "feedback_age_ms": round(command.feedback_age_s * 1000, 1),
        }
        try:
            print("[pi05-native] " + json.dumps(event_data, separators=(",", ":")), flush=True)
        except OSError:
            pass

    def request_return_to_start(self):
        """Queue a return only from a current, independently settled hold."""
        now = self._now()
        with self._state:
            if (self._failure is not None or self._stop.is_set()
                    or self._return_request is not None or self._source is not None or self._pending is not None
                    or not self._hold_proofs or not 0 <= now - self._hold_proofs[-1][1] <= self._write_gap
                    or not 0 <= now - self._hold_proofs[-1][0].monotonic_s <= self._feedback_age):
                return
            self._return_request = (self._generation, now + self._return_timeout)
            self._hold_proofs.clear()
            self._at_start = False

    def return_status(self):
        now = self._now()
        with self._state:
            if self._failure is None and not self._stop.is_set():
                if self._return_request is not None:
                    return ReturnStatus.RUNNING if now < self._return_request[1] else ReturnStatus.FAILED
                if (self._at_start and self._hold_proofs
                        and 0 <= now - self._hold_proofs[-1][1] <= self._write_gap):
                    return ReturnStatus.VERIFIED
            return ReturnStatus.FAILED

    def stop_after_verified_handoff(self, confirm_handoff, *, timeout_s):
        """Retire only after an independent authority has taken the physical load."""
        if self._thread is current_thread():
            raise RuntimeError("Retire the writer from its external supervisor.")
        self.request_pose_hold()
        if not _finite(timeout_s) or timeout_s <= 0 or confirm_handoff() is not True:
            raise RuntimeError("Physical support or replacement ownership must be confirmed before retirement.")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                raise RuntimeError("The native position writer did not exit after the verified handoff.")

    def _enqueue(self, target, observation, source, *, policy_deadline_s=float("inf")):
        now = self._now()
        sampled = _sample_values(observation.follower, now, self._feedback_age)
        stamps = observation.times
        if not all(_valid_time(stamp) and 0 <= now - stamp < self._lease for stamp in stamps):
            return None
        expires_at_s = min(min(stamps) + self._lease, policy_deadline_s)
        if expires_at_s <= now:
            return None
        with self._state:
            if (self._failure is not None or self._stop.is_set() or self._pending is not None
                    or sampled is None or self._sample is None
                    or observation.follower.sequence > self._sample.sequence
                    or observation.follower.monotonic_s > self._sample.monotonic_s
                    or not self._within_limits(target) or self._force_hold or self._return_request is not None
                    or (self._source is None and (not self._hold_proofs
                                                   or now - self._hold_proofs[-1][1] > self._write_gap))
                    or self._source not in (None, source)):
                return None
            command = _Command(target, expires_at_s, source, self._generation)
            self._pending = command
        return command

    def _await_dispatch(self, command):
        remaining = max(0.0, min(self._write_gap, command.expires_at_s - self._now()))
        if not command.done.wait(remaining):
            self.request_pose_hold()
            return None
        return command.applied

    def _native_write(self, target, *, deadline_s, generation, command_deadline_s=float("inf")):
        now = self._now()
        if now >= command_deadline_s:
            return None
        remaining = min(deadline_s, command_deadline_s) - now
        if remaining <= 0 or not self._can_lock.acquire(timeout=remaining):
            if command_deadline_s < deadline_s and command_deadline_s <= self._now() < deadline_s:
                return None
            raise RuntimeError("The native position writer lost its CAN dispatch budget.")
        try:
            with self._state:
                if self._stop.is_set() or generation != self._generation:
                    return None
                now = self._now()
                if now >= command_deadline_s:
                    return None
                if now > deadline_s:
                    raise RuntimeError("The native position command expired before dispatch.")
            native = self._robot.send_action({key: value / scale for key, value, scale in zip(
                JOINT_NAMES, target, self._directions, strict=True)})
        finally:
            self._can_lock.release()
        if not isinstance(native, dict) or set(native) != set(JOINT_NAMES):
            raise RuntimeError("SenseCraft did not acknowledge all seven native goals.")
        applied = _joint_vector(native[key] for key in JOINT_NAMES)
        if not self._within_limits(applied) or any(abs(a - b) > APPLIED_TOLERANCE_DEG
                                                     for a, b in zip(applied, target, strict=True)):
            raise RuntimeError("The acknowledged native goals differ from the bounded position command.")
        return applied

    def _goal(self, requested, previous, follower, elapsed, *, policy=False):
        rates = self._policy_rates if policy else self._rates
        target = tuple(previous[j] + max(-rate * elapsed, min(rate * elapsed, requested[j] - previous[j]))
                       for j, rate in enumerate(rates))
        if policy:
            target = tuple(max(value - self._tracking, min(value + self._tracking, goal))
                           for value, goal in zip(follower[:GRIPPER], target[:GRIPPER], strict=True)) + target[GRIPPER:]
        return self._checked_goal(target, previous, follower)

    def _return_goal(self, previous, waypoint, follower, elapsed):
        changes = tuple(goal - start for goal, start in zip(waypoint, previous[:GRIPPER], strict=True))
        duration = max(abs(delta) / rate for delta, rate in zip(changes, self._rates[:GRIPPER], strict=True))
        if duration > elapsed:
            waypoint = tuple(start + delta * (elapsed / duration)
                             for start, delta in zip(previous[:GRIPPER], changes, strict=True))
        return self._checked_goal(waypoint + previous[GRIPPER:], previous, follower)

    def _checked_goal(self, target, previous, follower):
        tolerances = (self._tracking,) * GRIPPER + (self._gripper_tolerance,)
        outside = [f"{joint} {abs(goal - measured):.2f}°"
                   for joint, goal, measured, limit in zip(JOINTS, previous, follower, tolerances, strict=True)
                   if abs(goal - measured) > limit]
        if outside:
            raise RuntimeError(f"The follower lost the reviewed native tracking bound ({', '.join(outside)}).")
        if not self._within_limits(target):
            return None
        try:
            if self._workspace(previous, target) is True and self._workspace(follower, target) is True:
                return target
        except Exception:
            # This target was never dispatched. The verified hold path checks
            # the previously applied location again before issuing a command.
            return None
        return None

    def _run(self, last_native, last_write_s):
        command = None
        # Store only accepted arm targets. On return the tail contracts only
        # after a real write so a cancelled return can resume from that point.
        route = [last_native[:GRIPPER]]
        try:
            motion = VerifiedPositionMotion(
                limits_deg=self._limits, arm_rates_deg_s=self._rates[:GRIPPER], nominal_period_s=self._period,
                max_feedback_age_s=self._feedback_age, max_write_gap_s=self._write_gap,
                tracking_limit_deg=self._tracking, gripper_tolerance_deg=self._gripper_tolerance,
                return_timeout_s=self._return_timeout, segment_is_allowed=self._workspace,
                feedback_limit_tolerance_deg=self._feedback_limit_tolerance,
                **self._settle_args,
            )
            holding = False
            lease_until = 0.0
            previous_feedback = None
            while not self._stop.is_set():
                began = self._now()
                self._prove_active_driver()
                try:
                    follower = self._follower.read()
                except FeedbackUnavailable as error:
                    if previous_feedback is None:
                        raise
                    # A missed sweep revokes every motion source. Reuse the
                    # original stamp only to hold the last accepted position.
                    self._latch_failure(error)
                    follower = previous_feedback
                    missed_sweep = True
                else:
                    missed_sweep = False
                now = self._now()
                values = _sample_values(follower, now, self._feedback_age)
                if (values is None or not self._within_feedback_limits(values) or not 0 <= now - last_write_s <= self._write_gap
                        or (not missed_sweep and previous_feedback is not None and (
                            follower.sequence <= previous_feedback.sequence
                            or follower.monotonic_s <= previous_feedback.monotonic_s))):
                    raise RuntimeError("Native feedback identity, receipt age or continuous write budget was lost.")
                previous_feedback = follower
                with self._state:
                    generation = self._generation
                    return_request = self._return_request
                    command = self._pending
                    self._pending = None
                    force_hold = self._force_hold
                    self._force_hold = False
                    if command is not None and (force_hold or command.generation != generation
                                                or now >= command.expires_at_s):
                        command.done.set()
                        command = None
                    if force_hold or (command is None and now >= lease_until):
                        self._source = None
                    elif command is not None:
                        self._source = command.source
                        self._hold_proofs.clear()
                        self._at_start = False
                    moving = self._source is not None
                proposal = None
                return_waypoint = None
                command_deadline = command.expires_at_s if command is not None else float("inf")
                if return_request is not None:
                    return_generation, return_deadline = return_request
                    active_return = return_generation == generation and now < return_deadline
                    if active_return and len(route) > 1:
                        target = self._return_goal(last_native, route[-2], values, min(self._period, now - last_write_s))
                        if target is not None:
                            return_waypoint = route[-2]
                            command_deadline = return_deadline
                            moving = True
                    if not active_return or (len(route) > 1 and return_waypoint is None):
                        with self._state:
                            if self._return_request is return_request:
                                self._return_request = None
                if moving and return_waypoint is None:
                    requested = command.native if command is not None else last_native
                    target = self._goal(requested, last_native, values, min(self._period, now - last_write_s),
                                        policy=command is not None and command.source == "policy")
                    if target is None:
                        # A rejected new target must leave the existing position writer running.
                        with self._state:
                            self._source = None
                        moving = False
                        lease_until = 0.0
                        if command is not None:
                            command.rejected = True
                            command.done.set()
                            command = None
                            command_deadline = float("inf")
                if moving and holding:
                    motion.revoke()
                    holding = False
                if not moving:
                    if not holding:
                        motion.begin_hold(follower, last_native, last_applied_s=last_write_s, now_s=now)
                        holding = True
                    proposal = motion.propose(follower, now_s=now)
                    target = proposal.target_native_deg
                deadline = min(last_write_s + self._write_gap, follower.monotonic_s + self._feedback_age)
                applied = self._native_write(
                    target, deadline_s=deadline, generation=generation,
                    command_deadline_s=command_deadline,
                )
                if applied is None:
                    if command is not None:
                        command.done.set()
                        command = None
                    # The driver gate rejected this before any write. Discard
                    # the provisional planner state and derive hold anew.
                    motion.revoke()
                    holding = False
                    continue
                previous_target = last_native
                last_native, last_write_s = applied, self._now()
                if last_write_s > deadline:
                    raise RuntimeError("The native driver exceeded its verified completion budget.")
                if return_waypoint is not None:
                    if target[:GRIPPER] == return_waypoint:
                        route.pop()
                    else:
                        route[-1] = applied[:GRIPPER]
                elif moving and applied[:GRIPPER] != route[-1]:
                    route.append(applied[:GRIPPER])
                if proposal is not None:
                    motion.commit(proposal, applied, now_s=last_write_s)
                    verified = motion.position_hold_verified(follower, now_s=last_write_s)
                else:
                    verified = False
                with self._state:
                    self._sample = follower
                    current = generation == self._generation
                    if current and verified and self._failure is None:
                        self._hold_proofs.append((follower, last_write_s, applied))
                        self._at_start = len(route) == 1
                        if self._at_start and self._return_request is return_request:
                            self._return_request = None
                    else:
                        self._hold_proofs.clear()
                        self._at_start = False
                    if command is not None:
                        if current:
                            command.applied = applied
                            if command.source == "policy":
                                command.feedback_before_write = values
                                command.previous_target = previous_target
                                command.feedback_age_s = last_write_s - follower.monotonic_s
                            lease_until = command.expires_at_s
                        command.done.set()
                    command = None
                self._stop.wait(max(0.0, began + self._period - self._now()))
        except Exception as error:
            self._latch_failure(error)
            if command is not None:
                command.done.set()
