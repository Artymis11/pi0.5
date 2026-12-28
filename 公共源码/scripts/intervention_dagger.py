"""LeRobot DAgger controls with relative takeover through a single local owner.

This module does not open devices. The caller must supply a verified owner
which maintains bounded local position hold independently of the UI, recorder,
and OpenPI network worker. The stock LeRobot reposition/teardown is never called.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import logging
import math
import time
from typing import Callable, Literal, Protocol

import numpy as np
from lerobot.rollout.strategies.dagger import DAggerEvents, DAggerPhase

from intervention_relative import JointSample, RelativeTakeover
from openpi_act_bridge import DIRECTIONS, FPS, JOINT_NAMES


LOGGER = logging.getLogger(__name__)
CAMERA_SHAPE = (480, 640, 3)
TAKEOVER_COUNTDOWN_S = 3


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    captured_at_s: float


@dataclass(frozen=True)
class Observation:
    follower: JointSample
    front: CameraFrame
    wrist: CameraFrame

    @property
    def times(self):
        return self.follower.monotonic_s, self.front.captured_at_s, self.wrist.captured_at_s

    def openpi_input(self):
        return {
            **dict(zip(JOINT_NAMES, self.follower.values_deg, strict=True)),
            "front": self.front.rgb,
            "gripper": self.wrist.rgb,
        }


class ReturnStatus(Enum):
    RUNNING = auto()
    VERIFIED = auto()
    FAILED = auto()


class HoldRequest(Enum):
    TAKEOVER = auto()
    SAVE_AND_RETURN = auto()
    RETURN = auto()
    VERIFY_READY = auto()


class LocalOwner(Protocol):
    """The one authorized CAN owner. The UI and network worker own no devices.

    Hold must keep running across slow disk or network I/O. The owner is also
    responsible for continuous feedback, rate, workspace and hardware fault
    protections, including when the selected source is the policy.
    """

    def request_pose_hold(self) -> None:
        """Revoke motion sources and request bounded local position hold."""

    def position_hold_verified(self, follower: JointSample) -> bool:
        """Confirm active hold with fresh matching feedback and safe geometry."""

    def observation(self) -> Observation:
        """Read a paired RGB and genuinely fresh native follower snapshot."""

    def leader_sample(self) -> JointSample | None:
        """Return real read status and time, without re-stamping cached angles."""

    def dispatch_human(self, native_target: tuple[float, ...], observation: Observation) -> tuple[float, ...] | None:
        """Return the accepted native motor target, or None when blocked."""

    def queue_policy(self, action: dict[str, float], observation: Observation, *,
                     expires_at_s: float) -> Callable[[], bool | None] | Literal[False] | None:
        """Queue a target. None means wait for a newer admissible observation."""

    def request_return_to_start(self) -> None:
        """Begin the reviewed local return without blocking the operator loop.

        This is a transfer of the sole motor authority to the local return
        controller. It must check clearance and gripper state itself; a new
        request_pose_hold() must revoke its authority immediately.
        """

    def return_status(self) -> ReturnStatus:
        """Report current, feedback-verified arrival at the saved start pose."""


class OperatorKeys:
    """Consume focused key or keyboard-pedal edges once per press."""

    def __init__(self, events):
        self.events = events
        self.commands = {"space": "advance", "ctrl+c": "start_policy", "esc": "discard"}
        self.pressed = set()

    def press(self, key):
        if key in self.pressed or (key not in self.commands and key != "q"):
            return
        self.pressed.add(key)
        if key == "q":
            self.events.request_stop()
        else:
            self.events.request_command(self.commands[key])

    def release(self, key):
        self.pressed.discard(key)


class InterventionEvents(DAggerEvents):
    def __init__(self, request_pose_hold):
        super().__init__()
        self._start_allowed = False
        self._request_pose_hold = request_pose_hold

    def allow_policy_start(self, allowed):
        with self._lock:
            self._start_allowed = allowed
            if not allowed and self._pending_transition == "start_policy":
                self._pending_transition = None

    def request_command(self, command):
        with self._lock:
            if self.stop_recording.is_set() or (command == "start_policy" and not self._start_allowed):
                return
            if command == "discard":
                self._pending_transition = command
                self._request_pose_hold()
            elif self._pending_transition is None:
                self._pending_transition = command

    def request_stop(self):
        with self._lock:
            self.stop_recording.set()
            self._request_pose_hold()

    def consume_operator_request(self):
        """Consume the intent without granting a new motor authority."""
        with self._lock:
            command, self._pending_transition = self._pending_transition, None
            return command

    def _blocked(self):
        return self._pending_transition is not None or self.stop_recording.is_set()

    def uninterrupted(self):
        with self._lock:
            return not self._blocked()

    def begin_return(self, request_return):
        """Serialize native return admission with Esc/Q hold requests."""
        with self._lock:
            if self._phase is not DAggerPhase.PAUSED or self._blocked():
                return False
            request_return()
            return True

    def grant(self, phase):
        """Grant the handoff only if the key listener has no cancellation pending."""
        with self._lock:
            if self._phase is not DAggerPhase.PAUSED or self._blocked():
                return False
            self._phase = phase
            return True


class RelativeDAgger:
    """Reuse LeRobot's controls and correction writer with guarded handoffs."""

    def __init__(self, owner: LocalOwner, relative: RelativeTakeover, engine, recorder, *,
                 max_age_s: float, max_skew_s: float, max_record_gap_s: float,
                 clock=time.monotonic, announce=None, cancel_announcement=None,
                 return_after_save: bool = True, hold_target=None):
        if not (0 < max_skew_s <= max_age_s and 1 / FPS < max_record_gap_s
                and all(math.isfinite(value) for value in (max_age_s, max_skew_s, max_record_gap_s))):
            raise ValueError("Configure reviewed capture age, pairing skew and recording gap limits.")
        self.owner = owner
        self.relative = relative
        self.engine = engine
        self.recorder = recorder
        self.max_age_s = max_age_s
        self.max_skew_s = max_skew_s
        self.max_record_gap_s = max_record_gap_s
        self.clock = clock
        self.return_after_save = return_after_save
        self._hold_target = hold_target
        self._announce = announce
        self._cancel_announcement = cancel_announcement
        self.events = InterventionEvents(owner.request_pose_hold)
        self.events.phase = DAggerPhase.PAUSED
        self._countdown_deadline = None
        self._countdown_remaining = None
        self._ready_for_inference = False
        self._policy_dispatched = False
        self._returning = False
        self._retry_return = False
        self.return_failure = None
        self.takeover_failure = None
        self.save_completed = False
        self.recording_gap = None
        self.manual_hold_reason = None
        self._pending_hold = None
        self._initial_hold_target = None
        self._last_recorded = None
        self._running = False
        self.fault_reason = None

    @property
    def countdown_remaining(self) -> int | None:
        """The number most recently announced while position hold is active."""
        return self._countdown_remaining

    @property
    def ready_for_inference(self):
        return self._ready_for_inference

    @property
    def policy_dispatched(self):
        return self._policy_dispatched

    @property
    def returning(self):
        return self._returning

    def _set_ready(self, ready):
        self._ready_for_inference = ready
        self.events.allow_policy_start(ready and self.engine is not None)

    def start(self):
        if self._running or self.fault_reason is not None:
            raise RuntimeError("Use a fresh intervention session.")
        self._hold()
        try:
            if self.engine is not None:
                self.engine.start()
            self._set_ready((not self.return_after_save or self.owner.return_status() is ReturnStatus.VERIFIED)
                            and self._held_observation() is not None)
            if not self.ready_for_inference:
                self._pending_hold = HoldRequest.VERIFY_READY
            self._running = True
        except Exception:
            if self.engine is not None:
                self.engine.stop()
            raise

    def _hold(self):
        self._set_ready(False)
        self._policy_dispatched = False
        self.events.phase = DAggerPhase.PAUSED
        self._returning = False
        self._pending_hold = None
        self.relative.pause(now_s=self.clock())
        try:
            self.owner.request_pose_hold()
        finally:
            try:
                if self.engine is not None:
                    self.engine.pause()
            finally:
                self._clear_countdown()

    def _announce_cue(self, cue):
        if self._announce is not None:
            self._announce(cue)

    def _clear_countdown(self):
        was_counting = self._countdown_deadline is not None
        self._countdown_deadline = None
        self._countdown_remaining = None
        if was_counting and self._cancel_announcement is not None:
            self._cancel_announcement()

    def _fault(self, reason):
        self.fault_reason = reason
        LOGGER.error("Intervention suspended: %s", reason)
        try:
            self._hold()
        finally:
            try:
                self.recorder.discard()
            except Exception:
                LOGGER.exception("Unable to discard the interrupted correction safely.")

    def _capture(self):
        observation = self.owner.observation()
        follower = observation.follower
        times = observation.times
        if (follower.reliable is not True or len(follower.values_deg) != len(JOINT_NAMES)
                or not all(math.isfinite(value) for value in follower.values_deg)
                or not self._current(observation)
                or max(times) - min(times) > self.max_skew_s
                or any(frame.rgb.shape != CAMERA_SHAPE or frame.rgb.dtype != np.uint8
                       for frame in (observation.front, observation.wrist))):
            return None
        return observation

    def _current(self, observation):
        now = self.clock()
        return all(0 <= now - stamp <= self.max_age_s for stamp in observation.times)

    def _held_observation(self):
        observation = self._capture()
        if (observation is not None and self.owner.position_hold_verified(observation.follower)
                and self._current(observation)):
            return observation
        return None

    def _takeover_failed(self, reason):
        self.takeover_failure = reason
        LOGGER.warning("Takeover interrupted: %s", reason)
        self._clear_countdown()

    def _advance_countdown(self):
        try:
            observation = self._held_observation()
        except RuntimeError as error:
            self._takeover_failed(str(error))
            return
        if self._process_pending_operator_request():
            return
        if observation is None or not self._current(observation):
            self._takeover_failed("从臂保持或双摄同步暂未确认")
            return
        remaining_time = self._countdown_deadline - self.clock()
        if remaining_time > 0:
            number = math.ceil(remaining_time)
            if number < self._countdown_remaining - 1:
                self._takeover_failed("控制循环延迟，倒数已取消")
            elif number < self._countdown_remaining:
                self._countdown_remaining = number
                self._announce_cue(number)
            return
        if self._countdown_remaining != 1:
            self._takeover_failed("语音倒数未完成")
            return

        leader = self.owner.leader_sample()
        if self._process_pending_operator_request():
            return
        if leader is None:
            reason = getattr(self.owner, "leader_failure_reason", None)
            self._takeover_failed(f"主臂反馈未就绪（{reason}）" if reason else "主臂反馈未就绪")
            return
        anchor = None if self._hold_target is None else self._hold_target(observation.follower)
        if (not self._current(observation) or not self.owner.position_hold_verified(observation.follower)
                or (self._hold_target is not None and anchor is None)):
            self._takeover_failed("接管时未确认从臂保持")
            return
        try:
            self._initial_hold_target = self.relative.engage(leader, observation.follower, now_s=self.clock(),
                                                             hold_target=anchor)
        except ValueError as error:
            self._takeover_failed(str(error))
            return
        if not self.events.grant(DAggerPhase.CORRECTING):
            self.relative.pause(now_s=self.clock())
            self._process_pending_operator_request()
            self._clear_countdown()
            return
        self._clear_countdown()
        self._last_recorded = None
        self._announce_cue("ready")

    def _advance_hold_request(self):
        request = self._pending_hold
        if request is HoldRequest.SAVE_AND_RETURN and self._hold_target is not None:
            try:
                held = self._hold_target(self.owner.follower_sample()) is not None
            except RuntimeError:
                held = False
        else:
            held = self._held_observation() is not None
        if not held or not self.events.uninterrupted():
            return
        if (request is HoldRequest.VERIFY_READY and self.return_after_save
                and self.owner.return_status() is not ReturnStatus.VERIFIED):
            return
        self._pending_hold = None
        if request is HoldRequest.TAKEOVER:
            self.takeover_failure = None
            self._countdown_deadline = self.clock() + TAKEOVER_COUNTDOWN_S
            self._countdown_remaining = TAKEOVER_COUNTDOWN_S
            self._announce_cue(TAKEOVER_COUNTDOWN_S)
            return
        if request is HoldRequest.VERIFY_READY:
            self._set_ready(True)
            LOGGER.info("Position hold verified. Press Ctrl+C to begin the next inference.")
            return

        self._retry_return = self.return_after_save
        if request is HoldRequest.SAVE_AND_RETURN:
            if self.recorder.buffered_frames:
                self.recorder.finish()
            self.save_completed = True
        # Storage may block long enough for feedback to age or the operator
        # to cancel. The committed episode stays saved in either case.
        if not self.events.uninterrupted():
            return
        if not self.return_after_save:
            self._pending_hold = HoldRequest.VERIFY_READY
            return
        if self._held_observation() is None or not self.events.uninterrupted():
            self._pending_hold = HoldRequest.RETURN
            return
        try:
            self._returning = self.events.begin_return(self.owner.request_return_to_start)
        except RuntimeError as error:
            self._return_failed(str(error))

    def _return_failed(self, reason):
        self._hold()
        self.return_failure = reason
        LOGGER.warning("Return failed. Policy stays paused. Space can request another return: %s", reason)

    def _advance_return(self):
        status = self.owner.return_status()
        if status is ReturnStatus.RUNNING:
            return
        if status is ReturnStatus.FAILED:
            self._return_failed("回零未确认")
            return
        if status is not ReturnStatus.VERIFIED:
            raise RuntimeError("The local return owner did not provide a valid status.")
        if self._held_observation() is None or not self.events.uninterrupted():
            return
        self._returning = False
        self._retry_return = False
        self.return_failure = None
        self._set_ready(True)
        LOGGER.info("Return verified. Press Ctrl+C to begin the next inference.")

    def _start_policy(self):
        if self.engine is None:
            return
        if not (self.ready_for_inference
                and (not self.return_after_save or self.owner.return_status() is ReturnStatus.VERIFIED)
                and self._held_observation() is not None):
            LOGGER.warning("Policy start rejected: start pose and position hold must be verified.")
            return
        if self.engine.failed:
            self._fault("OpenPI transport failed; a new session must be verified.")
            return
        if self.events.grant(DAggerPhase.AUTONOMOUS):
            self._set_ready(False)
            self.engine.resume()

    def _space(self):
        if self.returning or self._pending_hold in (HoldRequest.SAVE_AND_RETURN, HoldRequest.RETURN, HoldRequest.VERIFY_READY):
            return
        if self._countdown_deadline is not None or self._pending_hold is HoldRequest.TAKEOVER:
            self._pending_hold = None
            self._clear_countdown()
            return
        if self.events.phase is DAggerPhase.CORRECTING:
            request = HoldRequest.SAVE_AND_RETURN
        elif self._retry_return:
            request = HoldRequest.RETURN
        else:
            request = HoldRequest.TAKEOVER
        self._hold()
        self.return_failure = None
        self._pending_hold = request
        self._advance_hold_request()

    def discard_current(self):
        """Reject only buffered correction data and leave the operator paused."""
        was_ready = self.ready_for_inference
        cancelled_return = self._retry_return or self._returning or self._pending_hold is HoldRequest.RETURN
        retry_return = (self._retry_return or self.returning or self.events.phase is DAggerPhase.CORRECTING
                        or self._pending_hold in (HoldRequest.SAVE_AND_RETURN, HoldRequest.RETURN))
        self._hold()
        self.recorder.discard()
        if cancelled_return:
            self.return_failure = "回零已取消"
        if not self.return_after_save and not was_ready:
            self._pending_hold = HoldRequest.VERIFY_READY
        else:
            self._retry_return = retry_return
            self._set_ready(was_ready)

    def _pause_manual(self, reason):
        if self.manual_hold_reason is None:
            LOGGER.warning("Manual control paused: %s", reason)
            self.relative.pause(reason, now_s=self.clock())
            self.owner.request_pose_hold()
        self.manual_hold_reason = reason

    def _rearm_manual(self, observation, leader):
        anchor = self._hold_target(observation.follower)
        if anchor is None or leader is None or not self._current(observation):
            return
        try:
            self._initial_hold_target = self.relative.engage(leader, observation.follower, now_s=self.clock(),
                                                             hold_target=anchor)
        except ValueError:
            return
        self.manual_hold_reason = None
        LOGGER.info("Manual control resumed from the verified hold target.")

    def _correct(self, observation):
        recordable = self.recording_gap is None
        if recordable and self._last_recorded is not None:
            intervals = tuple(now - previous for now, previous in zip(observation.times, self._last_recorded, strict=True))
            if min(intervals) < 0 or max(intervals) > self.max_record_gap_s:
                if self._hold_target is None:
                    self._fault("The correction lost a contiguous paired observation.")
                    return
                self.recording_gap = intervals
                LOGGER.warning("Correction clip ended at a frame gap (state/front/wrist ms: %.1f/%.1f/%.1f). "
                               "Kept %d contiguous frames.", *(1000 * gap for gap in intervals),
                               self.recorder.buffered_frames)
                recordable = False
            elif min(intervals) == 0:
                if self._hold_target is None:
                    return
                recordable = False
        leader = self.owner.leader_sample()
        if self._process_pending_operator_request():
            return
        if self.manual_hold_reason is not None:
            self._rearm_manual(observation, leader)
            return
        target = self.relative.target(leader, now_s=self.clock())
        if target is None:
            if not self.relative.active:
                if self._hold_target is None:
                    self._fault(f"Leader sample rejected ({self.relative.hold_reason}).")
                else:
                    reason = getattr(self.owner, "leader_failure_reason", None) or self.relative.hold_reason
                    self._pause_manual(f"主臂反馈暂不可用（{reason}）")
            return
        if self._process_pending_operator_request():
            return
        if not self._current(observation):
            if self._hold_target is None:
                self._fault("The correction observation expired ahead of dispatch.")
            else:
                self._pause_manual("采样超时，等待新反馈")
            return
        accepted = self.owner.dispatch_human(target, observation)
        if accepted is None:
            if self._hold_target is None:
                self._fault("The local owner rejected a manual target.")
            else:
                self._pause_manual("本次人工指令未下发，等待从臂重新保持")
            return
        self.relative.commit(accepted, now_s=self.clock())
        if not self.relative.active:
            self._fault(f"The accepted motor target failed validation ({self.relative.hold_reason}).")
            return
        if not recordable:
            return
        if self._last_recorded is None:
            change = max(abs(goal - start) for goal, start in zip(accepted, self._initial_hold_target, strict=True))
            if change <= 0.0001:
                return
            if self._hold_target is not None:
                LOGGER.info("First manual target acknowledged (max native delta %.3f°).", change)
        # Native driver -> the same action coordinates as the SenseCraft demos.
        self.recorder.append(
            front=observation.front.rgb,
            wrist=observation.wrist.rgb,
            state=observation.follower.values_deg,
            action=np.divide(accepted, DIRECTIONS, dtype=np.float32),
        )
        self._last_recorded = observation.times

    def _process_pending_operator_request(self):
        if self.events.stop_recording.is_set():
            self.stop()
            return True
        request = self.events.consume_operator_request()
        if request is None:
            return False
        if request == "discard":
            self.discard_current()
        elif request == "start_policy":
            self._start_policy()
        elif request == "advance":
            self._space()
        return True

    def tick(self):
        """Run one step on the sole control thread."""
        if not self._running or self.fault_reason is not None:
            return
        try:
            self.events.upload_requested.clear()
            if self._process_pending_operator_request():
                return
            phase = self.events.phase
            if phase is DAggerPhase.PAUSED:
                if self.returning:
                    self._advance_return()
                elif self._pending_hold is not None:
                    self._advance_hold_request()
                elif self._countdown_deadline is not None:
                    self._advance_countdown()
                return
            if phase is DAggerPhase.AUTONOMOUS and self.engine.failed:
                self._fault(self.engine.failure_reason or "OpenPI transport failed.")
                return
            try:
                observation = self._capture()
            except RuntimeError as error:
                if phase is not DAggerPhase.CORRECTING or self._hold_target is None:
                    raise
                self._pause_manual(str(error))
                return
            if observation is None:
                if phase is DAggerPhase.CORRECTING and self._hold_target is not None:
                    self._pause_manual("双摄或从臂采样暂不同步")
                else:
                    self._fault("Local feedback or the synchronized dual-camera observation is invalid.")
                return
            # Intake may have taken time. Give a newly queued handoff priority
            # over any action from this tick.
            if self._process_pending_operator_request():
                return
            if phase is DAggerPhase.CORRECTING:
                self._correct(observation)
                return
            self.engine.notify_observation(observation.openpi_input(), captured_at_s=min(observation.times))
            command = self.engine.poll_action()
            if command is None or self._process_pending_operator_request():
                return
            if not self._current(observation):
                self._fault("The policy observation expired ahead of dispatch.")
                return
            receipt = self.engine.dispatch_if_current(
                command, lambda action: self.owner.queue_policy(action, observation, expires_at_s=command.expires_at_s),
            )
            accepted = receipt() if callable(receipt) else receipt
            if accepted is False:
                self._fault("The local owner rejected a policy target.")
            elif accepted is True:
                self._policy_dispatched = True
        except Exception as error:
            if self.fault_reason is None:
                try:
                    self._fault(str(error))
                except Exception:
                    LOGGER.exception("The local owner did not confirm a hold request.")
            raise

    def stop(self):
        if not self._running:
            return
        try:
            self._hold()
            if self.recorder.buffered_frames:
                self.recorder.discard()
        finally:
            self._running = False
            if self.engine is not None:
                self.engine.stop()

    def run(self, focused_input):
        """Run with a caller-provided focused input context for OperatorKeys.

        The UI forwards Ctrl+C as a local intent. An OS interrupt still exits
        through the stop/hold path, without granting policy authority.
        """
        if self._announce is not None:
            self._run_with_input(focused_input)
            return
        from intervention_countdown_voice import CountdownVoice

        with CountdownVoice() as voice:
            self._announce, self._cancel_announcement = voice.speak, voice.cancel
            try:
                self._run_with_input(focused_input)
            finally:
                self._announce = self._cancel_announcement = None

    def _run_with_input(self, focused_input):
        with focused_input(OperatorKeys(self.events)):
            try:
                self.start()
                while self.fault_reason is None and not self.events.stop_recording.is_set():
                    began = self.clock()
                    self.tick()
                    time.sleep(max(0, 1 / FPS - (self.clock() - began)))
            finally:
                self.stop()
