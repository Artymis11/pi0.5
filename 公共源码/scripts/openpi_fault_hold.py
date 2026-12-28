"""Keep the OpenPI client's existing native position owner through a fault."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import logging
import math
import threading
import time


SWEEP_BUDGET_S = 0.060
SEND_PERIOD_S = 1 / 60
VERIFY_PERIOD_S = 0.20
STABILITY_S = 0.20
NATIVE_RECEIPT_TOLERANCE_DEG = 0.05
LOGGER = logging.getLogger(__name__)


class FaultHoldUnavailable(RuntimeError):
    """A verified native hold could not be established or maintained."""


class ParkedGripperFeedbackUnavailable(RuntimeError):
    """Keep the verified arm hold and retry return on a new operator request."""


def _check_native_owner(robot):
    if (getattr(robot, "motor_type", None) != "rs" or getattr(robot, "bus", None) is None
            or getattr(robot, "_emergency_disable_requested", False)
            or getattr(robot, "_webui_rs_mit_controller", None) is not None):
        raise FaultHoldUnavailable("The original native RS position owner is unavailable.")
    pairing = getattr(robot, "_gravity_pairing", None)
    gains = getattr(robot.config, "mit_kp", {})
    if (not getattr(robot.config, "gravity_compensation", False) or not pairing
            or set(pairing) != set(robot.motors) - {"gripper"}
            or any(not math.isfinite(gains.get(joint, 0)) or gains.get(joint, 0) <= 0 for joint in pairing)):
        raise FaultHoldUnavailable("The native RS gravity pairing or the position gains are unavailable.")


def _measured_anchor(robot, reader, joints, *, closed_gripper_deg=None):
    _check_native_owner(robot)
    sample = reader.read(joints=joints)
    if (sample.reliable is not True or not 0 <= time.monotonic() - sample.monotonic_s <= SWEEP_BUDGET_S
            or len(sample.values_deg) != len(joints)):
        raise FaultHoldUnavailable(f"A fresh pose for {', '.join(joints)} is unavailable.")
    anchor = {}
    for joint, angle in zip(joints, sample.values_deg, strict=True):
        lower, upper = map(float, robot.config.joint_limits[joint])
        at_saved_gripper_rest = (
            joint == "gripper" and closed_gripper_deg is not None and math.isfinite(closed_gripper_deg)
            and closed_gripper_deg <= angle < lower
        )
        if not math.isfinite(angle) or not (lower <= angle <= upper or at_saved_gripper_rest):
            raise FaultHoldUnavailable(
                f"Measured native {joint} {angle:.3f}° is outside configured [{lower:.3f}, {upper:.3f}]°."
            )
        anchor[joint] = angle
    return anchor


def _write_measured_anchor(robot, anchor, joints):
    from inference_safe_return import _send_native_pose

    _check_native_owner(robot)
    command = _send_native_pose(robot, {joint: math.radians(angle) for joint, angle in anchor.items()}, joints=joints)
    if any(abs(command[joint] - anchor[joint]) > NATIVE_RECEIPT_TOLERANCE_DEG for joint in joints):
        raise FaultHoldUnavailable("Native position owner did not accept the measured hold target.")


def _check_return_health(robot, reader, anchor, joints, tolerance_deg, *, closed_gripper_deg=None):
    from intervention_live_feedback import FeedbackUnavailable

    # The position sweep above uses the native per-axis reply deadline. A
    # separate bounded pass validates the original MIT mode and fault status.
    deadline = time.monotonic() + 0.20

    def timeout_ms():
        remaining = int(1000 * (deadline - time.monotonic()))
        if remaining < 1:
            raise FaultHoldUnavailable("Native mode and fault verification exceeded its budget.")
        return remaining

    for joint in anchor:
        motor = robot.motors[joint]
        try:
            fault = motor.robstride_get_param_u32(0x3022, timeout_ms=timeout_ms())
            # Preserve the recorded fault even if this drive would no longer answer a mode read.
            if fault == 0:
                mode = motor.robstride_get_param_i8(0x7005, timeout_ms=timeout_ms())
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Native mode verification exceeded its budget for {joint}.")
        except Exception as error:
            if joint not in joints:
                raise ParkedGripperFeedbackUnavailable(str(error)) from error
            raise
        if fault != 0:
            raise FaultHoldUnavailable(f"Native fault reported by {joint}.")
        if mode != 0:
            raise FaultHoldUnavailable(f"Native MIT mode is not verified for {joint}.")
    if "gripper" not in joints:
        _write_measured_anchor(robot, anchor, joints)
        try:
            gripper = _measured_anchor(robot, reader, ("gripper",), closed_gripper_deg=closed_gripper_deg)
        except FeedbackUnavailable as error:
            raise ParkedGripperFeedbackUnavailable(str(error)) from error
        _verify_stationary({"gripper": anchor["gripper"]}, gripper, tolerance_deg)
        _write_measured_anchor(robot, anchor, joints)
    measured = _measured_anchor(robot, reader, joints, closed_gripper_deg=closed_gripper_deg)
    _verify_stationary({joint: anchor[joint] for joint in joints}, measured, tolerance_deg)


def _verify_stationary(anchor, measured, tolerance_deg):
    drift = max(abs(measured[joint] - angle) for joint, angle in anchor.items())
    if drift > tolerance_deg:
        raise FaultHoldUnavailable(f"Measured hold drift {drift:.2f}° exceeds the configured tolerance.")
    return drift


def _audit(controller, **details):
    try:
        controller.event(**details)
    except Exception:
        # Feedback recording and console output never own this control path.
        LOGGER.exception("OpenPI hold lifecycle reporting failed")


@contextmanager
def _capture_existing_drive_cache_reads(robot, snapshot):
    """Observe reads the stock native send already performs.

    RobStride MotorBridge 0.5.1 get_state reads the latest-state cache under
    the motor lock. Do not issue another getter call, poll or register read.
    Its RobStride ABI always supplies a zero t_rotor placeholder.
    """
    from motorbridge.core import Motor
    from motorbridge.models import MotorState

    def observed_get_state(joint, original):
        def read():
            state = original()
            if joint not in snapshot and isinstance(state, MotorState):
                fields = {}
                for name in ("t_mos", "torq", "status_code"):
                    value = getattr(state, name)
                    if type(value) in (int, float) and math.isfinite(value):
                        fields[name] = value
                if fields:
                    snapshot[joint] = fields
            return state
        return read

    with ExitStack() as restore:
        for joint, motor in robot.motors.items():
            if type(motor) is not Motor:
                continue
            attributes = vars(motor)
            if "get_state" in attributes:
                restore.callback(attributes.__setitem__, "get_state", attributes["get_state"])
            else:
                restore.callback(attributes.pop, "get_state", None)
            attributes["get_state"] = observed_get_state(joint, motor.get_state)
        yield


def _drive_cache_evidence(snapshot):
    if not snapshot:
        return {}
    return {"drive_status_cache": {
        "source": "cached MotorBridge RobStride get_state from the first native hold write",
        "freshness": "unknown",
        "joints": dict(snapshot),
    }}


def _retain_position(controller, robot, reader, drive_cache):
    from openpi_act_bridge import JOINTS
    from sensecraft_224_stop import ARM_JOINTS

    # finish() has stopped the policy writer and holds action_lock. The direct
    # native path below is the only writer; no new torque or mode command.
    saved_gripper = (controller.target_native_rad or {}).get("gripper")
    closed_gripper_deg = math.degrees(saved_gripper) if saved_gripper is not None else None
    anchor = _measured_anchor(robot, reader, JOINTS, closed_gripper_deg=closed_gripper_deg)
    # The original SenseCraft hold also omits a parked J7. The installed
    # driver clips commands at zero, so do not write a negative rest reading.
    joints = ARM_JOINTS if anchor["gripper"] < robot.config.joint_limits["gripper"][0] else JOINTS
    held_anchor = {joint: anchor[joint] for joint in joints}
    started = time.monotonic()
    next_check = started + VERIFY_PERIOD_S
    verified = False
    verified_sweeps = 0
    peak_verified_drift = 0.0
    announced = False
    while True:
        cycle = time.monotonic()
        if not announced:
            with _capture_existing_drive_cache_reads(robot, drive_cache):
                _write_measured_anchor(robot, anchor, joints)
            announced = True
            _audit(controller, event="openpi_fault_hold_started", native_target_deg=anchor,
                   command_joints=joints, error=controller.failure, **_drive_cache_evidence(drive_cache))
            drive_cache.clear()
        else:
            _write_measured_anchor(robot, anchor, joints)
        if cycle >= next_check:
            measured = _measured_anchor(robot, reader, joints)
            drift = _verify_stationary(held_anchor, measured, controller.profile["tolerance_deg"])
            checked = time.monotonic()
            verified_sweeps += 1
            peak_verified_drift = max(peak_verified_drift, drift)
            if not verified and verified_sweeps >= 2 and checked - started >= STABILITY_S:
                with controller._state_lock:
                    controller._phase = "openpi_fault_position_held"
                verified = True
                _audit(controller, event="openpi_fault_position_verified", native_target_deg=anchor,
                       max_axis_drift_deg=drift, gravity_compensation=True, command_joints=joints)
            next_check = checked + VERIFY_PERIOD_S
        if verified and controller._recovery_home.is_set():
            try:
                _check_return_health(robot, reader, anchor, joints, controller.profile["tolerance_deg"],
                                     closed_gripper_deg=closed_gripper_deg)
            except ParkedGripperFeedbackUnavailable as error:
                with controller._state_lock:
                    controller._recovery_home.clear()
                _audit(controller, event="openpi_fault_return_blocked", error=str(error), command_joints=joints)
                continue
            with controller._state_lock:
                if not controller._recovery_home.is_set():
                    continue
                controller._recovery_home.clear()
                controller._intent = "home"
            _audit(controller, event="openpi_fault_operator_return_admitted", command_joints=joints,
                   verified_hold_s=time.monotonic() - started, verified_sweeps=verified_sweeps,
                   peak_axis_drift_deg=peak_verified_drift)
            controller._return_native_zero(robot)
            return
        time.sleep(max(0.0, cycle + SEND_PERIOD_S - time.monotonic()))


@contextmanager
def install_openpi_fault_hold(inference_trials, *, operator_keys_factory=None):
    """Select a position-hold fault lifecycle for managed OpenPI inference."""
    original = inference_trials.TrialStopController

    class OpenPIStopController(original):
        keep_hotkeys_until_stop = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if operator_keys_factory is not None:
                self.operator_keys_factory = operator_keys_factory
                self.begin_key, self.finish_key = getattr(operator_keys_factory, "key_labels", ("B", "E"))
            original_release = self.release
            self._recovery_home = threading.Event()
            self._support_wait = threading.Event()

            def guarded_release(robot):
                # The inherited non-DAgger return does not mark this before
                # invoking release. A partially failed disable is irreversible
                # here and must not lead back to a motion or enable command.
                self._release_started = True
                return original_release(robot)

            self.release = guarded_release

        def _return_native_zero(self, robot):
            from sensecraft_224_stop import StopController

            # Reuse the existing Seeed safe_zero path and its fresh-position verification.
            StopController._home_and_release(self, robot)

        def request_home(self):
            with self._state_lock:
                phase = self._phase
                if phase == "openpi_fault_position_held":
                    self._recovery_home.set()
                    return
                if phase in {"openpi_fault_position_entering", "openpi_fault_support_required"}:
                    return
            super().request_home()

        def request_hold(self, reason="Explicit hold or stdin EOF"):
            with self._state_lock:
                self._recovery_home.clear()
            super().request_hold(reason)

        def confirm_release(self):
            with self._state_lock:
                openpi_fault = self._phase in {
                    "openpi_fault_position_entering", "openpi_fault_position_held", "openpi_fault_support_required"
                }
            if openpi_fault:
                _audit(self, event="openpi_fault_unverified_release_ignored")
                return
            super().confirm_release()

        def _fault_hold(self, robot):
            with self._state_lock:
                self._phase = "openpi_fault_position_entering"
            drive_cache = {}
            try:
                if self._release_started:
                    raise FaultHoldUnavailable("Release started. Torque may be partially disabled; no more writes.")
                if getattr(self.client, "_actuator_failed", False):
                    raise FaultHoldUnavailable("Native actuator write failed; no new position can be asserted.")
                from intervention_live_feedback import FollowerFeedback

                reader = FollowerFeedback(robot, self.action_lock, max_sweep_s=SWEEP_BUDGET_S)
                _retain_position(self, robot, reader, drive_cache)
            except (Exception, KeyboardInterrupt) as error:
                with self._state_lock:
                    self._phase = "openpi_fault_support_required"
                _audit(self, event="openpi_fault_position_unverified", error=str(error), trigger=self.failure,
                           ownership_retained=True, physical_support_required=True,
                       **_drive_cache_evidence(drive_cache))
                # The owner remains present for on-site recovery. There is no
                # automatic release, re-enable or velocity-only fallback.
                while True:
                    try:
                        self._support_wait.wait()
                        break
                    except KeyboardInterrupt:
                        _audit(self, event="openpi_fault_console_interrupt_ignored", ownership_retained=True)

    inference_trials.TrialStopController = OpenPIStopController
    try:
        yield
    finally:
        inference_trials.TrialStopController = original
