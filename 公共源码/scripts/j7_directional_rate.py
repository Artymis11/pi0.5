"""Opt-in J7 closing speed for the operator-owned π0.5 trial."""

from contextlib import contextmanager
from hashlib import file_digest
from inspect import getsourcefile
import math
from pathlib import Path
from types import SimpleNamespace


BASELINE = "baseline"
CLOSE45_OPEN30 = "close45-open30"
OPEN_RATE = 30.0
CLOSE_RATE = 45.0
OUTPUT_HZ = 60.0
MOTOR_SCALE = 6.0
J7 = "gripper.pos"


def _with_close45(base_class):
    class Close45Open30Client(base_class):
        def _apply_native_rs_gripper_speed_limit(self, action_dict):
            previous = getattr(self, "_native_rs_gripper_prev_action_deg", None)
            step = getattr(self, "_sampled_timestep", None)
            baseline = getattr(self, "_native_rs_gripper_speed_deg_s", None)
            if (J7 not in action_dict or type(step) is not int or step < 0 or previous is None
                    or baseline != OPEN_RATE or getattr(self, "_action_output_hz", None) != OUTPUT_HZ
                    or self.robot.config.joint_directions.get("gripper") != MOTOR_SCALE):
                return super()._apply_native_rs_gripper_speed_limit(action_dict)

            requested = float(action_dict[J7])
            if not math.isfinite(previous) or not math.isfinite(requested):
                raise ValueError("J7 candidate requires finite recorded targets and a finite native guard anchor.")
            if requested >= previous:
                return super()._apply_native_rs_gripper_speed_limit(action_dict)

            # Positive x6 means falling recorded angle closes this B601-RS J7.
            # Reuse the vendor anchor and keep its baseline speed attribute at 30.
            limited = max(requested, previous - CLOSE_RATE / MOTOR_SCALE / OUTPUT_HZ)
            self._native_rs_gripper_prev_action_deg = limited
            return action_dict if limited == requested else {**action_dict, J7: limited}

    return Close45Open30Client


@contextmanager
def trial_gripper_rate(adapter, profile):
    """Select just the managed client class for one standalone launch."""
    if profile == BASELINE:
        yield
        return
    if profile != CLOSE45_OPEN30:
        raise ValueError(f"Unknown J7 rate profile: {profile}")

    original_factory = adapter.image_client_class

    def candidate_factory(*args, **kwargs):
        return _with_close45(original_factory(*args, **kwargs))

    adapter.image_client_class = candidate_factory
    try:
        yield
    finally:
        adapter.image_client_class = original_factory


def verify_installed_gripper_rate(backend_root):
    """Exercise the exact installed limiter on stand-in state without constructing a client."""
    from backend.run.async_robot_client_actuator import RobotClientActuatorMixin

    source = Path(getsourcefile(RobotClientActuatorMixin)).resolve(strict=True)
    expected = Path(backend_root) / "backend/run/async_robot_client_actuator.py"
    if source != expected.resolve(strict=True):
        raise RuntimeError("J7 rate preflight imported an actuator outside the pinned SenseCraft backend.")
    candidate = _with_close45(RobotClientActuatorMixin)

    def dispatch(action, *, client_class=candidate, step=1, anchor=25.0):
        client = SimpleNamespace(
            _native_rs_gripper_prev_action_deg=anchor, _native_rs_gripper_speed_deg_s=OPEN_RATE,
            _action_output_hz=OUTPUT_HZ, _sampled_timestep=step,
            robot=SimpleNamespace(config=SimpleNamespace(joint_directions={"gripper": MOTOR_SCALE}), motors={}),
        )
        # The candidate uses super(), so bind the method to an instance without
        # invoking a vendor client constructor or accessing a physical device.
        actor = object.__new__(client_class)
        actor.__dict__.update(vars(client))
        result = actor._apply_native_rs_gripper_speed_limit(action)
        if actor._native_rs_gripper_speed_deg_s != OPEN_RATE:
            raise RuntimeError("J7 candidate changed the underlying vendor rate.")
        return result

    arm = {f"{name}.pos": index for index, name in enumerate(
        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"))}
    close = {**arm, J7: 18.0}
    opening = {**arm, J7: 34.0}
    probes = (
        ("original_close_motor_deg_per_tick", close, dispatch(close, client_class=RobotClientActuatorMixin), -0.50),
        ("candidate_close_motor_deg_per_tick", close, dispatch(close), -0.75),
        ("candidate_open_motor_deg_per_tick", opening, dispatch(opening), 0.50),
        ("non_policy_close_motor_deg_per_tick", close, dispatch(close, step=-1), -0.50),
    )
    report = {}
    for label, action, result, expected_delta in probes:
        delta = (result[J7] - 25.0) * MOTOR_SCALE
        if (set(result) != set(action) or any(result[key] != value for key, value in arm.items())
                or not math.isclose(delta, expected_delta, abs_tol=1e-9)):
            raise RuntimeError(f"Installed J7 limiter failed the hardware-free check: {label}.")
        report[label] = round(delta, 6)
    if dispatch(arm) != arm or dispatch(close, anchor=None) != arm:
        raise RuntimeError("Installed J7 limiter failed to preserve startup and missing-feedback behavior.")
    with source.open("rb") as handle:
        report["installed_actuator_sha256"] = file_digest(handle, "sha256").hexdigest()
    return {**report, "six_arm_targets_preserved": True, "missing_anchor_omits_j7": True}
