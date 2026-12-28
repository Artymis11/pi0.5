"""Verify the OpenPI fault lifecycle using only mocked motors and time."""

from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1].with_name("ACT") / "autodl"))
import inference_trials

import intervention_live_feedback
from openpi_act_bridge import JOINTS
import openpi_fault_hold


class SupportRequired(Exception):
    """Represent the real controller waiting for on-site support."""


class SupportWait:
    def wait(self):
        raise SupportRequired()


class FakeClock:
    def __init__(self):
        self.now = 1.0
        self.on_sleep = lambda: None

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration
        self.on_sleep()


class FaultHoldTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.calls = []
        self.events = []
        self.reads = 0
        self.pose = (-9.0, 132.0, 144.0, -78.0, -2.0, -3.0, 245.0)
        directions = dict(zip(JOINTS, (1, 1, -1, -1, -1, 1, 6), strict=True))
        self.robot = SimpleNamespace(
            bus=object(),
            motor_type="rs",
            config=SimpleNamespace(
                joint_limits=dict(zip(JOINTS, (
                    (-145, 145), (0, 170), (0, 200), (-80, 90), (-90, 90), (-130, 130), (0, 270),
                ), strict=True)),
                mit_kp=dict.fromkeys(JOINTS[:-1], 50.0),
                joint_directions=directions,
                motor_can_ids={joint: (index, 0) for index, joint in enumerate(JOINTS, 1)},
                gravity_compensation=True,
                max_relative_target=None,
            ),
            motors={joint: self.motor(index) for index, joint in enumerate(JOINTS)},
            _gravity_pairing={joint: index for index, joint in enumerate(JOINTS[:-1])},
            send_action=self.send_action,
            safe_zero=self.native_zero,
        )
        self.client = SimpleNamespace(
            robot=self.robot, shutdown_event=threading.Event(), _join_actuator_thread=lambda **_: True,
            _transport_failure="timed out in 0.6s", _actuator_failed=False,
        )
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(openpi_fault_hold, "time", self.clock))
        reader = intervention_live_feedback.FollowerFeedback
        self.stack.enter_context(patch.object(
            intervention_live_feedback, "FollowerFeedback",
            lambda *args, **kwargs: reader(*args, **kwargs, clock=self.clock.monotonic),
        ))
        self.stack.enter_context(openpi_fault_hold.install_openpi_fault_hold(inference_trials))
        self.stack.enter_context(patch("sensecraft_224_stop.fresh_native_homing_origins", self.homing_origins))
        self.setup_controller(self.release)

    def setup_controller(self, release):
        self.controller = inference_trials.TrialStopController(
            SimpleNamespace(), {"tolerance_deg": 2.0}, release=release, emit=lambda _: None,
        )
        self.controller.attach(self.client)
        self.controller.event = lambda **event: self.events.append(event)
        self.controller.log = lambda event, **values: self.events.append({"event": event, **values})
        self.controller._support_wait = SupportWait()
        self.controller.return_saved = self.return_saved
        self.controller.verify = self.verify_native_zero

    @contextmanager
    def homing_origins(self, robot):
        self.assertIs(robot, self.robot)
        yield JOINTS[:-1]

    def native_zero(self, *, exit_on_complete):
        self.assertFalse(exit_on_complete)
        self.calls.append(("native_return", self.robot))

    def verify_native_zero(self, robot, *, cancelled):
        self.assertFalse(cancelled())
        self.calls.append(("verify_native_zero", robot))
        return {"fresh_sweeps": 3}

    def motor(self, index):
        def read_position(register, host, *, timeout_ms):
            self.assertEqual((register, host), (0x7019, 0))
            self.assertGreater(timeout_ms, 0)
            self.reads += 1
            return math.radians(self.pose[index])

        return SimpleNamespace(
            robstride_get_param_f32_host_id=read_position,
            robstride_get_param_u32=lambda *args, **kwargs: 0,
            robstride_get_param_i8=lambda *args, **kwargs: 0,
        )

    def send_action(self, action):
        self.calls.append(("send", dict(action)))
        return {key: value * self.robot.config.joint_directions[key.removesuffix(".pos")]
                for key, value in action.items()}

    def return_saved(self, robot):
        self.calls.append(("return", robot))
        return {"fresh_sweeps": 3}

    def release(self, robot):
        self.assertTrue(self.controller._release_started)
        self.calls.append(("release", robot))
        return []

    def events_by_name(self, name):
        return [event for event in self.events if event["event"] == name]

    def test_timeout_establishes_measured_position_and_waits_for_operator_return(self):
        def operator_after_hold():
            if self.clock.now < 1.60:
                return
            self.assertTrue(self.events_by_name("openpi_fault_position_verified"))
            self.assertFalse(any(name in {"native_return", "return", "release"} for name, _ in self.calls))
            self.controller.confirm_release()
            self.assertFalse(self.controller.release_confirmed.is_set())
            self.controller.request_home()

        self.clock.on_sleep = operator_after_hold
        self.controller.finish(self.client)
        directions = self.robot.config.joint_directions
        sends = [action for name, action in self.calls if name == "send"]
        self.assertGreater(len(sends), 25)
        for action in sends:
            for joint, measured in zip(JOINTS, self.pose, strict=True):
                self.assertAlmostEqual(action[f"{joint}.pos"] * directions[joint], measured)
        self.assertEqual([name for name, _ in self.calls[-3:]], ["native_return", "verify_native_zero", "release"])
        self.assertTrue(self.events_by_name("native_home_feedback_verified"))
        self.assertGreaterEqual(self.reads, 28)
        self.assertTrue(self.controller.released)

    def test_missing_position_never_releases(self):
        first_motor = self.robot.motors[JOINTS[0]]
        with patch.object(first_motor, "robstride_get_param_f32_host_id", side_effect=TimeoutError):
            with self.assertRaises(SupportRequired):
                self.controller.finish(self.client)
        self.assertEqual(self.calls, [])
        self.assertTrue(self.events_by_name("openpi_fault_position_unverified"))
        self.controller.request_home()
        self.assertFalse(self.controller._recovery_home.is_set())

    def test_saved_closed_gripper_rests_below_command_limit_without_blocking_arm_hold(self):
        self.pose = (*self.pose[:-1], -2.747)
        self.controller.target_native_rad = {"gripper": math.radians(-4.019)}
        self.clock.on_sleep = lambda: self.controller.request_home() if self.clock.now >= 1.6 else None
        self.controller.finish(self.client)
        hold, = self.events_by_name("openpi_fault_position_verified")
        self.assertEqual(tuple(hold["command_joints"]), JOINTS[:-1])
        self.assertAlmostEqual(hold["native_target_deg"]["gripper"], -2.747)
        self.assertTrue(all("gripper.pos" not in action for name, action in self.calls if name == "send"))
        self.assertTrue(self.controller.released)

    def test_unexpected_gripper_feedback_is_not_admitted_by_the_closed_reference(self):
        self.pose = (*self.pose[:-1], -10.0)
        self.controller.target_native_rad = {"gripper": math.radians(-4.019)}
        with self.assertRaises(SupportRequired):
            self.controller.finish(self.client)
        self.assertEqual(self.calls, [])
        self.assertIn("-10.000°", self.events_by_name("openpi_fault_position_unverified")[0]["error"])

    def test_parked_gripper_timeout_does_not_end_arm_hold_or_retry_home_automatically(self):
        self.pose = (*self.pose[:-1], -2.777)
        self.controller.target_native_rad = {"gripper": math.radians(-4.019)}
        gripper = self.robot.motors["gripper"]
        read = gripper.robstride_get_param_f32_host_id
        gripper_read_times = []

        def intermittent_read(*args, **kwargs):
            gripper_read_times.append(self.clock.now)
            if 1.1 < self.clock.now < 2.1:
                raise TimeoutError("J7 late")
            return read(*args, **kwargs)

        gripper.robstride_get_param_f32_host_id = intermittent_read
        first_request = False
        second_request = False
        sends_at_block = None

        def operator_requests():
            nonlocal first_request, second_request, sends_at_block
            if self.clock.now >= 1.6 and not first_request:
                first_request = True
                self.assertTrue(self.events_by_name("openpi_fault_position_verified"))
                self.assertEqual(len(gripper_read_times), 1)
                sends_at_block = len(self.calls)
                self.controller.request_home()
            if self.clock.now >= 2.2 and not second_request:
                second_request = True
                self.assertEqual(len(self.events_by_name("openpi_fault_return_blocked")), 1)
                self.assertGreater(len(self.calls), sends_at_block)
                self.assertFalse(self.events_by_name("native_home_started"))
                self.controller.request_home()

        self.clock.on_sleep = operator_requests
        self.controller.finish(self.client)
        self.assertEqual(len(gripper_read_times), 3)
        self.assertTrue(all("gripper.pos" not in action for name, action in self.calls if name == "send"))
        self.assertTrue(self.controller.released)
        self.assertFalse(self.events_by_name("openpi_fault_position_unverified"))

    def test_failed_native_writer_retains_ownership_without_retries(self):
        with patch.object(self.robot, "send_action", side_effect=OSError("write failed")) as send:
            with self.assertRaises(SupportRequired):
                self.controller.finish(self.client)
        self.assertEqual(send.call_count, 1)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.controller.released)

    def test_drive_evidence_only_taps_existing_cached_reads(self):
        from motorbridge.core import Motor
        from motorbridge.models import MotorState

        old = self.robot.motors[JOINTS[0]]
        motor = Motor.__new__(Motor)  # no SDK constructor or handle
        vars(motor).update(vars(old))
        read_count = 0

        def get_state():
            nonlocal read_count
            read_count += 1
            return MotorState(1, 253, 2, 0.0, 0.0, float("nan"), 46.5, 0.0)

        motor.get_state = get_state
        self.robot.motors[JOINTS[0]] = motor

        def send_and_read_cache(action):
            motor.get_state()
            return self.send_action(action)

        self.robot.send_action = send_and_read_cache
        self.clock.on_sleep = lambda: self.controller.request_home() if self.clock.now >= 1.6 else None
        self.controller.finish(self.client)
        self.assertIs(motor.get_state, get_state)
        self.assertEqual(read_count, sum(name == "send" for name, _ in self.calls))
        reports = [event["drive_status_cache"] for event in self.events if "drive_status_cache" in event]
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["freshness"], "unknown")
        self.assertEqual(reports[0]["joints"], {JOINTS[0]: {"t_mos": 46.5, "status_code": 2}})
    def test_native_thermal_interrupt_retains_owner_without_more_writes(self):
        with patch.object(self.robot, "send_action", side_effect=KeyboardInterrupt("Overheat detected")) as send:
            with self.assertRaises(SupportRequired):
                self.controller.finish(self.client)
        self.assertEqual(send.call_count, 1)
        self.assertEqual(self.calls, [])
        self.assertIn("Overheat", self.events_by_name("openpi_fault_position_unverified")[0]["error"])

    def test_explicit_hold_cancels_a_pending_operator_return(self):
        cancelled = False

        def check_operator_requests():
            nonlocal cancelled
            if self.clock.now >= 1.65 and not cancelled:
                self.controller.request_home()
                self.controller.request_hold("operator hold remains active")
                cancelled = True
            if self.clock.now >= 1.85:
                self.assertTrue(cancelled)
                self.assertFalse(any(name == "native_return" for name, _ in self.calls))
                self.controller.request_home()

        self.clock.on_sleep = check_operator_requests
        self.controller.finish(self.client)
        self.assertEqual([name for name, _ in self.calls[-3:]], ["native_return", "verify_native_zero", "release"])

    def test_failed_native_zero_verification_keeps_torque_and_ownership(self):
        def fail_verification(*args, **kwargs):
            raise RuntimeError("Fresh zero feedback did not settle")

        self.controller.verify = fail_verification
        self.clock.on_sleep = lambda: self.controller.request_home() if self.clock.now >= 1.6 else None
        with self.assertRaises(SupportRequired):
            self.controller.finish(self.client)
        self.assertTrue(self.events_by_name("openpi_fault_position_unverified"))
        self.assertFalse(self.events_by_name("native_home_feedback_verified"))
        self.assertFalse(self.controller.released)
        self.assertEqual(self.calls[-1][0], "native_return")

    def test_partial_release_never_starts_a_second_writer_or_reenables(self):
        self.client._transport_failure = ""

        def partial_release(robot):
            self.assertTrue(self.controller._release_started)
            raise OSError("partial torque disable")

        self.setup_controller(partial_release)
        self.controller.request_home()
        with self.assertRaises(SupportRequired):
            self.controller.finish(self.client)
        self.assertEqual(self.reads, 0)
        self.assertEqual([name for name, _ in self.calls], ["return"])
        self.assertFalse(self.controller.released)
        self.assertTrue(self.events_by_name("openpi_fault_position_unverified")[0]["ownership_retained"])

    def test_measured_drift_makes_position_hold_unverified(self):
        origin = self.pose

        def drift():
            if self.clock.now > 1.15:
                self.pose = (origin[0] + 3.0, *origin[1:])

        self.clock.on_sleep = drift
        with self.assertRaises(SupportRequired):
            self.controller.finish(self.client)
        self.assertTrue(all(name == "send" for name, _ in self.calls))
        self.assertFalse(self.events_by_name("openpi_fault_position_verified"))
        self.assertIn("drift", self.events_by_name("openpi_fault_position_unverified")[0]["error"])

    def test_healthy_operator_stop_preserves_verified_return_before_release(self):
        self.client._transport_failure = ""
        self.controller.request_home()
        self.controller.finish(self.client)
        self.assertEqual([name for name, _ in self.calls], ["return", "release"])
        self.assertFalse(self.events_by_name("openpi_fault_hold_started"))
        self.assertTrue(self.controller.released)


if __name__ == "__main__":
    unittest.main()
