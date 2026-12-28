from types import SimpleNamespace
import unittest

from j7_directional_rate import BASELINE, CLOSE45_OPEN30, J7, trial_gripper_rate


class StockClient:
    def __init__(self):
        self._sampled_timestep = 1
        self._action_output_hz = 60.0
        self._native_rs_gripper_speed_deg_s = 30.0
        self._native_rs_gripper_prev_action_deg = 25.0
        self.robot = SimpleNamespace(config=SimpleNamespace(joint_directions={"gripper": 6.0}))
        self.stock_calls = 0

    def _apply_native_rs_gripper_speed_limit(self, action):
        self.stock_calls += 1
        return action


def original_factory():
    return StockClient


class DirectionalRateTests(unittest.TestCase):
    def setUp(self):
        self.adapter = SimpleNamespace(image_client_class=original_factory)

    def test_only_explicit_candidate_changes_the_client(self):
        with trial_gripper_rate(self.adapter, BASELINE):
            self.assertIs(self.adapter.image_client_class(), StockClient)
        with trial_gripper_rate(self.adapter, CLOSE45_OPEN30):
            self.assertTrue(issubclass(self.adapter.image_client_class(), StockClient))
            self.assertIsNot(self.adapter.image_client_class(), StockClient)
        self.assertIs(self.adapter.image_client_class, original_factory)

    def test_closing_takes_one_bounded_step_and_preserves_input_and_other_axes(self):
        action = {J7: 10.0, "shoulder_pan.pos": 27.0, "wrist_roll.pos": -1.0}
        with trial_gripper_rate(self.adapter, CLOSE45_OPEN30):
            actor = self.adapter.image_client_class()()
            result = actor._apply_native_rs_gripper_speed_limit(action)
            self.assertEqual(result, {**action, J7: 24.875})
            self.assertEqual(action[J7], 10.0)
            self.assertEqual(actor._native_rs_gripper_prev_action_deg, 24.875)
            self.assertEqual(actor._native_rs_gripper_speed_deg_s, 30.0)
            reached = {**action, J7: 24.8}
            self.assertIs(actor._apply_native_rs_gripper_speed_limit(reached), reached)
            self.assertEqual(actor._native_rs_gripper_prev_action_deg, 24.8)
            self.assertEqual(actor.stock_calls, 0)

    def test_opening_startup_missing_anchor_and_other_calibration_use_stock_path(self):
        cases = (
            ({J7: 34.0}, {}),
            ({J7: 10.0}, {"_sampled_timestep": -1}),
            ({J7: 10.0}, {"_native_rs_gripper_prev_action_deg": None}),
            ({J7: 10.0}, {"_action_output_hz": 50.0}),
            ({J7: 10.0}, {"_native_rs_gripper_speed_deg_s": 20.0}),
            ({"wrist_roll.pos": 1.0}, {}),
        )
        with trial_gripper_rate(self.adapter, CLOSE45_OPEN30):
            for action, overrides in cases:
                with self.subTest(action=action, overrides=overrides):
                    actor = self.adapter.image_client_class()()
                    vars(actor).update(overrides)
                    self.assertIs(actor._apply_native_rs_gripper_speed_limit(action), action)
                    self.assertEqual(actor.stock_calls, 1)
            actor = self.adapter.image_client_class()()
            actor.robot.config.joint_directions["gripper"] = -6.0
            action = {J7: 10.0}
            self.assertIs(actor._apply_native_rs_gripper_speed_limit(action), action)
            self.assertEqual(actor.stock_calls, 1)

    def test_factory_restores_on_error_and_candidate_rejects_nonfinite_input(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            with trial_gripper_rate(self.adapter, CLOSE45_OPEN30):
                self.adapter.image_client_class()()._apply_native_rs_gripper_speed_limit({J7: float("nan")})
        self.assertIs(self.adapter.image_client_class, original_factory)


if __name__ == "__main__":
    unittest.main()
