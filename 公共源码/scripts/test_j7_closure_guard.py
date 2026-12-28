import math
import unittest

from j7_closure_guard import ClosureGuard, GuardConfig


class ClosureGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = ClosureGuard()
        self.old = dict.fromkeys(range(11, 34), 80.0)
        self.open_plan = dict.fromkeys(range(11, 34), 120.0)

    def observe(self, now_s, source_step, targets, **overrides):
        fields = dict(now_s=now_s, source_step=source_step, source_age_s=0.20,
                      dispatched_step=10, last_sent_deg=100.0, closing_dispatched=True,
                      previous_targets=self.old, previous_source_age_s=0.30,
                      proposed_targets=targets, feedback_verified=True)
        return self.guard.observe_chunk(**(fields | overrides))

    def arm(self, **overrides):
        self.assertEqual(self.observe(1.0, 1, self.old), "close_support")
        self.assertEqual(self.observe(1.1, 2, self.old), "close_support")
        return self.observe(1.2, 3, self.open_plan, **overrides)

    def choose(self, now_s, **overrides):
        fields = dict(now_s=now_s, step=11, dispatched_step=10, requested_deg=120.0,
                      feedback_verified=True)
        return self.guard.select(**(fields | overrides))

    def test_two_independent_observations_and_an_actual_closing_dispatch_are_required(self):
        self.assertEqual(self.observe(1.0, 1, self.old), "close_support")
        self.assertEqual(self.observe(1.1, 1, self.old), "repeated_or_out_of_order")
        self.assertEqual(self.observe(1.2, 2, self.open_plan), "pass_through")
        self.guard.cancel()
        self.assertEqual(self.arm(closing_dispatched=False), "pass_through")
        self.assertEqual(self.choose(1.21).target_deg, 120.0)

    def test_delay_and_stale_observations_never_count_as_recent_closing_evidence(self):
        self.observe(1.0, 1, self.old)
        self.observe(2.0, 2, self.old)
        self.assertEqual(self.observe(2.1, 3, self.open_plan), "pass_through")
        self.guard.cancel()
        self.assertEqual(self.arm(source_age_s=0.651), "observation_too_old")
        self.assertEqual(self.choose(1.21).target_deg, 120.0)

    def test_overlays_only_existing_future_slots_and_keeps_a_stronger_close(self):
        original = self.open_plan.copy()
        self.assertEqual(self.arm(), "protection_started")
        self.assertEqual(self.choose(1.21).target_deg, 80.0)
        self.assertEqual(self.choose(1.22, requested_deg=70.0).target_deg, 70.0)
        self.assertEqual(self.choose(1.23, step=34).target_deg, 120.0)
        self.assertEqual(self.choose(1.24, step=11, dispatched_step=11).target_deg, 120.0)
        self.assertEqual(self.open_plan, original)

    def test_shared_future_prefix_must_be_contiguous_and_inside_native_limits(self):
        self.old[12] = 278.0
        self.assertEqual(self.arm(), "protection_started")
        self.assertEqual(self.choose(1.21, step=11).target_deg, 80.0)
        self.assertEqual(self.choose(1.22, step=12).target_deg, 120.0)
        self.assertEqual(self.choose(1.23, step=13).target_deg, 120.0)
        self.assertLessEqual(self.choose(1.23).deadline_s, 1.2 + 1 / 30)

    def test_deadline_is_fixed_and_expires_without_another_chunk(self):
        self.assertEqual(self.arm(), "protection_started")
        deadline = self.choose(1.21).deadline_s
        self.assertAlmostEqual(deadline, 1.65)
        self.assertEqual(self.observe(1.3, 3, self.open_plan), "repeated_or_out_of_order")
        self.assertEqual(self.choose(1.31).deadline_s, deadline)
        expired = self.choose(deadline)
        self.assertEqual((expired.target_deg, expired.reason), (120.0, "expired"))
        self.assertIsNone(expired.deadline_s)

    def test_original_observation_and_end_of_overlap_bound_deadline(self):
        self.assertEqual(self.arm(previous_source_age_s=1.2), "protection_started")
        self.assertAlmostEqual(self.choose(1.21).deadline_s, 1.25)
        self.guard.cancel()
        self.assertEqual(self.arm(previous_source_age_s=1.251), "previous_source_too_old")
        self.assertEqual(self.choose(1.21).target_deg, 120.0)

    def test_two_distinct_opening_chunks_clear_a_live_overlay(self):
        self.assertEqual(self.arm(), "protection_started")
        self.assertEqual(self.observe(1.23, 3, self.open_plan), "repeated_or_out_of_order")
        self.assertEqual(self.choose(1.24).target_deg, 80.0)
        self.assertEqual(self.observe(1.25, 4, self.open_plan, closing_dispatched=False), "release_confirmed")
        self.assertEqual(self.choose(1.26).target_deg, 120.0)

    def test_missing_feedback_or_session_boundary_clears_evidence_and_never_opens(self):
        self.assertEqual(self.arm(feedback_verified=False), "feedback_unverified")
        self.guard.cancel()
        self.assertEqual(self.arm(feedback_verified=1), "feedback_unverified")
        self.guard.cancel()
        self.assertEqual(self.arm(), "protection_started")
        denied = self.choose(1.21, feedback_verified=False, requested_deg=105.0)
        self.assertEqual((denied.target_deg, denied.reason), (105.0, "feedback_unverified"))
        self.assertEqual(self.choose(1.22).target_deg, 120.0)
        self.guard.cancel()
        self.assertEqual(self.arm(), "protection_started")
        self.guard.cancel()
        self.assertEqual(self.choose(2.1, requested_deg=90.0).target_deg, 90.0)

    def test_three_closing_points_with_a_missing_step_do_not_count_as_consecutive(self):
        disjoint = dict.fromkeys([11, 13, 14, 16, 17], 80.0)
        self.assertEqual(self.observe(1.0, 1, disjoint), "pass_through")
        self.assertEqual(self.observe(1.1, 2, disjoint), "pass_through")
        self.assertEqual(self.observe(1.2, 3, self.open_plan), "pass_through")
        self.assertEqual(self.choose(1.21).target_deg, 120.0)

    def test_invalid_clock_clears_overlay_and_invalid_plans_are_not_masked(self):
        self.assertEqual(self.arm(), "protection_started")
        result = self.choose(1.21, requested_deg=math.nan)
        self.assertTrue(math.isnan(result.target_deg))
        self.assertEqual(self.choose(1.19).reason, "invalid_clock")
        self.assertEqual(self.choose(1.22).target_deg, 120.0)

    def test_expired_protection_cannot_rearm_until_verified_release(self):
        self.assertEqual(self.arm(), "protection_started")
        self.choose(1.70)
        for source_step, when in ((4, 1.71), (5, 1.81)):
            self.observe(when, source_step, self.old)
        self.assertEqual(self.observe(1.91, 6, self.open_plan), "pass_through")
        self.assertEqual(self.observe(1.96, 7, self.open_plan, closing_dispatched=False), "release_confirmed")
        for source_step, when in ((8, 2.01), (9, 2.11)):
            self.observe(when, source_step, self.old)
        self.assertEqual(self.observe(2.21, 10, self.open_plan), "protection_started")

    def test_bad_configuration_cannot_extend_reviewed_deadline(self):
        for fields in ({"hold_s": 0.61}, {"hold_s": math.inf}, {"protected_source_max_age_s": 1.3}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                GuardConfig(**fields)


if __name__ == "__main__":
    unittest.main()
