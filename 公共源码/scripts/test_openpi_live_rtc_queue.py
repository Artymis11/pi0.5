"""Regressions for RTC history admission without a robot or policy service."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

import numpy as np

from openpi_live_rtc_queue import LiveRTCTimeline, _AcceptedTarget, _RTCTrajectory


def trajectory():
    return SimpleNamespace(
        _reference_lock=RLock(), _blocked=False, _dispatched_timestep=39,
        _current=None, _next=SimpleNamespace(timestep=40), _last_sample=None,
        _pending=[SimpleNamespace(timestep=step) for step in range(41, 71)],
        push_many=Mock(),
    )


def packet(timeline, step, captured, normalized, *, conditioned=True, frozen_prefix_count=0):
    timeline.register_reply(step, captured, normalized, conditioned, frozen_prefix_count=frozen_prefix_count)
    actions = []
    for index, row in enumerate(normalized):
        action = Mock()
        action.get_timestep.return_value = step + index
        action.get_timestamp.return_value = captured + index / 30
        action.get_action.return_value = row[:7]
        actions.append(action)
    return actions


def native_updates(base):
    base.merge_fn = lambda old, new: 0.3 * old + 0.7 * new
    base._last_incoming = {}
    base.execution_snapshot = lambda: {}

    def push_many(actions, *, now):
        slots = {target.timestep: target for target in base._pending}
        merged = 0
        for action in actions:
            timestep = action.get_timestep()
            values = action.get_action()
            old = slots.get(timestep)
            if old is not None:
                if base.merge_fn is not None:
                    values = base.merge_fn(old.action, values)
                merged += 1
            slots[timestep] = SimpleNamespace(timestep=timestep, action=values)
        base._pending = [slots[key] for key in sorted(slots)]
        return {"received": len(actions), "merged": merged, "stale": 0}

    base.push_many.side_effect = push_many


class LiveRTCAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.base = trajectory()
        self.timeline = LiveRTCTimeline(self.base, "trial")
        self.timeline._accepted = {
            step: _AcceptedTarget(np.full(32, step, dtype=np.float32), 98.1)
            for step in range(38, 71)
        }
        clock = patch("openpi_live_rtc_queue.time.time", return_value=100.0)
        clock.start()
        self.addCleanup(clock.stop)

    def test_fresh_request_can_condition_on_older_accepted_trajectory(self):
        rows, delay = self.timeline.prefix_for_observation(38, 99.8)
        np.testing.assert_array_equal(rows[:, 0], np.arange(38, 71, dtype=np.float32))
        self.assertEqual(delay, 18)
        self.assertGreater(self.timeline._last_prefix["rtc_prefix_decision_oldest_reference_age_s"], 1.25)

    def test_expired_request_and_unqueued_future_are_ineligible(self):
        self.assertIsNone(self.timeline.prefix_for_observation(38, 98.7))
        self.assertEqual(self.timeline._last_prefix["rtc_prefix_decision_status"], "expired_observation")
        self.base._pending = [row for row in self.base._pending if row.timestep != 42]
        self.assertIsNone(self.timeline.prefix_for_observation(38, 99.8))
        self.assertEqual(self.timeline._last_prefix["rtc_prefix_decision_contiguous_steps"], 4)

    def test_trained_rtc_accepts_exact_compiled_prefix_and_falls_back_over_delay_cap(self):
        trained = LiveRTCTimeline(self.base, "trial", trained_max_delay=24)
        trained._accepted = dict(self.timeline._accepted)
        self.base._pending = [row for row in self.base._pending if row.timestep < 56]
        rows, delay = trained.prefix_for_observation(38, 99.8)
        self.assertEqual((len(rows), delay), (18, 18))
        trained._committed_delays.append(25)
        self.assertIsNone(trained.prefix_for_observation(38, 99.8))
        self.assertEqual(trained._last_prefix["rtc_prefix_decision_status"], "delay_exceeds_training_range")

    def test_expired_reply_and_pre_reset_packet_cannot_enter_native_queue(self):
        wrapper = _RTCTrajectory(self.base, "trial")
        timeline = wrapper.timeline

        stale = {"received": 50, "stale": 50, "merged": 0}
        normalized = np.zeros((50, 32), dtype=np.float32)
        self.assertEqual(wrapper.push_many(packet(timeline, 38, 98.7, normalized), now=0.0), stale)
        self.assertEqual(timeline.wait_for_admission(38, 98.7, 0), "discarded")
        prepared = wrapper.prepare_chunk(packet(timeline, 38, 99.8, normalized))
        timeline.reset()
        self.assertEqual(wrapper.push_many(prepared, now=0.0), stale)
        self.assertEqual(timeline.wait_for_admission(38, 99.8, 0), "reset")
        self.assertEqual(_RTCTrajectory(self.base, "next-trial").push_many(prepared, now=0.0), stale)
        self.base.push_many.assert_not_called()

    def test_replenishing_a_drained_queue_signals_recovery_without_overlap(self):
        self.base._pending.clear()
        native_updates(self.base)
        wrapper = _RTCTrajectory(self.base, "trial", trained_max_delay=24)
        timeline = wrapper.timeline
        timeline.on_action_admitted = Mock()
        normalized = np.zeros((50, 32), dtype=np.float32)

        stats = wrapper.push_many(packet(timeline, 41, 99.8, normalized, conditioned=False), now=0.0)
        self.assertEqual(stats["merged"], 0)
        self.assertEqual(len(self.base._pending), 50)
        timeline.on_action_admitted.assert_called_once_with(99.8, ANY)

        timeline.on_action_admitted.reset_mock()
        timeline.action_admission_allowed = lambda _capture, _admission_started: False
        self.base.push_many.reset_mock()
        wrapper.push_many(packet(timeline, 91, 99.9, normalized, conditioned=False), now=0.0)
        self.assertEqual(timeline.wait_for_admission(91, 99.9, 0), "discarded")
        self.base.push_many.assert_not_called()
        timeline.on_action_admitted.assert_not_called()

    def test_registration_and_ack_wait_do_not_require_the_trajectory_lock(self):
        normalized = np.zeros((50, 32), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.base._reference_lock:
                registration = pool.submit(self.timeline.register_reply, 38, 99.8, normalized, False)
                registration.result(timeout=1)
                wait = pool.submit(self.timeline.wait_for_admission, 38, 99.8, 0.02)
                self.assertEqual(wait.result(timeout=1), "timeout")

    def test_reset_releases_active_wait_before_packet_is_registered(self):
        entered = Event()
        original_wait = self.timeline._admission.wait_for

        def wait_for(*args, **kwargs):
            entered.set()
            return original_wait(*args, **kwargs)

        with patch.object(self.timeline._admission, "wait_for", side_effect=wait_for):
            with ThreadPoolExecutor(max_workers=1) as pool:
                wait = pool.submit(self.timeline.wait_for_admission, 38, 99.8, 2)
                self.assertTrue(entered.wait(timeout=1))
                self.timeline.reset()
                self.assertEqual(wait.result(timeout=1), "reset")

    def test_packet_filtered_entirely_by_native_receiver_resolves_ack(self):
        wrapper = _RTCTrajectory(self.base, "trial", trained_max_delay=24)
        wrapper.prepare_chunk(packet(wrapper.timeline, 38, 99.8, np.zeros((50, 32), dtype=np.float32),
                                     conditioned=False))
        self.assertEqual(wrapper.timeline.wait_for_admission(38, 99.8, 0), "timeout")
        wrapper.push_many([], now=0.0)
        self.assertEqual(wrapper.timeline.wait_for_admission(38, 99.8, 0), "discarded")
        self.assertEqual(wrapper.timeline._last_merge["rtc_admission_reason"], "no_future_slots")
        self.base.push_many.assert_not_called()

    def test_trained_conditioned_reply_must_carry_exact_frozen_count(self):
        wrapper = _RTCTrajectory(self.base, "trial", trained_max_delay=24)
        normalized = np.zeros((50, 32), dtype=np.float32)
        for conditioned, count in ((True, 0), (True, 25), (False, 1)):
            with self.subTest(conditioned=conditioned, count=count):
                with self.assertRaisesRegex(ValueError, "frozen prefix length"):
                    wrapper.timeline.register_reply(38, 99.8, normalized, conditioned, frozen_prefix_count=count)

    def test_112_reply_cannot_restore_pending_prefix_after_fallback_98_merge(self):
        base = self.base
        native_updates(base)
        wrapper = _RTCTrajectory(base, "trial", trained_max_delay=24)
        timeline = wrapper.timeline
        base._dispatched_timestep = 114
        base._next = SimpleNamespace(timestep=115)
        old_target = np.zeros(32, dtype=np.float32)
        old_target[1:3] = (19.325018, 8.30784)
        timeline._accepted = {step: _AcceptedTarget(old_target.copy(), 98.9) for step in range(112, 134)}
        base._pending = [SimpleNamespace(timestep=step, action=old_target[:7].copy()) for step in range(116, 134)]
        timeline._committed_delays.append(21)
        frozen, count = timeline.prefix_for_observation(112, 99.8)
        self.assertEqual(count, 21)
        response = np.tile(old_target, (50, 1))
        response[:count] = frozen[:count]
        response[count, 1:3] = (25.343349, 12.290889)

        stock_reply = np.zeros((50, 32), dtype=np.float32)
        stock_reply[:, 1:3] = (103.543571, 64.556343)
        wrapper.push_many(packet(timeline, 98, 99.7, stock_reply, conditioned=False), now=0.0)
        self.assertEqual(timeline.wait_for_admission(98, 99.7, 0), "admitted")
        base._dispatched_timestep = 125
        base._next = SimpleNamespace(timestep=126)
        base._pending = [target for target in base._pending if target.timestep > 126]
        pending_before = list(base._pending)
        np.testing.assert_allclose(timeline._accepted[127].raw[1:3], (78.278005, 47.681793), rtol=1e-6)

        candidate = packet(timeline, 112, 99.8, response, frozen_prefix_count=count)
        self.assertEqual(wrapper.push_many(candidate, now=0.1), {"received": 50, "stale": 50, "merged": 0})
        self.assertEqual(timeline.wait_for_admission(112, 99.8, 0), "discarded")
        self.assertEqual(base._pending, pending_before)
        base.push_many.assert_called_once()
        self.assertEqual(timeline._last_merge["rtc_admission_reason"], "pending_prefix_mismatch")
        self.assertEqual(timeline._last_merge["rtc_pending_prefix_mismatch_step"], 127)
        self.assertEqual(timeline._last_merge["rtc_first_generated_executable_step"], 133)

    def test_matching_frozen_rows_preserve_pending_targets_and_admit_new_suffix(self):
        base = self.base
        native_updates(base)
        wrapper = _RTCTrajectory(base, "trial", trained_max_delay=24)
        timeline = wrapper.timeline
        normalized = np.zeros((50, 32), dtype=np.float32)
        for step in range(41, 71):
            timeline._accepted[step] = _AcceptedTarget(np.zeros(32, dtype=np.float32), 98.7)
        old_pending = base._pending[0]
        old_model_row = timeline._accepted[41]
        normalized[6, 1] = 1.5
        normalized[6, 6] = 2.5
        normalized[6, 31] = 1000

        result = wrapper.push_many(packet(timeline, 38, 99.8, normalized, frozen_prefix_count=6), now=0.0)
        self.assertEqual(result["received"], 50)
        self.assertEqual(result["stale"], 6)
        self.assertIs(base._pending[0], old_pending)
        self.assertIs(timeline._accepted[41], old_model_row)
        self.assertEqual(timeline._accepted[44].raw[1], 1.5)
        self.assertEqual(timeline.wait_for_admission(38, 99.8, 0), "admitted")
        self.assertEqual(timeline._last_merge["rtc_preserved_frozen_pending_steps"], 3)
        self.assertEqual(timeline._last_merge["rtc_first_generated_same_step_arm6_max_abs_normalized_delta"], 1.5)
        self.assertEqual(timeline._last_merge["rtc_first_generated_same_step_j7_abs_normalized_delta"], 2.5)



class RTCDispatchClockTests(unittest.TestCase):
    def test_long_send_reanchors_only_the_trained_rtc_transition_budget(self):
        for trained_max_delay, send_s, expected in (
            (24, 0.690, 100.690), (24, 0.004, 100.0), (None, 0.690, 100.0),
        ):
            with self.subTest(trained=trained_max_delay, send_s=send_s):
                base = trajectory()
                base.output_hz = 60
                base._arm_transition_rate_deg_s = 165
                base._committed_sample_at = 100.0
                base._dispatched_at = 100.0 + send_s
                base.step = Mock(side_effect=lambda *, now: base._committed_sample_at)
                wrapper = _RTCTrajectory(base, "trial", trained_max_delay=trained_max_delay)
                now = base._dispatched_at + 0.025
                self.assertAlmostEqual(wrapper.step(now=now), expected)
                base.step.assert_called_once_with(now=now)


if __name__ == "__main__":
    unittest.main()
