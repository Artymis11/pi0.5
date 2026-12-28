"""Keep an OpenPI model-space continuation beside the existing ACT trajectory."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import math
from statistics import median
from threading import Condition, local
import time

import numpy as np


SOURCE_HZ = 30
OUTPUT_HZ = 60
HORIZON = 50
MODEL_DIM = 32
OVERLAP_MARGIN_STEPS = 8
INITIAL_REFILL_S = 1.0
INITIAL_DELAY_STEPS = 18
MAX_OBSERVATION_AGE_S = 1.25


@dataclass(frozen=True)
class _Reply:
    epoch: object
    step: int
    captured: float
    normalized: np.ndarray
    conditioned: bool
    frozen_prefix_count: int


@dataclass(frozen=True)
class _QueuedAction:
    action: object
    reply: _Reply

    def get_timestep(self):
        return self.action.get_timestep()

    def get_timestamp(self):
        return self.action.get_timestamp()

    def get_action(self):
        return self.action.get_action()


@dataclass(frozen=True)
class _AcceptedTarget:
    raw: np.ndarray
    captured: float


class LiveRTCTimeline:
    """Expose only replies actually accepted by the local execution trajectory."""

    def __init__(self, trajectory, episode_id, *, trained_max_delay=None):
        self.episode_id = episode_id
        self.trained_max_delay = trained_max_delay
        self._trajectory = trajectory
        self._lock = trajectory._reference_lock
        # A queue update may hold the trajectory lock longer than the sender's ACK budget.
        # Mutators acquire locks in trajectory -> admission order; waiters only use admission.
        self._admission = Condition()
        self._awaiting = {}
        self._epoch = object()
        self._registered = {}
        self._completed = {}
        self._accepted = {}
        self._turnaround_s = deque(maxlen=32)
        self._committed_delays = deque(maxlen=32)
        self._last_merge = None
        self._last_prefix = None
        self.action_admission_lock = nullcontext()
        self.on_action_admitted = None
        self.action_admission_allowed = None

    def reset(self):
        with self._lock:
            self._accepted.clear()
            self._turnaround_s.clear()
            self._committed_delays.clear()
            self._last_merge = None
            self._last_prefix = None
            with self._admission:
                self._epoch = object()
                self._registered.clear()
                self._completed.update(dict.fromkeys(self._awaiting, "reset"))
                self._awaiting.clear()
                self._trim_completed()
                self._admission.notify_all()

    def register_reply(self, step, captured, normalized, conditioned, *, frozen_prefix_count=0):
        if (type(step) is not int or step < 0 or not math.isfinite(captured)
                or type(conditioned) is not bool or not isinstance(normalized, np.ndarray)
                or normalized.shape != (HORIZON, MODEL_DIM) or normalized.dtype != np.float32
                or not np.isfinite(normalized).all()):
            raise ValueError("Invalid RTC reply identity or normalized action sequence.")
        minimum = int(conditioned and self.trained_max_delay is not None)
        maximum = min(self.trained_max_delay, HORIZON) if minimum else 0
        if type(frozen_prefix_count) is not int or not minimum <= frozen_prefix_count <= maximum:
            raise ValueError("The RTC reply must carry the exact trained frozen prefix length.")
        raw = normalized.copy()
        with self._admission:
            # Keep a short mailbox. An RPC registered here is not a queued or
            # committed target until the native receiver consumes its packet.
            key = step, captured
            self._registered[key] = _Reply(
                self._epoch, step, captured, raw, conditioned, frozen_prefix_count,
            )
            self._completed.pop(key, None)
            self._awaiting[key] = None
            if len(self._registered) > 4:
                oldest = next(iter(self._registered))
                del self._registered[oldest]
                self._finish_reply(oldest, "discarded")

    def _trim_completed(self):
        # The sender waits only on its immediately preceding reply.
        while len(self._completed) > 8:
            del self._completed[next(iter(self._completed))]

    def _finish_reply(self, key, status):
        with self._admission:
            self._awaiting.pop(key, None)
            if key not in self._completed:
                self._completed[key] = status
                self._trim_completed()
                self._admission.notify_all()

    def mark_discarded(self, step, captured):
        with self._admission:
            key = step, captured
            self._registered.pop(key, None)
            self._finish_reply(key, "discarded")

    def wait_for_admission(self, step, captured, timeout_s):
        """Wait only for local queue completion, independently of the trajectory lock."""
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("RTC admission timeout must be finite and nonnegative.")
        with self._admission:
            key = step, captured
            epoch = self._epoch
            self._admission.wait_for(lambda: key in self._completed or self._epoch is not epoch, timeout_s)
            return "reset" if self._epoch is not epoch else self._completed.get(key, "timeout")

    def prefix_for_observation(self, step, captured):
        if type(step) is not int or step < 0 or not math.isfinite(captured):
            raise ValueError("Invalid RTC prefix observation identity.")
        with self._lock:
            now = time.time()
            age = now - captured
            decision = {
                "rtc_prefix_decision_source_step": step,
                "rtc_prefix_decision_source_timestamp": captured,
                "rtc_prefix_decision_observation_age_s": age,
            }
            self._last_prefix = decision
            if not 0 <= age < MAX_OBSERVATION_AGE_S:
                decision["rtc_prefix_decision_status"] = "expired_observation"
                return None
            if self._trajectory._blocked:
                decision["rtc_prefix_decision_status"] = "trajectory_blocked"
                return None
            committed_through = self._committed_through()
            committed = max(0, committed_through - step + 1)
            estimated = (math.ceil(median(self._committed_delays))
                         if self._committed_delays else INITIAL_DELAY_STEPS)
            delay = max(committed, estimated)
            if self.trained_max_delay is not None and delay > self.trained_max_delay:
                decision.update(
                    rtc_prefix_decision_status="delay_exceeds_training_range",
                    rtc_prefix_decision_committed_through=committed_through,
                    rtc_prefix_decision_estimated_committed_steps=delay,
                )
                return None
            rows = []
            sources = []
            pending_slots = {target.timestep for target in self._trajectory._pending}
            # Old accepted rows condition a new inference. They do not admit
            # a command or extend its deadline. Past slots must be contiguous
            # in the episode history and future slots must still be queued.
            for slot in range(step, step + HORIZON):
                item = self._accepted.get(slot)
                if item is None or (slot > committed_through and slot not in pending_slots):
                    break
                rows.append(item.raw)
                sources.append(item.captured)
            eligible = (len(rows) > delay if self.trained_max_delay is None else 1 <= delay <= len(rows))
            decision.update(
                rtc_prefix_decision_status=("eligible" if eligible else "insufficient_contiguous_overlap"),
                rtc_prefix_decision_committed_through=committed_through,
                rtc_prefix_decision_estimated_committed_steps=delay,
                rtc_prefix_decision_contiguous_steps=len(rows),
                rtc_prefix_decision_oldest_reference_age_s=(now - min(sources) if sources else None),
            )
            return (np.stack(rows), delay) if eligible else None

    def _committed_through(self):
        trajectory = self._trajectory
        targets = (trajectory._current, trajectory._next, trajectory._last_sample)
        return max(trajectory._dispatched_timestep,
                   *(target.timestep if target is not None else -1 for target in targets))

    def _take_reply(self, actions):
        first = actions[0]
        step, captured = int(first.get_timestep()), float(first.get_timestamp())
        with self._admission:
            reply = self._registered.pop((step, captured), None)
        if reply is None or len(actions) != HORIZON or any(
            int(action.get_timestep()) != step + index
            or float(action.get_timestamp()) != captured + index / SOURCE_HZ
            for index, action in enumerate(actions)
        ):
            if reply is not None:
                self.mark_discarded(step, captured)
            raise ValueError("RTC action packet does not match a registered OpenPI reply.")
        return reply

    def _record_admission(self, reply, age, committed):
        if self._accepted:
            self._committed_delays.append(max(0, committed - reply.step + 1))
        self._turnaround_s.append(age)
        self._trajectory.low_water_s = max(
            INITIAL_REFILL_S, float(np.percentile(self._turnaround_s, 95)) + OVERLAP_MARGIN_STEPS / SOURCE_HZ,
        )

    def _publish_merge(self, reply, committed, status, reason, accepted=0, **diagnostics):
        conditioned_mode = "guided" if self.trained_max_delay is None else "trained"
        self._last_merge = {
            "rtc_source_step": reply.step,
            "rtc_source_timestamp": reply.captured,
            "rtc_committed_through": committed,
            "rtc_mode": conditioned_mode if reply.conditioned else "stock_fallback",
            "rtc_admission_status": status,
            "rtc_admission_reason": reason,
            "rtc_accepted_normalized_steps": accepted,
            "rtc_refill_s": self._trajectory.low_water_s,
            **diagnostics,
        }
        self._finish_reply((reply.step, reply.captured), status)

    def _trained_prefix_diagnostics(self, reply, committed, pending):
        frozen_end = reply.step + reply.frozen_prefix_count
        future_start = max(committed + 1, reply.step)
        copied_slots = range(future_start, frozen_end)
        first_generated = max(future_start, frozen_end)
        queued = self._accepted.get(first_generated) if first_generated in pending else None
        residual = None
        if queued is not None and first_generated < reply.step + HORIZON:
            incoming = reply.normalized[first_generated - reply.step]
            residual = np.abs(np.subtract(incoming, queued.raw, dtype=np.float64))
        diagnostics = {
            "rtc_frozen_prefix_steps": reply.frozen_prefix_count,
            "rtc_frozen_pending_prefix_steps": len(copied_slots),
            "rtc_first_generated_executable_step": first_generated,
            "rtc_first_generated_same_step_arm6_max_abs_normalized_delta": (
                float(residual[:6].max()) if residual is not None else None
            ),
            "rtc_first_generated_same_step_j7_abs_normalized_delta": (
                float(residual[6]) if residual is not None else None
            ),
        }
        for slot in copied_slots:
            queued = self._accepted.get(slot) if slot in pending else None
            frozen = reply.normalized[slot - reply.step]
            if queued is None or not np.array_equal(frozen, queued.raw):
                diagnostics["rtc_pending_prefix_mismatch_step"] = slot
                diagnostics["rtc_pending_prefix_mismatch_kind"] = (
                    "missing_accepted_target" if queued is None else "changed_accepted_target"
                )
                break
        return diagnostics


class _RTCTrajectory:
    """Process-local safety and timeline adapter around one ACT trajectory."""

    def __init__(self, trajectory, episode_id, *, trained_max_delay=None):
        self._trajectory = trajectory
        self.timeline = LiveRTCTimeline(trajectory, episode_id, trained_max_delay=trained_max_delay)
        self._receiver = local()
        with trajectory._reference_lock:
            trajectory.low_water_s = INITIAL_REFILL_S

    def __getattr__(self, name):
        return getattr(self._trajectory, name)

    @property
    def output_hz(self):
        return self._trajectory.output_hz

    @output_hz.setter
    def output_hz(self, value):
        self._trajectory.output_hz = value

    def prepare_chunk(self, actions):
        actions = list(actions)
        if not actions or isinstance(actions[0], _QueuedAction):
            return actions
        reply = self.timeline._take_reply(actions)
        # The native receiver can trim every row between prepare_chunk and push_many.
        self._receiver.prepared_reply = reply
        return [_QueuedAction(action, reply) for action in actions]

    def push_many(self, actions, *, now=None):
        prepared = self.prepare_chunk(actions)
        received = len(prepared)
        prepared_reply = getattr(self._receiver, "prepared_reply", None)
        self._receiver.prepared_reply = None
        base, timeline = self._trajectory, self.timeline
        with base._reference_lock, timeline.action_admission_lock:
            if not prepared:
                if prepared_reply is not None and prepared_reply.epoch is timeline._epoch:
                    timeline._publish_merge(prepared_reply, timeline._committed_through(),
                                            "discarded", "no_future_slots")
                return {"received": 0, "stale": 0, "merged": 0}
            reply = prepared[0].reply
            discarded = {"received": received, "stale": received, "merged": 0}
            if reply.epoch is not timeline._epoch:
                return discarded
            committed = timeline._committed_through()
            future = [item for item in prepared if item.get_timestep() > committed]
            if any(item.reply is not reply for item in prepared):
                reason = "mixed_reply_packet"
            elif base._blocked:
                reason = "trajectory_blocked"
            elif not 0 <= time.time() - reply.captured < MAX_OBSERVATION_AGE_S:
                reason = "expired_reply"
            elif not future:
                reason = "no_future_slots"
            else:
                reason = None
            if reason is not None:
                timeline._publish_merge(reply, committed, "discarded", reason)
                return discarded

            old_targets = {target.timestep: target for target in base._pending}
            diagnostics = {}
            if reply.frozen_prefix_count:
                diagnostics = timeline._trained_prefix_diagnostics(reply, committed, old_targets)
                if "rtc_pending_prefix_mismatch_step" in diagnostics:
                    timeline._publish_merge(reply, committed, "discarded", "pending_prefix_mismatch", **diagnostics)
                    return discarded
                # Copied rows describe the plan this reply expected. Keep the existing
                # pending commands and their source identities, even when the model rows match.
                frozen_end = reply.step + reply.frozen_prefix_count
                future = [item for item in future if item.get_timestep() >= frozen_end]
                diagnostics["rtc_preserved_frozen_pending_steps"] = diagnostics["rtc_frozen_pending_prefix_steps"]
            admission_started = time.monotonic()
            age = time.time() - reply.captured
            allowed = timeline.action_admission_allowed
            if not 0 <= age < MAX_OBSERVATION_AGE_S:
                timeline._publish_merge(reply, committed, "discarded", "expired_reply")
                return discarded
            if allowed is not None and not allowed(reply.captured, admission_started):
                timeline._publish_merge(reply, committed, "discarded", "transport_recovery_blocked")
                return discarded
            merge = base.merge_fn
            # RTC has already conditioned this result on the previous trajectory.
            # Fallback keeps the baseline overlap policy.
            if reply.conditioned:
                base.merge_fn = None
                for item in future:
                    # The last incoming tensor can equal this one even when
                    # the accepted endpoint still contains a baseline blend.
                    base._last_incoming.pop(item.get_timestep(), None)
            try:
                stats = base.push_many(future, now=now)
            finally:
                base.merge_fn = merge

            timeline._record_admission(reply, age, committed)
            new_targets = {target.timestep: target for target in base._pending}
            accepted = 0
            admitted = False
            for item in future:
                slot = item.get_timestep()
                previous = old_targets.get(slot)
                target = new_targets.get(slot)
                if target is None or target is previous:
                    continue  # The native queue dropped or deduplicated this row.
                admitted = True
                raw = reply.normalized[slot - reply.step]
                source = reply.captured
                if previous is not None and merge is not None and not reply.conditioned:
                    earlier = timeline._accepted.get(slot)
                    if earlier is None:
                        timeline._accepted.pop(slot, None)
                        continue  # Do not invent the latent counterpart of a mixed endpoint.
                    # The native overlap policy is affine in each coordinate.
                    # Apply that same weight in normalized OpenPI space.
                    import torch

                    raw = merge(torch.from_numpy(earlier.raw), torch.from_numpy(raw)).numpy()
                    source = min(source, earlier.captured)
                timeline._accepted[slot] = _AcceptedTarget(raw, source)
                accepted += 1
            timeline._accepted = {step: value for step, value in timeline._accepted.items()
                                  if step >= committed - HORIZON}
            if admitted and timeline.on_action_admitted is not None:
                timeline.on_action_admitted(reply.captured, admission_started)
            timeline._publish_merge(reply, committed, "admitted", "processed", accepted, **diagnostics)
            return {**stats, "received": received, "stale": stats["stale"] + received - len(future)}

    def step(self, *, now):
        base = self._trajectory
        if self.timeline.trained_max_delay is None or base._arm_transition_rate_deg_s is None:
            return base.step(now=now)
        with base._reference_lock:
            sampled_at = base._committed_sample_at
            dispatched_at = base._dispatched_at
            if (sampled_at is not None and dispatched_at is not None
                    and dispatched_at - sampled_at > 1.0 / base.output_hz):
                # A delayed send consumed the time between sampling and dispatch.
                # Do not give the next target that same time as motion budget.
                base._committed_sample_at = dispatched_at
            return base.step(now=now)

    def reset(self):
        base = self._trajectory
        with base._reference_lock:
            self.timeline.reset()
            base.low_water_s = INITIAL_REFILL_S
            return base.reset()

    def stop(self):
        base = self._trajectory
        with base._reference_lock:
            self.timeline.reset()
            return base.stop()

    def execution_snapshot(self):
        base = self._trajectory
        with base._reference_lock:
            return {**base.execution_snapshot(), **(self.timeline._last_merge or {}),
                    **(self.timeline._last_prefix or {})}


def install_openpi_live_rtc_queue(client, episode_id, *, trained_max_delay=None):
    """Install after each episode rebuild, before the receiver or actuator starts."""
    installed = client._runtime_trajectory
    if installed is not client._action_trajectory:
        raise ValueError("OpenPI RTC requires one shared ACT trajectory instance.")
    if isinstance(installed, _RTCTrajectory):
        if installed.timeline.episode_id == episode_id:
            if installed.timeline.trained_max_delay != trained_max_delay:
                raise ValueError("RTC mode cannot change within an active episode.")
            return installed.timeline
        installed = installed._trajectory
    if (not client._action_smoothing_enabled or client._atomic_action_chunk_mode
            or installed.source_hz != SOURCE_HZ or installed.output_hz != OUTPUT_HZ
            or installed._ensemble is not None or installed._reversal_guard is not None
            or installed._stale_overlap_cap is not None
            or installed._arm_handoff_time_constant_s is not None):
        raise ValueError("OpenPI RTC requires the original 30/60 Hz non-atomic ACT trajectory.")
    wrapper = _RTCTrajectory(installed, episode_id, trained_max_delay=trained_max_delay)
    client._runtime_trajectory = client._action_trajectory = wrapper
    client._openpi_rtc_timeline = wrapper.timeline
    return wrapper.timeline
