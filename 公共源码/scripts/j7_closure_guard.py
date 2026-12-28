"""Offline candidate for retaining an already-supported B601-RS J7 target.

Inputs and outputs are motor degrees. The caller owns the episode, the
dispatch cursor, and speed and position limiting. This module has no I/O.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GuardConfig:
    hold_s: float = 0.45
    threshold_deg: float = 10.0
    observation_max_age_s: float = 0.65
    protected_source_max_age_s: float = 1.25
    source_hz: float = 30.0

    def __post_init__(self):
        numbers = (self.hold_s, self.threshold_deg, self.observation_max_age_s,
                   self.protected_source_max_age_s, self.source_hz)
        if not all(math.isfinite(value) and value > 0 for value in numbers):
            raise ValueError("J7 guard parameters must be finite and positive.")
        if (self.hold_s > 0.60 or self.observation_max_age_s > self.protected_source_max_age_s
                or self.protected_source_max_age_s > 1.25 or self.threshold_deg >= 270.0):
            raise ValueError("J7 parameters exceed the reviewed offline envelope.")


@dataclass(frozen=True)
class GuardDecision:
    target_deg: float
    reason: str
    deadline_s: float | None = None


def _native_angle(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 270.0


def _valid_age(value: float | None, maximum: float) -> bool:
    return value is not None and math.isfinite(value) and 0.0 <= value <= maximum


def _supports_direction(steps, targets, anchor, threshold, direction):
    previous_step = None
    streak = 0
    for step in steps:
        value = targets[step]
        if not _native_angle(value) or direction * (value - anchor) < threshold:
            streak = 0
        else:
            streak = streak + 1 if previous_step == step - 1 else 1
            if streak == 3:
                return True
        previous_step = step
    return False


class ClosureGuard:
    """Apply a temporary overlay to future J7 slots in one episode.

    Feed events in monotonic order. For an operator stop, fault, or episode
    boundary, discard this state with cancel() before running the existing
    stop procedure. No method here emits, reorders, or inserts a motor command.
    """

    def __init__(self, config: GuardConfig = GuardConfig()):
        self.config = config
        self.cancel()

    def cancel(self) -> None:
        self._last_time_s = None
        self._last_source_step = -1
        self._last_source_time_s = None
        self._last_chunk_at_s = None
        self._closing_streak = self._opening_streak = 0
        self._spent = False
        self._clear_overlay()

    def _clear_overlay(self):
        self._overlay = {}
        self._deadline_s = None

    def _reset_evidence(self):
        self._closing_streak = self._opening_streak = 0
        self._clear_overlay()

    def _advance(self, now_s, dispatched_step, feedback_verified):
        if not math.isfinite(now_s) or (self._last_time_s is not None and now_s < self._last_time_s):
            self._reset_evidence()
            return "invalid_clock"
        self._last_time_s = now_s
        if feedback_verified is not True:
            self._reset_evidence()
            return "feedback_unverified"
        if self._deadline_s is not None:
            if now_s >= self._deadline_s:
                self._clear_overlay()
                return "expired"
            if dispatched_step >= max(self._overlay):
                self._clear_overlay()
                return "slots_consumed"
        return "pass_through"

    def observe_chunk(self, *, now_s: float, source_step: int, source_age_s: float,
                      dispatched_step: int, last_sent_deg: float, closing_dispatched: bool,
                      previous_targets: Mapping[int, float], previous_source_age_s: float | None,
                      proposed_targets: Mapping[int, float], feedback_verified: bool = False) -> str:
        """Review the next raw plan before merging, using the original source age."""
        status = self._advance(now_s, dispatched_step, feedback_verified)
        if status in {"invalid_clock", "feedback_unverified"}:
            return status
        config = self.config
        if not _native_angle(last_sent_deg):
            self._reset_evidence()
            return "invalid_dispatch_anchor"
        if not _valid_age(source_age_s, config.observation_max_age_s):
            self._closing_streak = self._opening_streak = 0
            return "observation_too_old"
        observed_at = now_s - source_age_s
        if source_step <= self._last_source_step or (
                self._last_source_time_s is not None and observed_at <= self._last_source_time_s):
            return "repeated_or_out_of_order"
        if self._last_chunk_at_s is not None and now_s - self._last_chunk_at_s > config.observation_max_age_s:
            self._closing_streak = self._opening_streak = 0
        self._last_source_step = source_step
        self._last_source_time_s = observed_at
        self._last_chunk_at_s = now_s

        future = sorted(step for step in proposed_targets if step > dispatched_step)
        near = future[:5]
        threshold = config.threshold_deg
        supported = self._closing_streak >= 2
        closes = _supports_direction(near, proposed_targets, last_sent_deg, threshold, -1)
        opens = _supports_direction(near, proposed_targets, last_sent_deg, threshold, 1)
        self._closing_streak = self._closing_streak + 1 if closes else 0
        self._opening_streak = self._opening_streak + 1 if opens and not closes else 0
        if self._opening_streak >= 2:
            self._clear_overlay()
            if not closing_dispatched:
                self._spent = False
            return "release_confirmed"
        if self._overlay:
            return "already_protecting"
        if self._spent or not supported or not closing_dispatched:
            return "close_support" if closes else status
        if not _valid_age(previous_source_age_s, config.protected_source_max_age_s):
            return "previous_source_too_old"

        shared = [step for step in future if step in previous_targets]
        if not shared or shared[0] not in near:
            return "no_near_overlap"
        first = shared[0]
        old, incoming = previous_targets[first], proposed_targets[first]
        if not (_native_angle(old) and _native_angle(incoming)
                and old <= last_sent_deg - threshold and incoming >= last_sent_deg + threshold):
            return status

        protected = {}
        for step in shared:
            old, incoming = previous_targets[step], proposed_targets[step]
            if (step != first + len(protected) or not (_native_angle(old) and _native_angle(incoming))
                    or old > last_sent_deg or incoming <= old):
                break
            protected[step] = old
        horizon_s = (max(protected) - dispatched_step) / config.source_hz
        self._deadline_s = min(now_s + config.hold_s,
                               now_s - previous_source_age_s + config.protected_source_max_age_s,
                               now_s + horizon_s)
        if self._deadline_s <= now_s:
            self._clear_overlay()
            return "expired_before_activation"
        self._overlay = protected
        self._spent = True
        return "protection_started"

    def select(self, *, now_s: float, step: int, dispatched_step: int,
               requested_deg: float, feedback_verified: bool = False) -> GuardDecision:
        """Select a J7 target for one sample, before the existing driver limits."""
        status = self._advance(now_s, dispatched_step, feedback_verified)
        if step <= dispatched_step:
            return GuardDecision(requested_deg, "committed_step", self._deadline_s)
        protected = self._overlay.get(step)
        if protected is not None and _native_angle(requested_deg) and requested_deg > protected:
            return GuardDecision(protected, "retained_closing_target", self._deadline_s)
        return GuardDecision(requested_deg, status, self._deadline_s)
