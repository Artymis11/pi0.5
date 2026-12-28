"""Replay the OpenPI JAX policy and RTC queue on frozen B601-RS observations.

The clock is virtual. GPU execution is measured and used as a component of
simulated turnaround; a captured host/network residual is shared across modes.
No cameras, robot driver, or production policy server are needed.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from openpi_rtc_sampler import prefix_from_queue


POLICY_HZ = 30
OUTPUT_HZ = 60
HORIZON = 50
MODEL_DIM = 32
AGE_LIMIT_S = 1.25
STOCK_REFILL_S = 0.5
AXES = np.array([1, 1, -1, -1, -1, 1, 6], dtype=np.float32)
MODES = ("stock", "early_refill", "guided_rtc")


def distribution(values):
    values = list(values)
    if not values:
        return {"count": 0, "p50": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "p50": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "max": round(float(max(values)), 4),
    }


@dataclass(frozen=True)
class Recording:
    front: np.ndarray
    wrist: np.ndarray
    state: np.ndarray
    prompt: np.ndarray
    step: np.ndarray
    time: np.ndarray
    total_s: np.ndarray
    model_s: np.ndarray
    socket_s: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            rec = cls(*(archive[key] for key in (
                "front", "wrist", "state", "prompt", "source_step",
                "observation_time_s", "transport_delay_s", "server_infer_s", "socket_roundtrip_s",
            )))
        count = len(rec.time)
        if (
            count < HORIZON
            or rec.front.shape != (count, 224, 224, 3)
            or rec.wrist.shape != rec.front.shape
            or rec.front.dtype != np.uint8
            or rec.wrist.dtype != np.uint8
            or rec.state.shape != (count, 7)
            or rec.state.dtype != np.float32
            or not np.isfinite(rec.state).all()
            or rec.prompt.shape != (count,)
            or rec.prompt.dtype.kind != "U"
            or len(set(rec.prompt.tolist())) != 1
            or not str(rec.prompt[0]).strip()
            or rec.step.shape != (count,)
            or rec.step.dtype.kind not in "iu"
            or not np.all(np.diff(rec.step) == 1)
            or rec.time.shape != (count,)
            or not np.isfinite(rec.time).all()
            or not np.all(np.diff(rec.time) > 0)
            or abs(rec.time[0]) > 1e-6
            or np.max(np.abs(rec.time - (rec.step - rec.step[0]) / POLICY_HZ)) >= 1 / POLICY_HZ
            or rec.total_s.ndim != 1
            or not len(rec.total_s)
            or rec.model_s.shape != rec.total_s.shape
            or not np.isfinite(rec.total_s).all()
            or not np.isfinite(rec.model_s).all()
            or np.any(rec.model_s <= 0)
            or np.any(rec.total_s <= rec.model_s)
            or rec.socket_s.shape != rec.total_s.shape
            or not np.isfinite(rec.socket_s).all()
            or np.any(rec.socket_s <= rec.model_s)
            or np.any(rec.total_s < rec.socket_s - 1e-3)
        ):
            raise ValueError("Invalid synchronized dual-camera timeline or latency trace.")
        return rec

    def observation(self, index):
        return {
            "observation/image": self.front[index],
            "observation/wrist_image": self.wrist[index],
            "observation/state": self.state[index],
            "prompt": str(self.prompt[index]),
        }


@dataclass(frozen=True)
class Endpoint:
    raw: np.ndarray
    action: np.ndarray
    captured: float


class ReplayQueue:
    def __init__(self):
        self.pending = {}
        self.accepted_history = {}
        self.last_target = None
        self.current = None
        self.committed = -1
        self.target = None

    def coverage_s(self, now, step_origin):
        active = self.pending.keys()
        if not active:
            return 0.0
        # Queue lead measures remaining playable time, including fractional ticks.
        return max(0.0, (max(active) - step_origin + 1) / POLICY_HZ - now)

    def prefix(self, first, committed_estimate, blend_steps):
        raw = []
        for slot in range(first, first + HORIZON):
            endpoint = self.pending.get(slot, self.accepted_history.get(slot))
            if endpoint is None:
                break
            raw.append(endpoint.raw)
        if len(raw) <= committed_estimate:
            return None
        return prefix_from_queue(np.stack(raw), committed_estimate, blend_steps)

    def merge(self, sample, first, first_uncommitted, captured, now, guided):
        start = max(first, first_uncommitted, self.committed + 1)
        end = first + HORIZON
        if start >= end:
            return None
        old = self.pending
        anchor = old.get(start - 1, self.last_target)
        overlap = [slot for slot in range(start, end) if slot in old]
        raw_changes = [
            (sample.actions[slot - first] - old[slot].action) * AXES for slot in overlap
        ]
        reversal_count = 0
        premature_open = 0
        for slot in overlap:
            if slot + 1 not in old or slot + 1 >= end:
                continue
            previous_delta = (old[slot + 1].action - old[slot].action) * AXES
            incoming_delta = (sample.actions[slot - first + 1] - sample.actions[slot - first]) * AXES
            reversal_count += int(np.count_nonzero(
                (previous_delta[:6] * incoming_delta[:6] < 0)
                & (np.minimum(abs(previous_delta[:6]), abs(incoming_delta[:6])) >= 2.0)
            ))
            premature_open += int(previous_delta[6] < -1.0 and incoming_delta[6] > 1.0)

        # Preserve uncovered queued targets. Guided replies have already been
        # conditioned on the overlap and therefore bypass stock averaging.
        merged = dict(old)
        for slot in range(start, end):
            index = slot - first
            entry = Endpoint(sample.raw[0, index], sample.actions[index], captured)
            prior = old.get(slot)
            if prior is not None and not guided:
                entry = Endpoint(
                    0.3 * prior.raw + 0.7 * entry.raw,
                    0.3 * prior.action + 0.7 * entry.action,
                    min(prior.captured, captured),
                )
            merged[slot] = entry
        self.pending = merged
        seam = (merged[start].action - anchor.action) * AXES if anchor is not None else None
        return {
            "time_s": round(now, 6),
            "first_executable_step": start,
            "past_steps_skipped": start - first,
            "future_overlap_steps": len(overlap),
            "raw_overlap_max_arm_deg": float(np.max(np.abs(np.asarray(raw_changes)[:, :6]))) if overlap else None,
            "raw_overlap_max_j7_motor_deg": float(np.max(np.abs(np.asarray(raw_changes)[:, 6]))) if overlap else None,
            "raw_arm_reversals_ge_2deg": reversal_count,
            "raw_j7_close_to_open_reversals": premature_open,
            "seam_arm_deg": float(np.max(np.abs(seam[:6]))) if seam is not None else None,
            "seam_j7_motor_deg": float(seam[6]) if seam is not None else None,
        }

    def dispatch(self, strategy_step, phase):
        if phase == 0:
            self.current = self.target
            self.target = self.pending.pop(strategy_step, None)
            self.committed = strategy_step
            if self.target is not None:
                self.accepted_history[strategy_step] = self.target
                self.last_target = self.target
            self.accepted_history.pop(strategy_step - HORIZON, None)
            for obsolete in [slot for slot in self.pending if slot < strategy_step]:
                del self.pending[obsolete]
        # All requests must pass the admission age limit. A queued 50-step
        # rollout is then bounded by its time slots, as in the original bridge.
        if self.target is None:
            return None
        if self.current is None:
            return self.target.action
        fraction = (phase + 1) / (OUTPUT_HZ // POLICY_HZ)
        return (1 - fraction) * self.current.action + fraction * self.target.action


@dataclass(frozen=True)
class Request:
    index: int
    captured: float
    issued: float
    ready: float
    prefix_steps_estimated: int
    guidance_applied: bool
    sample: object


def seeded_noise(seed, source_index):
    generator = np.random.default_rng(np.random.SeedSequence([seed, source_index]))
    return generator.standard_normal((1, HORIZON, MODEL_DIM), dtype=np.float32)


def run(rec, sampler, mode, seed, guidance, blend_steps, warmed_model_s, *,
        model_schedule_ms=None, trace_dispatch=False):
    """Run one policy replay, optionally fixing virtual compute time for paired testing."""
    residual = rec.socket_s - rec.model_s
    capture_overhead = np.maximum(rec.total_s - rec.socket_s, 0.0)
    observed_turnaround_s = list(residual + capture_overhead + warmed_model_s)
    queue = ReplayQueue()
    merges = []
    request_rows = []
    model_ms = []
    turnaround_ms = []
    source_age_ms = []
    no_target_after_start_frames = 0
    dropped_expired = 0
    dropped_no_future = 0
    guided_count = 0
    request = None
    last_index = -1
    first_target = False
    dispatch = []
    dispatch_valid = []
    dispatch_goal = []
    dispatch_source_age = []
    # Hold the last simulated dispatched target through gaps. The output rate
    # limits mimic the trial settings for metrics, without a motor driver.
    motor = rec.state[0].astype(np.float64)
    origin = int(rec.step[0])
    phases = OUTPUT_HZ // POLICY_HZ

    for tick in range(round(rec.time[-1] * OUTPUT_HZ) + 1):
        now = tick / OUTPUT_HZ
        strategy_step = origin + tick // phases
        phase = tick % phases
        if request is not None and now + 1e-9 >= request.ready:
            age_s = now - request.captured
            turnaround_ms.append((now - request.issued) * 1000)
            source_age_ms.append(age_s * 1000)
            observed_turnaround_s.append(age_s)
            if age_s >= AGE_LIMIT_S:
                dropped_expired += 1
            else:
                first = int(rec.step[request.index])
                first_uncommitted = strategy_step + int(phase != 0)
                seam = queue.merge(
                    request.sample, first, first_uncommitted, request.captured,
                    now, request.guidance_applied,
                )
                if seam is not None:
                    guided_count += int(request.guidance_applied)
                    merges.append({
                        **seam,
                        "source_step": first,
                        "prediction_delay_steps": request.prefix_steps_estimated,
                        "guided": request.guidance_applied,
                    })
                else:
                    dropped_no_future += 1
            request = None

        action = queue.dispatch(strategy_step, phase)
        if action is None:
            no_target_after_start_frames += int(first_target)
        else:
            first_target = True
            reference = action * AXES
            reference[6] = np.clip(reference[6], 0.0, 270.0)
            lower = np.array([-165.0] * 6 + [-45.0]) / OUTPUT_HZ
            upper = np.array([165.0] * 6 + [30.0]) / OUTPUT_HZ
            motor = motor + np.clip(reference - motor, lower, upper)
        dispatch.append(motor.copy())
        if trace_dispatch:
            dispatch_valid.append(action is not None)
            dispatch_goal.append(reference.tolist() if action is not None else None)
            dispatch_source_age.append(now - queue.target.captured if action is not None else None)

        if request is not None:
            continue
        recent = observed_turnaround_s[-100:]
        forecast_s = float(np.median(recent))
        refill_s = STOCK_REFILL_S if mode == "stock" else max(
            STOCK_REFILL_S, float(np.percentile(recent, 95)) + blend_steps / POLICY_HZ
        )
        if queue.coverage_s(now, origin) > refill_s:
            continue
        index = bisect_right(rec.time, now + 1e-9) - 1
        if index <= last_index:
            continue
        captured = float(rec.time[index])
        delay_steps = math.ceil((now - captured + forecast_s) * POLICY_HZ)
        # Include already committed rows at the head of the aligned reference.
        # Their exact latents come from the accepted plan, rather than feedback.
        prefix = queue.prefix(int(rec.step[index]), delay_steps, blend_steps) if mode == "guided_rtc" else None
        noise = seeded_noise(seed, index)
        prepared = sampler.prepare(rec.observation(index))
        sample = (
            sampler.guided(prepared, noise, *prefix, guidance)
            if prefix is not None else sampler.stock(prepared, noise)
        )
        row = len(request_rows)
        # Pair all modes with the same recorded overhead by request index.
        # Source-to-send and non-model socket costs are modeled separately.
        trace_index = row % len(residual)
        scheduled_ms = sample.model_ms if model_schedule_ms is None else model_schedule_ms[int(prefix is not None)]
        roundtrip_s = float(residual[trace_index] + capture_overhead[trace_index]) + scheduled_ms / 1000
        request = Request(index, captured, now, now + roundtrip_s, delay_steps, prefix is not None, sample)
        model_ms.append(sample.model_ms)
        request_rows.append({
            "source_step": int(rec.step[index]),
            "source_time_s": captured,
            "issued_time_s": now,
            "scheduled_ready_s": request.ready,
            "model_ms": sample.model_ms,
            "guide_available": prefix is not None,
            "forecast_delay_steps": delay_steps,
            "refill_s": refill_s,
        })
        last_index = index

    changes = np.diff(np.stack(dispatch), axis=0)
    window_max = []
    for seam in merges[1:]:
        base = round(seam["time_s"] * OUTPUT_HZ)
        interval = changes[max(0, base - 1):base + math.ceil(0.1 * OUTPUT_HZ)]
        if len(interval):
            window_max.append(float(np.max(np.abs(interval[:, :6]))))
    ongoing = merges[1:]
    result = {
        "mode": mode,
        "requests": len(request_rows),
        "merged_chunks": len(merges),
        "guided_chunks": guided_count,
        "no_overlap_handoffs": sum(row["future_overlap_steps"] == 0 for row in ongoing),
        "expired_replies_discarded": dropped_expired,
        "replies_without_future_steps": dropped_no_future,
        "queue_starvation_after_start_s": no_target_after_start_frames / OUTPUT_HZ,
        "gpu_model_ms": distribution(model_ms),
        "simulated_turnaround_ms": distribution(turnaround_ms),
        "simulated_source_age_ms": distribution(source_age_ms),
        "future_overlap_steps": distribution(row["future_overlap_steps"] for row in ongoing),
        "seam_peak_arm_deg": distribution(row["seam_arm_deg"] for row in ongoing if row["seam_arm_deg"] is not None),
        "sent_peak_arm_tick_deg_within_100ms": distribution(window_max),
        "raw_lookahead_reversals": sum(row["raw_arm_reversals_ge_2deg"] for row in ongoing),
        "j7_seam_motor_deg": distribution(abs(row["seam_j7_motor_deg"]) for row in ongoing if row["seam_j7_motor_deg"] is not None),
        "j7_close_to_open_replans": sum(row["raw_j7_close_to_open_reversals"] for row in ongoing),
        "j7_motor_deg": distribution(row[6] for row in dispatch),
        "j7_reopening_after_close_ticks": int(np.count_nonzero((changes[:-1, 6] < -0.1) & (changes[1:, 6] > 0.1))),
        "j7_simulated_motor_trajectory_deg": np.round(np.stack(dispatch)[:, 6], 3).tolist(),
        "merges": merges,
        "inference_requests": request_rows,
    }
    if trace_dispatch:
        result.update(
            dispatch_time_s=(np.arange(len(dispatch)) / OUTPUT_HZ).tolist(),
            dispatch_motor_deg=np.round(np.stack(dispatch), 4).tolist(),
            dispatch_valid=dispatch_valid,
            dispatch_policy_target_deg=dispatch_goal,
            dispatch_source_age_s=dispatch_source_age,
        )
    return result


def main():
    from openpi_rtc_sampler import load_openpi_sampler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint-step", type=int, choices=(5000, 30000), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--blend-steps", type=int, default=8)
    args = parser.parse_args()
    if not (math.isfinite(args.guidance) and args.guidance > 0 and 1 <= args.blend_steps < HORIZON):
        parser.error("Guidance must be positive and the overlap window must fit the 50-step prediction.")
    rec = Recording.load(args.fixture)
    sampler = load_openpi_sampler(args.repo, args.manifest, args.checkpoint_step)
    prepared = sampler.prepare(rec.observation(0))
    noise = seeded_noise(args.seed, 0)
    initial = sampler.stock(prepared, noise)
    np.testing.assert_allclose(
        initial.actions, sampler.reference_actions(rec.observation(0), noise), atol=3e-4, rtol=3e-4,
    )
    target, weights = prefix_from_queue(initial.raw[0], 8, args.blend_steps)
    sampler.guided(prepared, noise, target, weights, args.guidance)
    warmed_model_s = {
        "stock": sampler.stock(prepared, noise).model_ms / 1000,
        "guided_rtc": sampler.guided(prepared, noise, target, weights, args.guidance).model_ms / 1000,
    }
    report = {
        "checkpoint_step": args.checkpoint_step,
        "checkpoint_sha256": sampler.checkpoint_sha256,
        "openpi_revision": sampler.openpi_revision,
        "device": sampler.device,
        "fixture_sha256": sha256(args.fixture.read_bytes()).hexdigest(),
        "frames": len(rec.time),
        "duration_s": float(rec.time[-1]),
        "noise_seed": args.seed,
        "noise_rule": "Identical noise tensor per observation index across all checkpoints and modes.",
        "guidance": args.guidance,
        "blend_steps": args.blend_steps,
        "policy_hz": POLICY_HZ,
        "output_hz": OUTPUT_HZ,
        "timing_scope": "GPU model time measured. Turnaround replays recorded host/network residual plus measured model time.",
        "execution_scope": "Frozen observations and simulated absolute command dispatch. Different schedules select frames from the same stream.",
        "runs": [],
    }
    for mode in MODES:
        print(f"REPLAY step={args.checkpoint_step} mode={mode}", flush=True)
        result = run(rec, sampler, mode, args.seed, args.guidance, args.blend_steps,
                     warmed_model_s.get(mode, warmed_model_s["stock"]))
        report["runs"].append(result)
        print(json.dumps({k: v for k, v in result.items() if k not in (
            "merges", "inference_requests", "j7_simulated_motor_trajectory_deg"
        )}, ensure_ascii=False), flush=True)
    pending = args.output.with_suffix(".part")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
