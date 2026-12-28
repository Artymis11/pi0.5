"""Verify a trained OpenPI checkpoint on held-out recorded B601-RS observations."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

import numpy as np

HORIZON = 50
ACTION_DIM = 7
NOISE_SHAPE = (HORIZON, 32)
NOISE_SEED = 20261120
VALIDATION_REPO = "local/pi05_b601rs_val"
ADVANCE = 12
REPLAY_DELAYS = (8, 16, 22)
CLOSE_HOLD_STEPS = 3


def camera(raw, key):
    chw = np.asarray(raw[key], dtype=np.float32)
    return np.rint(np.moveaxis(chw, 0, -1) * 255).astype(np.uint8)


def evaluation_windows(metadata, dataset_size, *, rtc_delay_cap=None, stride=None):
    if stride is not None and (type(stride) is not int or stride < 1):
        raise ValueError("The held-out frame stride must be a positive integer")
    info = json.loads((metadata / "info.json").read_text(encoding="utf-8"))
    axis_names = info["features"]["action"]["names"]
    episodes = sorted(
        (json.loads(line) for line in (metadata / "episodes.jsonl").read_text(encoding="utf-8").splitlines()),
        key=lambda episode: episode["episode_index"],
    )
    if len(axis_names) != ACTION_DIM or not episodes or len(episodes) != info["total_episodes"]:
        raise ValueError("Invalid held-out episode or action metadata")
    windows = {}
    start = 0
    for expected_index, episode in enumerate(episodes):
        length = episode["length"]
        if episode["episode_index"] != expected_index or length < 1:
            raise ValueError("Held-out episode indices must be contiguous and episodes nonempty")
        # Retain phase and tail coverage when adding denser observations.
        frames = {(length - 1) * third // 3 for third in range(4)}
        if stride is not None:
            frames.update(range(0, length, stride))
        for frame in sorted(frames):
            windows[start + frame] = {
                "index": start + frame,
                "episode_index": expected_index,
                "frame_index": frame,
                "valid_steps": min(HORIZON, length - frame),
            }
        if rtc_delay_cap is not None:
            for frame, close in closure_windows(metadata.parent, info, episode, start, rtc_delay_cap):
                windows.setdefault(start + frame, {
                    "index": start + frame,
                    "episode_index": expected_index,
                    "frame_index": frame,
                    "valid_steps": HORIZON,
                })["reference_closure"] = close
        start += length
    if start != dataset_size or start != info["total_frames"]:
        raise ValueError("Held-out metadata does not match the dataset size")
    return axis_names, dict(sorted(windows.items()))


def replay_delay(index, episode, maximum):
    return min(REPLAY_DELAYS[(index + episode) % len(REPLAY_DELAYS)], maximum)


def smooth_gripper(values):
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(values, 2, mode="edge"), 5), axis=1)


def first_sustained_close(values, start, threshold):
    qualifying = values[start:] <= threshold
    if len(qualifying) < CLOSE_HOLD_STEPS:
        return None
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(qualifying, CLOSE_HOLD_STEPS).all(axis=1))
    return None if not len(hits) else start + int(hits[0])


def closure_windows(dataset_dir, info, episode, episode_start, delay_cap):
    """Pick strong demonstrated closure windows from the recorded targets."""
    from pyarrow import parquet

    ep = episode["episode_index"]
    source = dataset_dir / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
    targets = np.asarray(parquet.read_table(source, columns=["action"])["action"].to_pylist(), dtype=np.float64)
    if targets.shape != (episode["length"], ACTION_DIM) or not np.isfinite(targets).all():
        raise ValueError(f"Invalid held-out episode actions at {source}")
    j7 = targets[:, 6]
    high, low = np.percentile(j7, [95, 5])
    if high <= low:
        return []
    proposals = []
    for frame in range(ADVANCE, len(j7) - HORIZON + 1):
        delay = replay_delay(episode_start + frame, ep, delay_cap)
        local = smooth_gripper(j7[frame:frame + HORIZON])
        opening = float(np.median(local[delay:delay + 3]))
        excursion = opening - float(np.min(local[delay + 3:]))
        if excursion < 0.2 * (high - low):
            continue
        threshold = opening - 0.8 * excursion
        reference_step = first_sustained_close(local, delay, threshold)
        if reference_step is None or reference_step < delay + 3:
            continue
        proposals.append((frame, {
            "threshold": threshold,
            "reference_step": reference_step,
            "reference_excursion": excursion,
            "delay_actions": delay,
        }))
    chosen = []
    for frame, close in sorted(proposals, key=lambda candidate: -candidate[1]["reference_excursion"]):
        if all(abs(frame - other_frame) >= HORIZON for other_frame, _ in chosen):
            chosen.append((frame, close))
            if len(chosen) == 2:
                break
    return chosen


def window_error(raw, actions, window, *, start_step=0):
    target = np.asarray(raw["action"], dtype=np.float64)
    padded = np.asarray(raw["action_is_pad"])
    valid = np.arange(HORIZON) < window["valid_steps"]
    if (int(raw["episode_index"]), int(raw["frame_index"])) != (window["episode_index"], window["frame_index"]):
        raise ValueError(f"Held-out observation does not match metadata at index {window['index']}")
    if target.shape != (HORIZON, ACTION_DIM) or padded.dtype != np.bool_ or not np.array_equal(padded, ~valid):
        raise ValueError(f"Invalid held-out action window or padding at index {window['index']}")
    valid &= np.arange(HORIZON) >= start_step
    error = actions[valid].astype(np.float64) - target[valid]
    if not np.isfinite(error).all():
        raise ValueError(f"Non-finite held-out action error at index {window['index']}")
    return np.abs(error).sum(axis=0), np.square(error).sum(axis=0)


def observation_inputs(raw):
    return {
        "observation/image": camera(raw, "observation.images.front"),
        "observation/wrist_image": camera(raw, "observation.images.gripper"),
        "observation/state": np.asarray(raw["observation.state"], dtype=np.float32),
        "prompt": str(raw["prompt"]),
    }


def fixed_noise(index):
    return np.random.default_rng(NOISE_SEED + index).standard_normal(NOISE_SHAPE).astype(np.float32)


def heldout_flow_loss(compute_loss, policy, observation, raw, index):
    """Evaluate the training objective on normalized held-out actions with fixed draws."""
    import jax
    import jax.numpy as jnp
    from openpi.models.model import Observation

    prepared = policy._input_transform({**observation, "actions": np.asarray(raw["action"], dtype=np.float32)})
    batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], prepared)
    targets = batched.pop("actions")
    if targets.shape != (1, *NOISE_SHAPE):
        raise ValueError("Held-out normalized actions do not match the training shape.")
    model_observation = Observation.from_dict(batched)
    seeds = jax.random.split(jax.random.key(NOISE_SEED + index), 2)
    draws = [float(np.asarray(compute_loss(seed, model_observation, targets)).mean()) for seed in seeds]
    if not np.isfinite(draws).all():
        raise ValueError(f"Non-finite flow matching loss on held-out frame {index}")
    return draws


def sample_rtc_actions(policy, observation, index, *, prefix=None, delay=None):
    import jax
    import jax.numpy as jnp
    from openpi.models.model import Observation

    prepared = policy._input_transform(dict(observation))
    batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], prepared)
    inputs = Observation.from_dict(batched)
    options = {"noise": jnp.asarray(fixed_noise(index))[None, ...]}
    if prefix is not None:
        options.update(action_prefix=jnp.asarray(prefix)[None, ...], delay=jnp.asarray(delay))
    raw = np.asarray(policy._sample_actions(jax.random.key(NOISE_SEED), inputs, **options)[0])
    if raw.shape != NOISE_SHAPE or not np.isfinite(raw).all():
        raise ValueError("Invalid normalized RTC output.")
    result = policy._output_transform({"state": np.asarray(inputs.state[0]), "actions": raw.copy()})
    actions = np.asarray(result["actions"])
    if actions.shape != (HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
        raise ValueError("Invalid decoded RTC output.")
    return raw, actions


def reversal_strength(before, after):
    return float(min(abs(before), abs(after))) if before * after < 0 else 0.0


def handoff_reversal(previous, planned, reference, delay, valid_steps):
    """Compare J1 direction over three frames before and after the splice."""
    if delay < 4 or delay + 2 >= valid_steps:
        return None
    prev_end = ADVANCE + delay - 1
    model_before = previous[prev_end, 0] - previous[prev_end - 3, 0]
    model_after = planned[delay + 2, 0] - previous[prev_end, 0]
    ref_before = reference[delay - 1, 0] - reference[delay - 4, 0]
    ref_after = reference[delay + 2, 0] - reference[delay - 1, 0]
    model_reversal = reversal_strength(model_before, model_after)
    reference_reversal = reversal_strength(ref_before, ref_after)
    return {
        "reversal_strength": model_reversal,
        "reference_reversal_strength": reference_reversal,
        "reversal_excess": max(0.0, model_reversal - reference_reversal),
    }


def paired_rtc_window(policy, samples, raw, observation, stock, window):
    index = window["index"]
    delay = min(replay_delay(index, window["episode_index"], policy._model.rtc_max_delay), window["valid_steps"] - 1)
    if window["frame_index"] < ADVANCE or delay < 1:
        return None

    earlier = samples[index - ADVANCE]
    if int(earlier["episode_index"]) != window["episode_index"]:
        raise ValueError("RTC replay must stay within the same recorded episode.")
    normalized, previous_plan = sample_rtc_actions(policy, observation_inputs(earlier), index - ADVANCE)
    prefix = np.zeros(NOISE_SHAPE, dtype=np.float32)
    prefix[:delay] = normalized[ADVANCE:ADVANCE + delay]
    conditioned_raw, conditioned = sample_rtc_actions(policy, observation, index, prefix=prefix, delay=delay)
    np.testing.assert_array_equal(conditioned_raw[:delay], prefix[:delay])

    stock_abs, stock_sq = window_error(raw, stock, window, start_step=delay)
    conditioned_abs, conditioned_sq = window_error(raw, conditioned, window, start_step=delay)
    last_executed = previous_plan[ADVANCE + delay - 1]
    reference = np.asarray(raw["action"], dtype=np.float64)
    result = {
        "index": index,
        "previous_index": index - ADVANCE,
        "delay_actions": delay,
        "scored_suffix_actions": window["valid_steps"] - delay,
        "stock_absolute_error_sum": stock_abs.tolist(),
        "stock_squared_error_sum": stock_sq.tolist(),
        "conditioned_absolute_error_sum": conditioned_abs.tolist(),
        "conditioned_squared_error_sum": conditioned_sq.tolist(),
        "stock_first_regenerated_jump": np.abs(stock[delay] - last_executed).tolist(),
        "conditioned_first_regenerated_jump": np.abs(conditioned[delay] - last_executed).tolist(),
    }
    for mode, actions in (("stock", stock), ("conditioned", conditioned)):
        result[f"{mode}_j1_handoff"] = handoff_reversal(previous_plan, actions, reference, delay, window["valid_steps"])
    if close := window.get("reference_closure"):
        if delay != close["delay_actions"]:
            raise ValueError("Closure validation delay changed after window planning.")
        measured = first_sustained_close(smooth_gripper(conditioned[:, 6]), delay, close["threshold"])
        result["conditioned_j7_closure"] = {
            "reference_step": close["reference_step"],
            "command_step": measured,
            "command_minus_reference_steps": None if measured is None else measured - close["reference_step"],
        }
    return result


def evaluate(checkpoint, measure_imitation, measure_compression, *, trained_rtc=False, stride=None):
    import b601rs_openpi
    from lerobot.common.constants import HF_LEROBOT_HOME
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils
    from openpi.training import config, data_loader
    from openpi_client import msgpack_numpy

    b601rs_openpi.select_video_backend()
    b601rs_openpi.register_config()
    cfg = config.get_config(b601rs_openpi.CONFIG_NAME)
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    val = dataclasses.replace(data, repo_id=VALIDATION_REPO)
    samples = data_loader.create_torch_dataset(val, cfg.model.action_horizon, cfg.model)
    policy = policy_config.create_trained_policy(cfg, checkpoint)
    if trained_rtc and not getattr(cfg.model, "rtc_max_delay", 0):
        raise ValueError("Set OPENPI_TRAIN_RTC_MAX_DELAY to the checkpoint's positive training delay cap.")
    observations, rtc_windows, flow_windows = [], [], []
    compute_loss = nnx_utils.module_jit(policy._model.compute_loss) if trained_rtc else None
    compression_indices = {0, len(samples) // 2, len(samples) - 1} if measure_compression else set()
    axis_names, windows = (
        evaluation_windows(HF_LEROBOT_HOME / VALIDATION_REPO / "meta", len(samples),
                           rtc_delay_cap=cfg.model.rtc_max_delay if trained_rtc else None, stride=stride)
        if measure_imitation
        else ([], {})
    )
    absolute_error = np.zeros(ACTION_DIM, dtype=np.float64)
    squared_error = np.zeros(ACTION_DIM, dtype=np.float64)
    for index in sorted(compression_indices | windows.keys()):
        raw = samples[index]
        observation = observation_inputs(raw)
        result = policy.infer(observation, noise=fixed_noise(index))
        actions = np.asarray(result["actions"])
        if actions.shape != (HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid action block at held-out frame {index}")
        if index in compression_indices:
            row = {"index": index, "shape": list(actions.shape)}
            for key, value in (("uplink", observation), ("downlink", result)):
                wire = msgpack_numpy.Packer().pack(value)
                compressed = zlib.compress(wire)
                assert zlib.decompress(compressed) == wire
                row[key] = {"msgpack_bytes": len(wire), "zlib_bytes": len(compressed)}
            observations.append(row)
            print(row, flush=True)
        if index in windows:
            window_absolute, window_squared = window_error(raw, actions, windows[index])
            absolute_error += window_absolute
            squared_error += window_squared
            if trained_rtc:
                if windows[index]["valid_steps"] == HORIZON:
                    flow_windows.append({
                        "index": index,
                        "draw_loss": heldout_flow_loss(compute_loss, policy, observation, raw, index),
                    })
                pair = paired_rtc_window(policy, samples, raw, observation, actions, windows[index])
                if pair is not None:
                    rtc_windows.append(pair)
            if index not in compression_indices:
                print({"index": index, "shape": list(actions.shape)}, flush=True)
    report = {"checkpoint": str(checkpoint), "backend": "OpenPI JAX"}
    if measure_compression:
        report["held_out"] = observations
    if measure_imitation:
        valid_steps = sum(window["valid_steps"] for window in windows.values())
        report["imitation_metrics"] = {
            "action_names": axis_names,
            "action_units": "recorded action units",
            "sampling_seed_base": NOISE_SEED,
            "windows": list(windows.values()),
            "valid_steps": valid_steps,
            "mae": (absolute_error / valid_steps).tolist(),
            "rmse": np.sqrt(squared_error / valid_steps).tolist(),
        }
    if trained_rtc:
        if not flow_windows:
            raise ValueError("No unpadded held-out windows for validation flow loss.")
        report["validation_flow_matching"] = {
            "loss": float(np.mean([window["draw_loss"] for window in flow_windows])),
            "seed_base": NOISE_SEED,
            "draws_per_window": 2,
            "window_count": len(flow_windows),
            "scope": "Training objective on full non-padded held-out action chunks, no image augmentation.",
            "windows": flow_windows,
        }
        count = sum(window["scored_suffix_actions"] for window in rtc_windows)
        if not count:
            raise ValueError("No eligible within-episode RTC validation windows.")
        metrics = {
            "action_names": axis_names,
            "action_units": "recorded action units",
            "valid_suffix_steps": count,
            "training_max_delay": cfg.model.rtc_max_delay,
            "windows": rtc_windows,
        }
        for mode in ("stock", "conditioned"):
            absolute = np.sum([window[f"{mode}_absolute_error_sum"] for window in rtc_windows], axis=0)
            squared = np.sum([window[f"{mode}_squared_error_sum"] for window in rtc_windows], axis=0)
            jump = np.asarray([window[f"{mode}_first_regenerated_jump"] for window in rtc_windows])
            metrics[f"{mode}_suffix_mae"] = (absolute / count).tolist()
            metrics[f"{mode}_suffix_rmse"] = np.sqrt(squared / count).tolist()
            metrics[f"{mode}_handoff_jump_p95"] = np.quantile(jump, 0.95, axis=0).tolist()
            reversals = [value["reversal_excess"] for window in rtc_windows
                         if (value := window[f"{mode}_j1_handoff"]) is not None]
            metrics[f"{mode}_j1_reversal"] = {
                "windows": len(reversals),
                "excess_p95": None if not reversals else float(np.quantile(reversals, 0.95)),
            }
        closures = [window["conditioned_j7_closure"] for window in rtc_windows if "conditioned_j7_closure" in window]
        closure_delays = [value for closure in closures if (value := closure["command_minus_reference_steps"]) is not None]
        metrics["conditioned_j7_closure"] = {
            "windows": len(closures),
            "misses": len(closures) - len(closure_delays),
            "signed_delay_p50_ms": None if not closure_delays else float(np.median(closure_delays) * (1000 / 30)),
            "absolute_delay_p90_ms": None if not closure_delays else float(np.quantile(np.abs(closure_delays), 0.9) * (1000 / 30)),
        }
        report["training_rtc_metrics"] = metrics
    return report


def imitation_comparison(current, reference):
    metrics = current["imitation_metrics"]
    reference_metrics = reference["imitation_metrics"]
    for key in ("action_names", "action_units", "sampling_seed_base", "windows", "valid_steps"):
        if metrics[key] != reference_metrics[key]:
            raise ValueError(f"Checkpoints used different held-out {key}")
    return {
        "reference_checkpoint": reference["checkpoint"],
        "reference_mae": reference_metrics["mae"],
        "reference_rmse": reference_metrics["rmse"],
        "mae_delta_current_minus_reference": (np.asarray(metrics["mae"]) - reference_metrics["mae"]).tolist(),
        "rmse_delta_current_minus_reference": (np.asarray(metrics["rmse"]) - reference_metrics["rmse"]).tolist(),
    }


def configured_comparison(checkpoint, output):
    project = Path(os.environ.get("OPENPI_PROJECT", "/root/autodl-tmp/pi05")).resolve()
    runs = project / "runs"
    experiment = "pi05_b601rs_20261120_b4"
    expected = runs / "checkpoints" / "pi05_b601rs_full" / experiment / "29999"
    if checkpoint.resolve() != expected or output.resolve() != runs / "holdout_29999_compression.json":
        return None
    marker = runs / "holdout_29999_compare_4999.enabled"
    if not marker.exists():
        return None
    if marker.read_text(encoding="ascii").strip() != "29999 4999":
        raise ValueError(f"Invalid checkpoint comparison marker at {marker}")
    baseline = runs / "inference_baselines" / experiment / "4999"
    if not (baseline / "params").is_dir() or not (baseline / "assets").is_dir():
        raise FileNotFoundError(f"Preserved 5000-step inference checkpoint is incomplete at {baseline}")
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-checkpoint", type=Path, help="Compare imitation error against this checkpoint")
    modes.add_argument("--imitation-metrics-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--trained-rtc", action="store_true", help="Test learned prefix conditioning on held-out observations")
    parser.add_argument("--stride", type=int, help="Also evaluate every Nth frame of each held-out episode")
    args = parser.parse_args()
    if args.stride is not None and args.stride < 1:
        parser.error("--stride must be a positive integer")
    if args.trained_rtc and args.compare_checkpoint is not None:
        parser.error("--trained-rtc verifies a single checkpoint with paired prefix inputs")

    compare_checkpoint = args.compare_checkpoint
    if compare_checkpoint is None and not (args.imitation_metrics_only or args.trained_rtc):
        compare_checkpoint = configured_comparison(args.checkpoint, args.output)
    reference = None
    if compare_checkpoint is not None:
        # The child releases GPU memory before this process loads the current model.
        with tempfile.TemporaryDirectory(prefix=".checkpoint-comparison-", dir=args.output.parent) as directory:
            reference_path = Path(directory) / "reference.json"
            command = [sys.executable, str(Path(__file__).resolve()), str(compare_checkpoint),
                       str(reference_path), "--imitation-metrics-only"]
            if args.stride is not None:
                command.extend(("--stride", str(args.stride)))
            subprocess.run(command, check=True)
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
    result = evaluate(
        args.checkpoint,
        reference is not None or args.imitation_metrics_only or args.trained_rtc or args.stride is not None,
        not args.imitation_metrics_only,
        trained_rtc=args.trained_rtc,
        stride=args.stride,
    )
    if reference is not None:
        result["imitation_comparison"] = imitation_comparison(result, reference)
    temporary = args.output.with_suffix(".part")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)


if __name__ == "__main__":
    main()

