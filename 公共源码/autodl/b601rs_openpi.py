"""Register B601-RS data mapping and run the pinned OpenPI entry points."""

from __future__ import annotations

import argparse
from functools import wraps
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from openpi import transforms
from openpi.models import pi0_config
from openpi.policies import libero_policy
from openpi.training import config
from openpi.training import optimizer
from openpi.training import weight_loaders

CONFIG_NAME = "pi05_b601rs_full"
TRAIN_REPO_ID = "local/pi05_b601rs_train"
PROJECT_DIR = Path("/root/autodl-tmp/pi05")
OFFICIAL_BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"

ENTRY_POINTS = {
    "norm": "compute_norm_stats.py",
    "train": "train.py",
}


def b601rs_transforms(model: pi0_config.Pi0Config) -> transforms.Group:
    # The upstream LIBERO adapter uses two cameras and returns seven dimensions.
    # It passes action values through; delta conversion is an optional separate transform.
    return transforms.Group(
        inputs=[libero_policy.LiberoInputs(model_type=model.model_type)],
        outputs=[libero_policy.LiberoOutputs()],
    )


def register_config() -> None:
    project_dir = Path(os.environ.get("OPENPI_PROJECT", PROJECT_DIR))
    run_dir = Path(os.environ.get("OPENPI_RUN_ROOT", project_dir / "runs"))
    assets_dir = Path(os.environ.get("OPENPI_ASSETS_ROOT", project_dir / "assets"))
    schedule_steps = int(os.environ.get("OPENPI_SCHEDULE_STEPS", "5000"))
    peak_lr = float(os.environ.get("OPENPI_PEAK_LR", "2.5e-5"))
    rtc_delay = os.environ.get("OPENPI_TRAIN_RTC_MAX_DELAY")
    if rtc_delay is None:
        model = pi0_config.Pi0Config(pi05=True)
    else:
        from openpi_train_rtc import TrainingRTCPi0Config

        model = TrainingRTCPi0Config(rtc_max_delay=int(rtc_delay))
        print(f"OpenPI JAX training-time RTC: uniform committed delay 0–{model.rtc_max_delay} action steps")
    train_config = config.TrainConfig(
        name=CONFIG_NAME,
        model=model,
        data=config.SimpleDataConfig(
            repo_id=TRAIN_REPO_ID,
            base_config=config.DataConfig(
                repack_transforms=transforms.Group(
                    inputs=[
                        transforms.RepackTransform(
                            {
                                "observation/image": "observation.images.front",
                                "observation/wrist_image": "observation.images.gripper",
                                "observation/state": "observation.state",
                                "actions": "action",
                                "prompt": "prompt",
                            }
                        )
                    ]
                ),
                action_sequence_keys=("action",),
                prompt_from_task=True,
            ),
            data_transforms=b601rs_transforms,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            os.environ.get("OPENPI_BASE_PARAMS", OFFICIAL_BASE_PARAMS)
        ),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=int(os.environ.get("OPENPI_WARMUP_STEPS", "250")),
            peak_lr=peak_lr,
            decay_steps=schedule_steps,
            decay_lr=float(os.environ.get("OPENPI_DECAY_LR", "2.5e-6")),
        ),
        assets_base_dir=str(assets_dir),
        checkpoint_base_dir=str(run_dir / "checkpoints"),
        batch_size=1,
        num_train_steps=schedule_steps,
        num_workers=2,
        log_interval=20,
        save_interval=1000,
        keep_period=1000,
        ema_decay=None if os.environ.get("OPENPI_DISABLE_EMA") == "1" else 0.99,
        wandb_enabled=False,
    )
    if CONFIG_NAME in config._CONFIGS_DICT:
        raise RuntimeError(f"OpenPI config is already registered: {CONFIG_NAME}")
    config._CONFIGS_DICT[CONFIG_NAME] = train_config


def select_video_backend() -> None:
    from lerobot.common.datasets import lerobot_dataset

    backend = os.environ.get("OPENPI_VIDEO_BACKEND", "pyav")
    if backend not in {"pyav", "torchcodec", "native"}:
        raise ValueError("OPENPI_VIDEO_BACKEND must be pyav, torchcodec, or native")
    if backend != "native":
        # OpenPI does not forward video_backend. The pinned LeRobot constructor
        # calls this function and stores the result on each dataset before workers spawn.
        lerobot_dataset.get_safe_default_codec = lambda: backend
    print(f"LeRobot video backend: {backend}")


def preflight() -> None:
    import numpy as np

    from openpi.training import data_loader
    from openpi_client import msgpack_numpy

    train_config = config.get_config(CONFIG_NAME)
    model = train_config.model
    data_config = train_config.data.create(train_config.assets_dirs, model)
    dataset = data_loader.create_torch_dataset(data_config, model.action_horizon, model)
    model_dataset = data_loader.transform_dataset(
        dataset, data_config, skip_norm_stats=data_config.norm_stats is None
    )
    repack = transforms.compose(data_config.repack_transforms.inputs)
    adapt = transforms.compose(data_config.data_transforms.inputs)
    inference_transforms = transforms.compose(
        (
            *data_config.data_transforms.inputs,
            transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        )
    )
    packer = msgpack_numpy.Packer()
    observation_sizes = []
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        raw = dataset[index]
        sample = adapt(repack(raw))
        np.testing.assert_array_equal(sample["state"], np.asarray(raw["observation.state"]))
        np.testing.assert_array_equal(sample["actions"], np.asarray(raw["action"]))
        if sample["state"].shape != (7,) or sample["actions"].shape != (50, 7):
            raise ValueError(f"Unexpected B601-RS dimensions at sample {index}")
        if not sample["prompt"] or sample["prompt"] == "5":
            raise ValueError(f"Missing natural-language task at sample {index}")
        for camera, raw_key in (
            ("base_0_rgb", "observation.images.front"),
            ("left_wrist_0_rgb", "observation.images.gripper"),
        ):
            image = sample["image"][camera]
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError(f"Unexpected shape or dtype for {raw_key} at sample {index}")
            if not sample["image_mask"][camera]:
                raise ValueError(f"Valid camera {raw_key} is masked")
        if sample["image_mask"]["right_wrist_0_rgb"]:
            raise ValueError("Unused camera slot must be masked")
        if index == len(dataset) - 1:
            np.testing.assert_array_equal(sample["actions"], np.repeat(sample["actions"][:1], 50, axis=0))
        model_sample = model_dataset[index]
        if model_sample["state"].shape != (32,) or model_sample["actions"].shape != (50, 32):
            raise ValueError(f"Unexpected OpenPI native dimensions at sample {index}")
        live_observation = {
            "observation/image": np.rint(np.moveaxis(np.asarray(raw["observation.images.front"]), 0, -1) * 255).astype(
                np.uint8
            ),
            "observation/wrist_image": np.rint(
                np.moveaxis(np.asarray(raw["observation.images.gripper"]), 0, -1) * 255
            ).astype(np.uint8),
            "observation/state": np.asarray(raw["observation.state"]),
            "prompt": str(sample["prompt"]),
        }
        wire = packer.pack(live_observation)
        observation_sizes.append(len(wire))
        live_sample = inference_transforms(msgpack_numpy.unpackb(wire))
        for camera in model_sample["image"]:
            np.testing.assert_array_equal(model_sample["image"][camera], live_sample["image"][camera])
            np.testing.assert_array_equal(model_sample["image_mask"][camera], live_sample["image_mask"][camera])
        for key in ("state", "tokenized_prompt", "tokenized_prompt_mask"):
            np.testing.assert_array_equal(model_sample[key], live_sample[key])
        print(f"Verified sample {index}/{len(dataset)} and exact training versus live OpenPI preprocessing")
    example_output = libero_policy.LiberoOutputs()({"actions": np.zeros((50, 32), dtype=np.float32)})
    if example_output["actions"].shape != (50, 7):
        raise ValueError("Unexpected B601-RS return shape")
    reply_size = len(packer.pack(example_output))
    print(f"Native MsgPack payload bytes before tunnel compression: up={observation_sizes}, down={reply_size}")
    print(f"Preflight passed; train normalization loaded: {data_config.norm_stats is not None}")


def configure_checkpoint_writes(save_limit_gb: int) -> None:
    from openpi.training import checkpoints

    if save_limit_gb <= 0:
        raise ValueError("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB must be positive")
    original_initializer = checkpoints.initialize_checkpoint_dir
    handler = checkpoints.ocp.PyTreeCheckpointHandler
    original_handler_init = handler.__init__

    @wraps(original_handler_init)
    def initialize_handler(self, *args, **kwargs):
        kwargs["save_concurrent_gb"] = save_limit_gb
        return original_handler_init(self, *args, **kwargs)

    @wraps(original_initializer)
    def initialize_checkpoint_dir(*args, **kwargs):
        # The pinned OpenPI entry point creates the two Orbax handlers here.
        with patch.object(handler, "__init__", initialize_handler):
            return original_initializer(*args, **kwargs)

    checkpoints.initialize_checkpoint_dir = initialize_checkpoint_dir
    print(f"Orbax checkpoint write limit: {save_limit_gb} GB per handler")


def apply_snapshot_plan(script: Path, upstream_args: list[str]) -> list[str]:
    snapshot_spec = os.environ.get("OPENPI_TRAINING_SNAPSHOTS", "").split(",")
    weights_only = os.environ.get("OPENPI_WEIGHTS_ONLY_INTERIM") == "1"
    if os.environ.get("OPENPI_BATCH_PROBE") == "1" or not (
        snapshot_spec[0] == "auto" or (snapshot_spec == [""] and weights_only)
    ):
        return upstream_args
    if not weights_only or os.environ.get("OPENPI_RESUME_FINAL_WEIGHTS_ONLY") == "1":
        raise ValueError("Automatic snapshot planning requires a fresh weights-only interim run.")

    from openpi_checkpoint_snapshots import (
        SNAPSHOT_SAVE_INTERVAL, plan_inference_updates, verify_snapshot_capacity, write_snapshot_plan,
    )

    if "(step + 1) % config.save_interval" not in script.read_text(encoding="utf-8"):
        raise ValueError("Apply openpi_train_save_exact.patch before using the automatic snapshot plan.")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--num-train-steps", type=int)
    parser.add_argument("--save-interval", type=int)
    options, _ = parser.parse_known_args(upstream_args)
    final = options.num_train_steps
    if final is None:
        final = int(os.environ.get("OPENPI_TRAIN_STEPS", os.environ.get("OPENPI_SCHEDULE_STEPS", "5000")))
        upstream_args = [*upstream_args, "--num-train-steps", str(final)]
    if int(os.environ.get("OPENPI_TRAIN_STEPS", str(final))) != final:
        raise ValueError("OPENPI_TRAIN_STEPS must match --num-train-steps.")
    save_interval = options.save_interval if options.save_interval is not None else SNAPSHOT_SAVE_INTERVAL
    if save_interval < 1 or SNAPSHOT_SAVE_INTERVAL % save_interval:
        raise ValueError(f"The save interval must divide the {SNAPSHOT_SAVE_INTERVAL}-step snapshot grid.")
    if options.save_interval is None:
        upstream_args = [*upstream_args, "--save-interval", str(save_interval)]

    updates = plan_inference_updates(final)
    extras = {int(value) for value in snapshot_spec[1:]}
    if any(not SNAPSHOT_SAVE_INTERVAL <= step < final or step % save_interval for step in extras - {final}):
        raise ValueError("Extra snapshots must be between update 1000 and the final update, aligned to the save interval.")
    updates.update(extras)
    if os.environ.get("OPENPI_EARLY_SNAPSHOT_LOCAL_UPDATES"):
        raise ValueError("Automatic snapshots require all inference candidates on the configured persistent volume.")
    snapshot_root = Path(os.environ["OPENPI_SNAPSHOT_ROOT"])
    project_dir = Path(os.environ.get("OPENPI_PROJECT", PROJECT_DIR))
    run_dir = Path(os.environ.get("OPENPI_RUN_ROOT", project_dir / "runs"))
    verify_snapshot_capacity(snapshot_root, run_dir / "checkpoints", updates)
    write_snapshot_plan(snapshot_root, final, updates)
    os.environ["OPENPI_TRAIN_STEPS"] = str(final)
    os.environ["OPENPI_TRAINING_SNAPSHOTS"] = ",".join(map(str, sorted(updates)))
    print(f"Checkpoint plan ({len(updates)} candidates): {os.environ['OPENPI_TRAINING_SNAPSHOTS']}", flush=True)
    return upstream_args


def configure_snapshot_and_probe() -> bool:
    snapshot_steps = os.environ.get("OPENPI_TRAINING_SNAPSHOTS")
    probe = os.environ.get("OPENPI_BATCH_PROBE") == "1"
    if probe and snapshot_steps:
        raise ValueError("A batch probe cannot write production snapshots")
    if probe:
        from openpi.training import checkpoints

        def skip_probe_checkpoint(checkpoint_manager, state, data_loader, step):
            print(f"Probe completed update {step + 1}; no checkpoint write", flush=True)

        checkpoints.save_state = skip_probe_checkpoint
    elif snapshot_steps:
        from openpi_checkpoint_snapshots import configure_snapshots

        configure_snapshots(
            Path(os.environ["OPENPI_SNAPSHOT_ROOT"]),
            {int(value) for value in snapshot_steps.split(",")},
        )
    return probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*ENTRY_POINTS, "preflight"))
    parser.add_argument("repository", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    select_video_backend()
    register_config()
    if args.mode == "preflight":
        preflight()
        return
    script = args.repository.resolve() / "scripts" / ENTRY_POINTS[args.mode]
    if not script.is_file():
        parser.error(f"Missing pinned OpenPI entry point: {script}")

    upstream_args = args.arguments
    probe = False
    if args.mode == "norm":
        upstream_args = ["--config-name", CONFIG_NAME, *upstream_args]
    elif args.mode == "train":
        upstream_args = [CONFIG_NAME, *apply_snapshot_plan(script, upstream_args)]
        if save_limit := os.environ.get("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB"):
            configure_checkpoint_writes(int(save_limit))
        probe = configure_snapshot_and_probe()
    sys.argv = [str(script), *upstream_args]
    runpy.run_path(str(script), run_name="__main__")
    if probe:
        import jax

        for device in jax.devices():
            print(f"Batch probe {device}: {device.memory_stats()}", flush=True)


if __name__ == "__main__":
    main()

