"""Serve a sealed B601-RS checkpoint trained for RTC prefix conditioning."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np

from serve_openpi_20000 import (
    ACTION_DIM,
    CAMERAS,
    HORIZON,
    INPUT_KEYS,
    LOOPBACK,
    NORM_STATS,
    OPENPI_REVISION,
    PROJECT,
    server_metadata,
)
from serve_openpi_rtc_live import _prepare_request, build_server


CHECKPOINT_RUN = "pi05_b601rs_20261127_combined_trained_rtc"
CHECKPOINT_STEPS = (5000, 10000, 11000, 15000, 20000, 25000, 26000, 30000)
SNAPSHOT_ROOT = Path("/root/autodl-fs/pi05_training_rtc_20261127/inference_snapshots") / CHECKPOINT_RUN
REPO = PROJECT / "repo_trained_rtc_20261127"
MODEL_DIM = 32
MAX_DELAY = 24
NORM_SHA256 = "75b0111ad763a615bd6d047eb8785c00d2839216691e6e86b6659b245457282d"
PAPERBOX_RUN = "pi05_b601rs_20261128_paperbox8_rtc_b32"
PAPERBOX_REPO = PROJECT / "repo_paperbox8_rtc_20261128"
PAPERBOX_NORM_SHA256 = "5b3ad0a210755723904c8543f4b2ff4c7394fc4fa58a8f6c353ceab834692564"
PAPERBOX_SNAPSHOTS = {
    550: Path("/root/autodl-fs/pi05_paperbox8_20261128/inference_snapshots") / PAPERBOX_RUN / "550",
    1000: PROJECT / "runs/inference_snapshots" / PAPERBOX_RUN / "1000",
}
PAPERBOX_SNAPSHOT_SOURCES = {
    550: Path("/autodl-fs/data/pi05_paperbox8_20261128/inference_snapshots") / PAPERBOX_RUN / "550",
    1000: Path("/root/pi05_paperbox8_20261128_snapshots/1000"),
}
PAPERBOX30_RTC_RUN = "pi05_b601rs_20261129_paperbox30_rtc_b32_phase"
PAPERBOX30_RTC_CHECKPOINTS = (50, 150, 500, 1200, 2300, 3506)
PAPERBOX30_NORM_SHA256 = "07f0048dd306b20a487e71387da6e619ce162b791f678786d8c8597e68b7e9e7"
PAPERBOX30_RUN_ROOT = Path("/autodl-fs/data/pi05_paperbox30_phase_20261129")
PAPERBOX_PROMPT = "Pick up the blue tissue packet and place it in the marked area."
REDCUBE_RUN = "pi05_b601rs_20261128_redcube8_rtc_b32"
REDCUBE_STEP = 1172
REDCUBE_SNAPSHOT = PROJECT / "redcube8_20261128/inference_snapshots" / REDCUBE_RUN / str(REDCUBE_STEP)
REDCUBE_PROMPT = "Pick up the red cube and place it in the marked area."
CUBE_RTC_RUN = "pi05_b601rs_20261129_cube_combined38_rtc_b32"
CUBE_RTC_CHECKPOINTS = (3250, 4811)
CUBE_TRAINING_NORM_SHA256 = "3ee5ca0290c888ce884bb2971725288c8dad158a480eb050f59215c0bd21e101"
CUBE_NORM_SHA256 = "2cff5678ce764cdbaa1c3e499615d40c71d8f4caa42a5489fc472d3a532a5eff"
CUBE_RUN_ROOT = PROJECT / "cube_combined_phase_20261129"
CUBE_DEPLOYMENT_REPO = PROJECT / "deployment/cube_live_20261130/openpi"
CUBE_PROMPTS = (REDCUBE_PROMPT, "Pick up the blue cube and place it in the marked area.")
PLUSH_RTC_RUN = "pi05_b601rs_20261130_plush70_fullfsdp_b32"
PLUSH_RTC_STEP = 8088
PLUSH_NORM_SHA256 = "d7dba6e4f9e54331b99dde0a025d62d02010c7c955a875028f1fb001728d0bb8"
PLUSH_PROMPT = "Pick up the small white plush toy and place it in the marked area."
PLUSH_RUN_ROOT = Path("/autodl-fs/data/pi05_plush70_fullfsdp_20261130")
PLUSH_SNAPSHOT = PLUSH_RUN_ROOT / "inference_snapshots" / PLUSH_RTC_RUN / str(PLUSH_RTC_STEP)
PLUSH_DEPLOYMENT = PROJECT / "deployment/plush_live_20261130"
PLUSH_DEPLOYMENT_REPO = PLUSH_DEPLOYMENT / "openpi"
JOINT_RUN = "pi05_b601rs_20261130_plush85_tissue50_fullfsdp_b32"
JOINT_STEPS = (4500, 13663)
JOINT_NORM_SHA256 = "a91f27361486f8c0decdbb8cfd8b33e69698697661a39ebea609d8090620d2ff"
JOINT_TRAINING_NORM_SHA256 = "f830867ace86fa0ea9a6313b3958274d415c43d4386d86fb702b6c9f70b2eadb"
JOINT_ROOT = Path("/autodl-fs/data/pi05_plush85_tissue50_20261130")
JOINT_REPO = PROJECT / "deployment/plush_tissue_live_20261201/openpi"
JOINT_SNAPSHOTS = {
    4500: PROJECT / "runs/inference_snapshots" / JOINT_RUN / "4500",
    13663: JOINT_ROOT / "inference_snapshots" / JOINT_RUN / "13663",
}
BUTTONS_RUN = "pi05_b601rs_buttons_20261213_fullfsdp_b32"
BUTTONS_STEPS = (8810,)
BUTTONS_NORM_SHA256 = "6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33"
BUTTONS_TRAINING_NORM_SHA256 = "e5bc5edde24ab1adab5403216e878be1b225720023bdee3c93a413933b79e1eb"
BUTTONS_ROOT = Path("/autodl-fs/data/pi05_buttons_20261213")
BUTTONS_SNAPSHOTS = BUTTONS_ROOT / "inference_snapshots" / BUTTONS_RUN
BUTTONS_REPO = Path("/root/pi05_four_objects_20261205_eval_stride48/openpi_verified")
BUTTONS_PROMPTS = ('Press the pink button and return home.', 'Press the gray button and return home.', 'Press the yellow button and return home.', 'Press the green button and return home.')
LOGGER = logging.getLogger(__name__)


def checkpoint_identity(checkpoint, updates, *, paperbox8=False, paperbox30=False, redcube_norm_sha256=None,
                        redcube_snapshot_root=None, cube=False, plush=False, plush_tissue=False,
                        buttons=False):
    """Hash the snapshot identity and every file needed for inference."""
    if redcube_snapshot_root is not None and (redcube_norm_sha256 is None or not redcube_snapshot_root.is_absolute()):
        raise ValueError("A migrated red-cube snapshot requires an explicit absolute root and pinned normalization.")
    if sum((paperbox8, paperbox30, cube, plush, plush_tissue, buttons, redcube_norm_sha256 is not None)) > 1:
        raise ValueError("Select one trained RTC run.")
    if buttons:
        checkpoint_steps, checkpoint_run, norm_sha256 = BUTTONS_STEPS, BUTTONS_RUN, BUTTONS_NORM_SHA256
        if checkpoint != BUTTONS_SNAPSHOTS / str(updates):
            raise ValueError("The four-button snapshot must use its verified shared path.")
    elif plush_tissue:
        checkpoint_steps, checkpoint_run, norm_sha256 = JOINT_STEPS, JOINT_RUN, JOINT_NORM_SHA256
        if checkpoint != JOINT_SNAPSHOTS.get(updates):
            raise ValueError("The joint snapshot must use its verified deployment path.")
    elif plush:
        checkpoint_steps, checkpoint_run, norm_sha256 = (PLUSH_RTC_STEP,), PLUSH_RTC_RUN, PLUSH_NORM_SHA256
        if checkpoint != PLUSH_SNAPSHOT:
            raise ValueError("The plush snapshot must use its reviewed shared path.")
    elif cube:
        checkpoint_steps, checkpoint_run, norm_sha256 = CUBE_RTC_CHECKPOINTS, CUBE_RTC_RUN, CUBE_NORM_SHA256
        if checkpoint != CUBE_RUN_ROOT / "inference_snapshots" / checkpoint_run / str(updates):
            raise ValueError("The cube snapshot must use the merged run deployment path.")
    elif redcube_norm_sha256 is not None:
        if paperbox8 or paperbox30 or not re.fullmatch(r"[0-9a-f]{64}", redcube_norm_sha256):
            raise ValueError("Red-cube inference requires its own pinned normalization SHA-256.")
        checkpoint_steps, checkpoint_run, norm_sha256 = (REDCUBE_STEP,), REDCUBE_RUN, redcube_norm_sha256
        deployment = REDCUBE_SNAPSHOT if redcube_snapshot_root is None else redcube_snapshot_root / str(REDCUBE_STEP)
        if checkpoint != deployment:
            raise ValueError("The red-cube weights must use the recorded deployment path.")
    elif paperbox30:
        checkpoint_steps = PAPERBOX30_RTC_CHECKPOINTS
        checkpoint_run, norm_sha256 = PAPERBOX30_RTC_RUN, PAPERBOX30_NORM_SHA256
        if checkpoint != PAPERBOX30_RUN_ROOT / "inference_snapshots" / checkpoint_run / str(updates):
            raise ValueError("The thirty-episode paperbox snapshot must use its verified shared path.")
    elif paperbox8:
        checkpoint_steps, checkpoint_run, norm_sha256 = PAPERBOX_SNAPSHOTS, PAPERBOX_RUN, PAPERBOX_NORM_SHA256
    else:
        checkpoint_steps, checkpoint_run, norm_sha256 = CHECKPOINT_STEPS, CHECKPOINT_RUN, NORM_SHA256
    if updates not in checkpoint_steps or checkpoint.name != str(updates) or checkpoint.is_symlink():
        raise ValueError("Select a sealed snapshot for the requested optimizer update count.")
    if paperbox8 and checkpoint != PAPERBOX_SNAPSHOTS[updates]:
        raise ValueError("The paperbox weights must use the recorded deployment path.")
    manifest = checkpoint / "snapshot.json"
    required = (manifest, checkpoint / "params/_METADATA", checkpoint / "params/manifest.ocdbt",
                checkpoint / NORM_STATS)
    if any(not path.is_file() or path.is_symlink() or path.stat().st_size == 0 for path in required):
        raise ValueError("The learned RTC snapshot is incomplete.")
    manifest_data = manifest.read_bytes()
    identity = json.loads(manifest_data)
    source = Path(identity.get("checkpoint_dir", ""))
    if buttons:
        valid_source = source == Path("/root/autodl-tmp/pi05/buttons_20261213/checkpoints/pi05_b601rs_full") / BUTTONS_RUN / str(updates-1)
    elif plush_tissue:
        source_4500 = Path("/root/plush85_tissue50_interim_snapshots/4500")
        final_source = JOINT_ROOT / "checkpoints/pi05_b601rs_full" / JOINT_RUN / str(updates - 1)
        valid_source = source == (source_4500 if updates == 4500 else final_source)
    elif plush:
        valid_source = source == PLUSH_RUN_ROOT / "checkpoints/pi05_b601rs_full" / PLUSH_RTC_RUN / str(updates - 1)
    elif cube:
        final_source = CUBE_RUN_ROOT / "checkpoints/pi05_b601rs_full" / CUBE_RTC_RUN / str(updates - 1)
        valid_source = source == (final_source if updates == 4811 else checkpoint)
    elif redcube_norm_sha256 is not None:
        valid_source = source == REDCUBE_SNAPSHOT
    elif paperbox30:
        final_source = PAPERBOX30_RUN_ROOT / "checkpoints/pi05_b601rs_full" / PAPERBOX30_RTC_RUN / "3505"
        valid_source = source == (final_source if updates == 3506 else checkpoint)
    elif paperbox8:
        valid_source = source == PAPERBOX_SNAPSHOT_SOURCES[updates]
    else:
        valid_source = source.name == str(updates - 1) and source.parent.name == checkpoint_run
    if (identity.get("optimizer_updates") != updates or identity.get("orbax_step") != updates - 1
            or type(identity.get("commit_timestamp_nsecs")) is not int or identity["commit_timestamp_nsecs"] <= 0
            or identity.get("inference_items") != ["params", "assets"] or not valid_source):
        raise ValueError("The snapshot manifest does not identify the committed learned RTC run.")

    files = {"snapshot.json": sha256(manifest_data).hexdigest()}
    for item in ("params", "assets"):
        subtree = checkpoint / item
        if not subtree.is_dir() or subtree.is_symlink():
            raise ValueError(f"Missing regular learned RTC snapshot directory: {subtree}.")
        for path in sorted(subtree.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Unexpected learned RTC snapshot file: {path}.")
            if path.is_file():
                with path.open("rb") as stream:
                    files[path.relative_to(checkpoint).as_posix()] = file_digest(stream, "sha256").hexdigest()
    if files[NORM_STATS.as_posix()] != norm_sha256:
        raise ValueError("The snapshot normalization differs from the frozen training conversion.")
    if plush and sha256((PLUSH_DEPLOYMENT / "norm_stats.json").read_bytes()).hexdigest() != norm_sha256:
        raise ValueError("The plush checkpoint normalization differs from the reviewed training file.")
    if buttons:
        training = (BUTTONS_ROOT / "input/norm_stats.json").read_bytes()
        if (sha256(training).hexdigest() != BUTTONS_TRAINING_NORM_SHA256
                or json.loads(training) != json.loads((checkpoint / NORM_STATS).read_bytes())):
            raise ValueError("The four-button checkpoint statistics differ from the frozen training normalization.")
    if plush_tissue:
        training = (JOINT_ROOT / "input/norm_stats.json").read_bytes()
        if (sha256(training).hexdigest() != JOINT_TRAINING_NORM_SHA256
                or json.loads(training) != json.loads((checkpoint / NORM_STATS).read_bytes())):
            raise ValueError("The joint checkpoint statistics differ from the frozen training normalization.")
    if cube:
        training = (PROJECT / "deployment/cube_20261129/combined/norm_stats.json").read_bytes()
        if (sha256(training).hexdigest() != CUBE_TRAINING_NORM_SHA256
                or json.loads(training) != json.loads((checkpoint / NORM_STATS).read_bytes())):
            raise ValueError("The cube checkpoint statistics differ from the frozen training normalization.")
    document = {"schema_version": 1, "checkpoint_run": checkpoint_run, "checkpoint_step": updates, "files": files}
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_request(request):
    if not isinstance(request, dict) or request.keys() not in (INPUT_KEYS, INPUT_KEYS | {"rtc"}):
        raise ValueError("Expected two images, seven-axis state, task prompt and optional trained RTC context.")
    observation, _ = _prepare_request({key: request[key] for key in INPUT_KEYS})
    if "rtc" not in request:
        return observation, None, 0

    rtc = request["rtc"]
    if not isinstance(rtc, dict) or rtc.keys() != {"prefix", "committed_steps"}:
        raise ValueError("Invalid trained RTC context.")
    prefix = rtc["prefix"]
    delay = rtc["committed_steps"]
    if (not isinstance(prefix, np.ndarray) or prefix.ndim != 2 or prefix.shape[1] != MODEL_DIM
            or not 1 <= len(prefix) <= HORIZON or prefix.dtype != np.float32
            or not prefix.flags.c_contiguous or not np.isfinite(prefix).all()):
        raise ValueError("Trained RTC context requires a finite contiguous float32 prefix with 32 columns.")
    if type(delay) is not int or not 0 <= delay <= min(MAX_DELAY, len(prefix)):
        raise ValueError("Trained RTC delay must fit the committed prefix and the learned 24-step limit.")
    if delay == 0:
        return observation, None, 0
    padded = np.zeros((HORIZON, MODEL_DIM), dtype=np.float32)
    padded[:delay] = prefix[:delay]
    return observation, padded, delay


class TrainedRTCPolicy:
    def __init__(self, sample, *, expected_prompt=None):
        self.sample = sample
        self.expected_prompts = (expected_prompt,) if isinstance(expected_prompt, str) else expected_prompt

    def infer(self, request):
        observation, prefix, delay = prepare_request(request)
        if self.expected_prompts is not None and observation["prompt"] not in self.expected_prompts:
            raise ValueError("The request does not use the checkpoint's training prompt.")
        normalized, actions = self.sample(observation, prefix, delay)
        normalized = np.ascontiguousarray(normalized, dtype=np.float32)
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        if (normalized.shape != (HORIZON, MODEL_DIM) or not np.isfinite(normalized).all()
                or actions.shape != (HORIZON, ACTION_DIM) or not np.isfinite(actions).all()):
            raise ValueError("Trained RTC produced an invalid action chunk.")
        if delay and not np.array_equal(normalized[:delay], prefix[:delay]):
            raise ValueError("Trained RTC changed a committed model-space action.")
        return {
            "actions": actions,
            "rtc_normalized": normalized,
            "server_timing": {"rtc_guided": 0, "rtc_conditioned": int(delay > 0), "rtc_conditioned_steps": delay},
        }


def verify_recorded_preprocessing(policy, fixture, data_config, training_path):
    """Compare deployed transforms to the recorded RGB and training statistics."""
    from openpi import transforms
    from openpi.shared import normalize

    training = normalize.load(training_path)
    with np.load(fixture, allow_pickle=False) as pairs:
        state = pairs["state"][0]
        prepared = policy._input_transform({
            CAMERAS[0]: pairs["front"][0],
            CAMERAS[1]: pairs["wrist"][0],
            "observation/state": state,
            "prompt": str(pairs["prompt"][0]),
        })
        from_raw = policy._input_transform({
            CAMERAS[0]: pairs["front_raw"],
            CAMERAS[1]: pairs["wrist_raw"],
            "observation/state": state,
            "prompt": str(pairs["prompt"][0]),
        })
        for role in ("base_0_rgb", "left_wrist_0_rgb"):
            if not np.array_equal(prepared["image"][role], from_raw["image"][role]):
                raise ValueError(f"The live and recorded RGB preprocessing disagree for {role}.")
        if prepared["image_mask"]["right_wrist_0_rgb"]:
            raise ValueError("Expected the two recorded RGB inputs and a masked third camera.")
        reference = pairs["reference_action"][0]
    quantile = data_config.use_quantile_norm
    normalized = transforms.Normalize(training, use_quantiles=quantile)({"state": state, "actions": reference})
    if not np.array_equal(prepared["state"][:ACTION_DIM], normalized["state"]):
        raise ValueError("The deployed seven-axis input transform differs from the training normalization.")
    padded = np.pad(normalized["actions"], ((0, 0), (0, MODEL_DIM - ACTION_DIM)))
    actual = policy._output_transform({"state": prepared["state"], "actions": padded})["actions"]
    expected = transforms.Unnormalize(training, use_quantiles=quantile)(normalized)["actions"]
    if actual.shape != (HORIZON, ACTION_DIM) or not np.array_equal(actual, expected):
        raise ValueError("The deployed six-axis and J7 outputs differ from the original training units.")
    LOGGER.info("Verified both RGB pixel arrays and seven-axis input/output normalization against the training pair.")


def load_policy(repo, checkpoint, *, expected_prompt=None, cube_fixture=None, plush_fixture=None, joint_fixture=None,
                buttons_fixture=None):
    repo = repo.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != OPENPI_REVISION:
        raise ValueError("The checkout differs from the pinned OpenPI training revision.")
    sys.path[:0] = [str(repo / "src"), str(repo / "packages/openpi-client/src")]
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("OPENPI_DATA_HOME", str(PROJECT / "cache/openpi"))
    os.environ["OPENPI_TRAIN_RTC_MAX_DELAY"] = str(MAX_DELAY)

    import b601rs_openpi
    import jax
    import jax.numpy as jnp
    from openpi.models.model import Observation
    from openpi.policies import policy_config
    from openpi.training import config
    from openpi_train_rtc import TrainingRTCPi0

    if not Path(policy_config.__file__).resolve().is_relative_to(repo):
        raise ValueError("OpenPI was imported from outside the pinned checkout.")
    device = jax.devices()[0]
    if device.platform != "gpu" or not device.device_kind.startswith("NVIDIA "):
        raise RuntimeError("Learned RTC serving requires the CUDA inference environment.")
    b601rs_openpi.register_config()
    train_config = config.get_config(b601rs_openpi.CONFIG_NAME)
    policy = policy_config.create_trained_policy(train_config, checkpoint)
    if (not isinstance(policy._model, TrainingRTCPi0) or policy._model.rtc_max_delay != MAX_DELAY
            or (policy._model.action_horizon, policy._model.action_dim) != (HORIZON, MODEL_DIM)
            or policy._is_pytorch_model or policy._sample_kwargs):
        raise ValueError("Expected the learned 50×32 OpenPI JAX policy with its original ten integration steps.")

    if cube_fixture is not None:
        verify_recorded_preprocessing(policy, cube_fixture, train_config.data.create(train_config.assets_dirs, train_config.model),
                                      PROJECT / "deployment/cube_20261129/combined")
    if plush_fixture is not None:
        verify_recorded_preprocessing(policy, plush_fixture, train_config.data.create(train_config.assets_dirs, train_config.model),
                                      PLUSH_DEPLOYMENT)
    if joint_fixture is not None:
        verify_recorded_preprocessing(policy, joint_fixture, train_config.data.create(train_config.assets_dirs, train_config.model),
                                      JOINT_ROOT / "input")
    if buttons_fixture is not None:
        verify_recorded_preprocessing(policy, buttons_fixture,
                                      train_config.data.create(train_config.assets_dirs, train_config.model),
                                      BUTTONS_ROOT / "input")
    noise_source = np.random.default_rng()
    rng = jax.random.key(42)

    def sample(observation, prefix, delay):
        prepared = policy._input_transform(dict(observation))
        batched = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], prepared)
        inputs = Observation.from_dict(batched)
        noise = noise_source.standard_normal((1, HORIZON, MODEL_DIM), dtype=np.float32)
        options = {"noise": jnp.asarray(noise)}
        if prefix is not None:
            options.update(action_prefix=jnp.asarray(prefix)[None, ...], delay=jnp.asarray(delay, dtype=jnp.int32))
        raw = np.asarray(policy._sample_actions(rng, inputs, **options)[0])
        output = policy._output_transform({"state": np.asarray(inputs.state[0]), "actions": raw.copy()})
        return raw, output["actions"]

    return TrainedRTCPolicy(sample, expected_prompt=expected_prompt), device.device_kind


def warmup_observation(fixture):
    from openpi_client import image_tools

    with np.load(fixture, allow_pickle=False) as data:
        observations = data["source_step" if "source_step" in data else "indices"]
        if not len(observations):
            raise ValueError("The warm-up fixture contains no observations.")
        return int(observations[0]), {
            CAMERAS[0]: np.ascontiguousarray(image_tools.resize_with_pad(data["front"][0], 224, 224)),
            CAMERAS[1]: np.ascontiguousarray(image_tools.resize_with_pad(data["wrist"][0], 224, 224)),
            "observation/state": data["state"][0],
            "prompt": str(data["prompt"][0]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-step", type=int,
                        choices=(*PAPERBOX_SNAPSHOTS, *PAPERBOX30_RTC_CHECKPOINTS, REDCUBE_STEP,
                                 *CHECKPOINT_STEPS, *CUBE_RTC_CHECKPOINTS, PLUSH_RTC_STEP, *JOINT_STEPS, *BUTTONS_STEPS),
                        required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--print-checkpoint-sha256", action="store_true")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--paperbox8", action="store_true",
                          help="Use the pinned shared-host tissue-packet checkpoint and normalization profile.")
    profiles.add_argument("--paperbox30", action="store_true",
                          help="Use the pinned thirty-episode paperbox run on shared-host.")
    profiles.add_argument("--redcube8", action="store_true",
                          help="Use the pinned red-cube checkpoint at 1,172 updates, optionally migrated to shared-host.")
    profiles.add_argument("--cube-combined", action="store_true", help="Use the merged red and blue cube run.")
    profiles.add_argument("--plush", action="store_true", help="Use the reviewed 8088-step plush run.")
    profiles.add_argument("--plush-tissue", action="store_true", help="Use the joint plush and tissue run.")
    profiles.add_argument("--buttons", action="store_true", help="Use the reviewed four-button trained RTC run.")
    parser.add_argument("--norm-stats-sha256", help="Expected normalization SHA-256 for the red-cube checkpoint.")
    parser.add_argument("--snapshot-root", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Expected a TCP port between 1 and 65535.")
    if args.norm_stats_sha256 is not None and not args.redcube8:
        parser.error("--norm-stats-sha256 requires --redcube8.")
    if args.buttons:
        if (args.checkpoint_step not in BUTTONS_STEPS or args.snapshot_root is not None
                or args.repo not in (None, BUTTONS_REPO)):
            parser.error("--buttons requires its reviewed shared snapshot and pinned checkout.")
        checkpoint_run, norm_sha256 = BUTTONS_RUN, BUTTONS_NORM_SHA256
        checkpoint = BUTTONS_SNAPSHOTS / str(args.checkpoint_step)
        repo = BUTTONS_REPO
    elif args.plush_tissue:
        if (args.checkpoint_step not in JOINT_STEPS or args.snapshot_root is not None
                or args.repo not in (None, JOINT_REPO)):
            parser.error("--plush-tissue requires a verified joint snapshot and its pinned checkout.")
        checkpoint_run, norm_sha256 = JOINT_RUN, JOINT_NORM_SHA256
        checkpoint = JOINT_SNAPSHOTS[args.checkpoint_step]
        repo = JOINT_REPO
    elif args.plush:
        if (args.checkpoint_step != PLUSH_RTC_STEP or args.snapshot_root is not None
                or args.repo not in (None, PLUSH_DEPLOYMENT_REPO)):
            parser.error("--plush requires the reviewed shared snapshot and its pinned checkout.")
        checkpoint_run, norm_sha256 = PLUSH_RTC_RUN, PLUSH_NORM_SHA256
        checkpoint, repo = PLUSH_SNAPSHOT, PLUSH_DEPLOYMENT_REPO
    elif args.cube_combined:
        if (args.checkpoint_step not in CUBE_RTC_CHECKPOINTS or args.snapshot_root is not None
                or args.repo not in (None, CUBE_DEPLOYMENT_REPO)):
            parser.error("--cube-combined requires a reviewed snapshot and the A75 OpenPI checkout.")
        checkpoint_run, norm_sha256 = CUBE_RTC_RUN, CUBE_NORM_SHA256
        checkpoint = CUBE_RUN_ROOT / "inference_snapshots" / checkpoint_run / str(args.checkpoint_step)
        repo = args.repo or CUBE_DEPLOYMENT_REPO
    elif args.redcube8:
        if (args.checkpoint_step != REDCUBE_STEP or args.repo not in (None, REPO, PAPERBOX_REPO)
                or not re.fullmatch(r"[0-9a-f]{64}", args.norm_stats_sha256 or "")):
            parser.error("--redcube8 requires the pinned 1172-step snapshot and normalization SHA-256.")
        if args.snapshot_root is not None and not args.snapshot_root.is_absolute():
            parser.error("--redcube8 --snapshot-root must be the absolute directory containing the migrated 1172 snapshot.")
        checkpoint = REDCUBE_SNAPSHOT if args.snapshot_root is None else args.snapshot_root / str(REDCUBE_STEP)
        repo = args.repo or REPO
        checkpoint_run, norm_sha256 = REDCUBE_RUN, args.norm_stats_sha256
    elif args.paperbox30:
        if (args.checkpoint_step not in PAPERBOX30_RTC_CHECKPOINTS or args.snapshot_root is not None
                or args.repo not in (None, PAPERBOX_REPO)):
            parser.error("--paperbox30 requires a reviewed candidate at the verified shared-host path.")
        checkpoint_run, norm_sha256 = PAPERBOX30_RTC_RUN, PAPERBOX30_NORM_SHA256
        checkpoint = PAPERBOX30_RUN_ROOT / "inference_snapshots" / checkpoint_run / str(args.checkpoint_step)
        repo = PAPERBOX_REPO
    elif args.paperbox8:
        if (args.checkpoint_step not in PAPERBOX_SNAPSHOTS or args.snapshot_root is not None
                or args.repo not in (None, PAPERBOX_REPO)):
            parser.error("--paperbox8 accepts only steps 550 and 1000 at the pinned shared-host paths.")
        checkpoint = PAPERBOX_SNAPSHOTS[args.checkpoint_step]
        repo = PAPERBOX_REPO
        checkpoint_run = PAPERBOX_RUN
        norm_sha256 = PAPERBOX_NORM_SHA256
    else:
        if args.checkpoint_step not in CHECKPOINT_STEPS:
            parser.error("Select the training-run profile that owns the requested checkpoint.")
        checkpoint = (args.snapshot_root or SNAPSHOT_ROOT) / str(args.checkpoint_step)
        repo = args.repo or REPO
        checkpoint_run = CHECKPOINT_RUN
        norm_sha256 = NORM_SHA256
    if not args.print_checkpoint_sha256 and (args.fixture is None or not re.fullmatch(
            r"[0-9a-f]{64}", args.checkpoint_sha256 or "")):
        parser.error("Serving requires a held-out fixture and the pinned snapshot SHA-256.")

    digest = checkpoint_identity(checkpoint, args.checkpoint_step, paperbox8=args.paperbox8,
                                 paperbox30=args.paperbox30,
                                 redcube_norm_sha256=args.norm_stats_sha256,
                                 redcube_snapshot_root=args.snapshot_root if args.redcube8 else None,
                                 cube=args.cube_combined, plush=args.plush, plush_tissue=args.plush_tissue,
                                 buttons=args.buttons)
    if args.print_checkpoint_sha256:
        print(digest)
        return
    if digest != args.checkpoint_sha256:
        raise ValueError("The learned RTC snapshot differs from the pinned SHA-256.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    expected_prompt = REDCUBE_PROMPT if args.redcube8 else PAPERBOX_PROMPT if args.paperbox30 else None
    if args.cube_combined:
        expected_prompt = CUBE_PROMPTS
    elif args.plush:
        expected_prompt = PLUSH_PROMPT
    elif args.plush_tissue:
        expected_prompt = (PLUSH_PROMPT, PAPERBOX_PROMPT)
    elif args.buttons:
        expected_prompt = BUTTONS_PROMPTS
    model, device_name = load_policy(repo, checkpoint, expected_prompt=expected_prompt,
                                     cube_fixture=args.fixture if args.cube_combined else None,
                                     plush_fixture=args.fixture if args.plush else None,
                                     joint_fixture=args.fixture if args.plush_tissue else None,
                                     buttons_fixture=args.fixture if args.buttons else None)
    index, observation = warmup_observation(args.fixture)
    timings = []
    prefix = None
    for delay in (0, 18, 0, 18):
        request = observation if delay == 0 else {**observation, "rtc": {"prefix": prefix, "committed_steps": delay}}
        started = perf_counter()
        result = model.infer(request)
        timings.append((perf_counter() - started) * 1000.0)
        prefix = result["rtc_normalized"]
    metadata = server_metadata(digest, None, args.checkpoint_step)
    metadata.update(checkpoint_run=checkpoint_run, rtc_implementation="trained", rtc_max_delay=MAX_DELAY,
                    norm_stats_sha256=norm_sha256, device_kind=device_name, rgb224_warmup_ms=sum(timings))
    LOGGER.info("Stock and learned RTC warmed on held-out RGB224 frame %d. Warm calls %.1f and %.1f ms.",
                index, *timings[-2:])
    LOGGER.info("Ready learned RTC %d updates on %s at %s:%d. Checkpoint SHA-256 %s.",
                args.checkpoint_step, device_name, LOOPBACK, args.port, digest)
    build_server(model, args.port, metadata).serve_forever()


if __name__ == "__main__":
    main()
