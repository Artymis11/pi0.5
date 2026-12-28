"""Serve and replay a sealed B601-RS OpenPI policy on a dedicated GPU."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen


PROJECT = Path("/root/autodl-tmp/pi05")
RUN_NAME = "pi05_b601rs_20261120_b4"
CHECKPOINT_STEP = 20000
CHECKPOINT = PROJECT / "runs/inference_snapshots" / RUN_NAME / str(CHECKPOINT_STEP)
CHECKPOINT_PATH = CHECKPOINT.relative_to(PROJECT).as_posix()
CHECKPOINTS = {
    5000: PROJECT / "runs/inference_baselines" / RUN_NAME / "4999",
    20000: CHECKPOINT,
    29000: PROJECT / "runs/recovery_baselines" / RUN_NAME / "29000",
    30000: PROJECT / "runs/checkpoints/pi05_b601rs_full/pi05_b601rs_20261126_combined_from_base/29999",
}
OPENPI_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
SCHEMA = "pi05-b601rs-live-v1"
LOOPBACK = "127.0.0.1"
SOURCE_HZ = 30
HORIZON = 50
ACTION_DIM = 7
STATE_DIM = 7
NORM_STATS = Path("assets/local/pi05_b601rs_train/norm_stats.json")
CAMERAS = ("observation/image", "observation/wrist_image")
INPUT_KEYS = set(CAMERAS) | {"observation/state", "prompt"}


def require_committed_checkpoint(checkpoint, checkpoint_step):
    if checkpoint.resolve() != CHECKPOINTS[checkpoint_step].resolve():
        raise ValueError(f"Select the committed directory for the {checkpoint_step:,}-step policy.")
    if checkpoint_step == 5000:
        # The verified 5k model was preserved as an inference snapshot.
        parameter_files = (checkpoint / "params/_METADATA", checkpoint / "params/manifest.ocdbt")
        if any(not path.is_file() or path.is_symlink() or path.stat().st_size == 0 for path in parameter_files):
            raise FileNotFoundError("The preserved 5,000-step parameter snapshot is incomplete.")
        return
    root_metadata = checkpoint / "_CHECKPOINT_METADATA"
    item_metadata = (checkpoint / "params/_METADATA", checkpoint / "train_state/_METADATA")
    if (any(not path.is_file() or path.is_symlink() or path.stat().st_size == 0
            for path in (root_metadata, *item_metadata))
            or (checkpoint / "train_state").is_symlink()):
        raise FileNotFoundError("The Orbax commit or one of its state items is missing.")
    commit_time = json.loads(root_metadata.read_text(encoding="utf-8")).get("commit_timestamp_nsecs")
    if type(commit_time) is not int or commit_time <= 0:
        raise ValueError("The Orbax checkpoint has no positive commit timestamp.")


def checkpoint_manifest(checkpoint, checkpoint_step=CHECKPOINT_STEP):
    if checkpoint_step not in CHECKPOINTS or checkpoint.name != CHECKPOINTS[checkpoint_step].name or checkpoint.is_symlink():
        raise ValueError("Select the sealed directory for the requested training step.")
    if checkpoint_step != CHECKPOINT_STEP:
        require_committed_checkpoint(checkpoint, checkpoint_step)
    if not (checkpoint / NORM_STATS).is_file():
        raise FileNotFoundError(f"Checkpoint normalization statistics are missing: {NORM_STATS}")
    files = {}
    for name in ("params", "assets"):
        subtree = checkpoint / name
        if not subtree.is_dir() or subtree.is_symlink():
            raise FileNotFoundError(f"Missing regular checkpoint directory: {subtree}")
        entries = sorted(subtree.rglob("*"))
        if not entries:
            raise ValueError(f"Empty checkpoint directory: {subtree}")
        for path in entries:
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Unexpected checkpoint object: {path}")
            if path.is_dir():
                continue
            with path.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            files[path.relative_to(checkpoint).as_posix()] = {"bytes": path.stat().st_size, "sha256": digest}
    document = {"checkpoint_step": checkpoint_step, "files": files, "schema_version": 1}
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def server_metadata(identity, noise_seed, checkpoint_step=CHECKPOINT_STEP):
    return {
        "schema": SCHEMA,
        "checkpoint_step": checkpoint_step,
        "checkpoint_sha256": identity,
        "source_hz": SOURCE_HZ,
        "action_horizon": HORIZON,
        "action_dim": ACTION_DIM,
        "state_dim": STATE_DIM,
        "state_coordinates": "b601rs_native_motor_deg",
        "action_coordinates": "b601rs_recorded_targets_deg",
        "openpi_revision": OPENPI_REVISION,
        "stateless": True,
        "smoke_noise_seed": noise_seed,
    }


class B601RSWebsocketPolicy:
    def __init__(self, policy, noise_seed):
        import numpy as np

        self.policy = policy
        self.noise = None if noise_seed is None else np.random.default_rng(noise_seed).standard_normal(
            (HORIZON, 32), dtype=np.float32,
        )

    def infer(self, observation):
        import numpy as np

        if not isinstance(observation, dict) or set(observation) != INPUT_KEYS:
            raise ValueError("Expected two images, seven-axis state and a task prompt.")
        for key in CAMERAS:
            image = observation[key]
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.shape not in {(224, 224, 3), (480, 640, 3)}):
                raise ValueError(f"Invalid HWC RGB uint8 image: {key}")
        state = observation["observation/state"]
        if not isinstance(state, np.ndarray) or state.shape != (STATE_DIM,) or state.dtype != np.float32:
            raise ValueError("Expected seven float32 positions in observation/state.")
        if not np.isfinite(state).all():
            raise ValueError("Non-finite state position.")
        prompt = observation["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected the task prompt as a nonempty string.")
        result = self.policy.infer(observation, noise=self.noise)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
            raise ValueError("Invalid B601-RS action block from model.")
        return {**result, "actions": actions}


def serve(args):
    expected = args.manifest.read_bytes()
    actual = checkpoint_manifest(args.checkpoint, args.checkpoint_step)
    if actual != expected:
        raise ValueError("The checkpoint differs from the source manifest.")
    if (args.checkpoint / "model.safetensors").exists():
        raise ValueError("The sealed checkpoint must use the OpenPI JAX params tree.")
    identity = sha256(actual).hexdigest()
    revision = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != OPENPI_REVISION:
        raise ValueError("The installed repository is not the pinned OpenPI revision.")
    os.environ.setdefault("OPENPI_DATA_HOME", str(PROJECT / "cache/openpi"))
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import b601rs_openpi
    import jax
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config

    if not Path(policy_config.__file__).resolve().is_relative_to(args.repo.resolve()):
        raise ValueError("The interpreter did not import OpenPI from the verified repository.")
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError(f"This serving process requires a CUDA GPU, found {device.platform}.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("OpenPI CUDA ready: %s; manifest SHA-256: %s", device.device_kind, identity)
    b601rs_openpi.register_config()
    policy = policy_config.create_trained_policy(config.get_config(b601rs_openpi.CONFIG_NAME), args.checkpoint)
    validated_policy = B601RSWebsocketPolicy(policy, args.smoke_noise_seed)
    warmup_start = time.monotonic()
    warmup_index, warmup_observation = replay_observations(args.fixture)[0]
    validated_policy.infer(warmup_observation)
    warmup_ms = (time.monotonic() - warmup_start) * 1000
    metadata = server_metadata(identity, args.smoke_noise_seed, args.checkpoint_step)
    metadata.update(device_kind=device.device_kind, rgb224_warmup_ms=warmup_ms)
    server = websocket_policy_server.WebsocketPolicyServer(
        validated_policy, host=LOOPBACK, port=args.port, metadata=metadata,
    )
    logging.info("Recorded RGB224 warm-up passed at held-out index %d in %.1f ms", warmup_index, warmup_ms)
    logging.info("Loaded %d-step policy; serving %s:%d", args.checkpoint_step, LOOPBACK, args.port)
    server.serve_forever()


def replay_observations(path):
    import numpy as np
    from openpi_client import image_tools

    with np.load(path, allow_pickle=False) as fixture:
        arrays = [fixture[key] for key in ("indices", "front", "wrist", "state", "prompt")]
    samples = []
    for index, front, wrist, state, prompt in zip(*arrays, strict=True):
        samples.append((int(index), {
            CAMERAS[0]: np.ascontiguousarray(image_tools.resize_with_pad(front, 224, 224)),
            CAMERAS[1]: np.ascontiguousarray(image_tools.resize_with_pad(wrist, 224, 224)),
            "observation/state": state,
            "prompt": str(prompt),
        }))
    if not samples:
        raise ValueError("The replay fixture contains no observations.")
    return samples


def smoke(args):
    import numpy as np
    from openpi_client import msgpack_numpy
    from websockets.sync.client import connect

    manifest = args.manifest.read_bytes()
    if json.loads(manifest).get("checkpoint_step") != args.checkpoint_step:
        raise ValueError("The replay manifest belongs to a different checkpoint step.")
    endpoint = f"{LOOPBACK}:{args.port}"
    with urlopen(f"http://{endpoint}/healthz", timeout=args.timeout) as health:
        if health.status != 200 or health.read(32).strip() != b"OK":
            raise RuntimeError("The native OpenPI health endpoint did not return OK.")
    metadata_required = server_metadata(sha256(manifest).hexdigest(), args.smoke_noise_seed, args.checkpoint_step)
    samples = replay_observations(args.fixture)
    previous_actions = {}
    measurements = []
    packer = msgpack_numpy.Packer()
    with connect(f"ws://{endpoint}", compression=None, max_size=None, open_timeout=args.timeout) as socket:
        metadata = msgpack_numpy.unpackb(socket.recv(timeout=args.timeout))
        if any(metadata.get(key) != value for key, value in metadata_required.items()):
            raise ValueError("Received different server metadata, checkpoint or sampling mode.")
        for repeat in range(args.repeats):
            for index, sample in samples:
                start = time.perf_counter_ns()
                request = packer.pack(sample)
                sent = time.perf_counter_ns()
                socket.send(request)
                reply = socket.recv(timeout=args.timeout)
                received = time.perf_counter_ns()
                if isinstance(reply, str):
                    raise RuntimeError(f"OpenPI replay failed for frame {index}.")
                result = msgpack_numpy.unpackb(reply)
                unpacked = time.perf_counter_ns()
                actions = np.asarray(result["actions"])
                if actions.shape != (HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
                    raise ValueError(f"Malformed replay action block at frame {index}.")
                if args.smoke_noise_seed is not None:
                    np.testing.assert_array_equal(previous_actions.setdefault(index, actions), actions)
                measurements.append({
                    "fixture_index": index,
                    "repeat": repeat,
                    "pack_ms": (sent - start) / 1e6,
                    "wire_roundtrip_ms": (received - sent) / 1e6,
                    "unpack_ms": (unpacked - received) / 1e6,
                    "cloud_infer_ms": float(result["server_timing"]["infer_ms"]),
                    "request_bytes": len(request),
                    "response_bytes": len(reply),
                    "action_shape": list(actions.shape),
                    "action_min": float(actions.min()),
                    "action_max": float(actions.max()),
                })
    statistics = {
        metric: {"p50": float(np.percentile([row[metric] for row in measurements], 50)),
                 "p95": float(np.percentile([row[metric] for row in measurements], 95))}
        for metric in ("cloud_infer_ms", "wire_roundtrip_ms")
    }
    print(json.dumps({
        "metadata": metadata,
        "first_call": measurements[0],
        "warm_call_latency_ms": statistics,
        "measurements": measurements,
    }, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="mode")
    manifest = commands.add_parser("manifest", help="Print the canonical source manifest without modifying the source.")
    manifest.add_argument("--checkpoint", type=Path)
    server = commands.add_parser("serve", help="Verify the checkpoint and serve native OpenPI on loopback.")
    server.add_argument("--checkpoint", type=Path)
    server.add_argument("--repo", type=Path, default=PROJECT / "repo")
    replay = commands.add_parser("smoke", help="Replay recorded observations through the native protocol.")
    replay.add_argument("--repeats", type=int, default=4)
    replay.add_argument("--timeout", type=float, default=180.0)
    for command in (manifest, server, replay):
        command.add_argument("--checkpoint-step", type=int, choices=CHECKPOINTS, default=CHECKPOINT_STEP)
    for command in (server, replay):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--fixture", type=Path, required=True)
        command.add_argument("--port", type=int, default=8000)
        command.add_argument("--smoke-noise-seed", type=int, help="Reproducible test deployment only.")
    args = parser.parse_args()
    if args.mode in {"manifest", "serve"} and args.checkpoint is None:
        args.checkpoint = CHECKPOINTS[args.checkpoint_step]
    if args.mode == "manifest":
        sys.stdout.buffer.write(checkpoint_manifest(args.checkpoint, args.checkpoint_step))
        return
    if not 1 <= args.port <= 65535 or (args.smoke_noise_seed is not None and args.smoke_noise_seed < 0):
        parser.error("Specify a valid port and a nonnegative smoke noise seed.")
    if args.mode == "serve":
        serve(args)
    else:
        if args.repeats < 1 or not 0 < args.timeout < float("inf"):
            parser.error("Replay repeats and timeout must be positive.")
        smoke(args)


if __name__ == "__main__":
    main()
