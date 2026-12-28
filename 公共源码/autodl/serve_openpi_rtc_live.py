"""Serve a sealed B601-RS policy with request-scoped Guided RTC."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
import time

import msgpack
import numpy as np

from openpi_rtc_sampler import CHECKPOINT_IDENTITIES, HORIZON, MODEL_DIM, load_openpi_sampler, prefix_from_queue
from serve_openpi_20000 import (
    ACTION_DIM,
    CAMERAS,
    INPUT_KEYS,
    LOOPBACK,
    PROJECT,
    STATE_DIM,
    replay_observations,
    server_metadata,
)


DEFAULT_CHECKPOINT_STEP = 30000
RTC_GUIDANCE = 10.0
RTC_BLEND_STEPS = 8
IMAGE_SHAPE = (224, 224, 3)
MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
LOGGER = logging.getLogger(__name__)


def _decode_array(value):
    if b"__npgeneric__" in value:
        raise ValueError("RTC does not accept serialized NumPy scalars.")
    if b"__ndarray__" not in value:
        return value

    shape = value.get(b"shape")
    dtype = value.get(b"dtype")
    data = value.get(b"data")
    if (value[b"__ndarray__"] is not True or not isinstance(shape, list) or not isinstance(data, bytes)
            or any(type(size) is not int or size <= 0 for size in shape)):
        raise ValueError("Invalid MsgPack array.")

    if dtype == "|u1" and shape == list(IMAGE_SHAPE):
        result_dtype = np.uint8
    elif dtype == "<f4" and (
        shape == [STATE_DIM]
        or (len(shape) == 2 and type(shape[0]) is int and 1 <= shape[0] <= HORIZON and shape[1] == MODEL_DIM)
    ):
        result_dtype = np.float32
    else:
        raise ValueError("Unsupported observation or RTC array shape or dtype.")

    if len(data) != math.prod(shape) * np.dtype(result_dtype).itemsize:
        raise ValueError("Invalid MsgPack array length.")
    return np.frombuffer(data, dtype=result_dtype).reshape(shape)


def decode_request(frame):
    if not isinstance(frame, bytes) or not 1 <= len(frame) <= MAX_REQUEST_BYTES:
        raise ValueError("Expected a bounded binary MsgPack observation.")
    return msgpack.unpackb(
        frame, raw=False, object_hook=_decode_array, max_str_len=8192,
        max_bin_len=MAX_REQUEST_BYTES, max_array_len=4, max_map_len=16, max_ext_len=0,
    )


def _array(value, shape, dtype):
    return isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype


def _prepare_request(request):
    if not isinstance(request, dict) or request.keys() not in (INPUT_KEYS, INPUT_KEYS | {"rtc"}):
        raise ValueError("Expected two images, seven-axis state, a task prompt and optional RTC context.")
    observation = {key: request[key] for key in INPUT_KEYS}
    for camera in CAMERAS:
        if not _array(observation[camera], IMAGE_SHAPE, np.uint8):
            raise ValueError(f"Expected uint8 RGB224 at {camera}.")
    state = observation["observation/state"]
    if not _array(state, (STATE_DIM,), np.float32) or not np.isfinite(state).all():
        raise ValueError("Expected seven finite float32 feedback angles.")
    prompt = observation["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty task prompt.")

    if "rtc" not in request:
        return observation, None
    rtc = request["rtc"]
    if not isinstance(rtc, dict) or rtc.keys() != {"prefix", "committed_steps"}:
        raise ValueError("Invalid RTC context.")
    prefix = rtc["prefix"]
    committed = rtc["committed_steps"]
    if (not isinstance(prefix, np.ndarray) or prefix.ndim != 2 or prefix.shape[1] != MODEL_DIM
            or not 1 <= len(prefix) <= HORIZON or prefix.dtype != np.float32
            or not prefix.flags.c_contiguous or not np.isfinite(prefix).all()):
        raise ValueError("RTC prefix must be contiguous finite float32 with 1 to 50 rows and 32 columns.")
    if type(committed) is not int or not 0 <= committed <= HORIZON:
        raise ValueError("RTC committed_steps must be an integer between 0 and 50.")
    return observation, prefix_from_queue(prefix, committed, RTC_BLEND_STEPS)


class B601RSRTCPolicy:
    """Keep continuation in the request and return every new model-space chunk."""

    def __init__(self, sampler, *, stock_only=False):
        self.sampler = sampler
        self.stock_only = stock_only

    def infer(self, request):
        observation, rtc = _prepare_request(request)
        if self.stock_only and "rtc" in request:
            raise ValueError("Stock inference expects a request without RTC context.")
        prepared = self.sampler.prepare(observation)
        noise = np.random.default_rng().standard_normal((1, HORIZON, MODEL_DIM), dtype=np.float32)
        if rtc is None:
            sample = self.sampler.stock(prepared, noise)
        else:
            target, weights = rtc
            sample = self.sampler.guided(prepared, noise, target, weights, RTC_GUIDANCE)

        actions = np.ascontiguousarray(sample.actions)
        if not _array(actions, (HORIZON, ACTION_DIM), np.float32) or not np.isfinite(actions).all():
            raise ValueError("RTC returned an invalid action chunk.")
        result = {
            "actions": actions,
            "server_timing": {"rtc_guided": int(rtc is not None)},
        }
        if not self.stock_only:
            normalized = np.ascontiguousarray(sample.raw[0])
            if not _array(normalized, (HORIZON, MODEL_DIM), np.float32) or not np.isfinite(normalized).all():
                raise ValueError("RTC returned an invalid normalized action chunk.")
            result["rtc_normalized"] = normalized
        return result


def build_server(policy, port, metadata):
    # The pinned OpenPI handler replaces supplied timing keys and has an
    # unrestricted message size. Keep its server and health endpoint, with a
    # bounded handler that preserves the RTC flag in the existing timing map.
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer, _health_check
    from openpi_client import msgpack_numpy
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed
    import os

    activity_path = os.environ.get("OPENPI_ACTIVITY_FILE")
    activity_file = Path(activity_path) if activity_path else None

    class RTCServer(WebsocketPolicyServer):
        async def run(self):
            async with serve(
                self._handler, self._host, self._port, compression=None,
                max_size=MAX_REQUEST_BYTES, max_queue=2, process_request=_health_check,
            ) as listener:
                await listener.serve_forever()

        async def _handler(self, websocket):
            pack = msgpack_numpy.Packer().pack
            previous_total = None
            try:
                await websocket.send(pack(self._metadata))
                while True:
                    started = time.monotonic()
                    observation = decode_request(await websocket.recv())
                    policy_started = time.monotonic()
                    result = self._policy.infer(observation)
                    timings = result["server_timing"]
                    timings["infer_ms"] = (time.monotonic() - policy_started) * 1000.0
                    if previous_total is not None:
                        timings["prev_total_ms"] = previous_total
                    reply = pack(result)
                    if len(reply) > MAX_RESPONSE_BYTES:
                        raise ValueError("RTC reply exceeds the allowed packet size.")
                    await websocket.send(reply)
                    if activity_file is not None:
                        try:
                            activity_file.touch()
                        except OSError:
                            LOGGER.exception("Could not update the AutoDL inference activity marker.")
                    previous_total = (time.monotonic() - started) * 1000.0
            except ConnectionClosed:
                return
            except (ValueError, TypeError):
                LOGGER.warning("Rejecting an invalid RTC request or result.", exc_info=True)
                await websocket.close(code=1008, reason="Invalid RTC request or result")
            except Exception:
                LOGGER.exception("RTC inference failed")
                await websocket.close(code=1011, reason="RTC inference failed")

    return RTCServer(policy, host=LOOPBACK, port=port, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=PROJECT / "repo")
    parser.add_argument("--checkpoint-step", type=int, choices=tuple(CHECKPOINT_IDENTITIES),
                        default=DEFAULT_CHECKPOINT_STEP)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--stock-only", action="store_true",
                        help="Serve ordinary OpenPI actions without RTC context or normalized RTC replies.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Expected a TCP port between 1 and 65535.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sampler = load_openpi_sampler(args.repo, args.manifest, args.checkpoint_step)
    model = B601RSRTCPolicy(sampler, stock_only=args.stock_only)
    index, observation = replay_observations(args.fixture)[0]
    started = time.monotonic()
    initial = model.infer(observation)
    if initial["server_timing"]["rtc_guided"] != 0:
        raise RuntimeError("Stock inference must pass warm-up.")
    if not args.stock_only:
        guided = model.infer({
            **observation,
            "rtc": {"prefix": initial["rtc_normalized"], "committed_steps": 18},
        })
        if guided["server_timing"]["rtc_guided"] != 1:
            raise RuntimeError("Guided RTC must pass warm-up.")
    elapsed_ms = (time.monotonic() - started) * 1000.0
    metadata = server_metadata(sampler.checkpoint_sha256, None, args.checkpoint_step)
    metadata.update(device_kind=sampler.device, rgb224_warmup_ms=elapsed_ms)
    if not args.stock_only:
        metadata["rtc_guidance"] = RTC_GUIDANCE
    mode = "stock" if args.stock_only else f"Guided RTC {RTC_GUIDANCE:g} (blend {RTC_BLEND_STEPS})"
    LOGGER.info("%s warmed on held-out RGB224 frame %d in %.1f ms", mode, index, elapsed_ms)
    LOGGER.info("Ready %dk %s at %s:%d. Checkpoint SHA-256 %s.",
                args.checkpoint_step // 1000, mode, LOOPBACK, args.port,
                sampler.checkpoint_sha256)
    build_server(model, args.port, metadata).serve_forever()


if __name__ == "__main__":
    main()
