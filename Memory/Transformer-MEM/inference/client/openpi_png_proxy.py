"""Forward ordinary OpenPI requests over an SSH leg using lossless RGB224 PNG."""

from __future__ import annotations

import argparse
import asyncio
from hashlib import sha256
from io import BytesIO
from fractions import Fraction
from functools import lru_cache
import json
import logging
import math
import os
import re
import struct
import sys
import time
from uuid import uuid4

import msgpack
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import WebSocketException
from websockets.protocol import State


# On Windows the SSH supervisor records QueryPerformanceCounter timestamps.
_phase_now_ns = time.perf_counter_ns if sys.platform == 'win32' else time.monotonic_ns


CHECKPOINTS = {
    5000: "43dd81ee830f0f747f8f75f23449ee7c1b06ae9b3902a1f9968fbc3c872ed533",
    30000: "1a43aa447aa62357c18b1d7f76ade47430c4a84794769652e41ebb06fede2d80",
}
BUTTONS_RUN = "mem_raw_640_frozen8810"
BUTTONS_NORM_SHA256 = "6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33"
TRAINED_RTC_RUN = "pi05_b601rs_20261127_combined_trained_rtc"
TRAINED_RTC_STEPS = (5000, 10000, 11000, 15000, 20000, 25000, 26000, 30000)
PAPERBOX_RTC_RUN = "pi05_b601rs_20261128_paperbox8_rtc_b32"
PAPERBOX_RTC_STEPS = (550, 1000)
PAPERBOX_NORM_SHA256 = "5b3ad0a210755723904c8543f4b2ff4c7394fc4fa58a8f6c353ceab834692564"
PAPERBOX30_RTC_RUN = "pi05_b601rs_20261129_paperbox30_rtc_b32_phase"
PAPERBOX30_RTC_CHECKPOINTS = (50, 150, 500, 1200, 2300, 3506)
PAPERBOX30_NORM_SHA256 = "07f0048dd306b20a487e71387da6e619ce162b791f678786d8c8597e68b7e9e7"
REDCUBE_RTC_RUN = "pi05_b601rs_20261128_redcube8_rtc_b32"
CUBE_RTC_RUN = "pi05_b601rs_20261129_cube_combined38_rtc_b32"
CUBE_NORM_SHA256 = "2cff5678ce764cdbaa1c3e499615d40c71d8f4caa42a5489fc472d3a532a5eff"
PLUSH_RTC_RUN = "pi05_b601rs_20261130_plush70_fullfsdp_b32"
PLUSH_NORM_SHA256 = "d7dba6e4f9e54331b99dde0a025d62d02010c7c955a875028f1fb001728d0bb8"
JOINT_RTC_RUN = "pi05_b601rs_20261130_plush85_tissue50_fullfsdp_b32"
JOINT_NORM_SHA256 = "a91f27361486f8c0decdbb8cfd8b33e69698697661a39ebea609d8090620d2ff"
RTC_STEPS_BY_RUN = {
    TRAINED_RTC_RUN: TRAINED_RTC_STEPS,
    PAPERBOX_RTC_RUN: PAPERBOX_RTC_STEPS,
    PAPERBOX30_RTC_RUN: PAPERBOX30_RTC_CHECKPOINTS,
    REDCUBE_RTC_RUN: (1172,),
    CUBE_RTC_RUN: (3250, 4811),
    PLUSH_RTC_RUN: (8088,),
    JOINT_RTC_RUN: (4500, 13663),
    BUTTONS_RUN: (640,),
}
OPENPI_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
DEPLOYMENT_METADATA = {
    "deployment_transport": "ssh-png",
    "image_codec": "png3-lossless",
    "payload_integrity": "sha256-original-msgpack",
}
PROXY_PROTOCOL = "openpi-rgb224-png-v1"
PNG_CODEC = DEPLOYMENT_METADATA["image_codec"]
JPEGLS_CODEC = "jpegls-green-lossless"
CODEC_PROTOCOLS = {PNG_CODEC: PROXY_PROTOCOL, JPEGLS_CODEC: "openpi-rgb224-jpegls-green-v1"}
CAMERAS = ("observation/image", "observation/wrist_image")
OBSERVATION_KEYS = {"mem", "observation/state", "prompt", *CAMERAS}
ARRAY_KEYS = {b"__ndarray__", b"data", b"dtype", b"shape"}
IMAGE_SIZE = (224, 224)
RGB_SHAPE = [*IMAGE_SIZE, 3]
RGB_BYTES = math.prod(RGB_SHAPE)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_HEADER = struct.pack("!IIBBBBB", *IMAGE_SIZE, 8, 2, 0, 0, 0)
MAX_PNG_BYTES = RGB_BYTES + 8192
# Fixed JPEG-LS frame and scan headers emitted by FFmpeg for an RGB24 224x224
# lossless line-interleaved image, with default coding parameters and no tables.
JPEGLS_HEADER = bytes.fromhex("ffd8 fff7 0011 08 00e0 00e0 03 011100 021100 031100 "
                             "ffda 000c 03 0100 0200 0300 00 01 00")
JPEGLS_MARKER = re.compile(b"\xff[\x80-\xff]")
MAX_JPEGLS_BYTES = 2 * RGB_BYTES
MAX_REQUEST_BYTES = 3 * 1024 * 1024
MAX_REPLY_BYTES = 64 * 1024
CONNECT_TIMEOUT_S = 5.0
DEFAULT_REQUEST_TIMEOUT_S = 1.25
LOGGER = logging.getLogger("openpi_png_proxy")


def _unpack(frame, maximum):
    if not isinstance(frame, bytes) or not 1 <= len(frame) <= maximum:
        raise ValueError("Expected a bounded binary MsgPack frame.")
    return msgpack.unpackb(
        frame, raw=False, max_map_len=32, max_bin_len=maximum,
        max_array_len=64, max_str_len=8192, max_ext_len=0,
    )


def _packet_timeout(raw, request_timeout, local, checkpoint_run):
    # Only a stationary MEM handoff carries five earlier pairs in addition
    # to the current view. Live motor packets retain their original deadline.
    if not local or checkpoint_run != BUTTONS_RUN or request_timeout != DEFAULT_REQUEST_TIMEOUT_S:
        return request_timeout
    if len(raw) <= 2 * RGB_BYTES + 16384:
        return request_timeout
    msg = _unpack(raw, MAX_REQUEST_BYTES)
    mem = msg.get("mem") if isinstance(msg, dict) else None
    if (isinstance(mem, dict) and mem.get("op") == "plan" and "rtc" not in msg
            and isinstance(mem.get("prior"), list) and len(mem["prior"]) == 5):
        return 4.5  # below the plan client's five-second receive limit
    return request_timeout


def _validate_observation(observation):
    if not isinstance(observation, dict) or observation.keys() not in (
        OBSERVATION_KEYS, OBSERVATION_KEYS | {"rtc"},
    ):
        raise ValueError("Expected a dual-camera OpenPI observation.")


def _encode_jpegls(pixels):
    import av
    import numpy as np

    values = np.frombuffer(pixels, np.uint8).reshape(RGB_SHAPE).copy()
    values[..., 0] -= values[..., 1] - 128
    values[..., 2] -= values[..., 1] - 128
    encoder = av.CodecContext.create("jpegls", "w")
    encoder.width, encoder.height = IMAGE_SIZE
    encoder.pix_fmt = "rgb24"
    encoder.thread_count = 1
    encoder.time_base = Fraction(1, 30)
    packets = encoder.encode(av.VideoFrame.from_ndarray(values, format="rgb24"))
    if len(packets) != 1 or packets[0].size > MAX_JPEGLS_BYTES:
        raise ValueError("Unexpected JPEG-LS frame output.")
    return bytes(packets[0])


def _decode_jpegls(blob):
    import av

    if (not isinstance(blob, bytes) or not len(JPEGLS_HEADER) + 2 < len(blob) <= MAX_JPEGLS_BYTES
            or not blob.startswith(JPEGLS_HEADER) or not blob.endswith(b"\xff\xd9")
            or JPEGLS_MARKER.search(blob, len(JPEGLS_HEADER), len(blob) - 1)):
        raise ValueError("Expected one bounded, lossless RGB224 JPEG-LS scan.")
    decoder = av.CodecContext.create("jpegls", "r")
    decoder.thread_count = 1
    try:
        frames = decoder.decode(av.Packet(blob))
    except av.FFmpegError as error:
        raise ValueError("Invalid RGB224 JPEG-LS image.") from error
    if (len(frames) != 1 or frames[0].is_corrupt
            or (frames[0].width, frames[0].height) != IMAGE_SIZE):
        raise ValueError("Unexpected RGB224 JPEG-LS decoder output.")
    values = frames[0].to_ndarray(format="rgb24")
    values[..., 0] += values[..., 1] - 128
    values[..., 2] += values[..., 1] - 128
    return values.tobytes()


@lru_cache(maxsize=1)
def _warm_jpegls():
    sample = bytes(RGB_BYTES)
    if _decode_jpegls(_encode_jpegls(sample)) != sample:
        raise ValueError("Lossless JPEG-LS startup check failed.")


def _check_codec(image_codec, checkpoint_run):
    if image_codec == PNG_CODEC:
        return
    if checkpoint_run != REDCUBE_RTC_RUN or image_codec != JPEGLS_CODEC:
        raise ValueError("Unsupported lossless codec for this checkpoint run.")
    _warm_jpegls()


def compress_packet(original, image_codec=PNG_CODEC):
    if image_codec not in CODEC_PROTOCOLS:
        raise ValueError("Unknown lossless image codec.")
    observation = _unpack(original, MAX_REQUEST_BYTES)
    _validate_observation(observation)
    for camera in CAMERAS:
        array = observation[camera]
        if (not isinstance(array, dict) or array.keys() != ARRAY_KEYS or array[b"__ndarray__"] is not True
                or array[b"dtype"] != "|u1" or array[b"shape"] != RGB_SHAPE
                or not isinstance(array[b"data"], bytes) or len(array[b"data"]) != RGB_BYTES):
            raise ValueError("Expected an HWC RGB224 uint8 camera array.")
        if image_codec == JPEGLS_CODEC:
            observation[camera] = _encode_jpegls(array[b"data"])
            continue
        with Image.frombytes("RGB", IMAGE_SIZE, array[b"data"]) as image:
            output = BytesIO()
            image.save(output, format="PNG", compress_level=3)
            if output.tell() > MAX_PNG_BYTES:
                raise ValueError("Encoded camera PNG exceeds the transport budget.")
            observation[camera] = output.getvalue()
    return msgpack.packb((sha256(original).digest(), observation), use_bin_type=True)


def _decode_png(blob):
    # Only the chunks emitted by this encoder are allowed. Ancillary chunks
    # could otherwise decompress unrelated metadata before the pixel bound.
    if (not isinstance(blob, bytes) or not 45 <= len(blob) <= MAX_PNG_BYTES
            or not blob.startswith(PNG_SIGNATURE)):
        raise ValueError("Expected a bounded RGB224 PNG.")
    offset = len(PNG_SIGNATURE)
    size, name = struct.unpack_from("!I4s", blob, offset)
    if size != len(PNG_HEADER) or name != b"IHDR" or blob[offset + 8:offset + 8 + size] != PNG_HEADER:
        raise ValueError("Expected noninterlaced 8-bit RGB224 PNG.")
    offset += 12 + size
    has_data = False
    while offset + 12 <= len(blob):
        size, name = struct.unpack_from("!I4s", blob, offset)
        offset += 12 + size
        if offset > len(blob):
            break
        if name == b"IDAT":
            has_data = True
            continue
        if name == b"IEND" and size == 0 and has_data and offset == len(blob):
            with Image.open(BytesIO(blob), formats=("PNG",)) as image:
                if image.mode != "RGB" or image.size != IMAGE_SIZE:
                    raise ValueError("Unexpected RGB224 PNG decoder output.")
                return image.tobytes()
        break
    raise ValueError("Malformed RGB224 PNG image chunks.")


def restore_packet(compact, image_codec=PNG_CODEC):
    if image_codec not in CODEC_PROTOCOLS:
        raise ValueError("Unknown lossless image codec.")
    frame = _unpack(compact, MAX_REQUEST_BYTES)
    if not isinstance(frame, list) or len(frame) != 2:
        raise ValueError("Expected a compressed observation and its SHA-256.")
    digest, observation = frame
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ValueError("Expected the original observation SHA-256.")
    _validate_observation(observation)
    decode = _decode_jpegls if image_codec == JPEGLS_CODEC else _decode_png
    for camera in CAMERAS:
        observation[camera] = {
            b"__ndarray__": True, b"data": decode(observation[camera]),
            b"dtype": "|u1", b"shape": RGB_SHAPE,
        }
    restored = msgpack.packb(observation, use_bin_type=True)
    if len(restored) > MAX_REQUEST_BYTES or sha256(restored).digest() != digest:
        raise ValueError("Restored request SHA-256 differs from the original MsgPack.")
    return restored


def checkpoint_identity(step, digest=None, *, rtc_implementation=None, checkpoint_run=None):
    if rtc_implementation == "trained":
        run = TRAINED_RTC_RUN if checkpoint_run is None else checkpoint_run
        if run not in RTC_STEPS_BY_RUN:
            raise ValueError("Unknown training-time RTC checkpoint run.")
        steps = RTC_STEPS_BY_RUN[run]
        if step not in steps or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Trained RTC requires a candidate step and its verified checkpoint SHA-256.")
        identity = {
            "checkpoint_step": step, "checkpoint_sha256": digest,
            "checkpoint_run": run, "rtc_implementation": "trained", "rtc_max_delay": 24,
        }
        if run == PAPERBOX_RTC_RUN:
            identity["norm_stats_sha256"] = PAPERBOX_NORM_SHA256
        elif run == PAPERBOX30_RTC_RUN:
            identity["norm_stats_sha256"] = PAPERBOX30_NORM_SHA256
        elif run == CUBE_RTC_RUN:
            identity["norm_stats_sha256"] = CUBE_NORM_SHA256
        elif run == PLUSH_RTC_RUN:
            identity["norm_stats_sha256"] = PLUSH_NORM_SHA256
        elif run == JOINT_RTC_RUN:
            identity["norm_stats_sha256"] = JOINT_NORM_SHA256
        elif run == BUTTONS_RUN:
            identity["norm_stats_sha256"] = BUTTONS_NORM_SHA256
            if digest!='8fd98e38f0b63222f210b39aedb93ba178af232019fd4ee1a5655876820fff88':raise ValueError("Unpinned planner/action pair")
        return identity
    if (checkpoint_run is not None or rtc_implementation is not None or step not in CHECKPOINTS
            or digest not in (None, CHECKPOINTS[step])):
        raise ValueError("Checkpoint SHA-256 does not match the selected sealed identity.")
    return {"checkpoint_step": step, "checkpoint_sha256": CHECKPOINTS[step]}


def validate_backend_hello(raw, step, *, checkpoint_sha256=None, rtc_implementation=None, checkpoint_run=None,
                           image_codec=PNG_CODEC):
    metadata = _unpack(raw, MAX_REPLY_BYTES)
    expected = {
        "schema": "pi05-b601rs-live-v1",
        **checkpoint_identity(step, checkpoint_sha256, rtc_implementation=rtc_implementation,
                              checkpoint_run=checkpoint_run),
        "openpi_revision": OPENPI_REVISION, "stateless": False, "smoke_noise_seed": None,
        "source_hz": 30, "action_horizon": 50, "action_dim": 7, "state_dim": 7,
        "state_coordinates": "b601rs_native_motor_deg", "action_coordinates": "b601rs_recorded_targets_deg",
    }
    if not isinstance(metadata, dict):
        raise ValueError("Backend metadata must be an OpenPI map.")
    for key, expected_value in expected.items():
        if key not in metadata or type(metadata[key]) is not type(expected_value) or metadata[key] != expected_value:
            raise ValueError(f"Backend metadata differs from the expected checkpoint contract at {key}.")
    for key, marker in {**DEPLOYMENT_METADATA, "image_codec": image_codec}.items():
        if key in metadata and metadata[key] != marker:
            raise ValueError(f"Backend advertised a conflicting transport marker at {key}.")
    return metadata


def _socket_options(maximum):
    return {
        "compression": None, "max_size": maximum, "max_queue": 2,
        "ping_interval": None, "close_timeout": 0.15,
    }


def _event(name, **fields):
    LOGGER.info("%s", json.dumps({"event": name, **fields}, separators=(",", ":")))


class _WireTimedConnection(ServerConnection):
    wire_first_ns = 0
    wire_last_ns = 0

    def data_received(self, data):
        self.wire_last_ns = _phase_now_ns()
        self.wire_first_ns = self.wire_first_ns or self.wire_last_ns
        super().data_received(data)


async def _forward_one(peer, payload, phase):
    if phase is not None:
        phase["peer_send_begin"] = _phase_now_ns()
    await peer.send(payload)
    if phase is not None:
        phase["peer_send_end"] = _phase_now_ns()
    reply = await peer.recv()
    if phase is not None:
        phase["peer_reply_received"] = _phase_now_ns()
    if not isinstance(reply, bytes) or not 1 <= len(reply) <= MAX_REPLY_BYTES:
        raise ValueError("Expected a bounded binary OpenPI action reply.")
    return reply


async def _exchange(peer, closed, payload, timeout, phase):
    request = asyncio.create_task(_forward_one(peer, payload, phase))
    try:
        done, _ = await asyncio.wait((request, closed), return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
        if closed in done:
            return None
        if request not in done:
            raise TimeoutError("PNG relay request expired.")
        return request.result()
    finally:
        if not request.done():
            request.cancel()
        await asyncio.gather(request, return_exceptions=True)


async def _handle(downstream, upstream_port, checkpoint_step, request_timeout, local, *,
                  checkpoint_sha256, rtc_implementation, checkpoint_run=None, image_codec=PNG_CODEC):
    session = uuid4().hex
    side = "local" if local else "cloud"
    peer = None
    closed = asyncio.create_task(downstream.wait_closed())
    sequence = verified = 0
    graceful = False
    phase_trace = os.environ.get("OPENPI_PNG_PHASE_TRACE") == "1"
    pending_trace = None
    try:
        async with asyncio.timeout(CONNECT_TIMEOUT_S):
            peer = await connect(f"ws://localhost:{upstream_port}", proxy=None, **_socket_options(MAX_REPLY_BYTES))
            hello = await peer.recv()
            if local:
                envelope = _unpack(hello, MAX_REPLY_BYTES)
                if not isinstance(envelope, dict) or envelope.get("protocol") != CODEC_PROTOCOLS[image_codec]:
                    raise ValueError("Unexpected SSH image codec protocol.")
                metadata = validate_backend_hello(envelope.get("backend_hello"), checkpoint_step,
                                                  checkpoint_sha256=checkpoint_sha256,
                                                  rtc_implementation=rtc_implementation,
                                                  checkpoint_run=checkpoint_run, image_codec=image_codec)
                await downstream.send(msgpack.packb({**metadata, **DEPLOYMENT_METADATA, "image_codec": image_codec},
                                                    use_bin_type=True))
            else:
                validate_backend_hello(hello, checkpoint_step, checkpoint_sha256=checkpoint_sha256,
                                       rtc_implementation=rtc_implementation, checkpoint_run=checkpoint_run,
                                       image_codec=image_codec)
                await downstream.send(msgpack.packb({"protocol": CODEC_PROTOCOLS[image_codec], "backend_hello": hello},
                                                   use_bin_type=True))
        wire_timed = isinstance(downstream, _WireTimedConnection)
        if wire_timed:
            downstream.wire_first_ns = 0
        async for raw in downstream:
            phase = {"request_received": _phase_now_ns()} if phase_trace else None
            wire_source_port = peer.local_address[1] if phase is not None and local else None
            if phase is not None:
                if wire_timed:
                    phase["wire_first_received"] = downstream.wire_first_ns
                    phase["wire_last_received"] = downstream.wire_last_ns
                    downstream.wire_first_ns = 0
                pending_trace = phase, raw, wire_source_port
            sequence += 1
            started = time.monotonic()
            packet_timeout = _packet_timeout(raw, request_timeout, local, checkpoint_run)
            outgoing = compress_packet(raw, image_codec) if local else restore_packet(raw, image_codec)
            prepare_s = time.monotonic() - started
            if prepare_s >= packet_timeout:
                raise TimeoutError("PNG codec exceeded the request timeout.")
            original, compact = (raw, outgoing) if local else (outgoing, raw)
            if not local:
                verified += 1
            reply = await _exchange(peer, closed, outgoing, packet_timeout - prepare_s, phase)
            if reply is None:
                return
            if local:
                verified += 1
            if phase is not None:
                phase["reply_send_begin"] = _phase_now_ns()
            await downstream.send(reply)
            if phase is not None:
                phase["reply_send_end"] = _phase_now_ns()
            _event(
                "openpi_png_packet", side=side, session=session, request_sequence=sequence,
                original_msgpack_sha256=sha256(original).hexdigest(), original_msgpack_bytes=len(original),
                compact_msgpack_bytes=len(compact), reply_msgpack_bytes=len(reply),
                image_codec=image_codec,
                **{("png" if image_codec == PNG_CODEC else "jpegls") + ("_encode_ms" if local else "_restore_ms"):
                   round(prepare_s * 1000, 3)},
                verified_request_count=verified,
                **({"phase_ns": phase} if phase is not None else {}),
                **({"ssh_loopback_source_port": wire_source_port} if wire_source_port is not None else {}),
            )
            pending_trace = None
        graceful = True
    except (OSError, ValueError, TypeError, TimeoutError, WebSocketException) as error:
        if downstream.state is State.OPEN:
            code = 1008 if isinstance(error, (ValueError, TypeError)) else 1011
            _event("openpi_png_session_error", side=side, session=session, request_sequence=sequence,
                   verified_request_count=verified, error_type=type(error).__name__)
            await downstream.close(code=code, reason="OpenPI lossless transport failed")
    finally:
        if pending_trace is not None:
            phase, raw, wire_source_port = pending_trace
            _event("openpi_png_packet_incomplete", side=side, session=session, request_sequence=sequence,
                   request_sha256=sha256(raw).hexdigest(), request_bytes=len(raw), phase_ns=phase,
                   timestamp_ns=_phase_now_ns(),
                   **({"ssh_loopback_source_port": wire_source_port} if wire_source_port is not None else {}))
        if not closed.done():
            closed.cancel()
            await asyncio.gather(closed, return_exceptions=True)
        if peer is not None:
            if graceful:
                await peer.close()
            else:
                peer.transport.abort()


def cloud_listener(port, backend_port, checkpoint_step, request_timeout=DEFAULT_REQUEST_TIMEOUT_S, *,
                   checkpoint_sha256=None, rtc_implementation=None, checkpoint_run=None, image_codec=PNG_CODEC):
    _check_codec(image_codec, checkpoint_run)
    async def handle(connection):
        await _handle(connection, backend_port, checkpoint_step, request_timeout, local=False,
                      checkpoint_sha256=checkpoint_sha256, rtc_implementation=rtc_implementation,
                      checkpoint_run=checkpoint_run, image_codec=image_codec)

    options = _socket_options(MAX_REQUEST_BYTES)
    if os.environ.get("OPENPI_PNG_PHASE_TRACE") == "1":
        options["create_connection"] = _WireTimedConnection
    return serve(handle, "localhost", port, **options)


def local_listener(port, upstream_port, checkpoint_step, request_timeout=DEFAULT_REQUEST_TIMEOUT_S, *,
                   checkpoint_sha256=None, rtc_implementation=None, checkpoint_run=None, image_codec=PNG_CODEC):
    _check_codec(image_codec, checkpoint_run)
    async def handle(connection):
        await _handle(connection, upstream_port, checkpoint_step, request_timeout, local=True,
                      checkpoint_sha256=checkpoint_sha256, rtc_implementation=rtc_implementation,
                      checkpoint_run=checkpoint_run, image_codec=image_codec)

    return serve(handle, "localhost", port, **_socket_options(MAX_REQUEST_BYTES))


def _port(value, *, allow_auto=False):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a TCP port.") from error
    if not 1 <= parsed <= 65535 and not (allow_auto and parsed == 0):
        raise argparse.ArgumentTypeError("Expected a TCP port from 1 to 65535.")
    return parsed


async def _wait_for_ssh_owner():
    """An owner pipe closes on exit. A lease also bounds lost SSH connections."""
    loop = asyncio.get_running_loop()
    stream = sys.stdin.fileno()
    activity = asyncio.Event()
    owner_closed = False
    phase_trace = os.environ.get("OPENPI_PNG_PHASE_TRACE") == "1"
    pending = b""

    def check_owner():
        nonlocal owner_closed, pending
        received = os.read(stream, 4096)
        owner_closed = not received
        if phase_trace and received:
            *complete, pending = (pending + received).split(b"\n")
            for heartbeat in complete:
                if 1 <= len(heartbeat) <= 20 and heartbeat.isdigit():
                    _event("openpi_png_clock_probe", local_send_ns=int(heartbeat),
                           cloud_received_ns=_phase_now_ns())
            if len(pending) > 20:
                pending = b""
        activity.set()

    loop.add_reader(stream, check_owner)
    try:
        while not owner_closed:
            try:
                await asyncio.wait_for(activity.wait(), timeout=8)
            except TimeoutError:
                LOGGER.warning("OpenPI SSH owner lease expired.")
                return
            activity.clear()
    finally:
        loop.remove_reader(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cloud = commands.add_parser("serve-cloud")
    cloud.add_argument("--port", type=lambda value: _port(value, allow_auto=True), required=True)
    cloud.add_argument("--backend-port", type=_port, required=True)
    cloud.add_argument("--managed-stdin", action="store_true")
    cloud.add_argument("--phase-trace", action="store_true")
    local = commands.add_parser("serve-local")
    local.add_argument("--port", type=_port, required=True)
    local.add_argument("--upstream-port", type=_port, required=True)
    for options in (cloud, local):
        options.add_argument("--checkpoint-step", type=int, required=True)
        options.add_argument("--rtc-implementation", choices=("trained",))
        options.add_argument("--checkpoint-run", choices=RTC_STEPS_BY_RUN)
        options.add_argument("--checkpoint-sha256")
        options.add_argument("--image-codec", choices=CODEC_PROTOCOLS, default=PNG_CODEC)
        options.add_argument("--request-timeout-s", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)
    args = parser.parse_args()
    side = args.command.removeprefix("serve-")
    if side == "cloud" and args.phase_trace:
        os.environ["OPENPI_PNG_PHASE_TRACE"] = "1"
    upstream = args.backend_port if side == "cloud" else args.upstream_port
    if args.port == upstream:
        parser.error("Listener and upstream ports must differ.")
    try:
        checkpoint_identity(args.checkpoint_step, args.checkpoint_sha256, rtc_implementation=args.rtc_implementation,
                            checkpoint_run=args.checkpoint_run)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.request_timeout_s) or args.request_timeout_s <= 0:
        parser.error("Request timeout must be positive.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("websockets.server").setLevel(logging.WARNING)

    async def run():
        listener = cloud_listener if side == "cloud" else local_listener
        async with listener(args.port, upstream, args.checkpoint_step, args.request_timeout_s,
                            checkpoint_sha256=args.checkpoint_sha256,
                            rtc_implementation=args.rtc_implementation,
                            checkpoint_run=args.checkpoint_run, image_codec=args.image_codec) as server:
            bound = server.sockets[0].getsockname()[1]
            print(f"READY {side} lossless OpenPI localhost:{bound} "
                  f"metadata={json.dumps({**DEPLOYMENT_METADATA, 'image_codec': args.image_codec}, separators=(',', ':'))}", flush=True)
            if side == "cloud" and args.managed_stdin:
                await _wait_for_ssh_owner()
            else:
                await asyncio.Future()

    asyncio.run(run())


if __name__ == "__main__":
    main()
