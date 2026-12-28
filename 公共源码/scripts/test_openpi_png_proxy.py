"""Verify the production lossless proxy through loopback OpenPI sessions."""

import asyncio
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import msgpack
import numpy as np
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from openpi_act_bridge import OpenPITransport, _pack_ndarray, _policy_observation
from openpi_png_proxy import (
    CAMERAS, CHECKPOINTS, DEPLOYMENT_METADATA, JPEGLS_CODEC, JPEGLS_HEADER, PAPERBOX_NORM_SHA256, PNG_CODEC,
    PAPERBOX_RTC_RUN, REDCUBE_RTC_RUN, TRAINED_RTC_RUN, checkpoint_identity, cloud_listener,
    compress_packet, local_listener, restore_packet,
)
from test_openpi_act_bridge import FakeRtcTimeline, PROMPT, episode, local_chunks, make_observation
from openpi_ssh_png_transport import _selected_image_codec, _validated_metadata, managed_transport


STEP = 5000
IDENTITY = CHECKPOINTS[STEP]
NORMALIZED = np.arange(50 * 32, dtype=np.float32).reshape(50, 32) / 1000
ACTIONS = np.arange(50 * 7, dtype=np.float32).reshape(50, 7) / 100
PREFIX = np.arange(8 * 32, dtype=np.float32).reshape(8, 32) / 100


def pack(value):
    return msgpack.packb(value, use_bin_type=True, default=_pack_ndarray)


def link(address, *, guide=True, managed=True):
    return OpenPITransport(
        f"ws://127.0.0.1:{address}", checkpoint_step=STEP, checkpoint_sha256=IDENTITY,
        prompt=PROMPT, rtc_guidance=10.0 if guide else None,
        deployment_transport="ssh-png" if managed else None,
    )


def backend_metadata(*, guide=True):
    return {**link(0, guide=guide, managed=False).expected_metadata,
            "device_kind": "NVIDIA A800", "rgb224_warmup_ms": 123.0}


def request(source=None, rtc=None):
    data = _policy_observation(source or make_observation(), PROMPT)
    if rtc is not None:
        data["rtc"] = rtc
    return pack(data)


def action_reply(*, guided=False, guide=True):
    timing = {"infer_ms": 87.25, "prev_total_ms": 111.25}
    result = {"actions": ACTIONS, "server_timing": timing}
    if guide:
        result["rtc_normalized"] = NORMALIZED
        timing["rtc_guided"] = int(guided)
    return pack(result)


def port(server):
    return server.sockets[0].getsockname()[1]


class CodecTests(unittest.TestCase):
    def test_redcube_jpegls_is_opt_in_and_preserves_random_and_solid_frames_with_rtc(self):
        with patch.dict("os.environ", {"OPENPI_REDCUBE_WIRE_CODEC": JPEGLS_CODEC}):
            self.assertEqual(_selected_image_codec(REDCUBE_RTC_RUN), JPEGLS_CODEC)
            self.assertEqual(_selected_image_codec(PAPERBOX_RTC_RUN), PNG_CODEC)
        noise = np.random.default_rng(79).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        obs = make_observation(overrides={"front": noise})
        original = request(obs, {"prefix": PREFIX, "committed_steps": 3})
        encoded = compress_packet(original, JPEGLS_CODEC)
        self.assertEqual(restore_packet(encoded, JPEGLS_CODEC), original)
        digest, data = msgpack.unpackb(encoded, raw=False)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            restore_packet(pack((bytes(32), data)), JPEGLS_CODEC)
        good = data[CAMERAS[0]]
        # A changed dimension, a nested marker, and a truncated scan are all invalid.
        for invalid in (good[:7] + b"\x7f" + good[8:],
                        good[:len(JPEGLS_HEADER)] + b"\xff\xd8" + good[len(JPEGLS_HEADER):], good[:-1]):
            with self.subTest(length=len(invalid)), self.assertRaisesRegex(ValueError, "RGB224"):
                restore_packet(pack((digest, {**data, CAMERAS[0]: invalid})), JPEGLS_CODEC)

    def test_lossless_png_keeps_camera_state_task_and_rtc_bytes(self):
        noise = np.random.default_rng(23).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        source = make_observation(overrides={"front": noise})
        for rtc in (None, {"prefix": PREFIX, "committed_steps": 3}):
            with self.subTest(guided=rtc is not None):
                original = request(source, rtc)
                encoded = compress_packet(original)
                self.assertLess(len(encoded), len(original))
                self.assertEqual(restore_packet(encoded), original)

    def test_decoder_rejects_digest_and_out_of_contract_png(self):
        digest, data = msgpack.unpackb(compress_packet(request()), raw=False)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            restore_packet(pack((bytes(32), data)))
        output = BytesIO()
        with Image.new("RGB", (225, 224)) as image:
            image.save(output, format="PNG")
        data[CAMERAS[0]] = output.getvalue()
        with self.assertRaisesRegex(ValueError, "RGB224"):
            restore_packet(pack((digest, data)))


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_managed_routes_hold_distinct_bound_ports_and_only_probe_metadata(self):
        requests = []
        active_owners = []
        ready_events = []

        async def backend(ws):
            await ws.send(pack(backend_metadata()))
            async for request_bytes in ws:
                requests.append(request_bytes)

        async with serve(backend, "127.0.0.1", 0) as server:
            async with cloud_listener(0, port(server), STEP) as first, cloud_listener(0, port(server), STEP) as second:
                routes = iter([port(first), port(second)])

                @contextmanager
                def local_forward(*args):
                    target = next(routes)
                    active_owners.append(target)
                    try:
                        yield {"upstream_port": target, "remote_proxy_port": target, "ssh_compression": []}
                    finally:
                        active_owners.remove(target)

                def open_both():
                    module = "openpi_ssh_png_transport."
                    with patch(module + "_load_config", return_value={"credential_file": Path(__file__)}), \
                            patch(module + "_ssh_forward_owner", local_forward):
                        with managed_transport(STEP, IDENTITY, 0, ready_events.append) as primary:
                            with managed_transport(STEP, IDENTITY, 0, ready_events.append) as standby:
                                self.assertEqual(len(active_owners), 2)
                                self.assertGreater(standby.port, 0)
                                self.assertNotEqual(standby.port, primary.port)
                                self.assertEqual(standby.metadata, primary.metadata)
                                self.assertEqual([event["port"] for event in ready_events], [primary.port, standby.port])
                            self.assertEqual(len(active_owners), 1)
                            self.assertEqual(_validated_metadata(primary.port, STEP, IDENTITY), primary.metadata)
                        self.assertEqual(active_owners, [])
                await asyncio.to_thread(open_both)
        self.assertEqual(requests, [])

    async def test_redcube_jpegls_negotiates_exact_codec_and_preserves_model_inputs(self):
        step, digest = 1172, "a" * 64
        settings = {"checkpoint_sha256": digest, "rtc_implementation": "trained", "checkpoint_run": REDCUBE_RTC_RUN}
        metadata = {**backend_metadata(guide=False), "checkpoint_step": step, "checkpoint_sha256": digest,
                    "rtc_implementation": "trained", "checkpoint_run": REDCUBE_RTC_RUN, "rtc_max_delay": 24}
        originals = [request(), request(rtc={"prefix": PREFIX, "committed_steps": 3})]
        seen = []

        async def backend(ws):
            await ws.send(pack(metadata))
            async for packet in ws:
                seen.append(packet)
                await ws.send(action_reply())

        async with serve(backend, "127.0.0.1", 0) as server:
            async with cloud_listener(0, port(server), step, image_codec=JPEGLS_CODEC, **settings) as cloud:
                async with local_listener(0, port(cloud), step, image_codec=JPEGLS_CODEC, **settings) as local:
                    async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                        advertised = msgpack.unpackb(await ws.recv(), raw=False)
                        self.assertEqual(advertised, {**metadata, **DEPLOYMENT_METADATA, "image_codec": JPEGLS_CODEC})
                        for packet in originals:
                            await ws.send(packet)
                            self.assertEqual(await ws.recv(), action_reply())
                async with local_listener(0, port(cloud), step, **settings) as local:
                    async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                        with self.assertRaises(ConnectionClosed):
                            await ws.recv()
                        self.assertEqual(ws.close_code, 1008)
        self.assertEqual(seen, originals)

    async def test_normal_bridge_accepts_stock_then_guided_and_preserves_bytes(self):
        accepted = []

        async def handler(ws):
            await ws.send(pack(backend_metadata()))
            try:
                async for packet in ws:
                    accepted.append(packet)
                    await ws.send(action_reply(guided="rtc" in msgpack.unpackb(packet, raw=False)))
            except ConnectionClosed:
                pass

        def ordinary_client(gateway):
            managed = link(gateway)
            self.assertEqual(managed.probe(), {**backend_metadata(), **DEPLOYMENT_METADATA})
            timeline = FakeRtcTimeline([None, (PREFIX, 3)])
            events = []
            current = episode(managed, events, timeline)
            originals = []
            try:
                current.Ready(None)
                current.SendPolicyInstructions(None)
                for rtc in (None, {"prefix": PREFIX, "committed_steps": 3}):
                    observation = make_observation()
                    originals.append(request(observation, rtc))
                    current.SendObservations(local_chunks(observation))
                    actions = pickle.loads(current.GetActions(None).data)
                    np.testing.assert_array_equal(np.stack([action[0] for action in actions]), ACTIONS)
                    normalized, guided = timeline.delivered[-1][2:]
                    np.testing.assert_array_equal(normalized, NORMALIZED)
                    self.assertEqual(guided, rtc is not None)
                    self.assertEqual(events[-1]["server_timing"], {
                        "infer_ms": 87.25, "prev_total_ms": 111.25, "rtc_guided": int(guided),
                    })
            finally:
                current.close()
            return originals

        with self.assertLogs("openpi_png_proxy", level="INFO") as logs:
            async with serve(handler, "127.0.0.1", 0) as backend:
                async with cloud_listener(0, port(backend), STEP) as cloud:
                    async with local_listener(0, port(cloud), STEP) as local:
                        originals = await asyncio.to_thread(ordinary_client, port(local))
        self.assertEqual(accepted, originals)
        self.assertFalse(any("session_error" in line for line in logs.output))

    async def test_trained_checkpoint_identity_is_required_on_both_hops(self):
        step = 11000
        digest = "a" * 64
        settings = {"checkpoint_sha256": digest, "rtc_implementation": "trained"}
        metadata = OpenPITransport(
            "ws://127.0.0.1:8212", checkpoint_step=step, checkpoint_sha256=digest, prompt=PROMPT,
            rtc_implementation="trained",
        ).expected_metadata
        prefix_packet = request(rtc={"prefix": PREFIX, "committed_steps": 3})
        replies = []

        async def handler(ws):
            await ws.send(pack(metadata))
            try:
                packet = await ws.recv()
            except ConnectionClosed:
                return
            replies.append(packet)
            await ws.send(action_reply())

        async with serve(handler, "127.0.0.1", 0) as backend:
            async with cloud_listener(0, port(backend), step, **settings) as cloud:
                async with local_listener(0, port(cloud), step, **settings) as local:
                    async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                        self.assertEqual(msgpack.unpackb(await ws.recv(), raw=False),
                                         {**metadata, **DEPLOYMENT_METADATA})
                        await ws.send(prefix_packet)
                        self.assertEqual(await ws.recv(), action_reply())
                wrong = {**settings, "checkpoint_sha256": "b" * 64}
                async with local_listener(0, port(cloud), step, **wrong) as local:
                    async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                        with self.assertRaises(ConnectionClosed):
                            await ws.recv()
                        self.assertEqual(ws.close_code, 1008)
        self.assertEqual(replies, [prefix_packet])

    async def test_paperbox_identity_pins_both_steps_run_and_normalization(self):
        digest = "a" * 64
        settings = {
            "checkpoint_sha256": digest,
            "rtc_implementation": "trained",
            "checkpoint_run": PAPERBOX_RTC_RUN,
        }
        for step in (550, 1000):
            with self.subTest(step=step):
                metadata = {
                    **backend_metadata(guide=False), "checkpoint_step": step,
                    "checkpoint_sha256": digest, "rtc_implementation": "trained",
                    "checkpoint_run": PAPERBOX_RTC_RUN, "rtc_max_delay": 24,
                    "norm_stats_sha256": PAPERBOX_NORM_SHA256,
                }

                async def handler(ws):
                    await ws.send(pack(metadata))
                    await ws.wait_closed()

                async with serve(handler, "127.0.0.1", 0) as backend:
                    async with cloud_listener(0, port(backend), step, **settings) as cloud:
                        async with local_listener(0, port(cloud), step, **settings) as local:
                            async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                                self.assertEqual(msgpack.unpackb(await ws.recv(), raw=False),
                                                 {**metadata, **DEPLOYMENT_METADATA})
                        metadata["norm_stats_sha256"] = "b" * 64
                        async with connect(f"ws://127.0.0.1:{port(cloud)}", proxy=None) as ws:
                            with self.assertRaises(ConnectionClosed):
                                await ws.recv()
                            self.assertEqual(ws.close_code, 1008)

        with self.assertRaises(ValueError):
            checkpoint_identity(550, digest, rtc_implementation="trained", checkpoint_run=TRAINED_RTC_RUN)
        with self.assertRaises(ValueError):
            checkpoint_identity(11000, digest, rtc_implementation="trained", checkpoint_run=PAPERBOX_RTC_RUN)
        with self.assertRaises(ValueError):
            checkpoint_identity(5000, checkpoint_run=PAPERBOX_RTC_RUN)

    async def test_unmanaged_stock_format_and_reply_bytes_survive_gateway(self):
        reply = action_reply(guide=False)

        async def handler(ws):
            await ws.send(pack(backend_metadata(guide=False)))
            self.assertEqual(await ws.recv(), request())
            await ws.send(reply)

        async with serve(handler, "127.0.0.1", 0) as backend:
            async with cloud_listener(0, port(backend), STEP) as cloud:
                async with local_listener(0, port(cloud), STEP) as local:
                    async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                        advertised = msgpack.unpackb(await ws.recv(), raw=False)
                        self.assertEqual(advertised, {**backend_metadata(guide=False), **DEPLOYMENT_METADATA})
                        await ws.send(request())
                        self.assertEqual(await ws.recv(), reply)

    async def test_redcube_identity_and_normalization_metadata_survive_both_hops(self):
        step = 1172
        digest = "a" * 64
        settings = {
            "checkpoint_sha256": digest,
            "rtc_implementation": "trained",
            "checkpoint_run": REDCUBE_RTC_RUN,
        }
        metadata = {
            **backend_metadata(guide=False), "checkpoint_step": step,
            "checkpoint_sha256": digest, "rtc_implementation": "trained",
            "checkpoint_run": REDCUBE_RTC_RUN, "rtc_max_delay": 24,
            "norm_stats_sha256": "b" * 64,
        }

        async def handler(ws):
            await ws.send(pack(metadata))
            await ws.wait_closed()

        async with serve(handler, "127.0.0.1", 0) as backend:
            async with cloud_listener(0, port(backend), step, **settings) as cloud:
                async with local_listener(0, port(cloud), step, **settings) as local:
                    async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                        self.assertEqual(msgpack.unpackb(await ws.recv(), raw=False),
                                         {**metadata, **DEPLOYMENT_METADATA})
                metadata["checkpoint_run"] = PAPERBOX_RTC_RUN
                async with connect(f"ws://127.0.0.1:{port(cloud)}", proxy=None) as ws:
                    with self.assertRaises(ConnectionClosed):
                        await ws.recv()
                    self.assertEqual(ws.close_code, 1008)

        with self.assertRaises(ValueError):
            checkpoint_identity(1000, digest, rtc_implementation="trained", checkpoint_run=REDCUBE_RTC_RUN)

    async def test_bad_digest_and_wrong_checkpoint_never_reach_model(self):
        accepted = []

        async def handler(ws):
            await ws.send(pack(backend_metadata()))
            try:
                async for packet in ws:
                    accepted.append(packet)
            except ConnectionClosed:
                pass

        async with serve(handler, "127.0.0.1", 0) as backend:
            async with cloud_listener(0, port(backend), STEP) as cloud:
                async with connect(f"ws://127.0.0.1:{port(cloud)}", proxy=None) as ws:
                    await ws.recv()
                    _, body = msgpack.unpackb(compress_packet(request()), raw=False)
                    await ws.send(pack((bytes(32), body)))
                    with self.assertRaises(ConnectionClosed):
                        await ws.recv()
                    self.assertEqual(ws.close_code, 1008)
            async with cloud_listener(0, port(backend), 30000) as cloud:
                async with connect(f"ws://127.0.0.1:{port(cloud)}", proxy=None) as ws:
                    with self.assertRaises(ConnectionClosed):
                        await ws.recv()
                    self.assertEqual(ws.close_code, 1008)
        self.assertEqual(accepted, [])

    async def test_client_abort_or_gateway_timeout_cancels_inflight_backend(self):
        for timeout in (False, True):
            with self.subTest(gateway_timeout=timeout):
                received = asyncio.Event()
                backend_closed = asyncio.Event()

                async def handler(ws):
                    await ws.send(pack(backend_metadata()))
                    await ws.recv()
                    received.set()
                    await ws.wait_closed()
                    backend_closed.set()

                async with serve(handler, "127.0.0.1", 0) as backend:
                    async with cloud_listener(0, port(backend), STEP) as cloud:
                        async with local_listener(0, port(cloud), STEP, 0.15 if timeout else 1.25) as local:
                            async with connect(f"ws://127.0.0.1:{port(local)}", proxy=None) as ws:
                                await ws.recv()
                                await ws.send(request())
                                await asyncio.wait_for(received.wait(), 1)
                                if timeout:
                                    with self.assertRaises(ConnectionClosed):
                                        await asyncio.wait_for(ws.recv(), 1)
                                    self.assertEqual(ws.close_code, 1011)
                                else:
                                    ws.transport.abort()
                                await asyncio.wait_for(backend_closed.wait(), 1)


if __name__ == "__main__":
    unittest.main()
