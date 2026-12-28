"""Exercise the no-hardware latency check through the ordinary OpenPI bridge."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import msgpack
import numpy as np

from openpi_act_bridge import (
    ACTION_SHAPE,
    RGB_SHAPE,
    RTC_NORMALIZED_SHAPE,
    OpenPITransport,
    _pack_ndarray,
)
from openpi_live_latency import measure_latency


class FakeEndpoint:
    def __init__(self, metadata):
        self.metadata = metadata
        self.requests = []
        self.sent_metadata = False
        self.closed = False

    def send(self, packet):
        self.requests.append(msgpack.unpackb(packet, raw=False))

    def recv(self, *, timeout):
        if not self.sent_metadata:
            self.sent_metadata = True
            return msgpack.packb(self.metadata, use_bin_type=True)
        rtc = self.requests[-1].get("rtc")
        timing = {"infer_ms": 50.0, "rtc_guided": int(rtc is not None)}
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        if self.metadata.get("rtc_implementation") == "trained":
            delay = rtc["committed_steps"] if rtc is not None else 0
            timing.update(rtc_guided=0, rtc_conditioned=int(delay > 0), rtc_conditioned_steps=delay)
            normalized = np.full(RTC_NORMALIZED_SHAPE, len(self.requests), dtype=np.float32)
            if delay:
                normalized[:delay] = np.frombuffer(rtc["prefix"][b"data"], dtype=np.float32).reshape(delay, -1)
        return msgpack.packb({
            "actions": np.zeros(ACTION_SHAPE, dtype=np.float32),
            "rtc_normalized": normalized,
            "server_timing": timing,
        }, default=_pack_ndarray, use_bin_type=True)

    def close(self):
        self.closed = True


class LiveLatencyTests(unittest.TestCase):
    def test_three_archived_frames_travel_through_pinned_bridge_with_valid_guided_replies(self):
        prompt = "Archived mock task."
        link = OpenPITransport(
            "ws://127.0.0.1:1", checkpoint_step=5000, checkpoint_sha256="a" * 64,
            prompt=prompt, rtc_guidance=10.0, deployment_transport="ssh-png",
        )
        peer = FakeEndpoint({
            **link.expected_metadata, "device_kind": "NVIDIA mock", "rgb224_warmup_ms": 100.0,
        })
        link.connector = lambda _url, _timeout: peer
        front = np.stack([np.full(RGB_SHAPE, i, dtype=np.uint8) for i in (17, 34, 51)])
        wrist = front + np.uint8(7)
        state = np.arange(21, dtype=np.float32).reshape(3, 7)
        hashes = [[sha256(f.tobytes()).hexdigest(), sha256(w.tobytes()).hexdigest()]
                  for f, w in zip(front, wrist, strict=True)]
        normalized = np.stack([np.full(RTC_NORMALIZED_SHAPE, i, dtype=np.float32)
                               for i in (1, 2, 3)])[None, ...]

        with TemporaryDirectory() as folder:
            base = Path(folder)
            fixture = base / "observations.npz"
            prefix = base / "prefixes.npz"
            report = base / "report.json"
            np.savez(fixture, front=front, wrist=wrist, state=state, prompt=[prompt] * 3,
                     frame_sequence=[101, 102, 103], rgb224_sha256=hashes)
            digest = sha256(fixture.read_bytes()).hexdigest()
            np.savez(prefix, fixture_sha256=digest, checkpoint_step=5000, checkpoint_sha256="a" * 64,
                     openpi_revision=link.expected_metadata["openpi_revision"],
                     seeds=[20261126], normalized=normalized)
            with patch("openpi_live_latency.MINIMUM_INTERVAL_S", 0.0):
                result = measure_latency(link, fixture=fixture, prefixes=prefix, report_path=report, repeats=1)
            self.assertEqual(result, json.loads(report.read_text(encoding="utf-8")))
            with self.assertRaises(FileExistsError):
                measure_latency(link, fixture=fixture, prefixes=prefix, report_path=report, repeats=1)

        self.assertTrue(peer.closed)
        self.assertEqual(result["hardware_commands_sent"], 0)
        self.assertEqual(result["verified_endpoint_metadata"]["image_codec"], "png3-lossless")
        self.assertEqual(result["fixture"]["sha256"], digest)
        self.assertEqual(result["summary"]["valid_replies"], 3)
        self.assertEqual(result["summary"]["guided_replies"], 3)
        self.assertEqual(result["summary"]["metrics_ms"]["server_infer_ms"]["mean"], 50.0)
        self.assertEqual([row["source_timestep"] for row in result["attempts"]], [45, 60, 75])
        self.assertEqual([row["archive_frame_sequence"] for row in result["attempts"]], [101, 102, 103])
        self.assertEqual([row["rtc_guided"] for row in result["warmup_attempts"]], [False, True, True])
        self.assertEqual(len(peer.requests), 6)
        for i, request in enumerate(peer.requests[3:]):
            self.assertEqual(request["observation/image"][b"data"], front[i].tobytes())
            self.assertEqual(request["observation/wrist_image"][b"data"], wrist[i].tobytes())
            self.assertEqual(request["observation/state"][b"data"], state[i].tobytes())
            self.assertEqual(request["rtc"]["committed_steps"], 18)
            self.assertEqual(request["rtc"]["prefix"][b"data"], normalized[0, i].tobytes())


    def test_trained_latency_reuses_previous_reply_without_archived_prefix(self):
        prompt = "Archived trained RTC task."
        link = OpenPITransport(
            "ws://127.0.0.1:1", checkpoint_step=11000, checkpoint_sha256="a" * 64, prompt=prompt,
            rtc_implementation="trained", deployment_transport="ssh-png",
        )
        peer = FakeEndpoint({**link.expected_metadata, "device_kind": "NVIDIA mock", "rgb224_warmup_ms": 100.0})
        link.connector = lambda _url, _timeout: peer
        images = np.zeros((3, *RGB_SHAPE), dtype=np.uint8)
        hash_value = sha256(images[0].tobytes()).hexdigest()
        with TemporaryDirectory() as folder:
            base = Path(folder)
            fixture = base / "observations.npz"
            np.savez(fixture, front=images, wrist=images, state=np.zeros((3, 7), dtype=np.float32),
                     prompt=[prompt] * 3, frame_sequence=[101, 102, 103], rgb224_sha256=[[hash_value] * 2] * 3)
            with patch("openpi_live_latency.MINIMUM_INTERVAL_S", 0.0):
                result = measure_latency(link, fixture=fixture, report_path=base / "report.json", repeats=1)

        self.assertFalse(result["warmup_attempts"][0]["requested_conditioning"])
        self.assertEqual(result["summary"]["conditioned_replies"], 3)
        self.assertEqual(result["summary"]["guided_replies"], 0)
        self.assertNotIn("rtc", peer.requests[0])
        self.assertEqual(peer.requests[1]["rtc"]["prefix"][b"data"], np.ones((18, 32), dtype=np.float32).tobytes())


if __name__ == "__main__":
    unittest.main()

