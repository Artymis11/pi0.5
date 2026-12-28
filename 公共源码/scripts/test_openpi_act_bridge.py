"""Exercise the live client's transport against local fakes, with no robot."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import pickle
import time
from threading import Event, Lock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import msgpack
import numpy as np
from websockets.sync.server import serve

from openpi_act_bridge import (
    ACTION_SHAPE, DIRECTIONS, FPS, JOINT_NAMES, JOINTS, PROJECT, RGB_SHAPE, RTC_NORMALIZED_SHAPE,
    JOINT_PROMPTS,
    PAPERBOX_NORM_SHA256, PAPERBOX_PROMPT, PAPERBOX_RTC_CHECKPOINTS, PAPERBOX_RTC_RUN,
    REDCUBE_PROMPT, REDCUBE_RTC_RUN,
    TRAINED_RTC_ADMISSION_WAIT_S, TRAINED_RTC_RUN,
    OpenPIEpisode, OpenPITransport, _ObservationDeadlineExceeded, _pack_ndarray,
    verify_coordinate_contract,
)


PROMPT = "Place the red cube, blue tissue packet, and small white plush item from the table into the white bin."
CHECKPOINT = "a" * 64
PROTO = SimpleNamespace(Empty=SimpleNamespace, Actions=lambda data=b"": SimpleNamespace(data=data))


@dataclass
class Observation:
    capture_time: float
    step: int
    values: dict

    def get_timestep(self):
        return self.step

    def get_timestamp(self):
        return self.capture_time

    def get_observation(self):
        return self.values


def make_observation(*, step=15, age_s=0.0, overrides=None):
    values = dict(zip(JOINT_NAMES, (0.0, 72.0, 68.0, -31.0, -12.0, 8.0, 114.0), strict=True))
    values.update(task=PROMPT, front=np.full(RGB_SHAPE, 7, dtype=np.uint8),
                  gripper=np.full(RGB_SHAPE, 20, dtype=np.uint8))
    values.update(overrides or {})
    return Observation(time.time() - age_s, step, values)


def local_chunks(obs):
    serialized = pickle.dumps(obs)
    return (SimpleNamespace(data=serialized[:100]), SimpleNamespace(data=serialized[100:]))


def transport(port=11788, *, checkpoint_step=20000, prompt=PROMPT, **kwargs):
    return OpenPITransport(f"ws://127.0.0.1:{port}", checkpoint_step=checkpoint_step,
                           checkpoint_sha256=CHECKPOINT, prompt=prompt, **kwargs)


def advertised_metadata(**options):
    return {**transport(**options).expected_metadata, "device_kind": "NVIDIA A800",
            "rgb224_warmup_ms": 500.0}


def episode(link, events, timeline=None):
    return OpenPIEpisode(link, "test", PROTO, lambda row, ts, step: (row, ts, step), events.append,
                         rtc_timeline=timeline)


class FakeWebSocket:
    def __init__(self, packets):
        self.packets = iter(packets)
        self.closed = False
        self.sent = []

    def recv(self, *, timeout):
        return next(self.packets)

    def send(self, packet):
        self.sent.append(packet)

    def close(self):
        self.closed = True


class ReceiveTimeoutWebSocket(FakeWebSocket):
    def recv(self, *, timeout):
        if self.sent:
            raise TimeoutError("injected wire timeout")
        return super().recv(timeout=timeout)


class ScriptedWebSocket(FakeWebSocket):
    def recv(self, *, timeout):
        reply = super().recv(timeout=timeout)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeRtcTimeline:
    def __init__(self, prefixes):
        self.prefixes = iter(prefixes)
        self.queries = []
        self.delivered = []
        self.frozen_prefix_counts = []
        self.admission_waits = []
        self.resets = 0

    def prefix_for_observation(self, step, captured):
        self.queries.append((step, captured))
        return next(self.prefixes)

    def register_reply(self, step, captured, normalized, guided, *, frozen_prefix_count=0):
        self.delivered.append((step, captured, normalized, guided))
        self.frozen_prefix_counts.append(frozen_prefix_count)

    def wait_for_admission(self, step, captured, timeout_s):
        self.admission_waits.append((step, captured, timeout_s))
        return "admitted"

    def reset(self):
        self.resets += 1


RTC_OPTIONS = {"checkpoint_step": 30000, "rtc_guidance": 10.0}
TRAINED_OPTIONS = {"checkpoint_step": 11000, "rtc_implementation": "trained"}
PAPERBOX_OPTIONS = {"checkpoint_step": 550, "rtc_implementation": "trained", "paperbox": True,
                    "prompt": PAPERBOX_PROMPT}
REDCUBE_OPTIONS = {"checkpoint_step": 1172, "rtc_implementation": "trained", "redcube": True,
                   "prompt": REDCUBE_PROMPT, "redcube_norm_sha256": "a" * 64}


def trained_rtc_reply(normalized, delay):
    return msgpack.packb({
        "actions": np.zeros(ACTION_SHAPE, dtype=np.float32),
        "rtc_normalized": normalized,
        "server_timing": {"rtc_guided": 0, "rtc_conditioned": int(delay > 0), "rtc_conditioned_steps": delay},
    }, default=_pack_ndarray, use_bin_type=True)


def rtc_reply(normalized, *, guided):
    return msgpack.packb({"actions": np.zeros(ACTION_SHAPE, dtype=np.float32),
                          "rtc_normalized": normalized, "server_timing": {"rtc_guided": guided}},
                         default=_pack_ndarray, use_bin_type=True)


class BridgeTests(unittest.TestCase):

    def test_joint_prompt_switch_is_bound_to_new_episode_and_rtc_timeline(self):
        from backend.run.observation_sender import LatestObservationSender

        link = transport(checkpoint_step=4500, prompt=JOINT_PROMPTS["tissue"], rtc_implementation="trained",
                         plush_tissue=True, allow_prompt_switch=True)
        directions = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
        config = SimpleNamespace(server_address=link.address, task=link.prompt, fps=30, actions_per_chunk=50,
                                 client_device="cpu", robot=SimpleNamespace(joint_directions=directions))
        client = SimpleNamespace(config=config, _send_observation_sync=lambda _: True,
                                 _mark_transport_failure=lambda _: None)

        def original_rebuild(owned, _):
            owned.channel = FakeWebSocket([])
            owned._observation_sender = LatestObservationSender(owned._send_observation_sync, key_fn=id)

        trials = SimpleNamespace(rebuild_transport=original_rebuild, check_cloud_guard=lambda _: None)
        with link.install(trials, rtc_timeline_factory=lambda *_: FakeRtcTimeline([])):
            trials.rebuild_transport(client, "tissue-episode")
            first = client.stub
            first.close()
            config.task = JOINT_PROMPTS["plush"]
            trials.rebuild_transport(client, "plush-episode")
            second = client.stub
            self.assertEqual(first.transport.prompt, JOINT_PROMPTS["tissue"])
            self.assertEqual(second.transport.prompt, JOINT_PROMPTS["plush"])
            self.assertIsNot(first._rtc_timeline, second._rtc_timeline)
            self.assertEqual(first._rtc_timeline.resets, 1)
            self.assertEqual(second._rtc_timeline.resets, 0)
            second.close()
            config.task = "arbitrary unreviewed instruction"
            with self.assertRaisesRegex(ValueError, "exact joint training prompt"):
                trials.rebuild_transport(client, "invalid-episode")

    def test_coordinate_contract_from_actual_recording(self):
        info = PROJECT / "data/lerobot/local/pi05_b601rs_train/meta/info.json"
        norm = PROJECT / "data/openpi_norm/pi05_b601rs_full/local/pi05_b601rs_train/norm_stats.json"
        direction = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
        proof = verify_coordinate_contract(info, norm, direction)
        self.assertEqual(proof["native_target_multipliers"]["gripper"], 6.0)
        self.assertLess(max(proof["training_mean_mapping_error_deg"].values()), 1.0)
        for joint, wrong in (("elbow_flex", 1.0), ("wrist_flex", 1.0), ("wrist_yaw", 1.0), ("gripper", 1.0)):
            with self.subTest(joint=joint), self.assertRaises(ValueError):
                verify_coordinate_contract(info, norm, {**direction, joint: wrong})

    def test_transport_preflight_uses_selected_checkpoint_norm(self):
        legacy = "a52530d3a8e2016f059eaeadc3246f2b49e80870278828581d04e51465d2b382"
        combined = "75b0111ad763a615bd6d047eb8785c00d2839216691e6e86b6659b245457282d"
        directions = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
        for step, expected, rtc in (
            (5000, legacy, None), (20000, legacy, None), (29000, legacy, None),
            (30000, combined, None), (26000, combined, "trained"),
        ):
            with self.subTest(step=step):
                link = OpenPITransport("ws://127.0.0.1:11788", checkpoint_step=step,
                                       checkpoint_sha256=CHECKPOINT, prompt=PROMPT, rtc_implementation=rtc)
                config = SimpleNamespace(server_address=link.address, task=PROMPT, fps=30,
                                         actions_per_chunk=50, client_device="cpu",
                                         robot=SimpleNamespace(joint_directions=directions))
                proof = link._check_config(config)
                self.assertEqual(proof["checkpoint_step"], step)
                self.assertEqual(proof["norm_stats_sha256"], expected)
        legacy_link = OpenPITransport("ws://127.0.0.1:11788", checkpoint_step=26000,
                                      checkpoint_sha256=CHECKPOINT, prompt=PROMPT)
        with self.assertRaisesRegex(ValueError, "No coordinate contract"):
            legacy_link._check_config(config)

    def test_managed_route_requires_verified_ssh_png_metadata(self):
        metadata = advertised_metadata()
        wrong = FakeWebSocket([msgpack.packb(metadata)])
        link = transport(connector=lambda *_: wrong, deployment_transport="ssh-png")
        with self.assertRaisesRegex(ValueError, "deployment_transport"):
            link.probe()
        self.assertTrue(wrong.closed)
        expected = {**metadata, "deployment_transport": "ssh-png", "image_codec": "png3-lossless",
                    "payload_integrity": "sha256-original-msgpack"}
        verified = FakeWebSocket([msgpack.packb(expected)])
        link = transport(connector=lambda *_: verified, deployment_transport="ssh-png")
        self.assertEqual(link.probe(), expected)
        self.assertTrue(verified.closed)

    def test_redcube_profile_keeps_task_checkpoint_and_norm_together(self):
        targets = np.array([5.0, 45.0, -50.0, 27.0, 8.0, 3.0, 12.0])
        payload = json.dumps({"norm_stats": {"actions": {"mean": targets.tolist()},
                                             "state": {"mean": (targets * DIRECTIONS).tolist()}}}).encode()
        norm_sha256 = sha256(payload).hexdigest()
        options = {"checkpoint_step": 1172, "prompt": REDCUBE_PROMPT, "rtc_implementation": "trained",
                   "redcube": True, "redcube_norm_sha256": norm_sha256}
        for overrides in ({"checkpoint_step": 1000}, {"rtc_implementation": None}, {"prompt": PROMPT},
                          {"paperbox": True}, {"redcube_norm_sha256": None}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                transport(**{**options, **overrides})

        link = transport(**options)
        self.assertEqual(link.expected_metadata["checkpoint_run"], REDCUBE_RTC_RUN)
        self.assertEqual(link.expected_metadata["norm_stats_sha256"], norm_sha256)
        directions = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
        config = SimpleNamespace(server_address=link.address, task=REDCUBE_PROMPT, fps=30, actions_per_chunk=50,
                                 client_device="cpu", robot=SimpleNamespace(joint_directions=directions))
        norm_path = PROJECT / "data/openpi_norm_20261128_redcube8/pi05_b601rs_full/local/pi05_b601rs_train/norm_stats.json"
        with patch.object(type(norm_path), "read_bytes", autospec=True, return_value=payload) as read:
            self.assertEqual(link._check_config(config)["norm_stats_sha256"], norm_sha256)
            read.assert_called_once_with(norm_path)
        with patch.object(type(norm_path), "read_bytes", return_value=b"wrong normalization"):
            with self.assertRaisesRegex(ValueError, "unexpected SHA-256"):
                link._check_config(config)

    def test_paperbox_requires_the_exact_trained_task_and_snapshot_family(self):
        for step in PAPERBOX_RTC_CHECKPOINTS:
            with self.subTest(step=step):
                options = dict(checkpoint_step=step, checkpoint_sha256=CHECKPOINT, rtc_implementation="trained")
                with self.assertRaises(ValueError):
                    OpenPITransport("ws://127.0.0.1:11788", prompt=PAPERBOX_PROMPT, **options)
                with self.assertRaisesRegex(ValueError, "exact training prompt"):
                    OpenPITransport("ws://127.0.0.1:11788", prompt=PROMPT, paperbox=True, **options)

                link = OpenPITransport("ws://127.0.0.1:11788", prompt=PAPERBOX_PROMPT, paperbox=True, **options)
                expected = {**link.expected_metadata, "device_kind": "NVIDIA A800", "rgb224_warmup_ms": 500.0}
                self.assertEqual(expected["checkpoint_run"], PAPERBOX_RTC_RUN)
                self.assertEqual(expected["norm_stats_sha256"], PAPERBOX_NORM_SHA256)
                link.connector = lambda *_: FakeWebSocket([msgpack.packb(expected)])
                self.assertEqual(link.probe(), expected)
                wrong = {**expected, "checkpoint_run": TRAINED_RTC_RUN}
                link.connector = lambda *_: FakeWebSocket([msgpack.packb(wrong)])
                with self.assertRaisesRegex(ValueError, "checkpoint_run"):
                    link.probe()

    def test_real_loopback_websocket_keeps_observation_and_action_coordinate_domains(self):
        input_seen = []
        failures = []
        rows = np.repeat(np.array([[0.0, 73.0, -67.0, 28.0, 11.0, -8.0, 19.0]],
                                  dtype=np.float32), ACTION_SHAPE[0], axis=0)

        def decode(packet):
            def array_hook(value):
                if b"__ndarray__" not in value:
                    return value
                return np.frombuffer(value[b"data"], value[b"dtype"]).reshape(value[b"shape"])
            return msgpack.unpackb(packet, raw=False, object_hook=array_hook)

        def handler(ws):
            try:
                metadata = {**advertised_metadata(), "device_kind": "NVIDIA GeForce RTX 4090"}
                ws.send(msgpack.packb(metadata, use_bin_type=True))
                input_seen.append(decode(ws.recv(timeout=1.0)))
                ws.send(msgpack.packb({"actions": rows, "server_timing": {"infer_ms": 123.0}},
                                      default=_pack_ndarray, use_bin_type=True))
            except Exception as error:
                failures.append(error)

        with serve(handler, "127.0.0.1", 0, compression=None, close_timeout=0.15) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.socket.getsockname()[1]
            events = []
            current = episode(transport(port), events)
            try:
                current.Ready(None)
                current.SendPolicyInstructions(None)
                source = make_observation()
                current.SendObservations(local_chunks(source))
                reply = pickle.loads(current.GetActions(None).data)
                self.assertEqual(len(reply), 50)
                self.assertEqual((reply[0][2], reply[-1][2]), (15, 64))
                self.assertAlmostEqual(reply[-1][1] - reply[0][1], 49.0 / 30.0, places=5)
                np.testing.assert_array_equal(np.stack([action[0] for action in reply]), rows)
                self.assertEqual(events[-1]["server_timing"], {"infer_ms": 123.0})
                self.assertTrue(input_seen)
                self.assertFalse(failures)
                self.assertEqual(input_seen[0]["prompt"], PROMPT)
                np.testing.assert_array_equal(input_seen[0]["observation/state"],
                                              [0.0, 72.0, 68.0, -31.0, -12.0, 8.0, 114.0])
                self.assertTrue(np.all(input_seen[0]["observation/image"] == 7))
                self.assertTrue(np.all(input_seen[0]["observation/wrist_image"] == 20))
            finally:
                current.close()
                server.shutdown()
                thread.join(timeout=1.0)

    def test_smoke_server_and_other_checkpoint_cannot_arm(self):
        for change in ({"smoke_noise_seed": 13}, {"checkpoint_sha256": "b" * 64},
                       {"checkpoint_step": 4999}, {"stateless": False}, {"rgb224_warmup_ms": 0.0},
                       {"device_kind": "cpu"}):
            with self.subTest(change=change):
                socket = FakeWebSocket([msgpack.packb({**advertised_metadata(), **change})])
                with self.assertRaises(ValueError):
                    transport(connector=lambda *_: socket).probe()
                self.assertTrue(socket.closed)

    def test_rtc_handshake_requires_the_exact_reviewed_profile(self):
        for step, other_step in ((5000, 30000), (30000, 5000)):
            options = {**RTC_OPTIONS, "checkpoint_step": step}
            correct = advertised_metadata(**options)
            socket = FakeWebSocket([msgpack.packb(correct)])
            with self.subTest(step=step):
                self.assertEqual(transport(**options, connector=lambda *_: socket).probe(), correct)
                self.assertTrue(socket.closed)

            for key, advertised in (
                ("rtc_guidance", {key: value for key, value in correct.items() if key != "rtc_guidance"}),
                ("rtc_guidance", {**correct, "rtc_guidance": 10}),
                ("rtc_guidance", {**correct, "rtc_guidance": 5.0}),
                ("checkpoint_step", {**correct, "checkpoint_step": other_step}),
                ("checkpoint_sha256", {**correct, "checkpoint_sha256": "b" * 64}),
            ):
                with self.subTest(step=step, key=key, value=advertised.get(key)):
                    socket = FakeWebSocket([msgpack.packb(advertised)])
                    with self.assertRaisesRegex(ValueError, key):
                        transport(**options, connector=lambda *_: socket).probe()
                    self.assertTrue(socket.closed)
            socket = FakeWebSocket([msgpack.packb(correct)])
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "without RTC"):
                transport(checkpoint_step=step, connector=lambda *_: socket).probe()

        with self.assertRaisesRegex(ValueError, "reviewed RTC profile"):
            transport(checkpoint_step=29000, rtc_guidance=10.0)

    def test_rtc_passes_prefix_and_preserves_repeated_step_reply_identity(self):
        prefix = np.arange(8 * 32, dtype=np.float32).reshape(8, 32)
        normalized = np.arange(50 * 32, dtype=np.float32).reshape(RTC_NORMALIZED_SHAPE)
        timeline = FakeRtcTimeline([None, (prefix, 3)])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**RTC_OPTIONS)),
                                rtc_reply(normalized, guided=0), rtc_reply(normalized, guided=1)])
        events = []
        current = episode(transport(**RTC_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            first = make_observation()
            second = None
            for index in range(2):
                source = first if index == 0 else make_observation(step=first.step)
                current.SendObservations(local_chunks(source))
                self.assertEqual(len(timeline.delivered), index)
                rows = pickle.loads(current.GetActions(None).data)
                self.assertEqual(len(rows), ACTION_SHAPE[0])
                self.assertEqual(rows[0][1:], (source.capture_time, source.step))
                expected = (source.step, source.capture_time)
                self.assertEqual(timeline.queries[index], expected)
                registration = timeline.delivered[index]
                self.assertEqual(registration[:2], expected)
                self.assertIs(registration[3], bool(index))
                np.testing.assert_array_equal(registration[2], normalized)
                self.assertIs(events[-1]["rtc_guided"], bool(index))
                if index:
                    second = source
            self.assertNotEqual(first.capture_time, second.capture_time)
            self.assertFalse(timeline.admission_waits)
            self.assertNotIn("rtc", msgpack.unpackb(socket.sent[0], raw=False))
            request = msgpack.unpackb(socket.sent[1], raw=False)["rtc"]
            self.assertEqual(request["committed_steps"], 3)
            self.assertEqual(request["prefix"][b"shape"], [8, 32])
            self.assertEqual(request["prefix"][b"data"], prefix.tobytes())
        finally:
            current.close()
        self.assertEqual(timeline.resets, 1)

    def test_trained_rtc_contract_requires_run_normalization_and_delay_cap(self):
        correct = advertised_metadata(**TRAINED_OPTIONS)
        verified = FakeWebSocket([msgpack.packb(correct)])
        self.assertEqual(transport(**TRAINED_OPTIONS, connector=lambda *_: verified).probe(), correct)
        for key, wrong in (
            ("checkpoint_run", "previous-run"), ("norm_stats_sha256", "9" * 64),
            ("rtc_max_delay", 25), ("rtc_implementation", "guided"),
        ):
            with self.subTest(key=key):
                invalid = FakeWebSocket([msgpack.packb({**correct, key: wrong})])
                with self.assertRaisesRegex(ValueError, key):
                    transport(**TRAINED_OPTIONS, connector=lambda *_: invalid).probe()
                self.assertTrue(invalid.closed)

    def test_trained_rtc_uses_exact_prefix_and_keeps_guidance_disabled(self):
        delay = 24
        normalized = np.arange(50 * 32, dtype=np.float32).reshape(RTC_NORMALIZED_SHAPE)
        timeline = FakeRtcTimeline([(normalized, delay + 1), (normalized, delay), (normalized + 1, delay)])
        socket = FakeWebSocket([
            msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)), trained_rtc_reply(normalized, 0),
            trained_rtc_reply(normalized, delay), trained_rtc_reply(normalized, delay),
        ])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            for _ in range(2):
                current.SendObservations(local_chunks(make_observation()))
                self.assertTrue(current.GetActions(None).data)
            self.assertNotIn("rtc", msgpack.unpackb(socket.sent[0], raw=False))
            request = msgpack.unpackb(socket.sent[1], raw=False)["rtc"]
            self.assertEqual(request["prefix"][b"shape"], [delay, 32])
            self.assertEqual(request["prefix"][b"data"], normalized[:delay].tobytes())
            replies = [event for event in events if event["event"] == "openpi_action_reply"]
            self.assertEqual([event["rtc_guided"] for event in replies], [False, False])
            self.assertEqual([event["rtc_conditioned"] for event in replies], [False, True])
            self.assertEqual(timeline.frozen_prefix_counts, [0, delay])
            self.assertEqual([registration[3] for registration in timeline.delivered], [False, True])
            with self.assertRaisesRegex(ValueError, "changed the committed action prefix"):
                current.SendObservations(local_chunks(make_observation()))
            with self.assertRaisesRegex(RuntimeError, "changed the committed action prefix"):
                current.GetActions(None)
            self.assertEqual(len(timeline.delivered), 2)
        finally:
            current.close()

    def test_trained_rtc_waits_for_pickup_then_admission_before_building_even_eligible_prefix(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None, (normalized, 5)])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0), trained_rtc_reply(normalized, 5)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        first = make_observation()
        current.SendObservations(local_chunks(first))
        waiting_for_pickup, waiting_for_admission, admit = Event(), Event(), Event()
        original_wait = current._condition.wait_for

        def observe_condition(predicate, timeout):
            if timeout != 0.1:
                waiting_for_pickup.set()
            return original_wait(predicate, timeout)

        def native_admission(step, captured, timeout_s):
            self.assertEqual((step, captured), (first.step, first.capture_time))
            waiting_for_admission.set()
            self.assertTrue(admit.wait(timeout_s))
            return "admitted"

        try:
            with (patch("openpi_act_bridge.TRAINED_RTC_ADMISSION_WAIT_S", 1.0),
                  patch.object(current._condition, "wait_for", side_effect=observe_condition),
                  patch.object(timeline, "wait_for_admission", side_effect=native_admission),
                  ThreadPoolExecutor(max_workers=1) as workers):
                future = workers.submit(current.SendObservations, local_chunks(make_observation(step=16)))
                self.assertTrue(waiting_for_pickup.wait(1.0))
                self.assertEqual(len(socket.sent), 1)
                self.assertTrue(current.GetActions(None).data)
                self.assertTrue(waiting_for_admission.wait(1.0))
                self.assertEqual(len(timeline.queries), 1)
                self.assertEqual(len(socket.sent), 1)
                admit.set()
                future.result(timeout=1.0)
            self.assertTrue(current.GetActions(None).data)
            self.assertEqual(timeline.frozen_prefix_counts, [0, 5])
            self.assertEqual(msgpack.unpackb(socket.sent[-1], raw=False)["rtc"]["committed_steps"], 5)
            waits = [event for event in events if event["event"] == "openpi_rtc_prior_admission_wait"]
            self.assertEqual([event["status"] for event in waits], ["admitted"])
        finally:
            current.close()

    def test_trained_rtc_discarded_prior_is_not_waited_on_in_native_queue(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None, (normalized, 5)])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0), trained_rtc_reply(normalized, 5)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            first = make_observation()
            current.SendObservations(local_chunks(first))
            with patch("openpi_act_bridge.time.time", return_value=first.capture_time + 1.25):
                self.assertFalse(current.GetActions(None).data)
            current.SendObservations(local_chunks(make_observation(step=16)))
            self.assertFalse(timeline.admission_waits)
            self.assertEqual(events[-2]["status"], "discarded")
            self.assertEqual(len(socket.sent), 2)
            self.assertIn("rtc", msgpack.unpackb(socket.sent[-1], raw=False))
        finally:
            current.close()

    def test_trained_rtc_wait_ignores_a_replaced_mailbox_identity(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        first = make_observation()
        current.SendObservations(local_chunks(first))
        waiting = Event()
        original_wait = current._condition.wait_for

        def observe_condition(predicate, timeout):
            waiting.set()
            return original_wait(predicate, timeout)

        try:
            with (patch("openpi_act_bridge.TRAINED_RTC_ADMISSION_WAIT_S", 1.0),
                  patch.object(current._condition, "wait_for", side_effect=observe_condition),
                  ThreadPoolExecutor(max_workers=1) as workers):
                capture = make_observation()
                future = workers.submit(current._wait_for_previous_admission, capture.step, capture.capture_time)
                self.assertTrue(waiting.wait(1.0))
                with current._condition:
                    packet, _, _, *other = current._reply
                    replacement = capture.step, capture.capture_time
                    current._last_observation = replacement
                    current._reply = (packet, *replacement, *other)
                    current._condition.notify_all()
                self.assertEqual(future.result(timeout=1.0), "discarded")
            self.assertFalse(timeline.admission_waits)
            self.assertEqual(events[-1]["previous_source_timestamp"], first.capture_time)
        finally:
            current.close()

    def test_trained_rtc_keeps_prefix_when_native_admission_takes_two_frames(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None, (normalized, 5)])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0), trained_rtc_reply(normalized, 5)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            current.SendObservations(local_chunks(make_observation()))
            self.assertTrue(current.GetActions(None).data)

            def delayed_admission(step, captured, remaining_s):
                return "admitted" if remaining_s >= 2 / FPS else "timeout"

            with patch.object(timeline, "wait_for_admission", side_effect=delayed_admission):
                current.SendObservations(local_chunks(make_observation(step=16)))
            self.assertEqual(msgpack.unpackb(socket.sent[-1], raw=False)["rtc"]["committed_steps"], 5)
            self.assertEqual(events[-2]["status"], "admitted")
        finally:
            current.close()

    def test_trained_rtc_admission_timeout_uses_stock_fallback(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None, (normalized, 5)])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0), trained_rtc_reply(normalized, 0)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            first = make_observation()
            current.SendObservations(local_chunks(first))
            self.assertTrue(current.GetActions(None).data)
            with patch.object(timeline, "wait_for_admission", return_value="timeout") as wait:
                current.SendObservations(local_chunks(make_observation(step=16)))
            step, captured, budget = wait.call_args.args
            self.assertEqual((step, captured), (first.step, first.capture_time))
            self.assertGreater(budget, 0.0)
            self.assertLessEqual(budget, TRAINED_RTC_ADMISSION_WAIT_S)
            self.assertEqual(events[-2]["status"], "timeout")
            self.assertTrue(events[-2]["stock_fallback"])
            self.assertFalse(events[-1]["rtc_conditioned"])
            self.assertNotIn("rtc", msgpack.unpackb(socket.sent[-1], raw=False))
            self.assertEqual(len(timeline.queries), 1)
        finally:
            current.close()

    def test_trained_rtc_admission_wait_obeys_capture_budget(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        now = 100.0

        def consume_capture_budget(step, captured, timeout_s):
            nonlocal now
            self.assertEqual((step, captured), (15, 100.0))
            self.assertGreater(timeout_s, 0.0)
            self.assertLessEqual(timeout_s, 0.0051)
            now = 101.26
            return "timeout"

        try:
            with (patch("openpi_act_bridge.time.time", side_effect=lambda: now),
                  patch.object(timeline, "wait_for_admission", side_effect=consume_capture_budget)):
                current.SendObservations(local_chunks(make_observation()))
                self.assertTrue(current.GetActions(None).data)
                now = 100.005
                fresh = make_observation(step=16)
                now = 101.25
                current.SendObservations(local_chunks(fresh))
            self.assertEqual(len(socket.sent), 1)
            self.assertEqual(len(timeline.queries), 1)
            self.assertEqual(events[-1]["event"], "openpi_observation_expired_before_send")
            self.assertEqual(events[-1]["stage"], "after_rtc_admission_wait")
        finally:
            current.close()

    def test_trained_rtc_close_during_admission_wait_skips_next_request(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        timeline = FakeRtcTimeline([None])
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**TRAINED_OPTIONS)),
                                trained_rtc_reply(normalized, 0)])
        events = []
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: socket), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        waiting, reset = Event(), Event()

        def native_admission(*_):
            waiting.set()
            self.assertTrue(reset.wait(1.0))
            return "reset"

        with (patch.object(timeline, "wait_for_admission", side_effect=native_admission),
              patch.object(timeline, "reset", side_effect=reset.set),
              ThreadPoolExecutor(max_workers=1) as workers):
            current.SendObservations(local_chunks(make_observation()))
            self.assertTrue(current.GetActions(None).data)
            future = workers.submit(current.SendObservations, local_chunks(make_observation(step=16)))
            self.assertTrue(waiting.wait(1.0))
            current.close()
            future.result(timeout=1.0)
        self.assertEqual(len(socket.sent), 1)
        self.assertEqual(len(timeline.queries), 1)
        self.assertEqual(events[-1]["status"], "reset")

    def test_rtc_reply_that_expires_before_delivery_never_registers(self):
        socket = FakeWebSocket([msgpack.packb(advertised_metadata(**RTC_OPTIONS)),
                                rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), guided=0)])
        timeline = FakeRtcTimeline([None])
        current = episode(transport(**RTC_OPTIONS, connector=lambda *_: socket), [], timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            source = make_observation()
            current.SendObservations(local_chunks(source))
            with patch("openpi_act_bridge.time.time", return_value=source.capture_time + 1.25):
                self.assertEqual(current.GetActions(None).data, b"")
            self.assertFalse(timeline.delivered)
        finally:
            current.close()

    def test_bad_rtc_sidecar_or_unexpected_guidance_never_reaches_scheduler(self):
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        for wire in (rtc_reply(normalized, guided=1), rtc_reply(normalized, guided=False),
                     rtc_reply(np.zeros(ACTION_SHAPE, dtype=np.float32), guided=0),
                     rtc_reply(np.full(RTC_NORMALIZED_SHAPE, np.nan, dtype=np.float32), guided=0),
                     rtc_reply({b"__ndarray__": True, b"dtype": ">f4", b"shape": [50, 32],
                                b"data": normalized.tobytes()}, guided=0)):
            with self.subTest(wire=repr(wire[:40])):
                socket = FakeWebSocket([msgpack.packb(advertised_metadata(**RTC_OPTIONS)), wire])
                timeline = FakeRtcTimeline([None])
                current = episode(transport(**RTC_OPTIONS, connector=lambda *_: socket), [], timeline)
                try:
                    current.Ready(None)
                    current.SendPolicyInstructions(None)
                    with self.assertRaises(ValueError):
                        current.SendObservations(local_chunks(make_observation()))
                    with self.assertRaises(RuntimeError):
                        current.GetActions(None)
                    self.assertFalse(timeline.delivered)
                finally:
                    current.close()

    def test_bad_action_dtype_shape_or_values_never_reach_receiving_queue(self):
        cases = (
            {b"__ndarray__": True, b"dtype": "|O", b"shape": [50, 7], b"data": b""},
            {b"__ndarray__": True, b"dtype": "<f4", b"shape": [7, 50], b"data": b""},
            np.full(ACTION_SHAPE, float("nan"), dtype=np.float32),
            np.full(ACTION_SHAPE, 100.0, dtype=np.float32),  # J7 would become 600 degrees.
        )
        for actions in cases:
            with self.subTest(kind=type(actions), nan=repr(actions)[:60]):
                socket = FakeWebSocket([msgpack.packb(advertised_metadata()),
                                        msgpack.packb({"actions": actions}, default=_pack_ndarray)])
                events = []
                current = episode(transport(connector=lambda *_: socket), events)
                try:
                    current.Ready(None)
                    current.SendPolicyInstructions(None)
                    with self.assertRaises(ValueError):
                        current.SendObservations(local_chunks(make_observation()))
                    with self.assertRaises(RuntimeError):
                        current.GetActions(None)
                    self.assertEqual(events[-1]["event"], "openpi_transport_error")
                finally:
                    current.close()

    def test_expired_observation_never_sent_and_fresh_observation_can_follow(self):
        rows = np.zeros(ACTION_SHAPE, dtype=np.float32)
        socket = FakeWebSocket([msgpack.packb(advertised_metadata()),
                                msgpack.packb({"actions": rows}, default=_pack_ndarray)])
        events = []
        current = episode(transport(connector=lambda *_: socket), events)
        try:
            current.Ready(None)
            current.SendPolicyInstructions(None)
            current.SendObservations(local_chunks(make_observation(age_s=2.0)))
            self.assertFalse(socket.sent)
            self.assertFalse(socket.closed)
            drop = events[-1]
            self.assertEqual(drop["event"], "openpi_observation_expired_before_send")
            self.assertEqual(drop["stage"], "before_prepare")
            self.assertEqual(drop["wire_bytes_written"], 0)
            current.SendObservations(local_chunks(make_observation()))
            self.assertEqual(len(socket.sent), 1)
            self.assertEqual(len(pickle.loads(current.GetActions(None).data)), ACTION_SHAPE[0])
            event = events[-1]
            self.assertGreaterEqual(event["pre_send_observation_age_ms"], 0.0)
            self.assertAlmostEqual(event["wire_send_ms"] + event["wire_reply_wait_ms"], event["roundtrip_ms"])
        finally:
            current.close()

    def test_expiry_after_preparation_never_starts_writing_or_closes_socket(self):
        for times in ((0.1, 1.25), (0.1, 1.1, 1.25)):
            with self.subTest(pre_send_clock=times):
                socket = FakeWebSocket([msgpack.packb(advertised_metadata())])
                events = []
                current = episode(transport(connector=lambda *_: socket), events)
                current.Ready(None)
                current.SendPolicyInstructions(None)
                try:
                    source = make_observation()
                    with patch("openpi_act_bridge.time.time",
                               side_effect=[source.capture_time + delta for delta in times]):
                        current.SendObservations(local_chunks(source))
                    self.assertFalse(socket.sent)
                    self.assertFalse(socket.closed)
                    self.assertEqual(events[-1]["event"], "openpi_observation_expired_before_send")
                    self.assertEqual(events[-1]["stage"], "before_send")
                    self.assertEqual(current.GetActions(None).data, b"")
                finally:
                    current.close()

    def test_receive_timeout_discards_old_socket_and_next_fresh_reply_is_delivered(self):
        metadata = msgpack.packb(advertised_metadata(**TRAINED_OPTIONS))
        first = ReceiveTimeoutWebSocket([metadata])
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        second = FakeWebSocket([metadata, trained_rtc_reply(normalized, 0)])
        sockets = iter((first, second))
        events = []
        timeline = FakeRtcTimeline([None, None])
        current = episode(transport(**TRAINED_OPTIONS, connector=lambda *_: next(sockets)), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            with self.assertRaises(TimeoutError):
                current.SendObservations(local_chunks(make_observation(step=15)))
            wire_failure = next(event for event in events if event["event"] == "openpi_wire_failure")
            self.assertEqual(wire_failure["stage"], "receive")
            self.assertGreaterEqual(wire_failure["wire_reply_wait_ms"], 0.0)
            self.assertTrue(first.closed)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._socket is second, timeout=1))
            self.assertEqual(current.GetActions(None).data, b"")
            self.assertFalse(timeline.delivered)
            fresh = make_observation(step=16)
            current.SendObservations(local_chunks(fresh))
            actions = pickle.loads(current.GetActions(None).data)
            self.assertEqual(actions[0][1:], (fresh.capture_time, 16))
            self.assertEqual(len(first.sent), 1)
            self.assertEqual(len(second.sent), 1)
            self.assertEqual(len(timeline.delivered), 1)
            self.assertEqual(timeline.resets, 0)
        finally:
            current.close()

    def test_long_reconnect_keeps_socket_without_sending_old_capture(self):
        for profile in (PAPERBOX_OPTIONS, REDCUBE_OPTIONS):
            with self.subTest(step=profile["checkpoint_step"]):
                self._check_long_reconnect(profile)

    def test_verified_warm_socket_receives_only_a_new_observation_after_timeout(self):
        metadata = msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))
        reply = trained_rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), 0)
        active = ScriptedWebSocket([metadata, reply, TimeoutError("lost reply")])
        spare = FakeWebSocket([metadata, reply])
        next_spare = FakeWebSocket([metadata])
        sockets = iter((active, spare, next_spare))
        timeline = FakeRtcTimeline([None] * 3)
        events = []
        current = episode(transport(**REDCUBE_OPTIONS, warm_standby=True,
                                    connector=lambda *_: next(sockets)), events, timeline)

        def capture(step):
            return make_observation(step=step, overrides={"task": REDCUBE_PROMPT, JOINT_NAMES[0]: float(step)})

        try:
            current.Ready(None)
            current.SendPolicyInstructions(None)
            first = capture(15)
            current.SendObservations(local_chunks(first))
            self.assertTrue(current.GetActions(None).data)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._standby_socket is spare, timeout=1))
            self.assertEqual(spare.sent, [])
            with self.assertRaisesRegex(TimeoutError, "lost reply"):
                current.SendObservations(local_chunks(capture(16)))
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._socket is spare, timeout=1))
            self.assertTrue(active.closed)
            self.assertEqual(spare.sent, [])
            self.assertEqual(current.GetActions(None).data, b"")
            fresh = capture(17)
            current.SendObservations(local_chunks(fresh))
            self.assertEqual(pickle.loads(current.GetActions(None).data)[0][1:], (fresh.capture_time, fresh.step))
            self.assertEqual([r[:2] for r in timeline.delivered], [(15, first.capture_time), (17, fresh.capture_time)])
            self.assertEqual(len(active.sent), 2)
            self.assertEqual(len(spare.sent), 1)
            self.assertNotEqual(active.sent[1], spare.sent[0])
            self.assertEqual(next_spare.sent, [])
            self.assertTrue(any(e.get("warm_standby") for e in events if e["event"] == "openpi_reconnect_ready"))
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._standby_socket is next_spare, timeout=1))
        finally:
            current.close()
        self.assertTrue(spare.closed)
        self.assertTrue(next_spare.closed)

    def test_warm_socket_rejects_wrong_model_and_leaves_active_sender_healthy(self):
        for standby in (None, "ws://127.0.0.1:11789"):
            with self.subTest(standby_url=standby):
                self._check_wrong_standby_model(standby)

    def _check_wrong_standby_model(self, standby):
        metadata = advertised_metadata(**REDCUBE_OPTIONS)
        reply = trained_rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), 0)
        active = FakeWebSocket([msgpack.packb(metadata), reply, reply])
        invalid = FakeWebSocket([msgpack.packb({**metadata, "checkpoint_sha256": "f" * 64})])
        sockets = iter((active, invalid))
        events = []
        current = episode(transport(**REDCUBE_OPTIONS, warm_standby=True, standby_url=standby,
                                    connector=lambda *_: next(sockets)),
                          events, FakeRtcTimeline([None, None]))
        try:
            current.Ready(None)
            current.SendPolicyInstructions(None)
            for step in (15, 16):
                current.SendObservations(local_chunks(make_observation(step=step, overrides={"task": REDCUBE_PROMPT})))
                self.assertTrue(current.GetActions(None).data)
                with current._condition:
                    self.assertTrue(current._condition.wait_for(lambda: not current._standby_opening, timeout=1))
                self.assertIsNone(current._standby_socket)
            self.assertTrue(invalid.closed)
            self.assertEqual(invalid.sent, [])
            self.assertFalse(active.closed)
            self.assertEqual(len(active.sent), 2)
            self.assertEqual([e["event"] for e in events].count("openpi_standby_unavailable"), 1)
        finally:
            current.close()

    def test_warm_handshake_finishing_after_close_releases_its_socket(self):
        metadata = msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))
        reply = trained_rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), 0)
        active = FakeWebSocket([metadata, reply])
        entered, release, closed = Event(), Event(), Event()

        class LateStandby(FakeWebSocket):
            def recv(self, *, timeout):
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("test did not release standby handshake")
                return super().recv(timeout=timeout)

            def close(self):
                super().close()
                closed.set()

        late = LateStandby([metadata])
        sockets = iter((active, late))
        current = episode(transport(**REDCUBE_OPTIONS, warm_standby=True, connector=lambda *_: next(sockets)),
                          [], FakeRtcTimeline([None]))
        try:
            current.Ready(None)
            current.SendPolicyInstructions(None)
            current.SendObservations(local_chunks(make_observation(overrides={"task": REDCUBE_PROMPT})))
            self.assertTrue(entered.wait(1))
            current.close()
            release.set()
            self.assertTrue(closed.wait(1))
            self.assertTrue(active.closed)
            self.assertFalse(late.sent)
            self.assertIsNone(current._standby_socket)
            self.assertEqual(current.GetActions(None).data, b"")
        finally:
            release.set()
            current.close()

    def test_warm_socket_and_cold_reconnect_failures_share_one_recovery_window(self):
        for standby in (None, "ws://127.0.0.1:11789"):
            with self.subTest(standby_url=standby):
                self._check_warm_socket_recovery(standby)

    def _check_warm_socket_recovery(self, standby):
        from backend.run.observation_sender import LatestObservationSender

        metadata = msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))
        reply = trained_rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), 0)
        active = ScriptedWebSocket([metadata, reply, TimeoutError("lost active reply")])
        spare = ScriptedWebSocket([metadata, TimeoutError("lost standby reply")])
        sockets = iter((active, spare))

        def connect(*_):
            socket = next(sockets, None)
            if socket is None:
                raise TimeoutError("cold reconnect failed")
            return socket

        timeline = FakeRtcTimeline([None] * 3)
        current = episode(transport(**REDCUBE_OPTIONS, warm_standby=True, standby_url=standby,
                                    connector=connect), [], timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        stopped = Event()
        cold_error_counted = Event()

        def stop(_error):
            current.close()
            stopped.set()

        def send(obs):
            current.SendObservations(local_chunks(obs))
            return True

        sender = LatestObservationSender(send, on_failure=stop)
        current.bind_observation_sender(sender)
        handle_failure = sender._handle_failure

        def observe_failure(error):
            handle_failure(error)
            if sender.snapshot().send_failed == 3:
                cold_error_counted.set()

        sender._handle_failure = observe_failure
        sender.start()
        try:
            def submit(step):
                self.assertTrue(sender.submit(make_observation(step=step, overrides={"task": REDCUBE_PROMPT})).accepted)

            submit(15)
            self.assertTrue(current.GetActions(None).data)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._standby_socket is spare, timeout=1))
            submit(16)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._socket is spare, timeout=1))
            submit(17)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._reconnect_error is not None, timeout=1))
            self.assertFalse(stopped.is_set())
            submit(18)
            self.assertTrue(cold_error_counted.wait(1))
            state = sender.snapshot()
            self.assertFalse(stopped.is_set())
            self.assertFalse(state.fatal)
            self.assertEqual((state.send_succeeded, state.send_failed, state.consecutive_failures), (1, 3, 3))
            self.assertEqual((len(active.sent), len(spare.sent)), (2, 1))
            self.assertEqual([r[0] for r in timeline.delivered], [15])
        finally:
            current.close()
            self.assertTrue(sender.stop())

    def test_independent_ssh_standby_requires_distinct_local_endpoint(self):
        for invalid in ("ws://example.org:11789", "ws://127.0.0.1:11788/", "ws://127.0.0.1:11789/path",
                        "ws://name@127.0.0.1:11789", "ws://127.0.0.1:0"):
            with self.subTest(standby_url=invalid), self.assertRaises(ValueError):
                transport(**REDCUBE_OPTIONS, standby_url=invalid)
        with self.assertRaises(ValueError):
            transport(**PAPERBOX_OPTIONS, standby_url="ws://127.0.0.1:11789")

    def test_independent_ssh_standby_alternates_and_never_resends_failed_capture(self):
        primary, backup = "ws://127.0.0.1:11788", "ws://127.0.0.1:11789"
        metadata = msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))
        reply = trained_rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), 0)
        first_a = ScriptedWebSocket([metadata, reply, TimeoutError("A late")])
        first_b = ScriptedWebSocket([metadata, reply, TimeoutError("B late")])
        second_a, second_b = FakeWebSocket([metadata, reply]), FakeWebSocket([metadata])
        sockets = {primary: iter((first_a, second_a)), backup: iter((first_b, second_b))}
        events = []
        timeline = FakeRtcTimeline([None] * 5)
        current = episode(transport(**REDCUBE_OPTIONS, standby_url=backup,
                                    connector=lambda url, _: next(sockets[url])), events, timeline)

        def send(step):
            current.SendObservations(local_chunks(make_observation(
                step=step, overrides={"task": REDCUBE_PROMPT, JOINT_NAMES[0]: float(step)})))

        def wait_socket(attribute, target):
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: getattr(current, attribute) is target, timeout=1))

        try:
            current.Ready(None)
            current.SendPolicyInstructions(None)
            wait_socket("_standby_socket", first_b)
            self.assertFalse(first_a.sent or first_b.sent)
            for start, active, spare, replacement in ((15, first_a, first_b, second_a),
                                                      (17, first_b, second_a, second_b)):
                send(start)
                self.assertEqual(pickle.loads(current.GetActions(None).data)[0][2], start)
                self.assertFalse(spare.sent)
                with self.assertRaises(TimeoutError):
                    send(start + 1)
                wait_socket("_socket", spare)
                wait_socket("_standby_socket", replacement)
                self.assertTrue(active.closed)
                self.assertFalse(spare.sent or replacement.sent)
            send(19)
            self.assertEqual(pickle.loads(current.GetActions(None).data)[0][2], 19)
            sent = first_a.sent + first_b.sent + second_a.sent
            self.assertEqual((len(sent), len(set(sent))), (5, 5))
            self.assertEqual([r[0] for r in timeline.delivered], [15, 17, 19])
            self.assertEqual([e["ssh_lane"] for e in events if e["event"] == "openpi_action_reply"], [0, 1, 0])
        finally:
            current.close()
        self.assertTrue(second_a.closed and second_b.closed)

    def test_late_independent_handshake_does_not_replace_newer_verified_standby(self):
        primary, backup = "ws://127.0.0.1:11788", "ws://127.0.0.1:11789"
        metadata = msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))
        reply = trained_rtc_reply(np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32), 0)
        first = ScriptedWebSocket([metadata, TimeoutError("primary late")])
        recovered = FakeWebSocket([metadata, reply])
        valid = FakeWebSocket([metadata])
        entered, release, disposed = Event(), Event(), Event()

        class Late(FakeWebSocket):
            def recv(self, *, timeout):
                entered.set()
                if not release.wait(3):
                    raise TimeoutError("test did not release second lane")
                return super().recv(timeout=timeout)

            def close(self):
                super().close()
                disposed.set()

        late = Late([metadata])
        sockets = {primary: iter((first, recovered)), backup: iter((late, valid))}
        timeline = FakeRtcTimeline([None, None])
        current = episode(transport(**REDCUBE_OPTIONS, standby_url=backup, max_observation_age_s=0.3,
                                    connector=lambda url, _: next(sockets[url])), [], timeline)

        def send(step):
            current.SendObservations(local_chunks(make_observation(step=step, overrides={"task": REDCUBE_PROMPT})))

        try:
            current.Ready(None)
            current.SendPolicyInstructions(None)
            self.assertTrue(entered.wait(1))
            with self.assertRaisesRegex(TimeoutError, "primary late"):
                send(15)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._reconnect_error is not None, timeout=1))
            with self.assertRaisesRegex(TimeoutError, "standby handshake timed out"):
                send(16)
            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._standby_socket is valid, timeout=1))
                self.assertIs(current._socket, recovered)
            release.set()
            self.assertTrue(disposed.wait(1))
            self.assertIs(current._standby_socket, valid)
            send(17)
            self.assertEqual(pickle.loads(current.GetActions(None).data)[0][2], 17)
            self.assertEqual((len(first.sent), len(recovered.sent), len(late.sent), len(valid.sent)), (1, 1, 0, 0))
        finally:
            release.set()
            current.close()

    def _check_long_reconnect(self, profile):
        metadata = msgpack.packb(advertised_metadata(**profile))
        first = ReceiveTimeoutWebSocket([metadata])
        normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)
        second = FakeWebSocket([metadata, trained_rtc_reply(normalized, 0)])
        attempts = iter((first, second))
        reconnect_entered, release_reconnect = Event(), Event()

        def connect(*_):
            socket = next(attempts)
            if socket is second:
                reconnect_entered.set()
                if not release_reconnect.wait(2.0):
                    raise AssertionError("The test did not release the handshake.")
            return socket

        def capture(*, age_s=0.0):
            return make_observation(step=17, age_s=age_s, overrides={"task": profile["prompt"]})

        events = []
        timeline = FakeRtcTimeline([None, None, None])
        current = episode(transport(**profile, connector=connect), events, timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            with ThreadPoolExecutor(max_workers=1) as sender:
                failing = sender.submit(current.SendObservations, local_chunks(capture()))
                try:
                    self.assertTrue(reconnect_entered.wait(1.0))
                    with self.assertRaisesRegex(TimeoutError, "injected wire timeout"):
                        failing.result(timeout=0.5)
                    self.assertTrue(first.closed)
                    before_reconnect = capture(age_s=0.4)
                    pending = sender.submit(current.SendObservations, local_chunks(before_reconnect))
                    pending.result(timeout=0.5)
                    self.assertEqual(current.GetActions(None).data, b"")
                    self.assertFalse(second.sent)
                    self.assertFalse(timeline.delivered)
                finally:
                    release_reconnect.set()

            with current._condition:
                self.assertTrue(current._condition.wait_for(lambda: current._socket is second, timeout=1.0))
            current.SendObservations(local_chunks(before_reconnect))
            self.assertFalse(second.sent)
            self.assertFalse(second.closed)
            self.assertEqual(current.GetActions(None).data, b"")
            self.assertFalse(timeline.delivered)

            fresh = capture()
            current.SendObservations(local_chunks(fresh))
            self.assertEqual(len(first.sent), 1)
            self.assertEqual(len(second.sent), 1)
            self.assertEqual(pickle.loads(current.GetActions(None).data)[0][1:], (fresh.capture_time, fresh.step))
            self.assertEqual([registration[:2] for registration in timeline.delivered], [(fresh.step, fresh.capture_time)])
            self.assertEqual(timeline.resets, 0)
        finally:
            current.close()

    def test_native_sender_keeps_latest_capture_waiting_across_handshake_timeouts(self):
        from backend.run.observation_sender import LatestObservationSender

        first = ReceiveTimeoutWebSocket([msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))])
        reconnect_started = [Event(), Event()]
        release_reconnect = [Event(), Event()]
        attempts = iter(range(3))

        def connect(*_):
            attempt = next(attempts, 3)
            if attempt == 0:
                return first
            if attempt <= 2:
                reconnect_started[attempt - 1].set()
                if not release_reconnect[attempt - 1].wait(2.0):
                    raise AssertionError("The test did not release the handshake.")
            raise TimeoutError("injected outage persists")

        timeline = FakeRtcTimeline([None])
        current = episode(transport(**REDCUBE_OPTIONS, connector=connect), [], timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        stopped = Event()
        fatal_errors = []

        def stop(error):
            fatal_errors.append(error)
            current.close()
            stopped.set()

        def send(observation):
            current.SendObservations(local_chunks(observation))
            return True

        def capture(step):
            return make_observation(step=step, overrides={"task": REDCUBE_PROMPT})

        def wait_for_failed(count):
            deadline = time.monotonic() + 1.0
            while sender.snapshot().send_failed < count and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(sender.snapshot().send_failed, count)

        sender = LatestObservationSender(send, on_failure=stop)
        current.bind_observation_sender(sender)
        sender.start()
        try:
            self.assertTrue(sender.submit(capture(15)).accepted)
            self.assertTrue(reconnect_started[0].wait(1.0))
            wait_for_failed(1)
            for step in range(16, 24):
                self.assertTrue(sender.submit(capture(step)).accepted)
            waiting = sender.snapshot()
            self.assertTrue(waiting.pending)
            self.assertEqual(waiting.send_started, 1)
            self.assertEqual(waiting.send_succeeded, 0)
            self.assertEqual(waiting.consecutive_failures, 1)
            self.assertFalse(waiting.fatal)

            release_reconnect[0].set()
            self.assertTrue(reconnect_started[1].wait(1.0))
            wait_for_failed(2)
            self.assertFalse(sender.snapshot().fatal)
            self.assertTrue(sender.submit(capture(24)).accepted)
            release_reconnect[1].set()
            wait_for_failed(3)

            failed = sender.snapshot()
            self.assertEqual((failed.send_failed, failed.consecutive_failures), (3, 3))
            self.assertEqual(failed.send_succeeded, 0)
            self.assertFalse(failed.fatal)
            self.assertEqual(fatal_errors, [])
            self.assertFalse(stopped.is_set())
            self.assertEqual(current.GetActions(None).data, b"")
            self.assertFalse(timeline.delivered)
        finally:
            for release in release_reconnect:
                release.set()
            current.close()
            self.assertTrue(sender.stop())

    def test_paperbox_network_recovery_expires_once_after_consecutive_deadlines(self):
        from backend.run.observation_sender import LatestObservationSender

        events = []
        fatal_errors = []
        timeline = FakeRtcTimeline([])
        current = episode(transport(**{**PAPERBOX_OPTIONS, "checkpoint_step": 1000}), events, timeline)
        self.addCleanup(current.close)
        sender = LatestObservationSender(lambda _obs: True, on_failure=fatal_errors.append)
        current.bind_observation_sender(sender)

        with patch("openpi_act_bridge.Timer") as timer_factory:
            for count in range(1, 5):
                sender._consecutive_failures = count
                sender._handle_failure(_ObservationDeadlineExceeded("injected network timeout"))
            self.assertFalse(sender.snapshot().fatal)
            self.assertEqual(fatal_errors, [])
            timer_factory.assert_called_once()
            self.assertEqual(timer_factory.call_args.args[0], 8.0)
            timer_factory.return_value.start.assert_called_once_with()

            started_wall, deadline, _timer = current._network_recovery
            self.assertFalse(timeline.action_admission_allowed(started_wall - 0.01, deadline - 1))
            self.assertFalse(timeline.action_admission_allowed(started_wall + 0.01, deadline))
            timeline.on_action_admitted(started_wall - 0.01, deadline - 1)
            timer_factory.return_value.cancel.assert_not_called()
            self.assertEqual(current.GetActions(None).data, b"")

            callback = timer_factory.call_args.args[1]
            with patch("openpi_act_bridge.time.monotonic", return_value=deadline):
                callback(*timer_factory.call_args.kwargs["args"])
                callback(*timer_factory.call_args.kwargs["args"])

        with self.assertRaisesRegex(RuntimeError, "recovery expired"):
            current.GetActions(None)
        self.assertEqual([row["event"] for row in events], [
            "openpi_network_recovery_started", "openpi_network_recovery_expired",
        ])

    def test_paperbox_network_recovery_cancels_on_new_admission_and_close(self):
        from backend.run.observation_sender import LatestObservationSender

        events = []
        timeline = FakeRtcTimeline([])
        current = episode(transport(**{**PAPERBOX_OPTIONS, "checkpoint_step": 1000}), events, timeline)
        self.addCleanup(current.close)
        sender = LatestObservationSender(lambda _obs: True)
        current.bind_observation_sender(sender)
        timeout = _ObservationDeadlineExceeded("injected network timeout")

        with patch("openpi_act_bridge.Timer") as timer_factory:
            sender._handle_failure(timeout)
            started_wall, deadline, _timer = current._network_recovery
            callback = timer_factory.call_args.args[1]
            timeline.on_action_admitted(started_wall + 0.01, deadline - 0.5)
            self.assertIsNone(current._network_recovery)
            timer_factory.return_value.cancel.assert_called_once_with()

            # This regression simulates two distinct recovery windows.
            # Coarse monotonic clocks on Windows may otherwise return the same tick.
            with patch("openpi_act_bridge.time.monotonic", return_value=time.monotonic() + 0.10):
                sender._handle_failure(timeout)
            self.assertIsNotNone(current._network_recovery)
            self.assertNotEqual(deadline, current._network_recovery[1])
            callback(deadline)  # A cancelled old timer cannot end the new window.
            self.assertIsNotNone(current._network_recovery)

            current.close()
            self.assertEqual(timer_factory.return_value.cancel.call_count, 2)
            callback(*timer_factory.call_args.kwargs["args"])

        self.assertEqual(current.GetActions(None).data, b"")
        self.assertEqual([row["event"] for row in events], [
            "openpi_network_recovery_started", "openpi_network_recovery_completed",
            "openpi_network_recovery_started",
        ])

    def test_5k_recovery_requires_a_newly_queued_reply_after_three_timeouts(self):
        from backend.run.observation_sender import LatestObservationSender
        from openpi_live_rtc_queue import _RTCTrajectory
        from test_openpi_live_rtc_queue import native_updates, packet, trajectory

        for profile in ({"checkpoint_step": 5000, "rtc_guidance": 10.0},
                        {**TRAINED_OPTIONS, "checkpoint_step": 5000}):
            with self.subTest(profile=profile), patch("openpi_act_bridge.Timer"):
                base = trajectory()
                base._pending.clear()
                native_updates(base)
                wrapper = _RTCTrajectory(base, "trial", trained_max_delay=24 if "rtc_implementation" in profile else None)
                events = []
                current = episode(transport(**profile), events, wrapper.timeline)
                self.addCleanup(current.close)
                fatal = []
                sender = LatestObservationSender(lambda _obs: True, on_failure=fatal.append)
                current.bind_observation_sender(sender)
                for reason in ("action reply timed out", "handshake timed out", "handshake timed out"):
                    sender._consecutive_failures += 1
                    sender._handle_failure(_ObservationDeadlineExceeded(reason))
                self.assertFalse(sender.snapshot().fatal)
                self.assertEqual(fatal, [])
                started, _, timer = current._network_recovery
                self.assertEqual(current.GetActions(None).data, b"")
                normalized = np.zeros(RTC_NORMALIZED_SHAPE, dtype=np.float32)

                def put(step, captured):
                    rows = packet(wrapper.timeline, step, captured, normalized, conditioned=False)
                    return wrapper.push_many(rows, now=time.monotonic())

                # The reply was already published before the outage, even though
                # the queue has space for it and its own age is still valid.
                self.assertEqual(put(41, started - 0.1)["stale"], 50)
                # A fresh reply can also have no runnable slots.
                base._dispatched_timestep = 90
                self.assertEqual(put(41, started + 0.001)["stale"], 50)
                self.assertIs(current._network_recovery[2], timer)
                # The next fresh chunk advances the trajectory.
                self.assertEqual(put(91, started + 0.002)["stale"], 0)
                self.assertEqual(len(base._pending), 50)
                self.assertIsNone(current._network_recovery)
                timer.cancel.assert_called_once()
                self.assertEqual([row["event"] for row in events], [
                    "openpi_network_recovery_started", "openpi_network_recovery_completed",
                ])
                # A delayed timer cannot admit another packet past the next window.
                sender._handle_failure(_ObservationDeadlineExceeded("another outage"))
                started, deadline, _ = current._network_recovery
                with patch("openpi_live_rtc_queue.time.monotonic", return_value=deadline):
                    self.assertEqual(put(141, started + 0.001)["stale"], 50)
                    with self.assertRaisesRegex(RuntimeError, "recovery expired"):
                        current.GetActions(None)
                self.assertEqual(len(base._pending), 50)
                self.assertEqual(events[-1]["event"], "openpi_network_recovery_expired")

    def test_late_background_handshake_cannot_reopen_closed_episode(self):
        reconnect_entered, release_reconnect, replacement_closed = Event(), Event(), Event()
        metadata = msgpack.packb(advertised_metadata(**REDCUBE_OPTIONS))

        class Replacement(FakeWebSocket):
            def close(self):
                super().close()
                replacement_closed.set()

        first = ReceiveTimeoutWebSocket([metadata])
        replacement = Replacement([metadata])
        sockets = iter((first, replacement))

        def connect(*_):
            socket = next(sockets)
            if socket is replacement:
                reconnect_entered.set()
                if not release_reconnect.wait(2.0):
                    raise AssertionError("The test did not release the handshake.")
            return socket

        timeline = FakeRtcTimeline([None])
        current = episode(transport(**REDCUBE_OPTIONS, connector=connect), [], timeline)
        current.Ready(None)
        current.SendPolicyInstructions(None)
        try:
            with self.assertRaisesRegex(TimeoutError, "injected wire timeout"):
                current.SendObservations(local_chunks(make_observation(overrides={"task": REDCUBE_PROMPT})))
            self.assertTrue(reconnect_entered.wait(1.0))
            current.close()
            release_reconnect.set()
            self.assertTrue(replacement_closed.wait(1.0))
            self.assertFalse(replacement.sent)
            self.assertEqual(current.GetActions(None).data, b"")
            self.assertFalse(timeline.delivered)
        finally:
            release_reconnect.set()
            current.close()

    def test_native_sender_keeps_pending_capture_at_same_step(self):
        for profile in (PAPERBOX_OPTIONS, REDCUBE_OPTIONS, TRAINED_OPTIONS,
                        {"checkpoint_step": 5000, "rtc_guidance": 10.0}):
            with self.subTest(step=profile["checkpoint_step"]):
                self._check_pending_same_step_capture(profile)

    def _check_pending_same_step_capture(self, profile):
        from backend.run.observation_sender import LatestObservationSender

        # Rebuild through the operator bridge and use the installed vendor sender's real discard rule.
        channel = FakeWebSocket([])
        client = SimpleNamespace(config=None, _send_observation_sync=lambda _obs: True,
                                 _mark_transport_failure=lambda _err: None)

        def rebuild(owned, _episode_id):
            owned.channel = channel
            owned._observation_sender = LatestObservationSender(owned._send_observation_sync)

        trial_module = SimpleNamespace(rebuild_transport=rebuild, check_cloud_guard=lambda _config: None)
        link = transport(**profile)
        timeline = FakeRtcTimeline([None])
        with patch.object(link, "_check_config"), link.install(trial_module, rtc_timeline_factory=lambda *_: timeline):
            trial_module.rebuild_transport(client, "same-step-test")
            sender = client._observation_sender
            old = make_observation(step=17, age_s=0.05)
            newer = make_observation(step=17)
            sender._queue.put_nowait(newer)
            sender._discard_matching_pending(old)
            self.assertIs(sender._queue.get_nowait(), newer)
            sender._queue.put_nowait(newer)
            sender._discard_matching_pending(newer)
            self.assertTrue(sender._queue.empty())
            client.channel.close()

    def test_cancel_discards_reply_and_unblocks_waiters(self):
        started, released = Event(), Event()

        class WaitingSocket(FakeWebSocket):
            def recv(self, *, timeout):
                if not self.sent:
                    return super().recv(timeout=timeout)
                started.set()
                if not released.wait(timeout):
                    raise TimeoutError("Test connection was not cancelled.")
                return msgpack.packb({"actions": np.zeros(ACTION_SHAPE, dtype=np.float32)},
                                     default=_pack_ndarray)

            def close(self):
                released.set()
                super().close()

        socket = WaitingSocket([msgpack.packb(advertised_metadata())])
        current = episode(transport(connector=lambda *_: socket), [])
        current.Ready(None)
        current.SendPolicyInstructions(None)
        with ThreadPoolExecutor(max_workers=1) as workers:
            request = workers.submit(current.SendObservations, local_chunks(make_observation()))
            self.assertTrue(started.wait(1.0))
            current.close()
            request.result(timeout=1.0)
        self.assertEqual(current.GetActions(None).data, b"")
        self.assertTrue(socket.closed)




    def test_upload_backpressure_expires_without_waiting_for_an_operator(self):
        class BlockedUpload(FakeWebSocket):
            def send(self, packet):
                if not released.wait(2.0):
                    raise AssertionError("Transport did not cancel a stalled write.")
                if not send_returns:
                    raise OSError("Test socket was cancelled.")

            def close(self):
                released.set()
                super().close()

        for send_returns in (False, True):
            with self.subTest(send_returns=send_returns):
                released = Event()
                socket = BlockedUpload([msgpack.packb(advertised_metadata())])
                successor = FakeWebSocket([msgpack.packb(advertised_metadata())])
                sockets = iter((socket, successor))
                current = episode(transport(connector=lambda *_: next(sockets), max_observation_age_s=0.2), [])
                current.Ready(None)
                current.SendPolicyInstructions(None)
                try:
                    before = time.monotonic()
                    with self.assertRaises(TimeoutError):
                        current.SendObservations(local_chunks(make_observation()))
                    self.assertLess(time.monotonic() - before, 1.0)
                    self.assertTrue(socket.closed)
                    self.assertFalse(successor.closed)
                    self.assertEqual(current.GetActions(None).data, b"")
                finally:
                    current.close()


    def test_failed_start_stays_unarmed_and_successful_probe_closes_connection(self):
        from inference_trials import wait_for_first_start

        socket = FakeWebSocket([msgpack.packb(advertised_metadata())])
        attempts = iter((None, socket))
        events = []

        def connect(*_):
            connection = next(attempts)
            if connection is None:
                raise TimeoutError("Injected startup handshake timeout.")
            return connection

        def record(*, event, **fields):
            events.append(event)
            self.assertFalse(fields["hardware_connected"])
            if event == "waiting_for_first_start":
                stop.continue_requested.set()
            elif event == "openpi_start_connection_ready":
                stop.stop_requested.set()

        stop = SimpleNamespace(_retry_lock=Lock(), stop_requested=Event(), continue_requested=Event(),
                               begin_key="Ctrl+B", finish_key="Ctrl+E", event=record)
        keys = SimpleNamespace(start=lambda: None, raise_if_failed=lambda: None)
        trials = SimpleNamespace(wait_for_first_start=wait_for_first_start, check_cloud_guard=None,
                                 rebuild_transport=None)
        with transport(connector=connect).install(trials):
            self.assertFalse(trials.wait_for_first_start(stop, keys))
            self.assertTrue(socket.closed)
        self.assertEqual(events, ["waiting_for_first_start", "openpi_start_connection_failed",
                                  "waiting_for_first_start", "openpi_start_connection_ready"])

    def test_native_sender_and_transport_rebuild_use_local_timed_actions(self):
        from backend.run.observation_sender import LatestObservationSender
        from inference_trials import wait_for_first_start
        from lerobot.async_inference.helpers import TimedObservation
        from lerobot.async_inference.robot_client import RobotClient

        events = []
        first_reply_requested = Event()
        release_first_reply = Event()
        latest_reply_ready = Event()
        rows = np.repeat(np.array([[0.0, 73.0, -67.0, 28.0, 11.0, -8.0, 19.0]],
                                  dtype=np.float32), ACTION_SHAPE[0], axis=0)
        reply = msgpack.packb({"actions": rows}, default=_pack_ndarray)

        class BlockingFirstReply(FakeWebSocket):
            def recv(self, *, timeout):
                if len(self.sent) == 1:
                    first_reply_requested.set()
                    if not release_first_reply.wait(timeout):
                        raise TimeoutError("Test did not release its first reply.")
                return super().recv(timeout=timeout)

        def record(event):
            events.append(event)
            if event.get("source_timestep") == 17 and event["event"] == "openpi_action_reply":
                latest_reply_ready.set()

        socket = BlockingFirstReply([msgpack.packb(advertised_metadata()), reply, reply])
        probe_socket = FakeWebSocket([msgpack.packb(advertised_metadata())])
        sockets = iter((probe_socket, socket))
        opened = []

        def connect(*_):
            connection = next(sockets)
            opened.append(connection)
            return connection

        link = transport(connector=connect)
        direction = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
        cfg = SimpleNamespace(server_address=link.address, task=PROMPT, fps=30, actions_per_chunk=50,
                              client_device="cpu", robot=SimpleNamespace(joint_directions=direction))
        fallback = FakeWebSocket([])
        client = SimpleNamespace(config=cfg, running=True, channel=None,
                                 _pipeline_observer=SimpleNamespace(on_event=record))
        import logging
        client.logger = logging.getLogger(__name__)
        client._send_observation_sync = lambda observation: RobotClient.send_observation(client, observation)
        client._mark_transport_failure = lambda error: events.append({"event": "native_error", "error": error})

        def old_rebuild(owned, episode_id):
            self.assertEqual(episode_id, "native-epoch")
            owned.channel = fallback
            owned._observation_sender = LatestObservationSender(
                owned._send_observation_sync, key_fn=lambda observation: observation.get_timestep(),
                force_fn=lambda observation: observation.must_go, on_failure=owned._mark_transport_failure,
            )

        def old_check(_config):
            self.fail("The original gRPC transport is not used by pi0.5.")

        trial_module = SimpleNamespace(rebuild_transport=old_rebuild, check_cloud_guard=old_check,
                                       wait_for_first_start=wait_for_first_start)
        stop = SimpleNamespace(_retry_lock=Lock(), stop_requested=Event(), continue_requested=Event(),
                               begin_key="Ctrl+B", finish_key="Ctrl+E", event=lambda **_: None)
        keys = SimpleNamespace(start=stop.continue_requested.set, raise_if_failed=lambda: None)
        with link.install(trial_module):
            self.assertTrue(trial_module.wait_for_first_start(stop, keys))
            self.assertEqual(opened, [probe_socket])
            self.assertTrue(probe_socket.closed)
            trial_module.rebuild_transport(client, "native-epoch")
            self.assertTrue(fallback.closed)
            self.assertIs(client.channel, client.stub)
            client.stub.Ready(None)
            self.assertEqual(opened, [probe_socket, socket])
            client.stub.SendPolicyInstructions(None)
            sender = client._observation_sender
            sender.start()
            try:
                source = make_observation()
                first = TimedObservation(timestamp=source.capture_time, timestep=15, observation=source.values)
                self.assertTrue(sender.submit(first).accepted)
                self.assertTrue(first_reply_requested.wait(1.0))
                stale = TimedObservation(timestamp=time.time(), timestep=16, observation=source.values,
                                         must_go=True)
                latest_image = np.full(RGB_SHAPE, 93, dtype=np.uint8)
                fresh = TimedObservation(timestamp=time.time(), timestep=17,
                                         observation={**source.values, "front": latest_image, JOINT_NAMES[0]: 3.0})
                self.assertTrue(sender.submit(stale).accepted)
                self.assertTrue(sender.submit(fresh).replaced_pending)
                self.assertEqual(len(socket.sent), 1)
                release_first_reply.set()
                self.assertTrue(latest_reply_ready.wait(1.0))
                request = msgpack.unpackb(socket.sent[1], raw=False)
                self.assertEqual(request["observation/image"][b"data"], latest_image.tobytes())
                self.assertEqual(np.frombuffer(request["observation/state"][b"data"], dtype=np.float32)[0], 3.0)
                decoded = pickle.loads(client.stub.GetActions(None).data)
                self.assertEqual([row.get_timestep() for row in decoded], list(range(17, 67)))
                self.assertEqual(decoded[0].get_timestamp(), fresh.get_timestamp())
                np.testing.assert_array_equal(decoded[-1].get_action().numpy(), rows[-1])
                self.assertEqual(events[-1]["episode_id"], "native-epoch")
            finally:
                release_first_reply.set()
                client.channel.close()
                self.assertTrue(sender.stop())
        self.assertIs(trial_module.rebuild_transport, old_rebuild)
        self.assertIs(trial_module.check_cloud_guard, old_check)


if __name__ == "__main__":
    unittest.main()

