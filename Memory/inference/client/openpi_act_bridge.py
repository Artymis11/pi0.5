"""Connect the operator-owned SenseCraft session to a verified OpenPI policy."""

from contextlib import contextmanager
from copy import copy
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
import pickle
from queue import Empty, Queue
import re
from threading import Condition, Event, Lock, Thread, Timer
import time
from urllib.parse import urlsplit

import msgpack
import numpy as np
from websockets.exceptions import ConnectionClosed, WebSocketException


import socket
_LOOPBACK = socket.inet_ntoa(socket.INADDR_LOOPBACK.to_bytes(4, "big"))
PROJECT = Path(os.environ.get("PI05_PROJECT", Path(__file__).resolve().parents[2]))
OPENPI_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw",
          "wrist_roll", "gripper")
JOINT_NAMES = tuple(f"{joint}.pos" for joint in JOINTS)
DIRECTIONS = np.array((1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 6.0))
CAMERA_FIELDS = (("front", "observation/image"), ("gripper", "observation/wrist_image"))
FPS = 30
ACTION_SHAPE = (50, 7)
RTC_NORMALIZED_SHAPE = (ACTION_SHAPE[0], 32)
RTC_GUIDANCE = 10.0
RTC_CHECKPOINTS = (5000, 30000)
TRAINED_RTC_CHECKPOINTS = (5000, 10000, 11000, 15000, 20000, 25000, 26000, 30000)
TRAINED_RTC_RUN = "pi05_b601rs_20261127_combined_trained_rtc"
TRAINED_RTC_MAX_DELAY = 24
# The native receiver can take several 30 Hz frames to admit a reply.
# Stop waiting as soon as admission completes, within the observation deadline.
TRAINED_RTC_ADMISSION_WAIT_S = 0.120
COMBINED_NORM_SHA256 = "75b0111ad763a615bd6d047eb8785c00d2839216691e6e86b6659b245457282d"
PAPERBOX_RTC_CHECKPOINTS = (550, 1000)
PAPERBOX_RTC_RUN = "pi05_b601rs_20261128_paperbox8_rtc_b32"
PAPERBOX_RTC_DATASET = "lerobot_20261128_paperbox8"
PAPERBOX_NORM_SHA256 = "5b3ad0a210755723904c8543f4b2ff4c7394fc4fa58a8f6c353ceab834692564"
PAPERBOX30_RTC_RUN = "pi05_b601rs_20261129_paperbox30_rtc_b32_phase"
PAPERBOX30_RTC_CHECKPOINTS = (50, 150, 500, 1200, 2300, 3506)
PAPERBOX30_NORM_SHA256 = "07f0048dd306b20a487e71387da6e619ce162b791f678786d8c8597e68b7e9e7"
PAPERBOX30_RTC_DATASET = "lerobot_20261129_paperbox30_phase_verified"
PAPERBOX_CHECKPOINTS = (*PAPERBOX_RTC_CHECKPOINTS, *PAPERBOX30_RTC_CHECKPOINTS)
PAPERBOX_PROMPT = "Pick up the blue tissue packet and place it in the marked area."
RTC_NETWORK_RECOVERY_GRACE_S = 8.0
RECONNECT_MAX_CAPTURE_AGE_S = 0.3
REDCUBE_RTC_CHECKPOINTS = (1172,)
REDCUBE_RTC_RUN = "pi05_b601rs_20261128_redcube8_rtc_b32"
REDCUBE_RTC_DATASET = "lerobot_20261128_redcube8"
REDCUBE_PROMPT = "Pick up the red cube and place it in the marked area."
CUBE_RTC_RUN = "pi05_b601rs_20261129_cube_combined38_rtc_b32"
CUBE_RTC_DATASET = "lerobot_20261129_cube_combined38_phase_verified"
CUBE_RTC_CHECKPOINTS = (3250, 4811)
CUBE_TRAINING_NORM_SHA256 = "3ee5ca0290c888ce884bb2971725288c8dad158a480eb050f59215c0bd21e101"
CUBE_NORM_SHA256 = "2cff5678ce764cdbaa1c3e499615d40c71d8f4caa42a5489fc472d3a532a5eff"
CUBE_PROMPTS = {
    "red": REDCUBE_PROMPT,
    "blue": "Pick up the blue cube and place it in the marked area.",
}
PLUSH_RTC_RUN = "pi05_b601rs_20261130_plush70_fullfsdp_b32"
PLUSH_RTC_DATASET = "lerobot_20261129_plush70_phase_verified"
PLUSH_RTC_STEP = 8088
PLUSH_NORM_SHA256 = "d7dba6e4f9e54331b99dde0a025d62d02010c7c955a875028f1fb001728d0bb8"
PLUSH_PROMPT = "Pick up the small white plush toy and place it in the marked area."
JOINT_RTC_RUN = "pi05_b601rs_20261130_plush85_tissue50_fullfsdp_b32"
JOINT_RTC_DATASET = "lerobot_20261130_plush85_tissue50_phase_verified"
JOINT_RTC_STEPS = (4500, 13663)
JOINT_NORM_SHA256 = "a91f27361486f8c0decdbb8cfd8b33e69698697661a39ebea609d8090620d2ff"
JOINT_TRAINING_NORM_SHA256 = "f830867ace86fa0ea9a6313b3958274d415c43d4386d86fb702b6c9f70b2eadb"
JOINT_PROMPTS = {"plush": PLUSH_PROMPT, "tissue": PAPERBOX_PROMPT}
BUTTONS_RUN = "mem_raw_640_frozen8810"
BUTTONS_DATASET = str(Path(os.environ.get("MEM_DATA", PROJECT / 'reports/buttons_mem_20261213/build/lerobot_buttons_20261213_phase_verified')).resolve())
BUTTONS_STEPS = (640,)
BUTTONS_NORM_SHA256 = "6e452d39a42ee2c4dd8690ea6eca4b89e9e6b9e55cbfe0e9c42a06866aac3c33"
BUTTONS_TRAINING_NORM_SHA256 = "e5bc5edde24ab1adab5403216e878be1b225720023bdee3c93a413933b79e1eb"
from task import GOAL
BUTTONS_PROMPTS = {"mem": GOAL}
RGB_SHAPE = (224, 224, 3)
MAX_PACKET = 64 * 1024
MAX_LOCAL_OBSERVATION = 512 * 1024
PHYSICAL_SANITY_LIMIT_DEG = 360.0
LEGACY_CHECKPOINTS = (5000, 20000, 29000)
LOGGER = logging.getLogger(__name__)


def _read_json(value):
    return json.loads(Path(value).read_text(encoding="utf-8-sig")) if not isinstance(value, dict) else value


def verify_coordinate_contract(dataset_info, norm_stats, joint_directions, *, gripper_free_space_mae_deg=None):
    """Corroborate the recording convention against the native follower configuration."""
    info = _read_json(dataset_info)
    if info["robot_type"] != "seeed_b601_rs_follower" or info["fps"] != FPS:
        raise ValueError("Dataset robot type or action timebase differs from the reviewed setup.")
    for field in ("observation.state", "action"):
        feature = info["features"][field]
        if (tuple(feature["names"]) != JOINT_NAMES or feature["shape"] != [7]
                or feature["dtype"] != "float32"):
            raise ValueError(f"Dataset field {field} differs from the seven-axis coordinate contract.")
    expected = dict(zip(JOINTS, DIRECTIONS.tolist(), strict=True))
    if joint_directions != expected:
        raise ValueError("SenseCraft actuator direction/scaling differs from the recording contract.")
    stats = _read_json(norm_stats)["norm_stats"]
    state = np.asarray(stats["state"]["mean"], dtype=np.float64)
    targets = np.asarray(stats["actions"]["mean"], dtype=np.float64)
    if state.shape != (7,) or targets.shape != (7,) or not np.isfinite([state, targets]).all():
        raise ValueError("Invalid B601-RS training normalization statistics.")
    native = targets * DIRECTIONS
    error = np.abs(state - native)
    transformed = (2, 3, 4, 6)
    gripper_error = error[6]
    if gripper_free_space_mae_deg is not None:
        # A loaded gripper can rest above the requested angle even with the correct scale.
        gripper_error = float(gripper_free_space_mae_deg)
        if not np.isfinite(gripper_error) or gripper_error < 0:
            raise ValueError("Invalid measured free-space gripper tracking error.")
    if (max(np.max(error[:6]), gripper_error) > 2.0
            or any(error[i] >= abs(state[i] - targets[i]) for i in transformed)):
        raise ValueError("Training means do not corroborate native feedback, J3–J5 signs and the J7 scale.")
    return {"state_coordinates": "b601rs_native_motor_deg",
            "action_coordinates": "b601rs_recorded_targets_deg",
            "native_target_multipliers": expected,
            "training_mean_mapping_error_deg": dict(zip(JOINTS, error.tolist(), strict=True)),
        **({"reviewed_gripper_free_space_mae_deg": gripper_error} if gripper_free_space_mae_deg is not None else {}),
    }


def _validate_redcube_profile(checkpoint_step, *, trained_rtc, paperbox, redcube, redcube_norm_sha256):
    if redcube and (paperbox or not trained_rtc or checkpoint_step not in REDCUBE_RTC_CHECKPOINTS
                   or not isinstance(redcube_norm_sha256, str)
                   or not re.fullmatch(r"[a-f0-9]{64}", redcube_norm_sha256)):
        raise ValueError("The red cube profile requires its trained RTC snapshot and pinned normalization SHA-256.")
    if not redcube and redcube_norm_sha256 is not None:
        raise ValueError("A red cube normalization SHA-256 requires the red cube profile.")


def verify_checkpoint_coordinate_contract(checkpoint_step, joint_directions, *, trained_rtc=False, paperbox=False,
                                          redcube=False, redcube_norm_sha256=None, cube=False, plush=False,
                                          plush_tissue=False, buttons=False):
    if buttons and (not trained_rtc or any((paperbox, redcube, cube, plush, plush_tissue))
                         or checkpoint_step not in BUTTONS_STEPS):
        raise ValueError("The four-button coordinate contract requires its reviewed trained RTC checkpoint.")
    if plush_tissue and (not trained_rtc or paperbox or redcube or cube or plush or checkpoint_step not in JOINT_RTC_STEPS):
        raise ValueError("The joint coordinate contract requires its reviewed trained RTC checkpoint.")
    if plush and (not trained_rtc or paperbox or redcube or cube or checkpoint_step != PLUSH_RTC_STEP):
        raise ValueError("The plush coordinate contract requires the reviewed 8088-step trained RTC checkpoint.")
    if cube and (not trained_rtc or paperbox or redcube or checkpoint_step not in CUBE_RTC_CHECKPOINTS):
        raise ValueError("The combined-cube coordinate contract requires its trained RTC checkpoint.")
    _validate_redcube_profile(checkpoint_step, trained_rtc=trained_rtc, paperbox=paperbox, redcube=redcube,
                              redcube_norm_sha256=redcube_norm_sha256)
    if paperbox and (not trained_rtc or checkpoint_step not in PAPERBOX_CHECKPOINTS):
        raise ValueError("The paperbox coordinate contract requires an approved trained RTC snapshot.")
    if (trained_rtc and not any((paperbox, redcube, cube, plush, plush_tissue, buttons))
            and checkpoint_step not in TRAINED_RTC_CHECKPOINTS):
        raise ValueError(f"No trained RTC coordinate contract for checkpoint {checkpoint_step}.")
    if buttons:
        dataset_dir, norm_dir = BUTTONS_DATASET, None
        expected_norm_sha256 = BUTTONS_NORM_SHA256
    elif plush_tissue:
        dataset_dir, norm_dir = JOINT_RTC_DATASET, None
        expected_norm_sha256 = JOINT_NORM_SHA256
    elif plush:
        dataset_dir, norm_dir = PLUSH_RTC_DATASET, None
        expected_norm_sha256 = PLUSH_NORM_SHA256
    elif cube:
        dataset_dir, norm_dir = CUBE_RTC_DATASET, None
        expected_norm_sha256 = CUBE_NORM_SHA256
    elif redcube:
        dataset_dir, norm_dir = REDCUBE_RTC_DATASET, "openpi_norm_20261128_redcube8"
        expected_norm_sha256 = redcube_norm_sha256
    elif paperbox and checkpoint_step in PAPERBOX30_RTC_CHECKPOINTS:
        dataset_dir, norm_dir = PAPERBOX30_RTC_DATASET, "openpi_norm_20261129_paperbox30_phase_verified"
        expected_norm_sha256 = PAPERBOX30_NORM_SHA256
    elif paperbox:
        dataset_dir, norm_dir = PAPERBOX_RTC_DATASET, "openpi_norm_20261128_paperbox8"
        expected_norm_sha256 = PAPERBOX_NORM_SHA256
    elif checkpoint_step in LEGACY_CHECKPOINTS and not trained_rtc:
        dataset_dir, norm_dir = "lerobot", "openpi_norm"
        expected_norm_sha256 = "a52530d3a8e2016f059eaeadc3246f2b49e80870278828581d04e51465d2b382"
    elif checkpoint_step == 30000 or trained_rtc:
        dataset_dir, norm_dir = "lerobot_20261126_combined", "openpi_norm_20261126_combined"
        expected_norm_sha256 = COMBINED_NORM_SHA256
    else:
        raise ValueError(f"No coordinate contract for OpenPI checkpoint {checkpoint_step}.")

    data_dir = PROJECT / "data"
    info = data_dir / dataset_dir / "local/pi05_b601rs_train/meta/info.json"
    if buttons:
        norm = PROJECT / "reports/buttons_mem_20261213/build/checkpoint_8810_norm_stats.json"
    elif plush_tissue:
        norm = PROJECT / "reports/plush85_tissue50_20261130/checkpoint_4500_norm_stats.json"
    elif plush:
        norm = PROJECT / "reports/plush70_20261129/verified_train_norm.json"
    elif cube:
        norm = PROJECT / "reports" / CUBE_RTC_RUN / "checkpoint_4811_norm_stats.json"
    else:
        norm = data_dir / norm_dir / "pi05_b601rs_full/local/pi05_b601rs_train/norm_stats.json"
    payload = norm.read_bytes()
    norm_sha256 = sha256(payload).hexdigest()
    if norm_sha256 != expected_norm_sha256:
        raise ValueError(f"Normalization statistics for OpenPI checkpoint {checkpoint_step} have an unexpected SHA-256.")
    stats = json.loads(payload)
    evidence = verify_coordinate_contract(info, stats, joint_directions)
    if buttons:
        training = (norm.parent / "norm_stats.json").read_bytes()
        if sha256(training).hexdigest() != BUTTONS_TRAINING_NORM_SHA256 or json.loads(training) != stats:
            raise ValueError("The four-button checkpoint statistics differ from the reviewed training normalization.")
        evidence["training_norm_sha256"] = BUTTONS_TRAINING_NORM_SHA256
    if plush_tissue:
        training = (norm.parent / "norm_stats.json").read_bytes()
        if sha256(training).hexdigest() != JOINT_TRAINING_NORM_SHA256 or json.loads(training) != stats:
            raise ValueError("The joint checkpoint statistics differ from the reviewed training normalization.")
        evidence["training_norm_sha256"] = JOINT_TRAINING_NORM_SHA256
    if cube:
        training = (norm.parent / "norm_stats.json").read_bytes()
        if sha256(training).hexdigest() != CUBE_TRAINING_NORM_SHA256 or json.loads(training) != stats:
            raise ValueError("The cube checkpoint statistics differ from the reviewed training normalization.")
        evidence["training_norm_sha256"] = CUBE_TRAINING_NORM_SHA256
    return {**evidence, "checkpoint_step": checkpoint_step, "norm_stats_sha256": norm_sha256}


def _pack_ndarray(value):
    if not isinstance(value, np.ndarray) or value.dtype not in (np.uint8, np.float32):
        raise TypeError("OpenPI observations support only uint8 images and float32 state.")
    return {b"__ndarray__": True, b"data": value.tobytes(), b"dtype": value.dtype.str,
            b"shape": value.shape}


def _unpack_action_array(value, *, rtc=False):
    if b"__npgeneric__" in value:
        raise ValueError("Unexpected NumPy scalar in OpenPI reply.")
    if b"__ndarray__" not in value:
        return value
    shape = value.get(b"shape")
    dtype = value.get(b"dtype")
    if shape == list(ACTION_SHAPE) and dtype in ("<f4", ">f4"):
        expected = ACTION_SHAPE
    elif rtc and shape == list(RTC_NORMALIZED_SHAPE) and dtype == "<f4":
        expected = RTC_NORMALIZED_SHAPE
    else:
        raise ValueError("OpenPI action reply must be a 50×7 float32 array.")
    raw = value.get(b"data")
    if value[b"__ndarray__"] is not True or not isinstance(raw, bytes) or len(raw) != math.prod(expected) * 4:
        raise ValueError("OpenPI action array has an invalid byte count.")
    return np.frombuffer(raw, dtype=dtype).reshape(expected).astype(np.float32, copy=True)


def _unpack_packet(packet, *, actions=False, rtc=False):
    if not isinstance(packet, bytes) or not 1 <= len(packet) <= MAX_PACKET:
        raise ValueError("OpenPI returned an invalid binary MsgPack packet.")
    hook = (lambda value: _unpack_action_array(value, rtc=rtc)) if actions else None
    message = msgpack.unpackb(
        packet, raw=False, object_hook=hook,
        max_str_len=8192, max_bin_len=MAX_PACKET, max_array_len=128, max_map_len=128,
        max_ext_len=0,
    )
    if not isinstance(message, dict):
        raise ValueError("OpenPI reply is not a MsgPack object.")
    return message


def _policy_observation(observation, prompt):
    values = observation.get_observation()
    if values.get("task") != prompt:
        raise ValueError("Live task does not match the locked B601-RS training prompt.")
    state = np.array([values[key] for key in JOINT_NAMES], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all() or np.max(np.abs(state)) > PHYSICAL_SANITY_LIMIT_DEG:
        raise ValueError("OpenPI requires seven finite native feedback values in degrees.")
    result = {"observation/state": state, "prompt": prompt}
    for source, target in CAMERA_FIELDS:
        image = values[source]
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != RGB_SHAPE:
            raise ValueError(f"{source} must be locally preprocessed RGB uint8 at 224×224.")
        result[target] = np.ascontiguousarray(image)
    return result


def _validate_actions(response):
    actions = response.get("actions")
    if (not isinstance(actions, np.ndarray) or actions.shape != ACTION_SHAPE
            or actions.dtype != np.float32 or not np.isfinite(actions).all()):
        raise ValueError("OpenPI did not return 50×7 finite float32 targets.")
    # Check the physical scale without changing model values. The native writer
    # owns the actual single mapping, per-axis clipping and independent J7 guard.
    if np.max(np.abs(actions.astype(np.float64) * DIRECTIONS)) > PHYSICAL_SANITY_LIMIT_DEG:
        raise ValueError("An OpenPI target exceeds one revolution in native motor coordinates.")
    return actions


def _rtc_request(timeline, step, captured, *, trained_rtc=False):
    query = timeline.prefix_for_observation(step, captured)
    if query is None:
        return None
    prefix, committed = query
    if (not isinstance(prefix, np.ndarray) or prefix.dtype != np.float32 or prefix.ndim != 2
            or not 1 <= len(prefix) <= RTC_NORMALIZED_SHAPE[0]
            or prefix.shape[1] != RTC_NORMALIZED_SHAPE[1] or not np.isfinite(prefix).all()
            or type(committed) is not int or not 0 <= committed <= RTC_NORMALIZED_SHAPE[0]):
        raise ValueError("The local RTC queue supplied an invalid normalized prefix or committed count.")
    if trained_rtc:
        if not 1 <= committed <= min(len(prefix), TRAINED_RTC_MAX_DELAY):
            return None
        prefix = prefix[:committed]
    return {"prefix": np.ascontiguousarray(prefix), "committed_steps": committed}


def _rtc_reply(response, request, *, trained_rtc=False):
    normalized = response.get("rtc_normalized")
    if (not isinstance(normalized, np.ndarray) or normalized.shape != RTC_NORMALIZED_SHAPE
            or normalized.dtype != np.float32 or not np.isfinite(normalized).all()):
        raise ValueError("The RTC reply lacks a finite 50×32 normalized float32 action sidecar.")
    timing = response.get("server_timing")
    guided = timing.get("rtc_guided") if isinstance(timing, dict) else None
    if trained_rtc:
        delay = request["committed_steps"] if request is not None else 0
        conditioned = timing.get("rtc_conditioned") if isinstance(timing, dict) else None
        conditioned_steps = timing.get("rtc_conditioned_steps") if isinstance(timing, dict) else None
        if (type(guided) is not int or guided != 0
                or type(conditioned) is not int or conditioned != int(delay > 0)
                or type(conditioned_steps) is not int or conditioned_steps != delay):
            raise ValueError("The trained RTC conditioning reported by the server differs from the requested prefix.")
        if delay and not np.array_equal(normalized[:delay], request["prefix"][:delay]):
            raise ValueError("The trained RTC response changed the committed action prefix.")
        return normalized, bool(conditioned)
    expected = request is not None and request["committed_steps"] < len(request["prefix"])
    if type(guided) is not int or guided != int(expected):
        raise ValueError("The RTC guidance reported by the server differs from the requested overlap.")
    return normalized, bool(guided)


def _connect(url, timeout_s):
    from websockets.sync.client import connect

    return connect(url, compression=None, proxy=None, open_timeout=timeout_s, close_timeout=0.15,
                   max_size=MAX_PACKET, ping_interval=None)


def _abort_connection(connection):
    # websockets 16 shuts down the TCP socket before acquiring its protocol lock.
    # This interrupts an in-progress send that is holding that lock.
    shutdown = getattr(connection, "close_socket", None)
    if callable(shutdown):
        shutdown()
    else:
        connection.close()


class _ObservationDeadlineExceeded(TimeoutError):
    """A dropped request for the native observation sender to retry."""


class _ReconnectObservationQueue(Queue):
    """Keep the native latest-value slot replaceable until a reconnect has an outcome."""

    def __init__(self, episode):
        super().__init__(maxsize=1)
        self.episode = episode

    def get(self, block=True, timeout=None):
        if not block:
            # Native submit, stop and discard-after-success must still see the slot.
            return super().get(block=False)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self.not_empty:
                while not self._qsize() or not self.episode._observation_can_dispatch():
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise Empty
                    self.not_empty.wait(remaining)
                observation = self._get()
                self.not_full.notify()
            if not self.episode._skip_reconnect_capture(observation.get_timestep(), observation.get_timestamp()):
                return observation

    def wake(self):
        with self.not_empty:
            self.not_empty.notify_all()


def _loopback_address(url, *, allow_zero=True):
    parsed = urlsplit(url)
    if (parsed.scheme != "ws" or parsed.hostname != _LOOPBACK or parsed.port is None
            or (not allow_zero and parsed.port == 0)
            or parsed.netloc != f"{_LOOPBACK}:{parsed.port}" or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        raise ValueError("OpenPI must use a dedicated SSH-forwarded loopback WebSocket port.")
    return parsed.netloc


class OpenPITransport:
    """External identity check and process-local transport hooks for ACT trials."""

    def __init__(self, url, *, checkpoint_step, checkpoint_sha256, prompt, on_event=None,
                 max_observation_age_s=1.25, connect_timeout_s=1.0, connector=_connect,
                 rtc_guidance: float | None = None, deployment_transport: str | None = None,
                 rtc_implementation: str | None = None, paperbox: bool = False,
                 redcube: bool = False, redcube_norm_sha256: str | None = None,
                 warm_standby: bool = False, standby_url: str | None = None, cube: bool = False, plush: bool = False,
                 plush_tissue: bool = False, buttons: bool = False, allow_prompt_switch: bool = False):
        self.address = _loopback_address(url)
        self.urls = (url,)
        if standby_url is not None:
            if _loopback_address(standby_url, allow_zero=False) == self.address:
                raise ValueError("An independent SSH standby requires a distinct loopback port.")
            self.urls = (url, standby_url)
            warm_standby = True
        if type(checkpoint_step) is not int or checkpoint_step < 1 or not re.fullmatch(
                r"[a-f0-9]{64}", checkpoint_sha256):
            raise ValueError("Supply the independently verified OpenPI step and checkpoint manifest SHA-256.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("The exact training task prompt is required for live inference.")
        if not 0.1 <= max_observation_age_s < ACTION_SHAPE[0] / FPS:
            raise ValueError("The maximum observation age must leave a usable part of the returned horizon.")
        if not math.isfinite(connect_timeout_s) or connect_timeout_s <= 0:
            raise ValueError("WebSocket connection setup needs a finite positive timeout.")
        if rtc_guidance is not None and (
            type(rtc_guidance) is not float or rtc_guidance != RTC_GUIDANCE or checkpoint_step not in RTC_CHECKPOINTS
        ):
            raise ValueError("The reviewed RTC profile is guidance 10.0 on the 5,000- or 30,000-step checkpoint.")
        if rtc_implementation not in (None, "trained"):
            raise ValueError("Unknown OpenPI RTC implementation.")
        _validate_redcube_profile(checkpoint_step, trained_rtc=rtc_implementation == "trained", paperbox=paperbox,
                                  redcube=redcube, redcube_norm_sha256=redcube_norm_sha256)
        if redcube and prompt != REDCUBE_PROMPT:
            raise ValueError("The red cube snapshot requires its exact training prompt.")
        if paperbox and (rtc_implementation != "trained" or prompt != PAPERBOX_PROMPT):
            raise ValueError("The paperbox snapshot requires trained RTC and its exact training prompt.")
        if cube and (redcube or paperbox or rtc_implementation != "trained" or prompt not in CUBE_PROMPTS.values()):
            raise ValueError("The combined-cube snapshot requires trained RTC and a recorded color prompt.")
        if plush and (redcube or paperbox or cube or rtc_implementation != "trained" or prompt != PLUSH_PROMPT):
            raise ValueError("The plush snapshot requires trained RTC and its exact training prompt.")
        if buttons and (any((redcube, paperbox, cube, plush, plush_tissue))
                             or rtc_implementation != "trained" or prompt not in BUTTONS_PROMPTS.values()):
            raise ValueError("The four-button snapshot requires trained RTC and a recorded task prompt.")
        if plush_tissue and (redcube or paperbox or cube or plush or rtc_implementation != "trained"
                            or prompt not in JOINT_PROMPTS.values()):
            raise ValueError("The joint snapshot requires trained RTC and a recorded task prompt.")
        if allow_prompt_switch and not (plush_tissue or buttons):
            raise ValueError("Prompt switching requires the joint trained RTC snapshot.")
        if buttons:
            trained_rtc_steps = BUTTONS_STEPS
        elif plush_tissue:
            trained_rtc_steps = JOINT_RTC_STEPS
        elif plush:
            trained_rtc_steps = (PLUSH_RTC_STEP,)
        elif cube:
            trained_rtc_steps = CUBE_RTC_CHECKPOINTS
        elif redcube:
            trained_rtc_steps = REDCUBE_RTC_CHECKPOINTS
        elif paperbox:
            trained_rtc_steps = PAPERBOX_CHECKPOINTS
        else:
            trained_rtc_steps = TRAINED_RTC_CHECKPOINTS
        if rtc_implementation == "trained" and (rtc_guidance is not None
                                                  or checkpoint_step not in trained_rtc_steps):
            raise ValueError("Trained RTC requires an independently pinned snapshot from the trained RTC run.")
        self.url = url
        self.checkpoint_step = checkpoint_step
        self.prompt = prompt
        self.max_observation_age_s = max_observation_age_s
        self.connect_timeout_s = connect_timeout_s
        self.connector = connector
        self.on_event = on_event
        self.rtc_guidance = rtc_guidance
        self.rtc_implementation = rtc_implementation or ("guided" if rtc_guidance is not None else None)
        self.trained_rtc = rtc_implementation == "trained"
        self.paperbox = paperbox
        self.redcube = redcube
        self.cube = cube
        self.plush = plush
        self.plush_tissue = plush_tissue
        self.buttons = buttons
        self.allow_prompt_switch = allow_prompt_switch
        if warm_standby and not redcube:
            raise ValueError("Warm standby is available for the red cube SSH trial.")
        self.warm_standby = warm_standby
        self.redcube_norm_sha256 = redcube_norm_sha256
        self.refresh_capture_after_reconnect = self.rtc_implementation is not None
        if deployment_transport not in (None, "ssh-png"):
            raise ValueError("Unknown managed OpenPI deployment transport.")
        self.expected_metadata = {
            "schema": "pi05-b601rs-live-v1", "checkpoint_step": checkpoint_step,
            "checkpoint_sha256": checkpoint_sha256, "source_hz": FPS, "action_horizon": ACTION_SHAPE[0],
            "action_dim": ACTION_SHAPE[1], "state_dim": len(JOINTS),
            "state_coordinates": "b601rs_native_motor_deg",
            "action_coordinates": "b601rs_recorded_targets_deg",
            "openpi_revision": OPENPI_REVISION, "stateless": False, "smoke_noise_seed": None,
        }
        if self.rtc_guidance is not None:
            self.expected_metadata["rtc_guidance"] = self.rtc_guidance
        if self.trained_rtc:
            if buttons:
                run, norm = BUTTONS_RUN, BUTTONS_NORM_SHA256
            elif plush_tissue:
                run, norm = JOINT_RTC_RUN, JOINT_NORM_SHA256
            elif plush:
                run, norm = PLUSH_RTC_RUN, PLUSH_NORM_SHA256
            elif cube:
                run, norm = CUBE_RTC_RUN, CUBE_NORM_SHA256
            elif redcube:
                run, norm = REDCUBE_RTC_RUN, redcube_norm_sha256
            elif paperbox and checkpoint_step in PAPERBOX30_RTC_CHECKPOINTS:
                run, norm = PAPERBOX30_RTC_RUN, PAPERBOX30_NORM_SHA256
            elif paperbox:
                run, norm = PAPERBOX_RTC_RUN, PAPERBOX_NORM_SHA256
            else:
                run, norm = TRAINED_RTC_RUN, COMBINED_NORM_SHA256
            self.expected_metadata.update(rtc_implementation="trained", rtc_max_delay=TRAINED_RTC_MAX_DELAY,
                                          checkpoint_run=run, norm_stats_sha256=norm)
        if deployment_transport == "ssh-png":
            codec = os.environ.get("OPENPI_REDCUBE_WIRE_CODEC", "png3-lossless") if redcube else "png3-lossless"
            if codec not in {"png3-lossless", "jpegls-green-lossless"}:
                raise ValueError("Unknown red cube SSH image codec.")
            self.expected_metadata.update(
                deployment_transport="ssh-png", image_codec=codec,
                payload_integrity="sha256-original-msgpack",
            )

    def _open(self, *, budget_s=None, lane=0):
        handshake_s = self.connect_timeout_s + 0.5 if budget_s is None else budget_s
        deadline = time.monotonic() + handshake_s
        connection = self.connector(self.urls[lane], min(self.connect_timeout_s, handshake_s))
        try:
            metadata = _unpack_packet(connection.recv(timeout=max(0.0, deadline - time.monotonic())))
            for key, expected in self.expected_metadata.items():
                if key not in metadata or type(metadata[key]) is not type(expected) or metadata[key] != expected:
                    raise ValueError(f"OpenPI endpoint differs from the expected live contract at {key}.")
            if self.rtc_guidance is None and "rtc_guidance" in metadata:
                raise ValueError("This transport needs an endpoint without RTC guidance.")
            if not self.trained_rtc and metadata.get("rtc_implementation") not in (None, self.rtc_implementation):
                raise ValueError("OpenPI endpoint differs from the expected live contract at rtc_implementation.")
            warmup = metadata.get("rgb224_warmup_ms")
            device_kind = metadata.get("device_kind")
            if (type(warmup) not in (int, float) or not math.isfinite(warmup) or warmup <= 0
                    or not isinstance(device_kind, str) or not device_kind.startswith("NVIDIA ")):
                raise ValueError("OpenPI must report a completed RGB224 warmup on an NVIDIA CUDA GPU.")
        except BaseException:
            connection.close()
            raise
        return connection, metadata

    def _emit(self, event, observer=None):
        for callback in (self.on_event, observer):
            if callback is not None:
                try:
                    callback(event)
                except Exception:
                    LOGGER.exception("OpenPI telemetry callback failed.")

    def probe(self):
        """Verify a real loopback session without constructing or connecting a robot."""
        connection, metadata = self._open()
        try:
            self._emit({"event": "openpi_cloud_verified", "metadata": metadata,
                        "monotonic_s": time.monotonic()})
            return metadata
        finally:
            connection.close()

    def _check_config(self, config):
        if (config.server_address != self.address or config.task != self.prompt or config.fps != FPS
                or config.actions_per_chunk != ACTION_SHAPE[0] or config.client_device != "cpu"):
            raise ValueError("SenseCraft trial does not match the locked OpenPI transport settings.")
        return verify_checkpoint_coordinate_contract(
            self.checkpoint_step, config.robot.joint_directions, trained_rtc=self.trained_rtc, paperbox=self.paperbox,
            redcube=self.redcube, redcube_norm_sha256=self.redcube_norm_sha256, cube=self.cube, plush=self.plush,
            plush_tissue=self.plush_tissue, buttons=self.buttons,
        )

    @contextmanager
    def install(self, trial_module, *, rtc_timeline_factory=None):
        """Bound the OpenPI transport hooks to the standalone launch process."""
        if (self.rtc_implementation is not None) != callable(rtc_timeline_factory):
            raise ValueError("RTC transport and a trial-specific RTC timeline factory must be supplied together.")
        old_check = trial_module.check_cloud_guard
        old_rebuild = trial_module.rebuild_transport
        old_wait = getattr(trial_module, "wait_for_first_start", None)

        def check(config):
            coordinate_evidence = self._check_config(config)
            self._emit({"event": "openpi_coordinate_contract", **coordinate_evidence})
            self.probe()

        def wait(stop, keys):
            def prepare():
                try:
                    # Layout checks can postpone the first trial across a cloud restart.
                    connection, _ = self._open()
                    _abort_connection(connection)
                except (OSError, WebSocketException) as error:
                    stop.event(event="openpi_start_connection_failed", reason=str(error), hardware_connected=False)
                    return False
                stop.event(event="openpi_start_connection_ready", hardware_connected=False)
                return True

            return old_wait(stop, keys, prepare=prepare)

        def rebuild(client, episode_id):
            transport = self
            if self.allow_prompt_switch:
                if client.config.task not in (BUTTONS_PROMPTS if self.buttons else JOINT_PROMPTS).values():
                    raise ValueError("The selected task must use an exact joint training prompt.")
                transport = copy(self)
                transport.prompt = client.config.task
            transport._check_config(client.config)
            old_rebuild(client, episode_id)
            client.channel.close()
            sender_class = type(client._observation_sender)
            # A blocked OpenPI upload includes inference and the action reply.
            # A low-water capture must not pin its pixels while that call runs.
            # OpenPI evaluates every request, regardless of the native must_go flag.
            def observation_key(observation):
                step = observation.get_timestep()
                if self.refresh_capture_after_reconnect:
                    # A held arm can produce fresh captures at the same source step.
                    return step, observation.get_timestamp()
                return step

            client._observation_sender = sender_class(
                client._send_observation_sync,
                key_fn=observation_key,
                force_fn=None,
                on_failure=client._mark_transport_failure,
                thread_name="openpi-trial-observation-sender",
            )
            from lerobot.async_inference.helpers import TimedAction
            from lerobot.transport import services_pb2
            import torch

            def timed_action(row, timestamp, timestep):
                return TimedAction(timestamp=timestamp, timestep=timestep, action=torch.from_numpy(row))

            def emit(event):
                observer = getattr(client, "_pipeline_observer", None)
                self._emit({"episode_id": episode_id, **event}, getattr(observer, "on_event", None))

            timeline = rtc_timeline_factory(client, episode_id) if self.rtc_implementation is not None else None
            episode = OpenPIEpisode(transport, episode_id, services_pb2, timed_action, emit,
                                    rtc_timeline=timeline)
            episode.bind_observation_sender(client._observation_sender)
            client.channel = episode
            client.stub = episode

        trial_module.check_cloud_guard = check
        trial_module.rebuild_transport = rebuild
        if old_wait is not None:
            trial_module.wait_for_first_start = wait
        try:
            yield
        finally:
            if old_wait is not None:
                trial_module.wait_for_first_start = old_wait
            trial_module.rebuild_transport = old_rebuild
            trial_module.check_cloud_guard = old_check


class OpenPIEpisode:
    """One session and one request in flight. No pickle enters from the network."""

    def __init__(self, transport, episode_id, proto, timed_action, emit, *, rtc_timeline=None):
        if (transport.rtc_implementation is None) != (rtc_timeline is None):
            raise ValueError("The episode must pair the negotiated RTC mode with its own timeline.")
        self.transport = transport
        self.episode_id = episode_id
        self.proto = proto
        self.timed_action = timed_action
        self.emit = emit
        self._rtc_timeline = rtc_timeline
        self._condition = Condition()
        self._socket = None
        self._closed = False
        self._ready = False
        self._failure = None
        self._reply = None
        self._last_observation = (-1, float("-inf"))
        self._last_registered_reply = None
        self._observation_queue = None
        self._reconnect_running = False
        self._reconnect_error = None
        self._fresh_after_reconnect = False
        self._lane = 0
        self._standby_socket = None
        self._standby_opening = False
        self._standby_retry_at = 0.0
        self._standby_generation = 0
        self._standby_error = None
        self._network_recovery = None

    def _prime_standby(self):
        if not self.transport.warm_standby:
            return
        with self._condition:
            if (self._closed or self._failure is not None or self._socket is None
                    or self._reconnect_running or self._standby_socket is not None
                    or self._standby_opening or time.monotonic() < self._standby_retry_at):
                return
            self._standby_opening = True
            self._standby_generation += 1
            generation = self._standby_generation
            lane = (self._lane + 1) % len(self.transport.urls)
        Thread(target=self._prepare_standby, args=(lane, generation),
               name="openpi-verified-standby", daemon=True).start()

    def _prepare_standby(self, lane, generation):
        # Only the verified server hello is read. No observation, policy request,
        # or action is produced until the socket becomes the active connection.
        connection = None
        error = None
        try:
            connection, _ = self.transport._open(budget_s=self.transport.max_observation_age_s, lane=lane)
        except Exception as problem:
            error = problem
            self.emit({"event": "openpi_standby_unavailable", "ssh_lane": lane, "reason": str(error)})
        with self._condition:
            if generation != self._standby_generation or self._closed or self._failure is not None:
                discard = connection
            else:
                self._standby_opening = False
                self._standby_socket = connection
                self._standby_error = error
                self._standby_retry_at = time.monotonic() + 5.0 if connection is None else 0.0
                discard = None
            self._condition.notify_all()
        if discard is not None:
            _abort_connection(discard)

    def bind_observation_sender(self, sender):
        if self.transport.refresh_capture_after_reconnect:
            # The native sender counts every returned RPC as success. Keep waiting
            # frames in its replaceable slot so they cannot reset the failure count.
            self._observation_queue = _ReconnectObservationQueue(self)
            sender._queue = self._observation_queue
        if self._rtc_timeline is not None:
            native_handle_failure = sender._handle_failure

            def handle_failure(error):
                if isinstance(error, _ObservationDeadlineExceeded):
                    self._start_network_recovery(error)
                else:
                    native_handle_failure(error)

            sender._handle_failure = handle_failure
            self._rtc_timeline.action_admission_lock = self._condition
            self._rtc_timeline.on_action_admitted = self._finish_network_recovery
            self._rtc_timeline.action_admission_allowed = self._network_admission_allowed

    def _network_admission_allowed(self, captured, admission_started):
        # The queue holds the bridge condition across this check and the merge,
        # so the recovery timer cannot expire between admission and its ACK.
        recovery = self._network_recovery
        return (not self._closed and self._failure is None
                and (recovery is None or (captured > recovery[0] and admission_started < recovery[1])))

    def _start_network_recovery(self, error):
        with self._condition:
            if self._closed or self._failure is not None or self._network_recovery is not None:
                return
            started = time.monotonic()
            deadline = started + RTC_NETWORK_RECOVERY_GRACE_S
            timer = Timer(RTC_NETWORK_RECOVERY_GRACE_S, self._expire_network_recovery, args=(deadline,))
            timer.daemon = True
            self._network_recovery = (time.time(), deadline, timer)
        timer.start()
        self.emit({"event": "openpi_network_recovery_started", "reason": str(error),
                   "grace_s": RTC_NETWORK_RECOVERY_GRACE_S, "monotonic_s": started})

    def _expire_network_recovery(self, deadline):
        with self._condition:
            recovery = self._network_recovery
            if self._closed or self._failure is not None or recovery is None or recovery[1] != deadline:
                return
            self._latch_network_recovery_failure()
        self._report_network_recovery_expiry()

    def _latch_network_recovery_failure(self):
        # The episode condition must be held by the caller.
        self._network_recovery[2].cancel()
        self._failure = TimeoutError("OpenPI recovery expired without a new action entering the queue.")
        self._network_recovery = None
        self._reply = None
        self._condition.notify_all()

    def _report_network_recovery_expiry(self):
        self._wake_observation_sender()
        self.emit({"event": "openpi_network_recovery_expired", "monotonic_s": time.monotonic()})

    def _finish_network_recovery(self, captured, admission_started):
        with self._condition:
            recovery = self._network_recovery
            if self._closed or self._failure is not None or recovery is None:
                return
            started_wall, deadline, timer = recovery
            if captured <= started_wall or admission_started >= deadline:
                return
            self._network_recovery = None
        timer.cancel()
        self.emit({"event": "openpi_network_recovery_completed", "source_timestamp": captured,
                   "monotonic_s": time.monotonic()})

    def _observation_can_dispatch(self):
        with self._condition:
            return (self._closed or self._failure is not None or self._socket is not None
                    or self._reconnect_error is not None)

    def _skip_reconnect_capture(self, step, captured):
        with self._condition:
            need_fresh = self._fresh_after_reconnect and self._socket is not None
        if not need_fresh:
            return False
        age = time.time() - captured
        if age < RECONNECT_MAX_CAPTURE_AGE_S:
            return False
        self.emit({"event": "openpi_observation_skipped_after_reconnect",
                   "source_timestep": step, "source_timestamp": captured,
                   "observation_age_ms": age * 1000.0, "wire_bytes_written": 0,
                   "monotonic_s": time.monotonic()})
        return True

    def _wake_observation_sender(self):
        if self._observation_queue is not None:
            self._observation_queue.wake()

    def _start_background_reconnect(self):
        with self._condition:
            if self._closed or self._failure is not None or self._reconnect_running:
                return
            self._reconnect_running = True
        self.emit({"event": "openpi_reconnect_started", "monotonic_s": time.monotonic()})
        Thread(target=self._background_reconnect, name="openpi-episode-reconnect", daemon=True).start()

    def _background_reconnect(self):
        with self._condition:
            lane = (self._lane + 1) % len(self.transport.urls)
            pending_error = None
            # Reuse the other tunnel's in-flight handshake. If its time budget
            # expires, invalidate its generation so a late hello cannot replace a newer socket.
            if len(self.transport.urls) == 2 and self._standby_opening:
                finished = self._condition.wait_for(lambda: not self._standby_opening or self._closed,
                                                    timeout=self.transport.max_observation_age_s)
                if not finished:
                    self._standby_generation += 1
                    self._standby_opening = False
                    pending_error = TimeoutError("Independent SSH standby handshake timed out.")
                else:
                    pending_error = self._standby_error
            if self._closed:
                self._reconnect_running = False
                return
            self._standby_error = None
            connection, self._standby_socket = self._standby_socket, None
        if connection is not None and getattr(getattr(connection, "state", None), "name", "OPEN") != "OPEN":
            _abort_connection(connection)
            connection = None
        used_standby = connection is not None
        error = None
        try:
            if pending_error is not None:
                raise pending_error
            if connection is None:
                connection, _ = self.transport._open(budget_s=self.transport.max_observation_age_s, lane=lane)
        except (ConnectionClosed, OSError) as problem:
            error = _ObservationDeadlineExceeded(f"OpenPI reconnect failed: {problem}")
            error.__cause__ = problem
        except Exception as problem:
            error = problem
        with self._condition:
            discard = self._closed or self._failure is not None
            self._reconnect_running = False
            if not discard:
                self._lane = lane
                if len(self.transport.urls) == 2:
                    self._standby_retry_at = 0.0
                self._socket = connection
                self._reconnect_error = error
                self._fresh_after_reconnect = connection is not None
            self._condition.notify_all()
        self._wake_observation_sender()
        if discard:
            if connection is not None:
                _abort_connection(connection)
        elif error is not None:
            self.emit({"event": "openpi_reconnect_deferred", "reason": str(error), "ssh_lane": lane,
                       "monotonic_s": time.monotonic()})
        else:
            self.emit({"event": "openpi_reconnect_ready", "warm_standby": used_standby, "ssh_lane": lane,
                       "monotonic_s": time.monotonic()})
            if len(self.transport.urls) == 2:
                self._prime_standby()

    def Ready(self, _request):
        with self._condition:
            if self._closed or self._socket is not None:
                raise RuntimeError("OpenPI episode is closed or already connected.")
        connection, metadata = self.transport._open()
        with self._condition:
            if self._closed or self._socket is not None:
                connection.close()
                raise RuntimeError("OpenPI episode is closed or already connected.")
            self._socket = connection
        if len(self.transport.urls) == 2:
            self._prime_standby()
        self._wake_observation_sender()
        self.emit({"event": "openpi_episode_ready", "metadata": metadata, "monotonic_s": time.monotonic()})
        return self.proto.Empty()

    def SendPolicyInstructions(self, _request):
        # The remote checkpoint is fixed by the verified WebSocket metadata.
        with self._condition:
            if self._closed or self._socket is None or self._ready:
                raise RuntimeError("OpenPI episode instructions arrived outside its handshake.")
            self._ready = True
        return self.proto.Empty()

    def SendObservations(self, local_chunks):
        try:
            self._send_observation(local_chunks)
        except _ObservationDeadlineExceeded:
            # The sender hands RTC timeouts to the bounded recovery window.
            # Non-RTC trials retain the native consecutive-failure handling.
            raise
        except Exception as error:
            with self._condition:
                if self._closed:
                    return self.proto.Empty()
                if self._failure is None:
                    self._failure = error
                self._reply = None
                self._condition.notify_all()
            if self._rtc_timeline is not None:
                self._rtc_timeline.reset()
            self.emit({"event": "openpi_transport_error", "reason": str(error),
                       "monotonic_s": time.monotonic()})
            raise
        return self.proto.Empty()

    def _pre_send_age(self, step, captured, stage):
        age = time.time() - captured
        if age < 0:
            raise TimeoutError("The SenseCraft observation has a future capture timestamp.")
        if age >= self.transport.max_observation_age_s:
            self.emit({"event": "openpi_observation_expired_before_send", "stage": stage,
                       "source_timestep": step, "source_timestamp": captured,
                       "observation_age_ms": age * 1000.0, "wire_bytes_written": 0,
                       "monotonic_s": time.monotonic()})
            return None
        return age

    def _reconnect(self, remaining):
        with self._condition:
            if self._closed:
                return None
        try:
            connection, _ = self.transport._open(budget_s=remaining)
        except (ConnectionClosed, OSError) as error:
            raise _ObservationDeadlineExceeded(f"OpenPI reconnect failed: {error}") from error
        with self._condition:
            if not self._closed:
                self._socket = connection
                return connection
        _abort_connection(connection)
        return None

    def _wait_for_previous_admission(self, step, captured):
        with self._condition:
            previous = self._last_observation
            if self._closed or self._failure is not None:
                return None
            if previous[0] < 0:
                return "no_previous"

        age = self._pre_send_age(step, captured, "before_rtc_admission_wait")
        if age is None:
            return None
        budget_s = min(TRAINED_RTC_ADMISSION_WAIT_S, self.transport.max_observation_age_s - age)
        started = time.monotonic()

        with self._condition:
            # GetActions needs this condition to register the last published reply.
            # A condition wait releases it and shares the budget with native admission.
            disposed = self._condition.wait_for(
                lambda: self._closed or self._failure is not None or self._last_observation != previous
                or self._reply is None or self._reply[1:3] != previous,
                timeout=max(0.0, budget_s - (time.monotonic() - started)),
            )
            if self._closed or self._failure is not None:
                status = "reset"
            elif not disposed:
                status = "timeout"
            elif self._last_observation == previous and self._last_registered_reply == previous:
                status = None
            else:
                status = "discarded"

        if status is None:
            remaining_s = max(0.0, budget_s - (time.monotonic() - started))
            status = self._rtc_timeline.wait_for_admission(*previous, remaining_s)

        with self._condition:
            if self._closed or self._failure is not None:
                status = "reset"
            if status == "reset" and self._last_registered_reply == previous:
                self._last_registered_reply = None
        ended = time.monotonic()
        self.emit({"event": "openpi_rtc_prior_admission_wait", "source_timestep": step,
                   "source_timestamp": captured, "previous_source_timestep": previous[0],
                   "previous_source_timestamp": previous[1], "status": status,
                   "stock_fallback": status == "timeout",
                   "wait_budget_ms": budget_s * 1000.0, "wait_elapsed_ms": (ended - started) * 1000.0,
                   "monotonic_s": ended})
        if status == "reset" or self._pre_send_age(step, captured, "after_rtc_admission_wait") is None:
            return None
        return status

    def _send_observation(self, local_chunks):
        with self._condition:
            if self._closed:
                return
            if not self._ready or self._failure is not None:
                raise RuntimeError("OpenPI episode cannot accept an observation.")
            connection = self._socket
            lane = self._lane
            reconnect_error, self._reconnect_error = self._reconnect_error, None
        if reconnect_error is not None:
            if isinstance(reconnect_error, _ObservationDeadlineExceeded):
                self._start_background_reconnect()
            raise reconnect_error
        if connection is None and self.transport.refresh_capture_after_reconnect:
            # The native sender never dequeues a capture while retrying the handshake.
            return
        # These chunks are created by the in-process SenseCraft RobotClient.
        # No listening socket or untrusted source can invoke this local stub.
        payload = b"".join(chunk.data for chunk in local_chunks)
        if not 1 <= len(payload) <= MAX_LOCAL_OBSERVATION:
            raise ValueError("Invalid in-process SenseCraft observation length.")
        observation = pickle.loads(payload)  # noqa: S301
        step = observation.get_timestep()
        captured = float(observation.get_timestamp())
        if type(step) is not int or step < 0 or not math.isfinite(captured):
            raise ValueError("Invalid source timestamp or strategy step.")
        if self._observation_queue is None and self._skip_reconnect_capture(step, captured):
            return
        # Pacing uses the already-dispatched strategy step, so same-step
        # observations at distinct timestamps can be legitimate at startup.
        if step < self._last_observation[0] or captured <= self._last_observation[1]:
            return
        if self._pre_send_age(step, captured, "before_prepare") is None:
            return
        source = _policy_observation(observation, self.transport.prompt)
        rtc_request = None
        use_rtc_prefix = self._rtc_timeline is not None
        if self.transport.trained_rtc:
            admission = self._wait_for_previous_admission(step, captured)
            if admission is None:
                return
            use_rtc_prefix = admission != "timeout"
        if use_rtc_prefix:
            rtc_request = _rtc_request(self._rtc_timeline, step, captured, trained_rtc=self.transport.trained_rtc)
            if rtc_request is not None:
                source["rtc"] = rtc_request
        from button_sequence import current_token
        token=current_token()
        source["mem"]={"op":"act","time":float(captured),"episode":token}
        packet = msgpack.packb(source, default=_pack_ndarray, use_bin_type=True)
        age = self._pre_send_age(step, captured, "before_send")
        if age is None:
            return
        remaining = self.transport.max_observation_age_s - age
        if connection is None:
            connection = self._reconnect(remaining)
            if connection is None:
                return
            age = self._pre_send_age(step, captured, "after_reconnect")
            if age is None:
                raise _ObservationDeadlineExceeded("The observation expired during OpenPI reconnect.")
            remaining = self.transport.max_observation_age_s - age
        # The synchronous WebSocket send has no timeout parameter. Close from
        # another thread if TCP backpressure lasts past the observation budget.
        # Before entering send(), an expiry may still be skipped without
        # terminating the socket or changing the outstanding reply.
        send_gate = Lock()
        aborted_on_deadline = Event()
        wire_started = False

        def abort_if_started():
            with send_gate:
                if not wire_started:
                    return
                aborted_on_deadline.set()
            _abort_connection(connection)

        deadline = Timer(remaining, abort_if_started)
        deadline.daemon = True
        deadline.start()
        send_end_ns = None
        try:
            with send_gate:
                pre_send_age = self._pre_send_age(step, captured, "before_send")
                if pre_send_age is None:
                    return
                with self._condition:
                    self._fresh_after_reconnect = False
                wire_started = True
                send_start_ns = time.monotonic_ns()
            try:
                try:
                    connection.send(packet)
                finally:
                    with send_gate:
                        wire_started = False
                    deadline.cancel()
                send_end_ns = time.monotonic_ns()
                remaining = self.transport.max_observation_age_s - (time.time() - captured)
                if aborted_on_deadline.is_set() or remaining <= 0:
                    raise TimeoutError("The SenseCraft observation expired during OpenPI upload.")
                raw_reply = connection.recv(timeout=remaining)
                receive_end_ns = time.monotonic_ns()
            except Exception as error:
                failed_ns = time.monotonic_ns()
                self.emit({"event": "openpi_wire_failure", "ssh_lane": lane,
                           "stage": "send" if send_end_ns is None else "receive",
                           "source_timestep": step, "source_timestamp": captured,
                           "pre_send_observation_age_ms": pre_send_age * 1000.0,
                           "observation_age_ms": (time.time() - captured) * 1000.0,
                           "wire_elapsed_ms": (failed_ns - send_start_ns) / 1e6,
                           "wire_send_ms": None if send_end_ns is None else (send_end_ns - send_start_ns) / 1e6,
                           "wire_reply_wait_ms": None if send_end_ns is None else (failed_ns - send_end_ns) / 1e6})
                if not isinstance(error, TimeoutError) and not (
                    aborted_on_deadline.is_set() and isinstance(error, (ConnectionClosed, OSError))
                ):
                    raise
                # Replies are ordered and untagged. A later observation needs a
                # new connection so this late reply cannot be mistaken for its own.
                with self._condition:
                    if self._socket is not connection:
                        return
                    self._socket = None
                if not aborted_on_deadline.is_set():
                    _abort_connection(connection)
                if self.transport.refresh_capture_after_reconnect:
                    self._start_background_reconnect()
                else:
                    try:
                        self._reconnect(self.transport.max_observation_age_s)
                    except _ObservationDeadlineExceeded as reconnect_error:
                        self.emit({"event": "openpi_reconnect_deferred", "reason": str(reconnect_error),
                                   "monotonic_s": time.monotonic()})
                raise _ObservationDeadlineExceeded(str(error)) from error
        finally:
            deadline.cancel()
        reply = _unpack_packet(raw_reply, actions=True, rtc=self._rtc_timeline is not None)
        if reply.get('episode')!=token or current_token()!=token:raise ValueError('stale memory action')
        actions = _validate_actions(reply)
        normalized, conditioned = ((None, False) if self._rtc_timeline is None else
                                   _rtc_reply(reply, rtc_request, trained_rtc=self.transport.trained_rtc))
        timed = [self.timed_action(row, captured + index / FPS, step + index)
                 for index, row in enumerate(actions)]
        serialized = pickle.dumps(timed)
        frozen_prefix_count = (rtc_request["committed_steps"]
                               if self.transport.trained_rtc and rtc_request is not None else 0)
        with self._condition:
            if self._closed or self._failure is not None:
                return
            final_age = time.time() - captured
            if not 0 <= final_age < self.transport.max_observation_age_s:
                raise _ObservationDeadlineExceeded("The OpenPI action chunk expired before scheduling.")
            self._last_observation = (step, captured)
            self._reply = serialized, step, captured, normalized, conditioned, frozen_prefix_count
            self._condition.notify_all()
        self._prime_standby()
        event = {"event": "openpi_action_reply", "ssh_lane": lane, "source_timestep": step, "source_timestamp": captured,
                 "send_start_monotonic_ns": send_start_ns, "send_end_monotonic_ns": send_end_ns,
                 "receive_end_monotonic_ns": receive_end_ns, "roundtrip_ms": (receive_end_ns - send_start_ns) / 1e6,
                 "pre_send_observation_age_ms": pre_send_age * 1000.0,
                 "wire_send_ms": (send_end_ns - send_start_ns) / 1e6,
                 "wire_reply_wait_ms": (receive_end_ns - send_end_ns) / 1e6,
                 "observation_age_ms": final_age * 1000.0,
                 "request_msgpack_bytes": len(packet), "reply_msgpack_bytes": len(raw_reply)}
        timings = reply.get("server_timing")
        if isinstance(timings, dict):
            event["server_timing"] = {key: value for key, value in timings.items()
                                      if isinstance(key, str) and type(value) in (int, float)
                                      and math.isfinite(value)}
        if self._rtc_timeline is not None:
            event["rtc_guided"] = conditioned and not self.transport.trained_rtc
            if self.transport.trained_rtc:
                event["rtc_conditioned"] = conditioned
                event["rtc_conditioned_steps"] = frozen_prefix_count
            event["rtc_prefix_steps"] = 0 if rtc_request is None else len(rtc_request["prefix"])
            event["rtc_estimated_committed_steps"] = 0 if rtc_request is None else rtc_request["committed_steps"]
        self.emit(event)

    def GetActions(self, _request):
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._failure is not None
                                     or self._reply is not None, timeout=0.1)
            if self._closed:
                return self.proto.Actions()
            recovery = self._network_recovery
            expired = (self._failure is None and recovery is not None and time.monotonic() >= recovery[1])
            if expired:
                # A scheduled timer can run late. Enforce its deadline before
                # handing a late chunk to the native action receiver as well.
                self._latch_network_recovery_failure()
            failure = self._failure
            if failure is None:
                ready, self._reply = self._reply, None
                if ready is None:
                    return self.proto.Actions()
                packet, step, captured, normalized, conditioned, frozen_prefix_count = ready
                if self.transport.trained_rtc:
                    # Wake the sender after this condition is released, including on discard.
                    self._condition.notify_all()
                if not 0 <= time.time() - captured < self.transport.max_observation_age_s:
                    return self.proto.Actions()
                if self.transport.trained_rtc:
                    self._rtc_timeline.register_reply(
                        step, captured, normalized, conditioned, frozen_prefix_count=frozen_prefix_count)
                    self._last_registered_reply = (step, captured)
                elif self._rtc_timeline is not None:
                    self._rtc_timeline.register_reply(step, captured, normalized, conditioned)
                return self.proto.Actions(data=packet)
        if expired:
            self._report_network_recovery_expiry()
        raise RuntimeError(f"OpenPI episode stopped after a transport failure: {failure}")

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._reply = None
            self._reconnect_error = None
            recovery, self._network_recovery = self._network_recovery, None
            connection, self._socket = self._socket, None
            standby, self._standby_socket = self._standby_socket, None
            self._condition.notify_all()
        if recovery is not None:
            recovery[2].cancel()
        self._wake_observation_sender()
        if self._rtc_timeline is not None:
            self._rtc_timeline.reset()
        if connection is not None:
            _abort_connection(connection)
        if standby is not None:
            _abort_connection(standby)

