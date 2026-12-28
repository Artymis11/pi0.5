"""Record accepted human corrections in a separate local LeRobot v3 corpus."""

from __future__ import annotations

import logging
from threading import Lock

import numpy as np

from summarize_pi05_live_trial import JOINTS


ROBOT_TYPE = "seeed_b601_rs_follower"
DATASET_VERSION = "v3.0"
FPS = 30
IMAGE_SHAPE = (480, 640, 3)
FRONT = "observation.images.front"
WRIST = "observation.images.gripper"
STATE = "observation.state"
ACTION = "action"
INTERVENTION = "intervention"
AUTOMATIC_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
logger = logging.getLogger(__name__)


def correction_features():
    """Feature specification for a fresh, project-specific LeRobotDataset.create()."""
    features = {
        key: {"dtype": "video", "shape": IMAGE_SHAPE, "names": ["height", "width", "channels"]}
        for key in (FRONT, WRIST)
    }
    features.update({key: {"dtype": "float32", "shape": (7,), "names": [f"{joint}.pos" for joint in JOINTS]}
                     for key in (STATE, ACTION)})
    features[INTERVENTION] = {"dtype": "bool", "shape": (1,), "names": None}
    return features


def _validate_dataset(dataset):
    if (dataset.writer is None or dataset.fps != FPS or dataset.meta.robot_type != ROBOT_TYPE
            or dataset.meta.info.codebase_version != DATASET_VERSION
            or dataset.num_episodes != 0 or dataset.num_frames != 0 or dataset.has_pending_frames()
            or dataset._batch_encoding_size != 1):
        raise ValueError("Provide a fresh writable B601-RS LeRobot v3 dataset at 30 Hz with per-episode encoding.")
    expected = correction_features()
    if set(dataset.features) - AUTOMATIC_FEATURES != set(expected):
        raise ValueError("The correction corpus features differ from the expected intervention schema.")
    for key, metadata in expected.items():
        actual = dataset.features[key]
        expected_names = metadata["names"]
        if (actual["dtype"] != metadata["dtype"] or tuple(actual["shape"]) != metadata["shape"]
                or (expected_names is not None and tuple(actual.get("names") or ()) != tuple(expected_names))):
            raise ValueError(f"The correction corpus feature {key!r} is incompatible.")


def _rgb(value, name):
    if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.shape != IMAGE_SHAPE:
        raise ValueError(f"{name} must be a 640×480 RGB uint8 array in HWC order.")
    return value.copy(order="C")


def _joints(values, name):
    values = np.asarray(values)
    if values.shape != (7,) or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain seven real joint values in the recorded joint order.")
    with np.errstate(over="ignore", invalid="ignore"):
        result = values.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} joint values must be finite float32 degrees.")
    return result


class LeRobotCorrectionRecorder:
    """Wrap one exclusively managed, fresh LeRobot 0.6.x dataset writer.

    The caller supplies paired source images and a native feedback state with the
    accepted dataset-coordinate correction target at 30 Hz. LeRobot assigns the
    recording time from the frame index. The caller owns device I/O and dataset
    finalization at session teardown.
    """

    def __init__(self, dataset, *, task, play_sounds=False):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A nonempty task is required for each recorded correction.")
        if type(play_sounds) is not bool:
            raise ValueError("play_sounds must be a boolean.")
        _validate_dataset(dataset)
        self._dataset = dataset
        self._task = task
        self._play_sounds = play_sounds
        self._lock = Lock()
        self._buffered_frames = 0
        self._saved_frames = 0
        self._saved_episodes = 0
        self._quarantined = False
        self._commit_failed = False

    @property
    def buffered_frames(self):
        return self._buffered_frames

    @property
    def saved_episodes(self):
        return self._saved_episodes

    @property
    def saved_frames(self):
        return self._saved_frames

    @property
    def quarantined(self):
        return self._quarantined

    def append(self, *, front, wrist, state, action):
        """Buffer one validated, already accepted correction and return the frame count."""
        with self._lock:
            if self._quarantined:
                raise RuntimeError("The correction segment is quarantined.")
            try:
                frame = {
                    FRONT: _rgb(front, FRONT),
                    WRIST: _rgb(wrist, WRIST),
                    STATE: _joints(state, "Native state"),
                    ACTION: _joints(action, "Dataset-coordinate action"),
                    INTERVENTION: np.array([True], dtype=np.bool_),
                    "task": self._task,
                }
            except (TypeError, ValueError, OverflowError):
                self._quarantined = self._buffered_frames > 0
                raise
            try:
                self._dataset.add_frame(frame)
            except Exception:
                self._quarantined = True
                raise
            self._buffered_frames += 1
            return self._buffered_frames

    def finish(self):
        """Save a nonempty valid segment and return the number of frames saved."""
        with self._lock:
            if self._quarantined:
                raise RuntimeError("The correction segment is quarantined and cannot be saved.")
            count = self._buffered_frames
            if count == 0:
                return 0
            episode = self._saved_episodes + 1
            try:
                self._dataset.save_episode(parallel_encoding=False)
                if (self._dataset.num_episodes != episode
                        or self._dataset.num_frames != self._saved_frames + count
                        or self._dataset.has_pending_frames()):
                    raise RuntimeError("LeRobot did not complete the expected correction episode commit.")
            except Exception:
                # save_episode may partially commit Parquet, videos or metadata before raising.
                self._quarantined = self._commit_failed = True
                raise
            self._buffered_frames = 0
            self._saved_frames += count
            self._saved_episodes = episode
        try:
            from lerobot.utils.utils import log_say

            log_say(f"Correction {episode} saved", play_sounds=self._play_sounds)
        except Exception:
            logger.exception("Correction %d saved. LeRobot audio notification failed.", episode)
        return count

    def discard(self):
        """Clear an unsaved segment using the official episode-buffer operation."""
        with self._lock:
            if self._commit_failed:
                raise RuntimeError("The failed save requires review of the partial corpus before reuse.")
            count = self._buffered_frames
            if count or self._quarantined:
                try:
                    self._dataset.clear_episode_buffer()
                except Exception:
                    self._quarantined = True
                    raise
            self._buffered_frames = 0
            self._quarantined = False
            return count
