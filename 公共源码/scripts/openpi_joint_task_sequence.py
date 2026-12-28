"""Select and confirm the two joint-policy tasks on the fixed B601-RS board."""

from collections import deque
import math
import time

import cv2
import numpy as np


SOURCE = {"plush": "left", "tissue": "right"}
ORDER = ("tissue", "plush")
RECTS = {"left": (250, 168, 332, 282), "right": (445, 168, 524, 282)}
CENTER = (331, 179, 443, 259)
COLORS = {"plush": ((12, 8, 115), (54, 72, 255)), "tissue": ((88, 77, 52), (130, 255, 255))}
KERNEL = np.ones((3, 3), dtype=np.uint8)


def locate_objects(rgb):
    """Locate the known plush and tissue packet. Coordinates are relative to the board."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        return None
    gray = cv2.cvtColor(rgb[131:159, 370:409], cv2.COLOR_RGB2GRAY)
    _, _, stats, centers = cv2.connectedComponentsWithStats(cv2.inRange(gray, 0, 75))
    markers = [(x + 370, y + 131) for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:])
               if 10 <= w <= 20 and 6 <= h <= 13 and 29 <= area <= 100]
    if len(markers) != 1:
        return None
    dx, dy = (round(markers[0][0] - 389), round(markers[0][1] - 145))
    hsv = cv2.cvtColor(rgb[168 + dy:282 + dy, 250 + dx:524 + dx], cv2.COLOR_RGB2HSV)
    objects = {}
    for name, (low, high) in COLORS.items():
        mask = cv2.morphologyEx(cv2.inRange(hsv, low, high), cv2.MORPH_OPEN, KERNEL)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
            if name == "plush":
                shape_ok = 1250 <= area <= 4200 and 34 <= w <= 83 and 40 <= h <= 85
            else:
                shape_ok = 650 <= area <= 1850 and 17 <= w <= 64 and 27 <= h <= 70
            if shape_ok:
                candidates.append((x + 250, y + 168, w, h, cx + 250, cy + 168))
        if len(candidates) > 1:
            return None
        if not candidates:
            continue
        x, y, w, h, cx, cy = candidates[0]
        left, top, right, bottom = CENTER
        overlap_w = max(0, min(x + w, right) - max(x, left))
        overlap_h = max(0, min(y + h, bottom) - max(y, top))
        if (left + 12 <= cx <= right - 12 and top + 12 <= cy <= bottom - 12
                and overlap_w * overlap_h >= 0.90 * w * h):
            region = "center"
        else:
            region = "other"
            for side, (left, top, right, bottom) in RECTS.items():
                if left <= cx < right and top <= cy < bottom:
                    region = side
                    break
        objects[name] = (region, cx, cy)
    return objects


def stable_layout(layouts):
    if not layouts or any(layout is None for layout in layouts):
        return None
    first = layouts[0]
    if any(layout.keys() != first.keys() for layout in layouts):
        return None
    for name, (region, x, y) in first.items():
        if any(side != region or math.hypot(cx - x, cy - y) > 5
               for side, cx, cy in (layout[name] for layout in layouts)):
            return None
    return layouts[-1]


class JointTaskSequence:
    completion_reason = "joint_placement_candidate"

    def __init__(self, prompts, *, joint_directions):
        self.prompts = prompts
        self.joint_directions = joint_directions
        self.pending = []
        self.completed = []
        self.active = None
        self.samples = deque(maxlen=4)
        self.last_sample_s = -math.inf
        self.last_image = None

    def _home_layout(self, client, stop):
        camera = client.robot.cameras["front"]
        layouts = deque(maxlen=4)
        for _ in range(22):
            if stop.stop_requested.is_set():
                return None
            try:
                rgb = camera.async_read(timeout_ms=100)
            except (RuntimeError, TimeoutError) as error:
                stop.event(event="joint_camera_unavailable", reason=str(error))
                return None
            layouts.append(locate_objects(rgb))
            if len(layouts) == layouts.maxlen:
                stable = stable_layout(layouts)
                if stable is not None:
                    return stable
        return None

    def _take_next(self, layout, stop):
        self.active = None
        self.samples.clear()
        self.last_sample_s = -math.inf
        self.last_image = None
        if self.pending and layout.get(self.pending[0], (None,))[0] == SOURCE[self.pending[0]]:
            self.active = self.pending.pop(0)
        if self.active is None:
            return None
        prompt = self.prompts[self.active]
        stop.event(event="joint_prompt_selected", target=self.active, source=SOURCE[self.active], task=prompt)
        return prompt

    def begin_round(self, client, stop):
        self.pending.clear()
        self.completed.clear()
        layout = self._home_layout(client, stop)
        if layout is None or any(SOURCE[name] != location[0] for name, location in layout.items()):
            stop.event(event="joint_waiting_for_layout", reason="uncertain_layout_or_occupied_target_area")
            return None
        self.pending.extend(name for name in ORDER if name in layout)
        if not self.pending:
            stop.event(event="joint_waiting_for_layout", reason="no_supported_source_object")
        return self._take_next(layout, stop)

    def observe(self, observation, *, task, stop, timestamp=None):
        if self.active is None or task != self.prompts[self.active] or not stop.policy_active:
            return
        if stop.stop_requested.is_set() or stop.pause_requested.is_set():
            return
        now = time.monotonic() if timestamp is None else timestamp
        rgb = observation.get("front")
        if now - self.last_sample_s < 0.12 or rgb is self.last_image:
            return
        if now - self.last_sample_s > 0.55:
            self.samples.clear()
        self.last_sample_s, self.last_image = now, rgb
        pose = stop.session_start_native_rad
        retracted = pose is not None and all(
            abs(observation.get(f"{joint}.pos", math.inf) * self.joint_directions[joint]
                - math.degrees(pose[joint])) <= limit
            for joint, limit in (("shoulder_lift", 78), ("elbow_flex", 43))
        )
        layout = locate_objects(rgb) if retracted else None
        if layout is None or layout.get(self.active, (None,))[0] != "center":
            self.samples.clear()
            return
        self.samples.append(layout)
        if len(self.samples) == self.samples.maxlen and stable_layout(self.samples) is not None:
            stop.request_retry(self.completion_reason, expected_trial=stop.trial_id)

    def after_return(self, client, stop):
        layout = self._home_layout(client, stop)
        if layout is None or layout.get(self.active, (None,))[0] != "center":
            stop.event(event="joint_placement_unconfirmed", target=self.active)
            return None
        if any(layout.get(name, (None,))[0] != "center" for name in self.completed):
            stop.event(event="joint_waiting_for_layout", reason="prior_target_moved")
            return None
        self.completed.append(self.active)
        stop.event(event="joint_placement_verified", target=self.active, completed=list(self.completed))
        if not self.pending:
            return None
        if layout.get(self.pending[0], (None,))[0] != SOURCE[self.pending[0]]:
            stop.event(event="joint_waiting_for_layout", reason="next_target_missing_or_moved")
            return None
        return self._take_next(layout, stop)
