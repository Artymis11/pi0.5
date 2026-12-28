"""Preview the B601-RS recording cameras without connecting the robot."""

import json
import os
from pathlib import Path
import time

import tkinter as tk
import numpy as np
import pyrealsense2 as rs
from PIL import Image, ImageTk

REPORTS = Path(__file__).resolve().parents[1] / "reports"
STATUS = REPORTS / "dual_camera_live.json"
STOP = REPORTS / ".dual_camera_preview_stop"
WINDOW = "B601-RS | Front D435i and Wrist D405"
CAMERAS = (
    ("front", "Front D435i", "FRONT_SERIAL_REQUIRED"),
    ("gripper", "Wrist D405", "WRIST_SERIAL_REQUIRED"),
)


def publish(state, cameras, error=None):
    state_data = {
        "source": "pi05-dual-camera-preview",
        "pid": os.getpid(),
        "state": state,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "width": 640, "height": 480, "format": "RGB8", "camera_fps": 30,
        "cameras": cameras,
        "error": error,
    }
    temporary = STATUS.with_name(f".dual-camera-status-{os.getpid()}.part")
    temporary.write_text(json.dumps(state_data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(STATUS)


def release_for_trial(pid):
    """Release the current preview's streams before the operator-started client."""
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    if status.get("source") != "pi05-dual-camera-preview" or status.get("pid") != pid:
        raise RuntimeError("The requested dual-camera preview process has changed.")
    if status["state"] in {"closed", "error"}:
        return
    STOP.write_text(str(pid), encoding="ascii")
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        status = json.loads(STATUS.read_text(encoding="utf-8"))
        if status.get("pid") != pid:
            raise RuntimeError("Another dual-camera preview acquired the cameras.")
        if status["state"] == "closed":
            return
        time.sleep(0.05)
    raise TimeoutError("The preview did not release both cameras.")


def main():
    cameras = [
        {"role": role, "name": name, "serial": serial, "received_frames": 0}
        for role, name, serial in CAMERAS
    ]
    streams = []
    panels = [None] * len(cameras)
    error = None
    window = None
    try:
        publish("opening", cameras)
        for camera in cameras:
            config = rs.config()
            config.enable_device(camera["serial"])
            config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            stream = rs.pipeline()
            stream.start(config)
            streams.append(stream)
        window = tk.Tk()
        window.title(WINDOW)
        stopped = tk.BooleanVar(value=False)
        window.protocol("WM_DELETE_WINDOW", lambda: stopped.set(True))
        window.bind("<Escape>", lambda _: stopped.set(True))
        window.bind("<q>", lambda _: stopped.set(True))
        displays = []
        for index, camera in enumerate(cameras):
            tk.Label(window, text=camera["name"], font=("Segoe UI", 13)).grid(row=0, column=index, pady=5)
            panel = tk.Label(window)
            panel.grid(row=1, column=index, padx=3, pady=3)
            displays.append(panel)
        window.update()
        last_display = last_status = 0
        frame_deadline = time.monotonic() + 8
        while not stopped.get():
            now = time.monotonic()
            if STOP.is_file() and STOP.read_text(encoding="ascii").strip() == str(os.getpid()):
                break
            for index, stream in enumerate(streams):
                color = stream.poll_for_frames().get_color_frame()
                if color:
                    panels[index] = np.asanyarray(color.get_data()).copy()
                    cameras[index]["received_frames"] += 1
                    cameras[index]["last_frame_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    cameras[index]["frame_monotonic"] = now
            fresh = all(now - camera.get("frame_monotonic", 0) < 2 for camera in cameras)
            if fresh:
                frame_deadline = now + 8
                if now - last_display >= 0.05:
                    for label, panel in zip(displays, panels, strict=True):
                        image = Image.fromarray(panel).resize((512, 384), Image.Resampling.BILINEAR)
                        label.image = ImageTk.PhotoImage(image)
                        label.configure(image=label.image)
                    last_display = now
            elif now >= frame_deadline:
                raise TimeoutError("One or both RealSense cameras stopped delivering frames.")
            if now - last_status >= 1:
                publish("live" if fresh else "opening", cameras)
                last_status = now
            window.update()
            time.sleep(0.006)
    except Exception as caught:
        error = f"{type(caught).__name__}: {caught}"
        raise
    finally:
        for stream in reversed(streams):
            stream.stop()
        if window is not None:
            window.destroy()
        publish("error" if error else "closed", cameras, error)


if __name__ == "__main__":
    main()

