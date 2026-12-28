"""Preflight or arm one operator-started B601-RS π0.5 trial."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
from threading import Timer
from types import SimpleNamespace

from j7_directional_rate import (
    BASELINE, CLOSE45_OPEN30, CLOSE_RATE, OPEN_RATE, OUTPUT_HZ,
    trial_gripper_rate, verify_installed_gripper_rate,
)
from openpi_act_bridge import (
    CUBE_PROMPTS, CUBE_RTC_CHECKPOINTS, CUBE_RTC_DATASET, CUBE_RTC_RUN,
    PAPERBOX_PROMPT, PAPERBOX_CHECKPOINTS, PAPERBOX_RTC_DATASET, PAPERBOX_RTC_RUN,
    PAPERBOX30_RTC_CHECKPOINTS, PAPERBOX30_RTC_DATASET, PAPERBOX30_RTC_RUN,
    BUTTONS_DATASET, BUTTONS_PROMPTS, BUTTONS_RUN, BUTTONS_STEPS,
    JOINT_PROMPTS, JOINT_RTC_DATASET, JOINT_RTC_RUN, JOINT_RTC_STEPS,
    PLUSH_PROMPT, PLUSH_RTC_DATASET, PLUSH_RTC_RUN, PLUSH_RTC_STEP,
    REDCUBE_PROMPT, REDCUBE_RTC_CHECKPOINTS, REDCUBE_RTC_DATASET, REDCUBE_RTC_RUN,
    RTC_CHECKPOINTS, RTC_GUIDANCE, RTC_NETWORK_RECOVERY_GRACE_S, TRAINED_RTC_ADMISSION_WAIT_S, TRAINED_RTC_CHECKPOINTS,
    TRAINED_RTC_MAX_DELAY, TRAINED_RTC_RUN,
    OpenPITransport, _connect, verify_checkpoint_coordinate_contract,
)


PROJECT = Path(os.environ["PI05_PROJECT"]).resolve(strict=True)
ACT = Path(os.environ["ACT_PROJECT"]).resolve(strict=True)
import socket
_LOOPBACK = socket.inet_ntoa(socket.INADDR_LOOPBACK.to_bytes(4, "big"))
SENSECRAFT_BACKEND = os.environ["MEM_SENSECRAFT_BACKEND"]
SENSECRAFT_RUNTIME = os.environ["MEM_SENSECRAFT_RUNTIME"]
CHECKPOINTS = {
    5000: "/root/autodl-tmp/pi05/runs/inference_baselines/pi05_b601rs_20261120_b4/4999",
    20000: "/root/autodl-tmp/pi05/runs/inference_snapshots/pi05_b601rs_20261120_b4/20000",
    29000: "/root/autodl-tmp/pi05/runs/recovery_baselines/pi05_b601rs_20261120_b4/29000",
    30000: "/root/autodl-tmp/pi05/runs/checkpoints/pi05_b601rs_full/pi05_b601rs_20261126_combined_from_base/29999",
}
TRAINED_RTC_SNAPSHOTS = (
    "/root/autodl-fs/pi05_training_rtc_20261127/inference_snapshots/" + TRAINED_RTC_RUN
)
PAPERBOX_SNAPSHOTS = {
    550: f"/root/autodl-fs/pi05_paperbox8_20261128/inference_snapshots/{PAPERBOX_RTC_RUN}/550",
    1000: f"/root/autodl-tmp/pi05/runs/inference_snapshots/{PAPERBOX_RTC_RUN}/1000",
    **{step: f"/autodl-fs/data/pi05_paperbox30_phase_20261129/inference_snapshots/{PAPERBOX30_RTC_RUN}/{step}"
       for step in PAPERBOX30_RTC_CHECKPOINTS},
}
REDCUBE_SNAPSHOTS = (
    "/root/autodl-tmp/pi05/redcube8_20261128/inference_snapshots/" + REDCUBE_RTC_RUN
)
CUBE_SNAPSHOTS = "/root/autodl-tmp/pi05/cube_combined_phase_20261129/inference_snapshots/" + CUBE_RTC_RUN
PLUSH_SNAPSHOT = f"/autodl-fs/data/pi05_plush70_fullfsdp_20261130/inference_snapshots/{PLUSH_RTC_RUN}/{PLUSH_RTC_STEP}"
JOINT_SNAPSHOTS = {
    4500: f"/root/autodl-tmp/pi05/runs/inference_snapshots/{JOINT_RTC_RUN}/4500",
    13663: f"/autodl-fs/data/pi05_plush85_tissue50_20261130/inference_snapshots/{JOINT_RTC_RUN}/13663",
}
BUTTONS_SNAPSHOTS = os.environ["MEM_ACTION_SNAPSHOTS"]
PROFILE = PROJECT / "autodl/pi05_20000_trial_profile.json"
ARM_HANDOFF_PROFILE = PROFILE.with_name("pi05_5000_arm_handoff_trial_profile.json")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def configure_act_runtime() -> tuple[Path, Path, Path]:
    app = Path(os.environ["LOCALAPPDATA"]) / "SenseCraft Robotics"
    runtime = app / "r" / SENSECRAFT_RUNTIME
    backend = app / "product-store/blobs" / SENSECRAFT_BACKEND / "expanded"
    overlay = (ACT / "sensecraft_runtime_overlay/py313").resolve(strict=True)
    sys.path[:0] = [str(path.resolve(strict=True)) for path in (ACT / "autodl", overlay, backend)]

    import PIL

    # Package metadata can find the pinned overlay even when another module
    # already imported the vendor's Pillow. Check the package actually used.
    if PIL.__version__ != "12.3.0" or not Path(PIL.__file__).resolve().is_relative_to(overlay):
        raise RuntimeError("Start a fresh SenseCraft Python process with the ACT Pillow 12.3.0 overlay first on PYTHONPATH.")
    return app, runtime, backend


def prepare(port: int, checkpoint_step: int = 20000, *, profile_path: Path = PROFILE,
            trained_rtc: bool = False, paperbox: bool = False, redcube: bool = False,
            cube_color: str | None = None, plush: bool = False, plush_tissue: str | None = None,
            buttons: str | None = None) -> tuple:
    """Check the recorded π0.5 device setup and save-pose identity without device I/O."""
    if not 1 <= port <= 65535:
        raise ValueError("A forwarded TCP port must be in 1..65535.")
    if buttons is not None:
        if (not trained_rtc or any((paperbox, redcube, cube_color is not None, plush, plush_tissue is not None))
                or checkpoint_step not in BUTTONS_STEPS):
            raise ValueError("The four-button trial requires its reviewed trained RTC checkpoint.")
        checkpoint = f"{BUTTONS_SNAPSHOTS}/{checkpoint_step}"
    elif plush_tissue is not None:
        if (not trained_rtc or paperbox or redcube or cube_color is not None or plush
                or checkpoint_step not in JOINT_RTC_STEPS):
            raise ValueError("The joint trial requires a reviewed trained RTC checkpoint.")
        checkpoint = JOINT_SNAPSHOTS[checkpoint_step]
    elif plush:
        if not trained_rtc or paperbox or redcube or cube_color is not None or checkpoint_step != PLUSH_RTC_STEP:
            raise ValueError("The plush trial requires the reviewed trained RTC checkpoint.")
        checkpoint = PLUSH_SNAPSHOT
    elif cube_color is not None:
        if not trained_rtc or paperbox or redcube or checkpoint_step not in CUBE_RTC_CHECKPOINTS:
            raise ValueError("The combined-cube trial requires its trained RTC snapshot.")
        checkpoint = f"{CUBE_SNAPSHOTS}/{checkpoint_step}"
    elif redcube:
        if not trained_rtc or paperbox or checkpoint_step not in REDCUBE_RTC_CHECKPOINTS:
            raise ValueError("The redcube trial requires its 1172-step trained RTC snapshot.")
        checkpoint = f"{REDCUBE_SNAPSHOTS}/{checkpoint_step}"
    elif paperbox:
        if not trained_rtc or checkpoint_step not in PAPERBOX_SNAPSHOTS:
            raise ValueError("The paperbox trial requires one of its trained RTC snapshots.")
        checkpoint = PAPERBOX_SNAPSHOTS[checkpoint_step]
    elif trained_rtc:
        checkpoint = f"{TRAINED_RTC_SNAPSHOTS}/{checkpoint_step}"
    else:
        checkpoint = CHECKPOINTS[checkpoint_step]
    app, runtime, backend = configure_act_runtime()
    data_root = Path(read_json(app / "data-location.json")["data_root"]).resolve(strict=True)
    if data_root != Path(os.environ["MEM_SENSECRAFT_DATA"]).resolve(strict=True):
        raise ValueError("SenseCraft does not point to the recorded data root.")

    from backend.state import StateRepository
    from inference_trials import load_profile, load_zero, robot_identity, valid_capture_request
    from sensecraft_224_adapter import preflight

    if buttons is not None:
        recording_dataset = BUTTONS_DATASET
    elif plush_tissue is not None:
        recording_dataset = JOINT_RTC_DATASET
    elif plush:
        recording_dataset = PLUSH_RTC_DATASET
    elif cube_color is not None:
        recording_dataset = CUBE_RTC_DATASET
    elif redcube:
        recording_dataset = REDCUBE_RTC_DATASET
    elif paperbox:
        recording_dataset = (PAPERBOX30_RTC_DATASET if checkpoint_step in PAPERBOX30_RTC_CHECKPOINTS
                             else PAPERBOX_RTC_DATASET)
    else:
        recording_dataset = "lerobot_20261126_new49" if trained_rtc or checkpoint_step == 30000 else "lerobot"
    conversion = read_json(PROJECT / "data" / recording_dataset / "conversion_manifest.json")
    if buttons is not None:
        task = BUTTONS_PROMPTS[buttons]
        if not conversion["formal_recording_only"] or task not in conversion["task_prompts"]:
            raise ValueError("The selected prompt is absent from the verified four-button data.")
        review = read_json(PROJECT / "reports/buttons_mem_20261213/review/review.json")[buttons]
        source = Path(review["source"]).resolve(strict=True)
        rid = read_json(source / "state.json")["recording_id"]
        if not any(item["recording_id"]==rid and item==review["phase_verification"] for item in conversion["source_recordings"]):
            raise ValueError("Wrong recording provenance")
        recorded_fps = read_json(PROJECT / "data" / recording_dataset / "local/pi05_b601rs_train/meta/info.json")["fps"]
    elif plush_tissue is not None:
        task = JOINT_PROMPTS["tissue" if plush_tissue == "auto" else plush_tissue]
        prompts = JOINT_PROMPTS.values() if plush_tissue == "auto" else (task,)
        if not all(prompt in conversion["task_prompts"] for prompt in prompts):
            raise ValueError("The selected prompt is absent from the joint training data.")
        source_label = "global" if plush_tissue == "plush" else "tissue_right"
        source_recording, = (item for item in conversion["source_recordings"] if item["label"] == source_label)
        source = Path(source_recording["source"]).resolve(strict=True)
        recorded_fps = read_json(PROJECT / "data" / recording_dataset / "local/pi05_b601rs_train/meta/info.json")["fps"]
    elif plush:
        task = conversion["task_prompt"]
        if task != PLUSH_PROMPT:
            raise ValueError("The plush prompt differs from the training conversion.")
        global_batch, = (recording for recording in conversion["source_recordings"] if recording["label"] == "global")
        source = Path(global_batch["source"]).resolve(strict=True)
        recorded_fps = read_json(PROJECT / "data" / recording_dataset / "local/pi05_b601rs_train/meta/info.json")["fps"]
    elif cube_color is not None:
        task = CUBE_PROMPTS[cube_color]
        if task not in conversion["task_prompts"]:
            raise ValueError("The selected color prompt is absent from the merged training data.")
        source_key = "original" if cube_color == "red" else "additional"
        source = Path(conversion["source_recordings"][source_key]).resolve(strict=True)
        recorded_fps = read_json(PROJECT / "data" / recording_dataset / "local/pi05_b601rs_train/meta/info.json")["fps"]
    else:
        source = Path(conversion["source"]).resolve(strict=True)
        task = conversion["task_prompt"]
        recorded_fps = conversion["fps"]
    if not source.is_relative_to(data_root / "projects"):
        raise ValueError("The source recording must belong to the recorded SenseCraft data root.")
    dataset = read_json(source / "state.json")
    project_id = dataset["project_id"]
    project_root = data_root / "projects" / project_id
    if source.parent != project_root / "datasets":
        raise ValueError("The dataset source and its recorded project disagree.")
    recording = project_root / "recordings" / dataset["recording_id"] / "state.json"
    recorded = read_json(recording)
    current = StateRepository(data_root).load_project_setup(project_id)
    fields = ("robot_type", "robot_id", "fps", "camera_wrist_role") + tuple(
        f"camera_{role}_{field}"
        for role in ("front", "wrist")
        for field in ("index", "width", "height", "fps")
    )
    if (not current or not current.get("completed") or not current.get("calibration_ready")
            or any(current.get(key) != recorded["setup"].get(key) for key in fields)):
        raise ValueError("Current π0.5 project setup differs from the complete recorded camera and robot setup.")
    # The recorded Windows channel and its vendor alias name the same adapter port.
    pose_channel = os.environ["MEM_ACT_CHANNEL"]
    channel_aliases = {pose_channel, os.environ["MEM_VENDOR_CHANNEL"]}
    if (current.get("robot_port") not in channel_aliases
            or recorded["setup"].get("robot_port") not in channel_aliases):
        raise ValueError("The recorded PCAN port is outside the ACT-calibrated device binding.")
    if (recorded_fps != 30 or current["fps"] != 30
            or current["camera_front_fps"] != 30 or current["camera_wrist_fps"] != 30):
        raise ValueError("Camera and trained policy timebases must be the recorded 30 Hz.")
    if not isinstance(task, str) or not task.strip() or task.isdigit():
        raise ValueError("The training conversion must contain the exact natural-language prompt.")
    if paperbox and task != PAPERBOX_PROMPT:
        raise ValueError("The paperbox trial must use the same prompt as its training data.")
    if redcube and task != REDCUBE_PROMPT:
        raise ValueError("The redcube trial must use the same prompt as its training data.")

    # The ACT adapter validates its local controller schema. Its checkpoint is
    # used here only to audit the existing image preprocessing and robot stack.
    metadata = Path(os.environ['MEM_CONTRACT_METADATA']).resolve(strict=True)
    args = SimpleNamespace(
        backend_root=backend, recording_state=recording, contract_model_path=metadata,
        remote_model_path=checkpoint, server_address=f"127.0.0.1:{port}", task=task,
        actions_per_chunk=50, chunk_size_threshold=0.5, aggregate_fn_name="weighted_average",
    )
    calibration = data_root / "calibration/lerobot/robots" / current["robot_type"]
    report, contract, setup = preflight(args, runtime_root=runtime, calibration_dir=calibration,
                                        trial_profile_path=profile_path)
    # Both configured aliases identify one adapter. Preserve the vendor port from
    # the π0.5 recording and match the identity in the verified ACT pose file.
    report["recorded_robot_port"] = report["robot_port"]
    report["robot_port"] = pose_channel
    profile = load_profile(profile_path)
    if not (profile.get("operator_controlled") is True and profile.get("max_trials") is None
            and profile.get("trial_seconds") is None and profile.get("session_start_reference") is True
            and not valid_capture_request(profile)):
        raise ValueError("Only operator-started manual trials with session-pose return are enabled.")
    zero = load_zero(profile, robot_identity(report))
    report.update(
        checkpoint_step=checkpoint_step, checkpoint_family="OpenPI π0.5 B601-RS",
        contract_model_path=checkpoint, recording_project=project_id,
        saved_gripper_reference_verified=True, saved_gripper_reference_source=zero["source"],
        live_history_feedback_verified=True, session_start_feedback_local_only=True,
        stop_behavior=(
            "First Ctrl+C acquires the robot, opens both cameras and captures the stable six-arm start pose. "
            "Ctrl+C during inference stops policy output, verifies the return and holds position with torque enabled. "
            "After the waiting-for-continue event, a fresh Ctrl+C starts a new trial. "
            "Ctrl+V ends the session, verifies the return, parks J7 and releases through the ACT controller."
        ),
    )
    return args, report, contract, setup


@contextmanager
def release_preview_on_start(trials, pid):
    if pid is None:
        yield
        return

    from preview_dual_cameras import release_for_trial

    original_wait = trials.wait_for_first_start

    def wait_and_release(stop, keys):
        started = original_wait(stop, keys)
        if started:
            release_for_trial(pid)
        return started

    trials.wait_for_first_start = wait_and_release
    try:
        yield
    finally:
        trials.wait_for_first_start = original_wait


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="Local OpenPI service port.")
    parser.add_argument("--transport", choices=("ssh-png", "jupyter-png", "existing"), default="ssh-png",
                        help="Select the managed lossless PNG route or an existing diagnostic endpoint.")
    parser.add_argument("--transport-config", type=Path, help="Use a separately pinned managed AutoDL endpoint.")
    parser.add_argument("--checkpoint-step", type=int,
                        choices=sorted(set(CHECKPOINTS) | set(TRAINED_RTC_CHECKPOINTS)
                                       | set(PAPERBOX_CHECKPOINTS) | set(REDCUBE_RTC_CHECKPOINTS)
                                       | set(CUBE_RTC_CHECKPOINTS) | {PLUSH_RTC_STEP} | set(JOINT_RTC_STEPS) | set(BUTTONS_STEPS)),
                        default=20000)
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--paperbox", action="store_true", help="Use the paperbox training run identified by the checkpoint step.")
    dataset.add_argument("--redcube", action="store_true", help="Use the eight-episode redcube training run.")
    dataset.add_argument("--cube-color", choices=CUBE_PROMPTS, help="Use the merged cube run and the selected training prompt.")
    dataset.add_argument("--plush", action="store_true", help="Use the reviewed 8088-step plush trained RTC run.")
    dataset.add_argument("--buttons", choices=BUTTONS_PROMPTS,
                         help="Use the four-button trained RTC run and select its recorded prompt.")
    dataset.add_argument("--plush-tissue", choices=(*JOINT_PROMPTS, "auto"),
                         help="Select an object or automatic sequencing for the joint trained RTC run.")
    parser.add_argument("--redcube-norm-sha256", help="Expected SHA-256 of the redcube normalization asset.")
    parser.add_argument("--checkpoint-sha256", help="Expected pinned checkpoint tree SHA-256.")
    parser.add_argument("--relay-handshake-timeout", type=float, default=1.0,
                        help="Seconds allowed for the relay to open an OpenPI WebSocket.")
    parser.add_argument("--gripper-rate-profile", choices=(BASELINE, CLOSE45_OPEN30), default=BASELINE,
                        help="Use the directional J7 rates with the 5,000- or 30,000-step policy.")
    parser.add_argument("--arm-handoff", action="store_true",
                        help="Select the six-axis 5,000-step chunk handoff trial profile.")
    rtc = parser.add_mutually_exclusive_group()
    rtc.add_argument("--rtc10", action="store_true",
                     help="Require six-axis Guided RTC 10 with the 5,000- or 30,000-step policy.")
    rtc.add_argument("--trained-rtc", action="store_true",
                     help="Require the trained RTC run with no Guided RTC at inference.")
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--probe-cloud", action="store_true", help="Verify the service handshake without hardware.")
    launch.add_argument("--measure-latency", action="store_true",
                        help="Measure this exact transport and bridge with archived observations, without hardware.")
    launch.add_argument("--start", action="store_true", help="Arm and wait for the operator's start key.")
    parser.add_argument("--latency-fixture", type=Path, help="Archived paired RGB224/state NPZ for the transport check.")
    parser.add_argument("--latency-prefixes", type=Path, help="Matching checkpoint model-space prefix archive.")
    parser.add_argument("--latency-report", type=Path, help="Destination for measured transport results.")
    parser.add_argument("--latency-repeats", type=int, default=3)
    operator_keys = parser.add_mutually_exclusive_group()
    operator_keys.add_argument("--terminal-keys", action="store_true", help="Use B/E in the focused terminal.")
    operator_keys.add_argument("--global-keys", action="store_true", help="Use Windows Ctrl+B/Ctrl+E without a terminal.")
    parser.add_argument("--dagger", action="store_true", help="Enable paused human correction recording.")
    parser.add_argument("--preview-pid", type=int, help="Dual-camera preview to release before the operator-started trial.")
    parser.add_argument("--button-memory", action="store_true")
    parser.add_argument("--repeat-button-groups", action="store_true")
    options = parser.parse_args(argv)
    if options.repeat_button_groups and not options.button_memory:
        parser.error("--repeat-button-groups requires --button-memory")
    if options.button_memory and not (options.buttons=="pink" and options.start and options.global_keys):
        parser.error("Memory requires operator-controlled button mode")
    if options.buttons is not None:
        if not (options.trained_rtc and options.transport == "ssh-png" and options.transport_config):
            parser.error("--buttons requires --trained-rtc and a pinned SSH/PNG transport config.")
        valid_checkpoints = BUTTONS_STEPS
    elif options.plush_tissue is not None:
        if not (options.trained_rtc and options.transport == "ssh-png" and options.transport_config):
            parser.error("--plush-tissue requires --trained-rtc and a pinned SSH/PNG transport config.")
        if options.plush_tissue == "auto" and (
            (options.start and not options.global_keys) or options.measure_latency or options.dagger
        ):
            parser.error("Automatic joint inference requires global hotkeys for live use.")
        valid_checkpoints = JOINT_RTC_STEPS
    elif options.plush:
        if not options.trained_rtc or options.transport != "ssh-png" or options.transport_config is None:
            parser.error("--plush requires --trained-rtc and a pinned SSH/PNG transport config.")
        valid_checkpoints = (PLUSH_RTC_STEP,)
    elif options.cube_color is not None:
        if not (options.trained_rtc and options.transport == "ssh-png" and options.transport_config):
            parser.error("--cube-color requires --trained-rtc and a pinned SSH/PNG transport config.")
        valid_checkpoints = CUBE_RTC_CHECKPOINTS
    elif options.redcube:
        if not (options.trained_rtc and options.transport == "ssh-png" and options.transport_config):
            parser.error("--redcube requires --trained-rtc and a pinned SSH/PNG transport config.")
        if not re.fullmatch(r"[a-f0-9]{64}", options.redcube_norm_sha256 or ""):
            parser.error("--redcube requires --redcube-norm-sha256.")
        valid_checkpoints = REDCUBE_RTC_CHECKPOINTS
    elif options.paperbox:
        if not options.trained_rtc or options.transport == "existing" or options.transport_config is None:
            parser.error("--paperbox requires --trained-rtc and a pinned managed PNG transport config.")
        valid_checkpoints = PAPERBOX_CHECKPOINTS
        if options.checkpoint_step in PAPERBOX30_RTC_CHECKPOINTS and options.transport != "ssh-png":
            parser.error("The thirty-episode paperbox profile uses the pinned SSH/PNG route.")
    else:
        valid_checkpoints = TRAINED_RTC_CHECKPOINTS if options.trained_rtc else CHECKPOINTS
    if options.redcube_norm_sha256 is not None and not options.redcube:
        parser.error("--redcube-norm-sha256 requires --redcube.")
    if options.checkpoint_step not in valid_checkpoints:
        parser.error("The chosen checkpoint step is unavailable for this inference mode.")
    if options.transport_config is not None and options.transport == "existing":
        parser.error("--transport-config requires a managed AutoDL route.")
    if options.start and not options.dagger and options.transport == "existing":
        parser.error("Normal robot inference requires a managed AutoDL route. "
                     "The existing route is available for no-hardware probes and latency measurements.")
    if options.transport == "jupyter-png" and not options.paperbox and (
        not options.trained_rtc or options.checkpoint_step not in (5000, 11000, 20000, 25000, 26000)
        or options.transport_config is None
    ):
        parser.error("The Jupyter/PNG route requires a pinned reviewed trained RTC deployment at 5,000, 11,000, 20,000, 25,000, or 26,000 steps.")
    if options.dagger and (not options.start or options.checkpoint_step != 5000 or options.arm_handoff):
        parser.error("--dagger requires the original 5,000-step operator trial, without --arm-handoff.")
    if (options.terminal_keys or options.global_keys) and (not options.start or options.dagger):
        parser.error("--terminal-keys and --global-keys require the managed --start mode.")
    if options.preview_pid is not None and (not options.start or options.preview_pid < 1):
        parser.error("--preview-pid requires --start and a positive process ID.")
    if (options.start or options.probe_cloud or options.measure_latency) and not re.fullmatch(
            r"[a-f0-9]{64}", options.checkpoint_sha256 or ""):
        parser.error("A lowercase 64-digit --checkpoint-sha256 is required for cloud probe and start.")
    if options.measure_latency and (options.latency_fixture is None or options.latency_report is None
                                    or options.latency_repeats < 1):
        parser.error("--measure-latency requires a fixture, a report path and positive repeats.")
    if options.measure_latency and options.rtc10 and options.latency_prefixes is None:
        parser.error("RTC latency measurement requires the matching archived model-space prefixes.")
    if (options.gripper_rate_profile == CLOSE45_OPEN30 and not options.trained_rtc
            and options.checkpoint_step not in RTC_CHECKPOINTS):
        parser.error("The close45-open30 J7 profile requires a 5,000- or 30,000-step checkpoint.")

    if options.arm_handoff and options.checkpoint_step != 5000:
        parser.error("The arm handoff candidate uses the 5000-step checkpoint.")
    if options.rtc10 and (options.checkpoint_step not in RTC_CHECKPOINTS
                          or options.gripper_rate_profile != CLOSE45_OPEN30 or options.dagger):
        parser.error("--rtc10 requires the 5,000- or 30,000-step policy, close45-open30, and managed inference.")
    if options.trained_rtc and (options.arm_handoff or options.dagger):
        parser.error("--trained-rtc uses the reviewed operator trajectory without handoff or DAgger.")
    uses_cloud = options.start or options.probe_cloud or options.measure_latency

    def report_route(event):
        print("[pi05-route] " + json.dumps(event, ensure_ascii=False), flush=True)

    if options.transport == "jupyter-png" and uses_cloud:
        from openpi_jupyter_png_transport import managed_jupyter_png

        route_options = {"checkpoint_run": PAPERBOX_RTC_RUN} if options.paperbox else {}
        with managed_jupyter_png(options.checkpoint_step, options.checkpoint_sha256,
                                 config_path=options.transport_config, on_event=report_route, **route_options) as connector:
            _run(options, transport_connector=connector)
    elif options.transport == "ssh-png" and uses_cloud:
        if options.start:
            # Keep the next real trial's upload and return timing observable.
            os.environ.setdefault("OPENPI_PNG_PHASE_TRACE", "1")
        from openpi_ssh_png_transport import managed_transport

        route_options = {}
        if options.trained_rtc:
            route_options["rtc_implementation"] = "trained"
        if options.buttons is not None:
            route_options["checkpoint_run"] = BUTTONS_RUN
        elif options.plush_tissue is not None:
            route_options["checkpoint_run"] = JOINT_RTC_RUN
        elif options.plush:
            route_options["checkpoint_run"] = PLUSH_RTC_RUN
        elif options.redcube:
            route_options["checkpoint_run"] = REDCUBE_RTC_RUN
            os.environ.setdefault("OPENPI_REDCUBE_WIRE_CODEC", "jpegls-green-lossless")
        elif options.cube_color is not None:
            route_options["checkpoint_run"] = CUBE_RTC_RUN
        elif options.paperbox:
            route_options["checkpoint_run"] = paperbox_run(options.checkpoint_step)
        if options.transport_config is not None:
            route_options["config_path"] = options.transport_config.resolve(strict=True)
        open_route = partial(managed_transport, options.checkpoint_step, options.checkpoint_sha256, **route_options)
        with ExitStack() as routes:
            route = routes.enter_context(open_route(options.port, report_route))
            options.port = route.port
            standby_url = None
            if options.redcube:
                backup = routes.enter_context(open_route(0, lambda event: report_route({**event, "route": "standby"})))
                standby_url = f"ws://127.0.0.1:{backup.port}"
            _run(options, standby_url=standby_url)
    else:
        _run(options)


def paperbox_run(checkpoint_step):
    return PAPERBOX30_RTC_RUN if checkpoint_step in PAPERBOX30_RTC_CHECKPOINTS else PAPERBOX_RTC_RUN


def _run(options, *, transport_connector=_connect, standby_url=None):
    if options.button_memory:
        # Scope the verified learned-return handoff to this button client.
        configure_act_runtime()
        local_trials=Path(__file__).resolve().parent/'learned_return'
        sys.path.insert(0,str(local_trials))
        import inference_trials
        if Path(inference_trials.__file__).resolve()!=local_trials/'inference_trials.py':
            raise RuntimeError("Learned return trial supervisor not loaded")
        print("[buttons] policy return enabled; verify endpoint before each new prompt",flush=True)
    profile_path = ARM_HANDOFF_PROFILE if options.arm_handoff else PROFILE
    automatic_tasks = options.plush_tissue == "auto"
    args, report, contract, setup = prepare(
        options.port, options.checkpoint_step, profile_path=profile_path, trained_rtc=options.trained_rtc,
        paperbox=options.paperbox, redcube=options.redcube, cube_color=options.cube_color, plush=options.plush,
        plush_tissue=options.plush_tissue, buttons=options.buttons,
    )
    keys_factory = None
    if options.terminal_keys or options.global_keys:
        from openpi_terminal_keys import GlobalInferenceKeys, TerminalInferenceKeys

        keys_factory = GlobalInferenceKeys if options.global_keys else TerminalInferenceKeys
        begin_key, finish_key = keys_factory.key_labels
        report["stop_behavior"] = report["stop_behavior"].replace("Ctrl+C", begin_key).replace("Ctrl+V", finish_key)

    report["coordinate_contract"] = verify_checkpoint_coordinate_contract(
        options.checkpoint_step, report["joint_directions_in_robot_send_action"], trained_rtc=options.trained_rtc,
        paperbox=options.paperbox, redcube=options.redcube, redcube_norm_sha256=options.redcube_norm_sha256,
        cube=options.cube_color is not None, plush=options.plush, plush_tissue=options.plush_tissue is not None,
        buttons=options.buttons is not None,
    )
    report["checkpoint_tree_sha256"] = options.checkpoint_sha256
    if options.rtc10:
        report["rtc_guidance"] = RTC_GUIDANCE
    if options.trained_rtc:
        checkpoint_run = TRAINED_RTC_RUN
        if options.buttons is not None:
            checkpoint_run = BUTTONS_RUN
        elif options.plush_tissue is not None:
            checkpoint_run = JOINT_RTC_RUN
        elif options.plush:
            checkpoint_run = PLUSH_RTC_RUN
        elif options.redcube:
            checkpoint_run = REDCUBE_RTC_RUN
        elif options.cube_color is not None:
            checkpoint_run = CUBE_RTC_RUN
        elif options.paperbox:
            checkpoint_run = paperbox_run(options.checkpoint_step)
        report.update(rtc_implementation="trained", rtc_max_delay=TRAINED_RTC_MAX_DELAY,
                      rtc_prior_admission_wait_max_ms=1000 * TRAINED_RTC_ADMISSION_WAIT_S,
                      rtc_pending_prefix_validation=True, checkpoint_run=checkpoint_run)
    processing = read_json(profile_path)["action_processing"]
    original_rate = processing["native_gripper_speed_deg_s"]
    report["gripper_rate_profile"] = {
        "name": options.gripper_rate_profile,
        "opening_deg_s": original_rate,
        "closing_deg_s": original_rate,
    }
    if options.gripper_rate_profile == CLOSE45_OPEN30:
        if original_rate != OPEN_RATE or processing["action_output_hz"] != OUTPUT_HZ:
            raise ValueError("The J7 candidate requires the recorded 30 deg/s and 60 Hz baseline.")
        report["gripper_rate_profile"].update(
            closing_deg_s=CLOSE_RATE, **verify_installed_gripper_rate(args.backend_root))
    report["deployment_transport"] = options.transport
    if automatic_tasks:
        report["joint_task_sequence"] = {
            "sources": {"plush": "left", "tissue": "right"},
            "prompts": JOINT_PROMPTS,
            "first_if_both_present": "tissue",
            "confirmation": "stable placement in the marked area after the verified return",
        }
    if options.rtc10 or options.trained_rtc:
        report["network_recovery_grace_s"] = RTC_NETWORK_RECOVERY_GRACE_S
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not (options.start or options.probe_cloud or options.measure_latency):
        return

    def report_transport(event):
        if event.get("event") != "openpi_action_reply":
            print("[pi05-transport] " + json.dumps(event, ensure_ascii=False), flush=True)

    transport = OpenPITransport(f"ws://{args.server_address}", checkpoint_step=options.checkpoint_step,
                                checkpoint_sha256=options.checkpoint_sha256, prompt=args.task,
                                connect_timeout_s=options.relay_handshake_timeout,
                                connector=transport_connector,
                                rtc_guidance=RTC_GUIDANCE if options.rtc10 else None,
                                rtc_implementation="trained" if options.trained_rtc else None,
                                paperbox=options.paperbox, redcube=options.redcube, cube=options.cube_color is not None,
                                plush=options.plush, plush_tissue=options.plush_tissue is not None,
                                buttons=options.buttons is not None, allow_prompt_switch=automatic_tasks or options.button_memory,
                                warm_standby=options.redcube and options.transport == "ssh-png",
                                standby_url=standby_url,
                                redcube_norm_sha256=options.redcube_norm_sha256,
                                deployment_transport=options.transport if options.transport == "ssh-png" else None,
                                on_event=report_transport)
    if options.probe_cloud:
        transport.probe()
        return
    if options.measure_latency:
        from openpi_live_latency import measure_latency

        measurement = measure_latency(transport, fixture=options.latency_fixture, prefixes=options.latency_prefixes,
                                      report_path=options.latency_report, repeats=options.latency_repeats)
        print("[pi05-latency] " + json.dumps(measurement["summary"], ensure_ascii=False), flush=True)
        return

    import inference_trials

    rtc_timeline_factory = None
    fault_hold = nullcontext()
    if not options.dagger:
        from openpi_fault_hold import install_openpi_fault_hold

        fault_hold = install_openpi_fault_hold(inference_trials, operator_keys_factory=keys_factory)
    if options.rtc10 or options.trained_rtc:
        from openpi_live_rtc_queue import install_openpi_live_rtc_queue

        rtc_timeline_factory = partial(
            install_openpi_live_rtc_queue,
            trained_max_delay=TRAINED_RTC_MAX_DELAY if options.trained_rtc else None,
        )
    with (transport.install(inference_trials, rtc_timeline_factory=rtc_timeline_factory),
          release_preview_on_start(inference_trials, options.preview_pid), fault_hold):
        import inference_feedback_observer
        import inference_trial_video
        import sensecraft_224_adapter
        from run_act4_native_sensecraft import require_idle_can

        require_idle_can(report["robot_port"])
        report_family = "redcube8_" if options.redcube else ""
        if options.buttons is not None:
            report_family = "buttons_memory_" if options.button_memory else f"buttons_{options.buttons}_"
        elif options.plush_tissue is not None:
            report_family = f"plush_tissue_{options.plush_tissue}_"
        elif options.plush:
            report_family = "plush70_"
        elif options.cube_color is not None:
            report_family = f"cube38_{options.cube_color}_"
        if options.paperbox:
            report_family = "paperbox30_" if options.checkpoint_step in PAPERBOX30_RTC_CHECKPOINTS else "paperbox8_"
        report_name = f"live_{report_family}{options.checkpoint_step}"
        live_reports = PROJECT / "reports" / report_name
        trace_mode = "multi_trial" if options.global_keys else "one_shot"
        trace_tag = f"pi05_{options.checkpoint_step}_operator_{trace_mode}"
        if options.gripper_rate_profile == CLOSE45_OPEN30:
            trace_tag += "_j7_close45_open30"
        if options.arm_handoff:
            trace_tag += "_arm_handoff"
        if options.rtc10:
            trace_tag += "_rtc10"
        if options.trained_rtc:
            trace_tag += "_trained_rtc"
        os.environ.update(
            ACT_TRIAL_VIDEO="1", ACT_INFERENCE_TRIALS_PROFILE=str(profile_path),
            ACT_FEEDBACK_ROOT=str(live_reports / "feedback"),
            ACT_FEEDBACK_MODEL_SHA256=options.checkpoint_sha256,
            WEBUI_RUN_TRACE_TAG=trace_tag,
        )
        inference_feedback_observer.PROJECT_ROOT = PROJECT
        recorder = inference_trial_video.TrialVideoRecorder
        if not options.dagger:
            class FaultTailRecorder(recorder):
                def __init__(self, *args, **kwargs):
                    self._fault_tail_scheduled = False
                    super().__init__(*args, **kwargs)

                def on_record(self, record):
                    super().on_record(record)
                    if (not self._fault_tail_scheduled and record.get("event") in {
                            "openpi_fault_hold_started", "openpi_fault_position_unverified"}):
                        self._fault_tail_scheduled = True
                        # Seal the recording even while the robot owner waits in a fault hold.
                        # Keep the two seconds around and after the control transition.
                        seal = Timer(2.0, self.close)
                        seal.daemon = True
                        seal.start()

            recorder = FaultTailRecorder
        inference_trial_video.TrialVideoRecorder = partial(recorder, root=live_reports / "video")
        with trial_gripper_rate(sensecraft_224_adapter, options.gripper_rate_profile):
            if options.dagger:
                from intervention_native import NativeCorrection

                output = PROJECT / "data/lerobot/local/intervention"
                correction = NativeCorrection(setup, args.task, output)
                sensecraft_224_adapter.run_client(args, report, contract, setup, correction=correction)
            elif options.button_memory:
                from button_sequence import ButtonSequence
                sequence = ButtonSequence(BUTTONS_PROMPTS,repeat=options.repeat_button_groups)
                sensecraft_224_adapter.run_client(args, report, contract, setup, task_sequence=sequence)
            elif automatic_tasks:
                from openpi_joint_task_sequence import JointTaskSequence

                sequence = JointTaskSequence(JOINT_PROMPTS, joint_directions=report["joint_directions_in_robot_send_action"])
                sensecraft_224_adapter.run_client(args, report, contract, setup, task_sequence=sequence)
            else:
                sensecraft_224_adapter.run_client(args, report, contract, setup)


if __name__ == "__main__":
    main()
