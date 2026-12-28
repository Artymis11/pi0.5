"""Record a human correction after the original SenseCraft policy has quiesced."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import math
from threading import Event, Lock
import time
from uuid import uuid4

from intervention_countdown_voice import CountdownVoice
from intervention_dagger import DAggerPhase, RelativeDAgger
from intervention_live_feedback import CameraFeedback, FollowerFeedback, LeaderFeedback
from intervention_live_owner import SenseCraftLiveOwner
from intervention_native_controls import NativeInterventionControls
from intervention_relative import RelativeTakeover
from openpi_act_bridge import FPS, JOINT_NAMES, JOINTS


PERIOD = 1 / FPS
RATES = (25.0,) * 6 + (30.0,)
FEEDBACK_TOLERANCE = (0.5,) * 6 + (6.0,)
AGE = 0.16
SKEW = 0.09


class NativeCorrection:
    """The operator panel signals intent. The native trial owns the follower."""

    def __init__(self, setup, task, output):
        self._setup = setup
        self._task = task
        self._output = output
        self._resources = ExitStack()
        self._panel = NativeInterventionControls(self._on_key)
        self._lock = Lock()
        self._discard = Event()
        self._stop = None
        self._session = None
        self._phase = "waiting"

    def bind(self, stop):
        self._stop = stop
        try:
            self._voice = self._resources.enter_context(CountdownVoice())
            self._resources.enter_context(self._panel)
        except BaseException:
            self._resources.close()
            raise

    def close(self):
        self._resources.close()

    def _status(self, phase, message):
        with self._lock:
            self._phase = phase
        self._panel.publish(message)

    def policy_started(self):
        self._status("policy", "推理中。按 Space 暂停并倒数 3 秒接管。")

    def waiting_for_continue(self):
        self._status("waiting", "本轮已结束。Ctrl+C 开始下一轮。")

    def fault_hold(self, reason, confirm_release):
        self._status("fault", f"推理已停止。{reason}")
        self._panel.offer_release(confirm_release)

    def _on_key(self, key):
        with self._lock:
            phase, session = self._phase, self._session
            pause = key == "space" and phase == "policy"
            if pause:
                self._phase = "pausing"
                self._discard.clear()
            elif phase in {"pausing", "countdown", "recording", "takeover_retry"}:
                if key == "esc":
                    self._discard.set()
                    if session is not None:
                        session.events.request_command("discard")
                elif key == "space" and phase in {"recording", "takeover_retry"} and session is not None:
                    self._phase = "saving" if phase == "recording" else "pausing"
                    session.events.request_command("advance")
        if pause and not self._stop.request_intervention():
            self._status("policy", "原版推理等待首条动作下发。随后可按 Space 暂停。")

    def _create_recorder(self, stack):
        from lerobot.configs import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        from intervention_lerobot_recorder import ROBOT_TYPE, LeRobotCorrectionRecorder, correction_features

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = f"pi05_intervention_{stamp}_{uuid4().hex[:8]}"
        self._output.mkdir(parents=True, exist_ok=True)
        dataset = LeRobotDataset.create(
            repo_id=f"local/{name}", root=self._output / name, fps=FPS, robot_type=ROBOT_TYPE,
            features=correction_features(), image_writer_threads=2, video_backend="pyav",
            rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        )
        stack.callback(dataset.finalize)
        return LeRobotCorrectionRecorder(dataset, task=self._task, play_sounds=True)

    def run(self, client, stop):
        """Borrow the connected follower after all original writer threads have stopped."""
        from inference_safe_return import _send_native_pose
        from lerobot_teleoperator_rebot_arm_102.config_rebot_arm_102_leader import RebotArm102LeaderConfig
        from motorbridge_smart_servo import FashionStarServo

        robot = client.robot
        bus = robot.bus
        receipt, _ = stop.intervention_receipt
        if self._discard.is_set() or stop.stop_requested.is_set():
            return False
        pose = {joint: math.radians(receipt[key]) for joint, key in zip(JOINTS, JOINT_NAMES, strict=True)}
        self._panel.publish("已停止策略下发，正在保持当前位置。")
        with ExitStack() as stack:
            can_lock = Lock()
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(JOINTS), thread_name_prefix="pi05-dagger-can"))
            follower = FollowerFeedback(robot, can_lock, max_sweep_s=0.060, executor=pool)
            cameras = CameraFeedback(robot.cameras, max_age_s=AGE)
            leader = RebotArm102LeaderConfig(port=self._setup["leader_port"], id=self._setup["leader_id"])
            leader_bus = FashionStarServo(leader.port, baudrate=leader.baudrate)
            stack.callback(leader_bus.close)
            leader_feedback = LeaderFeedback.for_arm102(leader_bus, leader, max_sweep_s=0.065)

            def still_owned():
                return stop.client is client and stop.pause_requested.is_set() and robot.bus is bus

            writer = SenseCraftLiveOwner(
                robot, can_lock=can_lock, follower_feedback=follower, camera_feedback=cameras,
                leader_feedback=leader_feedback, owner_health=still_owned, rates_deg_s=RATES,
                period_s=PERIOD, max_feedback_age_s=AGE, max_write_gap_s=0.10, motion_lease_s=0.13,
                tracking_limit_deg=3.0, settle_tolerance_deg=1.0, gripper_tolerance_deg=6.0,
                settle_s=0.20, feedback_limit_tolerance_deg=FEEDBACK_TOLERANCE, settle_at_measured_pose=True,
            )
            with stop.action_lock:
                applied = _send_native_pose(robot, pose)
                written_at = time.monotonic()
            writer.start(tuple(applied[joint] for joint in JOINTS), last_applied_s=written_at)
            try:
                if not self._await_hold(writer, stop):
                    return False
                recorder = self._create_recorder(stack)
                limits = tuple(robot.config.joint_limits[joint] for joint in JOINTS)
                mapping = tuple(robot.config.joint_directions[joint] for joint in JOINTS)
                relative = RelativeTakeover(mapping, limits, RATES, max_sample_age_s=AGE,
                                           max_anchor_skew_s=SKEW, nominal_period_s=PERIOD,
                                           follow_gripper=True)
                session = RelativeDAgger(writer, relative, None, recorder, max_age_s=AGE, max_skew_s=SKEW,
                                         max_record_gap_s=0.10, announce=self._voice.speak,
                                         cancel_announcement=self._voice.cancel, return_after_save=False,
                                         hold_target=writer.verified_hold_target)
                with self._lock:
                    self._session = session
                try:
                    session.start()
                    return_requested = self._record(session, writer, stop)
                finally:
                    session.stop()
                    with self._lock:
                        self._session = None
                if return_requested:
                    count = recorder.saved_frames
                    message = f"已保存 {count} 帧，正在回零。" if count else "本轮没有有效补采帧，正在回零。"
                    stop.event(event="correction_saved", frames=count, episodes=recorder.saved_episodes)
                    self._status("saving", message)
                return return_requested
            finally:
                writer.stop_after_verified_handoff(still_owned, timeout_s=2.0)

    def _await_hold(self, writer, stop):
        deadline = time.monotonic() + 3.0
        while not (stop.stop_requested.is_set() or self._discard.is_set()):
            if writer.fault_reason:
                raise RuntimeError(writer.fault_reason)
            try:
                follower = writer.follower_sample()
            except RuntimeError:
                pass
            else:
                if writer.position_hold_verified(follower):
                    return True
            if time.monotonic() >= deadline:
                raise RuntimeError("人工接管前未确认从臂保持当前位置。")
            self._discard.wait(PERIOD)
        return False

    def _record(self, session, writer, stop):
        previous = None
        recorded = False
        takeover_requested = False
        while not (stop.stop_requested.is_set() or self._discard.is_set()):
            began = time.monotonic()
            if error := (writer.fault_reason or session.fault_reason):
                raise RuntimeError(error)
            if not takeover_requested and session.ready_for_inference:
                session.events.request_command("advance")
                takeover_requested = True
            session.tick()
            if error := (writer.fault_reason or session.fault_reason):
                raise RuntimeError(error)
            if session.save_completed:
                return True
            if session.events.phase is DAggerPhase.CORRECTING:
                phase = "recording"
                if session.manual_hold_reason:
                    message = f"{session.manual_hold_reason}。Space 保存并回零，Esc 丢弃。"
                elif session.recording_gap is not None:
                    message = "人工控制继续。已保留断帧前的连续片段。Space 保存并回零，Esc 丢弃。"
                else:
                    message = "人工接管录制中。Space 保存并回零，Esc 丢弃。"
                recorded = True
            elif session.countdown_remaining is not None:
                phase, message = "countdown", f"人工接管倒数 {session.countdown_remaining}"
            elif session.takeover_failure is not None:
                phase, message = "takeover_retry", f"{session.takeover_failure}。按 Space 重试接管，Esc 丢弃。"
            elif recorded:
                phase, message = "saving", "保持当前位置，正在保存补采。"
            else:
                phase, message = "pausing", "已暂停，正在准备 3 秒接管。"
            if message != previous:
                self._status(phase, message)
                previous = message
            self._discard.wait(max(0.0, PERIOD - (time.monotonic() - began)))
        return False
