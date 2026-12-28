"""Check or start ACT4 with the previously verified SenseCraft trial controls."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


HISTORY_SOURCE_STEP = 30500
HISTORY_STEP = 5000
HISTORY_BASE_WEIGHTS = "fc4e5dc3de493ff4680504997778114061bebcaeb61d399f8e8d638b752e776b"
HISTORY_WEIGHTS = "624e7baa0da8b4af8a0ef83d44b363c6aba377f8bc6a10818b0e8e7338dfa184"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require_idle_can(port):
    import ctypes

    # This installation maps can0 to PCAN_USBBUS1. Query the adapter without
    # initializing a second CAN connection or sending motor commands.
    if port != "can0":
        raise ValueError("The saved-pose ACT4 setup expects the existing can0 adapter.")
    channel = 0x51  # PCAN_USBBUS1
    condition_parameter = 0x0D  # PCAN_CHANNEL_CONDITION
    available = 0x01  # PCAN_CHANNEL_AVAILABLE
    read_condition = ctypes.WinDLL("PCANBasic.dll").CAN_GetValue
    read_condition.argtypes = (ctypes.c_ushort, ctypes.c_ubyte, ctypes.c_void_p, ctypes.c_uint)
    read_condition.restype = ctypes.c_uint
    condition = ctypes.c_uint()
    result = read_condition(
        channel, condition_parameter, ctypes.byref(condition), ctypes.sizeof(condition),
    )
    if result != 0 or condition.value != available:
        raise RuntimeError(f"can0 is not free for a new client (PCAN status {result:#x}/{condition.value:#x}).")


def prepare(*, arm165_once=False, arm165_te001_once=False, arm165_te001_manual=False, arm165_manual=False,
            low8000=False, history5000=False, low8000_fused=False):
    if (history5000 or low8000_fused) and not arm165_manual:
        raise ValueError("The selected checkpoint requires the operator-controlled arm165 profile.")
    if low8000 and not (arm165_manual or arm165_te001_manual):
        raise ValueError("Low8000 requires a manual arm165 profile.")
    if sum((low8000, history5000, low8000_fused)) > 1:
        raise ValueError("Select one ACT4 checkpoint.")
    project = Path(__file__).resolve().parents[1]
    app_data = Path(os.environ["LOCALAPPDATA"]) / "SenseCraft Robotics"
    runtime = app_data / "r/5ad85c44a9f98176"
    backend = (app_data / "product-store/blobs"
               / "645ca8d6ca04a3c48a5dce7b0d141e15d6555d7e2ad7f70c17ce725268ee9948/expanded")
    data_root = Path(read_json(app_data / "data-location.json")["data_root"]).resolve(strict=True)
    if data_root != project.parents[1] / "SenseCraft_原厂数据":
        raise ValueError("SenseCraft is not using the migrated local ACT data.")
    overlay = project / "sensecraft_runtime_overlay/py313"
    sys.path[:0] = [str(overlay.resolve(strict=True)), str(backend.resolve(strict=True))]

    from backend.state import StateRepository
    from inference_trials import load_profile, load_zero, robot_identity, valid_capture_request
    from sensecraft_224_adapter import preflight

    repo = StateRepository(data_root)
    active = repo.load_active_project_id()
    setup = repo.load_project_setup(active)
    if active != "proj_REPLACE_LOCAL" or not setup or not setup.get("completed"):
        raise ValueError("Select the existing ACT project with completed setup in SenseCraft.")
    recording_path = data_root / "projects" / active / "recordings/rec_REPLACE_LOCAL/state.json"
    recording = read_json(recording_path)
    recorded_setup = recording["setup"]
    config_fields = ("robot_type", "robot_port", "robot_id", "fps", "camera_wrist_role")
    camera_fields = tuple(
        f"camera_{role}_{field}"
        for role in ("front", "wrist")
        for field in ("index", "width", "height", "fps")
    )
    if any(setup.get(key) != recorded_setup.get(key) for key in config_fields + camera_fields):
        raise ValueError("Current SenseCraft setup differs from the recorded ACT4 configuration.")

    run = project / "autodl/runs/act4_224_scratch_20261109"
    if history5000:
        artifacts = run / "inference_history5000"
        model = run / "arm_history_act/candidate_checkpoint/pretrained_model"
        expected_step = HISTORY_STEP
        checkpoint_identity = "30500_history5000"
    elif low8000 or low8000_fused:
        artifacts = run / "inference_low8000"
        model = (run / "failure_review_20261110/lr_cloud_round_20261110/audit_assets"
                 / "chosen_low8000/checkpoints/008000/pretrained_model")
        expected_step = 8000
        checkpoint_identity = "low8000_fused" if low8000_fused else "low8000"
    else:
        artifacts = run / "inference_030500"
        model = run / "act4_raw_early_stop_20261118_80k_best/pretrained_model"
        expected_step = 30500
        checkpoint_identity = "030500"
    link = read_json(artifacts / "connection.json")
    if link["step"] != expected_step:
        raise ValueError(f"The ACT4 link must identify the selected {expected_step:,}-step checkpoint.")
    if history5000:
        history = read_json(model / "history_state_contract.json")
        if (link["source_weight_sha256"] != HISTORY_WEIGHTS or link["source_step"] != HISTORY_SOURCE_STEP
                or history["source_weights_sha256"] != HISTORY_BASE_WEIGHTS
                or history["source_step"] != HISTORY_SOURCE_STEP or history["history_frames"] != 6
                or history["history_seconds_at_30hz"] != 0.2 or history["axis_count"] != 6):
            raise ValueError("History ACT4 requires the verified 30,500 + 5,000 checkpoint and six-frame state contract.")
    if (low8000 or low8000_fused) and link["source_weight_sha256"] != (
            "763d3fa46c33888b1ebbcc865fa2840cedd9a07233c769a1a3b28ed85e1c0dd2"):
        raise ValueError("The link differs from the verified low-learning-rate checkpoint.")
    with (model / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != link["source_weight_sha256"]:
            raise ValueError("Local ACT4 weights differ from the AutoDL checkpoint record.")
    args = SimpleNamespace(
        backend_root=backend,
        recording_state=recording_path,
        contract_model_path=model,
        remote_model_path=link["serving_path"],
        server_address=link["loopback"],
        task=recording["task_text"],
        actions_per_chunk=50,
        chunk_size_threshold=0.5,
        aggregate_fn_name="weighted_average",
        history_observation=history5000,
    )
    if low8000_fused:
        profile_path = run / "inference_low8000_fused/trials_profile_arm165_manual.json"
    elif arm165_manual:
        profile_path = artifacts / "trials_profile_arm165_manual.json"
    elif arm165_te001_manual:
        profile_path = artifacts / "trials_profile_arm165_te001_manual.json"
    elif arm165_te001_once:
        profile_path = artifacts / "trials_profile_arm165_te001_once.json"
    elif arm165_once:
        profile_path = artifacts / "trials_profile_arm165_once.json"
    else:
        profile_path = artifacts / "trials_profile.json"
    calibration = data_root / "calibration/lerobot/robots" / setup["robot_type"]
    report, contract, recorded_setup = preflight(
        args, runtime_root=runtime, calibration_dir=calibration, trial_profile_path=profile_path,
    )
    profile = load_profile(profile_path)
    if arm165_manual:
        processing = dict(profile.get("action_processing", {}))
        if low8000_fused:
            processing.pop("shoulder_elbow_reversal_guard", None)
            processing.pop("stale_overlap_reversal_rate_cap", None)
        if (profile.get("operator_controlled") is not True
                or processing != {"arm_transition_rate_deg_s": 165, "temporal_ensemble_coeff": None}):
            raise ValueError("Manual A requires operator start/stop and the 165 degree/s arm transition.")
    if history5000 and (profile["max_trials"] is not None or not profile.get("require_continue_after_return")):
        raise ValueError("History ACT4 requires unlimited trials with a fresh Ctrl+C after return.")
    if low8000_fused:
        policy_state = read_json(model / "config.json")["input_features"]["observation.state"]
        if (policy_state["shape"] != [7] or profile["max_trials"] is not None
                or not all(profile.get(flag) for flag in ("require_continue_after_return",
                               "session_start_reference", "park_gripper_after_return"))):
            raise ValueError("Fused ACT4 requires seven policy inputs, session-pose home, one gripper close "
                             "and a fresh Ctrl+C for each new trial.")
    if arm165_once and (profile["max_trials"] != 1 or profile.get("action_processing") != {
            "arm_transition_rate_deg_s": 165, "temporal_ensemble_coeff": None}):
        raise ValueError("The single-trial profile must select only the 165 degree/s arm transition.")
    if arm165_te001_once and (profile["max_trials"] != 1 or profile.get("action_processing") != {
            "arm_transition_rate_deg_s": 165, "temporal_ensemble_coeff": .01, "temporal_ensemble_scope": "arm6"}):
        raise ValueError("The B profile requires one trial, the 165 degree/s transition and arm-only TE 0.01.")
    if arm165_te001_manual and (profile.get("operator_controlled") is not True or profile.get("action_processing") != {
            "arm_transition_rate_deg_s": 165, "temporal_ensemble_coeff": .01, "temporal_ensemble_scope": "arm6"}):
        raise ValueError("Manual B requires operator start/stop, 165 degree/s arms and arm-only TE 0.01.")
    if not profile["enabled"] or not profile["manual_advance"] or valid_capture_request(profile):
        raise ValueError("ACT4 requires the saved-pose trial profile without zero recapture.")
    zero = load_zero(profile, robot_identity(report))
    report.update(
        checkpoint_step=link["step"],
        checkpoint_identity=checkpoint_identity,
        model_weights_sha256=link["source_weight_sha256"],
        saved_zero_verified=True,
        saved_zero_source=zero["source"],
        retry_hotkey="Ctrl+C",
        finish_hotkey="Ctrl+V",
    )
    if history5000:
        report.update(base_checkpoint_step=HISTORY_SOURCE_STEP, extra_optimizer_updates=HISTORY_STEP,
                      live_history_feedback_verified=True,
                      live_history_scope="Read-only 30 Hz six-axis original SDK qualification; "
                      "trial startup additionally checks live sample timing before the policy runs.",
                      live_history_lookback_s=0.2)
    if low8000_fused:
        report.update(state_input_width=7, live_history_feedback_verified=True,
                      live_history_lookback_s=0.2, session_start_feedback_local_only=True,
                      live_history_scope="Six-axis read-only startup stability check; "
                      "cloud observations carry the original seven current joint positions.")
    return args, report, contract, recorded_setup, profile_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--low8000", action="store_true",
                            help="Select the low-learning-rate 8,000-step checkpoint for manual A or B trials.")
    checkpoint.add_argument("--low8000-fused", action="store_true",
                            help="Use low8000 with session-pose home and local first-frame stability verification.")
    checkpoint.add_argument("--history5000", action="store_true",
                            help="Select the 30,500 + 5,000 history checkpoint for operator-controlled trials.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm165-once", action="store_true",
                        help="Run a single trial with the six-axis 165-degree/second linear transition.")
    mode.add_argument("--arm165-te001-once", action="store_true",
                      help="Run a single 165 degree/s trial with only the six arm axes temporally ensembled.")
    mode.add_argument("--arm165-te001-manual", action="store_true", help="Wait for operator keys; no timer or trial limit.")
    mode.add_argument("--arm165-manual", action="store_true",
                      help="Operator-controlled A trials with the 165 degree/s transition and temporal ensemble off.")
    args = parser.parse_args()
    client_args, report, contract, setup, trial_profile = prepare(arm165_once=args.arm165_once,
                                                                 arm165_te001_once=args.arm165_te001_once,
                                                                 arm165_te001_manual=args.arm165_te001_manual,
                                                                 arm165_manual=args.arm165_manual,
                                                                 low8000=args.low8000, history5000=args.history5000,
                                                                 low8000_fused=args.low8000_fused)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.start:
        from sensecraft_224_adapter import run_client

        require_idle_can(report["robot_port"])
        os.environ["ACT_TRIAL_VIDEO"] = "1"
        os.environ["ACT_INFERENCE_TRIALS_PROFILE"] = str(trial_profile)
        os.environ["ACT_FEEDBACK_ROOT"] = str(trial_profile.parent / "feedback")
        os.environ["WEBUI_RUN_TRACE_TAG"] = "act4_030500_arm165_once" if args.arm165_once else "act4_030500_saved_zero"
        if args.arm165_te001_once:
            os.environ["WEBUI_RUN_TRACE_TAG"] = "act4_030500_arm165_te001_once"
        if args.arm165_te001_manual:
            os.environ["WEBUI_RUN_TRACE_TAG"] = f"act4_{report['checkpoint_identity']}_arm165_te001_manual"
        if args.arm165_manual:
            os.environ["WEBUI_RUN_TRACE_TAG"] = f"act4_{report['checkpoint_identity']}_arm165_manual"
        # The restored client checks cloud episode support before connecting hardware
        # and owns both hotkeys and its stdin stop for the full lifetime of the run.
        run_client(client_args, report, contract, setup)


if __name__ == "__main__":
    main()
