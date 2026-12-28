"""Portable extraction of the December 3 training and December 5 holdout commands.

The caller provides an isolated, patched OpenPI checkout, package environment,
private datasets, snapshots and platform safeguards. This module has no cloud API.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1]
CORE = MODULE.parent / "公共源码" / "autodl"
DATASET = "lerobot_20261203_four_objects_phase_verified"


def plan(recipe=HERE):
    raw = json.loads((recipe / "training_plan.json").read_bytes())
    count = math.ceil(raw["train_window_starts"] * raw["target_epochs"] / raw["batch_size"])
    if raw["optimizer_updates"] != count or count != 18303 or raw["batch_size"] != 32:
        raise ValueError("Expected the original four-object training plan")
    return count, raw["batch_size"]


def build(mode, repo, project, dataset, snapshots, base_params, run_root):
    steps, batch = plan()
    trial = json.loads((MODULE / "evidence/trial.json").read_bytes())
    name = trial["service"]["checkpoint_run"]
    env = dict(
        OPENPI_PROJECT=str(project),
        OPENPI_RUN_ROOT=str(run_root),
        OPENPI_DATA_HOME=str(project / "cache/openpi"),
        OPENPI_BASE_PARAMS=str(base_params),
        OPENPI_ASSETS_ROOT=str(run_root / "assets"),
        HF_LEROBOT_HOME=str(dataset),
        OPENPI_VIDEO_BACKEND="pyav",
        OPENPI_TRAIN_RTC_MAX_DELAY="24",
        OPENPI_SCHEDULE_STEPS=str(steps),
        OPENPI_DISABLE_EMA="1",
        OPENPI_TRAIN_RTC_SKIP_FULL_REPLAY="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        WANDB_MODE="disabled",
        PYTHONPATH=os.pathsep.join(map(str, [CORE, repo / "src", repo / "packages/openpi-client/src"])),
        JAX_PLATFORMS="cuda",
    )
    if mode == "train":
        env.update(OPENPI_PEAK_LR="5e-5", OPENPI_WARMUP_STEPS="100", OPENPI_DECAY_LR="2.5e-6",
                   OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB="3", XLA_PYTHON_CLIENT_MEM_FRACTION="0.96",
                   OPENPI_TRAIN_STEPS=str(steps), OPENPI_WEIGHTS_ONLY_INTERIM="1",
                   OPENPI_TRAINING_SNAPSHOTS="auto", OPENPI_SNAPSHOT_ROOT=str(snapshots))
        command = [sys.executable, "-B", str(CORE / "b601rs_openpi.py")]
        return env, [command + ["train", str(repo), "--exp-name", name, "--batch-size", str(batch),
                                "--num-train-steps", str(steps), "--fsdp-devices", "2",
                                "--save-interval", "1000", "--log-interval", "10"]]
    if mode == "preflight":
        env.update(JAX_PLATFORMS="cpu", OPENPI_PEAK_LR="5e-5", OPENPI_WARMUP_STEPS="100")
        return env, [[sys.executable, "-B", str(CORE / "b601rs_openpi.py"), "preflight", str(repo)]]

    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    commands, reports = [], []
    for step in (8000, 10000, 13000, 1000, 3000, 5000):
        report = run_root / f"holdout_{step}.json"
        reports.append(str(report))
        commands.append([sys.executable, "-B", str(CORE / "verify_trained_openpi.py"),
                         str(snapshots / str(step)), str(report), "--trained-rtc",
                         "--imitation-metrics-only", "--stride", "48"])
    commands.append([sys.executable, "-B", str(CORE / "compare_training_rtc_checkpoints.py"),
                     str(run_root / "validation_candidates.json"), *reports])
    return env, commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "train", "score"])
    parser.add_argument("--execute", action="store_true", help="Run in an independently prepared environment")
    args = parser.parse_args()

    def external(key):
        if args.execute:
            return Path(os.environ[key]).expanduser().resolve(strict=True)
        return Path(f"<{key}>")

    repo = external("OPENPI_REPO")
    project = external("OPENPI_PROJECT")
    dataset = external("PI05_DATA") / DATASET
    run_root = external("PI05_BUILD") / args.mode
    base = external("OPENPI_BASE_PARAMS") if args.mode != "score" else Path("unused")
    snapshots = external("OPENPI_SNAPSHOT_ROOT") if args.mode != "preflight" else Path("unused")
    env, commands = build(args.mode, repo, project, dataset, snapshots, base, run_root)
    if not args.execute:
        print(json.dumps({"environment": env, "argv": commands}, ensure_ascii=False, indent=2))
        return

    from hashlib import sha256

    if not (dataset / "local/pi05_b601rs_train/meta/info.json").is_file():
        raise FileNotFoundError(dataset)
    identity = json.loads((MODULE / "evidence/trial.json").read_bytes())["service"]
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != identity["openpi_revision"]:
        raise ValueError("Wrong OpenPI checkout")
    patches = ["openpi_train_rtc_gemma.patch"]
    if args.mode != "score":
        patches.append("openpi_train_save_exact.patch")
    for name in patches:
        # Confirm the prepared checkout already includes the required changes.
        subprocess.run(["git", "-C", str(repo), "apply", "--reverse", "--check", str(CORE / name)], check=True)
    if args.mode == "score":
        for cmd in commands[:-1]:
            checkpoint = Path(cmd[3])
            snapshot = json.loads((checkpoint / "snapshot.json").read_bytes())
            stats = checkpoint / "assets/local/pi05_b601rs_train/norm_stats.json"
            if (snapshot["optimizer_updates"] != int(checkpoint.name)
                    or json.loads(stats.read_bytes()) != json.loads((HERE / "norm_stats.json").read_bytes())):
                raise ValueError(f"Unexpected checkpoint {checkpoint.name}")
    expected = json.loads((HERE / "handoff_audit.json").read_bytes())["train_only_norm_sha256"]
    if sha256((HERE / "norm_stats.json").read_bytes()).hexdigest() != expected:
        raise ValueError("Normalization checksum changed")
    run_root.mkdir(exist_ok=False)
    normdir = run_root / "assets/pi05_b601rs_full/local/pi05_b601rs_train"
    normdir.mkdir(parents=True)
    shutil.copyfile(HERE / "norm_stats.json", normdir / "norm_stats.json")
    for command in commands:
        subprocess.run(command, env={**os.environ, **env}, check=True)


if __name__ == "__main__":
    main()
