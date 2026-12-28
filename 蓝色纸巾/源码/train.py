"""从本次的训练配置还原 OpenPI 参数。默认只打印参数，执行需已有离线环境和外部资产。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from check_bundle import CFG, ROOT, expect


def recipe():
    tr = CFG["training"]
    env = {
        "OPENPI_TRAIN_STEPS": tr["updates"],
        "OPENPI_SCHEDULE_STEPS": tr["schedule_steps"],
        "OPENPI_WARMUP_STEPS": tr["warmup_steps"],
        "OPENPI_PEAK_LR": tr["peak_lr"],
        "OPENPI_DECAY_LR": tr["decay_lr"],
        "OPENPI_DISABLE_EMA": 0,
        "OPENPI_TRAIN_RTC_MAX_DELAY": tr["rtc_prefix_steps_inclusive"][1],
        "OPENPI_TRAINING_SNAPSHOTS": ",".join(map(str, tr["snapshot_updates"])),
        "OPENPI_WEIGHTS_ONLY_INTERIM": 1,
        "OPENPI_VIDEO_BACKEND": "pyav",
        "OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB": 6,
        "WANDB_MODE": "disabled",
        "HF_HUB_OFFLINE": 1,
        "HF_DATASETS_OFFLINE": 1,
        "XLA_PYTHON_CLIENT_MEM_FRACTION": 0.90,
    }
    args = [
        "--exp-name", CFG["inference"]["checkpoint_run"], "--batch-size", tr["global_batch"],
        "--num-train-steps", tr["updates"], "--fsdp-devices", tr["fsdp_devices"],
        "--log-interval", tr["log_interval"], "--save-interval", tr["save_interval"],
        "--keep-period", tr["updates"],
    ]
    return {key: str(value) for key, value in env.items()}, list(map(str, args))


def launch(options):
    params, args = recipe()
    if options.mode == "plan":
        print(json.dumps({"environment": params, "arguments": args}, indent=2))
        return
    if None in (options.openpi, options.dataset, options.base_params, options.output):
        raise SystemExit("请指定 --openpi、--dataset、--base-params 和全新的 --output")
    repo, data, base = [p.resolve(strict=True) for p in (options.openpi, options.dataset, options.base_params)]
    shared = options.shared.resolve(strict=True) / "autodl"
    entry = ROOT / "源码/b601rs_openpi.py"
    expect((shared / "openpi_train_rtc.py").is_file() and (shared / "openpi_checkpoint_snapshots.py").is_file(),
           "缺少公共 RTC 或快照实现")
    expect("(step + 1) % config.save_interval" in (repo / "scripts/train.py").read_text(encoding="utf-8"),
           "OpenPI 的快照步序补丁尚未应用")
    required_sha = CFG["inference"]["norm_stats_sha256"]
    norm = (ROOT / "配置/norm_stats.json").read_bytes()
    expect(hashlib.sha256(norm).hexdigest() == required_sha, "归一化文件指纹不匹配")
    manifest = data / "conversion_manifest.json"
    digest = (ROOT / "证据/来源.sha256").read_text(encoding="utf-8").splitlines()[0].split()[0]
    expect(hashlib.sha256(manifest.read_bytes()).hexdigest() == digest, "仅适用于本次阶段核验版清单")
    out = options.output.resolve()
    expect(not any(out.is_relative_to(folder) for folder in (data, base, repo, ROOT)), "请单独指定输出目录")
    out.mkdir(parents=True, exist_ok=False)
    norm_dir = out / "assets" / CFG["training"]["config"] / "local/pi05_b601rs_train"
    norm_dir.mkdir(parents=True)
    (norm_dir / "norm_stats.json").write_bytes(norm)
    # 避免继承其他试验的 RTC / 断点续训 / 快照策略。
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENPI_")}
    env.update(params)
    env.update(OPENPI_PROJECT=str(out), OPENPI_RUN_ROOT=str(out), OPENPI_ASSETS_ROOT=str(out / "assets"),
               OPENPI_BASE_PARAMS=str(base), OPENPI_SNAPSHOT_ROOT=str(out / "inference_snapshots" /
                   CFG["inference"]["checkpoint_run"]), HF_LEROBOT_HOME=str(data),
               OPENPI_DATA_HOME=str(out / "cache"),
               PYTHONPATH=os.pathsep.join(map(str, [entry.parent, shared, repo / "src",
                                                   repo / "packages/openpi-client/src"])))
    subprocess.run([sys.executable, str(entry), "preflight", str(repo)], cwd=repo,
                   env={**env, "JAX_PLATFORMS": "cpu"}, check=True)
    if options.mode == "train":
        subprocess.run([sys.executable, str(entry), "train", str(repo), *args], cwd=repo,
                       env={**env, "JAX_PLATFORMS": "cuda"}, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "preflight", "train"], default="plan", nargs="?")
    parser.add_argument("--openpi", type=Path)
    parser.add_argument("--shared", type=Path, default=ROOT.parent / "公共源码")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--base-params", type=Path)
    parser.add_argument("--output", type=Path)
    launch(parser.parse_args())
