"""纯离线复核。默认只用标准库，传 --pixels 时另查无损 PNG 的解码像素。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "配置/任务.json").read_text(encoding="utf-8"))


def expect(condition, detail):
    if not condition:
        raise ValueError(detail)


def rows(filename):
    with (ROOT / "证据" / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_split():
    dataset = CFG["dataset"]
    episodes = rows("分段.csv")
    totals = {split: {"episodes": 0, "frames": 0} for split in ("train", "val")}
    cursor = 0
    for idx, row in enumerate(episodes):
        # 原始集和派生子集各有一条独立时间线，区间均左闭右开。
        i = {k: int(v) for k, v in row.items() if k not in ("phase", "split")}
        holdout = idx in dataset["heldout_zero_based"]
        expect(i["source_episode"] == idx and row["phase"] == "recording", idx)
        expect(row["split"] == ("val" if holdout else "train"), idx)
        trim = dataset["trim"]
        removed = trim["removed_episode_local_frame_range"][1] if idx == trim["source_episode"] else 0
        expect(i["trim_head"] == removed and i["raw_begin"] == cursor + removed, idx)
        cursor += i["saved_frames"]
        n = i["retained_frames"]
        expect(i["raw_end"] == cursor and cursor - i["raw_begin"] == n, idx)
        expect(i["front_frames"] == i["gripper_frames"] == n, idx)
        total = totals[row["split"]]
        expect(i["split_episode"] == total["episodes"] and i["split_begin"] == total["frames"], idx)
        total["episodes"] += 1
        total["frames"] += n
        expect(i["split_end"] == total["frames"], idx)
    expect(totals == dataset["split"], totals)
    print("正式段、同步裁剪和划分通过", totals)
    return episodes


def check_validation():
    summary = json.loads((ROOT / "证据/留出对照.json").read_text(encoding="utf-8"))
    losses = rows("训练损失.csv")
    tr = CFG["training"]
    logged = [int(r["log_step"]) for r in losses]
    expect(logged == list(range(0, tr["updates"], tr["log_interval"])), "训练日志步序")
    print(f"训练日志末次记录 step={logged[-1]}，loss={losses[-1]['loss']}")
    windows = rows("后缀误差.csv")
    common = None
    rank = []
    expect([c["optimizer_updates"] for c in summary["candidates"]] == tr["snapshot_updates"], "快照列表")
    for c in summary["candidates"]:
        update = c["optimizer_updates"]
        group = [r for r in windows if int(r["update"]) == update]
        indices = [(r["index"], r["previous_index"], r["delay"], r["scored_suffix_actions"]) for r in group]
        if common is None:
            common = indices
        expect(indices == common and len(indices) == summary["rtc_windows"], "快照评估窗口不同")
        n = sum(int(r["scored_suffix_actions"]) for r in group)
        expect(n == summary["valid_suffix_steps"], "后缀总步数")
        mae = [math.fsum(float(r[f"abs_error_sum_j{i}"]) for r in group) / n for i in range(1, 8)]
        for observed, reported in zip(mae, c["conditioned_suffix_mae"], strict=True):
            expect(math.isclose(observed, reported, abs_tol=1e-7), f"后缀 MAE 出入 {update}")
        six = math.fsum(mae[:6]) / 6
        j7 = c["conditioned_j7_closure"]
        p90 = j7["absolute_delay_p90_ms"]
        rank.append((j7["misses"], c["conditioned_j1_reversal"]["excess_p95"],
                     math.inf if p90 is None else p90, six, c["validation_flow_loss"], update))
        print(f"更新 {update:4d}    六轴 MAE {six:.4f}    J7 MAE {mae[6]:.4f}")
    order = [item[-1] for item in sorted(rank)]
    expect(order == summary["selection"]["ranked_optimizer_updates"], "离线排名")
    print("离线排序", order)


def check_block(pixels=False):
    profile = CFG["inference"]
    norm = (ROOT / "配置/norm_stats.json").read_bytes()
    expect(hashlib.sha256(norm).hexdigest() == profile["norm_stats_sha256"], "训练归一化文件")
    case = ROOT / "实机样例"
    chunk = json.loads((case / "动作块.json").read_text(encoding="utf-8"))
    for cam in ("front", "gripper"):
        image = case / f"{cam}.png"
        expect(hashlib.sha256(image.read_bytes()).hexdigest() == chunk["png_file_sha256"][cam], cam)
        if pixels:
            from PIL import Image
            with Image.open(image) as frame:
                expect(frame.size == (224, 224) and frame.mode == "RGB", cam)
                digest = hashlib.sha256(frame.tobytes()).hexdigest()
                expect(digest == chunk["image224_rgb_uint8_sha256"][cam], cam)
    actions = chunk["actions_recorded_targets_deg"]
    expect(len(actions) == profile["action_horizon"] and len(chunk["state_native_motor_deg"]) == 7, "维数")
    expect(all(len(row) == 7 and all(map(math.isfinite, row)) for row in actions), "动作数值")
    start, rtc = chunk["source_step"], chunk["rtc"]
    prefix = rtc["rtc_frozen_prefix_steps"]
    first = start + prefix
    pending = first - 1 - rtc["rtc_committed_through"]
    expect(first == rtc["rtc_first_generated_executable_step"], "新动作起点")
    expect(pending == rtc["rtc_frozen_pending_prefix_steps"] == rtc["rtc_preserved_frozen_pending_steps"],
           "冻结前缀中仍在排队的步数")
    expect(len(actions) - prefix == rtc["rtc_accepted_normalized_steps"], "接纳的动作步数")
    motor_targets = [a * scale for a, scale in zip(actions[prefix], profile["target_to_motor_multipliers"], strict=True)]
    print(f"第 {start} 步的 50 步动作块，保留 {prefix} 步前缀，{first} 起接纳 {len(actions) - prefix} 步")
    print("新后缀首步换算至电机角度，未插值或限速", [round(v, 3) for v in motor_targets])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", action="store_true")
    options = parser.parse_args()
    check_split()
    check_validation()
    check_block(options.pixels)
