"""Offline verification of the four-object split, snapshot choice and recorded RTC sample."""

from collections import Counter
from csv import DictReader
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / "reports/four_objects_20261203"
EVIDENCE = ROOT / "evidence"
SHARED = ROOT.parent / "公共源码"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_data(trial):
    plan = read(RECIPE / "training_plan.json")
    handoff = read(RECIPE / "handoff_audit.json")
    sizes = Counter()
    starts = Counter()
    samples = {"train": Counter(), "val": Counter()}
    seen = set()
    with (EVIDENCE / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        for row in DictReader(stream):
            key = row["recording_alias"], int(row["source_episode"])
            require(key not in seen and row["phase"] == "recording", f"Duplicate or invalid phase {key}")
            seen.add(key)
            subset = row["split"]
            frames = int(row["frames"])
            require(frames > 0 and int(row["start"]) == starts[subset], "Frame gap")
            require(row["episode"] == str(sizes[subset]), "Episode index gap")
            require(int(row["end_exclusive"]) - starts[subset] == frames, "Wrong end frame")
            require(int(row["saved_frames"]) - int(row["trim_start_frames"]) == frames, "Trim mismatch")
            samples[subset][trial["prompts"][row["object"]]] += 1
            sizes[subset] += 1
            starts[subset] += frames
    require(samples == plan["episode_counts"] == handoff["episode_counts"], "Object split changed")
    require(starts == handoff["frames"] and sizes == {"train": 124, "val": 33}, "Wrong sizes")
    require(starts["train"] == plan["train_window_starts"], "Invalid window count")
    require(math.ceil(starts["train"] * plan["target_epochs"] / plan["batch_size"])
            == plan["optimizer_updates"] == 18303, "Invalid training schedule")
    require(len({k[0] for k in seen}) == handoff["matched_recording_logs"], "Source count changed")
    train = RECIPE / "norm_stats.json"
    live = RECIPE / "checkpoint_10000_norm_stats.json"
    require(sha256(train.read_bytes()).hexdigest() == handoff["train_only_norm_sha256"], "Train hash")
    require(sha256(live.read_bytes()).hexdigest() == trial["service"]["norm_stats_sha256"], "Live hash")
    require(read(train) == read(live), "Normalization values differ")
    print("训练 124 集 / 97,616 帧，留出 33 集 / 26,229 帧，两份归一化统计数值一致。")


def check_selection(trial):
    report = read(EVIDENCE / "validation.json")
    candidates = report["candidates"]
    sys.path.insert(0, str(SHARED / "autodl"))
    from compare_training_rtc_checkpoints import select_candidate

    # Only a label is needed by the original ranking function. No model is opened.
    ranked = select_candidate([dict(c, checkpoint=str(c["optimizer_updates"])) for c in candidates])
    require(ranked["ranked_optimizer_updates"] == report["selection"]["ranked_optimizer_updates"],
            "Checkpoint ranking changed")
    best = ranked["optimizer_updates"]
    require(best == trial["snapshot"]["optimizer_updates"] == trial["service"]["checkpoint_step"]
            == trial["snapshot"]["orbax_step"] + 1 == 10000, "Wrong selected snapshot")
    print("步数   J7 漏闭   J1 反向超额 P95   六轴 MAE")
    for row in candidates:
        close = row["conditioned_j7_closure"]
        mae = math.fsum(row["conditioned_suffix_mae"][:6]) / 6
        print(f'{row["optimizer_updates"]:5}   {close["misses"]}/{close["windows"]}       '
              f'{row["conditioned_j1_reversal"]["excess_p95"]:.5f}          {mae:.4f}')
    print(f"离线排序首位为 {best:,} 步，与真机握手一致。")


def check_live(trial):
    sample = read(EVIDENCE / "prediction_example.json")
    pred = sample["predictions"]
    meta = trial["service"]
    require(len(pred) == meta["action_horizon"] == 50, "Wrong horizon")
    require(all(len(row) == meta["action_dim"] == 7 and all(map(math.isfinite, row)) for row in pred),
            "Wrong shape or non-finite targets")
    require(sum(trial["rtc_modes"].values()) == trial["prediction_chunks"] == trial["accepted_chunks"],
            "Missing action chunks")
    require(sum(trial["frozen_prefix_lengths"].values()) == trial["rtc_modes"]["trained"], "RTC tally")
    require(all(0 <= int(d) <= meta["rtc_max_delay"] for d in trial["frozen_prefix_lengths"]), "RTC delay")
    require(all(row["shape"] == [50, 7] for row in read(EVIDENCE / "smoke.json")["held_out"]), "Smoke shape")
    print(f'样例源步 {sample["source_step"]}，动作 50 × 7，冻结前缀 {sample["frozen_prefix_steps"]} 步。')
    print("仅复核归档数据，没有连接真机、加载权重或推断抓取成功率。")


if __name__ == "__main__":
    trial = read(EVIDENCE / "trial.json")
    check_data(trial)
    check_selection(trial)
    check_live(trial)
