#!/usr/bin/env bash
# Control-plane logic omitted. Requires the private phase-verified dataset,
# pinned OpenPI checkout (both patches applied), base params and output roots.
set -euo pipefail
: "${OPENPI_PROJECT:?}" "${OPENPI_DATA_HOME:?}" "${OPENPI_BASE_PARAMS:?}" "${HF_LEROBOT_HOME:?}"
: "${OPENPI_ASSETS_ROOT:?}" "${OPENPI_RUN_ROOT:?}" "${OPENPI_SNAPSHOT_ROOT:?}" "${OPENPI_REPO:?}" "${MEM_NORM:?}"
input="$(cd -- "$(dirname -- "$0")/../../../../公共源码/autodl" && pwd)"
python="${PYTHON:-python3}"
repo="$OPENPI_REPO"
run=pi05_b601rs_buttons_20261213_fullfsdp_b32
updates=8810
batch=32
export PYTHONPATH="$input:$repo/src:$repo/packages/openpi-client/src:${PYTHONPATH:-}"
export OPENPI_VIDEO_BACKEND=pyav OPENPI_TRAIN_RTC_MAX_DELAY=24
export OPENPI_PEAK_LR=5e-5 OPENPI_WARMUP_STEPS=100 OPENPI_DISABLE_EMA=1
export OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB=3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.96
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OPENPI_TRAIN_RTC_SKIP_FULL_REPLAY=1 OPENPI_SCHEDULE_STEPS="$updates"
normdir="$OPENPI_ASSETS_ROOT/pi05_b601rs_full/local/pi05_b601rs_train"
mkdir -p "$normdir"
test "$(sha256sum "$MEM_NORM" | cut -d' ' -f1)" = e5bc5edde24ab1adab5403216e878be1b225720023bdee3c93a413933b79e1eb
cp -n -- "$MEM_NORM" "$normdir/norm_stats.json"
cmp "$MEM_NORM" "$normdir/norm_stats.json"
trainer=( "$python" -B "$input/b601rs_openpi.py" )
JAX_PLATFORMS=cpu "${trainer[@]}" preflight "$repo"
export OPENPI_TRAIN_STEPS="$updates" OPENPI_WEIGHTS_ONLY_INTERIM=1
export OPENPI_TRAINING_SNAPSHOTS=auto JAX_PLATFORMS=cuda
"${trainer[@]}" train "$repo" --exp-name "$run" --batch-size "$batch" \
    --num-train-steps "$updates" --fsdp-devices 2 --save-interval 1000 --log-interval 10
