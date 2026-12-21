#!/usr/bin/env bash

# VoCo 牙科 SSL 预训练 —— no-odontify 病例级 split
#（与 mae / swin-mae / simclrv2 / dinov2 的 no_odontify 脚本对齐）
#
# usage:
#   CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./baselines/VoCo/scripts/train_dental.sh
#   CUDA_VISIBLE_DEVICES=2,3 ./baselines/VoCo/scripts/train_dental.sh --batch_size 4
#
# 训练时长对齐：默认 50 epochs（其它 baseline 同为 50 epoch）。
#   steps/epoch = floor(train_records / (batch_size * NUM_GPUS))（drop_last）
#   num_steps   = 50 * steps/epoch，由 dental_train.py 的 --epochs 自动换算。
# 仍然可以按步数训练（覆盖 --epochs）：
#   ./scripts/train_dental.sh --num_steps 100000 --warmup_steps 5000
#
# batch size：每个 record 会展开成 queries(2) + grid*grid(16) = 18 张 128x128 crop，
# 显存占用远大于单图 baseline。实测（448 canvas / 128 crop / feature_size 48 / AMP，
# 24GB 卡）：
#   bs=2 -> 3.4GB/卡    bs=4 -> 6.2GB/卡    bs=8 -> 11.6GB/卡
#   bs=16 无 checkpointing -> OOM
#   bs=16 + --use_checkpoint -> 9.9GB/卡（慢约 1.3x，换更大全局 batch）
# 因此默认 --batch_size 8（无需重计算）；需要更大全局 batch 时：
#   ./scripts/train_dental.sh --batch_size 16 --use_checkpoint
#
# checkpoint：与 mae / swin-mae 一致，每 SAVE_EPOCHS(默认 10) 个 epoch 存一份带编号的文件，
# 不做覆盖写。50 epoch 下产出 checkpoint-10/20/30/40/50.pth（目录里同时有同号的
# teacher-10/.../teacher-50.pth）。compare 会自动取编号最大的一份。
#   SAVE_EPOCHS=5 ./scripts/train_dental.sh      # 改成每 5 epoch 存一次
#
# 可覆盖环境变量:
#   DATA_ROOT / SPLIT_JSON / OUTPUT_DIR / MASTER_PORT / OMP_NUM_THREADS / SAVE_EPOCHS
#   CUDA_VISIBLE_DEVICES  默认 2,3,4,5,6,7（与其它 baseline 脚本一致）

set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/.datasets/intraoral}"
if [[ ! -d "$DATA_ROOT" && -d "$ROOT/.datasets/intraoral1" ]]; then DATA_ROOT="$ROOT/.datasets/intraoral1"; fi
SPLIT_JSON="${SPLIT_JSON:-$DATA_ROOT/train_test_seed0_test0p2_own_aidc_metadent.json}"
# 兼容其它 baseline 脚本的 GPUS="2 3 4" 写法
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${GPUS:-}" ]; then
  CUDA_VISIBLE_DEVICES="$(printf '%s' "$GPUS" | tr ' ' ',')"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# 分隔符 '' / ',' / ';' / 空格都接受（与 swin-mae / dinov2 脚本一致）
read -ra DEVICES <<< "$(printf '%s' "$CUDA_VISIBLE_DEVICES" | tr ',;' '  ')"
if [ "${#DEVICES[@]}" -eq 0 ]; then
  echo "[train_dental] ERROR: CUDA_VISIBLE_DEVICES 为空" >&2
  exit 1
fi

# 与其它 baseline 对齐的训练时长与 batch（新 split 约 1.6x 样本量，30 ep 等价旧 split 50 ep 步数）
EPOCHS="${EPOCHS:-30}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CATEGORIES="${CATEGORIES:-full,tooth,sextant,group}"
SAVE_EPOCHS="${SAVE_EPOCHS:-10}"

# 4x4 base crops preserve the original VoCo spatial assignment task.
# A 448 canvas yields 112px cells, resized to 128px before the encoder.
# Evaluating the 16 cells produces a 16x16 stitched feature grid.
CANVAS_SIZE="${CANVAS_SIZE:-448}"
GRID="${GRID:-4}"
CROP_SIZE="${CROP_SIZE:-128}"
QUERIES="${QUERIES:-2}"

cd "$HERE"
echo "[train_dental] GPUS=${CUDA_VISIBLE_DEVICES} NUM_GPUS=${#DEVICES[@]} batch/gpu=${BATCH_SIZE} epochs=${EPOCHS} categories=${CATEGORIES}"
torchrun --nproc_per_node="${#DEVICES[@]}" --master_port="${MASTER_PORT:-29511}" dental_train.py \
  --data_root "$DATA_ROOT" --split_json "$SPLIT_JSON" \
  --canvas_size "$CANVAS_SIZE" --grid "$GRID" --crop_size "$CROP_SIZE" \
  --queries "$QUERIES" \
  --categories "$CATEGORIES" \
  --batch_size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --warmup_epochs "$WARMUP_EPOCHS" \
  --save_epochs "$SAVE_EPOCHS" \
  --output_dir "${OUTPUT_DIR:-$HERE/exp/voco_dental_own_aidc_metadent}" "$@"
