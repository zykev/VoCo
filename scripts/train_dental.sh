#!/usr/bin/env bash

# usage:
# CUDA_VISIBLE_DEVICES=0,1 ./baselines/VoCo/scripts/train_dental.sh

set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/.datasets/intraoral}"
if [[ ! -d "$DATA_ROOT" && -d "$ROOT/.datasets/intraoral1" ]]; then DATA_ROOT="$ROOT/.datasets/intraoral1"; fi
SPLIT_JSON="${SPLIT_JSON:-$DATA_ROOT/train_test_seed0_test0p2_no_odontify.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
IFS=',' read -ra DEVICES <<< "$CUDA_VISIBLE_DEVICES"

# 4x4 base crops preserve the original VoCo spatial assignment task.
# A 448 canvas yields 112px cells, resized to 128px before the encoder.
# Evaluating the 16 cells produces a 16x16 stitched feature grid.
CANVAS_SIZE="${CANVAS_SIZE:-448}"
GRID="${GRID:-4}"
CROP_SIZE="${CROP_SIZE:-128}"
QUERIES="${QUERIES:-2}"

cd "$HERE"
torchrun --nproc_per_node="${#DEVICES[@]}" --master_port="${MASTER_PORT:-29511}" dental_train.py \
  --data_root "$DATA_ROOT" --split_json "$SPLIT_JSON" \
  --canvas_size "$CANVAS_SIZE" --grid "$GRID" --crop_size "$CROP_SIZE" \
  --queries "$QUERIES" \
  --output_dir "${OUTPUT_DIR:-$HERE/exp/voco_dental_no_odontify}" "$@"
