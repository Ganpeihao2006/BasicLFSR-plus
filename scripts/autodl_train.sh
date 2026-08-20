#!/usr/bin/env bash
# FlatLight training wrapper for AutoDL.
# Usage: bash scripts/autodl_train.sh <MODEL> <ANGRES> <SCALE> <EPOCH> <BATCH> [amp]
#   MODEL in {EPIT_SSR, EPIT_LIIF, SparseEPIT_M2O}
#   Last arg "amp" enables mixed precision.
set -euo pipefail

MODEL="${1:-EPIT_SSR}"
ANGRES="${2:-5}"
SCALE="${3:-2}"
EPOCH="${4:-80}"
BATCH="${5:-2}"
USE_AMP="${6:-}"
DEVICE="${DEVICE:-cuda:0}"
WORKERS="${WORKERS:-8}"

AMP_FLAG=()
if [ "$USE_AMP" = "amp" ]; then
  AMP_FLAG=(--use_amp)
fi

if [ "$MODEL" = "EPIT_LIIF" ]; then
  python scripts/train_SSR_LIIF_3x3_scale2.py \
    --angRes "$ANGRES" --scale_factor "$SCALE" --batch_size "$BATCH" \
    --epoch "$EPOCH" --device "$DEVICE" --num_workers "$WORKERS" "${AMP_FLAG[@]}"
elif [ "$MODEL" = "SparseEPIT_M2O" ]; then
  python train_SSR_M2O.py \
    --angRes "$ANGRES" --scale_factor "$SCALE" --batch_size "$BATCH" \
    --epoch "$EPOCH" --device "$DEVICE" --num_workers "$WORKERS" "${AMP_FLAG[@]}"
else
  python train_SSR.py \
    --angRes "$ANGRES" --scale_factor "$SCALE" --batch_size "$BATCH" \
    --epoch "$EPOCH" --device "$DEVICE" --num_workers "$WORKERS" "${AMP_FLAG[@]}"
fi
