#!/usr/bin/env bash
set -euo pipefail

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/liurufei/miniconda3/envs/deeplab2/bin/python"
GT_ROOT="$EVAL_ROOT/gt_from_official_archive/kitti-step/panoptic_maps/val"

export PYTHONPATH="$EVAL_ROOT/code:${PYTHONPATH:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

for step in 26000 27000 28000 29000 30000; do
  pred_root="$EVAL_ROOT/raw_predictions/ckpt_${step}/raw_panoptic"
  tracked_root="$EVAL_ROOT/tracked_predictions/ckpt_${step}"
  json_path="$EVAL_ROOT/results/b1_ioutracker_ckpt_${step}_full_metrics.json"
  tsv_path="$EVAL_ROOT/results/b1_ioutracker_ckpt_${step}_summary.tsv"
  log_path="$EVAL_ROOT/logs/ioutracker_ckpt_${step}.log"
  {
    echo "B1 no-optical-flow IoUTracker 19-class STQ eval checkpoint $step started at $(date -Is)"
    echo "gt_root=$GT_ROOT"
    echo "pred_root=$pred_root"
    echo "tracked_root=$tracked_root"
    echo "json_path=$json_path"
    echo "tsv_path=$tsv_path"
    "$PYTHON_BIN" "$EVAL_ROOT/scripts/evaluate_ioutracker_19class_from_02.py" \
      --gt-root="$GT_ROOT" \
      --pred-root="$pred_root" \
      --tracked-output-root="$tracked_root" \
      --output-json="$json_path" \
      --output-tsv="$tsv_path" \
      --dataset=kitti_step
    echo "B1 no-optical-flow IoUTracker 19-class STQ eval checkpoint $step finished at $(date -Is)"
  } >"$log_path" 2>&1
done
