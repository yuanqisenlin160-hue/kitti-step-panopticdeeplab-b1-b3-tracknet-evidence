#!/usr/bin/env bash
set -euo pipefail

B3_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/liurufei/miniconda3/envs/deeplab2/bin/python"
GT_ROOT="$B3_ROOT/data/KITTI-STEP/panoptic_maps/val"

export PYTHONPATH="$B3_ROOT/code:${PYTHONPATH:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

for combo in raft_chairs_large raft_things_large raft_small_small; do
  case "$combo" in
    raft_chairs_large)
      model_kind="large"
      weight_name="raft-chairs.pth"
      ;;
    raft_things_large)
      model_kind="large"
      weight_name="raft-things.pth"
      ;;
    raft_small_small)
      model_kind="small"
      weight_name="raft-small.pth"
      ;;
    *)
      echo "Unknown combo: $combo" >&2
      exit 1
      ;;
  esac
  if [[ "$weight_name" == "raft-sintel.pth" || "$weight_name" == "raft-kitti.pth" ]]; then
    echo "Forbidden RAFT weight: $weight_name" >&2
    exit 1
  fi
  if [[ "$model_kind" == "small" && "$weight_name" != "raft-small.pth" ]]; then
    echo "Illegal small RAFT combination: $weight_name" >&2
    exit 1
  fi
  if [[ "$model_kind" == "large" && "$weight_name" != "raft-chairs.pth" && "$weight_name" != "raft-things.pth" ]]; then
    echo "Illegal large RAFT combination: $weight_name" >&2
    exit 1
  fi

  flow_root="$B3_ROOT/flow/$combo"
  flow_count="$(find "$flow_root" -type f -name '*.flow_forward' | wc -l)"
  occ_count="$(find "$flow_root" -type f -name '*.occ_forward' | wc -l)"
  if [[ "$flow_count" != "2972" || "$occ_count" != "2972" ]]; then
    echo "Unexpected flow/occlusion count for $combo: flow=$flow_count occ=$occ_count" >&2
    exit 1
  fi

  for step in 26000 27000 28000 29000 30000; do
    pred_root="$B3_ROOT/raw_predictions/ckpt_${step}/raw_panoptic"
    raw_count="$(find -L "$pred_root" -type f -name '*.png' | wc -l)"
    if [[ "$raw_count" != "2981" ]]; then
      echo "Unexpected raw PNG count for ckpt_$step: $raw_count" >&2
      exit 1
    fi
    tracked_root="$B3_ROOT/tracked_predictions/${combo}/ckpt_${step}"
    json_path="$B3_ROOT/results/${combo}_ckpt_${step}_full_metrics.json"
    tsv_path="$B3_ROOT/results/${combo}_ckpt_${step}_summary.tsv"
    log_path="$B3_ROOT/logs/eval_${combo}_ckpt_${step}.log"
    {
      echo "B3 RAFT evaluation started at $(date -Is)"
      echo "combo=$combo"
      echo "model_kind=$model_kind"
      echo "weight_name=$weight_name"
      echo "checkpoint_step=$step"
      echo "gt_root=$GT_ROOT"
      echo "pred_root=$pred_root"
      echo "flow_root=$flow_root"
      echo "tracked_root=$tracked_root"
      echo "json_path=$json_path"
      echo "tsv_path=$tsv_path"
      "$PYTHON_BIN" "$B3_ROOT/scripts/evaluate_b3_raft_sq19_b1aq_20260612.py" \
        --combo="$combo" \
        --gt-root="$GT_ROOT" \
        --pred-root="$pred_root" \
        --flow-root="$flow_root" \
        --tracked-output-root="$tracked_root" \
        --output-json="$json_path" \
        --output-tsv="$tsv_path" \
        --dataset=kitti_step
      echo "B3 RAFT evaluation finished at $(date -Is)"
    } >"$log_path" 2>&1
  done
done
