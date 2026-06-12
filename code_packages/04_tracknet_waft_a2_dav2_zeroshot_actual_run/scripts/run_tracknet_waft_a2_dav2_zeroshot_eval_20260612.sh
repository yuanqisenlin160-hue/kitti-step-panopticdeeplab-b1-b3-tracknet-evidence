#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EVAL="/home/liurufei/miniconda3/envs/deeplab2/bin/python"
GT_ROOT="$RUN_ROOT/data/KITTI-STEP/panoptic_maps/val"
RAW_ROOT="$RUN_ROOT/raw_predictions"
COMBO="waft_dav2_a2_zero_shot"
REQUESTED_WEIGHT_NAME="waft_dav2_a2-zero_shot-4d51a008.ckpt"
FEATURE_ENCODER="dav2"
TRAINING_ROUTE="zero-shot"

export PYTHONPATH="$RUN_ROOT/code:${PYTHONPATH:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_VISIBLE_DEVICES=""

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/results" "$RUN_ROOT/tracked_predictions"

flow_root="$RUN_ROOT/flow/$COMBO"
flow_count="$(find "$flow_root" -type f -name '*.flow_forward' | wc -l)"
occ_count="$(find "$flow_root" -type f -name '*.occ_forward' | wc -l)"
if [[ "$flow_count" != "2972" || "$occ_count" != "2972" ]]; then
  echo "Unexpected flow/occlusion count for $COMBO: flow=$flow_count occ=$occ_count" >&2
  exit 1
fi

for step in 26000 27000 28000 29000 30000; do
  pred_root="$RAW_ROOT/ckpt_${step}/raw_panoptic"
  pred_count="$(find -L "$pred_root" -type f -name '*.png' | wc -l)"
  if [[ "$pred_count" != "2981" ]]; then
    echo "Unexpected raw panoptic count for ckpt_$step: $pred_count" >&2
    exit 1
  fi
  tracked_root="$RUN_ROOT/tracked_predictions/${COMBO}/ckpt_${step}"
  json_path="$RUN_ROOT/results/${COMBO}_ckpt_${step}_full_metrics.json"
  tsv_path="$RUN_ROOT/results/${COMBO}_ckpt_${step}_summary.tsv"
  log_path="$RUN_ROOT/logs/eval_${COMBO}_ckpt_${step}.log"
  {
    echo "TrackNet WAFT A2-dav2-zeroshot evaluation started at $(date -Is)"
    echo "combo=$COMBO"
    echo "requested_weight_name=$REQUESTED_WEIGHT_NAME"
    echo "feature_encoder=$FEATURE_ENCODER"
    echo "training_route=$TRAINING_ROUTE"
    echo "checkpoint_step=$step"
    echo "occlusion_mode=actual_forward_backward_consistency"
    echo "flow_direction=forward"
    echo "flow_shape_policy=resize_to_prediction"
    echo "gt_root=$GT_ROOT"
    echo "pred_root=$pred_root"
    echo "flow_root=$flow_root"
    echo "tracked_root=$tracked_root"
    echo "json_path=$json_path"
    echo "tsv_path=$tsv_path"
    "$PYTHON_EVAL" "$RUN_ROOT/scripts/evaluate_tracknet_waft_multi_a2_yesocc.py" \
      --combo="$COMBO" \
      --requested-weight-name="$REQUESTED_WEIGHT_NAME" \
      --feature-encoder="$FEATURE_ENCODER" \
      --training-route="$TRAINING_ROUTE" \
      --checkpoint-step="$step" \
      --gt-root="$GT_ROOT" \
      --pred-root="$pred_root" \
      --flow-root="$flow_root" \
      --tracked-output-root="$tracked_root" \
      --output-json="$json_path" \
      --output-tsv="$tsv_path" \
      --dataset=kitti_step \
      --flow-shape-policy=resize_to_prediction
    echo "TrackNet WAFT A2-dav2-zeroshot evaluation finished at $(date -Is)"
  } >"$log_path" 2>&1
done

"$PYTHON_EVAL" "$RUN_ROOT/scripts/parse_tracknet_waft_a2_dav2_zeroshot_results_20260612.py" \
  > "$RUN_ROOT/logs/parse_tracknet_waft_a2_dav2_zeroshot_results.log" 2>&1
cat "$RUN_ROOT/logs/parse_tracknet_waft_a2_dav2_zeroshot_results.log"
