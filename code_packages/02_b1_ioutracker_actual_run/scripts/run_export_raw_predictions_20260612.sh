#!/usr/bin/env bash
set -euo pipefail

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/liurufei/miniconda3/envs/deeplab2/bin/python"
DEEPLAB_ENV="/home/liurufei/miniconda3/envs/deeplab2"

export PYTHONPATH="$EVAL_ROOT/code:${PYTHONPATH:-}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export LD_LIBRARY_PATH="$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/cublas/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/cudnn/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/cuda_runtime/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/cufft/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/curand/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/cusolver/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/cusparse/lib:$DEEPLAB_ENV/lib/python3.8/site-packages/nvidia/nccl/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda-11.6/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"

for step in 26000 27000 28000 29000 30000; do
  config_path="$EVAL_ROOT/configs/b1_ioutracker_export_ckpt_${step}.textproto"
  model_root="$EVAL_ROOT/eval_model_roots/ckpt_${step}"
  log_path="$EVAL_ROOT/logs/export_raw_ckpt_${step}.log"
  raw_panoptic_dir="$EVAL_ROOT/raw_predictions/ckpt_${step}/raw_panoptic"
  if [ -d "$raw_panoptic_dir" ]; then
    existing_count="$(find "$raw_panoptic_dir" -type f -name '*.png' | wc -l)"
  else
    existing_count=0
  fi
  if [ "$existing_count" -eq 2981 ]; then
    {
      echo "B1 raw panoptic export checkpoint $step skipped at $(date -Is)"
      echo "reason=raw_panoptic_png_count_already_2981"
      echo "raw_output_dir=$EVAL_ROOT/raw_predictions/ckpt_${step}"
    } >>"$log_path"
    continue
  fi
  {
    echo "B1 raw panoptic export checkpoint $step started at $(date -Is)"
    echo "config_path=$config_path"
    echo "model_root=$model_root"
    echo "raw_output_dir=$EVAL_ROOT/raw_predictions/ckpt_${step}"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    "$PYTHON_BIN" "$EVAL_ROOT/code/deeplab2/trainer/train.py" \
      --mode=eval \
      --num_gpus=1 \
      --config_file="$config_path" \
      --model_dir="$model_root"
    echo "B1 raw panoptic export checkpoint $step finished at $(date -Is)"
  } >"$log_path" 2>&1
done
