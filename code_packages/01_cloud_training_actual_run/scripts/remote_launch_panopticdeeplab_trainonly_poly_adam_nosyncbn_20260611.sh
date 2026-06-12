#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOT="${1:-/root/autodl-tmp/pdl_formal_train_inputs_20260611_221040}"
RUN_ROOT="${2:-/root/autodl-tmp}"
NTFY_URL="${NTFY_URL:-https://ntfy.sh/deeplab2-kitti-step-formal-20260611-trainonly}"

CODE_SRC="${INPUT_ROOT}/deeplab2"
TRAIN_TFRECORD_DIR="${INPUT_ROOT}/kitti_step_train_tfrecords"
INIT_CKPT="${INPUT_ROOT}/panopticdeeplab_initial_weight/resnet50_os32_panoptic_deeplab_cityscapes_crowd_trainfine/ckpt-60000"
CONFIG_REL="configs/kitti/panoptic_deeplab/resnet50_os32_formal_train_poly_adam_nosyncbn_20260611.textproto"
EXPERIMENT_NAME="kitti_step_panoptic_deeplab_r50os32_trainonly_30000_bs32_lr1e5_poly_adam_nosyncbn"
RUN_ID="deeplab2_kitti_step_trainonly_poly_adam_nosyncbn_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"
CODE_PARENT="${RUN_DIR}/code"
CODE_DIR="${CODE_PARENT}/deeplab2"
MODEL_ROOT="${RUN_DIR}/model_dir"
ACTUAL_MODEL_DIR="${MODEL_ROOT}/${EXPERIMENT_NAME}"
LOG_DIR="${RUN_DIR}/logs"
CONFIG_PATH="${RUN_DIR}/config_resolved_trainonly_poly_adam_nosyncbn.textproto"
PREFLIGHT_REPORT="${RUN_DIR}/preflight_report.txt"
INPUT_REMOTE_HASH_TSV="${RUN_DIR}/input_remote_sha256.tsv"
TRAIN_LOG="${LOG_DIR}/train.log"
MONITOR_LOG="${LOG_DIR}/monitor.log"
RESULT_SUMMARY="${RUN_DIR}/training_result_summary.txt"

notify() {
  local msg="$1"
  curl -fsS -d "$msg" "$NTFY_URL" >/dev/null 2>&1 || true
}

find_python() {
  for candidate in \
    /root/miniconda3/envs/deeplab2/bin/python \
    /root/miniconda3/bin/python \
    /opt/conda/bin/python \
    "$(command -v python3 2>/dev/null || true)" \
    "$(command -v python 2>/dev/null || true)"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

PYTHON_BIN="$(find_python)" || {
  echo "ERROR: no usable python found on remote." >&2
  exit 127
}

if [[ -e "${RUN_DIR}" ]]; then
  echo "ERROR: run directory already exists, refusing to overwrite: ${RUN_DIR}" >&2
  exit 1
fi

for path in "${CODE_SRC}" "${TRAIN_TFRECORD_DIR}"; do
  if [[ ! -d "${path}" ]]; then
    echo "ERROR: missing required directory: ${path}" >&2
    exit 1
  fi
done
for path in "${INIT_CKPT}.index" "${INIT_CKPT}.data-00000-of-00001"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: missing required ckpt-60000 component: ${path}" >&2
    exit 1
  fi
done

TRAIN_COUNT="$(find "${TRAIN_TFRECORD_DIR}" -maxdepth 1 -name 'train-*.tfrecord' | wc -l | tr -d ' ')"
VAL_COUNT="$(find "${TRAIN_TFRECORD_DIR}" -maxdepth 1 -name 'val-*.tfrecord' | wc -l | tr -d ' ')"
TEST_COUNT="$(find "${TRAIN_TFRECORD_DIR}" -maxdepth 1 -name 'test-*.tfrecord' | wc -l | tr -d ' ')"
if [[ "${TRAIN_COUNT}" != "10" ]]; then
  echo "ERROR: expected exactly 10 train TFRecord shards, got ${TRAIN_COUNT}" >&2
  exit 1
fi
if [[ "${VAL_COUNT}" != "0" || "${TEST_COUNT}" != "0" ]]; then
  echo "ERROR: this train-only run expects no val/test TFRecords in ${TRAIN_TFRECORD_DIR}; val=${VAL_COUNT}, test=${TEST_COUNT}" >&2
  exit 1
fi

GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
if [[ "${GPU_COUNT}" != "4" ]]; then
  echo "ERROR: expected 4 GPUs, got ${GPU_COUNT}" >&2
  nvidia-smi || true
  exit 1
fi
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -vi '4090' >/dev/null; then
  echo "ERROR: expected every GPU name to contain 4090." >&2
  nvidia-smi --query-gpu=name --format=csv,noheader || true
  exit 1
fi

mkdir -p "${CODE_PARENT}" "${MODEL_ROOT}" "${LOG_DIR}"
cp -a "${CODE_SRC}" "${CODE_PARENT}/"

"${PYTHON_BIN}" - "${CODE_DIR}/${CONFIG_REL}" "${CONFIG_PATH}" "${EXPERIMENT_NAME}" "${INIT_CKPT}" "${TRAIN_TFRECORD_DIR}" <<'PY'
from pathlib import Path
import sys

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
experiment_name = sys.argv[3]
init_ckpt = sys.argv[4]
train_tfrecord_dir = sys.argv[5]

text = src.read_text()
text = text.replace('${EXPERIMENT_NAME}', experiment_name)
text = text.replace('${INIT_CHECKPOINT}', init_ckpt)
text = text.replace('${TRAIN_SET}', f'{train_tfrecord_dir}/train-*.tfrecord')
text = text.replace('${VAL_SET}', f'{train_tfrecord_dir}/VAL_NOT_UPLOADED_FOR_TRAIN_ONLY/*.tfrecord')
dst.write_text(text)
PY

{
  printf 'logical_path\tfile_kind\tsize_bytes\tsha256\n'
  for file in "${INIT_CKPT}.data-00000-of-00001" "${INIT_CKPT}.index"; do
    printf '%s\t%s\t%s\t%s\n' \
      "${file#${INPUT_ROOT}/}" \
      "initial_checkpoint_component" \
      "$(stat -c %s "${file}")" \
      "$(sha256sum "${file}" | awk '{print $1}')"
  done
  for file in "${TRAIN_TFRECORD_DIR}"/train-*.tfrecord; do
    printf '%s\t%s\t%s\t%s\n' \
      "${file#${INPUT_ROOT}/}" \
      "train_tfrecord" \
      "$(stat -c %s "${file}")" \
      "$(sha256sum "${file}" | awk '{print $1}')"
  done
} > "${INPUT_REMOTE_HASH_TSV}"

export PYTHONPATH="${CODE_PARENT}:${PYTHONPATH:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

{
  echo "DeepLab2 formal train-only preflight"
  date -Is
  echo "input_root=${INPUT_ROOT}"
  echo "run_dir=${RUN_DIR}"
  echo "code_src=${CODE_SRC}"
  echo "code_dir=${CODE_DIR}"
  echo "python_bin=${PYTHON_BIN}"
  echo "config_template=${CODE_DIR}/${CONFIG_REL}"
  echo "config_resolved=${CONFIG_PATH}"
  echo "train_tfrecord_dir=${TRAIN_TFRECORD_DIR}"
  echo "initial_checkpoint_prefix=${INIT_CKPT}"
  echo "model_root=${MODEL_ROOT}"
  echo "actual_model_dir=${ACTUAL_MODEL_DIR}"
  echo "train_log=${TRAIN_LOG}"
  echo "monitor_log=${MONITOR_LOG}"
  echo "ntfy_url=${NTFY_URL}"
  echo "input_remote_hash_tsv=${INPUT_REMOTE_HASH_TSV}"
  echo
  echo "GPU summary:"
  nvidia-smi
  echo
  echo "TFRecord counts:"
  echo "train=${TRAIN_COUNT}"
  echo "val=${VAL_COUNT}"
  echo "test=${TEST_COUNT}"
  echo
  echo "Resolved config key lines:"
  grep -nE 'experiment_name|initial_checkpoint|num_checkpoints_to_keep|save_checkpoints_steps|use_sync_batchnorm|learning_policy|base_learning_rate|poly_learning_power|poly_end_learning_rate|optimizer|training_number_of_steps|file_pattern|batch_size' "${CONFIG_PATH}"
  echo
  "${PYTHON_BIN}" - "${CONFIG_PATH}" <<'PY'
from pathlib import Path
from google.protobuf import text_format
from deeplab2 import config_pb2
import tensorflow as tf
import sys

config = config_pb2.ExperimentOptions()
text_format.Parse(Path(sys.argv[1]).read_text(), config)
solver = config.trainer_options.solver_options
print("tensorflow_version", tf.__version__)
print("tf_gpu_count", len(tf.config.list_physical_devices("GPU")))
print("parsed_use_sync_batchnorm", solver.use_sync_batchnorm)
print("parsed_learning_policy", solver.learning_policy)
print("parsed_optimizer", solver.optimizer)
print("parsed_training_number_of_steps", solver.training_number_of_steps)
print("parsed_initial_checkpoint", config.model_options.initial_checkpoint)
print("parsed_train_file_pattern", list(config.train_dataset_options.file_pattern))
print("parsed_eval_file_pattern", list(config.eval_dataset_options.file_pattern))
assert solver.use_sync_batchnorm is False
assert solver.learning_policy == "poly"
assert solver.optimizer == "adam"
assert solver.training_number_of_steps == 30000
assert "ckpt-60000" in config.model_options.initial_checkpoint
assert len(tf.config.list_physical_devices("GPU")) == 4
PY
} > "${PREFLIGHT_REPORT}" 2>&1

cat > "${RUN_DIR}/run_train.sh" <<TRAIN_SH
#!/usr/bin/env bash
set -euo pipefail

NTFY_URL="${NTFY_URL}"
TOTAL_STEPS=30000
DONE_FILE="${RUN_DIR}/TRAIN_DONE"
MONITOR_LOG="${MONITOR_LOG}"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="${CODE_PARENT}:\${PYTHONPATH:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
cd "${CODE_PARENT}"

notify() {
  local msg="\$1"
  curl -fsS -d "\$msg" "\$NTFY_URL" >/dev/null 2>&1 || true
}

latest_checkpoint_step() {
  find "${ACTUAL_MODEL_DIR}" -maxdepth 1 -name 'ckpt-*.index' 2>/dev/null \\
    | sed -E 's|.*/ckpt-([0-9]+)\\.index|\\1|' \\
    | sort -n \\
    | tail -1
}

latest_log_step() {
  if [[ ! -f "${TRAIN_LOG}" ]]; then
    echo 0
    return 0
  fi
  grep -aoE 'step: *[0-9]+' "${TRAIN_LOG}" 2>/dev/null \\
    | grep -aoE '[0-9]+' \\
    | sort -n \\
    | tail -1
}

latest_step() {
  local ckpt_step log_step
  ckpt_step="\$(latest_checkpoint_step || true)"
  log_step="\$(latest_log_step || true)"
  if [[ ! "\${ckpt_step:-0}" =~ ^[0-9]+$ ]]; then
    ckpt_step=0
  fi
  if [[ ! "\${log_step:-0}" =~ ^[0-9]+$ ]]; then
    log_step=0
  fi
  if [[ "\$ckpt_step" -gt "\$log_step" ]]; then
    echo "\$ckpt_step"
  else
    echo "\$log_step"
  fi
}

gpu_summary() {
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \\
    --format=csv,noheader,nounits 2>/dev/null \\
    | tr '\\n' '; '
}

monitor_progress() {
  local start_ts
  start_ts="\$(date +%s)"
  echo "\$(date -Is) monitor_start run_dir=${RUN_DIR}" >> "\$MONITOR_LOG"
  notify "DeepLab2 train-only started: total_steps=\$TOTAL_STEPS, model_dir=${ACTUAL_MODEL_DIR}, log=${TRAIN_LOG}"
  while [[ ! -f "\$DONE_FILE" ]]; do
    sleep 60
    local now elapsed step speed remain gpu msg
    now="\$(date +%s)"
    elapsed=\$((now - start_ts))
    step="\$(latest_step || echo 0)"
    gpu="\$(gpu_summary || true)"
    if [[ "\$step" =~ ^[0-9]+$ && "\$step" -gt 0 ]]; then
      speed="\$(awk -v s="\$step" -v e="\$elapsed" 'BEGIN { if (e > 0) printf "%.4f", s / e; else printf "0.0000" }')"
      remain="\$(awk -v s="\$step" -v e="\$elapsed" -v t="\$TOTAL_STEPS" 'BEGIN { if (s > 0) { r = int((t - s) * e / s); if (r < 0) r = 0; printf "%02dh%02dm%02ds", int(r/3600), int((r%3600)/60), r%60 } else { printf "unknown" } }')"
      msg="DeepLab2 train-only progress: step=\$step/\$TOTAL_STEPS, avg=\$speed steps/s, remaining=\$remain, gpu=[\$gpu], log=${TRAIN_LOG}"
    else
      msg="DeepLab2 train-only progress: waiting for first logged step/checkpoint, elapsed=\${elapsed}s, gpu=[\$gpu], log=${TRAIN_LOG}"
    fi
    echo "\$(date -Is) \$msg" >> "\$MONITOR_LOG"
    notify "\$msg"
  done
}

monitor_progress &
MONITOR_PID=\$!

set +e
"${PYTHON_BIN}" deeplab2/trainer/train.py \\
  --mode=train \\
  --num_gpus=4 \\
  --config_file="${CONFIG_PATH}" \\
  --model_dir="${MODEL_ROOT}" \\
  2>&1 | tee "${TRAIN_LOG}"
TRAIN_EXIT=\${PIPESTATUS[0]}
set -e

touch "\$DONE_FILE"
wait "\$MONITOR_PID" 2>/dev/null || true

{
  echo "DeepLab2 formal train-only result"
  date -Is
  echo "exit_code=\${TRAIN_EXIT}"
  echo "run_dir=${RUN_DIR}"
  echo "config_resolved=${CONFIG_PATH}"
  echo "initial_checkpoint_prefix=${INIT_CKPT}"
  echo "train_tfrecord_dir=${TRAIN_TFRECORD_DIR}"
  echo "model_dir=${ACTUAL_MODEL_DIR}"
  echo "train_log=${TRAIN_LOG}"
  echo "monitor_log=${MONITOR_LOG}"
  echo "ntfy_url=${NTFY_URL}"
  echo "preflight_report=${PREFLIGHT_REPORT}"
  echo "input_remote_hash_tsv=${INPUT_REMOTE_HASH_TSV}"
  echo
  echo "latest checkpoint prefixes:"
  find "${ACTUAL_MODEL_DIR}" -maxdepth 1 -name 'ckpt-*.index' 2>/dev/null \\
    | sed 's/\\.index$//' \\
    | sed -E 's/.*ckpt-([0-9]+)$/\\1 &/' \\
    | sort -n \\
    | tail -5 \\
    | cut -d' ' -f2-
} > "${RESULT_SUMMARY}"

if [[ "\$TRAIN_EXIT" -eq 0 ]]; then
  notify "DeepLab2 train-only finished: exit=0, summary=${RESULT_SUMMARY}, model_dir=${ACTUAL_MODEL_DIR}"
else
  notify "DeepLab2 train-only stopped: exit=\$TRAIN_EXIT, log=${TRAIN_LOG}, summary=${RESULT_SUMMARY}"
fi

exit "\${TRAIN_EXIT}"
TRAIN_SH
chmod +x "${RUN_DIR}/run_train.sh"

echo "${RUN_DIR}" > "${RUN_ROOT}/latest_panopticdeeplab_formal_trainonly_run_dir.txt"

if command -v screen >/dev/null 2>&1; then
  screen -dmS panopticdeeplab_trainonly bash "${RUN_DIR}/run_train.sh"
  LAUNCH_METHOD="screen"
else
  nohup bash "${RUN_DIR}/run_train.sh" > "${LOG_DIR}/nohup_launcher.log" 2>&1 &
  LAUNCH_METHOD="nohup"
fi

{
  echo "DeepLab2 formal train-only launch summary"
  date -Is
  echo "launch_method=${LAUNCH_METHOD}"
  echo "input_root=${INPUT_ROOT}"
  echo "run_dir=${RUN_DIR}"
  echo "config_resolved=${CONFIG_PATH}"
  echo "initial_checkpoint_prefix=${INIT_CKPT}"
  echo "train_tfrecord_dir=${TRAIN_TFRECORD_DIR}"
  echo "model_dir=${ACTUAL_MODEL_DIR}"
  echo "train_log=${TRAIN_LOG}"
  echo "monitor_log=${MONITOR_LOG}"
  echo "ntfy_url=${NTFY_URL}"
  echo "preflight_report=${PREFLIGHT_REPORT}"
  echo "input_remote_hash_tsv=${INPUT_REMOTE_HASH_TSV}"
  echo "result_summary=${RESULT_SUMMARY}"
  echo "latest_run_file=${RUN_ROOT}/latest_panopticdeeplab_formal_trainonly_run_dir.txt"
} > "${RUN_DIR}/launch_summary.txt"

notify "DeepLab2 train-only launch created: method=${LAUNCH_METHOD}, run_dir=${RUN_DIR}, train_log=${TRAIN_LOG}"

cat "${RUN_DIR}/launch_summary.txt"
