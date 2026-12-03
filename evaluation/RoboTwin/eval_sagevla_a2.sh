#!/usr/bin/env bash

###############################################################################
################################# ENV config ##################################

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-sagevla}"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

###############################################################################

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PRETRAINED_CKPT="${1:-${PRETRAINED_CKPT:-InternRobotics/SageVLA-A2-RoboTwin}}"
TASK_CONFIG="${3:-${TASK_CONFIG:-demo_clean}}"
TASK_IDX="${4:-${TASK_IDX:-44}}"
OUTPUT_PATH="${2:-${OUTPUT_PATH:-outputs/robotwin/sagevla_a2/${TASK_CONFIG}/${TASK_IDX}}}"
ACTION_MODE="${ACTION_MODE:-delta}"
INFER_HORIZON="${INFER_HORIZON:-20}"

if [[ -z "${PRETRAINED_CKPT}" ]]; then
  echo "Usage: bash evaluation/RoboTwin/eval_sagevla_a2.sh <checkpoint> [output_path] [task_config] [task_idx]" >&2
  exit 2
fi

mkdir -p "${OUTPUT_PATH}"

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/third_party/RoboTwin:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd ${REPO_ROOT}/third_party/RoboTwin

python ../../evaluation/RoboTwin/inference_sagevla_a2.py \
  --ckpt-path "${PRETRAINED_CKPT}" \
  --video-dir "${OUTPUT_PATH}" \
  --task-config "${TASK_CONFIG}" \
  --task-idx "${TASK_IDX}" \
  --action-mode "${ACTION_MODE}" \
  --infer-horizon "${INFER_HORIZON}"
