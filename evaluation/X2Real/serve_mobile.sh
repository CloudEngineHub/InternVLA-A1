#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-sagevla}"

if [[ -n "${X2REAL_MODEL_PYTHON:-}" ]]; then
  MODEL_PYTHON="${X2REAL_MODEL_PYTHON}"
elif [[ -x "${CONDA_ROOT}/envs/${CONDA_ENV}/bin/python" ]]; then
  MODEL_PYTHON="${CONDA_ROOT}/envs/${CONDA_ENV}/bin/python"
else
  MODEL_PYTHON="$(command -v python3 || command -v python)"
fi

export X2REAL_CHECKPOINT="${X2REAL_CHECKPOINT:-InternRobotics/SageVLA-A2-X2Real-Mobile}"
export X2REAL_ATTN_IMPLEMENTATION="${X2REAL_ATTN_IMPLEMENTATION:-sdpa}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${MODEL_PYTHON}" -m evaluation.X2Real.mobile_server \
  --checkpoint "${X2REAL_CHECKPOINT}" \
  --device "${X2REAL_DEVICE:-cuda:0}" \
  --host "${X2REAL_HOST:-127.0.0.1}" \
  --port "${X2REAL_PORT:-8002}" \
  "$@"
