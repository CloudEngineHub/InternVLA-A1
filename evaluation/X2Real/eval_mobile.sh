#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
X2REAL_SIM_CONDA_ENV="${X2REAL_SIM_CONDA_ENV:-manaenv}"

if [[ -n "${X2REAL_SIM_PYTHON:-}" ]]; then
  SIM_PYTHON="${X2REAL_SIM_PYTHON}"
elif [[ -x "${CONDA_ROOT}/envs/${X2REAL_SIM_CONDA_ENV}/bin/python" ]]; then
  SIM_PYTHON="${CONDA_ROOT}/envs/${X2REAL_SIM_CONDA_ENV}/bin/python"
else
  SIM_PYTHON="$(command -v python3 || command -v python)"
fi

if [[ -z "${X2REAL_ROOT:-}" ]]; then
  if [[ -d "${REPO_ROOT}/third_party/x2real/manaenv" ]]; then
    X2REAL_ROOT="${REPO_ROOT}/third_party/x2real"
  elif [[ -d "${REPO_ROOT}/../x2real/manaenv" ]]; then
    X2REAL_ROOT="$(cd "${REPO_ROOT}/../x2real" && pwd)"
  else
    echo "ERROR: Set X2REAL_ROOT=/path/to/x2real (requires upstream X-Square-Robot/x2real >= 4b89127)." >&2
    exit 2
  fi
fi

_has_policy_config=0
_has_timeout=0
for _arg in "$@"; do
  case "${_arg}" in
    --policy-config|--policy-config=*) _has_policy_config=1 ;;
    --timeout-s|--timeout-s=*|--max-steps|--max-steps=*) _has_timeout=1 ;;
  esac
done
if (( ! _has_policy_config )); then
  set -- --policy-config "${HERE}/mobile_eef_policy.yaml" "$@"
fi
if (( ! _has_timeout )); then
  # Match X2Real Table 2 ID time budget (90s = 2,700 steps at 30 Hz).
  set -- --timeout-s 90 "$@"
fi
unset _has_policy_config _has_timeout _arg

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export PYTHONPATH="${X2REAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${X2REAL_ROOT}"
exec "${SIM_PYTHON}" manaenv/scripts/x2real_eval.py --num-parallel-envs 1 --enable_cameras "$@"
