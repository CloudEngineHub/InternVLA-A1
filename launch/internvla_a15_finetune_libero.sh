#!/usr/bin/env bash
set -euo pipefail

###############################################################################
################################# ENV config ##################################

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${CONDA_ENV:-sagevla}"

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

if [[ -n "${WANDB_TOKEN:-}" ]]; then
    wandb login "${WANDB_TOKEN}"
fi

###############################################################################

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export MASTER_PORT=${MASTER_PORT:-6379}
echo "MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}"

PROC_PER_NODE="${PROC_PER_NODE:-2}"
NODE_COUNT="${NODE_COUNT:-1}"
NODE_RANK="${NODE_RANK:-0}"
NUM_PROCESSES=$((NODE_COUNT * PROC_PER_NODE))

# Uncomment the following NCCL flags when encountering NCCL hangs, silent stalls,
# or unstable behavior in multi-GPU / distributed training
# export NCCL_P2P_DISABLE=1
# export NCCL_SHM_DISABLE=1
# export NCCL_ASYNC_ERROR_HANDLING=1
# export TORCH_NCCL_BLOCKING_WAIT=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export WANDB_MODE=offline
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# export CUDA_LAUNCH_BLOCKING=1
# export TORCH_DISTRIBUTED_DEBUG=DETAIL


###############################################################################
############################## TRAINING config ################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
echo "SCRIPT_DIR = ${SCRIPT_DIR}"
echo "PROJ_ROOT  = ${PROJ_ROOT}"

cd ${PROJ_ROOT}

# 1. policy config
# Match the local A1.5 checkpoint config.json: type=internvla_a1_5.
POLICY="internvla_a1_5"
# Local pretrain checkpoint with config.json / train_config.json / stats.json.
PRETRAINED_PATH="InternRobotics/InternVLA-A1.5-base"
# Official Qwen3.5-2B; A1.5 adds FAST action tokens at runtime.
# The old expanded Qwen3.5-2B-Action path is still compatible.
VLM_MODEL_PATH="${VLM_MODEL_PATH:-Qwen/Qwen3.5-2B}"

# 2. dataset config
# Discovers the four LIBERO subsets under data/libero/ that ship with meta/ +
# videos/ (libero_{10,goal,object,spatial}_no_noops_1.0.0_lerobot).
DATASET_REPO_ID="$(
  find -L "data/libero" -mindepth 1 -maxdepth 1 -type d -name "libero_*_no_noops*_lerobot" 2>/dev/null \
  | while read -r d; do
        if [[ -d "$d/meta" && -d "$d/videos" ]]; then
            echo "${d#data/}"
        fi
    done \
  | sort -u \
  | tr '\n' ' ' | xargs
)"
echo "DATASET_REPO_ID=${DATASET_REPO_ID}"

ACTION_TYPE=abs           # libero is already EE-delta + binary gripper.
USE_EXTERNAL_STATS=false  # each libero subset ships its own meta/stats.json.

# Idempotent robot_type patch: rewrite each subset's info.json so it carries its
# OWN robot_type (libero_10 / libero_goal / libero_object / libero_spatial).
# Sharing a single "libero" robot_type would make per-subset stats collide, and
# only the last subset's stats would survive in the aggregated stats.json.
if [ "${NODE_RANK}" = "0" ]; then
    for repo in ${DATASET_REPO_ID}; do
        info_json="data/${repo}/meta/info.json"
        subset_robot_type="$(basename "${repo}")"
        subset_robot_type="${subset_robot_type%%_no_noops*}"
        if [ -f "${info_json}" ]; then
            python -c "
import json
p = '${info_json}'
target = '${subset_robot_type}'
with open(p) as f:
    d = json.load(f)
if d.get('robot_type') != target:
    d['robot_type'] = target
    with open(p, 'w') as f:
        json.dump(d, f, indent=4)
    print(f'[info-patch] robot_type -> {target} in {p}')
else:
    print(f'[info-patch] already {target} in {p}')
"
        else
            echo "[info-patch] WARNING: ${info_json} not found"
        fi
    done
fi

# 3. output configs
BASE_OUTPUT_DIR="outputs/${POLICY}"
PRETRAINED_DETAIL="a15_pretrain" # Only used to make the output name clear.
JOB_NAME="$(date +'%Y_%m_%d_%H_%M_%S')-${POLICY}-libero-${ACTION_TYPE}-${PRETRAINED_DETAIL}-finetune"
OUTPUT_DIR="${BASE_OUTPUT_DIR}/${JOB_NAME}"


ARGS=(
    # ---- Accelerate / distributed ----
    --multi_gpu
    --num_processes="${NUM_PROCESSES}"
    --num_machines="${NODE_COUNT}"
    --machine_rank="${NODE_RANK}"
    --main_process_ip="${MASTER_ADDR}"
    --main_process_port="${MASTER_PORT}"
    # NOTE: We route through this wrapper so that when running fully offline
    # (HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1) with transformers>=5, the
    # FAST action tokenizer loads from a local FS path instead of the
    # 'physical-intelligence/fast' HF repo id. transformers otherwise fails
    # inside AutoProcessor.from_pretrained because it tries cached_file(...,
    # 'config.json') and the FAST repo has no config.json. The wrapper is a
    # no-op if ${HF_HOME}/hub/physical-intelligence/fast/tokenizer.json is
    # missing, so online / properly-cached setups behave identically.
    src/lerobot/scripts/lerobot_train.py

    # ---- Output ----
    --output_dir="${OUTPUT_DIR}"             # Checkpoints and logs.
    --num_workers=8
    --job_name="${JOB_NAME}"

    # ---- Policy ----
    --policy.type=${POLICY}
    --policy.repo_id=lerobot_lab/${POLICY}
    --policy.pretrained_path=${PRETRAINED_PATH} # A1.5 pretrain checkpoint path.
    --policy.push_to_hub=false
    --policy.gradient_checkpointing=false     # Save memory if true, slower training.
    --policy.dtype=bfloat16
    --policy.optimizer_lr=5e-5
    --policy.scheduler_warmup_steps=2000
    --policy.scheduler_decay_steps=100000
    --policy.scheduler_decay_lr=5e-6
    --policy.freeze_vision_encoder=false
    --policy.train_expert_only=false
    --policy.vlm_model_name_or_path=${VLM_MODEL_PATH} # Qwen3.5-2B HF repo id or local path.
    --policy.enable_vqa_loss=true             # Keep VQA / language-token loss.
    --policy.tokenize_state=true              # Encode robot state into prompt tokens.
    --policy.knowledge_insulation=false       # Allow action expert to attend to prefix context.
    --policy.video_loss_only=false            # Do not train only the video branch.
    --policy.video_loss_weight=1              # Weight for video auxiliary loss.
    --policy.action_loss_only=false           # Fine-tune with video loss.
    --policy.freeze_learnable_tokens=false    # Keep the learned foresight tokens trainable.
    --policy.num_learnable_tokens=50

    # ---- Dataset ----
    --dataset.type="$POLICY"
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.action_mode="$ACTION_TYPE"
    --dataset.use_external_stats="$USE_EXTERNAL_STATS"
    --dataset.dist_loading=false              # Aggregated multi-subset loading; keep on one shard.
    --dataset.tokenize_state=true
    --dataset.use_fast_action_tokens=true     # Use FAST action-token labels for Qwen loss.

    # ---- Training ----
    --seed=42
    --batch_size=16
    --steps=100000
    --save_freq=5000
    --log_freq=200

    # ---- Logging ----
    --wandb.enable=true
    --wandb.project=${POLICY}
    --wandb.mode=offline
)

accelerate launch "${ARGS[@]}"
