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

PROC_PER_NODE="${PROC_PER_NODE:-8}"
NODE_COUNT="${NODE_COUNT:-1}"
NODE_RANK="${NODE_RANK:-0}"
NUM_PROCESSES=$((NODE_COUNT * PROC_PER_NODE))

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

###############################################################################
############################## TRAINING config ################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
echo "SCRIPT_DIR = ${SCRIPT_DIR}"
echo "PROJ_ROOT  = ${PROJ_ROOT}"

cd ${PROJ_ROOT}

# 1. policy config
POLICY="sagevla_a2"

# 2. dataset config: one repo per line under ${HF_HOME}/lerobot (see tutorials/pretrain_sagevla_a2.md)
DATASET_REPO_ID="'@${PROJ_ROOT}/configs/dataset_list_pretrain_a2.txt'"
ACTION_TYPE=delta  # abs | delta
USE_EXTERNAL_STATS=true

# 3. output config
BASE_OUTPUT_DIR="outputs/${POLICY}"
JOB_NAME="${RUN_DATE:-$(date +'%Y_%m_%d_%H_%M_%S')}-${POLICY}-4b-${ACTION_TYPE}-pretrain"
OUTPUT_DIR="${BASE_OUTPUT_DIR}/${JOB_NAME}"

ARGS=(
    # ---- Accelerate / DeepSpeed ZeRO-2 (BF16 working weights, FP32 masters and optimizer states) ----
    --use_deepspeed
    --deepspeed_config_file=configs/deepspeed/zero2.json
    --deepspeed_multinode_launcher=standard
    --zero3_init_flag=false
    --num_processes="${NUM_PROCESSES}"
    --num_machines="${NODE_COUNT}"
    --machine_rank="${NODE_RANK}"
    --main_process_ip="${MASTER_ADDR}"
    --main_process_port="${MASTER_PORT}"
    src/lerobot/scripts/lerobot_train.py

    # ---- Output ----
    --output_dir="${OUTPUT_DIR}"
    --num_workers=16
    --job_name="${JOB_NAME}"

    # ---- Policy ----
    --policy.type=${POLICY}
    --policy.repo_id=lerobot_lab/${POLICY}
    --policy.push_to_hub=false
    --policy.vlm_model_name_or_path=Qwen/Qwen3.5-4B
    --policy.dtype=bfloat16                  # DeepSpeed keeps the FP32 masters
    --policy.gradient_checkpointing=true
    --policy.gradient_checkpointing_decoder_uncheckpointed_full_layers=8   # 4B's 8 full-attention layers run without GC
    --policy.optimizer_type=muon             # Muon on the transformer matrices, AdamW on the rest
    --policy.optimizer_lr=5e-5
    --policy.scheduler_warmup_steps=2000
    --policy.scheduler_decay_steps=1000000
    --policy.scheduler_decay_lr=5e-5         # constant after warmup
    --policy.predict_future_images=true
    --policy.future_first_probability=0.5    # FDM <Action, Future> : IDM <Future, Action> = 1 : 1
    --policy.generate_subtask=true           # Memory / Scene / Subtask text reasoning
    --policy.subtask_probability=0.8
    --policy.context_slot_count=32           # history clip: 32 head-camera frames, 15 steps apart
    --policy.context_slot_stride=15

    # ---- Dataset ----
    --dataset.type="$POLICY"
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.action_mode="$ACTION_TYPE"
    --dataset.use_external_stats="$USE_EXTERNAL_STATS"
    --dataset.target_frame_flag_key=is_episode_successful   # DROID: successful episodes only
    --dataset.dist_loading=true
    --dataset.dist_loading_strategy=weighted
    --dataset.weight_rules_path=${PROJ_ROOT}/configs/weight_rules_pretrain_a2.yaml

    # ---- Training ----
    --seed=42
    --batch_size=8
    --steps=260000
    --save_freq=5000
    --log_freq=200

    # ---- Logging ----
    --wandb.enable=true
    --wandb.project=${POLICY}
    --wandb.mode="${WANDB_MODE}"
    --wandb.disable_artifact=true
)

accelerate launch "${ARGS[@]}"
