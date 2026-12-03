# Tutorial: Pretraining SageVLA-A2

This tutorial explains how to pretrain **SageVLA-A2** on the robot data mixture described in the paper. The released `SageVLA-A2-base` checkpoint was trained with exactly this recipe: Qwen3.5-4B, 260k steps, global batch 1600 (200 GPUs × 8), DeepSpeed ZeRO-2 with the Muon optimizer.

> [!NOTE]
> The multimodal QA co-training data (7 robot : 1 QA samples per batch in the paper) is not part of this release yet.

---

## 1. Prepare the robot data

All datasets are LeRobot v3.0 repos under `${HF_LEROBOT_HOME}` (linked as `data/`, see the [Installation Tutorial](installation.md)). The pretraining list [`configs/dataset_list_pretrain_a2.txt`](../configs/dataset_list_pretrain_a2.txt) names one repo per line, and [`configs/weight_rules_pretrain_a2.yaml`](../configs/weight_rules_pretrain_a2.yaml) gives each source its sampling budget (frame-proportional inside a source):

| Source | `robot_type` | Action space | Budget |
|---|---|---|---|
| InternData-A1 | `Franka`, `Genie-1`, `ARX Lift-2`, ... | joint | 0.18 |
| ABC-130k | `dual_arm_6dof` | joint | 0.18 |
| AgiBotWorld | `a2d` | joint | 0.15 |
| InternVLA-real | `arx_acone`, `arx_lift2` | joint | 0.12 |
| Galaxea | `r1lite` | joint | 0.05 |
| HiFi-UMI | `simpleai_umi_4.0` | EEF | 0.09 |
| Hy-UMI | `hy_umi` | EEF | 0.09 |
| FastUMI | `fastumi-dual`, `fastumi-single` | EEF | 0.09 |
| DROID | `franka_droid_eef` | EEF | 0.05 |

Every `robot_type` has a schema under [`src/lerobot/dataset_schemas/configs`](../src/lerobot/dataset_schemas/configs) that maps its keys onto the shared 32-dim layout. End-effector schemas convert quaternions / Euler angles to rot6d (`quat_to_rot6d`, `euler_to_rot6d`), bring the tool frame to the canonical x-forward / y-left / z-up convention (`tool_frame_rotation`), and train relative poses in the current end-effector frame (`relative_pose_slices`).

To use your own mixture, edit the list and the weight rules; a repo that matches no rule gets no samples.

---

## 2. Language annotations (text reasoning)

SageVLA-A2 learns the `Memory / Scene / Subtask` text reasoning from per-segment annotations. The loader reads, in order, `meta/episodes_language.jsonl`, `meta/episodes_detailed_task.jsonl` and `meta/episodes_detailed_task_v1.jsonl` of each repo:

```json
{"episode_index": 0, "instructions": ["Make a beef sandwich"],
 "action_config": [{"start_frame": 35, "end_frame": 266, "action_text": "Pick up the bread with the left arm",
                    "scene_caption": "The bread lies on the plate ..."}]}
```

`action_text` is the Subtask, `scene_caption` the Scene, and the Memory is derived as the previous segment's `action_text`. `instructions` (when present) replaces the frame's task with one instruction drawn per sample. Repos without annotations simply train the action-only prompt.

`util_scripts/build_episode_language.py` cleans raw annotations into this sidecar (dry run by default, `--write` to write):

```bash
python util_scripts/build_episode_language.py --datasets @configs/dataset_list_pretrain_a2.txt --data_root data
python util_scripts/build_episode_language.py --datasets @configs/dataset_list_pretrain_a2.txt --data_root data --write
```

---

## 3. Normalization statistics

Training loads one `stats.json` per robot type from `${HF_LEROBOT_HOME}/stats/<robot_type>/delta/stats.json` (`USE_EXTERNAL_STATS=true`).

Joint-space robot types use the generic script, as for InternVLA-A1.5:

```bash
python util_scripts/compute_norm_stats_multi.py --action_mode delta --chunk_size 50 --repo_ids ${DATASET_REPO_ID}
```

End-effector robot types must be computed in the training representation (rot6d, end-effector-frame delta), which the generic script does not do:

```bash
python util_scripts/compute_eef_stats.py --robot_type hy_umi --roots "hy_umi/lerobot_v3/table_*"
python util_scripts/compute_eef_stats.py --robot_type fastumi-dual --roots "fastumi/fastumi-dual/*"
python util_scripts/compute_eef_stats.py --robot_type simpleai_umi_4.0 --roots "HiFi-UMI/chunk-*/part-*"
python util_scripts/compute_eef_stats.py --robot_type franka_droid_eef --roots droid --stride 10
```

---

## 4. Launch pretraining

Download the backbone and tokenizers first (see the [Installation Tutorial](installation.md)), then edit the environment block of [`launch/sagevla_a2_pretrain.sh`](../launch/sagevla_a2_pretrain.sh) and run it on every node:

```bash
NODE_COUNT=25 NODE_RANK=${RANK} MASTER_ADDR=${MASTER_ADDR} RUN_DATE=$(date +%Y_%m_%d_%H_%M_%S) \
  bash launch/sagevla_a2_pretrain.sh
```

`RUN_DATE` must be identical on every node so all ranks write to one output directory. The script runs DeepSpeed ZeRO-2 ([`configs/deepspeed/zero2.json`](../configs/deepspeed/zero2.json)) with BF16 working weights and FP32 master weights / optimizer states, and the Muon optimizer on the transformer matrices (AdamW on the rest). Each rank loads only the repos of its share of the global sampling distribution (`--dataset.dist_loading_strategy=weighted`).

The key policy settings (all defaults of `SageVLAA2Config`):

| Setting | Value | Meaning |
|---|---|---|
| `vlm_model_name_or_path` | `Qwen/Qwen3.5-4B` | VLM backbone |
| `action_expert_hidden_size` / `_intermediate_size` | 1024 / 3072 | flow-matching action expert (825M) |
| `context_slot_count` × `context_slot_stride` | 32 × 15 | head-camera history clip (16 s at 30 fps) |
| `future_first_probability` | 0.5 | FDM (action first) : IDM (future images first) = 1 : 1 |
| `memory/scene/subtask_probability` | 1 / 1 / 0.8 | per-field draw of the text reasoning segment |
| `num_flow_matching_samples` | 4 | (noise, time) draws per action chunk sharing one VLM pass |
| `fm_loss_weight` | 10 | `loss = loss_text + loss_fast + loss_future + 10 * loss_action` |

The training log reports the four terms separately: `loss_text` (Memory/Scene/Subtask CE), `loss_fast` (FAST action-token CE), `loss_future` (IBQ future-image CE) and `loss_action` (flow-matching MSE of the action expert).

To resume, add `--resume=true --config_path=<output_dir>/checkpoints/last/pretrained_model/train_config.json`; DeepSpeed resume requires the original number of GPUs.

---

## 5. Checkpoints

Every checkpoint holds a portable `pretrained_model/` (`model.safetensors`, `config.json`, `stats.json`, `train_config.json`) for fine-tuning and inference, and a DeepSpeed `training_state/` for resuming.
