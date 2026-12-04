# Tutorial: Fine-tuning SageVLA-A2

This tutorial fine-tunes **SageVLA-A2-base** on RoboTwin 2.0 or on your own LeRobot dataset, then evaluates it in simulation, open loop and on a real robot.

Prepare the environment, the Qwen3.5-4B backbone and the tokenizers first ([Installation Tutorial](installation.md)).

---

## 1. Fine-tune on RoboTwin 2.0

Download the preprocessed RoboTwin data and compute the `delta` statistics exactly as in the [InternVLA-A1.5 RoboTwin tutorial](finetune_internvla_a1_5_with_robotwin.md) (steps 1 and 3). The script expects `${HF_HOME}/lerobot/stats/aloha/delta/stats.json`.

```bash
bash launch/sagevla_a2_finetune_robotwin.sh
```

It fine-tunes every `aloha-agilex` repo under `data/robotwin` for 60k steps with the pretraining recipe (DeepSpeed ZeRO-2 + Muon, history clip, FDM/IDM mixing); set `PRETRAINED_PATH` to a local checkpoint if needed and `PROC_PER_NODE` / `NODE_COUNT` to your machines.

---

## 2. Fine-tune on your own dataset

Convert the dataset to LeRobot v3.0 and compute its statistics as in [Fine-tuning on a LeRobot v2.1 dataset](finetune_on_lerobot_v21_dataset.md) (steps 1-3). Its `robot_type` must have a schema under `src/lerobot/dataset_schemas/configs` (e.g. `arx_acone`, `arx_lift2`); for end-effector data use `util_scripts/compute_eef_stats.py` (see the [pretraining tutorial](pretrain_sagevla_a2.md#3-normalization-statistics)). Then:

```bash
bash launch/sagevla_a2_finetune.sh v30/my_task delta true
```

Useful dataset options (append to `ARGS` in the script):

- `--dataset.pad_keys='[actions.right_joint.position, states.right_joint.position]'` zeroes an idle arm after normalization, so its noise does not dominate the FAST tokens of a single-arm task. Pass the same keys to the deploy script (`--pad-keys`).
- `--dataset.target_frame_flag_key=dagger_flag` trains only on frames whose column is nonzero (e.g. human takeovers), while the history clip still shows the whole rollout.
- `--policy.pin_first_frame=true` always shows the episode's first frame at the head of the history clip.

Add `meta/episodes_language.jsonl` (see the [pretraining tutorial](pretrain_sagevla_a2.md#2-language-annotations-text-reasoning)) to keep training the text reasoning; without it the model fine-tunes the action-only prompt.

---

## 3. Evaluate

**RoboTwin 2.0** (follow [evaluation/RoboTwin/README.md](../evaluation/RoboTwin/README.md) to install the simulator):

```bash
bash evaluation/RoboTwin/eval_sagevla_a2.sh <checkpoint> outputs/robotwin/sagevla_a2 demo_clean 0
```

**Open loop** on a dataset, against the recorded actions:

```bash
python tests/openloop_sagevla_a2.py --ckpt-path <checkpoint> --dataset-root data/v30/my_task \
    --stats-path ${HF_HOME}/lerobot/stats/delta/v30/my_task/stats.json --action-mode delta
```

`--generate Memory Scene Subtask` prints the decoded text reasoning; `--inference-order future_first` first generates the future views (saved as images) and then the action.

**Real robot** (ARX ACone over ROS2, ARX Lift-2 over ROS1):

```bash
python deploy/infer_sagevla_a2.py --robot acone --ckpt <checkpoint> --task "Make a beef sandwich"
```

The script replays the robot's own head camera as the history clip and supports `--reasoning-mode {text,text_image,none}` (`text` by default; pass `--reasoning-mode none` for action-only CUDA-graph prefill + denoise, or `--track-memory` to feed finished subtasks back as Memory; see the [Zero-Shot Deployment Tutorial](zeroshot_deploy_sagevla_a2.md)). Press `r` + Enter to reset the arms, `e` + Enter to stop.
