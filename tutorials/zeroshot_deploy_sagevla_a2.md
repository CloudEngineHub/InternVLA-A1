# Tutorial: Zero-Shot Deployment on ARX-ACONE & ARX-LIFT2

Deploy **[`InternRobotics/SageVLA-A2-base`](https://huggingface.co/InternRobotics/SageVLA-A2-base)** directly on your **ARX-ACONE** (ROS2) or **ARX-LIFT2** (ROS1) robot with [`deploy/infer_sagevla_a2.py`](../deploy/infer_sagevla_a2.py) — no task data or fine-tuning needed.

---

## 1. Setup

1. Prepare the `sagevla` environment and apply the Qwen3.5 patch ([Installation Tutorial](installation.md)).
2. Download the checkpoint (`stats.json` already includes `arx_acone` and `arx_lift2`):

```bash
hf download InternRobotics/SageVLA-A2-base --local-dir checkpoints/SageVLA-A2-base
```

3. Start your ARX arm driver and 3 RGB cameras (`head` looking over the table, `left_wrist`, `right_wrist`), and source your ROS workspace.
   - If your ROS topic names differ from the defaults, edit [`acone_ros2_config.yaml`](../deploy/src/config/acone_ros2_config.yaml) or [`lift2_ros_config.yaml`](../deploy/src/config/lift2_ros_config.yaml).

---

## 2. Run on Your Robot

By default, the script runs **text reasoning** (`Memory / Scene / Subtask`) before predicting each 50-step action chunk:

```bash
# ARX-ACONE (ROS2)
python deploy/infer_sagevla_a2.py \
    --robot acone \
    --ckpt checkpoints/SageVLA-A2-base \
    --task "Use the right arm to pick up the red cup and stack it into the blue cup, then use the left arm to stack the blue cup into the yellow cup" \
    --track-memory

# ARX-LIFT2 (ROS1)
python deploy/infer_sagevla_a2.py \
    --robot lift2 \
    --ckpt checkpoints/SageVLA-A2-base \
    --task "Use the left arm to place the bread slice onto the plate, then use the right arm to add the lettuce on top" \
    --track-memory
```

On startup, both arms move to the home pose and wait for **Enter** so you can place objects on the table.
During execution: **`r` + Enter** resets the arms and history for a new trial; **`e` + Enter** stops immediately.

---

## 3. Inference Modes (`--reasoning-mode`)

Switch modes with `--reasoning-mode`:

- **`text` *(default)*:** Generates `Memory / Scene / Subtask` text reasoning, then decodes actions. Best overall zero-shot accuracy; add `--track-memory` on multi-step tasks.
- **`text_image`:** Generates text reasoning **and** imagines future camera view(s) via IBQ before acting (requires `IBQ_pretrain_16384.ckpt` in `${HF_HOME}`):
  ```bash
  python deploy/infer_sagevla_a2.py --robot acone --ckpt checkpoints/SageVLA-A2-base \
      --task "Use the right arm to pick up the starfruit and place it onto the plate to the right of the apple" \
      --reasoning-mode text_image --save-future-dir outputs/future_views
  ```
- **`none`:** Skips text and image generation (~130 ms/chunk with CUDA graphs). Best for fast reactive skills like pouring; pair with `--pipelined` for continuous replanning:
  ```bash
  python deploy/infer_sagevla_a2.py --robot acone --ckpt checkpoints/SageVLA-A2-base \
      --task "Use the right arm to grasp the cup and steadily pour the liquid into the glass beaker" \
      --reasoning-mode none --pipelined
  ```

---

## 4. Prompting Tips

> [!TIP]
> **Specify `left arm` / `right arm` and concrete steps.** Detailed instructions perform noticeably better than short ones.

- **Good:** `"Use the left arm to pick up the green pear from the table and place it into the white bowl"`
- **Good:** `"Use the right arm to pull open the drawer, then use the left arm to place the wooden block inside"`
- **Avoid:** `"Put the pear in the bowl"` / `"Put the block away"`
