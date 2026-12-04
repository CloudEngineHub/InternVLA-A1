# Tutorial: Zero-Shot Real-Robot Deployment on ARX-ACONE & ARX-LIFT2

This tutorial walks through deploying the pre-trained **[`InternRobotics/SageVLA-A2-base`](https://huggingface.co/InternRobotics/SageVLA-A2-base)** checkpoint directly on your own **ARX-ACONE** (ROS2) or **ARX-LIFT2** (ROS1) robot using [`deploy/infer_sagevla_a2.py`](../deploy/infer_sagevla_a2.py) — **without any task-specific data collection or fine-tuning**.

---

## 1. Environment & Checkpoint Preparation

1. Complete the [Installation Tutorial](installation.md) (`sagevla` conda environment, PyTorch 2.10 + CUDA 12.8, `Qwen/Qwen3.5-4B`, `physical-intelligence/fast`, and **step 7: the Qwen3.5 Transformers patch**).
   - If you plan to run **Text + Image Reasoning (`--reasoning-mode text_image`)**, also make sure the frozen IBQ image tokenizer (`TencentARC/IBQ-Tokenizer-16384-Pretrain`) is downloaded into `${HF_HOME}` as shown in step 9 of the installation tutorial.
2. Download `SageVLA-A2-base` to a local directory (`deploy/infer_sagevla_a2.py` reads `<ckpt>/stats.json`, which already includes normalization statistics for both `arx_acone` and `arx_lift2`):

```bash
conda activate sagevla
hf download InternRobotics/SageVLA-A2-base --local-dir checkpoints/SageVLA-A2-base
```

---

## 2. Robot Hardware, Camera Layout & ROS Topics

SageVLA-A2 expects **three synchronized RGB views** (`head`, `left_wrist`, `right_wrist`) and **14-DoF dual-arm state/control** (`6` arm joints + `1` gripper per arm, 30 Hz control loop):

| Platform | ROS Version | Official Hardware / SDK | Config File in This Repo | Default Topics & Home Gripper |
|---|---|---|---|---|
| **ARX-ACONE** | ROS2 | [A5 / AC One](https://github.com/ARXroboticsX/A5_beta) · [ROS2_AC-one_Play](https://github.com/ARXroboticsX/ROS2_AC-one_Play) · [URDF](https://github.com/ARXroboticsX/ARX_Model/tree/master/AC%20one) | [`deploy/src/config/acone_ros2_config.yaml`](../deploy/src/config/acone_ros2_config.yaml) | Cameras: `/camera/camera_{h,l,r}/color/image_rect_raw/compressed`<br>State: `/arm_{l,r}_status` · Cmd: `/arm_{l,r}_cmd`<br>Gripper range: `[-3.39, 0.04]` (open home = `-3.4`) |
| **ARX-LIFT2** | ROS1 | [LIFT SDK](https://github.com/ARXroboticsX/LIFT) · [Docs](https://github.com/ARXroboticsX/ARX_all_in_one_readme) · [URDF](https://github.com/ARXroboticsX/ARX_Model/tree/master/LIFT2) | [`deploy/src/config/lift2_ros_config.yaml`](../deploy/src/config/lift2_ros_config.yaml) | Cameras: `/camera_{h,l,r}/color/image_raw`<br>State: `/joint_information`, `/joint_information2`<br>Cmd: `/joint_control`, `/joint_control2`<br>Gripper range: `[-0.18, 5.30]` (open home = `5.0`) |

**Before launching:**
- Bring up your robot's CAN / ROS driver and the three RealSense / RGB camera nodes, and source your ROS workspace (`source /opt/ros/<distro>/setup.bash` + your ARX workspace `setup.bash`) inside the terminal running `sagevla`.
- If your local camera or arm topic names differ from the defaults above, edit [`acone_ros2_config.yaml`](../deploy/src/config/acone_ros2_config.yaml) or [`lift2_ros_config.yaml`](../deploy/src/config/lift2_ros_config.yaml) directly.
- Position the **head camera** looking down over the tabletop workspace (similar to standard ALOHA / ARX tabletop mounting); the script automatically replays the robot's own head-camera stream on the 32-frame training grid (`t-15, t-30, ...`) as visual history (`<ctx_hist>`).

---

## 3. Three Inference Modes (`--reasoning-mode`)

[`deploy/infer_sagevla_a2.py`](../deploy/infer_sagevla_a2.py) supports three inference modes out of the box, with **`text` (Text Reasoning only) enabled by default**:

| `--reasoning-mode` | Generated Sequence before Action Expert | Latency (RTX 5090) | When to Use |
|---|---|---|---|
| **`text` *(Default)*** | `Memory` → `Scene` → `Subtask` (`action_first`, no IBQ image decoding) | ~760 ms / chunk | **Recommended default for zero-shot deployment.** Substantially improves novel target grounding and multi-step task sequencing (e.g., 85.7% vs. 47.6% on target picking; 70.0% vs. 10.0% on multi-step sandwich assembly). |
| **`text_image`** | `Memory` → `Scene` → `Subtask` → IBQ Future Image (`future_first` / IDM) | ~2–3 s / chunk *(1 view)* | Explicit visual subgoal imagination before acting. Useful when goal-directed visual foresight helps disambiguate spatial targets or when inspecting the model's imagined future states (`--save-future-dir`). |
| **`none`** | None — direct flow-matching from cached VLM prefix (`action_first`, full CUDA graphs) | ~129 ms / chunk | Fast, continuous reactive motions (e.g., liquid pouring, dynamic tracking) where pause-free reactivity matters more than verbal step planning, or when running task-specific fine-tuned checkpoints. |

### Mode 1: Text Reasoning Only *(Default & Recommended)*

By default (`--reasoning-mode text`), every replan decodes `Memory`, `Scene`, and `Subtask` (printed in the terminal log) before integrating a 50-step continuous action chunk. Adding `--track-memory` feeds the last completed `Subtask` back into the prompt as `Memory` for long multi-step tasks:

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
    --task "Use the left arm to place the bottom bread slice onto the plate, use the right arm to add the lettuce and tomato slices on top, and use the left arm to cover it with the top bread slice" \
    --track-memory
```

### Mode 2: Text + Future-Image Reasoning (`text_image`, IDM)

In `text_image` mode (`inference_order="future_first"`), the VLM first generates `Memory / Scene / Subtask`, encodes the current camera view(s) with the frozen IBQ tokenizer, autoregressively imagines the future view(s) at `t + 50`, and then decodes the continuous action chunk conditioned on both text reasoning and visual foresight. Pass `--save-future-dir` to save the imagined future subgoal images on each replan:

```bash
python deploy/infer_sagevla_a2.py \
    --robot acone \
    --ckpt checkpoints/SageVLA-A2-base \
    --task "Use the right arm to pick up the starfruit from the table and place it onto the white plate to the right of the red apple" \
    --reasoning-mode text_image \
    --future-views 0 \
    --save-future-dir outputs/deploy_future
```

*(Tip: `--future-views 0` imagines only the head camera for lower latency; pass `--future-views 0 1 2` to imagine head + both wrist views.)*

### Mode 3: Direct Action Only (`none`, Lowest Latency)

In `none` mode, both text reasoning and future-image decoding are skipped. Both the VLM prefix prefill (`PrefixGraph`) and the 10-step flow-matching Euler loop (`FlowSampler`) are captured as CUDA graphs during warmup (~129 ms per 50-step chunk on an RTX 5090):

```bash
python deploy/infer_sagevla_a2.py \
    --robot acone \
    --ckpt checkpoints/SageVLA-A2-base \
    --task "Use the right arm to grasp the blue cup, lift it above the glass beaker, and steadily pour the liquid into the beaker" \
    --reasoning-mode none \
    --pipelined
```

*(Advanced override: you can also customize individual text fields via `--generate Subtask` or `--generate Scene Subtask` on top of any mode.)*

---

## 4. Practical Guidelines & Interactive Controls

- **Startup & Episode Reset (`r` / `e`):**
  1. On launch, the robot smoothly moves both arms to the open-gripper home pose and pauses at `Enter any key to continue:` while you place objects on the table.
  2. Press **Enter** to run policy warmup (and CUDA-graph capture) and start closed-loop execution.
  3. During execution, type **`r` + Enter** at any time to return the arms to home, clear the rolling 32-frame `HistoryBuffer`, and reset `Memory` for a new episode.
  4. Type **`e` + Enter** for a clean immediate stop.
- **Writing Effective Zero-Shot Prompts (Specify `left arm` / `right arm` & Detailed Steps):**
  > [!TIP]
  > **Be explicit about `left arm` / `right arm` and step-by-step subgoals.** Because SageVLA-A2's pre-training reasoning annotations explicitly supervise arm assignment and ordered manipulation steps, **detailed instructions that specify which arm manipulates which object and where it goes perform noticeably better** than short, underspecified prompts.
  - Prefer detailed, arm-explicit imperative English prompts naming object attributes (color, shape, container) and sequential actions, e.g.:
    - ✅ `"Use the left arm to pick up the green pear from the table and place it into the white bowl"` *(better than `"Put the pear in the bowl"`)*
    - ✅ `"Use the right arm to pull open the bottom drawer handle, then use the left arm to pick up the wooden block and place it inside the drawer"` *(better than `"Put the block in the drawer"`)*
    - ✅ `"Use the right arm to pick up the folded towel and place it flat over the liquid spill in the center of the table"` *(better than `"Cover the spill"`)*
    - ✅ `"Use the left arm to hold the test-tube rack steady and use the right arm to transfer the red-capped tube into the front slot"`
- **Smoother Execution & Replanning Frequency:**
  - By default (`--n-exec-steps 50`), the robot executes the full 50-step chunk (~1.67 s at 30 Hz) before replanning, which works naturally with `text` and `text_image` modes since the arms hold steady during reasoning.
  - For reactive tasks (`--reasoning-mode none`), add `--pipelined` (with defaults `--replan-ahead 15 --blend-steps 5`) so a background GPU thread predicts the next chunk while the arms finish the current one and crossfades smoothly across chunk boundaries.
  - For shorter closed-loop horizons on precision tasks, lower `--n-exec-steps` (e.g., `--n-exec-steps 25`).
- **Built-in Safety Checks:**
  - Arm joint commands are rate-limited to `MAX_JOINT_STEP = 0.1 rad` per 30 Hz tick against the last command to prevent sudden jumps.
  - If the terminal logs `WARNING qpos dims [...] outside the training range`, check your arm zero-calibration and gripper sign/scale against `stats.json` before continuing.
