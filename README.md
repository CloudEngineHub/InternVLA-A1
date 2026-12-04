# SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning

![SageVLA-A2 teaser](assets/sagevla_a2_teaser.png)

[![Paper](https://img.shields.io/badge/Paper-coming_soon-lightgrey.svg)](#)
[![Project Page](https://img.shields.io/badge/Website-Project_Page-blue.svg)](https://sage-physicalai.github.io/sagevla-a2/)
[![Videos](https://img.shields.io/badge/Videos-Demos-orange.svg)](https://sage-physicalai.github.io/sagevla-a2/#zero-shot)
[![HuggingFace](https://img.shields.io/badge/Models-HuggingFace-blue?logo=huggingface)](https://huggingface.co/collections/InternRobotics/sagevla-a2)
[![Policy API](https://img.shields.io/badge/API-PAI_Router-teal.svg)](https://pai-router.shlab.org.cn/)
[![License](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)

> [!NOTE]
> This repository hosts the SageVLA-A series (formerly InternVLA-A series). SageVLA-A2 is the latest model; see the [InternVLA-A1.5 README](README_InternVLA-A1.5.md) ([`internvla-a15` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/internvla-a15)) and the [`InternVLA-A1` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/InternVLA-A1) for the previous models.

## Highlights

> **SageVLA-A2** follows new instructions on real robots without task-specific fine-tuning.

![SageVLA-A2 model](assets/sagevla_a2_model.png)

- *The Core:* A Qwen3.5-4B VLM and an 825M flow-matching action expert share the full-attention layers; the expert reads the VLM's keys/values and runs its own Gated DeltaNet layers.
- *The Reasoning:* From a 32-frame head-camera history, the instruction and the current views, the VLM reasons in text (`Memory`, `Scene`, `Subtask`) and in images: it predicts the future views after the action (forward dynamics, FDM) or the action after imagining the future (inverse dynamics, IDM), with FAST action tokens and IBQ image tokens on one next-token objective.
- *The Output:* By default the expert directly integrates a 50-step action chunk from the cached prefix (~130 ms on an RTX 5090); text reasoning and future-first imagination are optional inference modes.

> Pretrained on ~18k hours of robot demonstrations and ~3M multimodal QA pairs, one **SageVLA-A2** checkpoint follows unseen instructions zero-shot on ARX ACone and ARX Lift-2, and recovers from failed grasps through visual history.

| [X2Real](https://x2robot.com/en/pages/x2real) Desktop Reasoning | [X2Real](https://x2robot.com/en/pages/x2real) Desktop Manipulation | [X2Real](https://x2robot.com/en/pages/x2real) Mobile | [RoboDojo](https://robodojo-benchmark.com/) (mean) | [WET-OP Bench](https://sage-physicalai.github.io/Wet-OP-Bench-doc/) (all) |
|--------------|--------|-------------|------------|--------|
| 68.8 / 77.7 | 52.3 / 59.2 | 76.7 / 87.7 | 26.5 / 32.3 | 26.4 / 53.5 |

<sub>Success rate / score (%), obtained with the benchmark-specific fine-tuned checkpoints.</sub>

| Model | `robot_type` (stats key) | Action mode | HuggingFace |
|-------|---|---|-------------|
| SageVLA-A2-base | see `stats.json` (15 embodiments) | delta | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-base) |
| SageVLA-A2-WET-OP | `lift2` (4 cameras) | delta, `pad_keys=[state.base, action.base]` | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-WET-OP) |
| SageVLA-A2-RoboDojo | `unified_robot` | abs | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-RoboDojo) |
| SageVLA-A2-X2Real-Desktop | `x2robot_dreamzero_dual_arm_joint` | delta | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Desktop) |
| SageVLA-A2-X2Real-Mobile | `ex001_mobile_gripper_g` | abs | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Mobile) |

<sub>Fine-tuned checkpoints must be run with the dataset settings they were trained with: pass the action mode and `pad_keys` to the evaluation / deploy scripts (`--action-mode`, `--pad-keys`).</sub>

## TODO List

We are actively organizing and releasing the remaining tutorials, benchmarks, and scripts for SageVLA-A2. Our immediate priorities are releasing a **zero-shot direct deployment tutorial**, supporting **SageVLA-A2** evaluation under [`evaluation/`](evaluation/), and releasing the corresponding fine-tuning scripts for **RoboDojo**, **X2Real**, and **WET-OP Bench**:

- [x] Release SageVLA-A2 pre-training (DeepSpeed ZeRO-2 + Muon), general / RoboTwin fine-tuning, and inference code
- [x] Release RoboTwin 2.0, open-loop, and real-robot (ARX ACone / Lift-2) evaluation entries
- [x] Release SageVLA-A2-base
- [x] Release the fine-tuned checkpoints ([WET-OP Bench](https://huggingface.co/InternRobotics/SageVLA-A2-WET-OP), [RoboDojo](https://huggingface.co/InternRobotics/SageVLA-A2-RoboDojo), [X2Real Desktop](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Desktop), [X2Real Mobile](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Mobile))
- [x] Release the [project page](https://sage-physicalai.github.io/sagevla-a2/), real-robot demo videos, and [public Policy API](https://pai-router.shlab.org.cn/)
- [ ] **[Priority]** Release the **zero-shot direct deployment** tutorial doc under [`tutorials/`](tutorials/)
- [ ] **[Priority]** Support **SageVLA-A2** evaluation on **RoboDojo**, **X2Real**, and **WET-OP Bench** under [`evaluation/`](evaluation/)
- [ ] **[Priority]** Release fine-tuning scripts for **RoboDojo**, **X2Real**, and **WET-OP Bench** under [`launch/`](launch/)
- [ ] Release the technical report and overview video
- [ ] Release the multimodal QA co-training data and recipe

## Table of Contents

- [Installation](#installation)
- [Pre-training](#pre-training)
- [Fine-tuning](#fine-tuning)
- [Evaluation & Inference](#evaluation--inference)
- [Previous Models](#previous-models)

---

## Installation

This repository has been tested on **Python 3.11**, **CUDA 12.8**, and **PyTorch 2.10.0**.
We recommend using **conda** to create an isolated environment.

Please refer to the [Installation Tutorial](tutorials/installation.md) to prepare your environment, install dependencies, download the Qwen3.5-4B backbone and tokenizers, and patch the required HuggingFace Transformers modules.

> [!IMPORTANT]
> SageVLA-A2 needs the patched `transformers/models/qwen3_5/modeling_qwen3_5.py` (step 7 of the tutorial). Without it, inference with `flash_attention_2` fails with a CUDA illegal memory access.

---

## Pre-training

Please refer to the [Pre-training Tutorial](tutorials/pretrain_sagevla_a2.md) for the data mixture, language annotations (`Memory` / `Scene` / `Subtask`), normalization statistics and multi-node DeepSpeed launch.

The pre-training entry uses `launch/sagevla_a2_pretrain.sh`: it reads the repo list `configs/dataset_list_pretrain_a2.txt`, applies `configs/weight_rules_pretrain_a2.yaml`, and trains the `sagevla_a2` policy with Qwen3.5-4B, DeepSpeed ZeRO-2 and the Muon optimizer.

---

## Fine-tuning

Please refer to the [Fine-tuning Tutorial](tutorials/finetune_sagevla_a2.md) to fine-tune SageVLA-A2-base.

- **Your own LeRobot dataset:** `bash launch/sagevla_a2_finetune.sh v30/my_task delta true` (convert LeRobot v2.1 data and compute statistics as in the [LeRobot V2.1 Fine-tuning Tutorial](tutorials/finetune_on_lerobot_v21_dataset.md)).
- **RoboTwin 2.0:** `bash launch/sagevla_a2_finetune_robotwin.sh`.
- **RoboDojo / X2Real / WET-OP Bench:** Dedicated fine-tuning scripts are being cleaned up and will be added under [`launch/`](launch/) soon (see [TODO List](#todo-list)).

---

## Evaluation & Inference

- **RoboTwin 2.0:** `bash evaluation/RoboTwin/eval_sagevla_a2.sh <checkpoint> outputs/robotwin/sagevla_a2 demo_clean 0` (see [RoboTwin Evaluation](evaluation/RoboTwin/README.md)).
- **RoboDojo / X2Real / WET-OP Bench:** SageVLA-A2 evaluation support under [`evaluation/`](evaluation/) is in progress and coming soon (see [TODO List](#todo-list); the other benchmark folders currently in [`evaluation/`](evaluation/) are for [InternVLA-A1.5](README_InternVLA-A1.5.md)).
- **Open loop** on LeRobot-format data: [`tests/openloop_sagevla_a2.py`](tests/openloop_sagevla_a2.py); `--generate Memory Scene Subtask` prints the text reasoning, `--inference-order future_first` saves the imagined future views.
- **Real robot** (ARX ACone over ROS2, ARX Lift-2 over ROS1): [`deploy/infer_sagevla_a2.py`](deploy/infer_sagevla_a2.py), with CUDA-graph inference and optional pipelined replanning (a step-by-step zero-shot deployment tutorial is coming soon; see [TODO List](#todo-list)).

```python
from lerobot.policies.sagevla_a2 import SageVLAA2Policy

policy = SageVLAA2Policy.from_pretrained("InternRobotics/SageVLA-A2-base").to("cuda").eval()
# batch: the processor's build_inference(...) output, collated (see tests/openloop_sagevla_a2.py)
actions, future_tokens, language_ids = policy.model.sample_actions(
    batch, inference_order="action_first", return_future_tokens=True, return_subtask_ids=True
)
```

---

## Previous Models

| Model | Highlights | Docs |
|---|---|---|
| **InternVLA-A1.5** | Understanding, latent foresight (WAN2.2 supervision) and action for compositional generalization | [README](README_InternVLA-A1.5.md) · [`internvla-a15` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/internvla-a15) · [`internvla_a1_5`](src/lerobot/policies/internvla_a1_5) |
| **InternVLA-A1** | Understanding, generation and action for robotic manipulation | [`InternVLA-A1` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/InternVLA-A1) |

## License and Citation

All code within this repo is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Please consider citing our project if it helps your research.

```BibTeX
@misc{sagevla_a2_2026,
  title        = {SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning},
  author       = {Ma, Haoxiang and Jiang, Jiahao and He, Liqun and Xu, Xiaoxu and Zhou, Yuxiang and He, Ziyan and Cao, Jiafei and Peng, Jiaqi and Liu, Hangxu and others},
  year         = {2026},
  howpublished = {\url{https://sage-physicalai.github.io/sagevla-a2/}}
}

@article{internvla_a15,
  title={InternVLA-A1.5: Unifying Understanding, Latent Foresight, and Action for Compositional Generalization},
  author={Ma, Haoxiang and Cai, Junhao and Xu, Xiaoxu and Li, Hao and Yang, Yuyin and Tian, Yang and Cao, Jiafei and Zhu, Hongrui and Qiu, Zherui and others},
  journal={arXiv preprint arXiv:2607.04988},
  year={2026},
}

@article{internvla_a1,
  title={InternVLA-A1: Unifying Understanding, Generation and Action for Robotic Manipulation},
  author={Cai, Junhao and Cai, Zetao and Cao, Jiafei and Chen, Yilun and He, Zeyu and Jiang, Lei and Li, Hang and Li, Hengjie and Li, Yang and Liu, Yufei and others},
  journal={arXiv preprint arXiv:2601.02456},
  year={2026}
}
```

## Contact

If you have any questions, feel free to submit GitHub issues or email mahaoxiang@pjlab.org.cn.

## Acknowledgments

- [LeRobot](https://github.com/huggingface/lerobot)
- [openpi](https://github.com/Physical-Intelligence/openpi)
- [InternVLA-A1](https://github.com/InternRobotics/InternVLA-A1)
- [Qwen3.5](https://github.com/QwenLM/Qwen3.6)
- [FAST](https://huggingface.co/physical-intelligence/fast)
- [IBQ](https://github.com/TencentARC/SEED-Voken)
- [Wan](https://github.com/Wan-Video/Wan2.2)
