# SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning

![SageVLA-A2 teaser](assets/sagevla_a2_teaser.png)

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.06090-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.06090)
[![Project Page](https://img.shields.io/badge/Website-Project_Page-blue.svg)](https://sage-physicalai.github.io/sagevla-a2/)
[![Videos](https://img.shields.io/badge/Videos-Demos-orange.svg)](https://sage-physicalai.github.io/sagevla-a2/#zero-shot)
[![HuggingFace](https://img.shields.io/badge/Models-HuggingFace-blue?logo=huggingface)](https://huggingface.co/collections/InternRobotics/sagevla-a2)
[![Playground](https://img.shields.io/badge/Playground-HuggingFace_Space-ff9d00?logo=huggingface)](https://huggingface.co/spaces/InternRobotics/SageVLA-A2-Playground)
[![ModelScope](https://img.shields.io/badge/Models-ModelScope-624aff?logo=modelscope)](https://www.modelscope.cn/organization/InternRobotics)
[![Policy API](https://img.shields.io/badge/API-PAI_Router-teal.svg)](https://pai-router.shlab.org.cn/)
[![WeChat](https://img.shields.io/badge/WeChat-Discussion_Group-07C160?logo=wechat&logoColor=white)](#contact--acknowledgments)
[![License](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)

> [!NOTE]
> This repository hosts the SageVLA-A series (formerly InternVLA-A series). For earlier models, see [InternVLA-A1.5](README_InternVLA-A1.5.md) ([`internvla-a15` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/internvla-a15)) and the [`InternVLA-A1` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/InternVLA-A1).

## Highlights

> [!TIP]
> **Out-of-the-Box Zero-Shot Real-Robot Deployment:** If you have an **ARX-ACONE** or **ARX-LIFT2** ([ARX Robotics / 方舟无限](https://github.com/ARXroboticsX)), you can deploy the pre-trained **[`SageVLA-A2-base`](https://huggingface.co/InternRobotics/SageVLA-A2-base)** checkpoint **directly without any task-specific data collection or fine-tuning** via [`deploy/infer_sagevla_a2.py`](deploy/infer_sagevla_a2.py) (supports `text`, `text_image`, and `none` reasoning modes, defaulting to `text`). See the **[Zero-Shot Real-Robot Deployment Tutorial](tutorials/zeroshot_deploy_sagevla_a2.md)** for setup and usage guidelines.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/platform_arx_acone.png" alt="ARX-ACONE" width="88%" /><br />
      <b>ARX-ACONE</b> (Dual-Arm Tabletop · ROS2)<br />
      <sub>Open-source hardware &amp; SDK: <a href="https://github.com/ARXroboticsX/A5_beta">A5 / AC One</a> · <a href="https://github.com/ARXroboticsX/ROS2_AC-one_Play">ROS2_AC-one_Play</a> · <a href="https://github.com/ARXroboticsX/ARX_Model/tree/master/AC%20one">URDF / CAD</a></sub><br />
      <code>python deploy/infer_sagevla_a2.py --robot acone --ckpt checkpoints/SageVLA-A2-base --task "Use the right arm to pick up the red cup and stack it into the blue cup"</code>
    </td>
    <td align="center" width="50%">
      <img src="assets/platform_arx_lift2.png" alt="ARX-LIFT2" width="88%" /><br />
      <b>ARX-LIFT2</b> (Mobile Bimanual Lift · ROS1)<br />
      <sub>Open-source hardware &amp; SDK: <a href="https://github.com/ARXroboticsX/LIFT">LIFT SDK</a> · <a href="https://github.com/ARXroboticsX/ARX_all_in_one_readme">Docs</a> · <a href="https://github.com/ARXroboticsX/ARX_Model/tree/master/LIFT2">URDF / CAD</a></sub><br />
      <code>python deploy/infer_sagevla_a2.py --robot lift2 --ckpt checkpoints/SageVLA-A2-base --task "Use the left arm to place the bread slice on the plate, then use the right arm to add the lettuce"</code>
    </td>
  </tr>
</table>

![SageVLA-A2 architecture](assets/sagevla_a2_model.png)

- **Unified MoT Core:** A Qwen3.5-4B VLM and an 825M flow-matching action expert share full-attention K/V states while running separate Gated DeltaNet layers, pre-trained on ~18k hours of robot demonstrations and ~3M multimodal QA pairs.
- **Any-to-Any Embodied Reasoning:** Conditioned on visual history (`≤32` frames), optional human demos, task instruction, and multi-view observations, the VLM jointly models text reasoning (`Memory` → `Scene` → `Subtask`), IBQ future images, and FAST action tokens in both forward (FDM) and inverse (IDM) orders.
- **Fast Continuous Control:** At deployment, the expert integrates a 50-step action chunk directly from the cached prefix (~129 ms on an RTX 5090); text reasoning and future-image imagination are optional at inference.

| Model | `robot_type` (`stats.json` key) | Action mode | HuggingFace | ModelScope |
|-------|---|---|-------------|------------|
| **SageVLA-A2-base** *(Zero-Shot & FT)* | 15 embodiments (incl. `arx_acone`, `arx_lift2`) | `delta` | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-base) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-624aff?logo=modelscope)](https://www.modelscope.cn/models/InternRobotics/SageVLA-A2-base) |
| SageVLA-A2-WET-OP | `lift2` (4 cameras) | `delta`, `pad_keys=[state.base, action.base]` | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-WET-OP) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-624aff?logo=modelscope)](https://www.modelscope.cn/models/InternRobotics/SageVLA-A2-WET-OP) |
| SageVLA-A2-RoboDojo | `unified_robot` | `abs` | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-RoboDojo) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-624aff?logo=modelscope)](https://www.modelscope.cn/models/InternRobotics/SageVLA-A2-RoboDojo) |
| SageVLA-A2-X2Real-Desktop | `x2robot_dreamzero_dual_arm_joint` | `delta` | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Desktop) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-624aff?logo=modelscope)](https://www.modelscope.cn/models/InternRobotics/SageVLA-A2-X2Real-Desktop) |
| SageVLA-A2-X2Real-Mobile | `ex001_mobile_gripper_g` | `abs` | [![HuggingFace](https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface)](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Mobile) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-624aff?logo=modelscope)](https://www.modelscope.cn/models/InternRobotics/SageVLA-A2-X2Real-Mobile) |

<sub>Pass the checkpoint's training `--action-mode` and `--pad-keys` when running evaluation or deployment scripts. Detailed benchmark descriptions and scores are provided on each model card.</sub>

## TODO

- [x] Release SageVLA-A2 pre-training (DeepSpeed ZeRO-2 + Muon), fine-tuning, and inference code
- [x] Release RoboTwin 2.0, open-loop, and real-robot (ARX ACone / Lift-2) evaluation entries
- [x] Release [SageVLA-A2-base](https://huggingface.co/InternRobotics/SageVLA-A2-base) and fine-tuned checkpoints ([WET-OP](https://huggingface.co/InternRobotics/SageVLA-A2-WET-OP), [RoboDojo](https://huggingface.co/InternRobotics/SageVLA-A2-RoboDojo), [X2Real](https://huggingface.co/collections/InternRobotics/sagevla-a2))
- [x] Release the [zero-shot direct deployment tutorial](tutorials/zeroshot_deploy_sagevla_a2.md) for ARX-ACONE & ARX-LIFT2
- [x] Release the interactive [HuggingFace Playground](https://huggingface.co/spaces/InternRobotics/SageVLA-A2-Playground) for text & multi-view future-camera reasoning
- [ ] Support SageVLA-A2 evaluation on RoboDojo, X2Real, and WET-OP Bench under [`evaluation/`](evaluation/)
- [ ] Release fine-tuning scripts for RoboDojo, X2Real, and WET-OP Bench under [`launch/`](launch/)

---

## Installation

Tested with **Python 3.11**, **CUDA 12.8**, and **PyTorch 2.10.0**. Follow the [Installation Tutorial](tutorials/installation.md) to set up the `sagevla` conda environment, download `Qwen/Qwen3.5-4B` and the FAST / IBQ tokenizers, and apply the Transformers replacement files.

> [!IMPORTANT]
> Make sure to copy `transformers_replace/models/qwen3_5/modeling_qwen3_5.py` into your installed `transformers` package (step 7 of [tutorials/installation.md](tutorials/installation.md)); otherwise `flash_attention_2` inference will fail with a CUDA illegal memory access.

## Pre-training & Fine-tuning

- **Pre-training:** `bash launch/sagevla_a2_pretrain.sh` — trains `sagevla_a2` on `configs/dataset_list_pretrain_a2.txt` with `configs/weight_rules_pretrain_a2.yaml`, DeepSpeed ZeRO-2, and Muon (see [Pre-training Tutorial](tutorials/pretrain_sagevla_a2.md)).
- **Fine-tuning (custom LeRobot dataset):** `bash launch/sagevla_a2_finetune.sh v30/my_task delta true` (see [Fine-tuning Tutorial](tutorials/finetune_sagevla_a2.md) and [LeRobot v2.1 Conversion](tutorials/finetune_on_lerobot_v21_dataset.md)).
- **Fine-tuning (RoboTwin 2.0):** `bash launch/sagevla_a2_finetune_robotwin.sh`.
- **Fine-tuning (X2Real):** `bash launch/sagevla_a2_finetune_x2real_desktop.sh` (Desktop joint `delta`) and `bash launch/sagevla_a2_finetune_x2real_mobile.sh` (Mobile EEF `abs`).
- **Fine-tuning (RoboDojo / WET-OP Bench):** scripts coming soon under [`launch/`](launch/).

## Deployment & Evaluation

- **Open-loop check:** [`tests/openloop_sagevla_a2.py`](tests/openloop_sagevla_a2.py) (`--generate Memory Scene Subtask` decodes text reasoning; `--inference-order future_first` saves imagined future views).
- **Real robot (ARX ACone ROS2 / Lift-2 ROS1):** [`deploy/infer_sagevla_a2.py`](deploy/infer_sagevla_a2.py) — supports `--reasoning-mode {text,text_image,none}` (`text` by default), CUDA-graph inference, and optional `--pipelined` replanning (see the **[Zero-Shot Deployment Tutorial](tutorials/zeroshot_deploy_sagevla_a2.md)**).
- **RoboTwin 2.0:** `bash evaluation/RoboTwin/eval_sagevla_a2.sh <checkpoint> outputs/robotwin/sagevla_a2 demo_clean 0` (see [evaluation/RoboTwin/README.md](evaluation/RoboTwin/README.md)).
- **X2Real:** Desktop (`serve_desktop.sh` / `eval_desktop_full.py`) and Mobile (`serve_mobile.sh` / `eval_mobile_full.py`) Policy Space v2 evaluation entries (see [evaluation/X2Real/README.md](evaluation/X2Real/README.md)).
- **RoboDojo / WET-OP Bench:** SageVLA-A2 entries under [`evaluation/`](evaluation/) coming soon (other existing folders in [`evaluation/`](evaluation/) are for [InternVLA-A1.5](README_InternVLA-A1.5.md)).

```python
from lerobot.policies.sagevla_a2 import SageVLAA2Policy

policy = SageVLAA2Policy.from_pretrained("InternRobotics/SageVLA-A2-base").to("cuda").eval()
actions, future_tokens, language_ids = policy.model.sample_actions(
    batch, inference_order="action_first", return_future_tokens=True, return_subtask_ids=True
)
```

---

## Previous Models

| Model | Highlights | Links |
|---|---|---|
| **InternVLA-A1.5** | Understanding, latent foresight (WAN2.2 supervision), and action | [README](README_InternVLA-A1.5.md) · [`internvla-a15` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/internvla-a15) · [`internvla_a1_5`](src/lerobot/policies/internvla_a1_5) |
| **InternVLA-A1** | Understanding, generation, and action for robotic manipulation | [`InternVLA-A1` branch](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/InternVLA-A1) |

## License and Citation

Released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). If our work helps your research, please consider citing:

```BibTeX
@article{sagevla_a2_2026,
  title   = {SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning},
  author  = {Ma, Haoxiang and Jiang, Jiahao and He, Liqun and Xu, Xiaoxu and Zhou, Yuxiang and He, Ziyan and Cao, Jiafei and Peng, Jiaqi and Liu, Hangxu and Li, Guosheng and Zhaxizhuoma and Zhang, Hongtao and Tang, Yili and Zhou, Yunsong and Tian, Yang and Cai, Junhao and Zhu, Yangkun and Gao, Yuan and Gao, Xing and Zhou, Dongzhan and Zhou, Ming and Shen, Chunhua and Mu, Yao and Zhang, Weinan},
  journal = {arXiv preprint arXiv:2612.06090},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.06090}
}

@article{internvla_a15,
  title   = {InternVLA-A1.5: Unifying Understanding, Latent Foresight, and Action for Compositional Generalization},
  author  = {Ma, Haoxiang and Cai, Junhao and Xu, Xiaoxu and Li, Hao and Yang, Yuyin and Tian, Yang and Cao, Jiafei and Zhu, Hongrui and Qiu, Zherui and others},
  journal = {arXiv preprint arXiv:2607.04988},
  year    = {2026}
}

@article{internvla_a1,
  title   = {InternVLA-A1: Unifying Understanding, Generation and Action for Robotic Manipulation},
  author  = {Cai, Junhao and Cai, Zetao and Cao, Jiafei and Chen, Yilun and He, Zeyu and Jiang, Lei and Li, Hang and Li, Hengjie and Li, Yang and Liu, Yufei and others},
  journal = {arXiv preprint arXiv:2601.02456},
  year    = {2026}
}
```

## Contact & Acknowledgments

For questions, feedback, or discussion, feel free to open a [GitHub Issue](https://github.com/Sage-PhysicalAI/SageVLA-A-series/issues), email [mahaoxiang@pjlab.org.cn](mailto:mahaoxiang@pjlab.org.cn), or scan the WeChat QR code below to join our discussion group:

<p align="left">
  <img src="assets/wechat_group_qr.png" alt="SageVLA-A2 WeChat Discussion Group QR Code" width="180" />
</p>

Built upon [LeRobot](https://github.com/huggingface/lerobot), [openpi](https://github.com/Physical-Intelligence/openpi), [InternVLA-A1](https://github.com/InternRobotics/InternVLA-A1), [Qwen3.5](https://github.com/QwenLM/Qwen3), [FAST](https://huggingface.co/physical-intelligence/fast), [IBQ](https://github.com/TencentARC/SEED-Voken), and [Wan2.2](https://github.com/Wan-Video/Wan2.2).
