# X2Real Evaluation (SageVLA-A2)

Closed-loop evaluation of **SageVLA-A2** on [X2Real](https://github.com/X-Square-Robot/x2real) (`artixon_arm6a_tabletop` Desktop and `quanta_x1_mobile` Mobile ID benchmarks) over the official Policy Space v2 WebSocket protocol without modifying upstream `x2real`.

## Paper Results (ID Split)

Evaluated with the default configurations in this directory (`action_first` Direct decoding; `subtask` for Desktop, `auto_mobile_memory` for Mobile; official X2Real Table 1 / Table 2 ID protocol):

| Track | Checkpoint | SR (%) | Score (/100) |
|---|---|---:|---:|
| **Desktop Reasoning** (4 subcategories) | [`InternRobotics/SageVLA-A2-X2Real-Desktop`](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Desktop) | **68.82** | 77.66 |
| **Desktop Manipulation** (4 subcategories) | [`InternRobotics/SageVLA-A2-X2Real-Desktop`](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Desktop) | **52.33** | **59.16** |
| **Desktop Overall** (Table 1 Hierarchical Avg.) | [`InternRobotics/SageVLA-A2-X2Real-Desktop`](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Desktop) | **60.58** | **68.41** |
| **Mobile Operation** (Table 2, 3-task Avg.) | [`InternRobotics/SageVLA-A2-X2Real-Mobile`](https://huggingface.co/InternRobotics/SageVLA-A2-X2Real-Mobile) | **76.67** | **87.67** |

---

## Setup

Two separate environments are used:

1. **Policy environment (`sagevla`):** Set up SageVLA-A2 following [tutorials/installation.md](../../tutorials/installation.md), then install the Policy Space runtime used by X2Real (e.g., from your `x2real` checkout's `policy_space` dependency).
2. **Simulator environment (`manaenv`):** Clone official [X-Square-Robot/x2real](https://github.com/X-Square-Robot/x2real) (**commit `4b89127` or newer**, which includes Desktop 14-D joint action support, `pick_by_attribute` asset resolution, mobile RGB camera fix, and epoch-dated texture repair) and download `x2real-assets` per the upstream README.

Export the simulator and asset paths before running:

```bash
export X2REAL_ROOT=/path/to/x2real
export MANAENV_ASSET_ROOT=/path/to/x2real-assets
```

If your conda installation or environment names differ from `$HOME/miniconda3` (`sagevla` / `manaenv`), set `CONDA_ROOT`, `CONDA_ENV`, `X2REAL_SIM_CONDA_ENV`, or override the Python binaries directly via `X2REAL_MODEL_PYTHON` and `X2REAL_SIM_PYTHON`.

---

## Single-Task Quick Evaluation

### Desktop (`artixon_arm6a_tabletop`, 14-D joint `delta`)

Terminal 1 — start the Policy Space server (defaults to `InternRobotics/SageVLA-A2-X2Real-Desktop`, port `8001`):

```bash
X2REAL_CHECKPOINT=InternRobotics/SageVLA-A2-X2Real-Desktop \
  bash evaluation/X2Real/serve_desktop.sh
```

Terminal 2 — run one Desktop task:

```bash
bash evaluation/X2Real/eval_desktop.sh \
  --board artixon_arm6a_tabletop \
  --env artixon_arm6a_G_handover_id_env \
  --num-episodes 40 --seed 42 \
  --save-path outputs/x2real/desktop_single \
  --server-address 127.0.0.1 --server-port 8001
```

### Mobile (`quanta_x1_mobile`, 26-D whole-body EEF `abs`)

Terminal 1 — start the Mobile Policy Space server (defaults to `InternRobotics/SageVLA-A2-X2Real-Mobile`, port `8002`):

```bash
X2REAL_CHECKPOINT=InternRobotics/SageVLA-A2-X2Real-Mobile \
  bash evaluation/X2Real/serve_mobile.sh
```

Terminal 2 — run one Mobile task (`eval_mobile.sh` defaults to `--timeout-s 90` to match X2Real Table 2):

```bash
bash evaluation/X2Real/eval_mobile.sh \
  --board quanta_x1_mobile \
  --env quanta_x1_G_move_bottle_to_bin_id_env \
  --num-episodes 40 --seed 42 \
  --save-path outputs/x2real/mobile_single \
  --server-address 127.0.0.1 --server-port 8002
```

---

## Full ID Benchmark (Multi-GPU + Resume)

Use `eval_desktop_full.py` (38 cases × 40 episodes = 1,520 episodes) and `eval_mobile_full.py` (3 tasks × 40 episodes = 120 episodes) from the `manaenv` Python environment:

```bash
# Inspect the official case list without launching Isaac Sim
python evaluation/X2Real/eval_desktop_full.py --plan --x2real-root "$X2REAL_ROOT"

# Run full Desktop ID suite across GPUs 0..3
python evaluation/X2Real/eval_desktop_full.py \
  --checkpoint InternRobotics/SageVLA-A2-X2Real-Desktop \
  --x2real-root "$X2REAL_ROOT" \
  --gpus 0,1,2,3 --workers-per-gpu 1 \
  --run-dir outputs/x2real/desktop_full_id

# Resume an interrupted run cleanly
python evaluation/X2Real/eval_desktop_full.py \
  --checkpoint InternRobotics/SageVLA-A2-X2Real-Desktop \
  --x2real-root "$X2REAL_ROOT" \
  --gpus 0,1,2,3 --workers-per-gpu 1 \
  --run-dir outputs/x2real/desktop_full_id --resume

# Run full Mobile ID suite across GPUs 0..2
python evaluation/X2Real/eval_mobile_full.py \
  --checkpoint InternRobotics/SageVLA-A2-X2Real-Mobile \
  --x2real-root "$X2REAL_ROOT" \
  --gpus 0,1,2 --workers-per-gpu 1 \
  --run-dir outputs/x2real/mobile_full_id
```

When all cases finish, the runner writes `desktop_summary.json` / `mobile_summary.json` including the official Table 1 / Table 2 hierarchical macro-averages. You can also recompute or print the summary at any time:

```bash
python evaluation/X2Real/eval_report.py --run-dir outputs/x2real/desktop_full_id
```

---

## Environment Variables & Notes

| Variable | Default | Description |
|---|---|---|
| `X2REAL_CHECKPOINT` | `InternRobotics/SageVLA-A2-X2Real-{Desktop,Mobile}` | Local checkpoint directory or HuggingFace repo ID |
| `X2REAL_LANGUAGE_MODE` | `auto` | Under `auto`: Desktop uses `subtask` (Direct); Mobile uses `auto_mobile_memory`. Explicit options: `subtask`, `scene_subtask`, `memory_scene_subtask`, `auto_mobile_memory`, `action_only` |
| `X2REAL_INFERENCE_ORDER` | `auto` (`action_first`) | `action_first` (Direct) or `future_first` (IDM) |
| `X2REAL_ATTN_IMPLEMENTATION` | `sdpa` | Attention backend (`sdpa`, `flash_attention_2`, or `auto`) |
| `X2REAL_ACTION_MODE` | `delta` (Desktop) / `abs` (Mobile) | Override if evaluating a custom checkpoint |
| `X2REAL_MOBILE_MODEL_HZ` | `60` | Mobile training control rate; resampled to 30 Hz (`action_horizon=25`, `execute_horizon=15`, history `step_scale=2`) |
| `X2REAL_LOG_SUBTASK` | `0` | Set to `1` to print decoded text reasoning per chunk |

- **Headless Docker Vulkan ICD note:** If your container ships an empty `/etc/vulkan/icd.d/nvidia_icd.json` and Isaac Sim fails Vulkan initialization, create a temporary ICD JSON pointing to `libGLX_nvidia.so.0` and export `VK_ICD_FILENAMES` before launching evaluation.
- **Unit tests (CPU-only):**

```bash
PYTHONPATH=src:. pytest evaluation/X2Real/tests/test_x2real_eval.py
```
