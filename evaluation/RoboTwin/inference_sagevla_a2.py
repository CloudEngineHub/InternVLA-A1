#!/usr/bin/env python
"""RoboTwin 2.0 closed-loop evaluation of SageVLA-A2 (one task per call, see eval_sagevla_a2.sh).

The policy sees what it saw in training: the head-camera history clip replayed on the training grid
(``hist_slot_indices``), the instruction and the three current views; the expert's chunk is in the reordered
training layout, so it goes through the inverse ``schema.action_reorder`` before unnormalizing.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import shutil
import sys
import traceback
from collections import deque
from pathlib import Path

import imageio
import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOTWIN_ROOT = REPO_ROOT / "third_party" / "RoboTwin"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lerobot.configs.policies import PreTrainedConfig
from lerobot.dataset_schemas import get_schema
from lerobot.datasets.utils import load_json
from lerobot.policies.sagevla_a2 import SageVLAA2Config, SageVLAA2Policy
from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform
from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import ContextSlot
from lerobot.transforms.core import (
    NormalizeTransformFn,
    PadStateAndActionTransformFn,
    RemapImageKeyTransformFn,
    ReorderStateActionTransform,
    ResizeImagesToLongSideFn,
    UnNormalizeTransformFn,
    compose,
)
from lerobot.transforms.utils import resize_to_long_side
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

TASK_NAMES = [
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RoboTwin evaluation for SageVLA-A2 policies.")
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, default=Path("outputs/robotwin/sagevla_a2"))
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--task-idx", type=int, default=0)
    parser.add_argument("--instruction-type", default="unseen")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-key", default="aloha")
    parser.add_argument("--action-mode", choices=("delta", "abs"), default="delta")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--infer-horizon", type=int, default=20)
    parser.add_argument("--no-history", action="store_true", help="evaluate without the history clip")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def require_robotwin():
    if not (ROBOTWIN_ROOT / "envs").exists():
        raise RuntimeError(
            "RoboTwin is not initialized. Run `git submodule update --init third_party/RoboTwin` "
            "and install RoboTwin dependencies first."
        )

    for path in [
        ROBOTWIN_ROOT,
        ROBOTWIN_ROOT / "policy",
        ROBOTWIN_ROOT / "description" / "utils",
    ]:
        if str(path) not in sys.path:
            sys.path.append(str(path))

    from envs import CONFIGS_PATH
    from envs.utils.create_actor import UnStableError
    from generate_episode_instructions import generate_episode_descriptions

    return CONFIGS_PATH, UnStableError, generate_episode_descriptions


def get_embodiment_config(robot_file: str):
    robot_config_file = Path(robot_file) / "config.yml"
    with open(robot_config_file, "r", encoding="utf-8") as f:
        return OmegaConf.load(f)


def make_env(task_name: str):
    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def build_task_args(task_config: str, task_name: str, configs_path: str):
    with open(ROBOTWIN_ROOT / "task_config" / f"{task_config}.yml", "r", encoding="utf-8") as f:
        task_args = OmegaConf.to_container(OmegaConf.load(f), resolve=True)

    with open(configs_path + "_embodiment_config.yml", "r", encoding="utf-8") as f:
        embodiment_types = OmegaConf.to_container(OmegaConf.load(f), resolve=True)
    with open(configs_path + "_camera_config.yml", "r", encoding="utf-8") as f:
        camera_cfg = OmegaConf.to_container(OmegaConf.load(f), resolve=True)

    def get_embodiment_file(embodiment_type):
        robot_file = embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise RuntimeError(f"No embodiment file for {embodiment_type}")
        return robot_file

    embodiment_type = task_args["embodiment"]
    head_camera_type = task_args["camera"]["head_camera_type"]
    task_args["head_camera_h"] = camera_cfg[head_camera_type]["h"]
    task_args["head_camera_w"] = camera_cfg[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        robot_file = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[0]))
        task_args["left_robot_file"] = robot_file
        task_args["right_robot_file"] = robot_file
        task_args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        task_args["left_robot_file"] = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[0]))
        task_args["right_robot_file"] = str(ROBOTWIN_ROOT / get_embodiment_file(embodiment_type[1]))
        task_args["embodiment_dis"] = embodiment_type[2]
        task_args["dual_arm_embodied"] = False
    else:
        raise RuntimeError("RoboTwin embodiment list must contain 1 or 3 items.")

    task_args["left_embodiment_config"] = get_embodiment_config(task_args["left_robot_file"])
    task_args["right_embodiment_config"] = get_embodiment_config(task_args["right_robot_file"])
    task_args["task_name"] = task_name
    task_args["task_config"] = task_config
    task_args["eval_mode"] = True
    return task_args


class SageVLAA2Controller:
    """Observation -> action for one RoboTwin episode: the history clip, the prompt and the expert chunk."""

    def __init__(self, args: argparse.Namespace):
        config = PreTrainedConfig.from_pretrained(args.ckpt_path)
        if not isinstance(config, SageVLAA2Config):
            raise ValueError(f"Checkpoint policy.type must be 'sagevla_a2', got {config.type!r}.")
        config.device, config.attn_implementation = None, "sdpa"
        self.device = torch.device("cuda")
        self.policy = SageVLAA2Policy.from_pretrained(args.ckpt_path, config=config).to(self.device).eval()
        self.config, self.args = config, args
        self.schema = schema = get_schema(args.stats_key)
        stats = load_json(args.ckpt_path / "stats.json")[args.stats_key]
        stats = {key: {name: np.asarray(stats[key][name]) for name in ("mean", "std")} for key in (OBS_STATE, ACTION)}
        self.input_transforms = compose([
            ResizeImagesToLongSideFn(long_side=config.image_resize_long_side, mapping=schema.image_mapping),
            RemapImageKeyTransformFn(mapping=schema.image_mapping),
            NormalizeTransformFn(selected_keys=[OBS_STATE], norm_stats=stats),
            PadStateAndActionTransformFn(max_state_dim=config.max_state_dim, max_action_dim=config.max_action_dim),
            ReorderStateActionTransform(state_reorder=schema.state_reorder, action_reorder=schema.action_reorder),
        ])
        self.unnormalize = UnNormalizeTransformFn(selected_keys=[ACTION], norm_stats=stats)
        self.processor = make_processor_transform(config)
        self.processor.action_mode = schema.action_mode
        self.clip_long_side = config.context_resize_long_side or config.image_resize_long_side
        self.reset()

    def reset(self):
        self.policy.reset()
        self.plan = deque()
        self.history = {}  # step -> resized head frame

    def observe(self, observation: dict, step: int):
        """Record the head frame of every control step for the history clip."""
        if not self.args.no_history:
            image = image_chw(observation["observation"]["head_camera"]["rgb"])
            self.history[step] = resize_to_long_side(image, self.clip_long_side, "bilinear")

    def action(self, observation: dict, instruction: str, step: int) -> np.ndarray:
        if not self.plan:
            sample = {
                OBS_STATE: torch.from_numpy(observation["joint_action"]["vector"]).float(),
                ACTION: torch.zeros(self.config.chunk_size, 14),
                "task": instruction,
            }
            for name, camera in (("cam_high", "head_camera"), ("cam_left_wrist", "left_camera"),
                                 ("cam_right_wrist", "right_camera")):
                sample[f"{OBS_IMAGES}.{name}"] = image_chw(observation["observation"][camera]["rgb"])
            sample = self.input_transforms(sample)
            sample.pop(ACTION)  # only lets the shared pad/reorder transforms run
            indices = [] if self.args.no_history else hist_slot_indices(
                step, 0, count=self.config.context_slot_count, stride=self.config.context_slot_stride,
                pin_first_frame=self.config.pin_first_frame,
            )
            history = [ContextSlot(image=self.history[index], frame_index=index) for index in indices]
            model_input = self.processor.build_inference(sample, history=history, generate=())
            batch = {key: value.unsqueeze(0).to(self.device) for key, value in model_input.items()}
            with torch.no_grad():
                predicted = self.policy.model.sample_actions(batch)[0, : self.args.infer_horizon].float().cpu()
            predicted = inverse_reorder(predicted, self.schema.action_reorder, 14)
            predicted = self.unnormalize({ACTION: predicted})[ACTION]
            if self.args.action_mode == "delta":  # arm joints are deltas to the chunk's initial state
                current = torch.from_numpy(observation["joint_action"]["vector"]).float()
                current[6] = current[13] = 0.0
                predicted = predicted + current
            self.plan.extend(predicted.numpy())
        action = self.plan.popleft()
        action[6] = np.clip(action[6], 0, 1)
        action[13] = np.clip(action[13], 0, 1)
        return action


def image_chw(rgb: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(rgb).permute(2, 0, 1).contiguous().float() / 255.0


def inverse_reorder(actions: torch.Tensor, reorder, width: int) -> torch.Tensor:
    """Undo ``ReorderStateActionTransform``: dst slices back to their src positions."""
    if not reorder:
        return actions[..., :width]
    restored = actions.new_zeros((*actions.shape[:-1], width))
    for src_start, src_end, dst_start, dst_end in reorder:
        restored[..., src_start:src_end] = actions[..., dst_start:dst_end]
    return restored


def save_replay_video(video_path: Path, replay_images: list[np.ndarray], fps: int):
    video_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(video_path, replay_images, fps=fps)


def maybe_close_env(task_env, *, clear_cache: bool = False):
    try:
        task_env.close_env(clear_cache=clear_cache)
    except TypeError:
        task_env.close_env()
    except Exception:
        logging.debug("Failed to close RoboTwin env cleanly.", exc_info=True)


def infer_once(args: argparse.Namespace):
    if not 0 <= args.task_idx < len(TASK_NAMES):
        raise IndexError(f"task_idx must be in [0, {len(TASK_NAMES) - 1}], got {args.task_idx}")

    configs_path, unstable_error, generate_episode_descriptions = require_robotwin()
    task_name = TASK_NAMES[args.task_idx]
    task_args = build_task_args(args.task_config, task_name, configs_path)
    task_env = make_env(task_name)
    controller = SageVLAA2Controller(args)

    task_env.suc = 0
    task_env.test_num = 0
    np.random.seed(args.seed)

    seed_start = 100000 * (1 + args.seed)
    seed_cursor = seed_start
    episode_id = 0
    clear_cache_freq = task_args["clear_cache_freq"]
    successful_seed_count = 0

    while successful_seed_count < args.num_episodes:
        render_freq = task_args["render_freq"]
        task_args["render_freq"] = 0
        seed_value = seed_cursor

        try:
            task_env.setup_demo(now_ep_num=episode_id, seed=seed_value, is_test=True, **task_args)
            episode_info = task_env.play_once()
            maybe_close_env(task_env)
        except unstable_error as exc:
            logging.warning("Skipping unstable seed for task=%s seed=%s: %s", task_name, seed_value, exc)
            maybe_close_env(task_env)
            seed_cursor += 1
            task_args["render_freq"] = render_freq
            continue
        except Exception:
            logging.error("Expert rollout failed for task=%s seed=%s", task_name, seed_value)
            logging.error(traceback.format_exc())
            maybe_close_env(task_env)
            seed_cursor += 1
            task_args["render_freq"] = render_freq
            continue

        task_args["render_freq"] = render_freq
        if not (task_env.plan_success and task_env.check_success()):
            seed_cursor += 1
            continue
        successful_seed_count += 1
        task_env.setup_demo(now_ep_num=episode_id, seed=seed_value, is_test=True, **task_args)

        descriptions = generate_episode_descriptions(task_name, [episode_info["info"]], args.num_episodes)
        instruction = str(np.random.choice(descriptions[0][args.instruction_type]))
        task_env.set_instruction(instruction=instruction)

        controller.reset()
        replay_images: list[np.ndarray] = []
        success, step = False, 0
        while task_env.take_action_cnt < task_env.step_lim:
            observation = task_env.get_obs()
            controller.observe(observation, step)
            replay_images.append(observation["observation"]["head_camera"]["rgb"])
            task_env.take_action(controller.action(observation, task_env.get_instruction(), step), action_type="qpos")
            step += 1
            if task_env.eval_success:
                success = True
                break

        if success:
            task_env.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        suffix = "success" if success else "failure"
        save_replay_video(args.video_dir / f"{suffix}_{successful_seed_count}.mp4", replay_images, args.fps)

        episode_id += 1
        maybe_close_env(task_env, clear_cache=((successful_seed_count + 1) % clear_cache_freq == 0))
        if getattr(task_env, "render_freq", 0):
            task_env.viewer.close()

        task_env.test_num += 1
        print(
            f"\033[93m{task_name}\033[0m | \033[92m{task_args['task_config']}\033[0m\n"
            f"Success rate: \033[96m{task_env.suc}/{task_env.test_num}\033[0m => "
            f"\033[95m{round(task_env.suc / task_env.test_num * 100, 1)}%\033[0m, "
            f"current seed: \033[90m{seed_cursor}\033[0m\n"
        )
        seed_cursor += 1


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
    logging.getLogger("curobo").setLevel(logging.WARNING)

    if args.video_dir.exists():
        shutil.rmtree(args.video_dir)
    args.video_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Starting RoboTwin inference for SageVLA-A2.")
    logging.info("task_idx=%s ckpt=%s output=%s", args.task_idx, args.ckpt_path, args.video_dir)
    infer_once(args)


if __name__ == "__main__":
    main()
