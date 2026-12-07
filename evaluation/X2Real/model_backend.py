"""SageVLA-A2 policy adapter for X2Real Desktop (14-D joint) and Mobile (26-D EEF).

All inputs here follow the training dataset's state and camera ordering, and
outputs are returned in the same physical action space (14-D desktop joint or
26-D mobile pose9 EEF) for ``X2RealGateway`` to resample and wrap.

Default inference modes reproduce the paper Table 1 / Table 2 setup:
  - Desktop (``InternRobotics/SageVLA-A2-X2Real-Desktop``): ``action_first`` + ``subtask``
  - Mobile  (``InternRobotics/SageVLA-A2-X2Real-Mobile``):  ``action_first`` + ``auto_mobile_memory``
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F

ROBOT_TYPES = {
    "desktop": "x2robot_dreamzero_dual_arm_joint",
    "mobile_eef": "ex001_mobile_gripper_g",
}
DEFAULT_ACTION_MODES = {
    "desktop": "delta",
    "mobile_eef": "abs",
}
IMAGE_NAMES = {"face": "faceImg", "left": "leftImg", "right": "rightImg"}

_VALID_LANGUAGE_MODES = (
    "subtask",
    "scene_subtask",
    "memory_scene_subtask",
    "auto_mobile_memory",
    "action_only",
)
_VALID_INFERENCE_ORDERS = ("action_first", "future_first")


def resolve_checkpoint_dir(checkpoint: str | Path) -> Path:
    """Resolve a local checkpoint path or download a HuggingFace repo ID into the local cache."""
    raw = str(checkpoint).strip()
    local = Path(raw).expanduser()
    if local.is_dir():
        if (local / "pretrained_model").is_dir():
            return (local / "pretrained_model").resolve()
        return local.resolve()
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    downloaded = Path(snapshot_download(repo_id=raw, local_files_only=offline))
    if (downloaded / "pretrained_model").is_dir():
        return (downloaded / "pretrained_model").resolve()
    return downloaded.resolve()


def resolve_language_mode(platform: str, config, raw_mode: str | None = "auto") -> str:
    """Resolve ``X2REAL_LANGUAGE_MODE`` with paper defaults under ``auto``.

    - If the checkpoint has ``generate_subtask=False``, defaults to ``action_only``.
    - Desktop defaults to ``subtask`` (Direct mode, skipping ``Memory`` and ``Scene``).
    - Mobile defaults to ``auto_mobile_memory`` when trained with ``Memory + Scene + Subtask``
      (odometry-gated: initial navigation emits ``Scene + Subtask``, then ``Memory + Scene + Subtask``).
    """
    mode = (raw_mode or "auto").strip().lower()
    if mode == "auto":
        if not getattr(config, "generate_subtask", True):
            return "action_only"
        if platform == "mobile_eef":
            scene_p = float(getattr(config, "scene_probability", 0.0) or 0.0)
            mem_p = float(getattr(config, "memory_probability", 0.0) or 0.0)
            if scene_p >= 1.0 and mem_p >= 1.0:
                return "auto_mobile_memory"
            if scene_p >= 1.0:
                return "scene_subtask"
        return "subtask"
    if mode not in _VALID_LANGUAGE_MODES:
        raise ValueError(f"Unsupported X2REAL_LANGUAGE_MODE={mode!r}; expected 'auto' or {_VALID_LANGUAGE_MODES}")
    return mode


def resolve_inference_order(config, raw_order: str | None = "auto") -> str:
    """Resolve ``X2REAL_INFERENCE_ORDER`` (``auto``, ``action_first``, or ``future_first``)."""
    order = (raw_order or "auto").strip().lower()
    if order == "auto":
        order = str(getattr(config, "inference_order", "action_first") or "action_first").strip().lower()
    if order not in _VALID_INFERENCE_ORDERS:
        raise ValueError(f"Unsupported X2REAL_INFERENCE_ORDER={order!r}; expected 'auto' or {_VALID_INFERENCE_ORDERS}")
    if order == "future_first" and not getattr(config, "predict_future_images", False):
        raise ValueError("X2REAL_INFERENCE_ORDER=future_first requires a checkpoint trained with predict_future_images=True")
    return order


def parse_future_views(
    raw_views: str | None,
    max_predicted_views: int,
    available_views: tuple[int, ...] = (0, 1, 2),
) -> tuple[int, ...] | None:
    """Parse ``X2REAL_FUTURE_VIEWS`` (e.g. ``'0'`` or ``'0,1'``); ``None``/``'auto'`` keeps default."""
    if raw_views is None:
        return None
    token = raw_views.strip().lower()
    if not token or token == "auto":
        return None
    try:
        views = tuple(int(part.strip()) for part in token.split(","))
    except ValueError as exc:
        raise ValueError(f"X2REAL_FUTURE_VIEWS must be comma-separated camera indices, got {raw_views!r}") from exc
    if not views or len(set(views)) != len(views):
        raise ValueError(f"X2REAL_FUTURE_VIEWS must be non-empty unique indices, got {raw_views!r}")
    if any(v not in available_views for v in views):
        raise ValueError(f"X2REAL_FUTURE_VIEWS={views} contains views outside available {available_views}")
    if len(views) > max_predicted_views:
        raise ValueError(f"X2REAL_FUTURE_VIEWS={views} exceeds max_predicted_views={max_predicted_views}")
    return views


def _configure_model(config) -> None:
    # Some official Desktop task instructions exceed an 850-token prompt budget.
    config.max_prompt_tokens = max(int(getattr(config, "max_prompt_tokens", 900)), 900)
    attention = os.environ.get("X2REAL_ATTN_IMPLEMENTATION", "sdpa").strip()
    if attention and attention.lower() != "auto":
        config.attn_implementation = attention
    vlm_override = os.environ.get("X2REAL_VLM_MODEL_PATH", "").strip()
    if vlm_override:
        config.vlm_model_name_or_path = vlm_override
    ibq_override = os.environ.get("X2REAL_IBQ_MODEL_PATH", "").strip()
    if ibq_override:
        config.ibq_model_name_or_path = ibq_override


def _resolve_action_and_norm_mode(checkpoint: Path, platform: str) -> tuple[str, str]:
    action_mode = os.environ.get("X2REAL_ACTION_MODE", "").strip().lower()
    norm_mode = os.environ.get("X2REAL_NORM_MODE", "").strip().lower()
    train_cfg_path = checkpoint / "train_config.json"
    if (not action_mode or not norm_mode) and train_cfg_path.is_file():
        raw = json.loads(train_cfg_path.read_text(encoding="utf-8"))
        dataset_cfg = raw.get("dataset") if isinstance(raw, dict) else None
        if isinstance(dataset_cfg, dict):
            if not action_mode and dataset_cfg.get("action_mode"):
                action_mode = str(dataset_cfg["action_mode"]).strip().lower()
            if not norm_mode and dataset_cfg.get("norm_mode"):
                norm_mode = str(dataset_cfg["norm_mode"]).strip().lower()
    action_mode = action_mode or DEFAULT_ACTION_MODES[platform]
    norm_mode = norm_mode or "mean_std"
    if action_mode not in ("delta", "abs"):
        raise ValueError(f"Unsupported action mode {action_mode!r}; expected 'delta' or 'abs'")
    return action_mode, norm_mode


def inverse_reorder(action: torch.Tensor, reorder, width: int) -> torch.Tensor:
    """Undo ``ReorderStateActionTransform``: map padded expert output back to raw action dims."""
    if not reorder:
        if action.shape[-1] < width:
            raise ValueError("action output is narrower than the raw action")
        return action[..., :width].clone()
    result = action.new_zeros((*action.shape[:-1], width))
    covered = set()
    for src_start, src_end, dst_start, dst_end in reorder:
        if not (0 <= src_start < src_end <= width and 0 <= dst_start < dst_end <= action.shape[-1]):
            raise ValueError("action reorder slice is out of bounds")
        if src_end - src_start != dst_end - dst_start:
            raise ValueError("action reorder slice lengths differ")
        indices = set(range(src_start, src_end))
        if covered & indices:
            raise ValueError("action reorder maps a raw dimension more than once")
        covered |= indices
        result[..., src_start:src_end] = action[..., dst_start:dst_end]
    if covered != set(range(width)):
        raise ValueError("action reorder does not cover all raw dimensions")
    return result


def restore_absolute(
    action: torch.Tensor,
    state: torch.Tensor,
    mask: torch.Tensor,
    relative_pose_slices: tuple[tuple[int, int], ...] = (),
) -> torch.Tensor:
    """Convert delta action dimensions (and optional SE(3) pose9 slices) relative to chunk start state."""
    if action.shape[-1] != state.numel() or mask.numel() != state.numel():
        raise ValueError("action, state and delta mask widths do not match")
    effective_mask = mask.to(device=action.device, dtype=torch.bool).clone()
    for start, end in relative_pose_slices:
        effective_mask[start:end] = False
    restored = action + state.to(action) * effective_mask.to(dtype=action.dtype)
    if relative_pose_slices:
        from lerobot.utils.rotation import compose_relative_pose_rot6d

        restored = restored.clone()
        state_dev = state.to(action)
        for start, end in relative_pose_slices:
            restored[..., start:end] = compose_relative_pose_rot6d(
                state_dev[None, ..., start:end], action[..., start:end]
            )
    return restored


def _image_tensor(image: np.ndarray) -> torch.Tensor:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise ValueError("image must be HWC uint8 RGB")
    return torch.from_numpy(np.array(array, dtype=np.uint8, copy=True)).permute(2, 0, 1).float() / 255.0


class SageVLAA2X2RealPolicy:
    """Single-episode, single-environment SageVLA-A2 inference backend for X2Real.

    ``observe`` must be called once per observation frame (20 Hz for Desktop,
    30 Hz with ``step_scale=2`` for 60 Hz Mobile), including the frame supplied
    to ``predict``. Call ``reset`` at each episode boundary.
    """

    def __init__(self, checkpoint: str | Path, platform: str, device: str = "cuda:0") -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.dataset_schemas import get_schema
        from lerobot.policies.sagevla_a2 import SageVLAA2Config, SageVLAA2Policy
        from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform
        from lerobot.transforms.core import (
            NormalizeTransformFn,
            RemapImageKeyTransformFn,
            ReorderStateActionTransform,
            ResizeImagesToLongSideFn,
            UnNormalizeTransformFn,
        )

        if platform not in ROBOT_TYPES:
            raise ValueError(f"Unknown X2Real platform: {platform!r}; expected {tuple(ROBOT_TYPES)}")
        self.platform = platform
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for model inference")

        ckpt_dir = resolve_checkpoint_dir(checkpoint)
        self.checkpoint = ckpt_dir
        self.schema = get_schema(ROBOT_TYPES[platform])
        self.width = len(self.schema.action_mask)
        self.action_mask = torch.as_tensor(self.schema.action_mask, dtype=torch.bool)
        self.relative_pose_slices = tuple(tuple(span) for span in (self.schema.relative_pose_slices or ()))
        self.action_mode, norm_mode = _resolve_action_and_norm_mode(ckpt_dir, platform)

        self.config = PreTrainedConfig.from_pretrained(ckpt_dir)
        if not isinstance(self.config, SageVLAA2Config):
            raise ValueError(f"Checkpoint policy.type must be 'sagevla_a2', got {getattr(self.config, 'type', None)!r}")
        _configure_model(self.config)
        self.config.device = None
        self.config.gradient_checkpointing = False

        self.inference_order = resolve_inference_order(self.config, os.environ.get("X2REAL_INFERENCE_ORDER", "auto"))
        self.config.inference_order = self.inference_order

        self.policy = SageVLAA2Policy.from_pretrained(ckpt_dir, config=self.config, strict=True)
        self.policy.to(self.device).eval()

        stats_path = ckpt_dir / "stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint stats.json: {stats_path}")
        all_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        robot_key = ROBOT_TYPES[platform]
        if robot_key not in all_stats:
            raise KeyError(f"stats.json does not contain {robot_key!r}; available keys: {sorted(all_stats)}")
        raw_stats = all_stats[robot_key]
        stats = {
            k: {name: np.asarray(value, dtype=np.float32) for name, value in raw_stats[k].items()}
            for k in ("observation.state", "action")
        }
        for key in stats:
            if len(stats[key]["mean"]) != self.width:
                raise ValueError(f"{key} statistics width does not match {platform} ({self.width})")

        self.normalize = NormalizeTransformFn(selected_keys=["observation.state"], mode=norm_mode, norm_stats=stats)
        self.unnormalize = UnNormalizeTransformFn(selected_keys=["action"], mode=norm_mode, norm_stats=stats)
        self.reorder = ReorderStateActionTransform(state_reorder=self.schema.state_reorder)
        self.remap = RemapImageKeyTransformFn(mapping=self.schema.image_mapping)
        self.resize = ResizeImagesToLongSideFn(
            long_side=self.config.image_resize_long_side, mapping=self.schema.image_mapping
        )

        self.processor = make_processor_transform(self.config)
        self.processor.action_mode = getattr(self.schema, "action_mode", "joint")
        self.processor.available_view_indices = (0, 1, 2)
        self.processor._ensure_loaded()

        self.future_views = parse_future_views(
            os.environ.get("X2REAL_FUTURE_VIEWS"),
            int(getattr(self.processor, "max_predicted_views", 2)),
            tuple(self.processor.available_view_indices),
        )
        self.language_mode = resolve_language_mode(platform, self.config, os.environ.get("X2REAL_LANGUAGE_MODE", "auto"))
        self.log_subtask = os.environ.get("X2REAL_LOG_SUBTASK", "0").strip().lower() in {"1", "true", "yes"}
        self._step_scale = 1

        effective_views = (
            self.future_views
            if self.future_views is not None
            else tuple(self.processor.available_view_indices)[: int(getattr(self.processor, "max_predicted_views", 2))]
        )
        print(
            f"[SageVLA-A2 X2Real] platform={platform} action_mode={self.action_mode} "
            f"inference_order={self.inference_order} future_views={effective_views} "
            f"language_mode={self.language_mode}",
            flush=True,
        )
        self.reset()

    def _effective_context_stride(self) -> int:
        return max(1, int(round(self.config.context_slot_stride / self._step_scale)))

    def set_step_scale(self, step_scale: int) -> None:
        """Set model-steps per ``observe()``-step ratio (e.g. 2 for 60 Hz Mobile sampled at 30 Hz)."""
        self._step_scale = max(1, int(step_scale))
        maxlen = self.config.context_slot_count * self._effective_context_stride() + 1
        if hasattr(self, "history"):
            self.history = deque(self.history, maxlen=maxlen)

    def reset(self) -> None:
        self.policy.reset()
        self.history: deque[tuple[int, torch.Tensor]] = deque(
            maxlen=self.config.context_slot_count * self._effective_context_stride() + 1
        )
        self._first_frame: torch.Tensor | None = None
        self.last_step = -1
        self._in_initial_nav = True
        self._has_moved_base = False
        self._last_logged_lang: tuple[str, bool] | None = None

    def observe(self, images: Mapping[str, np.ndarray], step: int) -> None:
        from lerobot.transforms.utils import resize_to_long_side

        if step != self.last_step + 1:
            raise ValueError(f"observation steps must be consecutive from zero: got {step} after {self.last_step}")
        camera = ("face", "left", "right")[self.config.context_view_index]
        frame = _image_tensor(images[camera])
        clip_side = self.config.context_resize_long_side or self.config.image_resize_long_side
        frame = resize_to_long_side(frame, clip_side, self.resize.mode)
        if step == 0:
            self._first_frame = frame
        self.history.append((step, frame))
        self.last_step = step

    def _history_slots(self, step: int):
        from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices
        from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import ContextSlot

        frames = dict(self.history)
        if self._first_frame is not None:
            frames.setdefault(0, self._first_frame)
        indices = hist_slot_indices(
            step,
            0,
            count=self.config.context_slot_count,
            stride=self._effective_context_stride(),
            pin_first_frame=bool(getattr(self.config, "pin_first_frame", False)),
        )
        missing = [index for index in indices if index not in frames]
        if missing:
            raise RuntimeError(f"Missing history frames: {missing}")
        return [ContextSlot(image=frames[index], frame_index=index) for index in indices]

    def _advance_initial_nav_latch(self, state: torch.Tensor, step: int) -> None:
        """Match training boundaries: initial mobile navigation omits ``Memory``, then subsequent stages include it."""
        if not self._in_initial_nav:
            return
        if self.platform != "mobile_eef" or state.numel() < 23:
            self._in_initial_nav = False
            return
        vx, wz = float(state[20].item()), float(state[22].item())
        if abs(vx) > 0.08 or abs(wz) > 0.15:
            self._has_moved_base = True
        if (self._has_moved_base and step >= 60 and abs(vx) < 0.05 and abs(wz) < 0.10) or step >= 500:
            self._in_initial_nav = False

    def _language_request(self, state: torch.Tensor, step: int) -> tuple[dict[str, str] | None, tuple[str, ...] | None]:
        if not getattr(self.config, "generate_subtask", False) or self.language_mode == "action_only":
            return None, ()
        if self.language_mode == "auto_mobile_memory":
            self._advance_initial_nav_latch(state, step)
            if self._in_initial_nav:
                return None, ("Scene", "Subtask")
            return None, ("Memory", "Scene", "Subtask")
        if self.language_mode == "memory_scene_subtask":
            return None, ("Memory", "Scene", "Subtask")
        if self.language_mode == "scene_subtask":
            return None, ("Scene", "Subtask")
        return None, None  # default ("Subtask",)

    def _log_decoded_language(self, subtask_ids, step: int) -> None:
        if subtask_ids is None or not self.log_subtask:
            return
        from lerobot.policies.sagevla_a2.transform_sagevla_a2 import parse_language_segment

        decoded = self.processor._tokenizer.decode(subtask_ids[0].tolist(), skip_special_tokens=True)
        segment = parse_language_segment(decoded)
        subtask = segment.get("Subtask") or ""
        sig = (subtask, self._in_initial_nav)
        if sig != self._last_logged_lang:
            print(f"[SageVLA-A2 Lang step={step} nav0={int(self._in_initial_nav)}] {segment}", flush=True)
            self._last_logged_lang = sig

    @torch.no_grad()
    def predict(self, state, images: Mapping[str, np.ndarray], task: str, step: int) -> np.ndarray:
        if step != self.last_step:
            raise ValueError("Call observe for the current control frame before predict")
        state = torch.as_tensor(state, dtype=torch.float32).flatten()
        if state.numel() != self.width or not torch.isfinite(state).all():
            raise ValueError(f"Expected a finite {self.width}-dimensional raw state")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A task instruction is required")

        sample = {"observation.state": state.clone(), "task": task}
        for name, raw_name in IMAGE_NAMES.items():
            sample[f"observation.images.{raw_name}"] = _image_tensor(images[name])
        for transform in (self.resize, self.remap, self.normalize):
            sample = transform(sample)
        sample["observation.state"] = F.pad(sample["observation.state"], (0, self.config.max_state_dim - self.width))
        sample = self.reorder(sample)

        model_step = int(step) * self._step_scale
        language, generate = self._language_request(state, model_step)
        sample = self.processor.build_inference(
            sample,
            history=self._history_slots(step),
            include_task=True,
            inference_order=self.inference_order,
            view_indices=self.future_views,
            language=language,
            generate=generate,
        )
        batch = {key: value.unsqueeze(0).to(self.device) for key, value in sample.items()}
        if self.log_subtask:
            actions, subtask_ids = self.policy.model.sample_actions(
                batch,
                num_steps=self.config.num_inference_steps,
                inference_order=self.inference_order,
                return_subtask_ids=True,
            )
            self._log_decoded_language(subtask_ids, model_step)
            result = actions[0].float()
        else:
            result = self.policy.model.sample_actions(
                batch,
                num_steps=self.config.num_inference_steps,
                inference_order=self.inference_order,
            )[0].float()

        result = inverse_reorder(result, self.schema.action_reorder, self.width)
        result = self.unnormalize({"action": result})["action"]
        if self.action_mode == "delta":
            result = restore_absolute(result, state, self.action_mask, self.relative_pose_slices)
        if not torch.isfinite(result).all():
            raise RuntimeError("Policy produced non-finite X2Real actions")
        return result.cpu().numpy()
