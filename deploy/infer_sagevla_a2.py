"""Real-robot deployment of SageVLA-A2 on ARX ACone (ROS2) and ARX Lift-2 (ROS1).

    # Mode 1 (default): Text reasoning (Memory / Scene / Subtask) + continuous action chunk
    python deploy/infer_sagevla_a2.py --robot acone --ckpt <pretrained_model> \\
        --task "Use the left arm to place the bread slice on the plate, then use the right arm to add the beef patty"

    # Mode 2: Text + future-image reasoning (IDM: imagine future view via IBQ, then act)
    python deploy/infer_sagevla_a2.py --robot acone --ckpt <pretrained_model> \\
        --task "Use the right arm to pick up the starfruit and place it onto the plate to the right of the apple" \\
        --reasoning-mode text_image --save-future-dir outputs/deploy_future

    # Mode 3: Direct action only (no text or image generation; full CUDA-graph prefill + denoise)
    python deploy/infer_sagevla_a2.py --robot acone --ckpt <pretrained_model> \\
        --task "Use the right arm to grasp the cup and steadily pour the liquid into the glass beaker" \\
        --reasoning-mode none

* Supports three inference modes via ``--reasoning-mode {text,text_image,none}`` (default: ``text``):
  - ``text`` (default): greedy-decodes ``Memory``, ``Scene`` and ``Subtask`` in ``action_first`` order before
    running the 10-step flow-matching action expert (no IBQ codec loaded).
  - ``text_image``: decodes ``Memory / Scene / Subtask`` and imagines future camera views in ``future_first``
    (IDM) order via the frozen IBQ codec before action decoding.
  - ``none``: skips both text and image generation; both the VLM prefix (``PrefixGraph``) and the 10-step
    Euler denoise loop (``FlowSampler``) are captured as CUDA graphs (~129 ms per chunk on an RTX 5090).
* The history clip replays the robot's own head camera on the training grid ``t-15, t-30, ...``
  (``hist_slot_indices``), so an episode shorter than the full window simply has a shorter clip.
* Replanning can be pipelined (``--pipelined``): a worker thread predicts the next chunk while the arm
  executes the current one; the steps that went stale meanwhile are dropped.

The expert regresses the chunk after ``ReorderStateActionTransform``, so its 32-dim output goes through the
inverse ``schema.action_reorder`` before unnormalizing.  The VLM and the expert load in bf16; the small
state/action/time projections stay float32 as in training -- do not call ``policy.to(torch.bfloat16)``.
"""

import argparse
import contextlib
import logging
import queue
import select
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from omegaconf import OmegaConf

from lerobot.configs.policies import PreTrainedConfig
from lerobot.dataset_schemas import get_schema
from lerobot.datasets.utils import load_json
from lerobot.policies.sagevla_a2 import SageVLAA2Policy
from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform
from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices
from lerobot.policies.sagevla_a2.modeling_sagevla_a2 import (
    _flat_video_grid,
    _fp32_head,
    _inference_autocast,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
)
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import (
    CTX_TOKEN_END,
    CTX_TOKEN_START,
    ContextSlot,
    order_from_name,
)
from lerobot.policies.sagevla_a2.transform_sagevla_a2 import (
    PIXEL_VALUES_VIDEOS_KEY,
    VIDEO_GRID_THW_KEY,
    parse_language_segment,
)
from lerobot.transforms.core import (
    NormalizeTransformFn,
    RemapImageKeyTransformFn,
    ReorderStateActionTransform,
    ResizeImagesToLongSideFn,
    UnNormalizeTransformFn,
    compose,
)
from lerobot.transforms.utils import resize_to_long_side
from lerobot.utils.constants import ACTION, OBS_STATE

CONTROL_HZ = 30.0
# Failed replans in a row before giving up (an exception from the prefix or the sampler).
MAX_FAILURES = 10
# Per-tick joint displacement cap (radians) against the last commanded action, arm joints only.  Legit
# within-chunk steps measure ~0.02-0.08 rad at 30 Hz; 0.1 rad/step still allows 3 rad/s peaks.
MAX_JOINT_STEP = 0.1
# Chunk-shape warnings (no rejection): the first-step jump from the measured qpos and the largest step.
WARN_START_JUMP = 0.15
WARN_CHUNK_STEP = 0.15
# Max |graph - eager| on the normalized chunk at warmup before a CUDA graph is dropped (bf16, 10 Euler steps).
GRAPH_TOLERANCE = 5e-2
STAT_KEYS = ("min", "max", "mean", "std", "q01", "q99")


# ---------------------------------------------------------------------------
# Robots
# ---------------------------------------------------------------------------


class ACOne:
    """ARX ACone over ROS2; grippers are recorded in [-3.39, 0.04]."""

    robot_type = "arx_acone"
    config_path = "deploy/src/config/acone_ros2_config.yaml"
    raw_image_keys = ("images.rgb.head", "images.rgb.hand_left", "images.rgb.hand_right")
    home_left = [0, 0, 0, 0, 0, 0, -3.4]
    home_right = [0, 0, 0, 0, 0, 0, -3.4]

    def __init__(self, config):
        import rclpy  # imported here so the script loads without ROS (offline checks)

        from deploy.src.acone.ros2_operator import Rate, RosOperator

        rclpy.init()
        self.rclpy = rclpy
        self.ros_operator = RosOperator(config, in_collect=False)
        self.rate = Rate(config.frame_rate)
        threading.Thread(target=rclpy.spin, args=(self.ros_operator,), daemon=True).start()

    def get_observation(self):
        while self.rclpy.ok():
            obs = self.ros_operator.get_observation()
            if obs:
                return obs
            print("sync fail")
            self.rate.sleep()

    def grab_head_frame(self):
        """Latest head frame as HWC uint8 RGB (peeks: ``get_observation`` drains the same deque)."""
        head_deque = self.ros_operator.img_head_deque
        if not head_deque:
            return None
        frame = self.ros_operator.bridge.compressed_imgmsg_to_cv2(head_deque[-1], "passthrough")
        return np.ascontiguousarray(frame[:, :, ::-1])

    def reset(self):
        self.ros_operator.follow_arm_publish_continuous(self.home_left, self.home_right)
        input("Enter any key to continue: ")

    def step(self, action):
        self.ros_operator.follow_arm_publish(action[0:7], action[7:14])


class Lift2(ACOne):
    """ARX Lift-2 over ROS1; grippers are recorded in about [-0.18, 5.30] (larger = open)."""

    robot_type = "arx_lift2"
    config_path = "deploy/src/config/lift2_ros_config.yaml"
    home_left = [0, 0, 0, 0, 0, 0, 5.0]
    home_right = [0, 0, 0, 0, 0, 0, 5.0]

    def __init__(self, config):
        import rospy

        from deploy.src.lift2.ros_operator import RosOperator

        self.rospy = rospy
        self.config = config
        self.ros_operator = RosOperator(config, in_collect=False)  # calls rospy.init_node
        self.count = 0

    def get_observation(self):
        while not self.rospy.is_shutdown():
            obs = self.ros_operator.get_observation(self.count)
            if obs:
                self.count += 1
                return obs
            print("sync fail")
            time.sleep(1 / CONTROL_HZ)

    def grab_head_frame(self):
        """Decoded exactly like ``RosOperator.get_observation`` (raw Image, passthrough, no channel flip)."""
        head_deque = self.ros_operator.img_head_deque
        if not head_deque:
            return None
        return np.ascontiguousarray(self.ros_operator.bridge.imgmsg_to_cv2(head_deque[-1], "passthrough"))

    def reset(self):
        super().reset()
        self.count = 0


ROBOTS = {"acone": ACOne, "lift2": Lift2}


# ---------------------------------------------------------------------------
# Pre/post-processing
# ---------------------------------------------------------------------------


def to_chw_float(frame_hwc_uint8):
    """HWC uint8 RGB -> CHW float in [0,1], matching the dataset image pipeline."""
    return torch.as_tensor(np.ascontiguousarray(frame_hwc_uint8)).permute(2, 0, 1).float() / 255.0


class HistoryBuffer:
    """Rolling head-camera timeline replaying the training history grid.

    Frames are stored already resized and re-quantized to uint8: 32x15 slots at the 192 clip long side is
    ~71 MB as uint8 against ~284 MB as float32.
    """

    def __init__(self, *, slot_count, slot_stride, pin_first_frame, resize_fn):
        self.slot_count, self.slot_stride, self.pin_first_frame = slot_count, slot_stride, pin_first_frame
        self.resize_fn = resize_fn
        self.frames = deque(maxlen=slot_count * slot_stride + 1)
        self.first = None  # the episode's first frame, for pin_first_frame
        self.tick = 0

    def reset(self):
        self.frames.clear()
        self.first = None
        self.tick = 0

    def append(self, frame_hwc_uint8):
        """Store one resized frame and advance the episode clock by one step.  Without a new image the previous
        frame repeats, which keeps the buffer index and the action-step clock in lockstep."""
        if frame_hwc_uint8 is not None:
            resized = self.resize_fn(to_chw_float(frame_hwc_uint8))
            self.frames.append((resized * 255.0).round().clamp(0, 255).to(torch.uint8))
        elif self.frames:
            self.frames.append(self.frames[-1])
        if self.first is None and self.frames:
            self.first = self.frames[0]
        self.tick += 1

    def slots(self):
        """History slots for the current tick, oldest first (the training sampler's own index helper)."""
        if not self.frames:
            return []
        first_tick = self.tick - len(self.frames)
        indices = hist_slot_indices(
            self.tick, 0, count=self.slot_count, stride=self.slot_stride, pin_first_frame=self.pin_first_frame
        )
        indices = [index for index in indices if index >= first_tick or index == 0]  # ticks before the first frame
        frames = [self.first if index == 0 else self.frames[index - first_tick] for index in indices]
        return [ContextSlot(image=frame.float() / 255.0, frame_index=index) for frame, index in zip(frames, indices, strict=True)]


def composed_stats(raw_stats, sub_keys):
    """Concatenate a schema's sub-key statistics into one composed vector."""
    composed = {}
    for stat_key in STAT_KEYS:
        if all(stat_key in raw_stats[sub_key] for sub_key in sub_keys):
            composed[stat_key] = np.concatenate(
                [np.atleast_1d(np.asarray(raw_stats[sub_key][stat_key], dtype=np.float32)) for sub_key in sub_keys]
            )
    return composed


def inverse_reorder(tensor, reorder_spec, width):
    """Undo ``ReorderStateActionTransform``: dst slices back to their src positions."""
    if not reorder_spec:
        return tensor[..., :width]
    restored = tensor.new_zeros((*tensor.shape[:-1], width))
    for src_start, src_end, dst_start, dst_end in reorder_spec:
        restored[..., src_start:src_end] = tensor[..., dst_start:dst_end]
    return restored


def make_batch(model_input, *, device):
    batch = {}
    for key, value in model_input.items():
        tensor = torch.as_tensor(value).unsqueeze(0).to(device=device)
        batch[key] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
    return batch


@torch.no_grad()
def euler_reference(model, num_steps, past_key_values, attention_mask, anchor, state, noise):
    """``sample_actions``' own Euler loop after the prefix stage (the eager path and the graphs' yardstick)."""
    dt = -1.0 / num_steps
    with _inference_autocast(model):
        x_t = noise.to(torch.float32)
        time_value = torch.tensor(1.0, dtype=torch.float32, device=x_t.device)
        while time_value >= -dt / 2:
            x_t = x_t + dt * model.denoise_step(state, attention_mask, past_key_values, anchor, x_t, time_value.expand(1))
            time_value = time_value + dt
    return x_t


# ---------------------------------------------------------------------------
# CUDA graphs
# ---------------------------------------------------------------------------


class _StaticKVCache:
    """The two lists ``Qwen3_5Attention``'s ``use_cache=False`` branch reads, over static buffers."""

    def __init__(self, key_cache, value_cache):
        self.key_cache = key_cache
        self.value_cache = value_cache


@contextlib.contextmanager
def _expert_attention(expert, implementation):
    """Temporarily switch the expert's attention kernel (every layer shares its config)."""
    previous = expert.config._attn_implementation
    expert.config._attn_implementation = implementation
    try:
        yield
    finally:
        expert.config._attn_implementation = previous


def _graph_autocast():
    # Weight-cast caching must be off while capturing under autocast.
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False)


class FlowSampler:
    """The expert's Euler loop against a prefilled cache as one CUDA graph.

    Mirrors ``SageVLAA2.sample_actions`` after the prefix stage, made capturable:

    * the prefix K/V of the full-attention layers are copied, left-padded, into
      ``[1, kv_heads, max_prefix_len, head_dim]`` buffers; padded keys get the additive mask value, so they
      carry exactly zero attention weight and one capture serves every prefix length;
    * the expert layers are called directly instead of through ``Qwen3_5TextModel.forward``, whose
      linear-attention mask helper branches on a GPU tensor (a host sync, illegal while capturing);
    * the suffix block mask and the Euler times are precomputed, so the graph holds no host-to-device copies.
    """

    def __init__(self, model, *, num_steps, max_prefix_len):
        self.model, self.expert = model, model.action_expert
        self.num_steps, self.max_prefix_len = num_steps, max_prefix_len
        config = model.config
        device = model.action_out_proj.weight.device
        self.dtype = next(self.expert.parameters()).dtype
        self.full_layers = [i for i, layer in enumerate(self.expert.layers) if layer.layer_type == "full_attention"]
        attention = self.expert.layers[self.full_layers[0]].self_attn
        shape = (1, attention.config.num_key_value_heads, max_prefix_len, attention.head_dim)
        key_cache, value_cache = [None] * len(self.expert.layers), [None] * len(self.expert.layers)
        for index in self.full_layers:
            key_cache[index] = torch.zeros(shape, dtype=self.dtype, device=device)
            value_cache[index] = torch.zeros_like(key_cache[index])
        self.cache = _StaticKVCache(key_cache, value_cache)
        self.prefix_mask = torch.zeros((1, max_prefix_len), dtype=torch.bool, device=device)
        self.anchor = torch.zeros((4, 1, 1), dtype=torch.long, device=device)
        self.state = torch.zeros((1, config.max_state_dim), dtype=torch.float32, device=device)
        self.noise = torch.zeros((1, config.chunk_size, config.max_action_dim), dtype=torch.float32, device=device)
        self.output = torch.zeros_like(self.noise)
        suffix_len = config.chunk_size + 1
        self.suffix_offsets = torch.arange(1, suffix_len + 1, device=device)
        block = torch.tensor([1, 1] + [0] * (config.chunk_size - 1), dtype=torch.long, device=device)
        self.suffix_2d = make_att_2d_masks(torch.ones((1, suffix_len), dtype=torch.bool, device=device), block[None])
        # The same float32 time sequence ``sample_actions`` walks, as Python floats.
        self.dt = -1.0 / num_steps
        self.times, time_value = [], torch.tensor(1.0, dtype=torch.float32)
        while time_value >= -self.dt / 2:
            self.times.append(float(time_value))
            time_value = time_value + self.dt
        self.graph = None

    def load(self, past_key_values, attention_mask, anchor, state):
        """Copy one prefix stage's outputs into the static buffers; False if it does not fit."""
        prefix_len = attention_mask.shape[1]
        if prefix_len > self.max_prefix_len:
            return False
        start = self.max_prefix_len - prefix_len
        for index in self.full_layers:
            for buffer, source in ((self.cache.key_cache[index], past_key_values.key_cache[index]),
                                   (self.cache.value_cache[index], past_key_values.value_cache[index])):
                buffer[:, :, :start].zero_()
                buffer[:, :, start:].copy_(source)
        self.prefix_mask[:, :start] = False
        self.prefix_mask[:, start:].copy_(attention_mask)
        self.anchor.copy_(anchor)
        self.state.copy_(state.to(torch.float32))
        return True

    def _velocity(self, x_t, timestep, attention_mask, position_embeddings):
        model = self.model
        state_emb = model.state_proj(self.state.to(model.state_proj.weight.dtype))
        time_emb = create_sinusoidal_pos_embedding(
            timestep, model.action_in_proj.out_features, min_period=model.config.min_period,
            max_period=model.config.max_period, device=timestep.device,
        ).to(model.action_in_proj.weight.dtype)
        action_emb = model.action_in_proj(x_t.to(model.action_in_proj.weight.dtype))
        action_time_emb = torch.cat((action_emb, time_emb[:, None, :].expand_as(action_emb)), dim=2)
        action_time_emb = model.action_time_mlp_out(F.silu(model.action_time_mlp_in(action_time_emb)))
        hidden = torch.cat((state_emb[:, None, :], action_time_emb), dim=1).to(self.dtype)
        for layer in self.expert.layers:
            if layer.layer_type == "linear_attention":
                hidden = layer(hidden, position_embeddings=position_embeddings, attention_mask=None)
            else:
                hidden = layer(hidden, position_embeddings=position_embeddings, attention_mask=attention_mask,
                               past_key_values=self.cache, use_cache=False)
        return _fp32_head(model.action_out_proj, self.expert.norm(hidden)[:, -model.config.chunk_size :])

    def _run(self):
        suffix_len = self.suffix_2d.shape[1]
        prefix_2d = self.prefix_mask[:, None, :].expand(1, suffix_len, self.max_prefix_len)
        attention_mask = self.model._additive_mask(torch.cat((prefix_2d, self.suffix_2d), dim=2)).to(self.dtype)
        position_ids = self.anchor + self.suffix_offsets
        hidden_like = torch.empty((1, suffix_len, 1), dtype=self.dtype, device=position_ids.device)
        position_embeddings = self.expert.rotary_emb(hidden_like, position_ids[1:])
        x_t = self.noise
        for time_value in self.times:
            timestep = torch.full((1,), time_value, dtype=torch.float32, device=x_t.device)
            x_t = x_t + self.dt * self._velocity(x_t, timestep, attention_mask, position_embeddings)
        self.output.copy_(x_t)

    @torch.no_grad()
    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), _graph_autocast(), _expert_attention(self.expert, "sdpa"):
            for _ in range(2):  # autotuning and lazy init happen outside the graph
                self._run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), _graph_autocast(), _expert_attention(self.expert, "sdpa"):
            self._run()
        self.graph = graph

    @torch.no_grad()
    def replay(self):
        self.graph.replay()
        return self.output.clone()

    def sample(self, past_key_values, attention_mask, anchor, state):
        """One normalized ``[1, chunk_size, max_action_dim]`` chunk, through the fastest valid path."""
        if self.load(past_key_values, attention_mask, anchor, state):
            self.noise.normal_()
            return self.replay()
        logging.warning("prefix of %d tokens exceeds the graph's %d; eager denoise", attention_mask.shape[1],
                        self.max_prefix_len)
        noise = self.model.sample_noise(tuple(self.noise.shape), self.noise.device)
        return euler_reference(self.model, self.num_steps, past_key_values, attention_mask, anchor, state, noise)


class _KVWriter:
    """The ``past_key_values.update`` the full-attention layers call during prefill, into static buffers."""

    def __init__(self, key_cache, value_cache):
        self.key_cache, self.value_cache = key_cache, value_cache

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.key_cache[layer_idx].copy_(key_states)
        self.value_cache[layer_idx].copy_(value_states)
        return key_states, value_states


class PrefixGraph:
    """The action-only prefix stage (ViT + LM prefill) as CUDA graphs writing a ``FlowSampler``'s K/V.

    Mirrors ``_prefix_stage`` -> ``_prefill_generation`` -> ``embed_inputs`` for one row, with everything that
    host-syncs moved out of the graph: the semantic-prefix cut, the placeholder positions and ``get_rope_index``
    run on the CPU in ``prepare``; the ViT's per-grid constants are computed once per grid; placeholders are
    filled with ``index_copy``.  The prompt is RIGHT-padded: every layer is causal, so tokens after the prompt
    cannot reach it, and the sampler's prefix mask hides their keys.  One graph per vision layout (the history
    ramp walks through a handful, full history is one); the graphs share a memory pool.
    """

    def __init__(self, model, sampler):
        self.model, self.sampler = model, sampler
        self.language = model.qwen.model.language_model
        self.visual = model.qwen.model.visual
        self.max_prefix_len = sampler.max_prefix_len
        self.layers = list(self.language.layers[: self.language.config.num_hidden_layers])
        self.writer = _KVWriter(sampler.cache.key_cache, sampler.cache.value_cache)
        device = sampler.prefix_mask.device
        self.ids = torch.zeros((1, self.max_prefix_len), dtype=torch.long, device=device)
        self.positions = torch.zeros((4, 1, self.max_prefix_len), dtype=torch.long, device=device)
        self.graphs, self.pool = {}, None

    def prepare(self, model_input):
        """CPU half of one replan: the row's prefix ids, positions, anchor and placeholder slots."""
        model = self.model
        ids = torch.tensor(model._extract_semantic_prefix(
            torch.as_tensor(model_input["observation.input_ids"]).long(),
            torch.as_tensor(model_input["observation.attention_mask"]).bool(),
            mode_token=model.special_tokens.action_image,
        ))
        marker = (ids >= CTX_TOKEN_START) & (ids < CTX_TOKEN_END)
        safe_ids = ids.masked_fill(marker, 0)
        image_grid = torch.as_tensor(model_input["observation.image_grid_thw"]).long().reshape(-1, 3)
        video_grid = _flat_video_grid(model_input.get(VIDEO_GRID_THW_KEY))
        positions, rope_deltas = model._build_position_ids(
            safe_ids[None], image_grid, torch.ones((1, len(ids)), dtype=torch.bool), video_grid_thw=video_grid
        )
        slots = {
            "image": (safe_ids == int(model.qwen.config.image_token_id)).nonzero().flatten(),
            "video": (safe_ids == int(model.qwen.config.video_token_id)).nonzero().flatten(),
            "state": (safe_ids == model.special_tokens.learned_state).nonzero().flatten(),
            "marker": marker.nonzero().flatten(),
        }
        prefix_len = len(ids)
        pixels = torch.as_tensor(model_input["observation.pixel_values"])
        videos = model_input.get(PIXEL_VALUES_VIDEOS_KEY) if video_grid is not None else None
        return {
            "key": (tuple(map(tuple, image_grid.tolist())),
                    () if video_grid is None else tuple(map(tuple, video_grid.tolist())), len(slots["marker"])),
            "prefix_len": prefix_len, "ids": safe_ids, "positions": positions, "slots": slots,
            "marker_index": ids[marker] - CTX_TOKEN_START,
            "anchor": torch.cat((torch.full((1, 1, 1), prefix_len - 1),
                                 (prefix_len - 1 + rope_deltas[:, 0]).view(1, 1, 1).expand(3, 1, 1)), dim=0),
            "image_grid": image_grid, "video_grid": video_grid,
            "pixels": pixels.reshape(-1, pixels.shape[-1]),
            "videos": None if videos is None else torch.as_tensor(videos).reshape(-1, pixels.shape[-1]),
            # make_batch rounds the state through bf16 before the projection; so does this.
            "state": torch.as_tensor(model_input[OBS_STATE]).to(torch.bfloat16).float()[None],
        }

    def _vision_constants(self, grid):
        """What ``Qwen3_5VisionModel.forward`` derives from a fixed grid, computed once."""
        grid_device = grid.to(self.ids.device)
        pos_embeds = self.visual.fast_pos_embed_interpolate(grid_device)
        rotary = self.visual.rot_pos_emb(grid_device).reshape(pos_embeds.shape[0], -1)
        emb = torch.cat((rotary, rotary), dim=-1)
        # The SDPA branch only reads per-slice lengths off cu_seqlens; a CPU copy keeps ``.tolist()`` off device.
        cu_seqlens = F.pad(torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).cumsum(0, dtype=torch.int32),
                           (1, 0))
        return {"pos_embeds": pos_embeds, "position_embeddings": (emb.cos(), emb.sin()), "cu_seqlens": cu_seqlens}

    def _vision(self, pixels, constants):
        hidden = self.visual.patch_embed(pixels.type(self.visual.dtype)) + constants["pos_embeds"]
        for block in self.visual.blocks:
            hidden = block(hidden, cu_seqlens=constants["cu_seqlens"], position_embeddings=constants["position_embeddings"])
        return self.visual.merger(hidden)

    def _run(self, entry):
        model, slots = self.model, entry["slots"]
        embeds = model.qwen.get_input_embeddings()(self.ids)[0]
        if "marker" in slots:
            embeds = embeds.index_copy(0, slots["marker"], model.context_marker_embeddings(entry["marker_index"]).to(embeds.dtype))
        embeds = embeds.index_copy(0, slots["image"], self._vision(entry["pixels"], entry["image"]).to(embeds.dtype))
        if "video" in slots:
            embeds = embeds.index_copy(0, slots["video"], self._vision(entry["videos"], entry["video"]).to(embeds.dtype))
        state = model.state_projection(self.sampler.state.to(model.state_projection.weight.dtype))
        hidden = embeds.index_copy(0, slots["state"], state.to(embeds.dtype))[None]
        position_embeddings = self.language.rotary_emb(hidden, self.positions[1:])
        for layer in self.layers:
            if layer.layer_type == "linear_attention":
                hidden = layer(hidden, position_embeddings=position_embeddings, attention_mask=None)
            else:  # causal SDPA over the padded row: real tokens never see the pads
                hidden = layer(hidden, position_embeddings=position_embeddings, attention_mask=None,
                               past_key_values=self.writer, use_cache=True)

    def load(self, prepared):
        """Copy a prepared row into the static buffers; the graph entry, or None if no graph fits."""
        entry, prefix_len = self.graphs.get(prepared["key"]), prepared["prefix_len"]
        if entry is None or prefix_len > self.max_prefix_len:
            return None
        ids = torch.zeros((1, self.max_prefix_len), dtype=torch.long)
        ids[0, :prefix_len] = prepared["ids"]
        positions = torch.zeros((4, 1, self.max_prefix_len), dtype=torch.long)
        positions[:, :, :prefix_len] = prepared["positions"]
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        for name, index in prepared["slots"].items():
            if name in entry["slots"]:
                entry["slots"][name].copy_(index)
        if "marker" in entry["slots"]:
            entry["marker_index"].copy_(prepared["marker_index"])
        entry["pixels"].copy_(prepared["pixels"])
        if entry["videos"] is not None:
            entry["videos"].copy_(prepared["videos"])
        self.sampler.prefix_mask.zero_()
        self.sampler.prefix_mask[:, :prefix_len] = True
        self.sampler.anchor.copy_(prepared["anchor"])
        self.sampler.state.copy_(prepared["state"])
        return entry

    @torch.no_grad()
    def capture(self, prepared):
        """Allocate one layout's buffers, warm it up on a side stream and capture it."""
        device, vision_dtype = self.ids.device, self.visual.dtype
        slots = {name: torch.zeros_like(index, device=device) for name, index in prepared["slots"].items() if index.numel()}
        with _graph_autocast():
            entry = {
                "slots": slots,
                "marker_index": torch.zeros_like(prepared["marker_index"], device=device),
                "pixels": torch.zeros(prepared["pixels"].shape, dtype=vision_dtype, device=device),
                "videos": None if "video" not in slots else torch.zeros(prepared["videos"].shape, dtype=vision_dtype, device=device),
                "image": self._vision_constants(prepared["image_grid"]),
                "video": None if "video" not in slots else self._vision_constants(prepared["video_grid"]),
            }
        self.graphs[prepared["key"]] = entry
        self.load(prepared)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), _graph_autocast():
            for _ in range(2):
                self._run(entry)
        torch.cuda.current_stream().wait_stream(stream)
        self.pool = self.pool or torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=self.pool), _graph_autocast():
                self._run(entry)
        except Exception:
            del self.graphs[prepared["key"]]
            raise
        entry["graph"] = graph

    def run(self, prepared):
        """Replay the layout's graph into the sampler's buffers; False when the eager stage must run."""
        entry = self.load(prepared)
        if entry is None or "graph" not in entry:
            return False
        entry["graph"].replay()
        return True


def capture_prefix_graphs(model, sampler, model_inputs, *, eager_prefix):
    """One ``PrefixGraph`` layout per distinct vision layout, each checked against the eager ``_prefix_stage``
    on one noise draw; a layout outside ``GRAPH_TOLERANCE`` stays eager.  None when no layout survives."""
    prefix_graph = PrefixGraph(model, sampler)
    seen = set()
    for model_input in model_inputs:
        prepared = prefix_graph.prepare(model_input)
        key = prepared["key"]
        if key in seen or prepared["prefix_len"] > sampler.max_prefix_len:
            continue
        seen.add(key)
        try:
            prefix_graph.capture(prepared)
            past_key_values, attention_mask, anchor, state = eager_prefix(model_input)
            noise = torch.randn_like(sampler.noise)
            sampler.load(past_key_values, attention_mask, anchor, state)
            sampler.noise.copy_(noise)
            eager_chunk = sampler.replay()
            prefix_graph.run(prepared)
            sampler.noise.copy_(noise)
            diff = float((sampler.replay() - eager_chunk).abs().max())
        except Exception:  # noqa: BLE001 -- capture support varies with the kernels installed
            logging.exception("prefix graph capture failed for layout %s; it stays eager", key)
            prefix_graph.graphs.pop(key, None)
            continue
        logging.info("prefix graph %s: %d tokens | chunk max |diff| %.2e", key[1] or "no clip", prepared["prefix_len"], diff)
        if diff > GRAPH_TOLERANCE:
            prefix_graph.graphs.pop(key, None)
    return prefix_graph if prefix_graph.graphs else None


class InferenceWorker:
    """One thread that owns the GPU: requests in, finished chunks out.  A request carries the episode
    generation it was made for; the main loop discards results of a reset episode."""

    def __init__(self, predict_fn):
        self.predict_fn = predict_fn
        self.requests = queue.Queue(maxsize=1)
        self.results = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            request = self.requests.get()
            try:
                output = self.predict_fn(request)
            except Exception:  # noqa: BLE001 -- surfaced to the main loop as a failed replan
                logging.exception("replan failed")
                output = None
            self.results.put((request, output))

    def submit(self, request):
        self.requests.put_nowait(request)

    def poll(self, block=False):
        try:
            return self.results.get(block=block)
        except queue.Empty:
            return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=sorted(ROBOTS), required=True)
    parser.add_argument("--ckpt", type=Path, required=True, help="pretrained_model directory")
    parser.add_argument("--task", required=True, help="language instruction")
    parser.add_argument("--action-mode", choices=("abs", "delta"), default="delta", help="the checkpoint's action mode")
    parser.add_argument("--norm-mode", choices=("mean_std", "q01_q99", "min_max"), default="mean_std")
    parser.add_argument("--pad-keys", nargs="*", default=(), help="dataset.pad_keys of the finetune (idle arm)")
    parser.add_argument("--no-history", action="store_true", help="do not replay the robot's own head frames")
    parser.add_argument(
        "--reasoning-mode",
        choices=("text", "text_image", "none"),
        default="text",
        help="inference reasoning preset: 'text' (default, Memory/Scene/Subtask), "
        "'text_image' (text + IBQ future-image imagination in future_first order), or 'none' (direct action only)",
    )
    parser.add_argument(
        "--generate",
        nargs="*",
        default=None,
        choices=("Memory", "Scene", "Subtask"),
        help="override the language fields decoded on every replan (default follows --reasoning-mode)",
    )
    parser.add_argument(
        "--inference-order",
        choices=("action_first", "future_first"),
        default=None,
        help="override action_first vs future_first order (default follows --reasoning-mode)",
    )
    parser.add_argument(
        "--future-views",
        nargs="+",
        type=int,
        default=(0,),
        choices=(0, 1, 2),
        help="camera indices imagined in future_first mode (0=head, 1=left_wrist, 2=right_wrist)",
    )
    parser.add_argument(
        "--save-future-dir",
        type=Path,
        default=None,
        help="optional directory to save imagined future views as PNGs in future_first / text_image mode",
    )
    parser.add_argument("--track-memory", action="store_true", help="feed the last finished Subtask back as Memory")
    parser.add_argument("--pipelined", action="store_true", help="predict the next chunk while executing")
    parser.add_argument("--n-exec-steps", type=int, default=50, help="actions of each chunk to execute")
    parser.add_argument("--replan-ahead", type=int, default=15, help="pipelined: replan when this many remain")
    parser.add_argument("--blend-steps", type=int, default=5, help="pipelined: crossfade onto the new chunk")
    parser.add_argument("--no-cuda-graph", action="store_true", help="use the model's own eager loops")
    return parser.parse_args()


def resolve_reasoning_config(args):
    preset_generate = () if args.reasoning_mode == "none" else ("Memory", "Scene", "Subtask")
    preset_order = "future_first" if args.reasoning_mode == "text_image" else "action_first"
    generate = preset_generate if args.generate is None else tuple(args.generate)
    inference_order = preset_order if args.inference_order is None else args.inference_order
    return generate, inference_order


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    generate_fields, inference_order = resolve_reasoning_config(args)
    requested_order = order_from_name(inference_order)
    future_views = tuple(dict.fromkeys(args.future_views))
    if args.track_memory and "Subtask" not in generate_fields:
        raise ValueError("--track-memory needs Subtask in --generate (e.g. --reasoning-mode text)")
    logging.info(
        "reasoning config: mode=%s | inference_order=%s | generate=%s%s",
        args.reasoning_mode,
        inference_order,
        generate_fields or "none",
        f" | future_views={future_views}" if inference_order == "future_first" else "",
    )
    robot_cls = ROBOTS[args.robot]
    robot = robot_cls(OmegaConf.load(robot_cls.config_path))
    device = torch.device("cuda")

    config = PreTrainedConfig.from_pretrained(args.ckpt)
    config.device, config.dtype, config.attn_implementation = None, "bfloat16", "sdpa"
    config.inference_order = inference_order
    config.future_first_probability = 1.0 if inference_order == "future_first" else 0.0
    policy = SageVLAA2Policy.from_pretrained(args.ckpt, config=config).to(device).eval()
    model = policy.model
    print(policy)

    schema = get_schema(robot_cls.robot_type)
    raw_stats = load_json(args.ckpt / "stats.json")[robot_cls.robot_type]
    state_stat = composed_stats(raw_stats, schema.feature_mapping[OBS_STATE])
    action_stat = composed_stats(raw_stats, schema.feature_mapping[ACTION])
    unnormalize = UnNormalizeTransformFn(selected_keys=[ACTION], mode=args.norm_mode, norm_stats={ACTION: action_stat})
    state_lo = state_stat["mean"] - 3 * state_stat["std"]
    state_hi = state_stat["mean"] + 3 * state_stat["std"]

    # Keys the training chain zeroed after normalization (an idle arm): zero the same state dims and pin the
    # matching action dims to the reset pose.
    def composed_mask(sub_keys):
        return np.concatenate([np.full(len(np.atleast_1d(raw_stats[key]["mean"])), key in args.pad_keys) for key in sub_keys])

    pad_state_mask = torch.from_numpy(composed_mask(schema.feature_mapping[OBS_STATE]))
    pad_action_mask = composed_mask(schema.feature_mapping[ACTION])

    resize = ResizeImagesToLongSideFn(long_side=config.image_resize_long_side, mapping=schema.image_mapping)
    clip_long_side = config.context_resize_long_side or config.image_resize_long_side
    input_transforms = compose([
        resize,
        RemapImageKeyTransformFn(mapping=schema.image_mapping),
        NormalizeTransformFn(selected_keys=[OBS_STATE], mode=args.norm_mode, norm_stats={OBS_STATE: state_stat}),
    ])
    reorder_state = ReorderStateActionTransform(state_reorder=schema.state_reorder)
    processor = make_processor_transform(config)
    processor.action_mode = schema.action_mode
    history = HistoryBuffer(
        slot_count=config.context_slot_count, slot_stride=config.context_slot_stride,
        pin_first_frame=config.pin_first_frame,
        resize_fn=lambda image: resize_to_long_side(image, clip_long_side, resize.mode),
    )
    # The schema's physical width (14), not the reordered/padded 32 the expert regresses.
    action_dim = len(schema.action_mask)
    arm_dims = schema.action_mask.numpy()  # True = arm joint, False = gripper
    language_state = {"segment": {}, "subtask": None, "memory": None}

    def build_model_input(obs, slots):
        sample = {key: to_chw_float(obs["images"][name]) for key, name in
                  zip(robot_cls.raw_image_keys, ("head", "left_wrist", "right_wrist"), strict=True)}
        sample.update({OBS_STATE: torch.as_tensor(obs["qpos"]).float(), "task": args.task})
        sample = input_transforms(sample)
        state = sample[OBS_STATE].masked_fill(pad_state_mask, 0.0)
        sample[OBS_STATE] = F.pad(state, (0, config.max_state_dim - state.shape[-1]))
        sample = reorder_state(sample)
        given = {"Memory": language_state["memory"]} if args.track_memory and language_state["memory"] else {}
        generate = tuple(name for name in generate_fields if name not in given)
        return processor.build_inference(
            sample,
            history=slots,
            inference_order=inference_order,
            view_indices=future_views,
            language=given,
            generate=generate,
        )

    replan_counter = 0

    def eager_prefix(model_input, *, save_future=False):
        nonlocal replan_counter
        batch = make_batch(model_input, device=device)
        with torch.no_grad(), _inference_autocast(model):
            past_key_values, attention_mask, anchor, future_tokens, subtask_ids = model._prefix_stage(
                batch, requested_order=requested_order
            )
        if subtask_ids is not None:
            language_state["segment"] = parse_language_segment(model.decode_subtasks(subtask_ids)[0])
        if save_future and future_tokens and args.save_future_dir is not None:
            from PIL import Image

            args.save_future_dir.mkdir(parents=True, exist_ok=True)
            for camera, image in model.decode_future_images(future_tokens).items():
                frame = (image[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                out_path = args.save_future_dir / f"replan_{replan_counter:04d}_cam{camera}.png"
                Image.fromarray(frame).save(out_path)
            replan_counter += 1
        return past_key_values, attention_mask, anchor, batch[OBS_STATE].to(torch.float32)

    sampler, prefix_graph = None, None

    def predict_chunk(obs, slots, *, is_warmup=False):
        """Absolute ``[chunk_size, action_dim]`` chunk for ``obs`` plus stage timings."""
        timings, start = {}, time.perf_counter()
        model_input = build_model_input(obs, slots)
        timings["processor"] = time.perf_counter() - start
        start = time.perf_counter()
        graphed = prefix_graph is not None and prefix_graph.run(prefix_graph.prepare(model_input))
        if not graphed:
            past_key_values, attention_mask, anchor, state = eager_prefix(model_input, save_future=not is_warmup)
            subtask = language_state["segment"].get("Subtask")
            if not is_warmup and subtask and subtask != language_state["subtask"]:
                logging.info("language segment: %s", language_state["segment"])
                if args.track_memory and language_state["subtask"]:
                    language_state["memory"] = language_state["subtask"]
                language_state["subtask"] = subtask
        torch.cuda.synchronize(device)
        timings["prefix"] = time.perf_counter() - start
        start = time.perf_counter()
        if graphed:
            sampler.noise.normal_()
            normalized = sampler.replay()
        elif sampler is not None:
            normalized = sampler.sample(past_key_values, attention_mask, anchor, state)
        else:
            noise = model.sample_noise((1, config.chunk_size, config.max_action_dim), device)
            normalized = euler_reference(model, config.num_inference_steps, past_key_values, attention_mask, anchor,
                                         state, noise)
        torch.cuda.synchronize(device)
        timings["denoise"] = time.perf_counter() - start
        predicted = inverse_reorder(normalized[0].float().cpu(), schema.action_reorder, action_dim)
        predicted = unnormalize({ACTION: predicted})[ACTION]
        if args.action_mode == "delta":
            current = torch.as_tensor(obs["qpos"][:action_dim]).float()
            predicted = predicted + torch.where(schema.action_mask, current, torch.zeros_like(current))
        return predicted.numpy(), timings

    # ---- warmup: the empty and the full history, then the CUDA graphs ----
    logging.info("policy warmup ...")
    warmup_obs = robot.get_observation()
    warmup_frame = history.resize_fn(to_chw_float(warmup_obs["images"]["head"]))
    full_history = [ContextSlot(image=warmup_frame, frame_index=i * config.context_slot_stride)
                    for i in range(config.context_slot_count)]
    depths = [0] if args.no_history else [0, len(full_history)]
    for depth in depths:
        _, timings = predict_chunk(warmup_obs, full_history[:depth], is_warmup=True)
        logging.info("warmup with %d history frames: %s", depth, {k: f"{v * 1e3:.0f}ms" for k, v in timings.items()})
    language_state.update(segment={}, subtask=None, memory=None)
    if not args.no_cuda_graph:
        model_input = build_model_input(warmup_obs, full_history[: depths[-1]])
        past_key_values, attention_mask, anchor, state = eager_prefix(model_input)
        language_state.update(segment={}, subtask=None, memory=None)
        # Leave headroom for variable-length text reasoning tokens (~max_subtask_tokens) on top of warmup prefix.
        headroom = config.max_subtask_tokens + 64
        candidate = FlowSampler(model, num_steps=config.num_inference_steps,
                                max_prefix_len=max(attention_mask.shape[1], config.max_prompt_tokens) + headroom)
        try:
            candidate.load(past_key_values, attention_mask, anchor, state)
            candidate.capture()
            candidate.noise.normal_()
            noise = candidate.noise.clone()
            diff = float((candidate.replay() - euler_reference(
                model, config.num_inference_steps, past_key_values, attention_mask, anchor, state, noise)).abs().max())
            logging.info("denoise graph vs model loop: max |diff| %.2e (tolerance %.0e)", diff, GRAPH_TOLERANCE)
            sampler = candidate if diff <= GRAPH_TOLERANCE else None
        except Exception:  # noqa: BLE001
            logging.exception("CUDA graph capture failed; using eager denoise")
        if sampler is not None and not generate_fields and inference_order == "action_first":
            prefix_graph = capture_prefix_graphs(
                model, sampler, (build_model_input(warmup_obs, full_history[:depth])
                                 for depth in range(depths[-1] + 1)),
                eager_prefix=eager_prefix,
            )

    worker = InferenceWorker(lambda request: predict_chunk(request["obs"], request["slots"]))
    home_pose = np.asarray(robot_cls.home_left + robot_cls.home_right, dtype=np.float32)
    n_exec_steps = min(args.n_exec_steps, config.chunk_size)
    action_queue = deque()
    state = {"in_flight": False, "generation": 0, "failures": 0, "last_command": None}

    def poll_user_key():
        if not sys.stdin.isatty() or not select.select([sys.stdin], [], [], 0)[0]:
            return None
        return sys.stdin.readline().strip().lower()

    def reset_episode():
        state.update(generation=state["generation"] + 1, failures=0, last_command=None)
        robot.reset()
        action_queue.clear()
        history.reset()
        policy.reset()
        language_state.update(segment={}, subtask=None, memory=None)

    def submit_replan():
        obs = robot.get_observation()
        qpos = np.asarray(obs["qpos"], dtype=np.float32)[:action_dim]
        out_of_range = (qpos < state_lo - 0.05) | (qpos > state_hi + 0.05)
        if out_of_range.any():  # out-of-support state garbles the prompt; name it
            logging.warning("qpos dims %s outside the training range", np.flatnonzero(out_of_range).tolist())
        slots = [] if args.no_history else history.slots()  # snapshot on the control thread
        worker.submit({"obs": obs, "slots": slots, "tick": history.tick, "generation": state["generation"]})
        state["in_flight"] = True

    def accept_result(result):
        """Merge a finished replan into the queue."""
        state["in_flight"] = False
        request, output = result
        if request["generation"] != state["generation"]:
            return  # an old episode's chunk
        if output is None:
            state["failures"] += 1
            if state["failures"] >= MAX_FAILURES:
                raise RuntimeError(f"Action generation failed {state['failures']} times in a row")
            return
        state["failures"] = 0
        chunk, timings = output
        obs_qpos = np.asarray(request["obs"]["qpos"], dtype=np.float32)[:action_dim]
        if state["last_command"] is None:
            state["last_command"] = obs_qpos.copy()
        # chunk[k] is the target for tick request_tick + k, so the steps executed meanwhile are stale.
        stale = history.tick - request["tick"]
        fresh = list(chunk[stale:n_exec_steps])
        old = list(action_queue)
        blend = min(args.blend_steps, len(old), len(fresh)) if args.pipelined else 0
        for index in range(blend):
            weight = (index + 1) / (blend + 1)
            fresh[index] = (1 - weight) * old[index] + weight * fresh[index]
        action_queue.clear()
        action_queue.extend(fresh)
        start_jump = float(np.abs(chunk[0] - obs_qpos)[arm_dims].max())
        max_step = float(np.abs(np.diff(chunk, axis=0))[:, arm_dims].max())
        print(" ".join(f"{name} {value * 1e3:.0f}ms" for name, value in timings.items())
              + f" | tick {history.tick}, {stale} stale, start jump {start_jump:.3f}, max step {max_step:.3f} rad")
        if start_jump > WARN_START_JUMP or max_step > WARN_CHUNK_STEP:
            logging.warning("chunk start jump %.3f / max step %.3f rad", start_jump, max_step)

    robot.reset()
    history.reset()
    policy.reset()
    while True:
        start_time = time.perf_counter()
        if args.pipelined:
            result = worker.poll()
            if result is not None:
                accept_result(result)
            if not state["in_flight"] and len(action_queue) <= args.replan_ahead:
                submit_replan()
        if not action_queue:
            # Nothing to execute: wait for the replan while the arm holds its last command.
            if not state["in_flight"]:
                submit_replan()
            accept_result(worker.poll(block=True))
            continue

        action = np.array(action_queue.popleft(), dtype=np.float32)
        action[pad_action_mask] = home_pose[pad_action_mask]
        # Rate limiter on the arm joints against the last command; blunts chunk-boundary discontinuities.
        step = action - state["last_command"]
        action[arm_dims] = (state["last_command"] + np.clip(step, -MAX_JOINT_STEP, MAX_JOINT_STEP))[arm_dims]
        state["last_command"] = action.copy()
        robot.step(action)
        history.append(robot.grab_head_frame())
        time.sleep(max(0, 1 / CONTROL_HZ - (time.perf_counter() - start_time)))

        user_key = poll_user_key()
        if user_key == "e":
            print("Early exit requested.")
            break
        if user_key == "r":
            print("Resetting robot arm positions...")
            reset_episode()


if __name__ == "__main__":
    main()
