#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig, MuonAdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.sagevla_a2.ibq_codec import IBQ_DOWNSAMPLE_FACTOR, IBQ_REPO_ID
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import (
    DEFAULT_FAST_TOKENIZER_NAME,
    FUTURE_VIEW_SAMPLING_HEAD_PLUS,
    FUTURE_VIEW_SAMPLING_MODES,
    INFERENCE_ORDER_BY_NAME,
    LOSS_SOFTMAX_DOMAINS,
    LOSS_SOFTMAX_SEGMENT,
    max_predicted_views,
)
from lerobot.policies.sagevla_a2.transform_sagevla_a2 import (
    ExtractFutureImagesTransformFn,
    SageVLAA2FASTTokenizerTransformFn,
    SageVLAA2ProcessorTransformFn,
)
from lerobot.transforms.core import (
    EPISODE_LANGUAGE_FILENAME,
    CanonicalizeEEFTransformFn,
    ComposeFieldsTransform,
    DeltaActionTransformFn,
    LoadActionTextFromJsonlTransformFn,
    LoadEpisodeInstructionTransformFn,
    NormalizeTransformFn,
    PadKeysTransformFn,
    PadStateAndActionTransformFn,
    QuatToRot6dTransformFn,
    RemapImageKeyTransformFn,
    ReorderStateActionTransform,
    ResizeImagesToLongSideFn,
    TransformGroup,
)
from lerobot.utils.constants import OBS_IMAGES

# Segment annotations, in lookup order: the cleaned sidecar written by util_scripts/build_episode_language.py
# wins over the raw annotation files.
ANNOTATION_FILENAMES = (EPISODE_LANGUAGE_FILENAME, "episodes_detailed_task.jsonl", "episodes_detailed_task_v1.jsonl")
NORM_MODES = ("mean_std", "min_max", "q01_q99")
OPTIMIZER_TYPES = ("adamw", "muon")


@DatasetConfig.register_subclass("sagevla_a2")
@dataclass
class SageVLAA2DatasetConfig(DatasetConfig):
    """Dataset side of SageVLA-A2.

    Everything the sequence layout depends on (chunk size, prompt budgets, views, history clip) is read from
    the policy config in ``configure_for_policy``, so the two cannot drift apart; only dataset-only knobs
    live here.
    """

    # State/action normalization; q01_q99 clips the 1%/99% tails before mapping to [-1, 1].
    norm_mode: str = "mean_std"
    # Schema state/action keys zeroed after normalization, e.g. the idle arm of a single-arm task: its
    # degenerate stats would otherwise amplify sensor noise into most of the FAST token stream.  The deploy
    # scripts read this field back to zero the same state dims.
    pad_keys: tuple[str, ...] = ()
    # When set, only frames whose ``<key>`` column is nonzero are training targets (e.g. DROID's
    # ``is_episode_successful``), while history clips still read every earlier frame of the episode.
    # Repos without the column keep every frame.
    target_frame_flag_key: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.norm_mode not in NORM_MODES:
            raise ValueError(f"norm_mode must be one of {NORM_MODES}, got {self.norm_mode!r}")
        if self.streaming:
            raise ValueError("SageVLA-A2 samples history clips by index and needs a non-streaming dataset")

    def configure_for_policy(self, policy: "SageVLAA2Config") -> None:
        """Build the transform pipeline from the policy config (called by ``make_dataset``)."""
        self.policy = policy
        inputs = [QuatToRot6dTransformFn(), CanonicalizeEEFTransformFn()]  # no-ops unless the schema asks
        if self.action_mode == "delta":
            inputs.append(DeltaActionTransformFn())
        inputs.append(ResizeImagesToLongSideFn(long_side=policy.image_resize_long_side))
        if policy.predict_future_images:
            inputs.append(ExtractFutureImagesTransformFn(
                future_image_indices=policy.future_image_indices, future_view_sampling=policy.future_view_sampling
            ))
        inputs += [
            RemapImageKeyTransformFn(),
            NormalizeTransformFn(mode=self.norm_mode),
            PadKeysTransformFn(keys=tuple(self.pad_keys)),  # + the schema's state_pad_slices
            ComposeFieldsTransform(),
            SageVLAA2FASTTokenizerTransformFn(
                action_tokenizer_name=policy.action_tokenizer_name, chunk_size=policy.chunk_size,
                max_action_dim=policy.max_action_dim,
            ),
            LoadActionTextFromJsonlTransformFn(annotation_filenames=ANNOTATION_FILENAMES),
            LoadEpisodeInstructionTransformFn(),
            PadStateAndActionTransformFn(max_state_dim=policy.max_state_dim, max_action_dim=policy.max_action_dim),
            ReorderStateActionTransform(),
            make_processor_transform(policy),
        ]
        self.data_transforms = TransformGroup(inputs=inputs, outputs=[])

    def wrap_datasets(self, datasets, dataset_weights=None):
        from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import SageVLAA2ContextDataset

        return SageVLAA2ContextDataset(
            datasets, policy=self.policy, target_frame_flag_key=self.target_frame_flag_key,
            dataset_weights=dataset_weights,
        )


def make_processor_transform(policy: "SageVLAA2Config") -> SageVLAA2ProcessorTransformFn:
    """The prompt processor for ``policy``; the deploy scripts build it the same way."""
    if policy.ibq_image_resize_mode == "pad":
        max_future_grid_hw = tuple(size // IBQ_DOWNSAMPLE_FACTOR for size in policy.image_resolution)
    else:
        side = -(-policy.image_resize_long_side // IBQ_DOWNSAMPLE_FACTOR)
        max_future_grid_hw = (side, side)
    return SageVLAA2ProcessorTransformFn(
        vlm_model_name_or_path=policy.vlm_model_name_or_path,
        max_prompt_tokens=policy.max_prompt_tokens,
        max_subtask_tokens=policy.max_subtask_tokens,
        max_action_tokens=policy.max_action_tokens,
        max_state_dim=policy.max_state_dim,
        future_first_probability=policy.future_first_probability,
        inference_order=policy.inference_order,
        generate_subtask=policy.generate_subtask,
        future_image_indices=policy.future_image_indices,
        max_future_grid_hw=max_future_grid_hw,
        ibq_image_resize_mode=policy.ibq_image_resize_mode,
        ibq_image_resolution=policy.image_resolution,
        max_num_views=policy.max_num_views,
        max_predicted_views=policy.max_predicted_views,
        future_view_sampling=policy.future_view_sampling,
        predict_future_images=policy.predict_future_images,
        context_slot_count=policy.context_slot_count,
        pin_first_frame=policy.pin_first_frame,
        context_fps=policy.context_fps,
        memory_probability=policy.memory_probability,
        scene_probability=policy.scene_probability,
        subtask_probability=policy.subtask_probability,
    )


@PreTrainedConfig.register_subclass("sagevla_a2")
@dataclass
class SageVLAA2Config(PreTrainedConfig):
    # Backbone and tokenizers
    vlm_model_name_or_path: str = "Qwen/Qwen3.5-4B"
    action_tokenizer_name: str = DEFAULT_FAST_TOKENIZER_NAME
    ibq_model_name_or_path: str = IBQ_REPO_ID
    dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"

    # Action chunk
    chunk_size: int = 50
    n_action_steps: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Sequence budgets; the training sequence is padded to their sum, then trimmed to the batch's longest row.
    max_prompt_tokens: int = 1300
    max_subtask_tokens: int = 128
    max_action_tokens: int = 300

    # Images.  The ViT input keeps the source aspect ratio (long side resized); the IBQ cond/future frames
    # follow it zero-padded to multiples of 16 ("long_side") or padded to image_resolution ("pad").
    image_resize_long_side: int = 256
    ibq_image_resize_mode: str = "long_side"
    image_resolution: tuple[int, int] = (256, 256)
    # Sizes the MRoPE view axis; never the per-sample view count.
    max_num_views: int = 3
    empty_cameras: int = 0

    # Visual reasoning: future-image prediction (IBQ tokens at t + chunk_size).
    predict_future_images: bool = True
    future_image_indices: tuple[int, ...] = (0, 1, 2)
    # Which candidate views one sample predicts: "head_plus" = the head camera plus one random other view.
    future_view_sampling: str = FUTURE_VIEW_SAMPLING_HEAD_PLUS
    # Training mixes action-first (FDM: <Action, Cond, Future>) and future-first (IDM: <Cond, Future, Action>)
    # sequences; inference defaults to direct action-first sampling without image generation.
    future_first_probability: float = 0.5
    inference_order: str = "action_first"

    # Text reasoning: the "Memory: ..\nScene: ..\nSubtask: .." segment before the action.  Each annotated
    # field is rendered with its own probability; none rendered gives the action-only header.
    generate_subtask: bool = True
    memory_probability: float = 1.0
    scene_probability: float = 1.0
    subtask_probability: float = 0.8

    # Visual history: a head-camera clip of context_slot_count frames, context_slot_stride apart.
    hist_probability: float = 1.0
    context_slot_count: int = 32
    context_slot_stride: int = 15
    # Datasets are treated as this fps; it only feeds the "<x.x seconds>" text between video spans.
    context_fps: float = 30.0
    # Camera of the history clip (image0 is the head/exterior view in every schema).
    context_view_index: int = 0
    # Long side of the history frames only; the current views keep image_resize_long_side.
    context_resize_long_side: int | None = 192
    # Lead every history clip with the episode's first frame; training and deployment pin it alike.
    pin_first_frame: bool = False

    # Action expert: a second Qwen3.5 stack with the VLM's layer geometry; only these two sizes are free.
    action_expert_hidden_size: int | None = 1024
    action_expert_intermediate_size: int | None = 3072
    # Flow matching: K (noise, time) draws per action chunk share one VLM forward pass.
    num_flow_matching_samples: int = 4
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Loss: text + FAST + future CE (each normalized per sample / per view) + fm_loss_weight * flow matching.
    # "segment" normalizes each CE inside its own vocabulary slice; "unified" over the whole table.
    loss_softmax_domain: str = LOSS_SOFTMAX_SEGMENT
    fm_loss_weight: float = 10.0

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    # Training settings
    gradient_checkpointing: bool = False
    # With gradient checkpointing on, the first N full-attention layers run without it (4B: all 8).
    gradient_checkpointing_decoder_uncheckpointed_full_layers: int = 0
    freeze_vision_encoder: bool = False
    device: str | None = None

    # Optimizer: "muon" puts the transformer matrices on Muon and the rest on AdamW.
    optimizer_type: str = "adamw"
    optimizer_lr: float = 5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 2_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be in [1, chunk_size]")
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"Invalid dtype: {self.dtype}")
        if self.ibq_image_resize_mode not in ("pad", "long_side"):
            raise ValueError("ibq_image_resize_mode must be either 'pad' or 'long_side'")
        if not self.future_image_indices or len(set(self.future_image_indices)) != len(self.future_image_indices):
            raise ValueError("future_image_indices must contain unique camera indices")
        if any(index not in range(self.max_num_views) for index in self.future_image_indices):
            raise ValueError(f"future_image_indices must be in [0, {self.max_num_views})")
        if self.future_view_sampling not in FUTURE_VIEW_SAMPLING_MODES:
            raise ValueError(f"future_view_sampling must be one of {FUTURE_VIEW_SAMPLING_MODES}")
        if self.inference_order not in INFERENCE_ORDER_BY_NAME:
            raise ValueError(f"inference_order must be one of {tuple(INFERENCE_ORDER_BY_NAME)}")
        if not self.predict_future_images and (self.future_first_probability != 0 or self.inference_order != "action_first"):
            raise ValueError("predict_future_images=False requires future_first_probability=0 and action_first")
        for name in (
            "future_first_probability", "memory_probability", "scene_probability", "subtask_probability",
            "hist_probability",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0 <= self.context_view_index < self.max_num_views:
            raise ValueError("context_view_index must be in [0, max_num_views)")
        if self.loss_softmax_domain not in LOSS_SOFTMAX_DOMAINS:
            raise ValueError(f"loss_softmax_domain must be one of {LOSS_SOFTMAX_DOMAINS}")
        if self.optimizer_type not in OPTIMIZER_TYPES:
            raise ValueError(f"optimizer_type must be one of {OPTIMIZER_TYPES}")
        if self.num_flow_matching_samples < 1:
            raise ValueError("num_flow_matching_samples must be positive")

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            self.input_features[key] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, *self.image_resolution))
        if "observation.state" not in self.input_features:
            self.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(self.max_state_dim,))
        if "action" not in self.output_features:
            self.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(self.max_action_dim,))

    def get_optimizer_preset(self) -> AdamWConfig | MuonAdamWConfig:
        if self.optimizer_type == "muon":
            return MuonAdamWConfig(
                lr=self.optimizer_lr,
                weight_decay=self.optimizer_weight_decay,
                grad_clip_norm=self.optimizer_grad_clip_norm,
                adamw_lr=self.optimizer_lr,
                adamw_betas=self.optimizer_betas,
                adamw_eps=self.optimizer_eps,
                adamw_weight_decay=self.optimizer_weight_decay,
            )
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def max_predicted_views(self) -> int:
        return max_predicted_views(self.future_image_indices, mode=self.future_view_sampling)

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

    @property
    def image_delta_indices(self) -> list:
        return [0]

    @property
    def image_delta_indices_by_key(self) -> dict[str, list[int]]:
        # The candidate future views also load the frame chunk_size steps ahead.
        if not self.predict_future_images:
            return {}
        return {f"{OBS_IMAGES}.image{index}": [0, self.chunk_size] for index in self.future_image_indices}
