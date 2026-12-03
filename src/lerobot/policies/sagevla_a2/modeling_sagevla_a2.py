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

"""SageVLA-A2: a Qwen3.5 VLM with a flow-matching action expert, trained on one unified embodied sequence.

The VLM reads the history clip, the instruction and the current views, then (teacher-forced in training)
the Memory/Scene/Subtask text, the FAST action tokens and the IBQ future-image tokens.  The action expert is
a second Qwen3.5 stack with the VLM's layer geometry: at every full-attention layer its queries attend to
the VLM's keys/values, its Gated DeltaNet layers run on their own.

The expert sees everything before ``<|unified_action_start|>`` and nothing from it on:

* in action-first order (``<Action, Cond, Future>``) that is the prompt and the text segment; in
  future-first order (``<Cond, Future, Action>``) it also holds the conditioning and future images;
* the suffix positions continue from the last visible token, not from the end of the padded sequence.

At inference the VLM is prefilled once (its ordinary KV cache); in future-first order the future bodies are
then decoded autoregressively into the same cache.  The expert alone runs ``num_inference_steps`` Euler
steps against that cache, reading it without updating it -- the ``use_cache=False`` branch that
``transformers_replace/models/qwen3_5/modeling_qwen3_5.py`` adds.
"""

from __future__ import annotations

import contextlib
import math
from collections import deque
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextModel,
    Qwen3_5Tokenizer,
    modeling_qwen3_5,
)
from transformers.utils import logging as transformers_logging
from typing_extensions import Unpack

from lerobot.policies.pretrained import ActionSelectKwargs, PreTrainedPolicy
from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import SageVLAA2Config
from lerobot.policies.sagevla_a2.ibq_codec import IBQ_DOWNSAMPLE_FACTOR, IBQCodec
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import (
    ACTION_TOKEN_MAX,
    ACTION_TOKEN_MIN,
    CONTROL_TOKEN_END,
    CONTROL_TOKEN_START,
    CTX_TOKEN_END,
    CTX_TOKEN_START,
    IBQ_KIND_COND,
    IBQ_KIND_FUTURE,
    IBQ_KIND_NONE,
    IBQ_TOKEN_END,
    IBQ_TOKEN_OFFSET,
    IBQ_TOKEN_START,
    LOSS_FAST,
    LOSS_FUTURE,
    LOSS_SOFTMAX_UNIFIED,
    LOSS_TEXT,
    MODEL_VOCAB_SIZE,
    NUM_ACTION_TOKENS,
    ORDER_ACTION_FIRST,
    ORDER_FUTURE_FIRST,
    QWEN_TEXT_VOCAB_SIZE,
    TOKEN_SCHEMA_VERSION,
    UnifiedSpecialTokenIds,
    ensure_unified_special_tokens,
    global_ids_to_ibq_code_ids,
    ibq_code_ids_to_global_ids,
    order_from_name,
    resolve_local_snapshot,
)
from lerobot.policies.sagevla_a2.transform_sagevla_a2 import (
    FUTURE_GRID_HW_KEY,
    FUTURE_VIEW_INDICES_KEY,
    IBQ_COORDS_KEY,
    IBQ_FRAME_COUNT_KEY,
    IBQ_FRAME_META_KEY,
    IBQ_FRAMES_KEY,
    IBQ_KIND_KEY,
    LANGUAGE_GENERATE_KEY,
    LANGUAGE_IDS_KEY,
    LANGUAGE_LENGTH_KEY,
    PIXEL_VALUES_VIDEOS_KEY,
    VIDEO_GRID_THW_KEY,
    unpack_ibq_frames,
)
from lerobot.utils.constants import ACTION, OBS_STATE, OBS_STR, OPENPI_ATTENTION_MASK_VALUE
from lerobot.utils.utils import format_big_number

# ---------------------------------------------------------------------------
# Token table
# ---------------------------------------------------------------------------


def _load_qwen(config: SageVLAA2Config) -> tuple[nn.Module, Any, UnifiedSpecialTokenIds]:
    snapshot = resolve_local_snapshot(config.vlm_model_name_or_path)
    tokenizer = Qwen3_5Tokenizer.from_pretrained(str(snapshot), local_files_only=True)
    special_tokens = ensure_unified_special_tokens(tokenizer)
    progress_was_enabled = transformers_logging.is_progress_bar_enabled()
    transformers_logging.disable_progress_bar()
    try:
        qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(snapshot), dtype=getattr(torch, config.dtype), attn_implementation=config.attn_implementation,
            local_files_only=True,
        )
    finally:
        if progress_was_enabled:
            transformers_logging.enable_progress_bar()
    return qwen, tokenizer, special_tokens


def _prepare_unified_token_table(qwen: nn.Module, vocab_size: int) -> None:
    """Resize once, initialize the FAST/control (and IBQ) rows, and keep input/output rows tied.

    ``vocab_size`` is ``MODEL_VOCAB_SIZE`` with future images (text + FAST + control + IBQ) or
    ``IBQ_TOKEN_START`` without.
    """
    input_embeddings = qwen.get_input_embeddings()
    old_size = int(input_embeddings.weight.shape[0])
    if old_size < QWEN_TEXT_VOCAB_SIZE:
        raise ValueError(f"Qwen input table has {old_size} rows; expected at least {QWEN_TEXT_VOCAB_SIZE}")
    resized = old_size != vocab_size
    if resized:
        qwen.resize_token_embeddings(vocab_size, mean_resizing=False)
    if hasattr(qwen, "tie_weights"):
        qwen.tie_weights()
    input_embeddings = qwen.get_input_embeddings()
    output_embeddings = qwen.get_output_embeddings()
    if output_embeddings.weight.data_ptr() != input_embeddings.weight.data_ptr():
        # Small injected test stand-ins may not implement tie_weights.
        output_embeddings.weight = input_embeddings.weight
    if tuple(input_embeddings.weight.shape[:1]) != (vocab_size,):
        raise ValueError(f"Qwen token table must have {vocab_size} rows")

    if resized:
        initializer_range = float(getattr(getattr(qwen.config, "text_config", None), "initializer_range", 0.02))
        with torch.no_grad():
            weight = input_embeddings.weight
            reference = weight[:QWEN_TEXT_VOCAB_SIZE].mean(dim=0, keepdim=True)
            weight[ACTION_TOKEN_MIN:IBQ_TOKEN_START].copy_(reference.expand(IBQ_TOKEN_START - ACTION_TOKEN_MIN, -1))
            if vocab_size > IBQ_TOKEN_START:
                nn.init.normal_(weight[IBQ_TOKEN_START:IBQ_TOKEN_END], mean=0.0, std=initializer_range)
    for configuration in (
        qwen.config, getattr(qwen.config, "text_config", None), getattr(qwen.model.language_model, "config", None)
    ):
        if configuration is not None:
            configuration.vocab_size = vocab_size


def _flat_video_grid(video_grid_thw: Any) -> Tensor | None:
    """``[N,3]`` video grid, or None: samples without history still carry an empty grid so they collate."""
    if video_grid_thw is None:
        return None
    grid = torch.as_tensor(video_grid_thw).reshape(-1, 3)
    return grid.long() if grid.numel() else None


def _mean_per_sample(token_losses: Tensor, sample_indices: Tensor, *, batch_size: int) -> Tensor:
    """Average tokens within each sample, then average non-empty samples."""
    sums = token_losses.new_zeros(batch_size)
    sums.scatter_add_(0, sample_indices, token_losses)
    counts = token_losses.new_zeros(batch_size)
    counts.scatter_add_(0, sample_indices, torch.ones_like(token_losses))
    valid = counts > 0
    return (sums[valid] / counts[valid]).mean()


def _mean_future_views(token_losses: Tensor, sample_indices: Tensor, future_grid_hw: Tensor) -> Tensor:
    """Average raster tokens within each view, then average all views."""
    view_losses = []
    for sample_index in sample_indices.unique(sorted=True):
        losses = token_losses[sample_indices == sample_index]
        offset = 0
        for token_count in future_grid_hw[int(sample_index)].prod(dim=-1).tolist():
            if token_count == 0:  # padded view slot
                continue
            view_losses.append(losses[offset : offset + token_count].mean())
            offset += token_count
        if offset != losses.numel():
            raise ValueError("Future loss positions do not match future_grid_hw")
    return torch.stack(view_losses).mean()


def _with_prefix_outputs(
    result: Any, future_tokens: Any, subtask_ids: Any, return_future_tokens: bool, return_subtask_ids: bool
) -> Any:
    """``result`` alone, or the tuple the ``return_*`` flags of the inference entry points ask for."""
    outputs = (result,)
    if return_future_tokens:
        outputs += (future_tokens,)
    if return_subtask_ids:
        outputs += (subtask_ids,)
    return outputs[0] if len(outputs) == 1 else outputs


def _inference_autocast(module: nn.Module):
    """bf16 autocast for inference on CUDA (training runs under bf16 autocast too); a no-op on CPU."""
    if next(module.parameters()).device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _fp32_head(head: nn.Linear, hidden: Tensor) -> Tensor:
    """Apply the velocity head outside autocast: its output is the action, so it keeps the weights' precision."""
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        return head(hidden.to(head.weight.dtype)).float()


# ---------------------------------------------------------------------------
# Joint VLM / action-expert layer
# ---------------------------------------------------------------------------


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "mps" and target_dtype == torch.float64:
        return torch.float32
    if device_type == "cpu":
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.Tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")
    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    return torch.distributions.Beta(alpha_t, beta_t).sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision."""
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def _is_right_padded_prefix(pad_mask: Tensor) -> bool:
    """Every row has valid tokens followed only by padding, so causal SDPA sees exactly the valid tokens."""
    pad_mask = pad_mask.bool()
    return bool(pad_mask[:, 0].all() & ~(~pad_mask[:, :-1] & pad_mask[:, 1:]).any())


def masked_gqa_sdpa(query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor, *, scale: float) -> Tensor:
    """Masked GQA through the regular SDPA dispatch (native ``enable_gqa`` restricts the backends).

    The KV heads are expanded explicitly and only the mask's storage is padded to aligned row strides, which
    the memory-efficient CUDA kernel's bias layout needs; no value changes dtype.
    """
    repeats = query.shape[-3] // key.shape[-3]
    if repeats > 1:
        key = key.repeat_interleave(repeats, dim=-3)
        value = value.repeat_interleave(repeats, dim=-3)
    key_length = attention_mask.shape[-1]
    if key_length % 8:
        attention_mask = F.pad(attention_mask, (0, -key_length % 8))[..., :key_length]
    elif not attention_mask.is_contiguous():
        attention_mask = attention_mask.contiguous()
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, scale=scale)


def compute_layer_complete(
    layer_idx: int,
    inputs_embeds: list[Tensor],
    attention_mask: Tensor,
    position_ids: Tensor,
    qwen3_5: nn.Module,
    action_expert: nn.Module,
    prefix_len: int,
    linear_attn_mask: Tensor,
    prefix_is_causal: bool,
) -> list[Tensor]:
    """Run one transformer layer jointly on [VLM prefix, action expert suffix].

    ``linear_attention`` layers run fully independently per model (their recurrent state cannot be shared);
    at ``full_attention`` layers the suffix queries attend to [prefix K/V, suffix K/V].  The expert batch may
    hold K noise replicas per observation (b0k0, b0k1, ..., b1k0, ...); masks and positions keep one template
    per observation and the prefix is never repeated.

    ``prefix_is_causal``: the caller has proved causal prefix attention with right padding, so the prefix
    runs fused causal SDPA without a dense mask.  Only valid prefix outputs are equivalent; padded outputs
    are unused and hidden from the suffix.
    """
    models = [qwen3_5.language_model, action_expert]
    layer_type = qwen3_5.language_model.layers[layer_idx].layer_type
    prefix_batch, suffix_batch = inputs_embeds[0].shape[0], inputs_embeds[1].shape[0]
    noise_samples = suffix_batch // prefix_batch

    if layer_type == "linear_attention":
        suffix_linear_mask = linear_attn_mask[:, prefix_len:]
        if noise_samples > 1:
            suffix_linear_mask = suffix_linear_mask.repeat_interleave(noise_samples, dim=0)
        linear_masks_per_model = [linear_attn_mask[:, :prefix_len], suffix_linear_mask]

        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            layer = models[i].layers[layer_idx]
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
            # Keep the differentiable tensor positional: DeepSpeed's backward hooks only track positional
            # arguments.  A 4D mask would make apply_mask_to_padding_states silently no-op; feed the 2D one.
            hidden_states = layer.linear_attn(
                hidden_states, cache_params=None, cache_position=None, attention_mask=linear_masks_per_model[i]
            )
            hidden_states = residual + hidden_states
            after_first_residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                hidden_states = hidden_states.to(dtype=torch.bfloat16)
            hidden_states = layer.mlp(hidden_states)
            outputs_embeds.append(hidden_states + after_first_residual)
        return outputs_embeds

    if layer_type != "full_attention":
        raise ValueError(f"Unknown layer_type: {layer_type}")

    query_states, key_states, value_states, gates = [], [], [], []
    for i, hidden_states in enumerate(inputs_embeds):
        layer = models[i].layers[layer_idx]
        hidden_states = layer.input_layernorm(hidden_states)
        input_shape = hidden_states.shape[:-1]
        q_gate = layer.self_attn.q_proj(hidden_states).view(*input_shape, -1, layer.self_attn.head_dim * 2)
        query_state, gate = torch.chunk(q_gate, 2, dim=-1)
        hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
        query_states.append(layer.self_attn.q_norm(query_state.view(hidden_shape)).transpose(1, 2))
        key_states.append(
            layer.self_attn.k_norm(layer.self_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        )
        value_states.append(layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2))
        gates.append(gate.reshape(*input_shape, -1))

    if noise_samples == 1:
        joint_query = torch.cat(query_states, dim=2)
        joint_key = torch.cat(key_states, dim=2)
        joint_value = torch.cat(value_states, dim=2)
        dummy_tensor = torch.zeros(
            joint_query.shape[0], joint_query.shape[2], joint_query.shape[-1],
            device=joint_query.device, dtype=joint_query.dtype,
        )
        cos, sin = qwen3_5.language_model.rotary_emb(dummy_tensor, position_ids)
        joint_query, joint_key = modeling_qwen3_5.apply_rotary_pos_emb(joint_query, joint_key, cos, sin, unsqueeze_dim=1)
        prefix_query, suffix_query = joint_query[:, :, :prefix_len], joint_query[:, :, prefix_len:]
        prefix_key, suffix_key = joint_key[:, :, :prefix_len], joint_key[:, :, prefix_len:]
        prefix_value, suffix_value = joint_value[:, :, :prefix_len], joint_value[:, :, prefix_len:]
    else:
        # Rotate B prefixes and B*K suffixes separately; never repeat the VLM queries.
        dummy_tensor = query_states[0].new_zeros(prefix_batch, position_ids.shape[-1], query_states[0].shape[-1])
        cos, sin = qwen3_5.language_model.rotary_emb(dummy_tensor, position_ids)
        prefix_query, prefix_key = modeling_qwen3_5.apply_rotary_pos_emb(
            query_states[0], key_states[0], cos[:, :prefix_len], sin[:, :prefix_len], unsqueeze_dim=1
        )
        suffix_query, suffix_key = modeling_qwen3_5.apply_rotary_pos_emb(
            query_states[1], key_states[1],
            cos[:, prefix_len:].repeat_interleave(noise_samples, dim=0),
            sin[:, prefix_len:].repeat_interleave(noise_samples, dim=0),
            unsqueeze_dim=1,
        )
        prefix_value, suffix_value = value_states

    attn_layer = qwen3_5.language_model.layers[layer_idx].self_attn
    scaling = attn_layer.scaling

    # Prefix queries attend only to prefix K/V (the pad mask already forbids prefix -> suffix).
    if prefix_is_causal:
        prefix_att_output = F.scaled_dot_product_attention(
            prefix_query, prefix_key, prefix_value, is_causal=True, scale=scaling, enable_gqa=True
        )
    else:
        prefix_att_output = F.scaled_dot_product_attention(
            prefix_query,
            modeling_qwen3_5.repeat_kv(prefix_key, attn_layer.num_key_value_groups),
            modeling_qwen3_5.repeat_kv(prefix_value, attn_layer.num_key_value_groups),
            attn_mask=attention_mask[:, :, :prefix_len, :prefix_len].to(prefix_query.dtype),
            scale=scaling,
        )
    prefix_att_output = prefix_att_output.transpose(1, 2).contiguous()

    # Suffix queries attend to [prefix K/V, suffix K/V]; the flow-matching gradient reaches the VLM.
    # repeat_interleave keeps the shared prefix's autograd connection.
    prefix_key_for_suffix = prefix_key.repeat_interleave(noise_samples, dim=0) if noise_samples > 1 else prefix_key
    prefix_value_for_suffix = prefix_value.repeat_interleave(noise_samples, dim=0) if noise_samples > 1 else prefix_value
    suffix_attn_mask = attention_mask[:, :, prefix_len:, :]
    if noise_samples > 1:
        suffix_attn_mask = suffix_attn_mask.repeat_interleave(noise_samples, dim=0)
    suffix_att_output = masked_gqa_sdpa(
        suffix_query,
        torch.cat([prefix_key_for_suffix, suffix_key], dim=2),
        torch.cat([prefix_value_for_suffix, suffix_value], dim=2),
        suffix_attn_mask.to(suffix_query.dtype),
        scale=scaling,
    ).transpose(1, 2).contiguous()

    num_attention_heads = attn_layer.config.num_attention_heads
    outputs_embeds = []
    for i, (hidden_states, att_output) in enumerate(zip(inputs_embeds, (prefix_att_output, suffix_att_output), strict=True)):
        layer = models[i].layers[layer_idx]
        att_out_slice = att_output.reshape(hidden_states.shape[0], -1, num_attention_heads * attn_layer.head_dim)
        att_out_slice = att_out_slice * torch.sigmoid(gates[i])
        if att_out_slice.dtype != layer.self_attn.o_proj.weight.dtype:
            att_out_slice = att_out_slice.to(layer.self_attn.o_proj.weight.dtype)
        out_emb = layer.self_attn.o_proj(att_out_slice) + hidden_states
        after_first_residual = out_emb.clone()
        out_emb = layer.post_attention_layernorm(out_emb)
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out_emb = out_emb.to(dtype=torch.bfloat16)
        outputs_embeds.append(layer.mlp(out_emb) + after_first_residual)
    return outputs_embeds


def _build_action_expert(text_config, *, hidden_size: int | None, intermediate_size: int | None) -> Qwen3_5TextModel:
    """A second Qwen3.5 text stack mirroring the VLM's layer geometry; randomly initialized, no token table.

    Only ``hidden_size`` / ``intermediate_size`` are free: head_dim, head counts, layer count, layer types and
    RoPE must match so the expert's layer i can attend to the VLM's layer i K/V.
    """
    expert_config = CONFIG_MAPPING["qwen3_5_text"]()
    expert_config.head_dim = text_config.head_dim
    expert_config.hidden_size = text_config.hidden_size if hidden_size is None else hidden_size
    expert_config.intermediate_size = text_config.intermediate_size if intermediate_size is None else intermediate_size
    expert_config.num_attention_heads = text_config.num_attention_heads
    expert_config.num_key_value_heads = text_config.num_key_value_heads
    expert_config.num_hidden_layers = text_config.num_hidden_layers
    expert_config.max_position_embeddings = text_config.max_position_embeddings
    expert_config.rope_parameters = text_config.rope_parameters
    expert_config.rms_norm_eps = text_config.rms_norm_eps
    expert_config.layer_types = text_config.layer_types
    expert_config.linear_conv_kernel_dim = text_config.linear_conv_kernel_dim
    expert_config.linear_key_head_dim = text_config.linear_key_head_dim
    expert_config.linear_value_head_dim = text_config.linear_value_head_dim
    expert_config.linear_num_key_heads = text_config.linear_num_key_heads
    expert_config.linear_num_value_heads = text_config.linear_num_value_heads
    # The denoise step hands the expert a pre-built 4-D additive mask; only the eager path takes it verbatim.
    expert_config._attn_implementation = "eager"
    expert = Qwen3_5TextModel(config=expert_config)
    expert.embed_tokens = None
    return expert


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class SageVLAA2(nn.Module):
    """Qwen3.5 VLM (text / FAST / IBQ heads on its tied table) plus a flow-matching action expert.

    ``forward`` returns ``loss_text + loss_fast + loss_future + fm_loss_weight * loss_action``.
    """

    def __init__(
        self,
        config: SageVLAA2Config,
        *,
        qwen: nn.Module | None = None,
        tokenizer: Any | None = None,
        special_tokens: UnifiedSpecialTokenIds | None = None,
        image_codec: Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "_unified_token_schema_version", torch.tensor(TOKEN_SCHEMA_VERSION, dtype=torch.int64), persistent=True
        )
        if qwen is None:
            qwen, tokenizer, special_tokens = _load_qwen(config)  # tests inject a tiny qwen + special_tokens
        if [getattr(special_tokens, name) for name in special_tokens.__dataclass_fields__] != list(
            range(CONTROL_TOKEN_START, CONTROL_TOKEN_END)
        ):
            raise ValueError("Unified control tokens must occupy their fixed ids")
        self.qwen = qwen
        self.special_tokens = special_tokens
        # Without future images the table stops at the control tokens; with them it carries the 16K IBQ rows.
        self.vocab_size = MODEL_VOCAB_SIZE if config.predict_future_images else IBQ_TOKEN_START
        _prepare_unified_token_table(self.qwen, self.vocab_size)

        qwen_weight = self.qwen.get_input_embeddings().weight
        self.hidden_size = int(qwen_weight.shape[1])
        initializer_range = float(getattr(getattr(self.qwen.config, "text_config", None), "initializer_range", 0.02))
        # The one <|learned_state|> token in the prefix.
        self.state_projection = nn.Linear(
            config.max_state_dim, self.hidden_size, bias=True, device=qwen_weight.device, dtype=qwen_weight.dtype
        )
        nn.init.normal_(self.state_projection.weight, mean=0.0, std=initializer_range)
        nn.init.zeros_(self.state_projection.bias)

        # Sparse context-marker ids live above the Qwen/IBQ range and get their own embeddings, initialized to
        # the mean pretrained text row.
        self.context_marker_embeddings = nn.Embedding(
            CTX_TOKEN_END - CTX_TOKEN_START, self.hidden_size, device=qwen_weight.device, dtype=qwen_weight.dtype
        )
        with torch.no_grad():
            reference = qwen_weight[:QWEN_TEXT_VOCAB_SIZE].mean(dim=0, keepdim=True)
            self.context_marker_embeddings.weight.copy_(reference.expand_as(self.context_marker_embeddings.weight))

        # Action expert in the backbone dtype; the small projections stay float32: the suffix is cast to the
        # backbone dtype before the joint pass and back to float32 before the velocity head.
        self.action_expert = _build_action_expert(
            self.qwen.config.text_config, hidden_size=config.action_expert_hidden_size,
            intermediate_size=config.action_expert_intermediate_size,
        )
        self.action_expert.to(device=qwen_weight.device, dtype=qwen_weight.dtype)
        expert_hidden_size = self.action_expert.config.hidden_size
        self.state_proj = nn.Linear(config.max_state_dim, expert_hidden_size, device=qwen_weight.device)
        self.action_in_proj = nn.Linear(config.max_action_dim, expert_hidden_size, device=qwen_weight.device)
        self.action_out_proj = nn.Linear(expert_hidden_size, config.max_action_dim, device=qwen_weight.device)
        self.action_time_mlp_in = nn.Linear(2 * expert_hidden_size, expert_hidden_size, device=qwen_weight.device)
        self.action_time_mlp_out = nn.Linear(expert_hidden_size, expert_hidden_size, device=qwen_weight.device)

        # The frozen IBQ codec and the tokenizer stay outside nn.Module / state_dict.
        self.__dict__["_image_codec"] = image_codec
        self.__dict__["_tokenizer"] = tokenizer

        if config.freeze_vision_encoder:
            self.qwen.visual.requires_grad_(False)
            self.qwen.visual.eval()
        if config.gradient_checkpointing:
            # Vision blocks via HF; the joint decoder bypasses DecoderLayer.forward, so _joint_forward owns
            # its per-layer recomputation.
            self.qwen.gradient_checkpointing_enable({"use_reentrant": False})

    def train(self, mode: bool = True) -> SageVLAA2:
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.qwen.visual.eval()
        return self

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        version = state_dict.get(f"{prefix}_unified_token_schema_version")
        if version is not None and int(version.item()) != TOKEN_SCHEMA_VERSION:
            error_msgs.append(f"Token schema version mismatch: checkpoint={int(version.item())}, expected={TOKEN_SCHEMA_VERSION}")
        # An action-only model (predict_future_images=False) loading a future-image checkpoint keeps the leading
        # text/FAST/control rows of the tied token table and drops the 16K IBQ rows it never uses.
        for name, param in self.qwen.named_parameters(remove_duplicate=False):
            key = f"{prefix}qwen.{name}"
            tensor = state_dict.get(key)
            if tensor is not None and param is self.qwen.get_input_embeddings().weight and tensor.shape[0] > param.shape[0]:
                state_dict[key] = tensor[: param.shape[0]]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    # ---- IBQ bodies ---------------------------------------------------------------------------

    def _get_image_codec(self) -> Any:
        codec = self.__dict__.get("_image_codec")
        weight = self.qwen.get_input_embeddings().weight
        if codec is None:
            codec = IBQCodec(self.config.ibq_model_name_or_path, device=weight.device, dtype=weight.dtype)
            self.__dict__["_image_codec"] = codec
        elif isinstance(codec, IBQCodec):
            codec.device, codec.dtype = weight.device, weight.dtype
        return codec

    def _encode_ibq_bodies(
        self, *, input_ids: Tensor, body_mask: Tensor, ibq_coords: Tensor, view_indices: Tensor,
        frames_by_row: list[dict[tuple[int, int], Tensor]], kind: int,
    ) -> None:
        """Encode one frame per (sample, view) and write it into its body slot.

        Frames are grouped by size for the codec, not by view slot: slot ``k`` holds a different camera in
        different samples, and packed frames may differ in size across samples.
        """
        groups: dict[tuple[int, int], list[tuple[int, int, Tensor]]] = {}
        for row in range(input_ids.shape[0]):
            for camera_index in [int(view) for view in view_indices[row].tolist() if view >= 0]:
                frame = frames_by_row[row].get((kind, camera_index))
                if frame is None:
                    raise KeyError(f"Online IBQ tokenization needs a kind-{kind} frame of camera {camera_index}")
                groups.setdefault(tuple(frame.shape[-2:]), []).append((row, camera_index, frame))
        for entries in groups.values():
            images = torch.stack([frame for _, _, frame in entries])
            global_ids = ibq_code_ids_to_global_ids(self._get_image_codec().encode(images)).to(input_ids.device)
            for (row, camera_index, _), view_tokens in zip(entries, global_ids, strict=True):
                # ibq_coords[..., 0] is the camera index, so a view lands on its own tokens.
                positions = body_mask[row] & (ibq_coords[row, :, 0] == camera_index)
                input_ids[row, positions] = view_tokens.flatten()

    def materialize_training_ids(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Training ``(input_ids, labels)`` with every cond/future IBQ body encoded online and filled in."""
        input_ids = batch[f"{OBS_STR}.input_ids"].to(dtype=torch.long)
        labels = batch["labels"].to(dtype=torch.long)
        if not self.config.predict_future_images:
            return input_ids, labels
        input_ids, labels = input_ids.clone(), labels.clone()
        ibq_kind = batch[IBQ_KIND_KEY].to(device=input_ids.device, dtype=torch.long)
        ibq_coords = batch[IBQ_COORDS_KEY].to(device=input_ids.device, dtype=torch.long)
        view_indices = batch[FUTURE_VIEW_INDICES_KEY].to(device=input_ids.device, dtype=torch.long)
        frames_by_row = unpack_ibq_frames(batch)
        for kind in (IBQ_KIND_FUTURE, IBQ_KIND_COND):
            self._encode_ibq_bodies(
                input_ids=input_ids, body_mask=ibq_kind == kind, ibq_coords=ibq_coords, view_indices=view_indices,
                frames_by_row=frames_by_row, kind=kind,
            )
        # Future bodies are teacher forced: the labels are the inputs shifted left.
        label_mask = batch["labels.loss_kind"].to(device=input_ids.device, dtype=torch.long) == LOSS_FUTURE
        labels[label_mask] = input_ids[ibq_kind == IBQ_KIND_FUTURE]
        return input_ids, labels

    # ---- prefix embedding ---------------------------------------------------------------------

    def embed_inputs(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        state: Tensor,
        pixel_values: Tensor,
        image_grid_thw: Tensor,
        pixel_values_videos: Tensor | None = None,
        video_grid_thw: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Embed all ids from Qwen's tied table, then override marker, vision and state slots.

        Returns ``(inputs_embeds, safe_ids, flat_image_grid)``; ``safe_ids`` has the marker ids and padding
        zeroed, which is what ``get_rope_index`` reads.
        """
        # Marker ids sit above the table on purpose; sanitize them before the lookup.
        marker_mask = attention_mask & (input_ids >= CTX_TOKEN_START) & (input_ids < CTX_TOKEN_END)
        invalid = attention_mask & ~((input_ids >= 0) & (input_ids < self.vocab_size)) & ~marker_mask
        if bool(invalid.any()):
            raise ValueError(f"Attended token id {int(input_ids[invalid][0])} is outside the model vocabulary")
        safe_ids = input_ids.masked_fill(marker_mask | ~attention_mask, 0)
        inputs_embeds = self.qwen.get_input_embeddings()(safe_ids)
        if bool(marker_mask.any()):
            marker_embeds = self.context_marker_embeddings((input_ids[marker_mask] - CTX_TOKEN_START).long())
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[marker_mask] = marker_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)

        flat_grid = image_grid_thw.reshape(-1, 3)
        if pixel_values.ndim > 2:
            pixel_values = pixel_values.reshape(-1, pixel_values.shape[-1])
        image_mask = attention_mask & (safe_ids == int(self.qwen.config.image_token_id))
        image_embeds = self.qwen.get_image_features(
            pixel_values=pixel_values, image_grid_thw=flat_grid, return_dict=True
        ).pooler_output
        if isinstance(image_embeds, (tuple, list)):
            image_embeds = torch.cat(tuple(image_embeds), dim=0)
        if int(image_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(f"Image placeholder count {int(image_mask.sum())} != visual embeddings {image_embeds.shape[0]}")
        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask.unsqueeze(-1).expand_as(inputs_embeds),
            image_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
        )

        # The history clip is optional.  Qwen3.5 renders one video as ceil(T/2) timestamped vision spans
        # filled with ``video_pad``, so the placeholder count check is the same as for images.
        video_mask = attention_mask & (safe_ids == int(self.qwen.config.video_token_id))
        flat_video_grid = _flat_video_grid(video_grid_thw)
        if flat_video_grid is not None:
            if pixel_values_videos.ndim > 2:
                pixel_values_videos = pixel_values_videos.reshape(-1, pixel_values_videos.shape[-1])
            video_embeds = self.qwen.get_video_features(
                pixel_values_videos=pixel_values_videos, video_grid_thw=flat_video_grid, return_dict=True
            ).pooler_output
            if isinstance(video_embeds, (tuple, list)):
                video_embeds = torch.cat(tuple(video_embeds), dim=0)
            if int(video_mask.sum()) != video_embeds.shape[0]:
                raise ValueError(f"Video placeholder count {int(video_mask.sum())} != embeddings {video_embeds.shape[0]}")
            inputs_embeds = inputs_embeds.masked_scatter(
                video_mask.unsqueeze(-1).expand_as(inputs_embeds),
                video_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
            )
        elif bool(video_mask.any()):
            raise ValueError("Prompt contains video placeholders but no video grid was supplied")

        # Every prompt carries exactly one learned-state token.
        state_mask = attention_mask & (safe_ids == self.special_tokens.learned_state)
        state_embeds = self.state_projection(
            state.to(device=self.state_projection.weight.device, dtype=self.state_projection.weight.dtype)
        )
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[state_mask] = state_embeds[state_mask.any(dim=1)].to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        )
        return inputs_embeds, safe_ids, flat_grid

    def _build_position_ids(
        self, safe_ids: Tensor, flat_grid: Tensor, attention_mask: Tensor, ibq_kind: Tensor | None = None,
        ibq_coords: Tensor | None = None, video_grid_thw: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """The monotonic text plane plus Qwen's three MRoPE planes: ``[4, B, L]``."""
        flat_video_grid = _flat_video_grid(video_grid_thw)
        video_kwargs = {} if flat_video_grid is None else {"video_grid_thw": flat_video_grid}
        vision_position_ids, rope_deltas = self.qwen.model.get_rope_index(
            input_ids=safe_ids, image_grid_thw=flat_grid, attention_mask=attention_mask, **video_kwargs
        )
        text_position_ids = attention_mask.long().cumsum(dim=-1) - 1
        text_position_ids.masked_fill_(~attention_mask, 0)
        vision_position_ids = self._apply_ibq_positions(vision_position_ids, ibq_kind, ibq_coords)
        return torch.cat((text_position_ids.unsqueeze(0), vision_position_ids), dim=0), rope_deltas

    @staticmethod
    def _apply_ibq_positions(vision_position_ids: Tensor, ibq_kind: Tensor | None, ibq_coords: Tensor | None) -> Tensor:
        """Lay a ``(view, row, col)`` grid over the IBQ bodies.

        Without this the codec tokens are plain text positions and the generated region has no 2-D
        structure.  A conditioning view and the future view it conditions share one anchor (the plain
        position of the sample's first body token) and therefore one ``(view, row, col)``.
        """
        if ibq_kind is None:
            return vision_position_ids
        body_mask = ibq_kind != IBQ_KIND_NONE
        if not bool(body_mask.any()):
            return vision_position_ids
        base = vision_position_ids[0].gather(1, body_mask.int().argmax(dim=1, keepdim=True))
        grid = base.unsqueeze(0) + ibq_coords.permute(2, 0, 1).to(vision_position_ids.dtype)
        return torch.where(body_mask.unsqueeze(0), grid, vision_position_ids)

    def embed_prefix(
        self, batch: dict[str, Tensor], *, input_ids: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Prompt embeddings and positions for a training sequence or an inference prefix.

        Returns ``(inputs_embeds, attention_mask, position_ids, rope_deltas, safe_ids)``.
        """
        if input_ids is None:
            input_ids = batch[f"{OBS_STR}.input_ids"].to(dtype=torch.long)
        attention_mask = batch[f"{OBS_STR}.attention_mask"].to(dtype=torch.bool)
        inputs_embeds, safe_ids, flat_grid = self.embed_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            state=batch[OBS_STATE],
            pixel_values=batch[f"{OBS_STR}.pixel_values"],
            image_grid_thw=batch[f"{OBS_STR}.image_grid_thw"],
            pixel_values_videos=batch.get(PIXEL_VALUES_VIDEOS_KEY),
            video_grid_thw=batch.get(VIDEO_GRID_THW_KEY),
        )
        ibq_kind, ibq_coords = batch.get(IBQ_KIND_KEY), batch.get(IBQ_COORDS_KEY)
        position_ids, rope_deltas = self._build_position_ids(
            safe_ids,
            flat_grid,
            attention_mask,
            ibq_kind=None if ibq_kind is None else ibq_kind.to(device=safe_ids.device, dtype=torch.long),
            ibq_coords=None if ibq_coords is None else ibq_coords.to(device=safe_ids.device, dtype=torch.long),
            video_grid_thw=batch.get(VIDEO_GRID_THW_KEY),
        )
        return inputs_embeds, attention_mask, position_ids, rope_deltas, safe_ids

    # ---- cross-entropy on the text / FAST / future segments ---------------------------------

    def _segment_logits(self, hidden: Tensor, *, vocab_start: int, vocab_end: int, end_token: int | None = None) -> Tensor:
        """Project onto one tied-table slice and, when needed, its end-token row."""
        weight = self.qwen.get_output_embeddings().weight
        logits = F.linear(hidden, weight[vocab_start:vocab_end])
        if end_token is None:
            return logits
        return torch.cat((logits, F.linear(hidden, weight[end_token : end_token + 1])), dim=-1)

    def _token_losses(self, hidden: Tensor, labels: Tensor, kind: int) -> Tensor:
        """Per-token CE on one segment, over the whole table or the segment's own slice."""
        if self.config.loss_softmax_domain == LOSS_SOFTMAX_UNIFIED:
            logits = F.linear(hidden, self.qwen.get_output_embeddings().weight)
            return F.cross_entropy(logits.float(), labels, reduction="none")
        if kind == LOSS_FUTURE:
            logits = self._segment_logits(hidden, vocab_start=IBQ_TOKEN_START, vocab_end=IBQ_TOKEN_END)
            targets = global_ids_to_ibq_code_ids(labels)
        elif kind == LOSS_FAST:
            end_token = self.special_tokens.action_end
            logits = self._segment_logits(
                hidden, vocab_start=ACTION_TOKEN_MIN, vocab_end=ACTION_TOKEN_MAX + 1, end_token=end_token
            )
            targets = torch.where(labels == end_token, torch.full_like(labels, NUM_ACTION_TOKENS), labels - ACTION_TOKEN_MIN)
        else:
            end_token = self.special_tokens.subtask_end
            logits = self._segment_logits(hidden, vocab_start=0, vocab_end=ACTION_TOKEN_MIN, end_token=end_token)
            targets = torch.where(labels == end_token, torch.full_like(labels, ACTION_TOKEN_MIN), labels)
        if bool(((targets < 0) | (targets >= logits.shape[-1])).any()):
            raise ValueError("Labels contain a token outside the segment vocabulary")
        return F.cross_entropy(logits.float(), targets, reduction="none")

    def compute_losses(
        self, *, hidden: Tensor, labels: Tensor, loss_kind: Tensor, future_grid_hw: Tensor
    ) -> dict[str, Tensor]:
        """Text (Memory / Scene / Subtask) and FAST CE averaged per sample, future-image CE averaged per view."""
        losses = {}
        for name, kind in (("loss_text", LOSS_TEXT), ("loss_fast", LOSS_FAST), ("loss_future", LOSS_FUTURE)):
            positions = (loss_kind == kind).nonzero(as_tuple=False)
            if positions.numel() == 0:
                losses[name] = hidden.sum() * 0.0  # keeps every parameter in the graph
                continue
            sample_indices = positions[:, 0]
            token_losses = self._token_losses(
                hidden[positions[:, 0], positions[:, 1]], labels[positions[:, 0], positions[:, 1]], kind
            )
            if kind == LOSS_FUTURE:
                losses[name] = _mean_future_views(token_losses, sample_indices, future_grid_hw)
            else:
                losses[name] = _mean_per_sample(token_losses, sample_indices, batch_size=hidden.shape[0])
        return losses

    # ---- action-expert suffix -----------------------------------------------------------------

    def sample_noise(self, shape, device: torch.device) -> Tensor:
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize: int, device: torch.device) -> Tensor:
        time_beta = sample_beta(self.config.time_sampling_beta_alpha, self.config.time_sampling_beta_beta, bsize, device)
        time = time_beta * self.config.time_sampling_scale + self.config.time_sampling_offset
        return time.to(dtype=torch.float32, device=device)

    def embed_suffix(self, state: Tensor, noisy_actions: Tensor, timestep: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``[state] + [chunk_size action-time tokens]``: the state token opens its own attention block, the
        action tokens form one bidirectional block.  Returns float32 embeddings, a pad mask and the block mask."""
        # Inputs follow the projections' own dtype, so ``policy.to(bfloat16)`` keeps working.
        state_emb = self.state_proj(state.to(self.state_proj.weight.dtype))
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=self.config.min_period,
            max_period=self.config.max_period, device=timestep.device,
        ).to(self.action_in_proj.weight.dtype)
        action_emb = self.action_in_proj(noisy_actions.to(self.action_in_proj.weight.dtype))
        action_time_emb = torch.cat((action_emb, time_emb[:, None, :].expand_as(action_emb)), dim=2)
        action_time_emb = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(action_time_emb)))

        embs = torch.cat((state_emb[:, None, :], action_time_emb), dim=1)
        bsize, suffix_len = embs.shape[:2]
        pad_masks = torch.ones(bsize, suffix_len, dtype=torch.bool, device=embs.device)
        att_masks = torch.tensor([1, 1] + [0] * (self.config.chunk_size - 1), dtype=torch.long, device=embs.device)
        return embs, pad_masks, att_masks[None, :].expand(bsize, suffix_len)

    def _blocked_prefix_mask(self, safe_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Prefix positions the expert may not see: ``<|unified_action_start|>`` and everything after.

        In action-first sequences that is the FAST segment plus the cond/future blocks behind it, none of which
        exist when the expert runs at inference; in future-first sequences it is the FAST segment alone, so the
        expert sees the cond and future blocks exactly as the inference cache holds them.
        """
        return attention_mask & ((safe_ids == self.special_tokens.action_start).long().cumsum(dim=1) > 0)

    @staticmethod
    def _suffix_anchor(position_ids: Tensor, kept_mask: Tensor) -> Tensor:
        """Per-plane position of the last kept prefix token, ``[planes, B, 1]``; the suffix continues from here."""
        last_kept = kept_mask.shape[1] - 1 - kept_mask.flip(1).long().argmax(dim=1)
        index = last_kept.view(1, -1, 1).expand(position_ids.shape[0], -1, 1)
        return position_ids.gather(2, index)

    @staticmethod
    def _additive_mask(att_2d_masks: Tensor) -> Tensor:
        """``[B, 1, Q, K]`` float mask; finite, so a fully masked padding row stays NaN-free."""
        return torch.where(att_2d_masks[:, None], 0.0, OPENPI_ATTENTION_MASK_VALUE)

    # ---- joint training pass ------------------------------------------------------------------

    def _joint_forward(
        self, prefix_embeds: Tensor, suffix_embeds: Tensor, attention_mask_4d: Tensor, position_ids: Tensor,
        linear_attn_mask: Tensor, causal_prefix: bool,
    ) -> tuple[Tensor, Tensor]:
        """Every layer jointly on ``[prefix, suffix]``; with gradient checkpointing every layer is recomputed
        except the first ``gradient_checkpointing_decoder_uncheckpointed_full_layers`` full-attention ones."""
        inputs_embeds = [prefix_embeds, suffix_embeds]
        prefix_len = prefix_embeds.shape[1]
        checkpoint = self.config.gradient_checkpointing and self.training
        full_attention_seen = 0
        for layer_idx in range(self.qwen.config.text_config.num_hidden_layers):
            checkpoint_this_layer = checkpoint
            if self.qwen.language_model.layers[layer_idx].layer_type == "full_attention":
                checkpoint_this_layer &= (
                    full_attention_seen >= self.config.gradient_checkpointing_decoder_uncheckpointed_full_layers
                )
                full_attention_seen += 1
            layer_args = (
                layer_idx, inputs_embeds, attention_mask_4d, position_ids, self.qwen, self.action_expert, prefix_len,
                linear_attn_mask, causal_prefix,
            )
            if checkpoint_this_layer:
                inputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_layer_complete, *layer_args, use_reentrant=False, preserve_rng_state=False
                )
            else:
                inputs_embeds = compute_layer_complete(*layer_args)
        return self.qwen.model.language_model.norm(inputs_embeds[0]), self.action_expert.norm(inputs_embeds[1])

    def _joint_training_pass(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Embed prefix and noisy suffix, run the joint loop; returns ``(prefix_out, suffix_out, u_t, labels)``."""
        input_ids, labels = self.materialize_training_ids(batch)
        inputs_embeds, attention_mask, position_ids, _, safe_ids = self.embed_prefix(batch, input_ids=input_ids)
        actions = batch[ACTION].to(device=inputs_embeds.device, dtype=torch.float32)
        state = batch[OBS_STATE].to(device=inputs_embeds.device, dtype=torch.float32)

        noise_samples = self.config.num_flow_matching_samples
        if noise_samples > 1:
            actions = actions.repeat_interleave(noise_samples, dim=0)
            state = state.repeat_interleave(noise_samples, dim=0)
        noise = self.sample_noise(actions.shape, actions.device)
        time = self.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        suffix_embeds, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, time)
        suffix_embeds = suffix_embeds.to(dtype=inputs_embeds.dtype)
        # All noise replicas share the suffix geometry: keep B mask/position templates, not B*K.
        suffix_pad_masks = suffix_pad_masks[::noise_samples]
        suffix_att_masks = suffix_att_masks[::noise_samples]
        prefix_len, suffix_len = attention_mask.shape[1], suffix_pad_masks.shape[1]

        # Prefix rows are causal (their block mask is their own pad mask); the suffix appends its two blocks.
        pad_masks = torch.cat((attention_mask, suffix_pad_masks), dim=1)
        att_masks = torch.cat((attention_mask.long(), suffix_att_masks), dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        blocked = self._blocked_prefix_mask(safe_ids, attention_mask)
        att_2d_masks[:, prefix_len:, :prefix_len] &= ~blocked[:, None, :]

        anchor = self._suffix_anchor(position_ids, attention_mask & ~blocked)
        suffix_position_ids = anchor + torch.arange(1, suffix_len + 1, device=anchor.device)
        joint_position_ids = torch.cat((position_ids, suffix_position_ids), dim=-1)

        prefix_out, suffix_out = self._joint_forward(
            inputs_embeds,
            suffix_embeds,
            self._additive_mask(att_2d_masks),
            joint_position_ids[1:],  # the three MRoPE planes; plane 0 is the text-position plane
            pad_masks,
            causal_prefix=_is_right_padded_prefix(attention_mask),
        )
        return prefix_out, suffix_out, u_t, labels

    _POSITIONAL_KEYS = (
        f"{OBS_STR}.input_ids", f"{OBS_STR}.attention_mask", "labels", "labels.loss_kind", IBQ_KIND_KEY, IBQ_COORDS_KEY,
    )

    def _trim_to_batch_max(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Drop the trailing columns every row pads.

        With causal attention, causal recurrence and cumsum positions no valid token reads past its own row's
        padding, so cutting the batch to its longest valid row leaves every output and loss unchanged.
        """
        valid_len = int(batch[f"{OBS_STR}.attention_mask"].to(dtype=torch.bool).sum(dim=1).max())
        return {key: value[:, :valid_len] if key in self._POSITIONAL_KEYS else value for key, value in batch.items()}

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        batch = self._trim_to_batch_max(batch)
        prefix_out, suffix_out, u_t, labels = self._joint_training_pass(batch)
        losses = self.compute_losses(
            hidden=prefix_out, labels=labels, loss_kind=batch["labels.loss_kind"].to(dtype=torch.long),
            future_grid_hw=batch[FUTURE_GRID_HW_KEY],
        )
        v_t = _fp32_head(self.action_out_proj, suffix_out[:, -self.config.chunk_size :])
        # Average within each observation's K replicas first, then over observations, so the FM/CE ratio
        # does not change with K.
        fm_per_replica = F.mse_loss(v_t.float(), u_t, reduction="none").mean(dim=(1, 2))
        fm_per_sample = fm_per_replica.reshape(-1, self.config.num_flow_matching_samples).mean(dim=1)
        losses["loss_action"] = fm_per_sample.sum() / fm_per_sample.new_tensor(fm_per_sample.shape[0])
        ce = losses["loss_text"] + losses["loss_fast"] + losses["loss_future"]
        return ce + self.config.fm_loss_weight * losses["loss_action"], losses

    # ---- inference: prefix ---------------------------------------------------------------------

    def _segment_start_ids(self, like: Tensor) -> Tensor:
        tokens = self.special_tokens
        return like.new_tensor([tokens.subtask_start, tokens.cond_start, tokens.future_start, tokens.action_start])

    def _prepare_generation_prefix(
        self, batch: dict[str, Tensor], *, requested_order: int
    ) -> tuple[dict[str, Tensor], list[list[int]]]:
        """Cut each row to its semantic prefix and left-pad the batch; the cond frames and the future-view
        bookkeeping ride along so the future-first image stage can extend the prefix."""
        device = self.qwen.get_input_embeddings().weight.device
        input_ids = torch.as_tensor(batch[f"{OBS_STR}.input_ids"], device=device).long()
        attention_mask = torch.as_tensor(batch[f"{OBS_STR}.attention_mask"], device=device).bool()
        mode_token = (self.special_tokens.action_image, self.special_tokens.image_action)[requested_order]
        semantic_ids = [
            self._extract_semantic_prefix(input_ids[row], attention_mask[row], mode_token=mode_token)
            for row in range(input_ids.shape[0])
        ]
        compact_ids, compact_mask = self._left_pad_prefixes(semantic_ids, device)
        prefix_batch = {
            OBS_STATE: torch.as_tensor(batch[OBS_STATE], device=device),
            f"{OBS_STR}.pixel_values": torch.as_tensor(batch[f"{OBS_STR}.pixel_values"], device=device),
            f"{OBS_STR}.image_grid_thw": torch.as_tensor(batch[f"{OBS_STR}.image_grid_thw"], device=device).long(),
            f"{OBS_STR}.input_ids": compact_ids,
            f"{OBS_STR}.attention_mask": compact_mask,
        }
        for key in (
            PIXEL_VALUES_VIDEOS_KEY, VIDEO_GRID_THW_KEY, FUTURE_VIEW_INDICES_KEY, FUTURE_GRID_HW_KEY,
            IBQ_FRAMES_KEY, IBQ_FRAME_META_KEY, IBQ_FRAME_COUNT_KEY,
        ):
            if key in batch:
                prefix_batch[key] = torch.as_tensor(batch[key], device=device)
        return prefix_batch, semantic_ids

    def _extract_semantic_prefix(self, input_ids: Tensor, attention_mask: Tensor, *, mode_token: int) -> list[int]:
        """Everything before the first segment-start token after the predict-mode token."""
        modes = input_ids.new_tensor((self.special_tokens.action_image, self.special_tokens.image_action))
        mode_positions = (attention_mask & torch.isin(input_ids, modes)).nonzero(as_tuple=False).flatten()
        if mode_positions.numel() != 1 or int(input_ids[mode_positions[0]]) != mode_token:
            raise ValueError("inference_order does not match the prompt; rebuild it with build_inference()")
        segment_starts = (attention_mask & torch.isin(input_ids, self._segment_start_ids(input_ids))).nonzero().flatten()
        segment_starts = segment_starts[segment_starts > mode_positions[0]]
        end = int(segment_starts[0]) if segment_starts.numel() else int(attention_mask.nonzero()[-1]) + 1
        if not bool(attention_mask[:end].all()):
            raise ValueError("The semantic inference prefix cannot contain masked holes")
        return input_ids[:end].tolist()

    @staticmethod
    def _left_pad_prefixes(rows: list[list[int]], device: torch.device) -> tuple[Tensor, Tensor]:
        length = max(len(ids) for ids in rows)
        compact_ids = torch.zeros((len(rows), length), dtype=torch.long, device=device)
        compact_mask = torch.zeros((len(rows), length), dtype=torch.bool, device=device)
        for row, ids in enumerate(rows):
            compact_ids[row, length - len(ids) :] = torch.tensor(ids, device=device)
            compact_mask[row, length - len(ids) :] = True
        return compact_ids, compact_mask

    def _prefill_generation(self, batch: dict[str, Tensor]) -> tuple[Tensor, Any, Tensor, Tensor]:
        """Run the language model over a prepared prefix with a KV cache.

        Returns ``(last_hidden, past_key_values, attention_mask, rope_deltas)``.
        """
        inputs_embeds, attention_mask, position_ids, rope_deltas, _ = self.embed_prefix(batch)
        outputs = self.qwen.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long),
            use_cache=True,
            return_dict=True,
        )
        return outputs.last_hidden_state[:, -1], outputs.past_key_values, attention_mask, rope_deltas

    def _decode_generation_step(
        self, *, token_ids: Tensor, past_key_values: Any, attention_mask: Tensor, rope_deltas: Tensor,
        ibq_positions: Tensor | None = None,
    ) -> tuple[Tensor, Any, Tensor]:
        """Feed one token per row through the cached language model.

        ``ibq_positions`` (``[B, 3]``) overrides the vision planes for IBQ body tokens.
        """
        inputs_embeds = self.qwen.get_input_embeddings()(token_ids).unsqueeze(1)
        cache_position = torch.tensor([attention_mask.shape[1]], device=attention_mask.device, dtype=torch.long)
        attention_mask = F.pad(attention_mask, (0, 1), value=True)
        bsize = attention_mask.shape[0]
        text_positions = (attention_mask.long().sum(dim=-1) - 1).view(1, bsize, 1)
        vision_positions = (cache_position[0] + rope_deltas[:, 0]).view(1, bsize, 1).expand(3, -1, -1)
        if ibq_positions is not None:
            vision_positions = ibq_positions.t().unsqueeze(-1)
        outputs = self.qwen.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=torch.cat((text_positions, vision_positions), dim=0),
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=True,
            return_dict=True,
        )
        return outputs.last_hidden_state[:, -1], outputs.past_key_values, attention_mask

    @staticmethod
    def _cache_tail_positions(attention_mask: Tensor, rope_deltas: Tensor) -> Tensor:
        """``[4, B, 1]`` position of the last cached token, the anchor the suffix continues from.

        Text plane: attended count - 1.  Vision planes: cache length - 1 plus the rope delta, which is what
        ``get_rope_index`` assigns a plain token; the IBQ grid never touches boundary tokens, so this also
        holds after the image stage.
        """
        text = (attention_mask.long().sum(dim=-1) - 1).view(1, -1, 1)
        vision = (attention_mask.shape[1] - 1 + rope_deltas[:, 0]).view(1, -1, 1).expand(3, -1, -1)
        return torch.cat((text, vision), dim=0)

    # ---- inference: text reasoning -------------------------------------------------------------

    def _greedy_text_tokens(self, hidden: Tensor) -> Tensor:
        """Argmax over the Qwen text vocabulary plus the segment end sentinel."""
        logits = self._segment_logits(
            hidden, vocab_start=0, vocab_end=ACTION_TOKEN_MIN, end_token=self.special_tokens.subtask_end
        )
        choices = logits.argmax(dim=-1)
        return torch.where(choices == ACTION_TOKEN_MIN, torch.full_like(choices, self.special_tokens.subtask_end), choices)

    def _language_request(self, batch: dict[str, Tensor], bsize: int) -> tuple[list[list[int]], list[bool]]:
        """Per row: the forced segment ids from ``build_inference`` and whether the model decodes the rest."""
        if LANGUAGE_IDS_KEY not in batch:
            return [[] for _ in range(bsize)], [False] * bsize
        ids = torch.as_tensor(batch[LANGUAGE_IDS_KEY]).long().reshape(bsize, -1).tolist()
        lengths = torch.as_tensor(batch[LANGUAGE_LENGTH_KEY]).long().reshape(bsize).tolist()
        generate = torch.as_tensor(batch[LANGUAGE_GENERATE_KEY]).bool().reshape(bsize).tolist()
        return [row[:length] for row, length in zip(ids, lengths, strict=True)], generate

    def _generate_language_ids(
        self, prepared: dict[str, Tensor], semantic_ids: list[list[int]], forced_ids: list[list[int]], generate: list[bool]
    ) -> list[list[int]]:
        """Greedy decode of the segment's remaining fields after ``<subtask_start>`` and the forced ids.

        Each row's ``[prompt, <subtask_start>, *forced]`` is prefilled left-padded, so the decode starts exactly
        where a training sequence's teacher-forced body would continue.  The cache is not kept: in future-first
        order the cond blocks must follow the segment inside one prefill (Qwen3.5's recurrent layers only
        continue a cache one token at a time), so the caller re-prefills with the closed segment.
        """
        generated: list[list[int]] = [[] for _ in semantic_ids]
        done = [not flag for flag in generate]
        if all(done):
            return generated
        opened = [[*prefix, self.special_tokens.subtask_start, *forced] for prefix, forced in zip(semantic_ids, forced_ids, strict=True)]
        compact_ids, compact_mask = self._left_pad_prefixes(opened, prepared[f"{OBS_STR}.input_ids"].device)
        opened_batch = {**prepared, f"{OBS_STR}.input_ids": compact_ids, f"{OBS_STR}.attention_mask": compact_mask}
        hidden, past_key_values, attention_mask, rope_deltas = self._prefill_generation(opened_batch)
        for _ in range(self.config.max_subtask_tokens + 1):
            next_ids = self._greedy_text_tokens(hidden)
            for row, token in enumerate(next_ids.tolist()):
                if done[row]:
                    continue
                if token == self.special_tokens.subtask_end:
                    done[row] = True
                else:
                    generated[row].append(token)
            if all(done):
                return generated
            hidden, past_key_values, attention_mask = self._decode_generation_step(
                token_ids=next_ids, past_key_values=past_key_values, attention_mask=attention_mask, rope_deltas=rope_deltas
            )
        raise RuntimeError("Generation did not emit subtask_end within max_subtask_tokens")

    def decode_subtasks(self, subtask_ids: list[Tensor]) -> list[str]:
        """Language segment ids -> text (parse it with ``transform_sagevla_a2.parse_language_segment``)."""
        return self.__dict__["_tokenizer"].batch_decode(
            [ids.tolist() for ids in subtask_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    # ---- inference: visual reasoning ------------------------------------------------------------

    def _generation_views(self, batch: dict[str, Tensor]) -> tuple[list[int], Tensor]:
        """Cameras to generate (batch-uniform) and their IBQ grids, read from the packed cond frames."""
        device = self.qwen.get_input_embeddings().weight.device
        stored_views = torch.as_tensor(batch[FUTURE_VIEW_INDICES_KEY]).reshape(-1, self.config.max_predicted_views)[0]
        views = [int(view) for view in stored_views if view >= 0]
        cond_frames = unpack_ibq_frames(batch)[0]
        grid_hw = [[size // IBQ_DOWNSAMPLE_FACTOR for size in cond_frames[(IBQ_KIND_COND, view)].shape[-2:]] for view in views]
        return views, torch.tensor(grid_hw, dtype=torch.long, device=device)

    def _extend_prefix_with_cond_blocks(
        self, prepared: dict[str, Tensor], semantic_ids: list[list[int]], views: list[int], grid_hw: Tensor
    ) -> dict[str, Tensor]:
        """Append ``V x (<cond_start> body <cond_end>)`` and the first ``<future_start>`` to each prefix.

        The cond tokens are known before anything is generated, so they join the single prefill.  ``ibq_kind``
        and ``ibq_coords`` are laid out as the sequence builder does, so the grid positions come from the
        training path (``_apply_ibq_positions``).
        """
        device = prepared[f"{OBS_STR}.input_ids"].device
        rows_ids, rows_kind, rows_coords = [], [], []
        for prefix, row_frames in zip(semantic_ids, unpack_ibq_frames(prepared), strict=True):
            ids, kind, coords = list(prefix), [IBQ_KIND_NONE] * len(prefix), [(0, 0, 0)] * len(prefix)
            for slot, camera_index in enumerate(views):
                codes = self._get_image_codec().encode(row_frames[(IBQ_KIND_COND, camera_index)].unsqueeze(0))
                body = ibq_code_ids_to_global_ids(codes).flatten().tolist()
                grid_w = int(grid_hw[slot, 1])
                ids += [self.special_tokens.cond_start, *body, self.special_tokens.cond_end]
                kind += [IBQ_KIND_NONE, *([IBQ_KIND_COND] * len(body)), IBQ_KIND_NONE]
                coords += [(0, 0, 0), *((camera_index, i // grid_w, i % grid_w) for i in range(len(body))), (0, 0, 0)]
            rows_ids.append([*ids, self.special_tokens.future_start])
            rows_kind.append([*kind, IBQ_KIND_NONE])
            rows_coords.append([*coords, (0, 0, 0)])
        compact_ids, compact_mask = self._left_pad_prefixes(rows_ids, device)
        length = compact_ids.shape[1]
        ibq_kind = torch.zeros_like(compact_ids)
        ibq_coords = torch.zeros((len(rows_ids), length, 3), dtype=torch.long, device=device)
        for row, (kind, coords) in enumerate(zip(rows_kind, rows_coords, strict=True)):
            ibq_kind[row, length - len(kind) :] = torch.tensor(kind, device=device)
            ibq_coords[row, length - len(kind) :] = torch.tensor(coords, dtype=torch.long, device=device)
        return {
            **prepared, f"{OBS_STR}.input_ids": compact_ids, f"{OBS_STR}.attention_mask": compact_mask,
            IBQ_KIND_KEY: ibq_kind, IBQ_COORDS_KEY: ibq_coords,
        }

    def _generate_future_bodies(
        self, hidden: Tensor, past_key_values: Any, attention_mask: Tensor, rope_deltas: Tensor, ibq_base: Tensor,
        views: list[int], grid_hw: Tensor,
    ) -> tuple[Tensor, Any, Tensor, dict[int, Tensor]]:
        """Greedy IBQ decode of every future view into the cache.

        On entry the cache tail is the first view's ``<|unified_future_start|>``.  Body tokens carry
        ``ibq_base + (view, row, col)`` on the vision planes, boundary tokens the plain decoding position, as
        ``_apply_ibq_positions`` lays out a training sequence.  Returns the new tail state and the generated
        global ids per camera, ``[B, h, w]``.
        """
        bsize, device = hidden.shape[0], hidden.device
        future_tokens: dict[int, Tensor] = {}
        for slot, camera_index in enumerate(views):
            grid_h, grid_w = (int(value) for value in grid_hw[slot])
            body = torch.zeros((bsize, grid_h * grid_w), dtype=torch.long, device=device)
            for offset in range(grid_h * grid_w):
                logits = self._segment_logits(hidden, vocab_start=IBQ_TOKEN_START, vocab_end=IBQ_TOKEN_END)
                body[:, offset] = next_ids = logits.argmax(dim=-1) + IBQ_TOKEN_OFFSET
                coord = torch.tensor([camera_index, offset // grid_w, offset % grid_w], device=device)
                hidden, past_key_values, attention_mask = self._decode_generation_step(
                    token_ids=next_ids, past_key_values=past_key_values, attention_mask=attention_mask,
                    rope_deltas=rope_deltas, ibq_positions=ibq_base.view(-1, 1) + coord.view(1, 3),
                )
            future_tokens[camera_index] = body.view(bsize, grid_h, grid_w)
            boundary = [self.special_tokens.future_end]
            if slot + 1 < len(views):
                boundary.append(self.special_tokens.future_start)
            for token in boundary:
                hidden, past_key_values, attention_mask = self._decode_generation_step(
                    token_ids=torch.full((bsize,), token, dtype=torch.long, device=device),
                    past_key_values=past_key_values, attention_mask=attention_mask, rope_deltas=rope_deltas,
                )
        return hidden, past_key_values, attention_mask, future_tokens

    @torch.no_grad()
    def decode_future_images(self, future_tokens: dict[int, Tensor]) -> dict[int, Tensor]:
        """Model-global IBQ ids ``[B, h, w]`` per camera -> images in [0, 1]."""
        codec = self._get_image_codec()
        return {camera: codec.decode(global_ids_to_ibq_code_ids(ids)) for camera, ids in future_tokens.items()}

    # ---- inference: prefix stage + flow matching ------------------------------------------------

    def _prefix_stage(
        self, batch: dict[str, Tensor], *, requested_order: int
    ) -> tuple[Any, Tensor, Tensor, dict[int, Tensor] | None, list[Tensor] | None]:
        """Prefill the semantic prefix, after the text stage and, in future-first order, the image stage.

        Returns ``(past_key_values, attention_mask, anchor, future_tokens, subtask_ids)``: ``anchor`` is the
        ``[4, B, 1]`` position the suffix continues from, ``future_tokens`` the generated IBQ ids per camera
        (``None`` in action-first order) and ``subtask_ids`` the language segment body per row -- the forced ids
        followed by the decoded ones (``None`` when the batch requests no segment).
        """
        if requested_order == ORDER_FUTURE_FIRST and not self.config.predict_future_images:
            raise ValueError("future_first inference needs predict_future_images=True")
        prepared, semantic_ids = self._prepare_generation_prefix(batch, requested_order=requested_order)
        device = prepared[f"{OBS_STR}.input_ids"].device
        subtask_ids = None
        forced_ids, generate = self._language_request(batch, len(semantic_ids))
        if any(forced_ids) or any(generate):
            generated = self._generate_language_ids(prepared, semantic_ids, forced_ids, generate)
            subtask_ids = [torch.tensor([*forced, *ids], dtype=torch.long, device=device) for forced, ids in zip(forced_ids, generated, strict=True)]
            semantic_ids = [
                [*prefix, self.special_tokens.subtask_start, *ids.tolist(), self.special_tokens.subtask_end]
                for prefix, ids in zip(semantic_ids, subtask_ids, strict=True)
            ]
            compact_ids, compact_mask = self._left_pad_prefixes(semantic_ids, device)
            prepared = {**prepared, f"{OBS_STR}.input_ids": compact_ids, f"{OBS_STR}.attention_mask": compact_mask}
        if requested_order == ORDER_ACTION_FIRST:
            _, past_key_values, attention_mask, rope_deltas = self._prefill_generation(prepared)
            return past_key_values, attention_mask, self._cache_tail_positions(attention_mask, rope_deltas), None, subtask_ids
        views, grid_hw = self._generation_views(prepared)
        extended = self._extend_prefix_with_cond_blocks(prepared, semantic_ids, views, grid_hw)
        hidden, past_key_values, attention_mask, rope_deltas = self._prefill_generation(extended)
        ibq_base = (extended[IBQ_KIND_KEY] != IBQ_KIND_NONE).int().argmax(dim=1) + rope_deltas[:, 0]
        _, past_key_values, attention_mask, future_tokens = self._generate_future_bodies(
            hidden, past_key_values, attention_mask, rope_deltas, ibq_base, views, grid_hw
        )
        anchor = self._cache_tail_positions(attention_mask, rope_deltas)
        return past_key_values, attention_mask, anchor, future_tokens, subtask_ids

    @torch.no_grad()
    def sample_actions(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        num_steps: int | None = None,
        inference_order: str | None = None,
        return_future_tokens: bool = False,
        return_subtask_ids: bool = False,
    ) -> Tensor | tuple:
        """One VLM prefix stage, then Euler steps of the expert alone against its cache.

        The normalized chunk ``[B, chunk_size, max_action_dim]``, or a tuple that appends the future tokens and
        the language segment ids in that order for each ``return_*`` flag set.
        """
        with _inference_autocast(self):
            requested_order = order_from_name(inference_order or self.config.inference_order)
            past_key_values, attention_mask, anchor, future_tokens, subtask_ids = self._prefix_stage(
                batch, requested_order=requested_order
            )
            state = torch.as_tensor(batch[OBS_STATE], device=anchor.device).to(torch.float32)
            bsize, device = state.shape[0], state.device
            if noise is None:
                noise = self.sample_noise((bsize, self.config.chunk_size, self.config.max_action_dim), device)
            num_steps = num_steps or self.config.num_inference_steps

            dt = -1.0 / num_steps
            x_t = noise.to(torch.float32)
            time = torch.tensor(1.0, dtype=torch.float32, device=device)
            while time >= -dt / 2:
                v_t = self.denoise_step(state, attention_mask, past_key_values, anchor, x_t, time.expand(bsize))
                x_t = x_t + dt * v_t
                time = time + dt
            return _with_prefix_outputs(x_t, future_tokens, subtask_ids, return_future_tokens, return_subtask_ids)

    def denoise_step(
        self, state: Tensor, prefix_pad_masks: Tensor, past_key_values, anchor: Tensor, x_t: Tensor, timestep: Tensor
    ) -> Tensor:
        suffix_embeds, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, timestep)
        suffix_embeds = suffix_embeds.to(dtype=self.qwen.get_input_embeddings().weight.dtype)
        bsize, suffix_len = suffix_pad_masks.shape
        # The cache holds only what the expert may see (no FAST segment), so every attended token is visible.
        prefix_2d_masks = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_pad_masks.shape[1])
        att_2d_masks = torch.cat((prefix_2d_masks, make_att_2d_masks(suffix_pad_masks, suffix_att_masks)), dim=2)
        # Reads the VLM cache without updating it (the transformers_replace use_cache=False branch), so every
        # step sees the same prefix.
        outputs = self.action_expert(
            inputs_embeds=suffix_embeds,
            attention_mask=self._additive_mask(att_2d_masks),
            position_ids=anchor + torch.arange(1, suffix_len + 1, device=anchor.device),
            past_key_values=past_key_values,
            use_cache=False,
            return_dict=True,
        )
        return _fp32_head(self.action_out_proj, outputs.last_hidden_state[:, -self.config.chunk_size :])


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


class SageVLAA2Policy(PreTrainedPolicy):
    """SageVLA-A2 policy wrapper for LeRobot training and evaluation."""

    config_class = SageVLAA2Config
    name = "sagevla_a2"

    def __init__(self, config: SageVLAA2Config, **model_kwargs) -> None:
        super().__init__(config)
        config.validate_features()
        self.model = SageVLAA2(config, **model_kwargs)
        if config.device is not None:
            self.to(config.device)
        self.reset()

    def __str__(self) -> str:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        expert_params = sum(p.numel() for p in self.model.action_expert.parameters())
        lines = [
            "=" * 60,
            f"Policy: {self.__class__.__name__}",
            f"  - Policy params       : {format_big_number(total_params)}",
            f"  - Trainable params    : {format_big_number(trainable_params)}",
            f"  - Action expert params: {format_big_number(expert_params)}",
            f"  - VLM                 : {self.config.vlm_model_name_or_path}",
            f"  - History             : {self.config.context_slot_count} x stride {self.config.context_slot_stride}",
            f"  - Future images       : {self.config.predict_future_images} (views {self.config.future_image_indices}, "
            f"p_future_first {self.config.future_first_probability}, inference {self.config.inference_order})",
            f"  - FM samples / weight : {self.config.num_flow_matching_samples} / {self.config.fm_loss_weight}",
            "=" * 60,
        ]
        return "\n".join(lines)

    def get_optim_params(self):
        return (p for p in self.parameters() if p.requires_grad)

    # The expert-side small projections are created float32 while the backbone carries config.dtype.
    _FP32_ACTION_PATH_MODULES = ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")

    def to(self, *args, **kwargs) -> SageVLAA2Policy:
        # Keep the action path float32 across ordinary device moves.  DeepSpeed first calls
        # ``module.bfloat16()`` and then ``module.to(device)``; the path is then already bf16 and must stay so,
        # otherwise one AdamW group holds mixed dtypes before ZeRO flattening.
        preserve_action_path_fp32 = self.model.action_out_proj.weight.dtype == torch.float32
        super().to(*args, **kwargs)
        if preserve_action_path_fp32:
            for module_name in self._FP32_ACTION_PATH_MODULES:
                getattr(self.model, module_name).to(torch.float32)
        return self

    def reset(self) -> None:
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        loss, losses = self.model(batch)
        return loss, {"loss": loss.item(), **{name: value.item() for name, value in losses.items()}}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        self.eval()
        actions = self.model.sample_actions(batch).to(device=batch[OBS_STATE].device, dtype=torch.float32)
        return actions[:, :, : self.config.output_features[ACTION].shape[0]]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        self.eval()
        if not self._action_queue:
            actions = self.predict_action_chunk(batch, **kwargs)
            self._action_queue.extend(actions[:, : self.config.n_action_steps].transpose(0, 1))
        return self._action_queue.popleft()
