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

"""Token contract of SageVLA-A2: the model vocabulary, the FAST codec and the training sequence.

Model vocabulary (model-global ids)::

    [0, 248077)            Qwen3.5 text
    [248077, 250125)       FAST action tokens  <robot_action_i>
    [250125, 250136)       control tokens      (UNIFIED_SPECIAL_TOKENS)
    [250136, 266520)       IBQ image codes     (model-only, never in the HF tokenizer)
    [266520, 266524)       context markers     (own embedding table, input-only)

One training sequence::

    prompt  [<subtask_start> Memory/Scene/Subtask <subtask_end>]
            action-first:  <action_start> FAST <action_end>  [cond blocks] [future blocks]
            future-first:  [cond blocks] [future blocks]  <action_start> FAST <action_end>
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download

from lerobot.policies.sagevla_a2.ibq_codec import IBQ_VOCAB_SIZE

IGNORE_INDEX = -100

LOSS_NONE = 0
LOSS_TEXT = 1
LOSS_FAST = 2
LOSS_FUTURE = 3

# Which IBQ body a position belongs to. Conditioning bodies carry LOSS_NONE, so
# loss_kind alone cannot locate them.
IBQ_KIND_NONE = 0
IBQ_KIND_COND = 1
IBQ_KIND_FUTURE = 2
NO_IBQ_COORD = -1

ORDER_ACTION_FIRST = 0
ORDER_FUTURE_FIRST = 1
INFERENCE_ORDER_BY_NAME = {"action_first": ORDER_ACTION_FIRST, "future_first": ORDER_FUTURE_FIRST}

QWEN_TEXT_VOCAB_SIZE = 248_077
ACTION_TOKEN_MIN = QWEN_TEXT_VOCAB_SIZE
ACTION_TOKEN_MAX = 250_124
NUM_ACTION_TOKENS = ACTION_TOKEN_MAX - ACTION_TOKEN_MIN + 1
CONTROL_TOKEN_START = ACTION_TOKEN_MAX + 1
CONTROL_TOKEN_END = 250_136
IBQ_TOKEN_START = IBQ_TOKEN_OFFSET = CONTROL_TOKEN_END
IBQ_TOKEN_END = IBQ_TOKEN_START + IBQ_VOCAB_SIZE
MODEL_VOCAB_SIZE = IBQ_TOKEN_END
DEFAULT_FAST_TOKENIZER_NAME = "physical-intelligence/fast"

LEARNED_STATE_TOKEN = "<|learned_state|>"
IMAGE_ACTION_TOKEN = "<|image_action|>"
ACTION_IMAGE_TOKEN = "<|action_image|>"
UNIFIED_SPECIAL_TOKENS = (
    LEARNED_STATE_TOKEN,
    IMAGE_ACTION_TOKEN,
    ACTION_IMAGE_TOKEN,
    "<|unified_subtask_start|>",
    "<|unified_subtask_end|>",
    "<|unified_future_start|>",
    "<|unified_future_end|>",
    "<|unified_action_start|>",
    "<|unified_action_end|>",
    "<|unified_cond_start|>",
    "<|unified_cond_end|>",
)

# Context markers sit above the IBQ range and get their own embedding rows. Demo and goal are unused by
# SageVLA-A2 but keep their rows so the checkpoint layout stays fixed.
TOKEN_SCHEMA_VERSION = 8
CTX_TOKEN_START = IBQ_TOKEN_END
CTX_HIST_TOKEN_ID = CTX_TOKEN_START
CTX_NOW_TOKEN_ID = CTX_TOKEN_START + 3
CTX_TOKEN_END = CTX_TOKEN_START + 4
CTX_HIST_TOKEN = "<|ctx_hist|>"
CTX_NOW_TOKEN = "<|ctx_now|>"
CTX_MARKERS = (CTX_HIST_TOKEN, CTX_NOW_TOKEN)
# A pinned first frame is rendered twice, one Qwen video temporal patch (2 frames) of its own: alone it would
# merge with the next history frame and render their averaged "<x.x seconds>".
PINNED_FIRST_FRAME_COPIES = 2

# The language segment ``Memory: ..\nScene: ..\nSubtask: ..`` holds any subset of these fields in this
# order: what is known (the last finished subtask) before what is inferred, so a caller can force any
# prefix of the fields and let the model decode the rest.
LANGUAGE_FIELDS = ("Memory", "Scene", "Subtask")

LOSS_SOFTMAX_SEGMENT = "segment"
LOSS_SOFTMAX_UNIFIED = "unified"
LOSS_SOFTMAX_DOMAINS = (LOSS_SOFTMAX_SEGMENT, LOSS_SOFTMAX_UNIFIED)

FUTURE_VIEW_SAMPLING_ALL = "all"
FUTURE_VIEW_SAMPLING_HEAD_ONLY = "head_only"
FUTURE_VIEW_SAMPLING_HEAD_PLUS = "head_plus"
FUTURE_VIEW_SAMPLING_MODES = (FUTURE_VIEW_SAMPLING_ALL, FUTURE_VIEW_SAMPLING_HEAD_ONLY, FUTURE_VIEW_SAMPLING_HEAD_PLUS)


@dataclass(frozen=True)
class UnifiedSpecialTokenIds:
    learned_state: int
    image_action: int
    action_image: int
    subtask_start: int
    subtask_end: int
    future_start: int
    future_end: int
    action_start: int
    action_end: int
    cond_start: int
    cond_end: int


@dataclass(frozen=True)
class ContextSlot:
    """One history frame: the head camera ``[C,H,W]`` at an episode-relative frame index."""

    image: torch.Tensor
    frame_index: int


def _add_token_block(tokenizer: Any, tokens: Sequence[str], expected_ids: list[int]) -> list[int]:
    """Register ``tokens`` once and check they land on their fixed ids."""
    vocabulary = tokenizer.get_vocab()
    present = [token in vocabulary for token in tokens]
    if any(present) and not all(present):
        raise ValueError(f"Tokenizer has a partial set of {tokens[0]}...")
    if not any(present):
        tokenizer.add_special_tokens({"additional_special_tokens": list(tokens)})
    token_ids = [tokenizer.convert_tokens_to_ids(token) for token in tokens]
    if token_ids != expected_ids:
        raise ValueError(f"Token ids of {tokens[0]}... must be [{expected_ids[0]}, {expected_ids[-1]}]")
    return token_ids


def ensure_unified_special_tokens(tokenizer: Any) -> UnifiedSpecialTokenIds:
    """Install the FAST tokens, then the eleven control tokens, at their fixed ids."""
    action_tokens = [f"<robot_action_{index}>" for index in range(NUM_ACTION_TOKENS)]
    _add_token_block(tokenizer, action_tokens, list(range(ACTION_TOKEN_MIN, ACTION_TOKEN_MAX + 1)))
    control_ids = _add_token_block(
        tokenizer, UNIFIED_SPECIAL_TOKENS, list(range(CONTROL_TOKEN_START, CONTROL_TOKEN_END))
    )
    if max(tokenizer.get_vocab().values()) >= IBQ_TOKEN_START:
        raise ValueError("The Hugging Face tokenizer must not register model-only IBQ ids")
    return UnifiedSpecialTokenIds(*control_ids)


def _as_integer_tensor(values: Any, *, name: str) -> torch.Tensor:
    """Convert integer-like values without silently truncating floats or bools."""
    tensor = values if isinstance(values, torch.Tensor) else torch.as_tensor(values)
    if tensor.dtype == torch.bool or tensor.dtype.is_floating_point or tensor.dtype.is_complex:
        raise TypeError(f"{name} must use an integer dtype, got {tensor.dtype}")
    return tensor.to(dtype=torch.long)


def ibq_code_ids_to_global_ids(ibq_code_ids: Any) -> torch.Tensor:
    """Map codec-local IBQ ids in ``[0, 16384)`` into the model vocabulary."""
    code_ids = _as_integer_tensor(ibq_code_ids, name="ibq_code_ids")
    if code_ids.numel() and bool(((code_ids < 0) | (code_ids >= IBQ_VOCAB_SIZE)).any()):
        raise ValueError(f"ibq_code_ids must be in [0, {IBQ_VOCAB_SIZE})")
    return code_ids + IBQ_TOKEN_OFFSET


def global_ids_to_ibq_code_ids(global_ids: Any) -> torch.Tensor:
    """Map model-global IBQ ids back to codec-local ids."""
    token_ids = _as_integer_tensor(global_ids, name="global_ids")
    if token_ids.numel() and bool(((token_ids < IBQ_TOKEN_START) | (token_ids >= IBQ_TOKEN_END)).any()):
        raise ValueError(f"global IBQ ids must be in [{IBQ_TOKEN_START}, {IBQ_TOKEN_END})")
    return token_ids - IBQ_TOKEN_OFFSET


def fast_ids_to_qwen_ids(fast_ids: torch.Tensor) -> torch.Tensor:
    """Shift FAST ids into the Qwen action-token window; raises on out-of-range ids."""
    fast_ids = torch.as_tensor(fast_ids, dtype=torch.long).flatten()
    if fast_ids.numel() == 0:
        raise ValueError("FAST produced an empty token sequence")
    if int(fast_ids.min()) < 0 or int(fast_ids.max()) >= NUM_ACTION_TOKENS:
        raise ValueError(f"FAST token ids must be in [0, {NUM_ACTION_TOKENS})")
    return fast_ids + ACTION_TOKEN_MIN


def resolve_local_snapshot(model_name_or_path: str) -> Path:
    """Resolve a local directory or an already-downloaded HF snapshot; never downloads."""
    local_path = Path(model_name_or_path).expanduser()
    if local_path.is_dir():
        return local_path.resolve()
    if local_path.is_absolute():
        raise FileNotFoundError(f"Local model directory does not exist: {local_path}")
    return Path(snapshot_download(repo_id=model_name_or_path, local_files_only=True))


def order_from_name(inference_order: str) -> int:
    if inference_order not in INFERENCE_ORDER_BY_NAME:
        raise ValueError("inference_order must be either 'future_first' or 'action_first'")
    return INFERENCE_ORDER_BY_NAME[inference_order]


def max_predicted_views(candidate_indices: Sequence[int], *, mode: str) -> int:
    """View slots one sample can occupy; sizes the padded per-view tensors."""
    if mode == FUTURE_VIEW_SAMPLING_ALL:
        return len(candidate_indices)
    if mode == FUTURE_VIEW_SAMPLING_HEAD_ONLY:
        return 1
    return min(2, len(candidate_indices))


def sample_future_views(candidate_indices: Sequence[int], *, mode: str) -> tuple[int, ...]:
    """Pick the views one sample predicts: the head camera plus at most one other.

    The head camera is static, so its conditioning/future difference is scene dynamics; wrist cameras
    move with the arm, where ego-motion would dominate the loss.
    """
    if mode not in FUTURE_VIEW_SAMPLING_MODES:
        raise ValueError(f"future_view_sampling must be one of {FUTURE_VIEW_SAMPLING_MODES}")
    if not candidate_indices:
        raise ValueError("future view sampling needs at least one candidate camera")
    if mode == FUTURE_VIEW_SAMPLING_ALL:
        return tuple(candidate_indices)
    head, *others = sorted(candidate_indices)  # obs[0] is always the head camera
    if mode == FUTURE_VIEW_SAMPLING_HEAD_ONLY or not others:
        return (head,)
    return (head, others[int(torch.randint(len(others), ()))])


def sample_order(future_first_probability: float) -> int:
    """Bernoulli draw of the training segment order; p==0/p==1 skip the RNG entirely."""
    if future_first_probability == 0.0:
        return ORDER_ACTION_FIRST
    if future_first_probability == 1.0:
        return ORDER_FUTURE_FIRST
    return ORDER_FUTURE_FIRST if float(torch.rand(()).item()) < future_first_probability else ORDER_ACTION_FIRST


def _pad_slots(values: torch.Tensor, *, max_num_slots: int, fill: int) -> torch.Tensor:
    """Right-pad a per-view-slot tensor so a variable view count still collates."""
    padding = values.new_full((max_num_slots - values.shape[0], *values.shape[1:]), fill)
    return torch.cat((values, padding), dim=0)


_NO_COORD = (NO_IBQ_COORD, NO_IBQ_COORD, NO_IBQ_COORD)


class _SequenceAccumulator:
    """Parallel input/label/loss-kind/IBQ-layout lists for one causal sequence."""

    def __init__(self, prefix_ids: Sequence[int] = ()) -> None:
        self.input_ids: list[int] = []
        self.labels: list[int] = []
        self.loss_kinds: list[int] = []
        self.ibq_kinds: list[int] = []
        self.ibq_coords: list[tuple[int, int, int]] = []
        for token_id in prefix_ids:
            self.append(token_id)

    def append(
        self, input_id: int, *, label: int = IGNORE_INDEX, loss_kind: int = LOSS_NONE,
        ibq_kind: int = IBQ_KIND_NONE, ibq_coord: tuple[int, int, int] = _NO_COORD,
    ) -> None:
        self.input_ids.append(int(input_id))
        self.labels.append(int(label))
        self.loss_kinds.append(loss_kind)
        self.ibq_kinds.append(ibq_kind)
        self.ibq_coords.append(ibq_coord)

    def append_teacher_forced_segment(self, body: list[int], *, start_token: int, end_token: int, loss_kind: int) -> None:
        inputs = [start_token, *body, end_token]
        labels = [*body, end_token, IGNORE_INDEX]
        for input_id, label in zip(inputs, labels, strict=True):
            self.append(input_id, label=label, loss_kind=loss_kind if label != IGNORE_INDEX else LOSS_NONE)

    def pad_to(self, length: int) -> int:
        valid_length = len(self.input_ids)
        if valid_length > length:
            raise ValueError(f"Sequence has {valid_length} tokens, exceeding fixed length {length}")
        pad_length = length - valid_length
        self.input_ids.extend([0] * pad_length)
        self.labels.extend([IGNORE_INDEX] * pad_length)
        self.loss_kinds.extend([LOSS_NONE] * pad_length)
        self.ibq_kinds.extend([IBQ_KIND_NONE] * pad_length)
        self.ibq_coords.extend([_NO_COORD] * pad_length)
        return valid_length


@dataclass(frozen=True)
class UnifiedSequenceBuilder:
    """Lays out one fixed-length training sequence (or an inference prefix) from model-global ids."""

    special_tokens: UnifiedSpecialTokenIds
    max_prompt_tokens: int = 1300
    max_subtask_tokens: int = 128
    max_action_tokens: int = 300
    max_future_grid_hw: tuple[int, int] = (16, 16)
    max_num_views: int = 3
    max_predicted_views: int = 2
    predict_future_images: bool = True

    @property
    def max_sequence_length(self) -> int:
        """Fixed training length. The per-segment budgets only size this pool: a subtask or FAST stream
        may exceed its own budget as long as the whole sequence fits."""
        view_body_tokens = self.max_future_grid_hw[0] * self.max_future_grid_hw[1] + 2
        # One conditioning and one future block per predicted view.
        image_tokens = 2 * self.max_predicted_views * view_body_tokens if self.predict_future_images else 0
        return self.max_prompt_tokens + (self.max_subtask_tokens + 2) + image_tokens + (self.max_action_tokens + 2)

    def _prepare_prefix(self, prefix_input_ids: torch.Tensor, requested_order: int) -> torch.Tensor:
        prefix_input_ids = _as_integer_tensor(prefix_input_ids, name="prefix_input_ids").flatten()
        if prefix_input_ids.numel() > self.max_prompt_tokens:
            raise ValueError(
                f"Prompt has {prefix_input_ids.numel()} tokens, exceeding max_prompt_tokens={self.max_prompt_tokens}"
            )
        if int((prefix_input_ids == self.special_tokens.learned_state).sum()) != 1:
            raise ValueError(f"Prompt must contain exactly one {LEARNED_STATE_TOKEN} token")
        modes = (self.special_tokens.action_image, self.special_tokens.image_action)
        mode_ids = prefix_input_ids[torch.isin(prefix_input_ids, prefix_input_ids.new_tensor(modes))]
        if mode_ids.tolist() != [modes[requested_order]]:
            raise ValueError("Prompt must contain exactly one predict-mode token matching requested_order")
        return prefix_input_ids

    def _normalize_views(self, future_grid_hw: Any, view_indices: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate the runtime view set; view count is never assumed constant."""
        grid_hw = _as_integer_tensor(future_grid_hw, name="future_grid_hw")
        if grid_hw.ndim != 2 or grid_hw.shape[1] != 2 or not 1 <= grid_hw.shape[0] <= self.max_predicted_views:
            raise ValueError(f"Expected future_grid_hw [V,2] with V <= {self.max_predicted_views}")
        if bool((grid_hw <= 0).any()) or bool((grid_hw > grid_hw.new_tensor(self.max_future_grid_hw)).any()):
            raise ValueError(f"future_grid_hw must be positive and at most {self.max_future_grid_hw}")
        views = _as_integer_tensor(view_indices, name="view_indices").flatten()
        if views.numel() != grid_hw.shape[0] or bool(((views < 0) | (views >= self.max_num_views)).any()):
            raise ValueError(f"Expected {grid_hw.shape[0]} view indices in [0, {self.max_num_views})")
        return grid_hw, views

    def build_inference_prefix(
        self, *, prefix_input_ids: torch.Tensor, requested_order: int, future_grid_hw: torch.Tensor, view_indices: Any
    ) -> dict[str, torch.Tensor]:
        prefix_input_ids = self._prepare_prefix(prefix_input_ids, requested_order)
        future_grid_hw, view_indices = self._normalize_views(future_grid_hw, view_indices)
        input_ids = torch.zeros(self.max_prompt_tokens, dtype=torch.long)
        input_ids[: prefix_input_ids.numel()] = prefix_input_ids
        attention_mask = torch.zeros(self.max_prompt_tokens, dtype=torch.bool)
        attention_mask[: prefix_input_ids.numel()] = True
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "ibq_kind": torch.zeros(self.max_prompt_tokens, dtype=torch.int8),
            "ibq_coords": torch.full((self.max_prompt_tokens, 3), NO_IBQ_COORD, dtype=torch.int32),
            **self._view_slot_fields(future_grid_hw, view_indices),
        }

    def build(
        self,
        *,
        prefix_input_ids: torch.Tensor,
        fast_ids: torch.Tensor,
        language_ids: torch.Tensor,
        requested_order: int,
        future_grid_hw: torch.Tensor,
        view_indices: Any,
    ) -> dict[str, torch.Tensor]:
        """Build one fixed-length sequence using model-global token ids.

        The cond/future IBQ bodies are left as ``IBQ_TOKEN_START`` placeholders with ``IGNORE_INDEX`` labels;
        the model encodes the frames online and fills both in (``materialize_training_ids``).
        """
        sequence = _SequenceAccumulator(self._prepare_prefix(prefix_input_ids, requested_order).tolist())
        future_grid_hw, view_indices = self._normalize_views(future_grid_hw, view_indices)
        language_ids = _as_integer_tensor(language_ids, name="language_ids").flatten()
        if language_ids.numel() and bool(((language_ids < 0) | (language_ids >= QWEN_TEXT_VOCAB_SIZE)).any()):
            raise ValueError("language_ids must remain inside the Qwen text vocabulary")
        if language_ids.numel() > 0:
            sequence.append_teacher_forced_segment(
                language_ids.tolist(), start_token=self.special_tokens.subtask_start,
                end_token=self.special_tokens.subtask_end, loss_kind=LOSS_TEXT,
            )

        # Tail-anchored chunks and future frames stay supervised: delta sampling clamps the out-of-episode
        # targets to the last frame, so the labels teach "settle at the final pose".
        qwen_action_ids = fast_ids_to_qwen_ids(fast_ids)
        if not self.predict_future_images or requested_order == ORDER_ACTION_FIRST:
            self._append_action_segment(sequence, qwen_action_ids)
        if self.predict_future_images:
            views, grids = view_indices.tolist(), future_grid_hw.tolist()
            # The conditioning blocks re-encode the current views with IBQ, so keeping the background is
            # token copying; every conditioning block precedes every future block.
            self._append_ibq_segments(sequence, views, grids, kind=IBQ_KIND_COND)
            self._append_ibq_segments(sequence, views, grids, kind=IBQ_KIND_FUTURE)
            if requested_order == ORDER_FUTURE_FIRST:
                self._append_action_segment(sequence, qwen_action_ids)

        valid_length = sequence.pad_to(self.max_sequence_length)
        attention_mask = torch.zeros(self.max_sequence_length, dtype=torch.bool)
        attention_mask[:valid_length] = True
        return {
            "input_ids": torch.tensor(sequence.input_ids, dtype=torch.long),
            "attention_mask": attention_mask,
            "labels": torch.tensor(sequence.labels, dtype=torch.long),
            "loss_kind": torch.tensor(sequence.loss_kinds, dtype=torch.int8),
            "ibq_kind": torch.tensor(sequence.ibq_kinds, dtype=torch.int8),
            "ibq_coords": torch.tensor(sequence.ibq_coords, dtype=torch.int32),
            **self._view_slot_fields(future_grid_hw, view_indices),
        }

    def _append_ibq_segments(
        self, sequence: _SequenceAccumulator, views: list[int], grids: list[list[int]], *, kind: int
    ) -> None:
        """``<start> body <end>`` per view. Conditioning bodies are context only; a future body predicts
        each next token from ``<future_start>`` on, so its last body token carries no label."""
        future = kind == IBQ_KIND_FUTURE
        start, end = (
            (self.special_tokens.future_start, self.special_tokens.future_end) if future
            else (self.special_tokens.cond_start, self.special_tokens.cond_end)
        )
        for camera_index, (grid_h, grid_w) in zip(views, grids, strict=True):
            sequence.append(start, loss_kind=LOSS_FUTURE if future else LOSS_NONE)
            for offset in range(grid_h * grid_w):
                supervised = future and offset + 1 < grid_h * grid_w
                coord = (camera_index, offset // grid_w, offset % grid_w)
                sequence.append(
                    IBQ_TOKEN_START, loss_kind=LOSS_FUTURE if supervised else LOSS_NONE, ibq_kind=kind, ibq_coord=coord
                )
            sequence.append(end)

    def _append_action_segment(self, sequence: _SequenceAccumulator, qwen_action_ids: torch.Tensor) -> None:
        sequence.append_teacher_forced_segment(
            qwen_action_ids.tolist(), start_token=self.special_tokens.action_start,
            end_token=self.special_tokens.action_end, loss_kind=LOSS_FAST,
        )

    def _view_slot_fields(self, future_grid_hw: torch.Tensor, view_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """Pad the per-view slots so a variable view count still collates."""
        return {
            "future_grid_hw": _pad_slots(future_grid_hw, max_num_slots=self.max_predicted_views, fill=0),
            "future_view_indices": _pad_slots(view_indices, max_num_slots=self.max_predicted_views, fill=NO_IBQ_COORD),
        }
