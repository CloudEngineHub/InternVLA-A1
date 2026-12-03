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

"""Episode-aware history sampling for SageVLA-A2.

History is ``context_slot_count`` head-camera frames one ``context_slot_stride`` apart, running backward
from the target frame and coming up short near the episode start.  All frames of a clip are known up
front, so one ``_query_videos`` call decodes the whole clip.
"""

from __future__ import annotations

import bisect
import itertools
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from lerobot.dataset_schemas import get_schema
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.transformed_dataset import MultiLeRobotDataset, TransformedLeRobotDataset
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import PINNED_FIRST_FRAME_COPIES, ContextSlot
from lerobot.policies.sagevla_a2.transform_sagevla_a2 import CONTEXT_SLOTS_KEY, _bernoulli
from lerobot.transforms.core import ResizeImagesToLongSideFn
from lerobot.transforms.utils import resize_to_long_side
from lerobot.utils.constants import OBS_IMAGES


def hist_slot_indices(
    target_index: int, episode_start: int, *, count: int, stride: int, pin_first_frame: bool = False
) -> list[int]:
    """The ``count`` strided frames before ``target_index``, oldest first.

    Positions before the episode start are dropped, so a target near the beginning gets a shorter (possibly
    empty) history; the target frame itself is the current observation.  ``pin_first_frame`` prepends
    ``episode_start`` PINNED_FIRST_FRAME_COPIES times unless the target is the first frame itself or the
    strided frames already start there: stride 15 gives ``[0]`` at target 15 but ``[0, 0, 1]`` at target 16.
    """
    indices = [
        target_index - step * stride for step in range(count, 0, -1) if target_index - step * stride >= episode_start
    ]
    if pin_first_frame and target_index > episode_start and indices[:1] != [episode_start]:
        indices = [episode_start] * PINNED_FIRST_FRAME_COPIES + indices
    return indices


class SageVLAA2ContextDataset(MultiLeRobotDataset):
    """Attach the head-camera history clip to each sample before the transforms run."""

    def __init__(
        self,
        datasets: Sequence[TransformedLeRobotDataset],
        *,
        policy: Any,
        target_frame_flag_key: str | None = None,
        dataset_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__(datasets, dataset_weights=dataset_weights)
        self.policy = policy
        self._episode_bounds = [self._read_episode_bounds(dataset) for dataset in self.datasets]
        self._head_video_keys = [self._resolve_head_video_key(dataset) for dataset in self.datasets]
        self._resize_modes = [self._resolve_resize(dataset) for dataset in self.datasets]
        # Index space = the target frames only; _locate_dataset maps a position back to the raw frame, so
        # episodes and history clips stay complete.
        self._target_indices = [self._read_target_indices(dataset, target_frame_flag_key) for dataset in self.datasets]
        self._lengths = [
            dataset.num_frames if targets is None else len(targets)
            for dataset, targets in zip(self.datasets, self._target_indices, strict=True)
        ]
        self._cum_lengths = list(itertools.accumulate(self._lengths))

    @staticmethod
    def _read_episode_bounds(dataset: TransformedLeRobotDataset) -> tuple[list[int], list[int], list[int]]:
        """``(episode_index, start, stop)`` columns of the non-empty episodes."""
        starts = [int(value) for value in dataset.meta.episodes["dataset_from_index"]]
        stops = [int(value) for value in dataset.meta.episodes["dataset_to_index"]]
        episodes = [(index, start, stop) for index, (start, stop) in enumerate(zip(starts, stops, strict=True)) if stop > start]
        return tuple(list(column) for column in zip(*episodes, strict=True))

    def _resolve_head_video_key(self, dataset: TransformedLeRobotDataset) -> str:
        """The raw video key whose canonical name is ``image{context_view_index}``."""
        canonical = f"{OBS_IMAGES}.image{self.policy.context_view_index}"
        image_mapping = get_schema(dataset.meta.robot_type).image_mapping
        key = next((raw for raw, mapped in image_mapping.items() if mapped == canonical), None)
        if key not in dataset.meta.video_keys:
            raise ValueError(f"Repo {dataset.repo_id!r} has no video camera mapped to {canonical}")
        return key

    @staticmethod
    def _resolve_resize(dataset: TransformedLeRobotDataset) -> str:
        """The interpolation mode of the dataset's resize, reused so clips match the current frames."""
        for transform in dataset._transform.transforms:
            if isinstance(transform, ResizeImagesToLongSideFn):
                return transform.mode
        raise ValueError(f"Repo {dataset.repo_id!r} has no image resize transform")

    @staticmethod
    def _read_target_indices(dataset: TransformedLeRobotDataset, key: str | None) -> list[int] | None:
        """Local frames whose ``key`` column is nonzero; None keeps every frame."""
        if key is None or key not in dataset.hf_dataset.column_names:
            return None
        # One Arrow read: np.asarray over a datasets Column formats row by row (hours for DROID's 27M frames).
        flags = dataset.hf_dataset.with_format("arrow", columns=[key])[: dataset.num_frames][key]
        targets = np.flatnonzero(flags.to_numpy().reshape(-1)).tolist()
        logging.info(f"[sagevla_a2] {dataset.repo_id}: {len(targets)}/{dataset.num_frames} {key!r} frames")
        return targets

    def _locate_dataset(self, idx: int) -> tuple[int, int]:
        """``(dataset_index, raw local frame)`` for a position in the target index space."""
        dataset_index, position = super()._locate_dataset(idx)
        targets = self._target_indices[dataset_index]
        return dataset_index, position if targets is None else targets[position]

    def hist_slots_for_frame(self, dataset_index: int, frame_index: int) -> list[ContextSlot]:
        """Deterministic history clip ending just before ``frame_index``; the open-loop evaluator renders
        exactly the history training samples at that decision point."""
        dataset = self.datasets[dataset_index]
        episodes, starts, stops = self._episode_bounds[dataset_index]
        position = bisect.bisect_right(starts, frame_index) - 1
        episode_index, start = episodes[position], starts[position]
        if not start <= frame_index < stops[position]:
            raise IndexError(f"Frame {frame_index} is outside an episode")
        indices = hist_slot_indices(
            frame_index, start, count=self.policy.context_slot_count, stride=self.policy.context_slot_stride,
            pin_first_frame=self.policy.pin_first_frame,
        )
        if not indices:
            return []
        # Timestamps use the dataset's real fps, which addresses the right mp4 frame; the policy's fixed
        # context_fps only affects the rendered "<x.x seconds>" text.
        video_key = self._head_video_keys[dataset_index]
        timestamps = [(index - start) / dataset.fps for index in indices]
        clip = torch.as_tensor(dataset._query_videos({video_key: timestamps}, episode_index)[video_key])
        clip = clip.unsqueeze(0) if clip.ndim == 3 else clip
        long_side = self.policy.context_resize_long_side or self.policy.image_resize_long_side
        clip = resize_to_long_side(clip, long_side, self._resize_modes[dataset_index])
        return [ContextSlot(image=frame, frame_index=index - start) for frame, index in zip(clip, indices, strict=True)]

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset_index, local_index = self._locate_dataset(index)
        use_hist = _bernoulli(self.policy.hist_probability)
        history = self.hist_slots_for_frame(dataset_index, local_index) if use_hist else []
        sample = LeRobotDataset.__getitem__(self.datasets[dataset_index], local_index)
        sample[CONTEXT_SLOTS_KEY] = history
        sample = self.datasets[dataset_index]._transform(sample)
        sample["dataset_index"] = torch.tensor(dataset_index, dtype=torch.long)
        sample["repo_id"] = self.datasets[dataset_index].repo_id
        return sample
