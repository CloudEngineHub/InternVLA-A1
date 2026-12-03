from __future__ import annotations

from typing import Any, Optional, runtime_checkable
from dataclasses import dataclass, field, replace

import abc
import bisect
import draccus
import json
import logging
import random
from pathlib import Path
import torch
import torchvision
import torch.nn.functional as F
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
from lerobot.transforms.utils import resize_center_crop, resize_to_long_side, resize_with_pad
from lerobot.utils.constants import OBS_IMAGE, OBS_IMAGES, OBS_STATE, ACTION
from lerobot.utils.rotation import (
    euler_xyz_to_matrix, matrix_to_rot6d, quat_wxyz_to_matrix, quat_xyzw_to_matrix, relative_pose_rot6d,
    rot6d_to_matrix,
)

from lerobot.dataset_schemas import get_schema


DataDict = dict[str, Any]


class DataTransformFn(draccus.ChoiceRegistry, abc.ABC):
    @abc.abstractmethod
    def __call__(self, data: DataDict) -> DataDict: ...

    def hydrate(self, dataset) -> DataTransformFn:
        """Override to inject dataset-specific parameters. Default: no-op."""
        return self


@dataclass(frozen=True)
class TransformGroup:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: list[DataTransformFn] = field(default_factory=list)

    # Transforms that are applied to the model output data.
    outputs: list[DataTransformFn] = field(default_factory=list)

    def push(self, 
             *, 
             inputs: list[DataTransformFn] = None, 
             outputs: list[DataTransformFn] = None) -> TransformGroup:
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        if inputs is None: inputs = []
        if outputs is None: outputs = []
        return TransformGroup(
            inputs=[*self.inputs, *inputs],
            outputs=[*outputs, *self.outputs],
        )


@DataTransformFn.register_subclass("composite")
@dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: list[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: list[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@DataTransformFn.register_subclass("identity")
@dataclass(frozen=True)
class IdentityTransformFn(DataTransformFn):
    def __call__(self, data: DataDict) -> DataDict: 
        return data
    

def _key_spans(data: DataDict, keys: list[str]) -> list[tuple[str, int, int, bool]]:
    """(key, offset, width, is_scalar) of each key in the keys' concatenation, the layout the schema's
    slice options index. A per-frame scalar (a dim fewer than the others, e.g. DROID's gripper) is 1 wide."""
    ndim = max(data[key].ndim for key in keys)
    spans, offset = [], 0
    for key in keys:
        scalar = data[key].ndim < ndim
        width = 1 if scalar else data[key].shape[-1]
        spans.append((key, offset, width, scalar))
        offset += width
    return spans


def _local_slices(slices: Optional[list[list[int]]], offset: int, width: int) -> list[tuple[int, int]]:
    """The slices lying inside one key's span, relative to it."""
    inside = [(start, end) for start, end in slices or () if offset <= start and end <= offset + width]
    return [(start - offset, end - offset) for start, end in inside]


@DataTransformFn.register_subclass("pad_keys")
@dataclass(frozen=True)
class PadKeysTransformFn(DataTransformFn):
    """Replace the listed keys' values with zeros, e.g. to mask out an idle arm.

    Meant to sit after ``normalize`` and before ``compose_fields`` so the
    per-key state/action tensors still exist and a masked arm contributes
    exactly-zero normalized values to the composed vector (which an action
    tokenizer then compresses away).  A missing key raises so a typo in the
    config fails on the first sample instead of silently masking nothing.

    The schema's ``state_pad_slices`` add per-dataset masking on top: those dims of the
    (pre-reorder) state are zeroed too, walking the schema's state keys in compose order.
    """

    keys: tuple[str, ...] = ()
    state_keys: tuple[str, ...] = ()
    state_slices: tuple[tuple[int, int], ...] = ()

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> PadKeysTransformFn:
        schema = get_schema(dataset.meta.robot_type)
        return replace(
            self, state_keys=tuple(schema.get_state_keys()),
            state_slices=tuple(tuple(s) for s in schema.state_pad_slices or ()),
        )

    def __call__(self, data: DataDict) -> DataDict:
        for key in self.keys:
            if key not in data:
                raise KeyError(f"[PadKeysTransformFn] key '{key}' not in sample; available: {sorted(data)}")
            data[key] = torch.zeros_like(data[key])
        for key, offset, width, _ in _key_spans(data, self.state_keys) if self.state_slices else ():
            spans = [(max(start - offset, 0), min(end - offset, width)) for start, end in self.state_slices]
            spans = [(lo, hi) for lo, hi in spans if lo < hi]
            if spans:
                data[key] = data[key].clone()
                for lo, hi in spans:
                    data[key][..., lo:hi] = 0
        return data

@DataTransformFn.register_subclass("pad_state_and_action")
@dataclass
class PadStateAndActionTransformFn(DataTransformFn):
    max_state_dim: int = 32
    max_action_dim: int = 32

    def __call__(self, data: DataDict) -> DataDict: 
        data[OBS_STATE] = self._pad_vector(data[OBS_STATE], self.max_state_dim)
        data[ACTION] = self._pad_vector(data[ACTION], self.max_action_dim)
        return data

    def _pad_vector(self, vector: torch.Tensor, new_dim: int):
        if vector.shape[-1] >= new_dim:
            return vector
        return F.pad(vector, (0, new_dim - vector.shape[-1]))


@DataTransformFn.register_subclass("totensor")
@dataclass
class ToTensorTransformFn(DataTransformFn):
    def __post_init__(self):
        self.img2tensor_fn = torchvision.transforms.ToTensor()
    
    def __call__(self, data: DataDict) -> DataDict: 
        for key in data.keys():
            if key.startswith(OBS_IMAGES) or key == OBS_IMAGE or "image" in key:
                data[key] = self.img2tensor_fn(data[key])
            elif isinstance(data[key], list):
                data[key] = torch.tensor(data[key])
            elif isinstance(data[key], np.ndarray):
                data[key] = torch.from_numpy(data[key])
        return data


@DataTransformFn.register_subclass("resize_with_pad")
@dataclass
class ResizeImagesWithPadFn(DataTransformFn):
    height: int
    width: int
    mode: str = "bilinear"
    mapping: dict[str, str] = field(default_factory=dict)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> ResizeImagesWithPadFn:
        robot_type = dataset.meta.robot_type
        schema = get_schema(robot_type)
        mapping = schema.image_mapping
        return replace(self, mapping=mapping)

    def __call__(self, data: DataDict) -> DataDict:
        for img_key in self.mapping.keys():
            data[img_key] = resize_with_pad(data[img_key], self.height, self.width, self.mode)
        return data


@DataTransformFn.register_subclass("resize_to_long_side")
@dataclass
class ResizeImagesToLongSideFn(DataTransformFn):
    """Preserve aspect ratio while resizing the longest side, without padding."""

    long_side: int
    mode: str = "bilinear"
    mapping: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.long_side <= 0:
            raise ValueError(f"long_side must be positive, got {self.long_side}")

    def hydrate(
        self, dataset: LeRobotDataset | StreamingLeRobotDataset
    ) -> ResizeImagesToLongSideFn:
        robot_type = dataset.meta.robot_type
        schema = get_schema(robot_type)
        return replace(self, mapping=schema.image_mapping)

    def __call__(self, data: DataDict) -> DataDict:
        for img_key in self.mapping.keys():
            data[img_key] = resize_to_long_side(data[img_key], self.long_side, self.mode)
        return data


@DataTransformFn.register_subclass("resize_center_crop")
@dataclass
class ResizeShortestCenterCropFn(DataTransformFn):
    height: int
    width: int
    mode: str = "bilinear"

    mapping: dict[str, str] = field(default_factory=dict)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> ResizeImagesWithPadFn:
        robot_type = dataset.meta.robot_type
        schema = get_schema(robot_type)
        mapping = schema.image_mapping
        return replace(self, mapping=mapping)

    def __call__(self, data: DataDict) -> DataDict:
        for k, v in data.items():
            if k.startswith(OBS_IMAGES) or k == OBS_IMAGE or "image" in k:
                data[k] = resize_center_crop(v, self.height, self.width, self.mode)
        return data


@DataTransformFn.register_subclass("compose_fields")
@dataclass
class ComposeFieldsTransform(DataTransformFn):
    """
    Merge multiple keys' values into a single new key.

    Example:
        mapping = {
            "observation.state": [
                "observation.states.joint.position",
                "observation.states.effector.position",
            ]
            "action": [
                "actions.joint.position", 
                "actions.effector.position", 
            ]
        }
    """
    mapping: dict[str, list[str]] = field(default_factory=dict)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> ComposeFieldsTransform:
        robot_type = dataset.meta.robot_type
        schema = get_schema(robot_type)
        mapping = schema.feature_mapping
        return replace(self, mapping=mapping)

    def __call__(self, data: DataDict) -> DataDict:
        for new_key, src_keys in self.mapping.items():
            if len(src_keys) == 1 and src_keys[0] == new_key:
                continue
            # Concatenate along the last dimension
            merge_list = self._align_for_cat([data[k] for k in src_keys])
            merged = torch.cat(merge_list, dim=-1)
            data[new_key] = merged
            for k in src_keys: data.pop(k, None)
        return data
    
    def _align_for_cat(self, tensors: list[torch.Tensor], dim=-1) -> list[torch.Tensor]:
        max_ndim = max((t.ndim for t in tensors))
        out = []
        for t in tensors:
            t = t if t.ndim == max_ndim else t.unsqueeze(dim)
            out.append(t)
        return out


@DataTransformFn.register_subclass("remap_image_key")
@dataclass
class RemapImageKeyTransformFn(DataTransformFn):
    """
    Remap image keys to new key names.
    Example:
        mapping = {
            "images.rgb.head": f"{OBS_IMAGES}.image0", 
            "images.rgb.hand_left": f"{OBS_IMAGES}.image1", 
            "images.rgb.hand_right": f"{OBS_IMAGES}.image2", 
        }
    """
    mapping: dict[str, str] = field(default_factory=dict)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> RemapImageKeyTransformFn:
        robot_type = dataset.meta.robot_type
        schema = get_schema(robot_type)
        mapping = schema.image_mapping
        return replace(self, mapping=mapping)

    def __call__(self, data: DataDict) -> DataDict: 
        for old_key, new_key in self.mapping.items():
            data[new_key] = data.pop(old_key)
            data[f"{new_key}_mask"] = torch.tensor(True)
        # create missing keys if necessary (a schema may skip a slot, e.g. head->image0, right wrist->image2)
        for index in (2, 1):
            if f"{OBS_IMAGES}.image{index}" not in data:
                data[f"{OBS_IMAGES}.image{index}"] = torch.ones_like(data[f"{OBS_IMAGES}.image0"])
                data[f"{OBS_IMAGES}.image{index}_mask"] = torch.tensor(False)
        return data


@DataTransformFn.register_subclass("normalize")
@dataclass
class NormalizeTransformFn(DataTransformFn):
    """
    Normalize specified keys in a DataDict using precomputed statistics.

    Args:
        selected_keys: list of keys to normalize (e.g. ["observation.state", "actions"]).
            If None, will normalize all keys that exist in norm_stats.
        mode: normalization mode ("mean_std" or "min_max").
        norm_stats: dictionary containing normalization parameters.

    Example:
        norm_stats = {
            "observation.state": {"mean": ..., "std": ..., "min": ..., "max": ...},
            "action": {"mean": ..., "std": ..., "min": ..., "max": ...},
        }
    """

    selected_keys: Optional[list[str]] = None
    mode: str = "mean_std"  # "mean_std" or "min_max"
    norm_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> NormalizeTransformFn:
        schema = get_schema(dataset.meta.robot_type)
        selected_keys = schema.get_state_keys() + schema.get_action_keys()
        return replace(self, norm_stats=dataset.meta.stats, selected_keys=selected_keys)

    def __call__(self, data: DataDict) -> DataDict:
        eps = 1e-6

        keys = self.selected_keys if self.selected_keys is not None else list(self.norm_stats.keys())

        for key in keys:
            if key not in data:
                logging.warning(
                    f"[NormalizeTransformFn] Key '{key}' not found in data — skipping normalization."
                )
                continue
            if key not in self.norm_stats:
                logging.warning(
                    f"[NormalizeTransformFn] No normalization stats found for key '{key}' — skipping."
                )
                continue

            x = data[key]
            stats = self.norm_stats[key]

            if self.mode == "mean_std":
                mean = torch.from_numpy(stats["mean"]).to(x)
                std = torch.from_numpy(stats["std"]).to(x)
                x = ((x - mean) / (std + eps))
            elif self.mode == "min_max":
                min_v = torch.from_numpy(stats["min"]).to(x)
                max_v = torch.from_numpy(stats["max"]).to(x)
                # align with openpi and lerobot official implementation
                x = 2 * (x - min_v) / (max_v - min_v + eps) - 1
            elif self.mode == "q01_q99":
                min_v = torch.from_numpy(stats["q01"]).to(x)
                max_v = torch.from_numpy(stats["q99"]).to(x)
                # align with openpi and lerobot official implementation
                x = 2 * (x - min_v) / (max_v - min_v + eps) - 1
            else:
                raise ValueError(f"Unknown normalization mode: {self.mode}")

            data[key] = x
        return data
    

@DataTransformFn.register_subclass("unnormalize")
@dataclass
class UnNormalizeTransformFn(DataTransformFn):
    """
    Unnormalize specified keys in a DataDict using precomputed statistics.

    Args:
        selected_keys: list of keys to unnormalize (e.g. ["observation.state", "actions"]).
            If None, will unnormalize all keys that exist in norm_stats.
        mode: unnormalization mode ("mean_std" or "min_max").
        norm_stats: dictionary containing unnormalization parameters.

    Example:
        norm_stats = {
            "observation.state": {"mean": ..., "std": ..., "min": ..., "max": ...},
            "action": {"mean": ..., "std": ..., "min": ..., "max": ...},
        }
    """

    selected_keys: Optional[list[str]] = None
    mode: str = "mean_std"  # "mean_std" or "min_max"
    norm_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> UnNormalizeTransformFn:
        schema = get_schema(dataset.meta.robot_type)
        selected_keys = schema.get_state_keys() + schema.get_action_keys()
        return replace(self, norm_stats=dataset.meta.stats, selected_keys=selected_keys)

    def __call__(self, data: DataDict) -> DataDict:
        eps = 1e-6

        keys = self.selected_keys if self.selected_keys else list(self.norm_stats.keys())

        for key in keys:
            if key not in data:
                logging.warning(
                    f"[UnNormalizeTransformFn] Key '{key}' not found in data — skipping unnormalization."
                )
                continue
            if key not in self.norm_stats:
                logging.warning(
                    f"[UnNormalizeTransformFn] No stats found for key '{key}' — skipping unnormalization."
                )
                continue

            x = data[key]
            stats = self.norm_stats[key]

            if self.mode == "mean_std":
                mean = torch.from_numpy(stats["mean"]).to(x)
                std = torch.from_numpy(stats["std"]).to(x)
                x = x * (std + eps) + mean
            elif self.mode == "min_max":
                min_v = torch.from_numpy(stats["min"]).to(x)
                max_v = torch.from_numpy(stats["max"]).to(x)
                # align with openpi and lerobot official implementation
                x = (x + 1) / 2 * (max_v - min_v + eps) + min_v
            elif self.mode == "q01_q99":
                min_v = torch.from_numpy(stats["q01"]).to(x)
                max_v = torch.from_numpy(stats["q99"]).to(x)
                # align with openpi and lerobot official implementation
                x = (x + 1) / 2 * (max_v - min_v + eps) + min_v
            else:
                raise ValueError(f"Unknown unnormalization mode: {self.mode}")

            data[key] = x

        return data


@DataTransformFn.register_subclass("quat_to_rot6d")
@dataclass
class QuatToRot6dTransformFn(DataTransformFn):
    """
    Replace xyzw / wxyz quaternion and xyz euler slices of the state/action by rot6d (pytorch3d rows).

    Driven by the schema's ``quat_to_rot6d`` / ``quat_wxyz_to_rot6d`` / ``euler_to_rot6d`` (slices of the raw state, or action,
    keys concatenated); a no-op for schemas without them. Must run before ``delta_action``, which then
    sees rot6d poses. Examples: hy_umi [[3, 7], [11, 15]] turns [16] into [20]; DROID's euler [[3, 6]]
    turns its [6] cartesian key into [9] and leaves the gripper key alone.
    """

    slices: Optional[list[list[int]]] = None
    euler_slices: Optional[list[list[int]]] = None
    wxyz_slices: Optional[list[list[int]]] = None
    keys: list[str] = field(default_factory=list)
    state_keys: list[str] = field(default_factory=list)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> QuatToRot6dTransformFn:
        schema = get_schema(dataset.meta.robot_type)
        return replace(
            self, slices=schema.quat_to_rot6d, euler_slices=schema.euler_to_rot6d,
            wxyz_slices=schema.quat_wxyz_to_rot6d,
            keys=schema.get_state_keys() + schema.get_action_keys(), state_keys=schema.get_state_keys(),
        )

    def __call__(self, data: DataDict) -> DataDict:
        if not self.slices and not self.euler_slices and not self.wxyz_slices:
            return data
        for keys in (self.state_keys, [key for key in self.keys if key not in self.state_keys]):
            for key, offset, width, _ in _key_spans(data, keys):
                quats = _local_slices(self.slices, offset, width)
                eulers = _local_slices(self.euler_slices, offset, width)
                wxyz = _local_slices(self.wxyz_slices, offset, width)
                conversions = sorted(
                    [(*span, quat_xyzw_to_matrix) for span in quats]
                    + [(*span, euler_xyz_to_matrix) for span in eulers]
                    + [(*span, quat_wxyz_to_matrix) for span in wxyz]
                )
                if not conversions:
                    continue
                x, parts, cursor = data[key], [], 0
                for start, end, to_matrix in conversions:
                    parts += [x[..., cursor:start], matrix_to_rot6d(to_matrix(x[..., start:end]))]
                    cursor = end
                data[key] = torch.cat([*parts, x[..., cursor:]], dim=-1)
        return data


@DataTransformFn.register_subclass("canonicalize_eef")
@dataclass
class CanonicalizeEEFTransformFn(DataTransformFn):
    """
    Bring a dataset's end-effector conventions to the canonical ones before the delta.

    Driven by the schema (a no-op for schemas without these fields), on the state and the action keys
    (slices index each group's keys concatenated; ``canonical_reorder`` needs a single key):
    ``canonical_reorder`` first moves slices to the canonical layout (e.g. left arm first), before the
    FAST tokenizer sees them, unlike ``action_reorder``; ``tool_frame_rotation`` C then right-multiplies
    each ``relative_pose_slices`` rotation (R <- R @ C, the same physical pose expressed in the canonical
    x-forward / y-left / z-up end-effector frame), and ``negate_slices`` are multiplied by -1.
    Must run after ``quat_to_rot6d`` and before ``delta_action``.
    """

    reorder: Optional[list[list[int]]] = None
    rotation: Optional[list[list[float]]] = None
    pose_slices: Optional[list[list[int]]] = None
    negate_slices: Optional[list[list[int]]] = None
    keys: list[str] = field(default_factory=list)
    state_keys: list[str] = field(default_factory=list)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> CanonicalizeEEFTransformFn:
        schema = get_schema(dataset.meta.robot_type)
        return replace(
            self, reorder=schema.canonical_reorder, rotation=schema.tool_frame_rotation,
            pose_slices=schema.relative_pose_slices, negate_slices=schema.negate_slices,
            keys=schema.get_state_keys() + schema.get_action_keys(), state_keys=schema.get_state_keys(),
        )

    def __call__(self, data: DataDict) -> DataDict:
        if not self.reorder and not self.rotation and not self.negate_slices:
            return data
        for keys in (self.state_keys, [key for key in self.keys if key not in self.state_keys]):
            if self.reorder and len(keys) != 1:
                raise ValueError(f"canonical_reorder needs a single state/action key, got {keys}")
            for key, offset, width, scalar in _key_spans(data, keys):
                poses = _local_slices(self.pose_slices, offset, width) if self.rotation else []
                negates = _local_slices(self.negate_slices, offset, width)
                if not (self.reorder or poses or negates):
                    continue
                x = data[key].clone()
                x = x.unsqueeze(-1) if scalar else x
                if self.reorder:
                    src, x = x, torch.zeros_like(x)
                    for src_start, src_end, dst_start, dst_end in self.reorder:
                        x[..., dst_start:dst_end] = src[..., src_start:src_end]
                for start, end in poses:
                    rotation = torch.tensor(self.rotation, dtype=x.dtype, device=x.device)
                    x[..., start + 3:end] = matrix_to_rot6d(rot6d_to_matrix(x[..., start + 3:end]) @ rotation)
                for start, end in negates:
                    x[..., start:end] = -x[..., start:end]
                data[key] = x.squeeze(-1) if scalar else x
        return data


@DataTransformFn.register_subclass("delta_action")
@dataclass
class DeltaActionTransformFn(DataTransformFn):
    """
    action -= state on the schema's action_mask dims.

    The schema's ``relative_pose_slices`` (pose9 = [x, y, z, rot6d]) are excluded from the mask and
    replaced by the pose of action[t+k] in the end-effector frame of state[t] (see
    ``lerobot.utils.rotation.relative_pose_rot6d``), since rot6d cannot be subtracted elementwise.
    """

    mask: Optional[list[bool]] = None
    mapping: dict[str, list[str]] = field(default_factory=dict)
    robot_type: Optional[str] = None
    relative_pose_slices: Optional[list[list[int]]] = None

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> DeltaActionTransformFn:
        schema = get_schema(dataset.meta.robot_type)
        mapping = schema.feature_mapping
        mask = schema.action_mask
        if schema.relative_pose_slices:
            mask = mask.clone()
            for start, end in schema.relative_pose_slices:
                mask[start:end] = False
        return replace(
            self, mapping=mapping, mask=mask, robot_type=dataset.meta.robot_type,
            relative_pose_slices=schema.relative_pose_slices,
        )

    def __call__(self, data: DataDict) -> DataDict:
        # only extrat OBS_STATE and ACTION
        state_keys = self.mapping[OBS_STATE]
        state_list, _ = self._align_for_cat([data[k] for k in state_keys])
        state = torch.cat(state_list, dim=-1)
        action_keys = self.mapping[ACTION]
        action_list, size = self._align_for_cat([data[k] for k in action_keys])
        action = torch.cat(action_list, dim=-1)
        mask = self.mask if self.mask is not None else torch.tensor([True] * state.shape[-1])
        action -= torch.where(mask, state, 0)[None]
        for start, end in self.relative_pose_slices or ():
            action[..., start:end] = relative_pose_rot6d(state[None, ..., start:end], action[..., start:end])
        sid, eid = 0, 0
        for i, key in enumerate(action_keys):
            eid += size[i]
            data[key] = action[..., sid:eid]
            sid = eid
        return data

    def _align_for_cat(self, tensors: list[torch.Tensor], dim=-1) -> list[torch.Tensor]:
        max_ndim = max((t.ndim for t in tensors))
        out, size = [], []
        for t in tensors:
            t = t if t.ndim == max_ndim else t.unsqueeze(dim)
            out.append(t)
            size.append(t.shape[-1])
        return out, size


@DataTransformFn.register_subclass("reorder_state_action")
@dataclass
class ReorderStateActionTransform(DataTransformFn):
    """
    Reorder action and state dimensions according to schema configuration.
    
    Uses flexible src->dst mapping format: [[src_start, src_end, dst_start, dst_end], ...]
    Creates a zero tensor and copies source slices to destination positions.
    Allows gaps (zero-filled regions) in the output.
    
    Example:
        action_reorder:
          - [0, 6, 0, 6]      # src[0:6] -> dst[0:6]
          - [6, 7, 7, 8]      # src[6:7] -> dst[7:8] (gap at index 6)
          - [7, 13, 8, 14]    # src[7:13] -> dst[8:14]
          - [13, 14, 15, 16]  # src[13:14] -> dst[15:16] (gap at indices 14,15)
        
        This creates a 16-dim output where indices 6, 14, 15 are zeros.
    """
    
    action_reorder: Optional[list[list[int]]] = None
    state_reorder: Optional[list[list[int]]] = None

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> ReorderStateActionTransform:
        schema = get_schema(dataset.meta.robot_type)
        return replace(
            self,
            action_reorder=schema.action_reorder,
            state_reorder=schema.state_reorder,
        )

    def _reorder(self, tensor: torch.Tensor, reorder_spec: list[list[int]]) -> torch.Tensor:
        """
        Reorder tensor dimensions according to spec.
        
        Args:
            tensor: Input tensor with shape [..., D]
            reorder_spec: List of [src_start, src_end, dst_start, dst_end]
        
        Returns:
            Reordered tensor with potentially different last dimension size.
            Unfilled positions are zeros.
        """
        # Determine target size from max dst_end
        # target_size = max(dst_end for _, _, _, dst_end in reorder_spec)
        
        # Create zero tensor of target size
        output_shape = list(tensor.shape)
        # output_shape[-1] = target_size
        output = torch.zeros(output_shape, dtype=tensor.dtype, device=tensor.device)
        
        # Copy source slices to destination positions
        for src_start, src_end, dst_start, dst_end in reorder_spec:
            src_len = src_end - src_start
            dst_len = dst_end - dst_start
            if src_len != dst_len:
                raise ValueError(
                    f"Source and destination slice lengths must match: "
                    f"src[{src_start}:{src_end}] (len={src_len}) vs dst[{dst_start}:{dst_end}] (len={dst_len})"
                )
            output[..., dst_start:dst_end] = tensor[..., src_start:src_end]
        
        return output

    def __call__(self, data: DataDict) -> DataDict:
        # Reorder action if specified
        if self.action_reorder is not None:
            data[ACTION] = self._reorder(data[ACTION], self.action_reorder)
        
        # Reorder state if specified
        if self.state_reorder is not None:
            data[OBS_STATE] = self._reorder(data[OBS_STATE], self.state_reorder)
        
        return data


# Written by util_scripts/build_episode_language.py: per-episode instruction pool + cleaned segments.
EPISODE_LANGUAGE_FILENAME = "episodes_language.jsonl"


@DataTransformFn.register_subclass("load_action_text_from_jsonl")
@dataclass
class LoadActionTextFromJsonlTransformFn(DataTransformFn):
    """Load the segment annotation at (episode, frame): action_text, language_memory, scene_caption and
    the previous segment's action_text."""

    annotations_file: str = ""
    output_key: str = "sub_task"
    memory_output_key: str = "language_memory"
    scene_output_key: str = "scene_caption"
    previous_output_key: str = "previous_sub_task"
    # Looked up under <root>/meta in this order when annotations_file is unset.
    annotation_filenames: tuple[str, ...] = ("episodes_detailed_task.jsonl",)
    _cache: dict[int, tuple[list[int], list[tuple[int, int, str, str, str]]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _loaded: bool = field(default=False, init=False, repr=False)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> LoadActionTextFromJsonlTransformFn:
        if not self.annotations_file:
            meta_dir = Path(str(getattr(dataset, "root", ""))) / "meta"
            candidate = next((meta_dir / name for name in self.annotation_filenames if (meta_dir / name).exists()), None)
            if candidate is not None:
                obj = replace(self, annotations_file=str(candidate))
                obj._load_cache()
                return obj
        self._load_cache()
        return self

    def _load_cache(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.annotations_file:
            return
        path = Path(self.annotations_file)
        if not path.is_file():
            return

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ep_idx = int(obj["episode_index"])
                segments = sorted(
                    [
                        (int(s["start_frame"]), int(s["end_frame"]), s.get("action_text") or "",
                         s.get("language_memory") or "", s.get("scene_caption") or "")
                        for s in obj.get("action_config") or []
                    ],
                    key=lambda x: x[0],
                )
                self._cache[ep_idx] = ([s[0] for s in segments], segments)

    def __call__(self, data: DataDict) -> DataDict:
        if not self._cache:
            return data
        ep = data.get("episode_index")
        fr = data.get("frame_index")
        if ep is None or fr is None:
            return data
        ep_idx = int(ep.item()) if isinstance(ep, torch.Tensor) else int(ep)
        fr_idx = int(fr.item()) if isinstance(fr, torch.Tensor) else int(fr)

        cached = self._cache.get(ep_idx)
        if not cached:
            return data
        starts, segments = cached
        pos = bisect.bisect_right(starts, fr_idx) - 1
        if pos >= 0:
            start, end, action_text, language_memory, scene_caption = segments[pos]
            if start <= fr_idx < end:
                data[self.output_key] = action_text
                data[self.memory_output_key] = language_memory
                data[self.scene_output_key] = scene_caption
                # The last finished subtask; empty inside the first segment.
                data[self.previous_output_key] = segments[pos - 1][2] if pos > 0 else ""
        return data


@DataTransformFn.register_subclass("load_episode_instruction")
@dataclass
class LoadEpisodeInstructionTransformFn(DataTransformFn):
    """Replace data['task'] with a random instruction from the episode's pool in meta/episodes_language.jsonl.

    ``instructions: []`` blanks the task (rendered as no Task); ``null`` keeps the dataset's per-frame task
    (hy_umi's multi-task episodes).  Without the sidecar the parquet task is kept and a warning is logged.
    """

    annotations_file: str = ""
    output_key: str = "task"
    _instructions: dict[int, list[str] | None] = field(default_factory=dict, init=False, repr=False)
    _loaded: bool = field(default=False, init=False, repr=False)

    def hydrate(self, dataset: LeRobotDataset | StreamingLeRobotDataset) -> LoadEpisodeInstructionTransformFn:
        if not self.annotations_file:
            candidate = Path(str(getattr(dataset, "root", ""))) / "meta" / EPISODE_LANGUAGE_FILENAME
            if not candidate.exists():
                logging.warning(f"{getattr(dataset, 'repo_id', candidate)}: no {EPISODE_LANGUAGE_FILENAME}, "
                                "keeping the parquet task")
            else:
                obj = replace(self, annotations_file=str(candidate))
                obj._load_cache()
                return obj
        self._load_cache()
        return self

    def _load_cache(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.annotations_file:
            return
        with Path(self.annotations_file).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    self._instructions[int(obj["episode_index"])] = obj.get("instructions")

    def __call__(self, data: DataDict) -> DataDict:
        ep = data.get("episode_index")
        if not self._instructions or ep is None:
            return data
        instructions = self._instructions.get(int(ep.item()) if isinstance(ep, torch.Tensor) else int(ep))
        if instructions is not None:
            data[self.output_key] = random.choice(instructions) if instructions else ""
        return data


@DataTransformFn.register_subclass("vqa_resize_with_pad")
@dataclass
class ResizeVQAImagesWithPadFn(DataTransformFn):
    height: int
    width: int
    mode: str = "bilinear"
    def __call__(self, data: DataDict) -> DataDict:
        for k, v in data.items():
            if "is_pad" in k:
                continue
            if k.startswith(OBS_IMAGES) or k == OBS_IMAGE or "image" in k:
                 data[k] = resize_with_pad(v, self.height, self.width, self.mode)
        return data


