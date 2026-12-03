"""
Dataset Schema Configuration

DatasetSchema describes all configuration for a specific dataset:
- robot_type: Unique identifier for the dataset
- feature_mapping: State/action key name mapping
- image_mapping: Image key name mapping
- action_mask_spec: Action mask specification
- action_mode: Action representation mode, "joint" or "end_effector"

Design principles:
1. Each robot_type corresponds to one DatasetSchema (consistent with constants.py)
2. Supports configuration inheritance (different datasets of the same robot can share base config)
3. Supports YAML file loading, users don't need to modify source code
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, ClassVar, TYPE_CHECKING
import torch

from lerobot.utils.constants import OBS_STATE, ACTION, OBS_IMAGES
from lerobot.transforms.utils import make_bool_mask

if TYPE_CHECKING:
    from .registry import SchemaRegistry


@dataclass
class DatasetSchema:
    """
    Dataset Schema Configuration
    
    Describes all configuration for a specific dataset, including key mappings and action mask.
    
    Attributes:
        robot_type: Dataset's robot_type identifier (unique key)
        feature_mapping: Feature key mapping {target_key: [source_keys]}
        image_mapping: Image key mapping {source_key: target_key}
        action_mask_spec: Action mask spec, e.g. [6, -1, 6, -1]
                          Positive values indicate delta action, negative values indicate absolute action
        action_reorder: Action reorder spec, e.g. [[0, 6, 0, 6], [7, 13, 6, 12], ...]
                        Each entry is [src_start, src_end, dst_start, dst_end].
                        Creates a zero tensor of target size and copies source slices to destination positions.
                        Allows gaps (zero-filled regions) in the output.
        state_reorder: State reorder spec, same format as action_reorder
        quat_to_rot6d: xyzw quaternion slices [[start, end], ...] of the raw state/action, replaced by
                       rot6d (pytorch3d rows) at train time, e.g. [[3, 7], [11, 15]] (16 -> 20 dims)
        euler_to_rot6d: same for extrinsic x-y-z euler angles (roll, pitch, yaw; scipy's "xyz"), e.g.
                        DROID's [x, y, z, roll, pitch, yaw] + gripper: [[3, 6]] (7 -> 10 dims). Like every
                        slice option, these index the schema's state (or action) keys concatenated
        quat_wxyz_to_rot6d: same for scalar-first wxyz quaternions, e.g. Flexiv Rizon [[3, 7], [11, 15]]
        relative_pose_slices: [[start, end], ...] pose9 slices ([x, y, z, rot6d]) of the rot6d-converted
                              state/action; in delta mode these become the pose of action[t+k] in the
                              end-effector frame of state[t] instead of an elementwise difference
        canonical_reorder: same format as action_reorder, applied to state and action right after
                           quat_to_rot6d (so the FAST tokens see it too) to reach the canonical layout,
                           e.g. left arm first; the slices below index this layout
        tool_frame_rotation: 3x3 rotation C re-expressing the dataset's end-effector frame in the canonical
                             one (x forward along the fingers, y left, z up): R <- R @ C on every
                             relative_pose_slices rot6d of state and action, before the delta. Position is
                             unchanged. hy_umi (x left, y up, z forward): [[0,1,0],[0,0,1],[1,0,0]]
        negate_slices: [[start, end], ...] of the canonical state/action multiplied by -1, e.g. a
                       gripper that grows when closing (canonical: larger = more open)
        state_pad_slices: [[start, end], ...] of the canonical state (before state_reorder) zeroed
                          after normalization, like the config-level pad_keys but per dataset, e.g. EEF
                          poses in a world frame that is not shared with the other datasets
        action_mode: Action representation mode, either "joint" or "end_effector"
        description: Description string
        base_schema: Optional parent schema name (for configuration inheritance)
    """
    
    robot_type: str
    feature_mapping: dict[str, list[str]] = field(default_factory=dict)
    image_mapping: dict[str, str] = field(default_factory=dict)
    action_mask_spec: Optional[list[int]] = None
    action_reorder: Optional[list[list[int]]] = None
    state_reorder: Optional[list[list[int]]] = None
    quat_to_rot6d: Optional[list[list[int]]] = None
    euler_to_rot6d: Optional[list[list[int]]] = None
    quat_wxyz_to_rot6d: Optional[list[list[int]]] = None
    relative_pose_slices: Optional[list[list[int]]] = None
    canonical_reorder: Optional[list[list[int]]] = None
    tool_frame_rotation: Optional[list[list[float]]] = None
    negate_slices: Optional[list[list[int]]] = None
    state_pad_slices: Optional[list[list[int]]] = None
    action_mode: str = "joint"
    description: str = ""
    base_schema: Optional[str] = None  # For configuration inheritance
    
    # Class-level cache
    _resolved_cache: ClassVar[dict[str, DatasetSchema]] = {}
    
    @property
    def action_mask(self) -> torch.BoolTensor:
        """Generate action mask tensor"""
        if self.action_mask_spec is None:
            # Default: all dimensions use delta action
            return torch.tensor([], dtype=torch.bool)
        return make_bool_mask(*self.action_mask_spec)
    
    def get_state_keys(self) -> list[str]:
        """Get state key list"""
        return self.feature_mapping.get(OBS_STATE, [OBS_STATE])
    
    def get_action_keys(self) -> list[str]:
        """Get action key list"""
        return self.feature_mapping.get(ACTION, [ACTION])
    
    def resolve(self, registry: SchemaRegistry = None) -> DatasetSchema:
        """
        Resolve inheritance relationship and return complete schema
        
        If base_schema is set, will merge parent schema's configuration
        """
        if self.base_schema is None:
            return self
        
        # Check cache
        cache_key = f"{self.robot_type}_{id(self)}"
        if cache_key in self._resolved_cache:
            return self._resolved_cache[cache_key]
        
        # Get parent schema
        if registry is None:
            from .registry import get_registry
            registry = get_registry()
        
        parent = registry.get(self.base_schema)
        if parent is None:
            logger = __import__('logging').getLogger(__name__)
            logger.warning(f"Base schema '{self.base_schema}' not found for '{self.robot_type}'")
            return self
        
        # Recursively resolve parent schema
        parent = parent.resolve(registry)
        
        # Merge configurations
        merged = self._merge_with(parent)
        self._resolved_cache[cache_key] = merged
        return merged
    
    def _merge_with(self, parent: DatasetSchema) -> DatasetSchema:
        """Merge with parent schema's configuration"""
        merged_feature = {**parent.feature_mapping, **self.feature_mapping}
        merged_image = {**parent.image_mapping, **self.image_mapping}
        
        return DatasetSchema(
            robot_type=self.robot_type,
            feature_mapping=merged_feature,
            image_mapping=merged_image,
            action_mask_spec=self.action_mask_spec or parent.action_mask_spec,
            action_reorder=self.action_reorder or parent.action_reorder,
            state_reorder=self.state_reorder or parent.state_reorder,
            quat_to_rot6d=self.quat_to_rot6d or parent.quat_to_rot6d,
            euler_to_rot6d=self.euler_to_rot6d or parent.euler_to_rot6d,
            quat_wxyz_to_rot6d=self.quat_wxyz_to_rot6d or parent.quat_wxyz_to_rot6d,
            relative_pose_slices=self.relative_pose_slices or parent.relative_pose_slices,
            canonical_reorder=self.canonical_reorder or parent.canonical_reorder,
            tool_frame_rotation=self.tool_frame_rotation or parent.tool_frame_rotation,
            negate_slices=self.negate_slices or parent.negate_slices,
            state_pad_slices=self.state_pad_slices or parent.state_pad_slices,
            action_mode=self.action_mode or parent.action_mode,
            description=self.description or parent.description,
            base_schema=None,  # Already resolved, no longer needed
        )
    
    @classmethod
    def from_config(cls, config: dict) -> DatasetSchema:
        """Create from configuration dictionary"""
        # Handle action_mask_spec string format
        mask_spec = config.get("action_mask_spec")
        if isinstance(mask_spec, str):
            mask_spec = [int(x.strip()) for x in mask_spec.split(",")]
        
        # Handle feature_mapping
        feature_mapping = config.get("feature_mapping", {})
        
        # Handle image_mapping
        image_mapping = config.get("image_mapping", {})
        
        # Handle action_reorder: convert string format if needed
        action_reorder = config.get("action_reorder")
        if isinstance(action_reorder, str):
            # Parse format like "[[0,6],[7,13],[6,7],[13,14]]"
            import ast
            action_reorder = ast.literal_eval(action_reorder)
        
        # Handle state_reorder: same as action_reorder
        state_reorder = config.get("state_reorder")
        if isinstance(state_reorder, str):
            import ast
            state_reorder = ast.literal_eval(state_reorder)
        
        tool_frame_rotation = config.get("tool_frame_rotation")
        if tool_frame_rotation is not None:
            rotation = torch.tensor(tool_frame_rotation, dtype=torch.float64)
            if (
                rotation.shape != (3, 3)
                or not torch.allclose(rotation @ rotation.T, torch.eye(3, dtype=torch.float64), atol=1e-6)
                or not torch.isclose(torch.linalg.det(rotation), torch.tensor(1.0, dtype=torch.float64))
            ):
                raise ValueError(
                    f"tool_frame_rotation of {config['robot_type']} is not a 3x3 rotation: {tool_frame_rotation}"
                )

        return cls(
            robot_type=config["robot_type"],
            feature_mapping=feature_mapping,
            image_mapping=image_mapping,
            action_mask_spec=mask_spec,
            action_reorder=action_reorder,
            state_reorder=state_reorder,
            quat_to_rot6d=config.get("quat_to_rot6d"),
            euler_to_rot6d=config.get("euler_to_rot6d"),
            quat_wxyz_to_rot6d=config.get("quat_wxyz_to_rot6d"),
            relative_pose_slices=config.get("relative_pose_slices"),
            canonical_reorder=config.get("canonical_reorder"),
            tool_frame_rotation=tool_frame_rotation,
            negate_slices=config.get("negate_slices"),
            state_pad_slices=config.get("state_pad_slices"),
            action_mode=config.get("action_mode", "joint"),
            description=config.get("description", ""),
            base_schema=config.get("base_schema"),
        )
    
    def to_config(self) -> dict:
        """Export to configuration dictionary"""
        result = {
            "robot_type": self.robot_type,
        }
        if self.feature_mapping:
            result["feature_mapping"] = self.feature_mapping
        if self.image_mapping:
            result["image_mapping"] = self.image_mapping
        if self.action_mask_spec:
            result["action_mask_spec"] = self.action_mask_spec
        if self.action_reorder:
            result["action_reorder"] = self.action_reorder
        if self.state_reorder:
            result["state_reorder"] = self.state_reorder
        if self.quat_to_rot6d:
            result["quat_to_rot6d"] = self.quat_to_rot6d
        if self.euler_to_rot6d:
            result["euler_to_rot6d"] = self.euler_to_rot6d
        if self.quat_wxyz_to_rot6d:
            result["quat_wxyz_to_rot6d"] = self.quat_wxyz_to_rot6d
        if self.relative_pose_slices:
            result["relative_pose_slices"] = self.relative_pose_slices
        if self.canonical_reorder:
            result["canonical_reorder"] = self.canonical_reorder
        if self.tool_frame_rotation:
            result["tool_frame_rotation"] = self.tool_frame_rotation
        if self.negate_slices:
            result["negate_slices"] = self.negate_slices
        if self.state_pad_slices:
            result["state_pad_slices"] = self.state_pad_slices
        if self.action_mode != "joint":
            result["action_mode"] = self.action_mode
        if self.description:
            result["description"] = self.description
        if self.base_schema:
            result["base_schema"] = self.base_schema
        return result