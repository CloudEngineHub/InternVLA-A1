"""EX001 mobile whole-body EEF wire contract for X2Real evaluation.

Matches ManaEnv's built-in ``manaenv_ex001_wholebody_policy_wire_20d_v1`` protocol
while translating between 20-D extrinsic XYZ Euler wire poses and SageVLA-A2's
26-D pose9 (PyTorch3D row-major rot6d) representation.
"""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np

WIRE_DIM = 20
EEF_MODEL_DIM = 26
CONTROL_HZ = 30
MOBILE_MODEL_HZ = int(os.environ.get("X2REAL_MOBILE_MODEL_HZ", "60"))
MODEL_CHUNK_STEPS = 50
ACTION_HORIZON = (MODEL_CHUNK_STEPS * CONTROL_HZ) // MOBILE_MODEL_HZ
EXECUTE_HORIZON = 15

MAX_ABS_VY = 1e-3
ZERO_VY_NOISE_ATOL = 5e-4
WHOLEBODY_EEF_WIRE_SCHEMA = "manaenv_ex001_wholebody_policy_wire_20d_v1"

# Optional short-prompt mapping when X2REAL_RAW_TASK_INSTRUCTION=0 is requested.
_MOBILE_EVAL_PROMPT_TO_ROOT_TASK: dict[str, str] = {
    (
        "navigate to the source table, grasp the correct bottle on the table, "
        "navigate to the destination bin, place the bottle in the bin, and retract the arm safely"
    ): "Move the bottle to the bin",
    (
        "navigate to the source fruit table, grasp the correct fruit on the table, "
        "navigate to the destination basket table, place the fruit in the basket, and retract the arm safely"
    ): "Move the fruit to the basket",
    (
        "navigate to the source table, grasp the bottle on the table, "
        "navigate to the wooden shelf, place the bottle on the shelf, and retract the arm safely"
    ): "Place the bottle on the shelf",
    (
        "navigate to the source table, grasp the bottle, "
        "navigate to the wooden shelf, place the bottle on the shelf, and retract the arm safely"
    ): "Place the bottle on the shelf",
}


def normalize_mobile_task_instruction(task: str) -> str:
    """Return the mobile task instruction verbatim unless short-prompt mapping is explicitly requested."""
    text = str(task or "").strip()
    raw_flag = os.environ.get("X2REAL_RAW_TASK_INSTRUCTION", "1").strip().lower()
    if not text or raw_flag not in {"0", "false", "no"}:
        return text
    key = " ".join(text.split()).rstrip(".").strip().lower()
    return _MOBILE_EVAL_PROMPT_TO_ROOT_TASK.get(key, text)


def euler_xyz_to_rot6d(euler_xyz: object) -> np.ndarray:
    """Convert extrinsic XYZ Euler angles ``[..., 3]`` to PyTorch3D row-major rot6d ``[..., 6]``."""
    euler = np.asarray(euler_xyz, dtype=np.float64)
    if euler.shape[-1] != 3 or not np.isfinite(euler).all():
        raise ValueError(f"euler_xyz must be finite shape [..., 3], got {euler.shape}")
    cr, cp, cy = np.cos(euler[..., 0]), np.cos(euler[..., 1]), np.cos(euler[..., 2])
    sr, sp, sy = np.sin(euler[..., 0]), np.sin(euler[..., 1]), np.sin(euler[..., 2])
    rot6d = np.stack(
        [
            cy * cp,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            sy * cp,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
        ],
        axis=-1,
    )
    return rot6d.astype(np.float32)


def rot6d_to_euler_xyz(rot6d: object) -> np.ndarray:
    """Convert PyTorch3D row-major rot6d ``[..., 6]`` to extrinsic XYZ Euler angles ``[..., 3]``."""
    raw = np.asarray(rot6d, dtype=np.float64)
    if raw.shape[-1] != 6 or not np.isfinite(raw).all():
        raise ValueError(f"rot6d must be finite shape [..., 6], got {raw.shape}")
    a1, a2 = raw[..., :3], raw[..., 3:6]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(n1 < 1e-8):
        raise ValueError("degenerate first row in rot6d")
    b1 = a1 / n1
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    n2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    if np.any(n2 < 1e-8):
        raise ValueError("collinear rows in rot6d")
    b2 = u2 / n2
    b3 = np.cross(b1, b2)

    sinp = -b3[..., 0]
    pitch = np.where(
        np.abs(sinp) >= 1.0,
        np.sign(sinp) * (np.pi / 2.0),
        np.arcsin(np.clip(sinp, -1.0, 1.0)),
    )
    roll = np.arctan2(b3[..., 1], b3[..., 2])
    yaw = np.arctan2(b2[..., 0], b1[..., 0])
    return np.stack([roll, pitch, yaw], axis=-1).astype(np.float32)


def mobile_eef_state_from_obs(state_mapping: Mapping[str, Any]) -> np.ndarray:
    """Convert EX001 whole-body PolicySpace state dict into 26-D pose9 model state."""
    if not isinstance(state_mapping, Mapping):
        raise ValueError("observation.state must be a mapping")

    def vec(name: str, width: int) -> np.ndarray:
        arr = np.asarray(state_mapping[name], dtype=np.float32).reshape(-1)
        if arr.shape != (width,) or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be a finite {width}-element vector")
        return arr

    f1 = vec("follow1_pos", 7)
    f2 = vec("follow2_pos", 7)
    odom = vec("velocity_decomposed_odom", 3)
    lift = vec("lift", 1)
    head = vec("head_pos", 2)
    return np.concatenate(
        [
            f1[:3],
            euler_xyz_to_rot6d(f1[3:6]),
            f1[6:7],
            f2[:3],
            euler_xyz_to_rot6d(f2[3:6]),
            f2[6:7],
            odom,
            lift,
            head,
        ]
    ).astype(np.float32)


def mobile_eef_actions_to_wire20(actions_26d: object) -> np.ndarray:
    """Convert ``[T, 26]`` pose9 EEF model actions to ``[T, 20]`` EX001 whole-body policy wire."""
    arr = np.asarray(actions_26d, dtype=np.float32)
    if arr.ndim != 2 or not arr.shape[0] or arr.shape[1] != EEF_MODEL_DIM:
        raise ValueError(f"mobile EEF action must have nonempty shape [T,{EEF_MODEL_DIM}], got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("mobile EEF action contains NaN or Inf")

    left_euler = rot6d_to_euler_xyz(arr[:, 3:9])
    right_euler = rot6d_to_euler_xyz(arr[:, 13:19])
    tail = arr[:, 20:26].copy()
    tail[np.abs(tail[:, 1]) < ZERO_VY_NOISE_ATOL, 1] = 0.0
    if np.any(np.abs(tail[:, 1]) > MAX_ABS_VY):
        raise ValueError(f"mobile differential drive requires abs(base_vy) <= {MAX_ABS_VY}")

    wire = np.concatenate(
        [
            arr[:, 0:3],
            left_euler,
            arr[:, 9:10],
            arr[:, 10:13],
            right_euler,
            arr[:, 19:20],
            tail,
        ],
        axis=-1,
    )
    return np.ascontiguousarray(wire, dtype=np.float32)


def wholebody_eef_envelope(action_chunk_20d: object) -> dict[str, Any]:
    """Wrap ``[T, 20]`` EEF actions into ManaEnv's whole-body policy-wire response."""
    chunk = np.asarray(action_chunk_20d, dtype=np.float32)
    if chunk.ndim != 2 or not chunk.shape[0] or chunk.shape[1] != WIRE_DIM or not np.isfinite(chunk).all():
        raise ValueError(f"wholebody EEF wire requires finite [T,{WIRE_DIM}], got {chunk.shape}")
    return {
        "wire_schema": WHOLEBODY_EEF_WIRE_SCHEMA,
        "action_dim": WIRE_DIM,
        "base_representation": "vx_vy_yaw_rate",
        "ee_rotation_representation": "euler_xyz",
        "ee_reference": "init_ee_pose",
        "action_chunk": np.ascontiguousarray(chunk),
    }
