"""Translate X2Real Policy Space observations and actions for SageVLA-A2."""

from __future__ import annotations

from typing import Any

import numpy as np

from evaluation.X2Real.mobile_contract import (
    MOBILE_MODEL_HZ,
    mobile_eef_actions_to_wire20,
    mobile_eef_state_from_obs,
    normalize_mobile_task_instruction,
)

_CAMERAS = {
    "desktop": {"camera_front": "face", "camera_left": "left", "camera_right": "right"},
    "mobile_eef": {"face_view": "face", "left_wrist_view": "left", "right_wrist_view": "right"},
}
_MODEL_WIDTHS = {"desktop": 14, "mobile_eef": 26}


def _vector(value: Any, name: str, width: int) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (width,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite {width}-element vector")
    return vector


def _images(obs: dict[str, Any], platform: str) -> dict[str, np.ndarray]:
    fields = obs.get("images")
    if not isinstance(fields, dict):
        raise ValueError("observation.images must be a mapping")
    result = {}
    for wire, name in _CAMERAS[platform].items():
        image = np.asarray(fields[wire])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"images.{wire} must be nonempty HWC uint8 RGB")
        result[name] = np.ascontiguousarray(image)
    return result


def _state(obs: dict[str, Any], platform: str) -> np.ndarray:
    values = obs.get("state")
    if not isinstance(values, dict):
        raise ValueError("observation.state must be a mapping")
    if platform == "mobile_eef":
        return mobile_eef_state_from_obs(values)
    return np.concatenate([_vector(values["follow1_pos"], "follow1_pos", 7), _vector(values["follow2_pos"], "follow2_pos", 7)])


def default_model_hz(platform: str) -> int:
    """Return the training dataset rate (Hz) for each evaluation platform."""
    return MOBILE_MODEL_HZ if platform == "mobile_eef" else 20


def resample_actions(actions: Any, control_hz: int, model_hz: int = 20) -> np.ndarray:
    """Resample model-rate commands onto control steps via zero-order hold or strided downsampling."""
    values = np.asarray(actions, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError("model actions must be a finite nonempty [T, D] array")
    if control_hz <= 0 or model_hz <= 0 or (len(values) * control_hz) % model_hz:
        raise ValueError("control_hz and model_hz must be positive and yield an integral chunk duration")
    indices = np.arange(len(values) * control_hz // model_hz) * model_hz // control_hz
    return np.ascontiguousarray(values[indices])


class X2RealGateway:
    """One exclusive Policy Space client session with per-step history buffering.

    ManaEnv's observation ``step`` only advances at chunk refills, so each ``ingest``
    call corresponds to one simulator control frame. The client must stream every
    frame (``ingest_observation_each_step: true``).
    """

    def __init__(self, backend: Any, platform: str, control_hz: int, model_hz: int | None = None) -> None:
        resolved_model_hz = default_model_hz(platform) if model_hz is None else int(model_hz)
        if platform not in _MODEL_WIDTHS or control_hz < 20 or resolved_model_hz < 20:
            raise ValueError("platform must be 'desktop' or 'mobile_eef' and control_hz, model_hz >= 20")
        observe_hz = min(resolved_model_hz, int(control_hz))
        if resolved_model_hz % observe_hz:
            raise ValueError(f"model_hz={resolved_model_hz} must be an integer multiple of observe_hz={observe_hz}")
        self.backend = backend
        self.platform = platform
        self.control_hz = int(control_hz)
        self.model_hz = resolved_model_hz
        self.observe_hz = observe_hz
        self.step_scale = resolved_model_hz // observe_hz
        self.reset()

    def reset(self) -> None:
        if hasattr(self.backend, "set_step_scale"):
            self.backend.set_step_scale(self.step_scale)
        self.backend.reset()
        self._control_step = -1
        self._model_step = -1
        self._observation = None

    def ingest(self, observation: dict[str, Any]) -> None:
        images = _images(observation, self.platform)
        self._control_step += 1
        model_step = self._control_step * self.observe_hz // self.control_hz
        if model_step != self._model_step:
            if model_step != self._model_step + 1:
                raise RuntimeError("model history step gap")
            self.backend.observe(images, model_step)
            self._model_step = model_step
        self._observation = observation

    def infer(self) -> np.ndarray:
        if self._observation is None:
            raise RuntimeError("ingest an observation before inference")
        obs = self._observation
        task = str(obs.get("instruction") or "").strip()
        if not task:
            raise ValueError("X2Real inference requires a task instruction")
        if self.platform == "mobile_eef":
            task = normalize_mobile_task_instruction(task)
        actions = np.asarray(
            self.backend.predict(_state(obs, self.platform), _images(obs, self.platform), task, self._model_step)
        )
        width = _MODEL_WIDTHS[self.platform]
        if actions.shape != (50, width):
            raise ValueError(f"model returned {actions.shape}; expected (50, {width})")
        if self.platform == "mobile_eef":
            actions = mobile_eef_actions_to_wire20(actions)
        return resample_actions(actions, self.control_hz, model_hz=self.model_hz)
