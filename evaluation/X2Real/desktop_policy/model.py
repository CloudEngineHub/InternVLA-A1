"""Policy Space v2 desktop wrapper for SageVLA-A2 on X2Real (14-D joint position)."""

from __future__ import annotations

import os

from policy_space import PolicyModel

from evaluation.X2Real.model_backend import SageVLAA2X2RealPolicy
from evaluation.X2Real.policy_gateway import X2RealGateway

DEFAULT_DESKTOP_CHECKPOINT = "InternRobotics/SageVLA-A2-X2Real-Desktop"


class Model(PolicyModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        checkpoint = os.environ.get("X2REAL_CHECKPOINT") or cfg.get("checkpoint") or DEFAULT_DESKTOP_CHECKPOINT
        device = os.environ.get("X2REAL_DEVICE") or cfg.get("device") or "cuda:0"
        control_hz = int(cfg.get("control_hz", 30))
        self.gateway = X2RealGateway(
            SageVLAA2X2RealPolicy(checkpoint, "desktop", device=device),
            "desktop",
            control_hz,
        )

    def initialize_episode(self, episode_info=None):
        self.gateway.reset()

    def ingest_observation(self, observation):
        self.gateway.ingest(observation)

    def infer_actions(self):
        return {"actions": self.gateway.infer()}

    def finalize_episode(self, episode_info=None):
        self.gateway.reset()

    def close(self):
        self.gateway.reset()
