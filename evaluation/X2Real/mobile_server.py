"""Serve SageVLA-A2 mobile whole-body EEF policy for X2Real via Policy Space v2."""

from __future__ import annotations

import argparse

from policy_space import PolicyModel
from policy_space.runtime.server import PolicySpaceServer

from evaluation.X2Real.mobile_contract import (
    ACTION_HORIZON,
    CONTROL_HZ,
    MOBILE_MODEL_HZ,
    WHOLEBODY_EEF_WIRE_SCHEMA,
    wholebody_eef_envelope,
)
from evaluation.X2Real.model_backend import SageVLAA2X2RealPolicy
from evaluation.X2Real.policy_gateway import X2RealGateway

DEFAULT_MOBILE_CHECKPOINT = "InternRobotics/SageVLA-A2-X2Real-Mobile"


class Model(PolicyModel):
    def __init__(self, checkpoint: str, device: str):
        super().__init__({})
        self.gateway = X2RealGateway(
            SageVLAA2X2RealPolicy(checkpoint, "mobile_eef", device=device),
            "mobile_eef",
            CONTROL_HZ,
        )

    def initialize_episode(self, episode_info=None):
        self.gateway.reset()

    def ingest_observation(self, observation):
        self.gateway.ingest(observation)

    def infer_actions(self):
        return wholebody_eef_envelope(self.gateway.infer())

    def finalize_episode(self, episode_info=None):
        self.gateway.reset()

    def close(self):
        self.gateway.reset()


def server_metadata() -> dict:
    return {
        "policy_name": "sagevla_a2_x2real_mobile_eef",
        "session_mode": "exclusive",
        "embodiment": "Quanta X1",
        "action_mode": "ik_eef_abs_wholebody",
        "action_type": "ex001_wholebody_policy_wire",
        "action_dim": 20,
        "action_horizon": ACTION_HORIZON,
        "control_hz": CONTROL_HZ,
        "model_hz": MOBILE_MODEL_HZ,
        "gripper_convention": "normalized_01",
        "wire_schema": WHOLEBODY_EEF_WIRE_SCHEMA,
        "recommended_ingest_observation_each_step": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_MOBILE_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()

    model = Model(args.checkpoint, args.device)
    server = PolicySpaceServer(
        model,
        host=args.host,
        port=args.port,
        max_requests_per_minute=10000,
        metadata=server_metadata(),
    )
    try:
        server.serve_forever()
    finally:
        model.close()


if __name__ == "__main__":
    main()
