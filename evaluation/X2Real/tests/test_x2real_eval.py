"""Lightweight CPU unit tests for the SageVLA-A2 X2Real evaluation adapters."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from evaluation.X2Real.eval_report import summarize_desktop_table1, summarize_mobile_table2
from evaluation.X2Real.mobile_contract import (
    ACTION_HORIZON,
    CONTROL_HZ,
    EEF_MODEL_DIM,
    MOBILE_MODEL_HZ,
    WIRE_DIM,
    euler_xyz_to_rot6d,
    mobile_eef_actions_to_wire20,
    mobile_eef_state_from_obs,
    normalize_mobile_task_instruction,
    rot6d_to_euler_xyz,
    wholebody_eef_envelope,
)
from evaluation.X2Real.model_backend import (
    inverse_reorder,
    parse_future_views,
    resolve_inference_order,
    resolve_language_mode,
    restore_absolute,
)
from evaluation.X2Real.policy_gateway import X2RealGateway, default_model_hz, resample_actions


class _FakeBackend:
    def __init__(self, width: int) -> None:
        self.width = width
        self.step_scale = 1
        self.observed: list[int] = []
        self.predicted: list[tuple[int, str, tuple[int, ...]]] = []

    def set_step_scale(self, step_scale: int) -> None:
        self.step_scale = step_scale

    def reset(self) -> None:
        self.observed.clear()
        self.predicted.clear()

    def observe(self, images, step: int) -> None:
        self.observed.append(step)

    def predict(self, state, images, task: str, step: int) -> np.ndarray:
        self.predicted.append((step, task, tuple(state.shape)))
        return np.zeros((50, self.width), dtype=np.float32)


class TestMobileContract(unittest.TestCase):
    def test_euler_rot6d_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        angles = rng.uniform([-np.pi, -1.2, -np.pi], [np.pi, 1.2, np.pi], size=(16, 3))
        rot6d = euler_xyz_to_rot6d(angles)
        self.assertEqual(rot6d.shape, (16, 6))
        recovered = rot6d_to_euler_xyz(rot6d)
        np.testing.assert_allclose(euler_xyz_to_rot6d(recovered), rot6d, atol=1e-5)

    def test_mobile_eef_state_and_action_wire_roundtrip(self) -> None:
        obs_state = {
            "follow1_pos": np.array([0.3, 0.2, 0.9, 0.1, -0.2, 0.4, 0.5], dtype=np.float32),
            "follow2_pos": np.array([0.3, -0.2, 0.9, -0.1, 0.3, -0.5, 0.8], dtype=np.float32),
            "velocity_decomposed_odom": np.array([0.1, 0.0, -0.2], dtype=np.float32),
            "lift": np.array([0.05], dtype=np.float32),
            "head_pos": np.array([0.0, -0.26], dtype=np.float32),
        }
        state26 = mobile_eef_state_from_obs(obs_state)
        self.assertEqual(state26.shape, (EEF_MODEL_DIM,))

        # Small residual vy within ZERO_VY_NOISE_ATOL is clamped to zero cleanly.
        chunk26 = np.repeat(state26[None, :], 5, axis=0)
        chunk26[:, 21] = 2e-4
        wire20 = mobile_eef_actions_to_wire20(chunk26)
        self.assertEqual(wire20.shape, (5, WIRE_DIM))
        np.testing.assert_allclose(wire20[:, 15], 0.0, atol=1e-7)
        np.testing.assert_allclose(wire20[0, 0:3], obs_state["follow1_pos"][:3], atol=1e-5)
        np.testing.assert_allclose(wire20[0, 6], obs_state["follow1_pos"][6], atol=1e-5)
        np.testing.assert_allclose(wire20[0, 14:20], [0.1, 0.0, -0.2, 0.05, 0.0, -0.26], atol=1e-5)

        env = wholebody_eef_envelope(wire20)
        self.assertEqual(env["action_dim"], 20)
        self.assertEqual(env["action_chunk"].shape, (5, 20))

    def test_mobile_eef_rejects_large_lateral_velocity(self) -> None:
        chunk26 = np.zeros((2, EEF_MODEL_DIM), dtype=np.float32)
        chunk26[:, 3] = 1.0
        chunk26[:, 7] = 1.0
        chunk26[:, 13] = 1.0
        chunk26[:, 17] = 1.0
        chunk26[:, 21] = 0.05
        with self.assertRaises(ValueError):
            mobile_eef_actions_to_wire20(chunk26)

    def test_instruction_passthrough_default(self) -> None:
        prompt = "Navigate to the source table, grasp the correct bottle on the table, navigate to the destination bin, place the bottle in the bin, and retract the arm safely."
        self.assertEqual(normalize_mobile_task_instruction(prompt), prompt)


class TestGatewayAndResampling(unittest.TestCase):
    def test_resample_actions_up_and_down(self) -> None:
        arr = np.arange(50 * 4, dtype=np.float32).reshape(50, 4)
        up = resample_actions(arr, control_hz=30, model_hz=20)
        self.assertEqual(up.shape, (75, 4))
        down = resample_actions(arr, control_hz=30, model_hz=60)
        self.assertEqual(down.shape, (25, 4))
        np.testing.assert_array_equal(down, arr[::2])

    def test_desktop_gateway_steps_and_output(self) -> None:
        backend = _FakeBackend(width=14)
        gw = X2RealGateway(backend, "desktop", control_hz=30)
        self.assertEqual(default_model_hz("desktop"), 20)
        self.assertEqual(gw.step_scale, 1)

        img = np.zeros((24, 32, 3), dtype=np.uint8)
        obs = {
            "images": {"camera_front": img, "camera_left": img, "camera_right": img},
            "state": {"follow1_pos": np.zeros(7, np.float32), "follow2_pos": np.zeros(7, np.float32)},
            "instruction": "Pick up the red block.",
        }
        for _ in range(3):
            gw.ingest(obs)
        # 3 control steps at 30 Hz -> model steps 0, 0, 1 (observe called for 0 and 1).
        self.assertEqual(backend.observed, [0, 1])
        chunk = gw.infer()
        self.assertEqual(chunk.shape, (75, 14))

    def test_mobile_eef_gateway_steps_and_output(self) -> None:
        backend = _FakeBackend(width=26)
        # Override predict to output valid identity rot6d rows so Euler conversion succeeds.
        def valid_predict(state, images, task, step):
            out = np.zeros((50, 26), dtype=np.float32)
            out[:, 3] = 1.0
            out[:, 7] = 1.0
            out[:, 13] = 1.0
            out[:, 17] = 1.0
            return out

        backend.predict = valid_predict  # type: ignore[method-assign]
        gw = X2RealGateway(backend, "mobile_eef", control_hz=CONTROL_HZ, model_hz=MOBILE_MODEL_HZ)
        self.assertEqual(gw.step_scale, 2)
        img = np.zeros((24, 32, 3), dtype=np.uint8)
        obs = {
            "images": {"face_view": img, "left_wrist_view": img, "right_wrist_view": img},
            "state": {
                "follow1_pos": np.zeros(7, np.float32),
                "follow2_pos": np.zeros(7, np.float32),
                "velocity_decomposed_odom": np.zeros(3, np.float32),
                "lift": np.zeros(1, np.float32),
                "head_pos": np.zeros(2, np.float32),
            },
            "instruction": "Move the bottle to the bin.",
        }
        for _ in range(3):
            gw.ingest(obs)
        self.assertEqual(backend.observed, [0, 1, 2])
        chunk = gw.infer()
        self.assertEqual(chunk.shape, (ACTION_HORIZON, WIRE_DIM))


class TestModelBackendHelpers(unittest.TestCase):
    def test_paper_default_language_modes(self) -> None:
        full_cfg = SimpleNamespace(generate_subtask=True, memory_probability=1.0, scene_probability=1.0)
        no_text_cfg = SimpleNamespace(generate_subtask=False, memory_probability=0.0, scene_probability=0.0)
        scene_only_cfg = SimpleNamespace(generate_subtask=True, memory_probability=0.0, scene_probability=1.0)

        # Paper defaults: Desktop -> subtask (Direct), Mobile -> auto_mobile_memory.
        self.assertEqual(resolve_language_mode("desktop", full_cfg, "auto"), "subtask")
        self.assertEqual(resolve_language_mode("mobile_eef", full_cfg, "auto"), "auto_mobile_memory")
        self.assertEqual(resolve_language_mode("mobile_eef", scene_only_cfg, "auto"), "scene_subtask")
        self.assertEqual(resolve_language_mode("desktop", no_text_cfg, "auto"), "action_only")
        self.assertEqual(resolve_language_mode("desktop", full_cfg, "scene_subtask"), "scene_subtask")
        with self.assertRaises(ValueError):
            resolve_language_mode("desktop", full_cfg, "unknown_mode")

    def test_inference_order_and_future_views(self) -> None:
        cfg_ibq = SimpleNamespace(inference_order="action_first", predict_future_images=True)
        cfg_no_ibq = SimpleNamespace(inference_order="action_first", predict_future_images=False)
        self.assertEqual(resolve_inference_order(cfg_ibq, "auto"), "action_first")
        self.assertEqual(resolve_inference_order(cfg_ibq, "future_first"), "future_first")
        with self.assertRaises(ValueError):
            resolve_inference_order(cfg_no_ibq, "future_first")
        self.assertEqual(parse_future_views("0,2", max_predicted_views=2), (0, 2))
        self.assertIsNone(parse_future_views("auto", max_predicted_views=2))

    def test_inverse_reorder_and_restore_absolute(self) -> None:
        reorder = [(0, 6, 0, 6), (6, 7, 7, 8), (7, 13, 8, 14), (13, 14, 15, 16)]
        padded = torch.zeros((2, 32))
        padded[:, 0:6] = 1.0
        padded[:, 7:8] = 0.5
        padded[:, 8:14] = 2.0
        padded[:, 15:16] = 0.9
        raw = inverse_reorder(padded, reorder, width=14)
        self.assertEqual(raw.shape, (2, 14))
        self.assertAlmostEqual(float(raw[0, 6]), 0.5)
        self.assertAlmostEqual(float(raw[0, 13]), 0.9)

        state = torch.full((14,), 10.0)
        mask = torch.tensor([True] * 6 + [False] + [True] * 6 + [False])
        restored = restore_absolute(raw, state, mask)
        self.assertAlmostEqual(float(restored[0, 0]), 11.0)
        self.assertAlmostEqual(float(restored[0, 6]), 0.5)  # gripper stays absolute
        self.assertAlmostEqual(float(restored[0, 7]), 12.0)
        self.assertAlmostEqual(float(restored[0, 13]), 0.9)


class TestEvalReportSummary(unittest.TestCase):
    def test_table1_and_table2_aggregation(self) -> None:
        desktop_cases = [
            {"env": "e1", "leaderboard_task": "t1", "subcategory": "generalization", "success_rate": 0.5, "avg_normalized_score_100": 60.0},
            {"env": "e2", "leaderboard_task": "t2", "subcategory": "visual_reasoning", "success_rate": 0.5, "avg_normalized_score_100": 60.0},
            {"env": "e3", "leaderboard_task": "pick_by_attribute", "subcategory": "language_reasoning", "success_rate": 1.0, "avg_normalized_score_100": 100.0},
            {"env": "e4", "leaderboard_task": "fruit_to_basket", "subcategory": "language_reasoning", "success_rate": 0.4, "avg_normalized_score_100": 40.0},
            {"env": "e5", "leaderboard_task": "t5", "subcategory": "memory_tracking", "success_rate": 0.8, "avg_normalized_score_100": 80.0},
            {"env": "e6", "leaderboard_task": "t6", "subcategory": "fine_manipulation", "success_rate": 0.4, "avg_normalized_score_100": 50.0},
            {"env": "e7", "leaderboard_task": "t7", "subcategory": "bimanual_collaboration", "success_rate": 0.8, "avg_normalized_score_100": 90.0},
            {"env": "e8", "leaderboard_task": "t8", "subcategory": "tool_use", "success_rate": 0.6, "avg_normalized_score_100": 70.0},
            {"env": "e9", "leaderboard_task": "t9", "subcategory": "dynamic_objects", "success_rate": 0.2, "avg_normalized_score_100": 30.0},
        ]
        t1 = summarize_desktop_table1(desktop_cases)
        self.assertIsNotNone(t1)
        assert t1 is not None
        # Paper Table 1 weights pick_by_attribute 4x: (4*100 + 40)/5 = 88.0
        self.assertAlmostEqual(t1["paper_table1_38_rows"]["subcategories"]["language_reasoning"]["sr_pct"], 88.0)
        # Public equal-weight: (100 + 40)/2 = 70.0
        self.assertAlmostEqual(t1["public_35_task_groups"]["subcategories"]["language_reasoning"]["sr_pct"], 70.0)
        self.assertAlmostEqual(t1["paper_table1_38_rows"]["major_categories"]["Manipulation"]["sr_pct"], 50.0)

        mobile_cases = [
            {"env": "m1", "leaderboard_task": "move_bottle_to_bin", "success_rate": 0.8, "avg_normalized_score_100": 90.0, "success_count": 32, "completed_episodes": 40},
            {"env": "m2", "leaderboard_task": "move_fruit_to_basket", "success_rate": 0.7, "avg_normalized_score_100": 84.0, "success_count": 28, "completed_episodes": 40},
            {"env": "m3", "leaderboard_task": "put_bottle_on_woodshelf", "success_rate": 0.6, "avg_normalized_score_100": 78.0, "success_count": 24, "completed_episodes": 40},
        ]
        t2 = summarize_mobile_table2(mobile_cases)
        self.assertIsNotNone(t2)
        assert t2 is not None
        self.assertAlmostEqual(t2["average"]["sr_pct"], 70.0)
        self.assertAlmostEqual(t2["average"]["score_100"], 84.0)


if __name__ == "__main__":
    unittest.main()
