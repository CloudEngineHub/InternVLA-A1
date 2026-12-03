#!/usr/bin/env python
"""Open-loop action evaluation for SageVLA-A2.

Load one checkpoint and one LeRobot dataset, run the training pipeline on every ``chunk_size``-th frame of a
few episodes (history clip included, the same clip training samples at that frame), predict the action chunk
and compare it with the dataset's.  Plots per episode and a metrics.json land in ``--out-dir``.

    python tests/openloop_sagevla_a2.py --ckpt-path <pretrained_model> \
        --dataset-root data/RoboTwin/adjust_bottle/aloha-agilex_clean_50 --action-mode delta

``--generate Subtask`` also decodes the text reasoning (printed per chunk); ``--inference-order future_first``
imagines the future views first and saves them next to the ground-truth frames.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.dataset_schemas import get_schema  # noqa: E402
from lerobot.datasets.factory import _multimodal_collate, resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.datasets.transformed_dataset import TransformedLeRobotDataset  # noqa: E402
from lerobot.datasets.utils import cast_stats_to_numpy, load_json  # noqa: E402
from lerobot.policies.sagevla_a2 import SageVLAA2DatasetConfig, SageVLAA2Policy  # noqa: E402
from lerobot.transforms.core import UnNormalizeTransformFn  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, description=__doc__)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--stats-path", type=Path, default=None,
        help="external stats.json used in training; default: the checkpoint's stats for the dataset's robot_type",
    )
    parser.add_argument("--action-mode", choices=("abs", "delta"), default="delta")
    parser.add_argument("--pad-keys", nargs="*", default=(), help="dataset.pad_keys used in training")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/openloop/sagevla_a2"))
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument("--max-samples-per-episode", type=int, default=8, help="0 evaluates every chunk")
    parser.add_argument("--inference-order", choices=("action_first", "future_first"), default="action_first")
    parser.add_argument("--generate", nargs="*", default=(), choices=("Memory", "Scene", "Subtask"))
    return parser.parse_args()


def save_episode_plot(gt: np.ndarray, pred: np.ndarray, save_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 2
    rows = -(-gt.shape[1] // columns)
    fig, axs = plt.subplots(rows, columns, figsize=(16, 1.5 * rows))
    for dim, ax in enumerate(axs.ravel()):
        if dim >= gt.shape[1]:
            ax.axis("off")
            continue
        ax.plot(gt[:, dim], label="Ground Truth", color="blue", linewidth=1.5)
        ax.plot(pred[:, dim], label="FM Decode", color="red", linestyle="--", linewidth=1.5)
        ax.set_title(f"Dimension {dim + 1}")
        ax.grid(True, linestyle="--", alpha=0.7)
    axs.ravel()[0].legend(loc="upper right")
    plt.tight_layout()
    plt.suptitle(title, fontsize=16, y=1.02)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    config = PreTrainedConfig.from_pretrained(args.ckpt_path)
    config.device, config.attn_implementation = None, "sdpa"
    policy = SageVLAA2Policy.from_pretrained(args.ckpt_path, config=config).to(device).eval()
    print(policy)

    # The training pipeline itself; probabilities that would drop the text are left as trained.
    dataset_config = SageVLAA2DatasetConfig(repo_id=".", action_mode=args.action_mode, pad_keys=tuple(args.pad_keys))
    dataset_config.configure_for_policy(config)
    info = load_json(args.dataset_root / "meta" / "info.json")
    schema = get_schema(info["robot_type"])
    base = LeRobotDataset(".", root=args.dataset_root, delta_timestamps=resolve_delta_timestamps(config, type("M", (), info)))
    stats = load_json(args.stats_path) if args.stats_path else load_json(args.ckpt_path / "stats.json")[info["robot_type"]]
    base.meta.stats.update(cast_stats_to_numpy(stats))
    dataset = dataset_config.wrap_datasets([TransformedLeRobotDataset.from_base(base, dataset_config.data_transforms.inputs)])
    *pre_transforms, processor = dataset.datasets[0]._transform.transforms

    action_keys = schema.feature_mapping[ACTION]
    stats = {k: np.concatenate([np.atleast_1d(base.meta.stats[key][k]) for key in action_keys]) for k in ("mean", "std")}
    unnormalize = UnNormalizeTransformFn(selected_keys=[ACTION], mode=dataset_config.norm_mode, norm_stats={ACTION: stats})
    action_dim = len(schema.action_mask)
    state_keys = schema.feature_mapping[OBS_STATE]

    def to_raw(chunk: torch.Tensor) -> torch.Tensor:
        """Reordered/padded 32-dim chunk -> the dataset's raw action layout, unnormalized."""
        restored = chunk.new_zeros((*chunk.shape[:-1], action_dim))
        for src_start, src_end, dst_start, dst_end in schema.action_reorder or [(0, action_dim, 0, action_dim)]:
            restored[..., src_start:src_end] = chunk[..., dst_start:dst_end]
        return unnormalize({ACTION: restored})[ACTION]

    from_ids = np.asarray(base.meta.episodes["dataset_from_index"]).tolist()
    to_ids = np.asarray(base.meta.episodes["dataset_to_index"]).tolist()
    (args.out_dir / "plots").mkdir(parents=True, exist_ok=True)
    mse, elapsed, num_chunks = [], 0.0, 0
    for episode in range(min(len(from_ids), args.num_episodes)):
        indices = list(range(from_ids[episode], to_ids[episode], config.chunk_size))
        if args.max_samples_per_episode > 0:
            indices = indices[: args.max_samples_per_episode]
        gt_list, pred_list = [], []
        for index in indices:
            raw = LeRobotDataset.__getitem__(base, index)
            for transform in pre_transforms:
                raw = transform(raw)
            model_input = processor.build_inference(
                raw, history=dataset.hist_slots_for_frame(0, index), inference_order=args.inference_order,
                generate=tuple(args.generate),
            )
            batch = {key: value.to(device) for key, value in _multimodal_collate([model_input]).items()}
            torch.cuda.synchronize()
            start = time.perf_counter()
            actions, future_tokens, language_ids = policy.model.sample_actions(
                batch, inference_order=args.inference_order, return_future_tokens=True, return_subtask_ids=True
            )
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            num_chunks += 1
            if language_ids is not None:
                print(f"frame {index}: {policy.model.decode_subtasks(language_ids)[0]!r}")
            if future_tokens:
                from PIL import Image

                for camera, image in policy.model.decode_future_images(future_tokens).items():
                    frame = (image[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    Image.fromarray(frame).save(args.out_dir / f"future_ep{episode}_frame{index}_cam{camera}.png")

            steps = min(config.chunk_size, to_ids[episode] - index)
            predicted = to_raw(actions[0, :steps].float().cpu())
            target = to_raw(raw[ACTION][:steps].float())
            if args.action_mode == "delta":
                frame = LeRobotDataset.__getitem__(base, index)
                state = torch.cat([torch.as_tensor(frame[key]).float().reshape(-1) for key in state_keys])[:action_dim]
                offset = torch.where(schema.action_mask, state, torch.zeros_like(state))
                predicted, target = predicted + offset, target + offset
            pred_list.append(predicted)
            gt_list.append(target)
        gt, pred = torch.cat(gt_list).numpy(), torch.cat(pred_list).numpy()
        mse.append(float(np.mean((gt - pred) ** 2)))
        np.savez(args.out_dir / f"actions_ep{episode:03d}.npz", ground_truth=gt, prediction=pred)
        save_episode_plot(gt, pred, args.out_dir / "plots" / f"sagevla_a2_open_loop_ep{episode}.jpg",
                          f"Ground Truth vs Prediction (SageVLA-A2) ep{episode}")
        print(f"episode {episode}: MSE {mse[-1]:.5f}")

    metrics = {
        "ckpt_path": str(args.ckpt_path), "dataset_root": str(args.dataset_root), "num_chunks": num_chunks,
        "MSE": mse, "Average_MSE": float(np.mean(mse)) if mse else None,
        "seconds_per_chunk": elapsed / max(num_chunks, 1),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nAverage MSE: {metrics['Average_MSE']} | {metrics['seconds_per_chunk'] * 1e3:.0f} ms per chunk")
    print(f"Results saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
