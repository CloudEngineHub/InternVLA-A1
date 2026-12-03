"""Normalization stats for end-effector (UMI / DROID) datasets in the training representation (rot6d, end-effector-frame delta).

The generic compute_norm_stats_* scripts subtract action - state elementwise in the stored layout,
which is not what hy_umi / fastumi / HiFi-UMI train on. This script reads each root's parquet with
pyarrow and runs the same transforms the training pipeline runs, hydrated from the schema:

    QuatToRot6dTransformFn      xyzw quaternions / xyz euler -> rot6d (hy_umi [16] -> [20], DROID [7] -> [10])
    CanonicalizeEEFTransformFn  canonical arm order, end-effector frame and gripper sign
    DeltaActionTransformFn      (delta mode) pose9 of action[t+k] in the EEF frame of state[t]

Action chunks follow the policy's action_delta_indices = range(chunk_size), clamped to the
episode's last frame like LeRobotDataset._get_query_indices. Anchor frames are taken every
``--stride`` frames; frames flagged invalid (hy_umi ``pose_valid``, HiFi-UMI ``valid.frame``, DROID's
failed episodes, which training skips via target_frame_flag_key=is_episode_successful) are skipped as anchors.

Output: $HF_LEROBOT_HOME/stats/<robot_type>/<action_mode>/stats.json with min/max/mean/std/count/q01/q99
for each of the schema's state/action keys, the file use_external_stats loads.

Examples:
    python util_scripts/compute_eef_stats.py --robot_type hy_umi --roots "hy_umi/lerobot_v3/table_*"
    python util_scripts/compute_eef_stats.py --robot_type fastumi-dual --roots "fastumi/fastumi-dual/*"
    python util_scripts/compute_eef_stats.py --robot_type fastumi-single --roots "fastumi/fastumi-single/*"
    python util_scripts/compute_eef_stats.py --robot_type simpleai_umi_4.0 --roots "HiFi-UMI/chunk-*/part-*"
    python util_scripts/compute_eef_stats.py --robot_type franka_droid_eef --roots droid --stride 10
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pa_ds
import torch

from lerobot.dataset_schemas import get_schema
from lerobot.transforms.core import CanonicalizeEEFTransformFn, DeltaActionTransformFn, QuatToRot6dTransformFn
from lerobot.utils.constants import HF_LEROBOT_HOME

VALID_COLUMNS = ("pose_valid", "valid.frame", "is_episode_successful")


def read_table(root: Path, keys: list[str]) -> dict[str, np.ndarray]:
    dataset = pa_ds.dataset(root / "data", format="parquet")
    valid_columns = [c for c in VALID_COLUMNS if c in dataset.schema.names]
    table = dataset.to_table(columns=[*keys, "episode_index", *valid_columns])
    data = {}
    for key in keys:  # [N, D]; a scalar column (e.g. DROID's gripper) becomes [N, 1]
        column = table.column(key).combine_chunks()
        nested = pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type)
        values = column.flatten() if nested else column
        data[key] = values.to_numpy().reshape(len(table), -1)
    data["valid"] = np.ones(len(table), dtype=bool)
    for column in valid_columns:
        data["valid"] &= table.column(column).to_numpy(zero_copy_only=False)
    data["episode_index"] = table.column("episode_index").to_numpy()
    return data


class Accumulator:
    def __init__(self, sample_size: int, seed: int):
        self.sum = self.sumsq = self.min = self.max = None
        self.count = 0
        self.samples = []
        self.sample_size = sample_size
        self.rng = np.random.default_rng(seed)

    def update(self, values: torch.Tensor) -> None:
        values = values.reshape(-1, values.shape[-1]).double()
        batch_sum, batch_sumsq = values.sum(0), (values * values).sum(0)
        batch_min, batch_max = values.min(0).values, values.max(0).values
        if self.sum is None:
            self.sum, self.sumsq, self.min, self.max = batch_sum, batch_sumsq, batch_min, batch_max
        else:
            self.sum += batch_sum
            self.sumsq += batch_sumsq
            self.min = torch.minimum(self.min, batch_min)
            self.max = torch.maximum(self.max, batch_max)
        self.count += len(values)
        take = self.rng.choice(len(values), size=min(self.sample_size, len(values)), replace=False)
        self.samples.append(values[take].float().numpy())

    def payload(self) -> dict:
        return {
            "sum": self.sum.numpy(), "sumsq": self.sumsq.numpy(), "min": self.min.numpy(),
            "max": self.max.numpy(), "count": self.count, "samples": np.concatenate(self.samples),
        }


def table_stats(
    root: Path, robot_type: str, action_mode: str, chunk_size: int, stride: int, batch: int, seed: int
) -> dict:
    torch.set_num_threads(4)
    dataset = SimpleNamespace(meta=SimpleNamespace(robot_type=robot_type))
    to_rot6d = QuatToRot6dTransformFn().hydrate(dataset)
    canonicalize = CanonicalizeEEFTransformFn().hydrate(dataset)
    delta = DeltaActionTransformFn().hydrate(dataset)
    schema = get_schema(robot_type)
    state_keys, action_keys = schema.get_state_keys(), schema.get_action_keys()

    data = read_table(root, state_keys + action_keys)
    frames = canonicalize(to_rot6d({key: torch.tensor(data[key]) for key in state_keys + action_keys}))
    episode = data["episode_index"]
    stops = np.flatnonzero(np.diff(episode, append=episode[-1] + 1)) + 1
    episode_stop = np.repeat(stops, np.diff(stops, prepend=0))
    anchors = np.arange(0, len(episode), stride)
    anchors = anchors[data["valid"][anchors]]

    accumulators = {key: Accumulator(sample_size=2000, seed=seed) for key in state_keys + action_keys}
    offsets = np.arange(chunk_size)
    for begin in range(0, len(anchors), batch):
        rows = anchors[begin:begin + batch]
        chunk_rows = np.minimum(rows[None, :] + offsets[:, None], episode_stop[rows][None, :] - 1)
        # action is [T, B, D] so the transform's state[None] broadcasts exactly as on one sample
        sample = {key: frames[key][rows] for key in state_keys}
        sample |= {key: frames[key][torch.from_numpy(chunk_rows)] for key in action_keys}
        if action_mode == "delta":
            sample = delta(sample)
        for key, accumulator in accumulators.items():
            accumulator.update(sample[key])
    return {key: acc.payload() for key, acc in accumulators.items()}


def merge(payloads: list[dict]) -> dict:
    stats = {}
    for key in payloads[0]:
        parts = [p[key] for p in payloads]
        count = sum(p["count"] for p in parts)
        mean = sum(p["sum"] for p in parts) / count
        var = np.maximum(sum(p["sumsq"] for p in parts) / count - mean**2, 0.0)
        samples = np.concatenate([p["samples"] for p in parts])
        stats[key] = {
            "min": np.min([p["min"] for p in parts], axis=0).tolist(),
            "max": np.max([p["max"] for p in parts], axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "count": [int(count)],
            "q01": np.quantile(samples, 0.01, axis=0).tolist(),
            "q99": np.quantile(samples, 0.99, axis=0).tolist(),
        }
    return stats


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--robot_type", required=True, help="schema robot_type, e.g. hy_umi")
    parser.add_argument("--roots", nargs="+", required=True, help="root globs relative to $HF_LEROBOT_HOME")
    parser.add_argument("--action_mode", choices=["abs", "delta"], default="delta")
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=5, help="anchor every N-th frame")
    parser.add_argument("--batch", type=int, default=20000, help="anchors per transform call")
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    roots = [p for pattern in args.roots for p in HF_LEROBOT_HOME.glob(pattern)]
    tables = sorted(p for p in roots if (p / "meta" / "info.json").exists())
    print(f"[{args.robot_type} stats] {len(tables)} roots under {args.roots}", flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.num_workers, mp_context=ctx) as pool:
        futures = [
            pool.submit(table_stats, t, args.robot_type, args.action_mode, args.chunk_size, args.stride,
                        args.batch, seed)
            for seed, t in enumerate(tables)
        ]
        payloads = []
        for table, future in zip(tables, futures):
            payloads.append(future.result())
            print(f"[{args.robot_type} stats] {table} done", flush=True)

    stats = merge(payloads)
    output = args.output or HF_LEROBOT_HOME / "stats" / args.robot_type / args.action_mode / "stats.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(stats, indent=4))
    print(f"[{args.robot_type} stats] wrote {output}")
    for key in stats:
        print(key, "mean", np.round(stats[key]["mean"], 4).tolist())
        print(key, "std ", np.round(stats[key]["std"], 4).tolist())


if __name__ == "__main__":
    main()
