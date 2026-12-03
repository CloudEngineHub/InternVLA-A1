"""Deterministic matrix ordering for ZeRO2's contiguous parameter partitions."""

import math
import random
from collections.abc import Sequence

from torch import nn


def _flops(parameter: nn.Parameter) -> int:
    n, m = sorted(parameter.shape)
    return 5 * (4 * n * n * m + 2 * n**3)


def _estimate(parameters: Sequence[nn.Parameter], world_size: int) -> float:
    partition = math.ceil(sum(p.numel() for p in parameters) / (2 * world_size)) * 2
    costs = [0] * world_size
    offset = 0
    for parameter in parameters:
        # A launch-cost heuristic, not a measured hardware performance model.
        cost = _flops(parameter) + 150_000_000_000
        for rank in range(
            offset // partition, min(world_size, (offset + parameter.numel() - 1) // partition + 1)
        ):
            costs[rank] += cost
        offset += parameter.numel()
    return max(costs) + 0.02 * sum(costs)


def balanced_matrix_order(parameters: Sequence[nn.Parameter], world_size: int) -> list[nn.Parameter]:
    """Reproduce the measured 4B layout without consuming training RNG state."""
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    parameters = list(parameters)
    if any(parameter.ndim != 2 for parameter in parameters):
        raise ValueError("Muon matrix ordering requires two-dimensional parameters")
    if len(parameters) < world_size * 2:
        return parameters
    best, best_score = parameters, _estimate(parameters, world_size)
    target_size = sum(p.numel() for p in parameters) / world_size
    target_cost = sum(_flops(p) + 150_000_000_000 for p in parameters) / world_size
    rng = random.Random(42)
    for weight in (0.5, 1.0, 2.0, 4.0, 8.0):
        bins = [[] for _ in range(world_size)]
        sizes, costs = [0] * world_size, [0] * world_size
        for parameter in sorted(parameters, key=lambda p: _flops(p) + 150_000_000_000, reverse=True):
            size, cost = parameter.numel(), _flops(parameter) + 150_000_000_000
            rank = min(
                range(world_size),
                key=lambda r: (
                    ((costs[r] + cost) / target_cost) ** 2 + weight * ((sizes[r] + size) / target_size) ** 2
                ),
            )
            bins[rank].append(parameter)
            sizes[rank] += size
            costs[rank] += cost
        for within in ("descending", "cheap_edges", "original"):
            ordered = []
            for group in bins:
                if within == "descending":
                    group = sorted(group, key=_flops, reverse=True)
                elif within == "cheap_edges":
                    ascending = sorted(group, key=_flops)
                    group = ascending[::2] + ascending[1::2][::-1]
                ordered.append(group)
            for trial in range(24):
                ranks = list(range(world_size))
                if trial:
                    rng.shuffle(ranks)
                candidate = [p for r in ranks for p in ordered[r]]
                score = _estimate(candidate, world_size)
                if score < best_score:
                    best, best_score = candidate, score
    if len(best) != len(parameters) or {id(p) for p in best} != {id(p) for p in parameters}:
        raise RuntimeError("Muon matrix ordering lost or duplicated parameters")
    return best
