"""FP32-state Muon/AdamW on DeepSpeed 0.19.5 ZeRO2.

Native DeepSpeed retains complete matrices at their ZeRO2 consumers. Adapt only
that engine instance to clip raw FP32 gradients before standard PyTorch NS5 and
use match_rms_adamw scaling. No global DeepSpeed/PyTorch monkey patches, model
hooks, compile, or dependency installation are needed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer

from lerobot.optim.optimizers import MuonAdamWConfig

_RECIPE_KEY = "lerobot_zero2_muon_recipe"
_RECIPE_VERSION = "fp32_raw_clip_torch_ns5_rms_v1"
# Grad-norm groups: the action expert and its suffix projections; everything else (Qwen, the
# context markers, the learned state token's projection) counts as the VLM
_EXPERT_PREFIXES = ("model.action_", "model.state_proj.")


def validate_deepspeed_muon(
    config: MuonAdamWConfig,
    deepspeed_config: dict[str, Any],
    *,
    parameter_order: str = "balanced",
) -> None:
    """Reject unsupported variants before allocating the policy."""
    if not isinstance(config, MuonAdamWConfig):
        raise TypeError("DeepSpeed Muon requires MuonAdamWConfig")
    zero = deepspeed_config.get("zero_optimization", {})
    bf16 = deepspeed_config.get("bf16", {})
    if zero.get("stage") != 2:
        raise ValueError("DeepSpeed Muon currently requires ZeRO stage 2")
    if (
        not bf16.get("enabled")
        or bf16.get("bf16_master_weights_and_grads")
        or bf16.get("bf16_optimizer_states")
    ):
        raise ValueError("DeepSpeed Muon requires BF16 compute with FP32 masters/optimizer states")
    if deepspeed_config.get("data_types", {}).get("grad_accum_dtype") != "fp32":
        raise ValueError("DeepSpeed Muon requires data_types.grad_accum_dtype=fp32")
    if any(
        (zero.get(key) or {}).get("device", "none") != "none"
        for key in ("offload_optimizer", "offload_param")
    ):
        raise ValueError("DeepSpeed Muon CPU/NVMe offload is not supported")
    if zero.get("elastic_checkpoint") or deepspeed_config.get("elasticity"):
        raise ValueError("DeepSpeed Muon resume requires the original world size and matrix layout")
    if not zero.get("load_from_fp32_weights", True):
        raise ValueError("DeepSpeed Muon resume requires load_from_fp32_weights=true")
    if "optimizer" in deepspeed_config:
        raise ValueError("DeepSpeed Muon must use the policy optimizer, not a JSON optimizer")
    if not config.nesterov or config.ns_steps != 5 or config.adjust_lr_fn != "match_rms_adamw":
        raise ValueError("DeepSpeed Muon requires Nesterov, ns_steps=5, adjust_lr_fn=match_rms_adamw")
    if parameter_order not in {"shape", "balanced"}:
        raise ValueError("deepspeed_muon_parameter_order must be shape or balanced")
    _native_muon_class()


def _native_muon_class() -> type[Optimizer]:
    import deepspeed
    from packaging.version import Version

    # These private partition/checkpoint APIs are tested against this version.
    if Version(deepspeed.__version__).base_version != "0.19.5":
        raise RuntimeError(f"DeepSpeed Muon requires tested DeepSpeed 0.19.5; got {deepspeed.__version__}")
    from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

    return MuonWithAuxAdam


def make_deepspeed_muon_optimizer(
    policy: nn.Module,
    config: MuonAdamWConfig,
    world_size: int,
    *,
    parameter_order: str = "balanced",
) -> Optimizer:
    from lerobot.optim.muon import split_qwen_muon_params

    native_class = _native_muon_class()
    route = split_qwen_muon_params(policy)
    if not route.muon or not route.adamw:
        raise ValueError("DeepSpeed Muon requires both hidden matrices and auxiliary AdamW parameters")
    for parameter in route.muon_params:
        parameter.use_muon = True
    for parameter in route.adamw_params:
        parameter.use_muon = False
    optimizer = native_class(
        [
            {
                "params": list(route.muon_params),
                "use_muon": True,
                "lr": config.lr,
                "momentum": config.momentum,
                "weight_decay": config.weight_decay,
                "ns_method": "standard",
            },
            {
                "params": list(route.adamw_params),
                "use_muon": False,
                "lr": config.adamw_lr,
                "betas": config.adamw_betas,
                "eps": config.adamw_eps,
                "weight_decay": config.adamw_weight_decay,
            },
        ]
    )
    if parameter_order == "balanced":
        from lerobot.optim._deepspeed_muon_order import balanced_matrix_order

        optimizer.param_groups[0]["params"] = balanced_matrix_order(
            optimizer.param_groups[0]["params"], world_size
        )
    names = {id(p): name for name, p in policy.named_parameters()}
    for name, parameter in policy.named_parameters():
        parameter.lerobot_grad_group = int(name.startswith(_EXPERT_PREFIXES))
    layout = [[(names[id(p)], list(p.shape)) for p in g["params"]] for g in optimizer.param_groups]
    optimizer.param_groups[0][_RECIPE_KEY] = {
        "version": _RECIPE_VERSION,
        "world_size": world_size,
        "order": parameter_order,
        "layout_sha256": hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest(),
    }
    optimizer._lerobot_zero2_muon = True
    logging.info(
        "DeepSpeed Muon: %d matrices/%d parameters; AdamW %d tensors/%d parameters; order=%s",
        len(route.muon),
        sum(p.numel() for p in route.muon_params),
        len(route.adamw),
        sum(p.numel() for p in route.adamw_params),
        parameter_order,
    )
    return optimizer


def muon_update(gradient: torch.Tensor, momentum: torch.Tensor, beta: float) -> torch.Tensor:
    """Same arithmetic/order as torch.optim.Muon with match_rms_adamw."""
    from torch.optim._muon import _zeropower_via_newtonschulz

    if gradient.ndim != 2 or momentum.dtype != torch.float32:
        raise RuntimeError("Muon requires a complete 2D gradient and FP32 momentum")
    gradient = gradient.float()
    momentum.lerp_(gradient, 1 - beta)
    update = gradient.lerp(momentum, beta)
    update = _zeropower_via_newtonschulz(update, (3.4445, -4.775, 2.0315), 5, 1e-7)
    return update.float().mul(0.2 * math.sqrt(max(gradient.shape)))


@torch.no_grad()
def _prepare_raw_clip(zero: Any) -> None:
    if zero._lerobot_raw_clip_ready:
        return
    if float(zero.loss_scale) != 1.0:
        raise RuntimeError("DeepSpeed Muon supports unscaled BF16 gradients only")
    squared, gradients = ([], []), {}  # squared norms of the VLM / action-expert gradients
    for index, parameters in enumerate(zero.params_in_partition):
        remaining = int(zero.partition_size[index])
        for position, parameter in enumerate(parameters):
            offset = int(zero.first_offset[index]) if position == 0 else 0
            count = min(parameter.numel() - offset, remaining)
            gradient = zero.get_param_gradient_attribute(parameter)
            if gradient is not None:
                gradient = gradient.float()
                if count > 0:
                    owned = gradient.reshape(-1).narrow(0, offset, count)
                    squared[parameter.lerobot_grad_group].append(torch.linalg.vector_norm(owned).square())
                gradients[id(parameter)] = gradient
            remaining -= count
    zero_norm = torch.zeros((), device=zero.single_partition_of_fp32_groups[0].device)
    total = torch.stack([torch.stack(group).sum() if group else zero_norm for group in squared])
    dist.all_reduce(total, group=zero.dp_process_group)
    zero._lerobot_module_grad_norms = total.sqrt()
    norm = total.sum().sqrt()
    if float(zero.clip_grad) > 0 and gradients:
        coefficient = (float(zero.clip_grad) / (norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_(list(gradients.values()), coefficient)
    zero._lerobot_clipped_gradients = gradients
    zero._lerobot_raw_grad_norm = norm
    zero._lerobot_raw_clip_ready = True


@torch.no_grad()
def _flat_partition(
    zero: Any,
    tensor_list: list[torch.Tensor],
    first_offset: int,
    partition_size: int,
    dtype: torch.dtype,
    device: torch.device,
    param_group_idx: int,
    return_tensor_list: bool = False,
) -> torch.Tensor | list[torch.Tensor]:
    """Native ZeRO2 slicing/padding with full-matrix, pre-clipped Muon updates.

    The partition geometry follows DeepSpeed 0.19.5 stage_1_and_2.py
    (Copyright Microsoft / DeepSpeed Team, Apache-2.0).
    """
    _prepare_raw_clip(zero)
    gradients = [zero._lerobot_clipped_gradients.get(id(p)) for p in tensor_list]
    gradients = [
        g if g is not None else torch.zeros_like(p, dtype=torch.float32)
        for p, g in zip(tensor_list, gradients, strict=True)
    ]
    if not zero.optimizer.param_groups[param_group_idx]["use_muon"]:
        zero.all_grad_tensors[param_group_idx] = gradients
        return zero._lerobot_original_flat(
            tensor_list, first_offset, partition_size, dtype, device, param_group_idx, return_tensor_list
        )
    flat_master = zero.optimizer.param_groups[param_group_idx]["params"][0]
    state = zero.optimizer.state[flat_master]
    total_size = sum(p.numel() for p in tensor_list)
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros(total_size, dtype=torch.float32, device=device)
    momentum = state["momentum_buffer"]
    if momentum.dtype != torch.float32 or momentum.numel() != total_size:
        raise RuntimeError("Muon checkpoint momentum does not match this rank's complete matrices")
    pieces, current_size, buffer_offset = [], 0, 0
    for position, (parameter, gradient) in enumerate(zip(tensor_list, gradients, strict=True)):
        buffer = momentum.narrow(0, buffer_offset, parameter.numel()).view_as(parameter)
        update = muon_update(gradient, buffer, zero.optimizer.param_groups[param_group_idx]["momentum"])
        offset = int(first_offset) if position == 0 else 0
        count = min(parameter.numel() - offset, int(partition_size) - current_size)
        pieces.append(update.contiguous().view(-1).narrow(0, offset, count))
        current_size += count
        buffer_offset += parameter.numel()
    if current_size < partition_size:
        pieces.append(torch.zeros(int(partition_size) - current_size, dtype=dtype, device=device))
    return pieces if return_tensor_list else zero.flatten(pieces)


def verify_deepspeed_muon_state(zero: Any, *, require_moments: bool = True) -> dict[str, int]:
    for master in zero.single_partition_of_fp32_groups:
        if master.dtype != torch.float32 or master.device.type != "cuda":
            raise RuntimeError("DeepSpeed Muon requires GPU FP32 master partitions")
    counts = dict.fromkeys(("momentum_buffer", "exp_avg", "exp_avg_sq"), 0)
    for state in zero.optimizer.state.values():
        for key in counts:
            if key in state:
                if state[key].dtype != torch.float32 or state[key].device.type != "cuda":
                    raise RuntimeError(f"DeepSpeed Muon requires GPU FP32 {key}")
                counts[key] += 1
    if require_moments and not all(counts.values()):
        raise RuntimeError(f"DeepSpeed Muon missing optimizer states: {counts}")
    return counts


def configure_deepspeed_muon(engine: Any) -> None:
    """Bind the adapter to one prepared engine before backward or resume."""
    from deepspeed.checkpoint.constants import BASE_OPTIMIZER_STATE

    zero = engine.optimizer
    if getattr(zero, "_lerobot_muon_configured", False):
        return
    if not getattr(zero.optimizer, "_lerobot_zero2_muon", False) or engine.zero_optimization_stage() != 2:
        raise RuntimeError("Expected a policy Muon optimizer inside a ZeRO2 engine")
    recipe = dict(zero.optimizer.param_groups[0][_RECIPE_KEY])
    verify_deepspeed_muon_state(zero, require_moments=False)
    zero._lerobot_raw_clip_ready = False
    zero._lerobot_clipped_gradients = {}
    zero._lerobot_original_flat = zero.get_flat_partition
    original_step, original_load = zero.step, zero.load_state_dict

    def scaled_norm(self, *args, **kwargs):
        if not self._lerobot_raw_clip_ready:
            raise RuntimeError("Raw Muon gradients were not prepared before gradient norm calculation")
        return self._lerobot_raw_grad_norm

    def step(self, *args, **kwargs):
        if not self._lerobot_raw_clip_ready:
            raise RuntimeError("Raw Muon gradients were not clipped before the optimizer step")
        clip = self.clip_grad
        try:
            self.clip_grad = 0.0  # Already clipped before momentum/NS.
            return original_step(*args, **kwargs)
        finally:
            self.clip_grad = clip
            self._lerobot_raw_clip_ready = False
            self._lerobot_clipped_gradients = {}

    def load(self, state_dict_list, *args, **kwargs):
        if kwargs.get("checkpoint_folder"):
            raise ValueError("DeepSpeed Muon does not support universal/elastic checkpoint conversion")
        if len(state_dict_list) != recipe["world_size"]:
            raise ValueError("DeepSpeed Muon resume requires the original world size")
        rank = dist.get_rank(group=self.dp_process_group)
        if state_dict_list[rank] is None:
            raise ValueError("DeepSpeed Muon checkpoint is missing this rank's optimizer shard")
        for shard in state_dict_list:
            # Rigid ZeRO2 loading reads this rank only; other slots are None.
            if shard is None:
                continue
            saved = shard.get(BASE_OPTIMIZER_STATE, {})
            groups = saved.get("param_groups", []) if isinstance(saved, dict) else []
            if not groups or groups[0].get(_RECIPE_KEY) != recipe:
                raise ValueError("DeepSpeed Muon checkpoint recipe/matrix order differs from this run")
        result = original_load(state_dict_list, *args, **kwargs)
        verify_deepspeed_muon_state(self)
        return result

    zero.get_flat_partition = MethodType(_flat_partition, zero)
    zero.scaled_global_norm = MethodType(scaled_norm, zero)
    zero.step = MethodType(step, zero)
    zero.load_state_dict = MethodType(load, zero)
    zero._lerobot_muon_configured = True
