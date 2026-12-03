#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeepSpeed ZeRO2 setup for ``lerobot_train`` (the DDP path needs none of this).

DeepSpeed keeps BF16 working weights with FP32 master parameters, gradients and optimizer states; the
optimizer is AdamW or the ZeRO2 Muon adapter of ``lerobot.optim.deepspeed_muon``.
"""

from __future__ import annotations

import logging

import torch
from accelerate import Accelerator
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.optim.optimizers import AdamWConfig, MuonAdamWConfig
from lerobot.policies.pretrained import PreTrainedPolicy


def validate_deepspeed(cfg: TrainPipelineConfig, accelerator: Accelerator) -> None:
    """Reject DeepSpeed configurations the training loop does not support, before building the policy."""
    deepspeed_config = accelerator.state.deepspeed_plugin.deepspeed_config
    bf16 = deepspeed_config.get("bf16", {})
    if deepspeed_config.get("zero_optimization", {}).get("stage") != 2:
        raise ValueError("lerobot_train supports DeepSpeed ZeRO stage 2 only")
    if not bf16.get("enabled") or bf16.get("bf16_master_weights_and_grads") or bf16.get("bf16_optimizer_states"):
        raise ValueError("DeepSpeed requires bf16.enabled with FP32 master parameters and optimizer states")
    if "optimizer" in deepspeed_config or "scheduler" in deepspeed_config:
        raise ValueError("DeepSpeed must use the policy optimizer and scheduler, not JSON definitions")
    if accelerator.gradient_accumulation_steps != 1:
        raise ValueError("The training loop requires DeepSpeed gradient_accumulation_steps=1")
    if isinstance(cfg.optimizer, MuonAdamWConfig):
        from lerobot.optim.deepspeed_muon import validate_deepspeed_muon

        if cfg.policy.dtype != "bfloat16":
            raise ValueError("DeepSpeed Muon requires policy.dtype=bfloat16")
        validate_deepspeed_muon(cfg.optimizer, deepspeed_config, parameter_order=cfg.deepspeed_muon_parameter_order)
    elif not isinstance(cfg.optimizer, AdamWConfig):
        raise ValueError(f"DeepSpeed supports AdamW or Muon, got {type(cfg.optimizer).__name__}")


def make_deepspeed_optimizer_and_scheduler(
    cfg: TrainPipelineConfig, policy: PreTrainedPolicy, accelerator: Accelerator
) -> tuple[Optimizer, LRScheduler | None]:
    if not isinstance(cfg.optimizer, MuonAdamWConfig):
        return make_optimizer_and_scheduler(cfg, policy)
    from lerobot.optim.deepspeed_muon import make_deepspeed_muon_optimizer

    optimizer = make_deepspeed_muon_optimizer(
        policy, cfg.optimizer, accelerator.num_processes, parameter_order=cfg.deepspeed_muon_parameter_order
    )
    lr_scheduler = cfg.scheduler.build(optimizer, cfg.steps) if cfg.scheduler is not None else None
    return optimizer, lr_scheduler


def prepare_deepspeed(
    cfg: TrainPipelineConfig, policy: PreTrainedPolicy, optimizer: Optimizer, lr_scheduler: LRScheduler | None,
    accelerator: Accelerator,
) -> tuple[torch.nn.Module, Optimizer, LRScheduler | None]:
    """``accelerator.prepare`` for DeepSpeed; the dataloader is never prepared (it samples per rank itself)."""
    # DeepSpeed normally infers these from a prepared dataloader.
    deepspeed_config = accelerator.state.deepspeed_plugin.deepspeed_config
    deepspeed_config["train_micro_batch_size_per_gpu"] = cfg.batch_size
    deepspeed_config["train_batch_size"] = cfg.batch_size * accelerator.num_processes
    deepspeed_config["gradient_clipping"] = float(cfg.optimizer.grad_clip_norm)
    zero_config = deepspeed_config["zero_optimization"]
    # Size "auto" communication buckets from the text hidden dimension.
    hidden_size = int(policy.model.qwen.config.text_config.hidden_size)
    for key in ("reduce_bucket_size", "allgather_bucket_size"):
        if zero_config.get(key) in (None, "auto"):
            zero_config[key] = hidden_size * hidden_size

    policy, optimizer, lr_scheduler = accelerator.prepare(policy, optimizer, lr_scheduler)
    if isinstance(cfg.optimizer, MuonAdamWConfig):
        from lerobot.optim.deepspeed_muon import configure_deepspeed_muon

        configure_deepspeed_muon(policy)
    mixed = [name for name, p in policy.named_parameters() if p.requires_grad and p.dtype != torch.bfloat16]
    if mixed:
        raise RuntimeError(f"DeepSpeed BF16 initialization left non-BF16 trainable parameters, e.g. {mixed[:5]}")
    if accelerator.is_main_process:
        logging.info("DeepSpeed ZeRO-2 ready: %s", zero_config)
    return policy, optimizer, lr_scheduler

