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

"""Muon for the transformer matrices of a Qwen3.5 policy, AdamW for everything else.

``HybridMuonAdamW`` is the single-process / DDP optimizer (public ``torch.optim.Muon`` + ``AdamW``);
``lerobot.optim.deepspeed_muon`` runs the same split under DeepSpeed ZeRO2.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

_MUON_GROUP_MARKER = "optimizer_type"
_MUON = "muon"
_ADAMW = "adamw"

NamedParameter = tuple[str, nn.Parameter]

# Muon covers the 2-D ``nn.Linear`` weights inside these block stacks (registered paths include Qwen's inner
# model); embeddings, norms, biases, output heads and the action/state/time projections go to AdamW.
_MUON_BLOCKS = {
    ("qwen", "model", "visual", "blocks"): "Qwen3_5VisionBlock",
    ("qwen", "model", "language_model", "layers"): "Qwen3_5DecoderLayer",
    ("action_expert", "layers"): "Qwen3_5DecoderLayer",
}


@dataclass(frozen=True)
class MuonParamGroups:
    """A complete, disjoint partition of the policy's trainable parameters, as ``(name, parameter)`` pairs."""

    muon: tuple[NamedParameter, ...]
    adamw: tuple[NamedParameter, ...]

    @property
    def muon_params(self) -> tuple[nn.Parameter, ...]:
        return tuple(param for _, param in self.muon)

    @property
    def adamw_params(self) -> tuple[nn.Parameter, ...]:
        return tuple(param for _, param in self.adamw)


def _in_block_stack(name: str) -> bool:
    components = tuple(name.split("."))
    return any(
        components[index : index + len(path)] == path
        for path in _MUON_BLOCKS
        for index in range(len(components) - len(path) + 1)
    )


def split_qwen_muon_params(model: nn.Module) -> MuonParamGroups:
    """Partition all trainable parameters between Muon and AdamW (frozen parameters are omitted)."""
    block_classes = set(_MUON_BLOCKS.values())
    muon_ids: set[int] = set()
    for block_name, block in model.named_modules(remove_duplicate=False):
        if block.__class__.__name__ not in block_classes or not _in_block_stack(block_name):
            continue
        for module in block.modules():
            if isinstance(module, nn.Linear) and module.weight.ndim == 2:
                muon_ids.add(id(module.weight))
    # AdamW wins if a parameter has any excluded alias (tied embeddings / lm_head).
    for name, param in model.named_parameters(remove_duplicate=False):
        if "embed" in name.lower() or "lm_head" in name.lower():
            muon_ids.discard(id(param))

    muon, adamw = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (muon if id(param) in muon_ids else adamw).append((name, param))
    if not muon or not adamw:
        raise ValueError("Muon needs trainable transformer matrices and at least one AdamW parameter")
    return MuonParamGroups(muon=tuple(muon), adamw=tuple(adamw))


class HybridMuonAdamW(Optimizer):
    """One standard optimizer backed by public PyTorch Muon and AdamW.

    ``param_groups`` and ``state`` are shared by the two internal optimizers, so the inherited
    ``state_dict()`` is the usual flat one.  Group dictionaries carry ``optimizer_type`` (``"muon"`` or
    ``"adamw"``) so loading reconnects them to their update implementation.
    """

    def __init__(
        self,
        muon_param_groups: Iterable[Any],
        adamw_param_groups: Iterable[Any],
        *,
        muon_lr: float,
        adamw_lr: float,
        muon_weight_decay: float = 0.1,
        adamw_weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = "match_rms_adamw",
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        self._muon_optimizer = torch.optim.Muon(
            self._materialize_groups(muon_param_groups, _MUON),
            lr=muon_lr, weight_decay=muon_weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        self._adamw_optimizer = torch.optim.AdamW(
            self._materialize_groups(adamw_param_groups, _ADAMW),
            lr=adamw_lr, betas=adamw_betas, eps=adamw_eps, weight_decay=adamw_weight_decay,
        )
        super().__init__([*self._muon_optimizer.param_groups, *self._adamw_optimizer.param_groups], defaults={})
        self._sync_inner_optimizers()

    @staticmethod
    def _materialize_groups(param_groups: Iterable[Any], optimizer_type: str) -> list[dict[str, Any]]:
        values = list(param_groups)
        groups = [dict(group) for group in values] if isinstance(values[0], Mapping) else [{"params": values}]
        for group in groups:
            group.setdefault(_MUON_GROUP_MARKER, optimizer_type)
        return groups

    def _sync_inner_optimizers(self) -> None:
        """Reconnect the child views after init or ``load_state_dict``."""
        self._muon_optimizer.param_groups = [g for g in self.param_groups if g[_MUON_GROUP_MARKER] == _MUON]
        self._adamw_optimizer.param_groups = [g for g in self.param_groups if g[_MUON_GROUP_MARKER] == _ADAMW]
        self._muon_optimizer.state = self.state
        self._adamw_optimizer.state = self.state

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._muon_optimizer.step()
        self._adamw_optimizer.step()
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._sync_inner_optimizers()


def build_qwen_muon_adamw(
    model: nn.Module,
    *,
    muon_lr: float,
    adamw_lr: float,
    muon_weight_decay: float = 0.1,
    adamw_weight_decay: float = 0.01,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    adjust_lr_fn: str | None = "match_rms_adamw",
    adamw_betas: tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
) -> HybridMuonAdamW:
    split = split_qwen_muon_params(model)
    logging.info(
        "Muon/AdamW split: Muon %d tensors (%d parameters), AdamW %d tensors (%d parameters)",
        len(split.muon), sum(p.numel() for p in split.muon_params),
        len(split.adamw), sum(p.numel() for p in split.adamw_params),
    )
    return HybridMuonAdamW(
        [{"params": split.muon, "name": "muon"}],
        [{"params": split.adamw, "name": "adamw"}],
        muon_lr=muon_lr, adamw_lr=adamw_lr, muon_weight_decay=muon_weight_decay,
        adamw_weight_decay=adamw_weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
        adjust_lr_fn=adjust_lr_fn, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
    )
