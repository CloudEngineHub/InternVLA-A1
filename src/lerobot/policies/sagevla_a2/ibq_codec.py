#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

"""Frozen TencentARC IBQ image tokenizer that SageVLA-A2 uses for its future-image tokens.

The inference architecture follows the Apache-2.0 implementation in
https://github.com/TencentARC/SEED-Voken/tree/main/src/IBQ.
"""

from __future__ import annotations

from math import isqrt
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.constants import HF_HUB_CACHE
from torch import nn

IBQ_REPO_ID = "TencentARC/IBQ-Tokenizer-16384-Pretrain"
IBQ_CHECKPOINT_FILENAME = "IBQ_pretrain_16384.ckpt"
IBQ_IMAGE_SIZE = 256
IBQ_GRID_SIZE = 16
IBQ_DOWNSAMPLE_FACTOR = 16
IBQ_VOCAB_SIZE = 16_384
IBQ_EMBED_DIM = 256

_MODEL_CONFIG = {
    "double_z": False,
    "z_channels": 256,
    "resolution": 256,
    "in_channels": 3,
    "out_ch": 3,
    "ch": 128,
    "ch_mult": [1, 1, 2, 2, 4],
    "num_res_blocks": 4,
    "attn_resolutions": [16],
    "dropout": 0.0,
}

_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def resolve_ibq_checkpoint(
    model_name_or_path: str = IBQ_REPO_ID, *, revision: str = "main", cache_dir: str | Path | None = None
) -> Path:
    """Resolve an IBQ checkpoint without downloading anything."""

    model_path = Path(model_name_or_path).expanduser()
    if model_path.is_file():
        return model_path.resolve()
    if model_path.is_dir():
        checkpoint = model_path / IBQ_CHECKPOINT_FILENAME
        if not checkpoint.is_file():
            raise FileNotFoundError(f"IBQ checkpoint is missing {IBQ_CHECKPOINT_FILENAME}: {model_path}")
        return checkpoint.resolve()
    if model_path.is_absolute():
        raise FileNotFoundError(f"IBQ checkpoint path does not exist: {model_path}")

    resolved = try_to_load_from_cache(
        repo_id=model_name_or_path,
        filename=IBQ_CHECKPOINT_FILENAME,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    if not isinstance(resolved, str) or not Path(resolved).is_file():
        effective_cache = Path(cache_dir) if cache_dir is not None else Path(HF_HUB_CACHE)
        raise FileNotFoundError(
            f"{IBQ_CHECKPOINT_FILENAME!r} is not present in the local Hugging Face cache for "
            f"{model_name_or_path!r} at revision {revision!r}. Expected cache root: "
            f"{effective_cache}. Download it manually; SageVLA-A2 never downloads IBQ."
        )
    return Path(resolved)


def _swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, channels, eps=1e-6, affine=True)


class _Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class _Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0.0))


class _ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _group_norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(_swish(self.norm1(x)))
        x = self.conv2(self.dropout(_swish(self.norm2(x))))
        if self.in_channels != self.out_channels:
            residual = self.nin_shortcut(residual)
        return residual + x


class _AttentionBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = _group_norm(channels)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(x)
        query = self.q(hidden)
        key = self.k(hidden)
        value = self.v(hidden)
        batch, channels, height, width = query.shape

        query = query.reshape(batch, channels, height * width).permute(0, 2, 1)
        key = key.reshape(batch, channels, height * width)
        attention = torch.bmm(query, key) * (int(channels) ** -0.5)
        attention = F.softmax(attention, dim=2)
        value = value.reshape(batch, channels, height * width)
        hidden = torch.bmm(value, attention.permute(0, 2, 1))
        hidden = hidden.reshape(batch, channels, height, width)
        return x + self.proj_out(hidden)


class _Encoder(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        out_ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        attn_resolutions: list[int],
        dropout: float,
        in_channels: int,
        resolution: int,
        z_channels: int,
        double_z: bool,
    ) -> None:
        super().__init__()
        del out_ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.conv_in = nn.Conv2d(in_channels, ch, kernel_size=3, padding=1)

        current_resolution = resolution
        in_channel_multipliers = (1, *ch_mult)
        self.down = nn.ModuleList()
        for level in range(self.num_resolutions):
            block_in = ch * in_channel_multipliers[level]
            block_out = ch * ch_mult[level]
            blocks = nn.ModuleList()
            attentions = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(_ResnetBlock(block_in, block_out, dropout))
                block_in = block_out
                if current_resolution in attn_resolutions:
                    attentions.append(_AttentionBlock(block_in))
            down = nn.Module()
            down.block = blocks
            down.attn = attentions
            if level != self.num_resolutions - 1:
                down.downsample = _Downsample(block_in)
                current_resolution //= 2
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = _ResnetBlock(block_in, block_in, dropout)
        self.mid.attn_1 = _AttentionBlock(block_in)
        self.mid.block_2 = _ResnetBlock(block_in, block_in, dropout)
        self.norm_out = _group_norm(block_in)
        output_channels = 2 * z_channels if double_z else z_channels
        self.conv_out = nn.Conv2d(block_in, output_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The encoder has no skip connections. Keeping every feature map
        # retains the large early-resolution tensors
        # even under inference_mode(), although only the latest one is read.
        hidden = self.conv_in(x)
        for level in range(self.num_resolutions):
            for block_index in range(self.num_res_blocks):
                hidden = self.down[level].block[block_index](hidden)
                if len(self.down[level].attn) > 0:
                    hidden = self.down[level].attn[block_index](hidden)
            if level != self.num_resolutions - 1:
                hidden = self.down[level].downsample(hidden)

        hidden = self.mid.block_1(hidden)
        hidden = self.mid.attn_1(hidden)
        hidden = self.mid.block_2(hidden)
        return self.conv_out(_swish(self.norm_out(hidden)))


class _Decoder(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        out_ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        attn_resolutions: list[int],
        dropout: float,
        in_channels: int,
        resolution: int,
        z_channels: int,
        double_z: bool,
    ) -> None:
        super().__init__()
        del in_channels, double_z
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        block_in = ch * ch_mult[-1]
        current_resolution = resolution // (2 ** (self.num_resolutions - 1))

        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = _ResnetBlock(block_in, block_in, dropout)
        self.mid.attn_1 = _AttentionBlock(block_in)
        self.mid.block_2 = _ResnetBlock(block_in, block_in, dropout)

        self.up = nn.ModuleList()
        for level in reversed(range(self.num_resolutions)):
            block_out = ch * ch_mult[level]
            blocks = nn.ModuleList()
            attentions = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                blocks.append(_ResnetBlock(block_in, block_out, dropout))
                block_in = block_out
                if current_resolution in attn_resolutions:
                    attentions.append(_AttentionBlock(block_in))
            up = nn.Module()
            up.block = blocks
            up.attn = attentions
            if level != 0:
                up.upsample = _Upsample(block_in)
                current_resolution *= 2
            self.up.insert(0, up)

        self.norm_out = _group_norm(block_in)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        hidden = self.conv_in(z)
        hidden = self.mid.block_1(hidden)
        hidden = self.mid.attn_1(hidden)
        hidden = self.mid.block_2(hidden)
        for level in reversed(range(self.num_resolutions)):
            for block_index in range(self.num_res_blocks + 1):
                hidden = self.up[level].block[block_index](hidden)
                if len(self.up[level].attn) > 0:
                    hidden = self.up[level].attn[block_index](hidden)
            if level != 0:
                hidden = self.up[level].upsample(hidden)
        return self.conv_out(_swish(self.norm_out(hidden)))


class _IndexPropagationQuantizer(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        # argmax(softmax(logits)) is exactly argmax(logits) at inference time.
        logits = torch.einsum("bdhw,nd->bnhw", z, self.embedding.weight)
        return logits.argmax(dim=1)

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices).permute(0, 3, 1, 2).contiguous()


class _IBQTokenizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        z_channels = int(_MODEL_CONFIG["z_channels"])
        self.encoder = _Encoder(**_MODEL_CONFIG)
        self.decoder = _Decoder(**_MODEL_CONFIG)
        self.quantize = _IndexPropagationQuantizer(IBQ_VOCAB_SIZE, IBQ_EMBED_DIM)
        self.quant_conv = nn.Conv2d(z_channels, IBQ_EMBED_DIM, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(IBQ_EMBED_DIM, z_channels, kernel_size=1)

    def encode_tokens(self, images: torch.Tensor) -> torch.Tensor:
        latent = self.quant_conv(self.encoder(images))
        return self.quantize.encode(latent)

    def decode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        quantized = self.quantize.lookup(tokens)
        return self.decoder(self.post_quant_conv(quantized))


def _load_ema_weights(model: _IBQTokenizer, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state_dict, dict):
        raise ValueError("IBQ checkpoint does not contain a state_dict")

    model_state = {}
    for name in model.state_dict():
        ema_name = f"model_ema.{name.replace('.', '')}"
        if ema_name not in state_dict:
            raise ValueError(f"IBQ checkpoint is missing EMA tensor {ema_name!r}")
        model_state[name] = state_dict[ema_name]
    model.load_state_dict(model_state, strict=True)


class IBQCodec:
    """Lazy frozen IBQ codec whose weights stay outside policy checkpoints."""

    def __init__(
        self,
        model_name_or_path: str = IBQ_REPO_ID,
        *,
        revision: str = "main",
        cache_dir: str | Path | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model: _IBQTokenizer | None = None,
    ) -> None:
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"IBQ dtype must be float16, bfloat16, or float32, got {dtype}")
        self.model_name_or_path = model_name_or_path
        self.revision = revision
        self.cache_dir = cache_dir
        self.device = torch.device(device)
        self.dtype = dtype
        self._model = model
        self._prepared = False

    def _load_model(self) -> _IBQTokenizer:
        if self._model is None:
            checkpoint = resolve_ibq_checkpoint(
                self.model_name_or_path, revision=self.revision, cache_dir=self.cache_dir
            )
            self._model = _IBQTokenizer()
            _load_ema_weights(self._model, checkpoint)
        if not self._prepared:
            self._model.eval()
            self._model.requires_grad_(False)
            self._prepared = True
        parameter = next(self._model.parameters())
        if parameter.device != self.device or parameter.dtype != self.dtype:
            self._model.to(device=self.device, dtype=self.dtype)
        return self._model

    @staticmethod
    def _validate_images(images: torch.Tensor) -> torch.Tensor:
        images = torch.as_tensor(images)
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected IBQ images [B,3,H,W], got {tuple(images.shape)}")
        height, width = images.shape[-2:]
        if height <= 0 or width <= 0 or height % IBQ_DOWNSAMPLE_FACTOR or width % IBQ_DOWNSAMPLE_FACTOR:
            raise ValueError(f"IBQ image dimensions must be positive multiples of 16, got {height}x{width}")
        if not images.is_floating_point():
            raise TypeError(f"IBQ images must be floating point, got {images.dtype}")
        if images.numel() and (
            not torch.isfinite(images).all() or float(images.min()) < 0.0 or float(images.max()) > 1.0
        ):
            raise ValueError("IBQ image input must contain finite values in [0,1]")
        return images

    @staticmethod
    def _validate_indices(indices: torch.Tensor, *, grid_shape: tuple[int, int] | None) -> torch.Tensor:
        indices = torch.as_tensor(indices)
        if indices.dtype not in _INTEGER_DTYPES:
            raise TypeError(f"IBQ indices must have an integer dtype, got {indices.dtype}")
        if indices.ndim == 2:
            token_count = indices.shape[1]
            if grid_shape is None:
                side = isqrt(token_count)
                if side * side != token_count:
                    raise ValueError("Flat rectangular IBQ indices require grid_shape=(height, width)")
                grid_shape = (side, side)
            if grid_shape[0] * grid_shape[1] != token_count:
                raise ValueError(f"grid_shape={grid_shape} does not contain {token_count} tokens")
            indices = indices.reshape(indices.shape[0], *grid_shape)
        if indices.ndim != 3 or indices.shape[1] <= 0 or indices.shape[2] <= 0:
            raise ValueError(f"Expected IBQ indices [B,Ht,Wt], got {tuple(indices.shape)}")
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= IBQ_VOCAB_SIZE):
            raise ValueError(f"IBQ indices must be in [0,{IBQ_VOCAB_SIZE})")
        return indices

    @torch.inference_mode()
    def encode(self, images_01: torch.Tensor) -> torch.Tensor:
        images_01 = self._validate_images(images_01)
        height, width = images_01.shape[-2:]
        if images_01.shape[0] == 0:
            return torch.empty(
                (0, height // IBQ_DOWNSAMPLE_FACTOR, width // IBQ_DOWNSAMPLE_FACTOR),
                dtype=torch.long,
                device=self.device,
            )
        normalized = images_01.to(device=self.device, dtype=self.dtype).mul(2.0).sub(1.0)
        return self._load_model().encode_tokens(normalized).long()

    @torch.inference_mode()
    def decode(
        self,
        indices: torch.Tensor,
        *,
        grid_shape: tuple[int, int] | None = None,
        output_range: str = "zero_one",
    ) -> torch.Tensor:
        if output_range not in ("minus_one_one", "zero_one"):
            raise ValueError(f"Unknown output_range: {output_range!r}")
        indices = self._validate_indices(indices, grid_shape=grid_shape)
        token_height, token_width = indices.shape[-2:]
        if indices.shape[0] == 0:
            return torch.empty(
                (0, 3, token_height * IBQ_DOWNSAMPLE_FACTOR, token_width * IBQ_DOWNSAMPLE_FACTOR),
                dtype=self.dtype,
                device=self.device,
            )
        decoded = self._load_model().decode_tokens(indices.to(device=self.device, dtype=torch.long))
        if output_range == "minus_one_one":
            return decoded
        return decoded.add(1.0).mul(0.5).clamp(0.0, 1.0)
