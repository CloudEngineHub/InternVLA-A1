"""CPU tests of SageVLA-A2 on a tiny two-layer Qwen3.5 (one linear-attention and one full-attention layer).

    PYTHONPATH=src pytest tests/policies/sagevla_a2 -q
"""

from __future__ import annotations

import pytest
import torch
from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration, modeling_qwen3_5
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig

from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import SageVLAA2Config
from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices
from lerobot.policies.sagevla_a2.modeling_sagevla_a2 import SageVLAA2, masked_gqa_sdpa
from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import (
    CONTROL_TOKEN_END,
    CONTROL_TOKEN_START,
    CTX_HIST_TOKEN_ID,
    IBQ_KIND_FUTURE,
    LOSS_FAST,
    LOSS_FUTURE,
    ORDER_ACTION_FIRST,
    ORDER_FUTURE_FIRST,
    UnifiedSequenceBuilder,
    UnifiedSpecialTokenIds,
)
from lerobot.policies.sagevla_a2.transform_sagevla_a2 import (
    FUTURE_GRID_HW_KEY,
    FUTURE_VIEW_INDICES_KEY,
    IBQ_COORDS_KEY,
    IBQ_FRAME_COUNT_KEY,
    IBQ_KIND_KEY,
    pack_ibq_frames,
)
from lerobot.utils.constants import ACTION, OBS_STATE, OBS_STR

SPECIAL_IDS = UnifiedSpecialTokenIds(*range(CONTROL_TOKEN_START, CONTROL_TOKEN_END))
IMAGE_TOKEN_ID, VISION_START_ID, VISION_END_ID = 248_056, 248_053, 248_054
CHUNK_SIZE, MAX_ACTION_DIM = 50, 32
GRID = torch.tensor([[2, 3]])


def _force_torch_linear_attention(layers) -> None:
    """Point the GatedDeltaNet layers at the torch fallbacks so the tests run on CPU."""
    for layer in layers:
        if layer.layer_type == "linear_attention":
            attention = layer.linear_attn
            attention.causal_conv1d_fn = None
            attention.causal_conv1d_update = modeling_qwen3_5.torch_causal_conv1d_update
            attention.chunk_gated_delta_rule = modeling_qwen3_5.torch_chunk_gated_delta_rule
            attention.recurrent_gated_delta_rule = modeling_qwen3_5.torch_recurrent_gated_delta_rule


def _tiny_qwen() -> Qwen3_5ForConditionalGeneration:
    text = Qwen3_5TextConfig(
        vocab_size=250_376, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=1024, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8,
    )
    vision = Qwen3_5VisionConfig(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3, patch_size=2,
        temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=16, num_position_embeddings=64,
    )
    config = Qwen3_5Config(
        text_config=text.to_dict(), vision_config=vision.to_dict(), image_token_id=IMAGE_TOKEN_ID,
        video_token_id=248_057, vision_start_token_id=VISION_START_ID, vision_end_token_id=VISION_END_ID,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "sdpa"
    qwen = Qwen3_5ForConditionalGeneration(config)
    _force_torch_linear_attention(qwen.model.language_model.layers)
    return qwen


class _FakeIBQ:
    """Deterministic stand-in for the frozen IBQ codec: code = mean pixel of each 16x16 patch, bucketed."""

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        patches = torch.nn.functional.avg_pool2d(images.float().mean(dim=1, keepdim=True), 16)[:, 0]
        return (patches * 1000).long().clamp(0, 16_383)


def _model(seed: int = 0, *, future: bool = False, **kwargs) -> SageVLAA2:
    """Action-only by default; ``future=True`` adds the IBQ rows and the future-image stage."""
    torch.manual_seed(seed)
    defaults = dict(
        device="cpu", dtype="float32", attn_implementation="sdpa", max_prompt_tokens=32, max_subtask_tokens=8,
        max_action_tokens=8, action_expert_hidden_size=16, action_expert_intermediate_size=32, num_inference_steps=2,
        future_image_indices=(0,), future_view_sampling="head_only", predict_future_images=future,
        future_first_probability=0.5 if future else 0.0,
    )
    model = SageVLAA2(SageVLAA2Config(**{**defaults, **kwargs}), qwen=_tiny_qwen(), special_tokens=SPECIAL_IDS,
                      image_codec=_FakeIBQ())
    _force_torch_linear_attention(model.action_expert.layers)
    return model


def _prefix(order: int = ORDER_ACTION_FIRST, extra: int = 0) -> torch.Tensor:
    """History marker, one image block, a few text tokens, the state token and the predict-mode token."""
    mode = (SPECIAL_IDS.action_image, SPECIAL_IDS.image_action)[order]
    return torch.tensor(
        [CTX_HIST_TOKEN_ID, VISION_START_ID, *[IMAGE_TOKEN_ID] * 4, VISION_END_ID, *range(30, 30 + extra),
         SPECIAL_IDS.learned_state, mode, 20]
    )


def _builder(predict_future_images: bool) -> UnifiedSequenceBuilder:
    return UnifiedSequenceBuilder(
        SPECIAL_IDS, max_prompt_tokens=32, max_subtask_tokens=8, max_action_tokens=8, max_future_grid_hw=(2, 3),
        max_predicted_views=1, predict_future_images=predict_future_images,
    )


def _frames() -> dict[str, torch.Tensor]:
    torch.manual_seed(5)
    packed = pack_ibq_frames([(1, 0, torch.rand(3, 32, 48)), (IBQ_KIND_FUTURE, 0, torch.rand(3, 32, 48))])
    packed[IBQ_FRAME_COUNT_KEY] = packed[IBQ_FRAME_COUNT_KEY].unsqueeze(0)
    return packed


def _batch(sequence: dict[str, torch.Tensor], *, frames: bool) -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    batch = {
        OBS_STATE: torch.linspace(-1.0, 1.0, 32).unsqueeze(0),
        f"{OBS_STR}.pixel_values": torch.randn(16, 24),
        f"{OBS_STR}.image_grid_thw": torch.tensor([[1, 4, 4]]),
        f"{OBS_STR}.input_ids": sequence["input_ids"].unsqueeze(0),
        f"{OBS_STR}.attention_mask": sequence["attention_mask"].unsqueeze(0),
        IBQ_KIND_KEY: sequence["ibq_kind"].unsqueeze(0),
        IBQ_COORDS_KEY: sequence["ibq_coords"].unsqueeze(0),
        FUTURE_GRID_HW_KEY: sequence["future_grid_hw"].unsqueeze(0),
        FUTURE_VIEW_INDICES_KEY: sequence["future_view_indices"].unsqueeze(0),
    }
    return {**batch, **_frames()} if frames else batch


def _training_batch(order: int = ORDER_ACTION_FIRST, *, future: bool = False, extra: int = 0, text=()) -> dict:
    sequence = _builder(future).build(
        prefix_input_ids=_prefix(order, extra), fast_ids=torch.tensor([0, 1, 2]), language_ids=torch.tensor(text, dtype=torch.long),
        requested_order=order, future_grid_hw=GRID, view_indices=(0,),
    )
    batch = _batch(sequence, frames=future)
    batch["labels"] = sequence["labels"].unsqueeze(0)
    batch["labels.loss_kind"] = sequence["loss_kind"].unsqueeze(0)
    batch[ACTION] = torch.randn(1, CHUNK_SIZE, MAX_ACTION_DIM)
    return batch


def _inference_batch(order: int = ORDER_ACTION_FIRST, *, future: bool = False) -> dict:
    sequence = _builder(future).build_inference_prefix(
        prefix_input_ids=_prefix(order), requested_order=order, future_grid_hw=GRID, view_indices=(0,)
    )
    return _batch(sequence, frames=future)


def _stack(batches: list[dict]) -> dict:
    return {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}


# ---- sequence layout ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", [ORDER_ACTION_FIRST, ORDER_FUTURE_FIRST])
def test_sequence_orders_place_fast_and_image_blocks(order: int) -> None:
    sequence = _builder(True).build(
        prefix_input_ids=_prefix(order), fast_ids=torch.tensor([0, 1]), language_ids=torch.tensor([5, 6]),
        requested_order=order, future_grid_hw=GRID, view_indices=(0,),
    )
    ids = sequence["input_ids"][sequence["attention_mask"]].tolist()
    action_start, cond_start = ids.index(SPECIAL_IDS.action_start), ids.index(SPECIAL_IDS.cond_start)
    assert (action_start < cond_start) == (order == ORDER_ACTION_FIRST)
    assert ids.index(SPECIAL_IDS.subtask_start) < min(action_start, cond_start)
    # Future block: <future_start> predicts the first body token, the last body token predicts nothing.
    assert int((sequence["loss_kind"] == LOSS_FUTURE).sum()) == 6
    assert int((sequence["loss_kind"] == LOSS_FAST).sum()) == 3  # two FAST ids + <action_end>


def test_history_indices_are_strided_and_pin_the_first_frame() -> None:
    assert hist_slot_indices(100, 0, count=4, stride=30) == [10, 40, 70]
    assert hist_slot_indices(5, 0, count=4, stride=30) == []
    assert hist_slot_indices(16, 0, count=32, stride=15, pin_first_frame=True) == [0, 0, 1]
    assert hist_slot_indices(15, 0, count=32, stride=15, pin_first_frame=True) == [0]


# ---- training ----------------------------------------------------------------------------------


def test_forward_returns_finite_losses_and_trains_every_branch() -> None:
    model = _model().train()
    loss, losses = model(_training_batch(text=(5, 6, 7)))
    assert set(losses) == {"loss_text", "loss_fast", "loss_future", "loss_action"}
    assert torch.isfinite(loss) and float(losses["loss_text"]) > 0 and float(losses["loss_fast"]) > 0
    loss.backward()
    assert model.qwen.get_input_embeddings().weight.grad is not None
    assert model.action_expert.layers[0].mlp.up_proj.weight.grad is not None
    assert model.state_projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("order", [ORDER_ACTION_FIRST, ORDER_FUTURE_FIRST])
def test_future_bodies_are_encoded_online_and_supervised(order: int) -> None:
    model = _model(future=True).train()
    batch = _training_batch(order, future=True)
    input_ids, labels = model.materialize_training_ids(batch)
    future_mask = batch[IBQ_KIND_KEY][0] == IBQ_KIND_FUTURE
    assert torch.equal(labels[0][batch["labels.loss_kind"][0] == LOSS_FUTURE], input_ids[0][future_mask])
    loss, losses = model(batch)
    assert torch.isfinite(loss) and float(losses["loss_future"]) > 0


def test_trimming_the_shared_padding_leaves_the_losses_unchanged() -> None:
    model = _model().train()
    batch = _training_batch()
    padded = dict(batch)
    for key in (f"{OBS_STR}.input_ids", "labels", "labels.loss_kind", IBQ_KIND_KEY):
        padded[key] = torch.nn.functional.pad(batch[key], (0, 5), value=-100 if key == "labels" else 0)
    padded[f"{OBS_STR}.attention_mask"] = torch.nn.functional.pad(batch[f"{OBS_STR}.attention_mask"], (0, 5))
    padded[IBQ_COORDS_KEY] = torch.nn.functional.pad(batch[IBQ_COORDS_KEY], (0, 0, 0, 5), value=-1)
    results = []
    for inputs in (batch, padded):
        torch.manual_seed(11)
        results.append(model(inputs)[1])
    for name in results[0]:
        torch.testing.assert_close(results[0][name], results[1][name])


def test_rows_of_different_prefix_lengths_train_together() -> None:
    model = _model().train()
    pair = _stack([_training_batch(), _training_batch(extra=3)])
    assert not bool(pair[f"{OBS_STR}.attention_mask"].all())  # the short row is right-padded
    loss, _ = model(pair)
    assert torch.isfinite(loss)
    actions = model.eval().sample_actions(_stack([_inference_batch(), _inference_batch()]))
    assert actions.shape == (2, CHUNK_SIZE, MAX_ACTION_DIM)


def test_suffix_sees_exactly_the_semantic_prefix_and_continues_from_its_last_token() -> None:
    model = _model().eval()
    batch = _training_batch()
    _, attention_mask, position_ids, _, safe_ids = model.embed_prefix(batch)
    blocked = model._blocked_prefix_mask(safe_ids, attention_mask)
    assert int((attention_mask & ~blocked).sum()) == _prefix().numel()
    training_anchor = model._suffix_anchor(position_ids, attention_mask & ~blocked)
    prepared, semantic_ids = model._prepare_generation_prefix(_inference_batch(), requested_order=ORDER_ACTION_FIRST)
    assert semantic_ids[0] == _prefix().tolist()
    _, prefix_mask, prefix_positions, rope_deltas, _ = model.embed_prefix(prepared)
    assert torch.equal(training_anchor, model._suffix_anchor(prefix_positions, prefix_mask))
    assert torch.equal(model._cache_tail_positions(prefix_mask, rope_deltas), training_anchor)


def test_inference_cache_reproduces_the_training_velocity() -> None:
    model = _model().eval()
    train_batch = _training_batch()
    noise, time = torch.randn(1, CHUNK_SIZE, MAX_ACTION_DIM), torch.tensor([0.4])
    model.config.num_flow_matching_samples = 1
    model.sample_noise = lambda shape, device: noise
    model.sample_time = lambda bsize, device: time
    with torch.no_grad():
        _, suffix_out, _, _ = model._joint_training_pass(train_batch)
        v_train = model.action_out_proj(suffix_out[:, -CHUNK_SIZE:])
        past_key_values, attention_mask, anchor, _, _ = model._prefix_stage(
            _inference_batch(), requested_order=ORDER_ACTION_FIRST
        )
        x_t = 0.4 * noise + 0.6 * train_batch[ACTION]
        v_inf = model.denoise_step(train_batch[OBS_STATE], attention_mask, past_key_values, anchor, x_t, time)
    torch.testing.assert_close(v_inf, v_train, rtol=1e-3, atol=1e-4)


def test_masked_gqa_sdpa_matches_the_native_kernel() -> None:
    torch.manual_seed(0)
    query, key, value = torch.randn(2, 4, 5, 8), torch.randn(2, 2, 7, 8), torch.randn(2, 2, 7, 8)
    mask = torch.where(torch.rand(2, 1, 5, 7) > 0.3, 0.0, -1e9)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(2, 1), value.repeat_interleave(2, 1), attn_mask=mask, scale=0.3
    )
    torch.testing.assert_close(masked_gqa_sdpa(query, key, value, mask, scale=0.3), expected)


# ---- inference ---------------------------------------------------------------------------------


def test_sample_actions_is_deterministic_given_the_noise() -> None:
    model = _model().eval()
    noise = torch.randn(1, CHUNK_SIZE, MAX_ACTION_DIM)
    actions = model.sample_actions(_inference_batch(), noise=noise.clone())
    assert actions.shape == (1, CHUNK_SIZE, MAX_ACTION_DIM) and torch.isfinite(actions).all()
    torch.testing.assert_close(model.sample_actions(_inference_batch(), noise=noise.clone()), actions)


def test_future_first_inference_generates_the_future_view_before_the_action() -> None:
    model = _model(future=True).eval()
    actions, future_tokens = model.sample_actions(
        _inference_batch(ORDER_FUTURE_FIRST, future=True), inference_order="future_first", return_future_tokens=True
    )
    assert actions.shape == (1, CHUNK_SIZE, MAX_ACTION_DIM)
    assert tuple(future_tokens[0].shape) == (1, 2, 3)


# ---- optimizer -------------------------------------------------------------------------------


def test_muon_covers_the_transformer_matrices_and_adamw_the_rest() -> None:
    from lerobot.optim.muon import split_qwen_muon_params

    model = _model()
    split = split_qwen_muon_params(model)
    names = {name for name, _ in split.muon}
    assert any(name.startswith("action_expert.layers.") for name in names)
    assert any(name.startswith("qwen.model.language_model.layers.") for name in names)
    assert not any("embed" in name or "norm" in name or name.endswith("bias") for name in names)
    assert {"action_out_proj.weight", "state_projection.weight"} <= {name for name, _ in split.adamw}
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert sum(p.numel() for p in split.muon_params) + sum(p.numel() for p in split.adamw_params) == total
