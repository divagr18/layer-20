"""
Invariant 1 & Invariant 2 verification tests for `src/fused_model.py` and `src/voc_losses.py`.

Proves mathematically (FP32 max_abs_diff < 1e-5):
1. `inject_upper_lora` attaches ZERO adapters or trainable weights in layers `0 .. split_k-1`.
2. Split continuation (`forward_prefix_layers` -> `forward_upper_layers(lora_scale=0.0)`)
   matches monolithic base Qwen3 forward pass AND KV-cached next-token decode even after
   upper-layer LoRA weights are non-zero!
3. Mixed-mode per-sample `lora_scale = [0.0, 1.0]` runs NORMAL_LLM and SLOW_DECISION in
   a single batch with bit-exact isolation between rows.
4. `ConstrainedOptionLogitsProcessor` masks strictly to legal letter tokens.
5. `voc_losses.py` (legal-aware label smoothing, L-BFGS temperature scaling, unbiased
   VoC target, Huber + MarginRankingLoss) works cleanly with zero NaNs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.exit_module import FastExitModule, RMSNorm, SwiGLU
from src.fused_model import (
    ConstrainedOptionLogitsProcessor,
    DepthSplitFusedEngine,
    ScaledLoraLinear,
    inject_upper_lora,
    set_upper_lora_scale,
    verify_no_prefix_lora,
)
from src.voc_losses import (
    compute_unbiased_voc_targets,
    fit_temperature_scaling,
    stage1_loss,
    stage3_voc_loss,
)


class MiniRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, T]
        freqs = torch.einsum("bt,f->btf", position_ids.float(), self.inv_freq)
        return freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [B, T, D/2]
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.empty_like(x, dtype=torch.float32)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.to(x.dtype)


class MiniQwen3DecoderLayer(nn.Module):
    """HuggingFace Qwen3DecoderLayer-compatible block (QK-Norm, RoPE, SwiGLU, KV cache)."""

    def __init__(self, d_model: int = 96, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.input_layernorm = RMSNorm(d_model)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.q_norm = RMSNorm(self.head_dim)
        self.self_attn.k_norm = RMSNorm(self.head_dim)

        self.post_attention_layernorm = RMSNorm(d_model)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_position: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t_cur, d = hidden_states.shape
        h = self.input_layernorm(hidden_states)
        q = self.self_attn.q_norm(self.self_attn.q_proj(h).view(bsz, t_cur, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.self_attn.k_norm(self.self_attn.k_proj(h).view(bsz, t_cur, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)

        assert position_embeddings is not None
        cos, sin = position_embeddings
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)

        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attention_mask.float()
        w = torch.softmax(scores, dim=-1).to(v.dtype)
        attn_out = torch.matmul(w, v).transpose(1, 2).contiguous().view(bsz, t_cur, d)
        hidden_states = hidden_states + self.self_attn.o_proj(attn_out)

        h2 = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp.down_proj(nn.functional.silu(self.mlp.gate_proj(h2)) * self.mlp.up_proj(h2))
        hidden_states = hidden_states + mlp_out
        return hidden_states, (k, v)


class MiniQwen3ForCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 96, n_layers: int = 6, n_heads: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.rotary_emb = MiniRotaryEmbedding(d_model // n_heads)
        self.model.layers = nn.ModuleList([MiniQwen3DecoderLayer(d_model, n_heads) for _ in range(n_layers)])
        self.model.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_monolithic(
        self,
        input_ids: torch.Tensor,
        past_key_values: list | None = None,
    ) -> tuple[torch.Tensor, list]:
        hidden = self.model.embed_tokens(input_ids)
        bsz, t_cur, _ = hidden.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        pos_ids = torch.arange(past_len, past_len + t_cur, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.model.rotary_emb(hidden, pos_ids)

        q_idx = torch.arange(t_cur, device=input_ids.device).unsqueeze(1) + past_len
        k_idx = torch.arange(past_len + t_cur, device=input_ids.device).unsqueeze(0)
        mask = torch.zeros((bsz, 1, t_cur, past_len + t_cur), dtype=hidden.dtype, device=input_ids.device)
        mask = mask.masked_fill(~(k_idx <= q_idx)[None, None, :, :], torch.finfo(hidden.dtype).min)

        new_kv = []
        for idx, layer in enumerate(self.model.layers):
            pkv = past_key_values[idx] if past_key_values else None
            hidden, kv = layer(hidden, mask, pos_ids, past_key_value=pkv, position_embeddings=pos_emb)
            new_kv.append(kv)
        logits = self.lm_head(self.model.norm(hidden))
        return logits, new_kv


def test_invariant1_and_invariant2_zero_recompute_exactness() -> None:
    torch.manual_seed(42)
    split_k = 3
    model = MiniQwen3ForCausalLM(vocab_size=256, d_model=96, n_layers=6, n_heads=4).eval()
    input_ids = torch.randint(1, 250, (2, 16))
    next_tok = torch.randint(1, 250, (2, 1))

    # 1. Baseline monolithic forward BEFORE any LoRA exists
    with torch.no_grad():
        base_logits_prefill, base_kv = model.forward_monolithic(input_ids)
        base_logits_step2, _ = model.forward_monolithic(next_tok, past_key_values=base_kv)

    # 2. Inject upper-only LoRA on layers 3..5 and give lora_B non-zero trained weights!
    wrapped = inject_upper_lora(model, split_k=split_k, r=8, alpha=16.0, dropout=0.0)
    assert len(wrapped) == 3 * 7  # 3 upper layers x 7 linear projections
    verify_no_prefix_lora(model, split_k=split_k)
    for mod in wrapped:
        nn.init.normal_(mod.lora_B.weight, std=0.1)

    engine = DepthSplitFusedEngine(model, exit_module=None, split_k=split_k).eval()

    # 3. Split prefill + continuation with lora_scale=0.0 MUST match base model bit-for-bit!
    with torch.no_grad():
        pref = engine.forward_prefix_layers(input_ids)
        cont = engine.forward_upper_layers(pref, lora_scale=0.0)
        pref2 = engine.forward_prefix_layers(next_tok, past_key_values=cont["past_key_values"])
        cont2 = engine.forward_upper_layers(pref2, lora_scale=0.0)

    diff_prefill = torch.max(torch.abs(cont["logits"] - base_logits_prefill)).item()
    diff_step2 = torch.max(torch.abs(cont2["logits"] - base_logits_step2)).item()
    assert diff_prefill == 0.0 and torch.equal(cont["logits"], base_logits_prefill), (
        f"Prefill zero-recompute is not bitwise identical (max_abs_diff={diff_prefill})"
    )
    assert diff_step2 == 0.0 and torch.equal(cont2["logits"], base_logits_step2), (
        f"Decode step-2 KV continuation is not bitwise identical (max_abs_diff={diff_step2})"
    )


def test_mixed_mode_per_sample_lora_batching() -> None:
    """Row 0 (NORMAL_LLM, scale=0.0) and Row 1 (SLOW_DECISION, scale=1.0) in ONE forward pass."""
    torch.manual_seed(77)
    split_k = 3
    model = MiniQwen3ForCausalLM(vocab_size=256, d_model=96, n_layers=6, n_heads=4).eval()
    wrapped = inject_upper_lora(model, split_k=split_k, r=8, alpha=16.0, dropout=0.0)
    for mod in wrapped:
        nn.init.normal_(mod.lora_B.weight, std=0.1)

    engine = DepthSplitFusedEngine(model, exit_module=None, split_k=split_k).eval()
    x_single = torch.randint(1, 250, (1, 12))
    x_dup = x_single.repeat(2, 1)  # identical inputs in both batch rows

    with torch.no_grad():
        pref_0 = engine.forward_prefix_layers(x_single)
        out_0 = engine.forward_upper_layers(pref_0, lora_scale=0.0)["logits"]

        pref_1 = engine.forward_prefix_layers(x_single)
        out_1 = engine.forward_upper_layers(pref_1, lora_scale=1.0)["logits"]

        pref_mix = engine.forward_prefix_layers(x_dup)
        out_mix = engine.forward_upper_layers(pref_mix, lora_scale=torch.tensor([0.0, 1.0]))["logits"]

    assert torch.max(torch.abs(out_mix[0:1] - out_0)).item() < 1e-5
    assert torch.max(torch.abs(out_mix[1:2] - out_1)).item() < 1e-5
    assert torch.max(torch.abs(out_mix[0] - out_mix[1])).item() > 1e-2


def test_constrained_option_logits_processor() -> None:
    letter_ids = [10, 20, 30, 40]
    legal_mask = torch.tensor([[True, False, True, False], [False, True, True, True]])
    proc = ConstrainedOptionLogitsProcessor(letter_ids, legal_mask)
    logits = torch.randn(2, 100)
    masked = proc(logits)

    assert torch.isfinite(masked[0, 10]) and torch.isfinite(masked[0, 30])
    assert torch.isneginf(masked[0, 20]) and torch.isneginf(masked[0, 40]) and torch.isneginf(masked[0, 0])
    assert torch.isneginf(masked[1, 10]) and torch.isfinite(masked[1, 20])


def test_voc_losses_and_temperature_calibration() -> None:
    torch.manual_seed(13)
    ek = FastExitModule(d_model=64, d_inner=32, d_proj=16, n_ctx_queries=2, n_heads=4)
    h_state = torch.randn(4, 8, 64)
    state_mask = torch.ones(4, 8, dtype=torch.bool)
    h_opts = torch.randn(4, 4, 3, 64)
    opt_tok_mask = torch.ones(4, 4, 3, dtype=torch.bool)
    opt_valid = torch.tensor([[True, True, True, True], [True, True, True, False], [False, False, False, False], [True, True, True, True]])
    legal = torch.tensor([[True, False, True, True], [True, True, True, False], [False, False, False, False], [True, True, True, True]])
    targets = torch.tensor([0, 2, -100, 1])
    is_norm = torch.tensor([0.0, 0.0, 1.0, 0.0])

    out = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid, legal)
    s1 = stage1_loss(out, targets, is_norm, legal, label_smoothing=0.05)
    assert torch.isfinite(s1["loss"])
    s1["loss"].backward()

    # Temperature scaling reduces NLL on overconfident synthetic logits
    overconf = torch.tensor([[8.0, 1.0, 0.0], [1.0, 8.0, 0.0], [0.0, 1.0, 8.0], [8.0, 6.0, 0.0]])
    m_cal = torch.ones(4, 3, dtype=torch.bool)
    y_cal = torch.tensor([0, 1, 2, 1])  # row 3 wrong -> overconfident!
    temp = fit_temperature_scaling(overconf, m_cal, y_cal)
    assert temp > 1.2

    # Unbiased VoC target uses realized hard argmax (not soft pi(y*))
    probs = torch.tensor([[0.50, 0.25, 0.25], [0.20, 0.60, 0.20]])
    l_m = torch.ones(2, 3, dtype=torch.bool)
    g = compute_unbiased_voc_targets(
        slow_returns=torch.tensor([1.0, 1.0]),
        fast_action_probs=probs,
        legal_mask=l_m,
        targets=torch.tensor([0, 0]),  # row 0 fast right (R_fast=1), row 1 fast wrong (R_fast=0)
        mean_think_tokens=torch.tensor([200.0, 200.0]),
        lambda_tok=0.0004,
        lambda_prefill=0.02,
    )
    assert abs(g[0].item() - (-0.10)) < 1e-5
    assert abs(g[1].item() - 0.90) < 1e-5

    # Stage 3 Huber + MarginRankingLoss
    ek.freeze_for_stage3_voc()
    ek.zero_grad(set_to_none=True)
    out2 = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid, legal)
    voc_t = torch.tensor([0.85, -0.10, float("nan"), 0.40])
    s3 = stage3_voc_loss(out2.voc_pred, voc_t, valid_mask=(legal.sum(-1) >= 2))
    assert torch.isfinite(s3["loss"])
    s3["loss"].backward()
