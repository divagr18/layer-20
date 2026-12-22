"""
Single-pass Fix 1A prefix encoding shared by training, evaluation and CUDA Graph inference.

Each request is packed into one sequence `[state | opt_0 | opt_1 | ... | pad]`:
- State tokens attend causally to the state.
- Option tokens attend to their own request's state plus earlier tokens of the SAME option.
- Every option restarts at RoPE position `len(state)` of its OWN request, so neither
  option order nor batch-mates nor padding can move an option's position.

This is mathematically the same as encoding the state and then each option against the
state KV cache, but costs `k` decoder-layer calls instead of `2k`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class PackedLayout:
    input_ids: torch.Tensor     # [B, N]
    position_ids: torch.Tensor  # [B, N]
    segment_ids: torch.Tensor   # [B, N] 0 = state, m + 1 = option m, -1 = padding
    opt_index: torch.Tensor     # [B, M, L] packed index of each option token (0 where invalid)


def build_packed_layout(
    state_ids: torch.Tensor,
    state_mask: torch.Tensor,
    opt_ids: torch.Tensor,
    opt_tok_mask: torch.Tensor,
    *,
    pad_to: int | None = None,
) -> PackedLayout:
    """Pack right-padded state `[B, T_s]` and option `[B, M, L]` tensors into one sequence per row."""
    bsz, t_s = state_ids.shape
    m_max, l_max = opt_ids.shape[1], opt_ids.shape[2]
    dev = state_ids.device

    state_len = state_mask.sum(dim=1)
    opt_len = opt_tok_mask.sum(dim=2)
    starts = state_len.unsqueeze(1) + opt_len.cumsum(dim=1) - opt_len
    needed = int((state_len + opt_len.sum(dim=1)).max().item())
    n = needed if pad_to is None else pad_to
    if needed > n:
        raise ValueError(f"Packed length {needed} exceeds pad_to={n}")

    ids = torch.zeros((bsz, n), dtype=torch.long, device=dev)
    pos = torch.zeros((bsz, n), dtype=torch.long, device=dev)
    seg = torch.full((bsz, n), -1, dtype=torch.long, device=dev)
    opt_index = torch.zeros((bsz, m_max, l_max), dtype=torch.long, device=dev)

    b, t = torch.where(state_mask)
    ids[b, t] = state_ids[b, t]
    pos[b, t] = t
    seg[b, t] = 0

    if m_max > 0 and l_max > 0:
        b, m, l = torch.where(opt_tok_mask)
        dest = starts[b, m] + l
        ids[b, dest] = opt_ids[b, m, l]
        pos[b, dest] = state_len[b] + l
        seg[b, dest] = m + 1
        opt_index[b, m, l] = dest
    return PackedLayout(ids, pos, seg, opt_index)


def packed_attention_mask(segment_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Additive `[B, 1, N, N]` mask: causal, and visible only within state or the same option."""
    n = segment_ids.shape[1]
    idx = torch.arange(n, device=segment_ids.device)
    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)
    key, query = segment_ids.unsqueeze(1), segment_ids.unsqueeze(2)
    allowed = causal.unsqueeze(0) & ((key == 0) | ((key == query) & (key > 0)))
    mask = torch.zeros(allowed.shape, dtype=dtype, device=segment_ids.device)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)


def run_packed_layers(
    model: nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    k_grid: list[int],
) -> dict[int, torch.Tensor]:
    """Run layers `0 .. max(k_grid) - 1` once and return the hidden state after each requested depth."""
    h = model.embed_tokens(input_ids)
    pos_emb = model.rotary_emb(h, position_ids)
    out_by_k: dict[int, torch.Tensor] = {}
    for layer_idx in range(max(k_grid)):
        out = model.layers[layer_idx](
            h,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=pos_emb,
            use_cache=False,
        )
        h = out[0] if isinstance(out, tuple) else out
        if (layer_idx + 1) in k_grid:
            out_by_k[layer_idx + 1] = h
    return out_by_k


def gather_options(h: torch.Tensor, opt_index: torch.Tensor) -> torch.Tensor:
    """`[B, N, D]` -> `[B, M, L, D]`. Invalid slots hold arbitrary values; mask them with opt_tok_mask."""
    bsz, m, l = opt_index.shape
    flat = opt_index.reshape(bsz, m * l, 1).expand(-1, -1, h.shape[-1])
    return h.gather(1, flat).view(bsz, m, l, h.shape[-1])


@torch.no_grad()
def encode_packed_batch(
    backbone: nn.Module,
    batch: dict[str, Any],
    k_grid: list[int],
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    """Return `{k: (H_state [B, T_s, D], H_opts [B, M, L, D] or None)}` from one frozen pass."""
    model = backbone.model
    state_ids, state_mask = batch["state_ids"], batch["state_mask"]
    tok_mask = batch["opt_tok_mask"] & batch["opt_valid_mask"].unsqueeze(-1)
    layout = build_packed_layout(state_ids, state_mask, batch["opt_ids"], tok_mask)

    dtype = model.embed_tokens.weight.dtype
    attn = packed_attention_mask(layout.segment_ids.to(device), dtype)
    hidden = run_packed_layers(model, layout.input_ids.to(device), layout.position_ids.to(device), attn, k_grid)

    t_s = state_ids.shape[1]
    s_keep = state_mask.to(device).unsqueeze(-1)
    o_keep = tok_mask.to(device).unsqueeze(-1)
    opt_index = layout.opt_index.to(device)
    has_opts = bool(tok_mask.any())

    result: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    for k, h in hidden.items():
        h_state = h.new_zeros((h.shape[0], t_s, h.shape[-1]))
        n = min(t_s, h.shape[1])
        h_state[:, :n] = h[:, :n]
        h_state = h_state * s_keep
        result[k] = (h_state, gather_options(h, opt_index) * o_keep if has_opts else None)
    return result
