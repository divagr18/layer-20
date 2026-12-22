"""
Gate 1 -> Gate 2 / Gate 3 handoff that reuses the state work instead of encoding the prompt again.

Gate 1 runs layers `0 .. k-1` over `[state | options]` and keeps that pass's KV cache and hidden states.
The state comes first and never attends to the options, so its slice of both is exactly what a plain
prompt starting with the same tokens would produce. On escalation only the tokens after the shared start
go through layers `0 .. k-1`; layers `k ..` then run over the whole prompt, with or without the LoRA.

Needs the `chat` Gate 1 format: `raw` starts with `<STATE>`, the other gates with `<|im_start|>user`, so
nothing would be shared. The overlap is found by comparing tokens, so a mismatch costs time, never accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.fused_model import set_upper_lora_scale
from src.packed_prefix import build_packed_layout, gather_options, packed_attention_mask


@dataclass
class Gate1State:
    state_ids: list[int]
    h_state: torch.Tensor  # [1, T_s, D] after layer k
    cache: Any             # DynamicCache holding layers 0..k-1 of the packed pass
    k: int


def _layers(model: nn.Module, h: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor | None, cache: Any, start: int, stop: int) -> torch.Tensor:
    emb = model.rotary_emb(h, pos)
    for layer in model.layers[start:stop]:
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=emb, past_key_values=cache, use_cache=True, cache_position=pos[0])
        h = out[0] if isinstance(out, tuple) else out
    return h


@torch.no_grad()
def gate1_forward(backbone: nn.Module, exit_module: nn.Module, batch: dict[str, Any], k: int, device: torch.device) -> tuple[Any, Gate1State]:
    """One request (batch of 1): Gate 1's output plus everything needed to continue from it."""
    from transformers import DynamicCache

    if batch["state_ids"].shape[0] != 1:
        raise ValueError("gate1_forward takes one request at a time")
    model = backbone.model
    tok_mask = batch["opt_tok_mask"] & batch["opt_valid_mask"].unsqueeze(-1)
    lay = build_packed_layout(batch["state_ids"], batch["state_mask"], batch["opt_ids"], tok_mask)
    cache = DynamicCache()
    mask = packed_attention_mask(lay.segment_ids.to(device), model.embed_tokens.weight.dtype)
    h = _layers(model, model.embed_tokens(lay.input_ids.to(device)), lay.position_ids.to(device), mask, cache, 0, k)
    n = int(batch["state_mask"].sum())
    h_state, o_mask = h[:, :n], tok_mask.to(device)
    h_opts = gather_options(h, lay.opt_index.to(device)) * o_mask.unsqueeze(-1)
    out = exit_module(h_state, batch["state_mask"][:, :n].to(device), h_opts, o_mask, batch["opt_valid_mask"].to(device), batch["legal_mask"].to(device))
    return out, Gate1State(batch["state_ids"][0, :n].tolist(), h_state, cache, k)


def shared_prefix_len(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@torch.no_grad()
def continue_from_gate1(backbone: nn.Module, prompt_ids: list[int], g1: Gate1State, *, lora_scale: float) -> tuple[torch.Tensor, Any, int]:
    """Prefill `prompt_ids`, reusing Gate 1's work. Returns (last-token logits, full KV cache, tokens reused).

    Consumes `g1.cache`: call it once per Gate 1 pass.
    """
    model = backbone.model
    device, dtype = g1.h_state.device, g1.h_state.dtype
    total = len(prompt_ids)
    reused = min(shared_prefix_len(g1.state_ids, prompt_ids), total - 1)
    g1.cache.crop(reused)

    pos = torch.arange(total, device=device).unsqueeze(0)
    q = pos[0, reused:]
    mask = torch.zeros((1, 1, total - reused, total), dtype=dtype, device=device)
    mask.masked_fill_(pos > q.unsqueeze(1), torch.finfo(dtype).min)
    rest = model.embed_tokens(torch.tensor([prompt_ids[reused:]], device=device))
    h_rest = _layers(model, rest, pos[:, reused:], mask, g1.cache, 0, g1.k)

    set_upper_lora_scale(backbone, lora_scale)
    h = torch.cat([g1.h_state[:, :reused], h_rest], dim=1)
    # No mask = the same causal attention path a normal full prefill takes
    h = _layers(model, h, pos, None, g1.cache, g1.k, len(model.layers))
    return backbone.lm_head(model.norm(h[:, -1:]))[0, -1], g1.cache, reused


@torch.no_grad()
def generate_from_gate1(backbone: nn.Module, prompt_ids: list[int], g1: Gate1State, *, lora_scale: float, max_new_tokens: int, eos_id: int, pad_id: int) -> tuple[list[int], int]:
    """Greedy answer after a handoff. Returns (new token ids, tokens reused)."""
    logits, cache, reused = continue_from_gate1(backbone, prompt_ids, g1, lora_scale=lora_scale)
    first = int(logits.argmax())
    if first == eos_id or max_new_tokens == 1:
        return [first], reused
    ids = torch.tensor([prompt_ids + [first]], device=logits.device)
    out = backbone.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=cache, do_sample=False, max_new_tokens=max_new_tokens - 1, eos_token_id=eos_id, pad_token_id=pad_id)
    return out[0, len(prompt_ids):].tolist(), reused
