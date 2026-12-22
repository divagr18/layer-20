"""
Style 2 Fused Depth-Split Inference & Training Engine (v2.1).

Implements:
1. `ScaledLoraLinear`: per-sample dynamic LoRA (`scale: Tensor[B, 1, 1]` or scalar 0.0/1.0)
   injected STRICTLY on upper layers `split_k .. L-1`.
   - Zero adapters on layers `0 .. split_k-1` (Invariant 1).
   - Exact short-circuit when `scale == 0.0` (Invariant 2: bit-exact base NORMAL_LLM).
   - Single mixed-mode batch execution when some items are SLOW_DECISION (1.0) and
     others are NORMAL_LLM (0.0).
2. `DepthSplitFusedEngine`:
   - Works identically with HuggingFace `Qwen3ForCausalLM` (using `DynamicCache` and
     explicit `position_embeddings=(cos, sin)`) AND local lightweight causal RoPE
     models for CPU unit tests.
   - Implements Fix 1A (shared `<STATE>` KV prefix + parallel independent option
     encoding at identical RoPE positions) AND exact zero-recompute continuation
     from `H_k` through layers `split_k .. L-1`.
3. `ConstrainedOptionLogitsProcessor`: single-token legal letter mask (`A..P`)
   applied immediately after `<action>` during SLOW_DECISION decode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.exit_module import FastExitModule, FastExitOutput

UPPER_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class ScaledLoraLinear(nn.Module):
    """
    Per-sample dynamically scaled LoRA wrapper around a frozen nn.Linear.
    `active_scale` may be:
      - None or float 0.0 -> short-circuits completely (bit-identical to base_layer!)
      - float 1.0 -> full LoRA active for entire batch
      - Tensor[B] or Tensor[B, 1, 1] -> per-sample mixed-mode batching (0.0 vs 1.0)
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.lora_scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout)

        in_f = base_layer.in_features
        out_f = base_layer.out_features
        dtype = base_layer.weight.dtype
        device = base_layer.weight.device

        self.lora_A = nn.Linear(in_f, r, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(r, out_f, bias=False, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)

        self.active_scale: float | torch.Tensor | None = 1.0

    def _lora_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.drop(x).to(self.lora_A.weight.dtype)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        scale = self.active_scale
        if scale is None:
            return base_out
        if isinstance(scale, (int, float)):
            if scale == 0.0:
                return base_out
            delta = self._lora_delta(x) * (self.lora_scaling * float(scale))
            return base_out + delta.to(base_out.dtype)

        # Tensor per-sample scale: broadcast to [B, 1, ..., 1]
        if torch.all(scale == 0):
            return base_out
        s = scale.to(device=x.device, dtype=self.lora_A.weight.dtype)
        while s.ndim < x.ndim:
            s = s.unsqueeze(-1)
        delta = self._lora_delta(x) * (self.lora_scaling * s)
        return base_out + delta.to(base_out.dtype)


def _get_transformer_layers(backbone: nn.Module) -> nn.ModuleList:
    if hasattr(backbone, "model") and hasattr(backbone.model, "layers"):
        return backbone.model.layers
    if hasattr(backbone, "layers"):
        return backbone.layers
    raise AttributeError("Could not locate `.layers` or `.model.layers` on backbone")


def inject_upper_lora(
    backbone: nn.Module,
    split_k: int,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_names: Sequence[str] = UPPER_LORA_TARGETS,
) -> list[ScaledLoraLinear]:
    """
    Freeze entire backbone and inject `ScaledLoraLinear` STRICTLY on layers `split_k .. L-1`.
    Guarantees Invariant 1: zero adapters inside prefix layers `0 .. split_k-1`.
    """
    for p in backbone.parameters():
        p.requires_grad = False

    layers = _get_transformer_layers(backbone)
    num_layers = len(layers)
    if not (0 < split_k < num_layers):
        raise ValueError(f"split_k={split_k} must satisfy 0 < split_k < {num_layers}")

    wrapped: list[ScaledLoraLinear] = []
    for layer_idx in range(split_k, num_layers):
        layer = layers[layer_idx]
        for sub_name, module in list(layer.named_modules()):
            if not sub_name:
                continue
            leaf_name = sub_name.split(".")[-1]
            if leaf_name in target_names and isinstance(module, nn.Linear):
                parent_path = sub_name.rsplit(".", 1)[0] if "." in sub_name else ""
                parent = layer.get_submodule(parent_path) if parent_path else layer
                lora_mod = ScaledLoraLinear(module, r=r, alpha=alpha, dropout=dropout)
                setattr(parent, leaf_name, lora_mod)
                wrapped.append(lora_mod)
    return wrapped


def set_upper_lora_scale(backbone: nn.Module, scale: float | torch.Tensor | None) -> int:
    """Set dynamic per-sample or scalar scale on all `ScaledLoraLinear` modules."""
    count = 0
    for mod in backbone.modules():
        if isinstance(mod, ScaledLoraLinear):
            mod.active_scale = scale
            count += 1
    return count


def verify_no_prefix_lora(backbone: nn.Module, split_k: int) -> None:
    """Assert Invariant 1: ZERO ScaledLoraLinear or trainable params in layers 0..split_k-1."""
    layers = _get_transformer_layers(backbone)
    for idx in range(split_k):
        for name, mod in layers[idx].named_modules():
            if isinstance(mod, ScaledLoraLinear):
                raise AssertionError(f"Invariant 1 violated: ScaledLoraLinear found in prefix layer {idx} ({name})")
        for pname, p in layers[idx].named_parameters():
            if p.requires_grad:
                raise AssertionError(f"Invariant 1 violated: trainable param in prefix layer {idx} ({pname})")


class ConstrainedOptionLogitsProcessor:
    """
    Masks vocabulary logits strictly to the legal single-token option letters (A..P)
    immediately after `<action>` is emitted during SLOW_DECISION decode.
    """

    def __init__(self, letter_token_ids: Sequence[int], legal_mask: torch.Tensor) -> None:
        self.letter_token_ids = list(letter_token_ids)
        self.legal_mask = legal_mask.bool()  # [B, M]

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask next-token logits [B, V] to legal option letter IDs only."""
        bsz, vocab = logits.shape
        out = torch.full_like(logits, float("-inf"))
        m = self.legal_mask.shape[1]
        for b in range(bsz):
            for idx in range(m):
                if self.legal_mask[b, idx]:
                    tok_id = self.letter_token_ids[idx]
                    if 0 <= tok_id < vocab:
                        out[b, tok_id] = logits[b, tok_id]
        return out


@dataclass
class RoutingDecision:
    modes: list[str]            # per-sample: "FAST_DECISION" | "SLOW_DECISION" | "NORMAL_LLM"
    fast_actions: torch.Tensor  # [B] argmax legal action index (-1 when M_legal == 0)
    exit_output: FastExitOutput


class DepthSplitFusedEngine(nn.Module):
    """
    Unified split-forward engine supporting:
    - HuggingFace `Qwen3ForCausalLM` (via `DynamicCache` + `rotary_emb`)
    - Local lightweight `CausalLM` test models exposing `.model.{embed_tokens, rotary_emb, layers, norm}` + `.lm_head`
    """

    def __init__(
        self,
        backbone: nn.Module,
        exit_module: FastExitModule | None,
        split_k: int,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.exit_module = exit_module
        self.split_k = split_k

    @property
    def inner_model(self) -> nn.Module:
        return self.backbone.model if hasattr(self.backbone, "model") else self.backbone

    @property
    def layers(self) -> nn.ModuleList:
        return self.inner_model.layers

    def _build_hf_causal_mask(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_len: int,
    ) -> torch.Tensor:
        """Build 4D additive causal attention mask [B, 1, T_cur, T_tot] compatible with Qwen3 layers."""
        bsz, t_cur, _ = hidden.shape
        t_tot = past_len + t_cur
        device = hidden.device
        dtype = hidden.dtype

        q_idx = torch.arange(t_cur, device=device).unsqueeze(1) + past_len
        k_idx = torch.arange(t_tot, device=device).unsqueeze(0)
        allowed = k_idx <= q_idx  # [T_cur, T_tot]
        mask = torch.zeros((bsz, 1, t_cur, t_tot), dtype=dtype, device=device)
        mask = mask.masked_fill(~allowed[None, None, :, :], torch.finfo(dtype).min)

        if attention_mask is not None:
            # attention_mask: [B, T_tot] (1/True for valid tokens)
            pad_mask = ~attention_mask.bool()
            mask = mask.masked_fill(pad_mask[:, None, None, :], torch.finfo(dtype).min)
        return mask

    def forward_prefix_layers(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        position_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run frozen prefix layers `0 .. split_k-1`, returning H_k and updated KV cache."""
        model = self.inner_model
        hidden = model.embed_tokens(input_ids)
        bsz, t_cur, _ = hidden.shape
        device = hidden.device

        past_len = 0
        if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
            past_len = past_key_values.get_seq_length(layer_idx=0)
        elif isinstance(past_key_values, list) and past_key_values and past_key_values[0] is not None:
            past_len = past_key_values[0][0].shape[2]

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + t_cur, device=device).unsqueeze(0).expand(bsz, -1)
        cache_position = torch.arange(past_len, past_len + t_cur, device=device)
        position_embeddings = model.rotary_emb(hidden, position_ids)
        causal_mask = self._build_hf_causal_mask(hidden, attention_mask, past_len)

        is_list_cache = isinstance(past_key_values, list)
        new_list_cache: list[Any] | None = (
            list(past_key_values) if is_list_cache else ([] if past_key_values is None and not hasattr(model, "_uses_hf_cache") else None)
        )

        for layer_idx in range(self.split_k):
            layer = self.layers[layer_idx]
            if new_list_cache is not None:
                pkv = past_key_values[layer_idx] if (is_list_cache and layer_idx < len(past_key_values)) else None
                hidden, kv = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=pkv,
                    position_embeddings=position_embeddings,
                    cache_position=cache_position,
                )
                if layer_idx < len(new_list_cache):
                    new_list_cache[layer_idx] = kv
                else:
                    new_list_cache.append(kv)
            else:
                out = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=past_key_values is not None,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                hidden = out[0] if isinstance(out, tuple) else out

        return {
            "h_k": hidden,
            "past_key_values": new_list_cache if new_list_cache is not None else past_key_values,
            "position_ids": position_ids,
            "position_embeddings": position_embeddings,
            "causal_mask": causal_mask,
            "cache_position": cache_position,
        }

    def forward_upper_layers(
        self,
        prefix_state: dict[str, Any],
        *,
        lora_scale: float | torch.Tensor = 0.0,
    ) -> dict[str, Any]:
        """
        Zero-recompute continuation from H_k through layers `split_k .. L-1` + norm + lm_head.
        """
        set_upper_lora_scale(self.backbone, lora_scale)
        model = self.inner_model
        hidden = prefix_state["h_k"]
        past_key_values = prefix_state["past_key_values"]
        position_ids = prefix_state["position_ids"]
        position_embeddings = prefix_state["position_embeddings"]
        causal_mask = prefix_state["causal_mask"]
        cache_position = prefix_state["cache_position"]

        is_list_cache = isinstance(past_key_values, list)
        num_layers = len(self.layers)

        for layer_idx in range(self.split_k, num_layers):
            layer = self.layers[layer_idx]
            if is_list_cache:
                pkv = past_key_values[layer_idx] if layer_idx < len(past_key_values) else None
                hidden, kv = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=pkv,
                    position_embeddings=position_embeddings,
                    cache_position=cache_position,
                )
                if layer_idx < len(past_key_values):
                    past_key_values[layer_idx] = kv
                else:
                    past_key_values.append(kv)
            else:
                out = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=past_key_values is not None,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                hidden = out[0] if isinstance(out, tuple) else out

        hidden = model.norm(hidden)
        logits = self.backbone.lm_head(hidden)
        return {
            "logits": logits,
            "h_final": hidden,
            "past_key_values": past_key_values,
        }

    def route_batch(
        self,
        exit_out: FastExitOutput,
        legal_mask: torch.Tensor,
        *,
        tau_mode: float = 0.5,
        tau_budget: float = 0.0,
        tau_safety_margin: float = 0.08,
    ) -> RoutingDecision:
        """Apply v2.1 branching-factor-invariant 3-mode routing rule."""
        bsz = exit_out.mode_prob.shape[0]
        m_legal = legal_mask.sum(dim=-1)
        modes: list[str] = []
        fast_actions = torch.full((bsz,), -1, dtype=torch.long, device=exit_out.mode_prob.device)

        for b in range(bsz):
            ml = int(m_legal[b].item())
            if ml == 0 or float(exit_out.mode_prob[b].item()) > tau_mode:
                modes.append("NORMAL_LLM")
                continue
            fast_actions[b] = int(exit_out.action_probs[b].argmax().item())
            voc = float(exit_out.voc_pred[b].item())
            margin = float(exit_out.u_k[b, 1].item())
            if voc > tau_budget or (ml >= 2 and margin < tau_safety_margin):
                modes.append("SLOW_DECISION")
            else:
                modes.append("FAST_DECISION")

        return RoutingDecision(modes=modes, fast_actions=fast_actions, exit_output=exit_out)
