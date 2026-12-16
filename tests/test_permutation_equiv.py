"""
End-to-end verification tests for Style 2 v2.1 FastExitModule (E_k) & prompt_format.py.

Uses a genuine causal RoPE + QK-Norm Transformer prefix (not fake permuted tensors!)
to prove:
1. Fix 1A (shared <STATE> KV cache + parallel option batching at identical RoPE
   positions) achieves exact end-to-end permutation equivariance (<1e-5 FP32).
2. Negative control: naive single-pass causal concatenation breaks equivariance.
3. Zero NaNs / Infs in forward + backward across mixed batches with M_legal in {0, 1, 2, 8}.
4. Illegal options have EXACTLY 0.0 effect on legal probabilities, h_ctx_tilde, u_k, VoC.
5. Stage 3 & Stage 4 freeze / stop-gradient invariants hold strictly.
6. Mahalanobis OOD distance separates ID vs OOD without altering ModeGateMLP.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.exit_module import FastExitModule, RMSNorm, SwiGLU
from src.prompt_format import (
    collate_pretokenized_batch,
    permute_sample_tokens,
    pretokenize_sample,
)


def apply_rope(x: torch.Tensor, pos_ids: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Standard Rotary Position Embedding on x: [B, H, T, D], pos_ids: [T]."""
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    freqs = torch.einsum("t,f->tf", pos_ids.float(), inv_freq)  # [T, D/2]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.empty_like(x, dtype=torch.float32)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.to(x.dtype)


class CausalRoPELayer(nn.Module):
    """Minimal Qwen3-like causal decoder layer with QK-Norm, RoPE, and KV caching."""

    def __init__(self, d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_model * 2)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t_cur, d = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(bsz, t_cur, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(bsz, t_cur, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, pos_ids)
        k = apply_rope(k, pos_ids)

        if past_kv is not None:
            pk, pv = past_kv
            k_full = torch.cat([pk, k], dim=2)
            v_full = torch.cat([pv, v], dim=2)
            t_past = pk.shape[2]
        else:
            k_full, v_full = k, v
            t_past = 0

        t_tot = k_full.shape[2]
        scores = torch.matmul(q.float(), k_full.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask: query at index i can attend to all past tokens [0..t_past-1] and current [0..i]
        q_idx = torch.arange(t_cur, device=x.device).unsqueeze(1) + t_past
        k_idx = torch.arange(t_tot, device=x.device).unsqueeze(0)
        causal_mask = k_idx <= q_idx
        scores = scores.masked_fill(~causal_mask[None, None, :, :], float("-inf"))

        w = torch.softmax(scores, dim=-1).to(v.dtype)
        out = torch.matmul(w, v_full).transpose(1, 2).contiguous().view(bsz, t_cur, d)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, (k_full, v_full)


class MiniQwenPrefix(nn.Module):
    """2-layer causal RoPE prefix implementing Fix 1A shared-<STATE> + batched-option encoding."""

    def __init__(self, vocab_size: int = 512, d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([CausalRoPELayer(d_model, n_heads) for _ in range(2)])

    def encode_fix1a(
        self,
        state_ids: torch.Tensor,
        opt_ids_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fix 1A:
        1. Run layers 0..k-1 ONCE on state_ids [1, T_s] -> cache KV_state.
        2. Run layers 0..k-1 on each option attending ONLY to KV_state + itself
           at identical RoPE positions [T_s, T_s + L_m).
        """
        t_s = state_ids.shape[1]
        h_s = self.embed(state_ids)
        pos_s = torch.arange(t_s, device=state_ids.device)
        kv_state: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            h_s, kv = layer(h_s, pos_s, past_kv=None)
            kv_state.append(kv)

        m = len(opt_ids_list)
        max_l = max(o.shape[1] for o in opt_ids_list)
        h_opts = h_s.new_zeros((1, m, max_l, h_s.shape[-1]))
        opt_tok_mask = torch.zeros((1, m, max_l), dtype=torch.bool, device=state_ids.device)

        for idx, o_ids in enumerate(opt_ids_list):
            lo = o_ids.shape[1]
            h_o = self.embed(o_ids)
            pos_o = torch.arange(t_s, t_s + lo, device=state_ids.device)
            for layer, kv in zip(self.layers, kv_state):
                h_o, _ = layer(h_o, pos_o, past_kv=kv)
            h_opts[0, idx, :lo] = h_o[0]
            opt_tok_mask[0, idx, :lo] = True

        return h_s, h_opts, opt_tok_mask

    def encode_naive_concat(
        self,
        state_ids: torch.Tensor,
        opt_ids_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Naive single-pass causal concatenation (demonstrates causal leakage bug)."""
        seq = torch.cat([state_ids, *opt_ids_list], dim=1)
        h = self.embed(seq)
        pos = torch.arange(seq.shape[1], device=seq.device)
        for layer in self.layers:
            h, _ = layer(h, pos, past_kv=None)

        t_s = state_ids.shape[1]
        h_s = h[:, :t_s]
        m = len(opt_ids_list)
        max_l = max(o.shape[1] for o in opt_ids_list)
        h_opts = h.new_zeros((1, m, max_l, h.shape[-1]))
        opt_tok_mask = torch.zeros((1, m, max_l), dtype=torch.bool, device=state_ids.device)
        cursor = t_s
        for idx, o_ids in enumerate(opt_ids_list):
            lo = o_ids.shape[1]
            h_opts[0, idx, :lo] = h[0, cursor : cursor + lo]
            opt_tok_mask[0, idx, :lo] = True
            cursor += lo
        return h_s, h_opts, opt_tok_mask


@pytest.mark.parametrize("num_options", [2, 4, 8, 12])
def test_end_to_end_fix1a_exact_permutation_equivariance(num_options: int) -> None:
    torch.manual_seed(42 + num_options)
    prefix = MiniQwenPrefix(vocab_size=256, d_model=128, n_heads=4).eval()
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4).eval()
    ek.fit_mahalanobis(torch.randn(32, 64))

    state_ids = torch.randint(1, 250, (1, 18))
    opt_ids_list = [torch.randint(1, 250, (1, 4 + (i % 5))) for i in range(num_options)]
    legal_list = [True] * num_options
    if num_options >= 4:
        legal_list[1] = False  # Include an illegal option under permutation

    perm = list(range(num_options))
    random.Random(100 + num_options).shuffle(perm)
    perm_opts = [opt_ids_list[i] for i in perm]
    perm_legal = [legal_list[i] for i in perm]

    with torch.no_grad():
        h_s1, h_o1, m_o1 = prefix.encode_fix1a(state_ids, opt_ids_list)
        out1 = ek(
            h_s1,
            torch.ones((1, 18), dtype=torch.bool),
            h_o1,
            m_o1,
            torch.ones((1, num_options), dtype=torch.bool),
            torch.tensor([legal_list], dtype=torch.bool),
        )

        h_s2, h_o2, m_o2 = prefix.encode_fix1a(state_ids, perm_opts)
        out2 = ek(
            h_s2,
            torch.ones((1, 18), dtype=torch.bool),
            h_o2,
            m_o2,
            torch.ones((1, num_options), dtype=torch.bool),
            torch.tensor([perm_legal], dtype=torch.bool),
        )

    perm_idx = torch.tensor(perm, dtype=torch.long)
    expected_probs = out1.action_probs[:, perm_idx]
    assert torch.max(torch.abs(out2.action_probs - expected_probs)).item() < 1e-5
    assert torch.max(torch.abs(out2.h_ctx - out1.h_ctx)).item() < 1e-5
    assert torch.max(torch.abs(out2.h_ctx_tilde - out1.h_ctx_tilde)).item() < 1e-5
    assert torch.max(torch.abs(out2.mode_logit - out1.mode_logit)).item() < 1e-5
    assert torch.max(torch.abs(out2.u_k - out1.u_k)).item() < 1e-5
    assert torch.max(torch.abs(out2.voc_pred - out1.voc_pred)).item() < 1e-5


def test_negative_control_naive_causal_concat_breaks_equivariance() -> None:
    """Confirms the reviewer's finding: naive causal concatenation is NOT permutation-equivariant."""
    torch.manual_seed(7)
    prefix = MiniQwenPrefix(vocab_size=256, d_model=128, n_heads=4).eval()
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4).eval()

    state_ids = torch.randint(1, 250, (1, 16))
    opt_ids_list = [torch.randint(1, 250, (1, 8)) for _ in range(6)]
    perm = [5, 2, 0, 4, 1, 3]
    perm_opts = [opt_ids_list[i] for i in perm]

    with torch.no_grad():
        h_s1, h_o1, m_o1 = prefix.encode_naive_concat(state_ids, opt_ids_list)
        out1 = ek(h_s1, torch.ones((1, 16), dtype=torch.bool), h_o1, m_o1)

        h_s2, h_o2, m_o2 = prefix.encode_naive_concat(state_ids, perm_opts)
        out2 = ek(h_s2, torch.ones((1, 16), dtype=torch.bool), h_o2, m_o2)

    perm_idx = torch.tensor(perm, dtype=torch.long)
    diff = torch.max(torch.abs(out2.action_probs - out1.action_probs[:, perm_idx])).item()
    assert diff > 1e-3, f"Expected naive causal concat to break equivariance, got diff={diff}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_nans_forward_and_backward_across_all_m_legal(dtype: torch.dtype) -> None:
    """Mixed batch with M_legal = 0 (NORMAL_LLM), M_legal = 0 (all illegal), M_legal = 1, M_legal = 2, M_legal = 6."""
    torch.manual_seed(11)
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4).to(dtype)
    ek.fit_mahalanobis(torch.randn(32, 64))

    bsz, ts, m_max, l_max = 5, 14, 6, 7
    h_state = torch.randn(bsz, ts, 128, dtype=dtype)
    state_mask = torch.ones(bsz, ts, dtype=torch.bool)
    state_mask[0, 10:] = False

    h_opts = torch.randn(bsz, m_max, l_max, 128, dtype=dtype)
    opt_tok_mask = torch.zeros(bsz, m_max, l_max, dtype=torch.bool)
    opt_valid_mask = torch.zeros(bsz, m_max, dtype=torch.bool)
    legal_mask = torch.zeros(bsz, m_max, dtype=torch.bool)

    # Row 0: NORMAL_LLM (M = 0)
    # Row 1: M = 3 options, all illegal (M_legal = 0)
    opt_valid_mask[1, :3] = True
    opt_tok_mask[1, :3, :4] = True
    # Row 2: M = 3 options, only 1 legal (M_legal = 1 -> tests 0/log(1) guard!)
    opt_valid_mask[2, :3] = True
    opt_tok_mask[2, :3, :5] = True
    legal_mask[2, 1] = True
    # Row 3: M = 2 legal
    opt_valid_mask[3, :2] = True
    opt_tok_mask[3, :2, :6] = True
    legal_mask[3, :2] = True
    # Row 4: M = 6 legal
    opt_valid_mask[4, :6] = True
    opt_tok_mask[4, :6, :7] = True
    legal_mask[4, :6] = True

    out = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid_mask, legal_mask)

    for name, tensor in [
        ("raw_action_logits", out.raw_action_logits),
        ("action_probs", out.action_probs),
        ("mode_logit", out.mode_logit),
        ("mode_prob", out.mode_prob),
        ("voc_pred", out.voc_pred),
        ("u_k", out.u_k),
        ("h_ctx", out.h_ctx),
        ("h_ctx_tilde", out.h_ctx_tilde),
    ]:
        assert torch.isfinite(tensor).all(), f"Non-finite values in {name} for dtype={dtype}: {tensor}"

    # Verify M_legal = 1 uncertainty features specifically (delta_12 == 1.0, norm_ent == 0.0, logit_margin == 10.0)
    assert out.u_k[2, 0].item() == pytest.approx(1.0, abs=1e-4)
    assert out.u_k[2, 1].item() == pytest.approx(1.0, abs=1e-4)
    assert out.u_k[2, 2].item() == pytest.approx(0.0, abs=1e-6)
    assert out.u_k[2, 4].item() == pytest.approx(10.0, abs=1e-4)
    # Verify M_legal = 0 uncertainty features (all zero except d_Mahal)
    assert out.u_k[0, :6].abs().max().item() == 0.0
    assert out.u_k[0, 7].item() == 0.0

    # Stage 1 combined loss (action CE only on M_legal >= 2, mode BCE on all rows) + VoC Huber
    targets = torch.tensor([-100, -100, -100, 1, 4], dtype=torch.long)
    mode_targets = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    voc_targets = torch.tensor([0.0, 0.0, 0.0, 0.4, -0.1], dtype=torch.float32)

    ce_loss = F.cross_entropy(out.action_logits.float(), targets, ignore_index=-100)
    bce_loss = F.binary_cross_entropy_with_logits(out.mode_logit.float(), mode_targets)
    voc_mask = legal_mask.sum(dim=-1) >= 2
    voc_loss = F.huber_loss(out.voc_pred.float()[voc_mask], voc_targets[voc_mask])
    total = ce_loss + 0.5 * bce_loss + voc_loss
    assert torch.isfinite(total).all()
    total.backward()

    for pname, param in ek.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {pname} ({dtype})"

    # Also test pure M == 0 batch (h_opts=None)
    out_m0 = ek(h_state, state_mask, h_opts=None)
    assert out_m0.action_probs.shape == (bsz, 0)
    assert torch.isfinite(out_m0.mode_logit).all()
    assert torch.isfinite(out_m0.u_k).all()
    assert torch.isfinite(out_m0.voc_pred).all()


def test_illegal_option_strict_isolation() -> None:
    """Mutating an illegal option's hidden states by +1000 must cause ZERO change anywhere."""
    torch.manual_seed(21)
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4).eval()
    ek.fit_mahalanobis(torch.randn(32, 64))

    h_state = torch.randn(2, 10, 128)
    state_mask = torch.ones(2, 10, dtype=torch.bool)
    h_opts = torch.randn(2, 4, 6, 128)
    opt_tok_mask = torch.ones(2, 4, 6, dtype=torch.bool)
    opt_valid_mask = torch.ones(2, 4, dtype=torch.bool)
    legal_mask = torch.tensor([[True, False, True, True], [True, True, False, True]])

    h_opts_perturbed = h_opts.clone()
    h_opts_perturbed[0, 1] += 1000.0  # illegal option in row 0
    h_opts_perturbed[1, 2] -= 1000.0  # illegal option in row 1

    with torch.no_grad():
        out1 = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid_mask, legal_mask)
        out2 = ek(h_state, state_mask, h_opts_perturbed, opt_tok_mask, opt_valid_mask, legal_mask)

    assert torch.max(torch.abs(out1.action_probs - out2.action_probs)).item() == 0.0
    assert torch.max(torch.abs(out1.h_ctx_tilde - out2.h_ctx_tilde)).item() == 0.0
    assert torch.max(torch.abs(out1.mode_logit - out2.mode_logit)).item() == 0.0
    assert torch.max(torch.abs(out1.u_k - out2.u_k)).item() == 0.0
    assert torch.max(torch.abs(out1.voc_pred - out2.voc_pred)).item() == 0.0


def test_stage3_and_stage4_freeze_invariants() -> None:
    """Verify Stage 3 touches ONLY VoCHeadMLP, and Stage 4 never alters h_ctx or ModeGateMLP."""
    torch.manual_seed(33)
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4)
    ek.fit_mahalanobis(torch.randn(32, 64))

    h_state = torch.randn(4, 12, 128)
    state_mask = torch.ones(4, 12, dtype=torch.bool)
    h_opts = torch.randn(4, 4, 5, 128)
    opt_tok_mask = torch.ones(4, 4, 5, dtype=torch.bool)
    opt_valid_mask = torch.ones(4, 4, dtype=torch.bool)
    legal_mask = torch.ones(4, 4, dtype=torch.bool)

    # --- Stage 3: train VoCHeadMLP only ---
    ek.freeze_for_stage3_voc()
    ek.zero_grad(set_to_none=True)
    out = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid_mask, legal_mask)
    loss_voc = F.huber_loss(out.voc_pred, torch.tensor([0.3, -0.2, 0.5, -0.1]))
    loss_voc.backward()

    for name, p in ek.named_parameters():
        if name.startswith("voc_"):
            assert p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0
        else:
            assert not p.requires_grad and p.grad is None, f"Unexpected grad in Stage 3 on {name}"

    # --- Stage 4: flywheel updates ONLY option comparison & pointer head ---
    with torch.no_grad():
        mode_before = out.mode_logit.clone()
        h_ctx_before = out.h_ctx.clone()
        d_mahal_before = out.u_k[:, 6].clone()

    ek.freeze_for_stage4_flywheel()
    opt = torch.optim.AdamW([p for p in ek.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        out_f = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid_mask, legal_mask)
        loss_act = F.cross_entropy(out_f.action_logits, torch.tensor([0, 1, 2, 3]))
        loss_act.backward()
        opt.step()

    with torch.no_grad():
        out_after = ek(h_state, state_mask, h_opts, opt_tok_mask, opt_valid_mask, legal_mask)
    assert torch.max(torch.abs(out_after.mode_logit - mode_before)).item() == 0.0
    assert torch.max(torch.abs(out_after.h_ctx - h_ctx_before)).item() == 0.0
    assert torch.max(torch.abs(out_after.u_k[:, 6] - d_mahal_before)).item() == 0.0


def test_mahalanobis_separates_ood_and_decouples_from_mode_gate() -> None:
    torch.manual_seed(99)
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4).eval()
    h_state = torch.randn(4, 10, 128)
    state_mask = torch.ones(4, 10, dtype=torch.bool)

    with torch.no_grad():
        mode_before = ek(h_state, state_mask).mode_logit.clone()

    id_cluster = torch.randn(256, 64) * 0.5
    ek.fit_mahalanobis(id_cluster, reg=1e-2)

    with torch.no_grad():
        mode_after = ek(h_state, state_mask).mode_logit.clone()
        d_id = ek.compute_mahalanobis(torch.randn(32, 64) * 0.5).mean().item()
        d_ood = ek.compute_mahalanobis(torch.randn(32, 64) * 0.5 + 4.0).mean().item()

    # Fitting Mahalanobis must have ZERO effect on ModeGateMLP (fixes reviewer temporal paradox!)
    assert torch.max(torch.abs(mode_after - mode_before)).item() == 0.0
    assert d_ood > 3.0 * d_id, f"Expected OOD Mahalanobis >> ID, got d_id={d_id:.2f}, d_ood={d_ood:.2f}"


def test_pretokenize_permute_and_collate_roundtrip() -> None:
    encode = lambda s: [1 + (ord(c) % 200) for c in s[:32]]
    s_dec = pretokenize_sample(
        encode,
        "Prod alert: memory leak on v4.2",
        ["Scale out", "Rollback", "Restart", "Ignore"],
        legal_mask=[True, True, False, True],
        target_idx=1,
        is_normal_llm=False,
    )
    s_norm = pretokenize_sample(encode, "Explain how Raft consensus works", options=None, is_normal_llm=True)

    # Permuting tokens preserves target_idx and legal_mask alignment
    s_perm, perm = permute_sample_tokens(s_dec, perm=[2, 0, 3, 1])
    assert s_perm.target_idx == 3  # old idx 1 moved to slot 3
    assert s_perm.legal_mask == [False, True, True, True]
    assert s_perm.option_ids[3] == s_dec.option_ids[1]

    batch = collate_pretokenized_batch([s_dec, s_norm], permute_options=True, rng=random.Random(123))
    assert batch["state_ids"].shape[0] == 2
    assert batch["opt_valid_mask"][0].sum().item() == 4
    assert batch["opt_valid_mask"][1].sum().item() == 0
    assert batch["legal_mask"][0].sum().item() == 3
    assert batch["target_idx"][1].item() == -100
    assert batch["is_normal_llm"].tolist() == [0.0, 1.0]


def test_qwen3_4b_param_count_budget() -> None:
    ek = FastExitModule(d_model=2560, d_inner=1024, d_proj=512, n_ctx_queries=4, n_heads=8)
    n_params = sum(p.numel() for p in ek.parameters())
    assert 18_000_000 <= n_params <= 32_000_000, f"Unexpected E_k param count: {n_params:,}"
