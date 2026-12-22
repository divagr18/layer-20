"""
Style 2 Fast Exit Module (E_k) — Audited v2.1 Spec.

Key invariants guaranteed by construction:
1. Bottlenecked entry projection (d_model -> d_inner=1024, ~22M params for 4B).
2. State-only context pooler (h_ctx depends strictly on H_state, zero option leakage).
3. Vectorized per-option span pooler (zero Python loops, NaN-safe on empty/padded slots).
4. Legal-masked cross-option transformer (NO positional embeddings -> exact permutation
   equivariance; illegal options masked BEFORE attention so they never contaminate
   h_ctx_tilde or legal option representations).
5. Completely decoupled heads:
   - PointerActionHead: bilinear pointer + unary score + calibrated temperature.
   - ModeGateMLP: independent weights taking ONLY [h_ctx, has_options] (zero u_k / d_Mahal).
   - VoCHeadMLP: independent weights taking [stop_grad(h_ctx_tilde), stop_grad(u_k_safe)],
     initialized and trained strictly in Stage 3 after Mahalanobis OOD stats and T_cal are frozen.
6. Zero NaNs / Infs on M_legal in {0, 1, 2, ..., M_max} in both forward and backward passes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class StateContextPooler(nn.Module):
    """
    4 learned queries cross-attending strictly over H_state (read-only, option-invariant).
    """

    def __init__(
        self,
        d_inner: int = 1024,
        n_queries: int = 4,
        n_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_inner % n_heads != 0:
            raise ValueError(f"d_inner={d_inner} must be divisible by n_heads={n_heads}")
        self.d_inner = d_inner
        self.n_queries = n_queries
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads

        self.queries = nn.Parameter(torch.randn(1, n_queries, d_inner) * (d_inner**-0.5))
        self.norm_q = RMSNorm(d_inner)
        self.norm_kv = RMSNorm(d_inner)
        self.q_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.k_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.v_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.o_proj = nn.Linear(d_inner, d_inner, bias=False)

        self.norm_ff = RMSNorm(d_inner)
        self.ffn = SwiGLU(d_inner, d_inner * 2, dropout=dropout)
        self.norm_out = RMSNorm(d_inner)

    def forward(self, x_state: torch.Tensor, state_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_state: [B, T_s, d_inner]
            state_mask: Bool[B, T_s] (True for valid tokens)
        Returns:
            h_ctx: [B, d_inner]
        """
        bsz, ts, _ = x_state.shape
        q_in = self.queries.expand(bsz, -1, -1)
        q = self.q_proj(self.norm_q(q_in)).view(bsz, self.n_queries, self.n_heads, self.head_dim).transpose(1, 2)
        kv_in = self.norm_kv(x_state)
        k = self.k_proj(kv_in).view(bsz, ts, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, ts, self.n_heads, self.head_dim).transpose(1, 2)

        # Branchless CUDA-Graph-safe guard against an all-False state_mask row
        safe_mask = state_mask.clone()
        empty_rows = ~safe_mask.any(dim=-1)
        safe_mask[:, 0] = safe_mask[:, 0] | empty_rows

        attn_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_scores = attn_scores.masked_fill(~safe_mask[:, None, None, :], float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1).to(v.dtype)
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, self.n_queries, self.d_inner)

        h = q_in + self.o_proj(attn_out)
        h = h + self.ffn(self.norm_ff(h))
        h = self.norm_out(h).mean(dim=1)
        h = h.masked_fill(empty_rows.unsqueeze(-1), 0.0)
        return h


class OptionSpanPooler(nn.Module):
    """
    Vectorized shared-query attentive span pooler over padded option tensors.
    Zero Python loops; strictly NaN-safe when an option slot is padded/empty.
    """

    def __init__(self, d_inner: int = 1024) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.norm = RMSNorm(d_inner)
        self.q_opt = nn.Parameter(torch.randn(d_inner) * (d_inner**-0.5))

    def forward(
        self,
        x_opts: torch.Tensor,
        opt_tok_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_opts: [B, M, L, d_inner]
            opt_tok_mask: Bool[B, M, L]
        Returns:
            v_opts: [B, M, d_inner]
        """
        bsz, m_max, l_max, d = x_opts.shape
        if m_max == 0 or l_max == 0:
            return x_opts.new_zeros((bsz, m_max, d))

        x_norm = self.norm(x_opts)
        scores = torch.einsum("bmld,d->bml", x_norm.float(), self.q_opt.float()) / math.sqrt(d)

        has_tok = opt_tok_mask.any(dim=-1)  # [B, M]
        safe_mask = opt_tok_mask.clone()
        safe_mask[..., 0] = safe_mask[..., 0] | (~has_tok)

        scores = scores.masked_fill(~safe_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(x_opts.dtype)
        weights = weights * has_tok.unsqueeze(-1).to(x_opts.dtype)
        return torch.einsum("bml,bmld->bmd", weights, x_norm)


class CrossOptionBlock(nn.Module):
    """
    Position-free bidirectional transformer block over [h_ctx, v_0, ..., v_{M-1}].
    Illegal options are masked out BEFORE attention so they never influence h_ctx_tilde
    or any legal option's representation.
    """

    def __init__(
        self,
        d_inner: int = 1024,
        n_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_inner % n_heads != 0:
            raise ValueError(f"d_inner={d_inner} must be divisible by n_heads={n_heads}")
        self.d_inner = d_inner
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads

        self.type_ctx = nn.Parameter(torch.randn(1, 1, d_inner) * 0.02)
        self.type_opt = nn.Parameter(torch.randn(1, 1, d_inner) * 0.02)

        self.norm1 = RMSNorm(d_inner)
        self.qkv_proj = nn.Linear(d_inner, 3 * d_inner, bias=False)
        self.o_proj = nn.Linear(d_inner, d_inner, bias=False)

        self.norm2 = RMSNorm(d_inner)
        self.ffn = SwiGLU(d_inner, d_inner * 2, dropout=dropout)
        self.norm_out = RMSNorm(d_inner)

    def forward(
        self,
        h_ctx: torch.Tensor,
        v_opts: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h_ctx: [B, d_inner]
            v_opts: [B, M, d_inner]
            legal_mask: Bool[B, M] (True strictly for existing AND legal options)
        Returns:
            h_ctx_tilde: [B, d_inner]
            v_opts_tilde: [B, M, d_inner]
        """
        bsz, m_max, d = v_opts.shape
        ctx_tok = h_ctx.unsqueeze(1) + self.type_ctx  # [B, 1, d]

        if m_max == 0:
            c = ctx_tok
            seq_len = 1
            key_mask = torch.ones((bsz, 1), dtype=torch.bool, device=h_ctx.device)
        else:
            opt_toks = (v_opts + self.type_opt) * legal_mask.unsqueeze(-1).to(v_opts.dtype)
            c = torch.cat([ctx_tok, opt_toks], dim=1)  # [B, 1 + M, d]
            seq_len = 1 + m_max
            key_mask = torch.cat(
                [torch.ones((bsz, 1), dtype=torch.bool, device=h_ctx.device), legal_mask],
                dim=1,
            )  # [B, 1 + M]; column 0 is ALWAYS True -> never all -inf!

        h_norm = self.norm1(c)
        qkv = self.qkv_proj(h_norm).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(v.dtype)
        attn_out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)

        c = c + self.o_proj(attn_out)
        c = c + self.ffn(self.norm2(c))
        c = self.norm_out(c)

        h_ctx_tilde = c[:, 0]
        if m_max == 0:
            v_opts_tilde = v_opts
        else:
            v_opts_tilde = c[:, 1:] * legal_mask.unsqueeze(-1).to(c.dtype)
        return h_ctx_tilde, v_opts_tilde


class LatentDeliberationBlock(nn.Module):
    """
    Extension 2: Recurrent continuous-space deliberation at Layer k* (0 decode tokens!).

    Runs `n_steps` recurrent refinement iterations over `[h_ctx, v_0, ..., v_{M-1}]`,
    letting the model re-attend over `X_state` (the cached Layer-k state representations)
    and refine cross-option comparisons in continuous latent space via a gated residual
    update with a learned step embedding — while remaining strictly permutation-equivariant
    and illegal-option-isolated at every recurrent step!
    """

    def __init__(
        self,
        d_inner: int = 1024,
        n_heads: int = 8,
        max_steps: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        self.max_steps = max_steps

        self.step_embed = nn.Embedding(max_steps, d_inner)

        # Re-read state residual stream conditioned on current [h_ctx, v_0..v_{M-1}]
        self.norm_q = RMSNorm(d_inner)
        self.norm_kv = RMSNorm(d_inner)
        self.q_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.k_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.v_proj = nn.Linear(d_inner, d_inner, bias=False)
        self.o_proj = nn.Linear(d_inner, d_inner, bias=False)

        # Cross-option refinement block (position-free -> permutation-equivariant!)
        self.cross_opt = CrossOptionBlock(d_inner=d_inner, n_heads=n_heads, dropout=dropout)

        # Gated residual mixer (initialized near-zero so R=0 -> R>0 starts smoothly)
        self.gate_proj = nn.Linear(d_inner * 2, d_inner)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -2.0)

    def forward(
        self,
        h_ctx: torch.Tensor,
        v_opts: torch.Tensor,
        x_state: torch.Tensor,
        state_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        n_steps: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if n_steps <= 0:
            return h_ctx, v_opts
        if n_steps > self.max_steps:
            raise ValueError(f"n_steps={n_steps} exceeds max_steps={self.max_steps}")

        bsz, ts, d = x_state.shape
        m_max = v_opts.shape[1]

        # Pre-project state K/V once across all recurrent steps
        kv_in = self.norm_kv(x_state)
        k_s = self.k_proj(kv_in).view(bsz, ts, self.n_heads, self.head_dim).transpose(1, 2)
        v_s = self.v_proj(kv_in).view(bsz, ts, self.n_heads, self.head_dim).transpose(1, 2)

        safe_s_mask = state_mask.clone()
        empty_s = ~safe_s_mask.any(dim=-1)
        safe_s_mask[:, 0] = safe_s_mask[:, 0] | empty_s

        cur_ctx, cur_v = h_ctx, v_opts
        for step in range(n_steps):
            s_emb = self.step_embed.weight[step].view(1, 1, d)
            if m_max == 0:
                tokens = cur_ctx.unsqueeze(1) + s_emb
            else:
                tokens = torch.cat([cur_ctx.unsqueeze(1), cur_v], dim=1) + s_emb

            seq_len = tokens.shape[1]
            q = self.q_proj(self.norm_q(tokens)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q.float(), k_s.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~safe_s_mask[:, None, None, :], float("-inf"))
            w = torch.softmax(scores, dim=-1).to(v_s.dtype)
            re_read = torch.matmul(w, v_s).transpose(1, 2).contiguous().view(bsz, seq_len, d)
            re_read = self.o_proj(re_read)
            re_read = re_read.masked_fill(empty_s[:, None, None], 0.0)

            upd_ctx = cur_ctx + re_read[:, 0]
            upd_v = (cur_v + re_read[:, 1:]) * legal_mask.unsqueeze(-1).to(cur_v.dtype) if m_max > 0 else cur_v

            ref_ctx, ref_v = self.cross_opt(upd_ctx, upd_v, legal_mask)

            # Gated residual update
            g_ctx = torch.sigmoid(self.gate_proj(torch.cat([cur_ctx, ref_ctx], dim=-1)))
            cur_ctx = cur_ctx + g_ctx * (ref_ctx - cur_ctx)
            if m_max > 0:
                g_v = torch.sigmoid(self.gate_proj(torch.cat([cur_v, ref_v], dim=-1)))
                cur_v = (cur_v + g_v * (ref_v - cur_v)) * legal_mask.unsqueeze(-1).to(cur_v.dtype)

        return cur_ctx, cur_v


@dataclass
class FastExitOutput:
    action_logits: torch.Tensor      # [B, M] masked (-inf on illegal) raw logits / temperature
    raw_action_logits: torch.Tensor  # [B, M] unmasked finite raw logits
    action_probs: torch.Tensor       # [B, M] NaN-safe softmax probs (0.0 when M_legal == 0)
    mode_logit: torch.Tensor         # [B] logit for p(NORMAL_LLM)
    mode_prob: torch.Tensor          # [B] sigmoid(mode_logit)
    voc_pred: torch.Tensor           # [B] predicted net Value of Computation g_hat(s)
    u_k: torch.Tensor                # [B, 8] NaN-safe uncertainty & geometry features
    h_ctx: torch.Tensor              # [B, d_inner] option-invariant state summary
    h_ctx_tilde: torch.Tensor        # [B, d_inner] post-comparison context summary


class FastExitModule(nn.Module):
    """
    Complete v2.1 Fast Exit Module E_k attached read-only to frozen H_k.
    """

    def __init__(
        self,
        d_model: int = 2560,
        d_inner: int = 1024,
        d_proj: int = 512,
        n_ctx_queries: int = 4,
        n_heads: int = 8,
        dropout: float = 0.0,
        latent_steps: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_proj = d_proj
        self.latent_steps = latent_steps

        # 1. Bottlenecked entry projection
        self.norm_in = RMSNorm(d_model)
        self.proj_down = nn.Linear(d_model, d_inner, bias=False)

        # 2. State-only context pooler (option-invariant)
        self.ctx_pooler = StateContextPooler(
            d_inner=d_inner,
            n_queries=n_ctx_queries,
            n_heads=n_heads,
            dropout=dropout,
        )

        # 3. Vectorized per-option span pooler
        self.opt_pooler = OptionSpanPooler(d_inner=d_inner)

        # 4. Legal-masked cross-option comparison transformer
        self.cross_opt_block = CrossOptionBlock(
            d_inner=d_inner,
            n_heads=n_heads,
            dropout=dropout,
        )

        # 4b. Optional Extension 2: Recurrent Latent-Space Deliberation at Layer k*
        self.latent_delib = (
            LatentDeliberationBlock(d_inner=d_inner, n_heads=n_heads, max_steps=8, dropout=dropout)
            if latent_steps > 0
            else None
        )

        # 5. Head 1: Bilinear pointer action scorer
        self.ptr_q = nn.Linear(d_inner, d_proj, bias=False)
        self.ptr_k = nn.Linear(d_inner, d_proj, bias=False)
        self.ptr_unary = nn.Linear(d_inner, 1, bias=False)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

        # 6. Head 2: Independent ModeGateMLP (takes ONLY [h_ctx, has_options])
        self.mode_gate = nn.Sequential(
            nn.Linear(d_inner + 1, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

        # 7. Head 3: Independent VoCHeadMLP (takes ONLY [sg(h_ctx_tilde), sg(u_k_safe)])
        self.voc_in = nn.Linear(d_inner + 8, 512)
        self.voc_swiglu = SwiGLU(512, 1024, dropout=dropout)
        self.voc_norm = RMSNorm(512)
        self.voc_out = nn.Linear(512, 1)

        # Frozen Mahalanobis OOD buffers (fitted on cal_voc after Stage 1)
        self.register_buffer("mahal_mean", torch.zeros(d_inner, dtype=torch.float32))
        self.register_buffer("mahal_inv_cov", torch.eye(d_inner, dtype=torch.float32))
        self.register_buffer("mahal_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("mahal_fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_mahalanobis(self, h_ctx_samples: torch.Tensor, reg: float = 1e-2) -> None:
        """Fit regularized Mahalanobis OOD statistics on held-out ID decision h_ctx vectors."""
        x = h_ctx_samples.detach().to(dtype=torch.float64, device=self.mahal_mean.device)
        if x.ndim != 2 or x.shape[1] != self.d_inner or x.shape[0] < 2:
            raise ValueError(f"Expected [N>=2, {self.d_inner}] tensor, got {tuple(x.shape)}")
        mu = x.mean(dim=0)
        centered = x - mu.unsqueeze(0)
        cov = (centered.T @ centered) / max(x.shape[0] - 1, 1)
        cov_reg = cov + reg * torch.eye(self.d_inner, dtype=torch.float64, device=x.device)
        inv_cov = torch.linalg.inv(cov_reg)

        quad = torch.einsum("ni,ij,nj->n", centered, inv_cov, centered).clamp_min(0.0)
        dists = torch.sqrt(quad + 1e-6)
        scale = dists.mean().clamp_min(1e-3)

        self.mahal_mean.copy_(mu.float())
        self.mahal_inv_cov.copy_(inv_cov.float())
        self.mahal_scale.copy_(scale.float())
        self.mahal_fitted.fill_(True)

    def compute_mahalanobis(self, h_ctx: torch.Tensor) -> torch.Tensor:
        """Return normalized Mahalanobis OOD distance [B] (0.0 if unfitted)."""
        diff = h_ctx.detach().float() - self.mahal_mean.float().unsqueeze(0)
        quad = torch.einsum("bi,ij,bj->b", diff, self.mahal_inv_cov.float(), diff).clamp_min(0.0)
        dist = torch.sqrt(quad + 1e-6) / self.mahal_scale.float().clamp_min(1e-3)
        # Branchless: a Python bool() here would force a GPU sync and break CUDA Graph capture
        return torch.where(self.mahal_fitted, dist, torch.zeros_like(dist))

    def extract_uncertainty_features(
        self,
        scaled_raw_logits: torch.Tensor,
        probs: torch.Tensor,
        legal_mask: torch.Tensor,
        h_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute NaN-safe 8-dim branching-factor-invariant uncertainty/geometry vector u_k:
          [p_(1), delta_12, norm_entropy, log(M_legal), z_(1)-z_(2), LSE(z), d_Mahal, I[M_legal>0]]
        Strictly finite for M_legal in {0, 1, 2, ...}.
        """
        bsz, m_max = legal_mask.shape
        device = h_ctx.device
        m_legal = legal_mask.sum(dim=-1)  # [B] int64
        has_any = m_legal >= 1
        has_two = m_legal >= 2
        is_one = m_legal == 1

        d_mahal = self.compute_mahalanobis(h_ctx)  # [B] float32

        if m_max == 0:
            zeros = torch.zeros((bsz,), dtype=torch.float32, device=device)
            return torch.stack([zeros, zeros, zeros, zeros, zeros, zeros, d_mahal, zeros], dim=-1)

        probs_f = probs.detach().float()
        logits_f = scaled_raw_logits.detach().float()

        # Top-1 and Top-2 probabilities (safe when M_max == 1)
        p_masked = probs_f.masked_fill(~legal_mask, -1.0)
        z_masked = logits_f.masked_fill(~legal_mask, -1e9)
        if m_max >= 2:
            top2_p = torch.topk(p_masked, k=2, dim=-1).values
            top2_z = torch.topk(z_masked, k=2, dim=-1).values
            p1_raw, p2_raw = top2_p[:, 0], top2_p[:, 1]
            z1_raw, z2_raw = top2_z[:, 0], top2_z[:, 1]
        else:
            p1_raw = p_masked[:, 0]
            p2_raw = torch.zeros_like(p1_raw)
            z1_raw = z_masked[:, 0]
            z2_raw = torch.zeros_like(z1_raw)

        p1 = torch.where(has_any, p1_raw.clamp(0.0, 1.0), torch.zeros_like(p1_raw))
        delta_12 = torch.where(
            has_two,
            (p1_raw - p2_raw).clamp(0.0, 1.0),
            torch.where(is_one, torch.ones_like(p1_raw), torch.zeros_like(p1_raw)),
        )

        # Normalized entropy: guarded denominator >= log(2), zeroed when M_legal < 2
        ent = -(probs_f * torch.log(probs_f.clamp_min(1e-12)) * legal_mask.float()).sum(dim=-1)
        log_denom = torch.log(m_legal.clamp_min(2).float())
        norm_ent = torch.where(has_two, (ent / log_denom).clamp(0.0, 1.0), torch.zeros_like(ent))

        log_m = torch.where(has_any, torch.log(m_legal.clamp_min(1).float()), torch.zeros_like(ent))

        logit_margin = torch.where(
            has_two,
            (z1_raw - z2_raw).clamp(-50.0, 50.0),
            torch.where(is_one, torch.full_like(z1_raw, 10.0), torch.zeros_like(z1_raw)),
        )

        # Branchless CUDA-Graph-safe LSE: only compute over rows with at least one legal option
        safe_lse_mask = legal_mask.clone()
        safe_lse_mask[:, 0] = safe_lse_mask[:, 0] | (~has_any)
        lse_in = logits_f.masked_fill(~safe_lse_mask, float("-inf"))
        lse_raw = torch.logsumexp(lse_in, dim=-1)
        lse = torch.where(has_any, lse_raw, torch.zeros_like(lse_raw))

        has_legal_f = has_any.float()
        return torch.stack(
            [p1, delta_12, norm_ent, log_m, logit_margin, lse, d_mahal, has_legal_f],
            dim=-1,
        )

    def freeze_for_stage3_voc(self) -> None:
        """Freeze everything except the independent VoC regressor head."""
        for p in self.parameters():
            p.requires_grad = False
        for mod in (self.voc_in, self.voc_swiglu, self.voc_norm, self.voc_out):
            for p in mod.parameters():
                p.requires_grad = True

    def freeze_for_stage4_flywheel(self) -> None:
        """
        Freeze entry bottleneck, state pooler, ModeGateMLP, and VoC head so Stage 4
        adaptation never shifts Mode Gate or frozen Mahalanobis OOD embeddings.
        """
        for p in self.parameters():
            p.requires_grad = False
        for mod in (self.opt_pooler, self.cross_opt_block, self.ptr_q, self.ptr_k, self.ptr_unary):
            for p in mod.parameters():
                p.requires_grad = True

    def forward(
        self,
        h_state: torch.Tensor,
        state_mask: torch.Tensor,
        h_opts: torch.Tensor | None = None,
        opt_tok_mask: torch.Tensor | None = None,
        opt_valid_mask: torch.Tensor | None = None,
        legal_mask: torch.Tensor | None = None,
        latent_steps_override: int | None = None,
    ) -> FastExitOutput:
        """
        Args:
            h_state: [B, T_s, d_model]
            state_mask: Bool[B, T_s]
            h_opts: Optional[B, M, L, d_model] (None or M=0 for NORMAL_LLM)
            opt_tok_mask: Optional Bool[B, M, L]
            opt_valid_mask: Optional Bool[B, M]
            legal_mask: Optional Bool[B, M] (effective legality = opt_valid_mask & legal_mask)
        """
        # Follow the head's own precision, so an fp32 head can read a bf16 backbone
        dtype = self.proj_down.weight.dtype
        h_state = h_state.to(dtype)
        if h_opts is not None:
            h_opts = h_opts.to(dtype)
        bsz = h_state.shape[0]
        device = h_state.device

        # 1. Bottleneck state
        x_state = self.proj_down(self.norm_in(h_state))

        # 2. Option-invariant state context summary
        h_ctx = self.ctx_pooler(x_state, state_mask)  # [B, d_inner]

        # Handle M == 0 cleanly
        if h_opts is None or h_opts.shape[1] == 0:
            m_max = 0
            eff_valid = torch.zeros((bsz, 0), dtype=torch.bool, device=device)
            eff_legal = torch.zeros((bsz, 0), dtype=torch.bool, device=device)
            v_opts = h_ctx.new_zeros((bsz, 0, self.d_inner))
        else:
            m_max = h_opts.shape[1]
            if opt_tok_mask is None:
                opt_tok_mask = torch.ones(h_opts.shape[:3], dtype=torch.bool, device=device)
            if opt_valid_mask is None:
                opt_valid_mask = opt_tok_mask.any(dim=-1)
            if legal_mask is None:
                legal_mask = opt_valid_mask
            eff_valid = opt_valid_mask.bool()
            eff_legal = eff_valid & legal_mask.bool()

            x_opts = self.proj_down(self.norm_in(h_opts))
            v_opts = self.opt_pooler(x_opts, opt_tok_mask)  # [B, M, d_inner]

        # 4. Legal-masked cross-option comparison (+ optional recurrent latent deliberation)
        h_ctx_tilde, v_opts_tilde = self.cross_opt_block(h_ctx, v_opts, eff_legal)
        n_lat = self.latent_steps if latent_steps_override is None else latent_steps_override
        if self.latent_delib is not None and n_lat > 0:
            h_ctx_tilde, v_opts_tilde = self.latent_delib(
                h_ctx_tilde, v_opts_tilde, x_state, state_mask, eff_legal, n_steps=n_lat,
            )

        # 5. Bilinear pointer action scorer
        temp = self.temperature.clamp_min(1e-3).to(dtype=torch.float32)
        if m_max == 0:
            raw_logits = h_ctx.new_zeros((bsz, 0))
            scaled_raw = raw_logits
            masked_logits = raw_logits
            probs = raw_logits
        else:
            q_ctx = self.ptr_q(h_ctx_tilde)  # [B, d_proj]
            k_opts = self.ptr_k(v_opts_tilde)  # [B, M, d_proj]
            bilinear = torch.einsum("bd,bmd->bm", q_ctx.float(), k_opts.float()) / math.sqrt(self.d_proj)
            unary = self.ptr_unary(v_opts_tilde).squeeze(-1).float()
            raw_logits = (bilinear + unary).to(dtype)
            scaled_raw = (raw_logits.float() / temp).to(dtype)
            masked_logits = scaled_raw.masked_fill(~eff_legal, float("-inf"))

            # Branchless CUDA-Graph-safe softmax when M_legal == 0 for some rows in a mixed batch
            has_legal = eff_legal.any(dim=-1)  # [B]
            safe_mask = eff_legal.clone()
            safe_mask[:, 0] = safe_mask[:, 0] | (~has_legal)
            safe_logits = scaled_raw.float().masked_fill(~safe_mask, float("-inf"))
            probs = torch.softmax(safe_logits, dim=-1).to(dtype)
            probs = probs * has_legal.unsqueeze(-1).to(dtype) * eff_legal.to(dtype)

        # 6. Decoupled ModeGateMLP (depends strictly on [h_ctx, has_options])
        has_options = (eff_valid.sum(dim=-1, keepdim=True) > 0).to(dtype)
        mode_in = torch.cat([h_ctx, has_options], dim=-1)
        mode_logit = self.mode_gate(mode_in).squeeze(-1)
        mode_prob = torch.sigmoid(mode_logit.float()).to(dtype)

        # 7. Decoupled VoCHeadMLP (stop_grad on h_ctx_tilde and u_k_safe)
        u_k = self.extract_uncertainty_features(scaled_raw, probs, eff_legal, h_ctx)
        voc_in_vec = torch.cat([h_ctx_tilde.detach(), u_k.detach().to(dtype)], dim=-1)
        v_h = F.silu(self.voc_in(voc_in_vec))
        v_h = v_h + self.voc_swiglu(self.voc_norm(v_h))
        voc_pred = self.voc_out(v_h).squeeze(-1)

        return FastExitOutput(
            action_logits=masked_logits,
            raw_action_logits=raw_logits,
            action_probs=probs,
            mode_logit=mode_logit,
            mode_prob=mode_prob,
            voc_pred=voc_pred,
            u_k=u_k,
            h_ctx=h_ctx,
            h_ctx_tilde=h_ctx_tilde,
        )
