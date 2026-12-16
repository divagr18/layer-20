"""
Audited v2.1 training losses, temperature calibration, and VoC target utilities.

Implements:
- Stage 1 loss: label-smoothed CE on M_legal >= 2 decisions + independent ModeGate BCE.
- Post-Stage-1 temperature calibration on held-out `cal_voc`.
- Stage 3 unbiased VoC target: g(s) = R_slow_local - I[argmax(pi_k) == y*] - cost.
- Stage 3 VoC loss: Huber + Pairwise MarginRankingLoss (masked strictly to decisions).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.exit_module import FastExitOutput


def stage1_loss(
    out: FastExitOutput,
    target_idx: torch.Tensor,
    is_normal_llm: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    label_smoothing: float = 0.05,
    mode_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Stage 1 combined loss (Action Pointer CE + Independent ModeGate BCE).
    Action loss is strictly masked to valid decisions with M_legal >= 2 and target_idx >= 0.
    """
    m_legal = legal_mask.sum(dim=-1)
    valid_dec = (m_legal >= 2) & (target_idx >= 0) & (is_normal_llm < 0.5)

    if valid_dec.any() and out.action_logits.shape[1] >= 2:
        logits_v = out.action_logits[valid_dec].float()
        targets_v = target_idx[valid_dec]
        legal_v = legal_mask[valid_dec]

        # Legal-aware label smoothing (never puts smoothing mass on illegal options!)
        log_probs = F.log_softmax(logits_v, dim=-1)
        # Replace -inf * 0 = NaN safely on illegal slots
        log_probs_safe = torch.where(legal_v, log_probs, torch.zeros_like(log_probs))
        nll = -log_probs_safe.gather(dim=-1, index=targets_v.unsqueeze(-1)).squeeze(-1)

        if label_smoothing > 0.0:
            m_v = legal_v.sum(dim=-1).float().clamp_min(1.0)
            smooth_loss = -(log_probs_safe * legal_v.float()).sum(dim=-1) / m_v
            ce_per_item = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
        else:
            ce_per_item = nll
        action_loss = ce_per_item.mean()
    else:
        action_loss = out.mode_logit.new_zeros((), dtype=torch.float32)

    mode_loss = F.binary_cross_entropy_with_logits(
        out.mode_logit.float(),
        is_normal_llm.float(),
    )
    total = action_loss + mode_weight * mode_loss
    return {
        "loss": total,
        "action_loss": action_loss.detach(),
        "mode_loss": mode_loss.detach(),
    }


def fit_temperature_scaling(
    raw_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_iter: int = 50,
) -> float:
    """
    Fit scalar calibration temperature T > 0 on held-out `cal_voc` minimizing NLL.
    """
    valid = (legal_mask.sum(dim=-1) >= 2) & (targets >= 0)
    if not valid.any():
        return 1.0

    logits_v = raw_logits[valid].detach().float()
    mask_v = legal_mask[valid]
    targets_v = targets[valid].long()

    log_t = torch.zeros(1, dtype=torch.float32, device=logits_v.device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.1, 10.0)
        scaled = (logits_v / temp).masked_fill(~mask_v, float("-inf"))
        loss = F.cross_entropy(scaled, targets_v)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item())


def compute_unbiased_voc_targets(
    slow_returns: torch.Tensor,
    fast_action_probs: torch.Tensor,
    legal_mask: torch.Tensor,
    targets: torch.Tensor,
    mean_think_tokens: torch.Tensor,
    *,
    lambda_tok: float = 0.0004,
    lambda_prefill: float = 0.02,
) -> torch.Tensor:
    """
    Compute unbiased cost-adjusted Value of Computation on held-out `cal_voc`:
      g(s) = R_slow_local(s) - I[argmax_{m in A_legal} pi_k(m|s) == y*] - lambda_tok * c_bar - lambda_prefill
    """
    masked_probs = fast_action_probs.detach().float().masked_fill(~legal_mask, -1.0)
    fast_preds = masked_probs.argmax(dim=-1)
    r_fast = (fast_preds == targets).float()
    return (
        slow_returns.float()
        - r_fast
        - lambda_tok * mean_think_tokens.float()
        - lambda_prefill
    )


def stage3_voc_loss(
    voc_pred: torch.Tensor,
    voc_targets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    delta: float = 0.25,
    rank_weight: float = 0.3,
    min_gap: float = 0.25,
) -> dict[str, torch.Tensor]:
    """
    Stage 3 VoC regressor loss: Huber regression + Pairwise MarginRankingLoss
    on pairs where |g(s_i) - g(s_j)| > min_gap so dynamic throttling orders
    high-regret traps strictly above routine ticks.
    """
    pred = voc_pred.float()
    targ = voc_targets.float()
    if valid_mask is not None:
        m = valid_mask & torch.isfinite(targ)
        if not m.any():
            z = pred.sum() * 0.0
            return {"loss": z, "huber_loss": z.detach(), "rank_loss": z.detach()}
        pred = pred[m]
        targ = targ[m]

    huber = F.huber_loss(pred, targ, delta=delta)

    # Pairwise ranking over all ordered pairs (i, j) with targ[i] - targ[j] > min_gap
    n = pred.shape[0]
    if n >= 2 and rank_weight > 0.0:
        t_diff = targ.unsqueeze(1) - targ.unsqueeze(0)  # [N, N]
        pair_mask = t_diff > min_gap
        if pair_mask.any():
            p_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
            # Soft margin loss: push p_diff >= margin whenever t_diff > min_gap
            margin = (t_diff * 0.5).clamp(0.1, 0.5)
            rank_loss = F.relu(margin - p_diff)[pair_mask].mean()
        else:
            rank_loss = pred.new_zeros(())
    else:
        rank_loss = pred.new_zeros(())

    total = huber + rank_weight * rank_loss
    return {
        "loss": total,
        "huber_loss": huber.detach(),
        "rank_loss": rank_loss.detach(),
    }
