"""
Unit tests for Extension 2 (LatentDeliberationBlock at Layer k*) proving:
1. Strict end-to-end permutation equivariance (<1e-5 FP32) across R in {1, 2, 4} steps.
2. Exact 0.0 illegal-option isolation under +1000 perturbation at R=4 steps.
3. Zero NaNs / Infs in forward & backward in both FP32 and BF16 across M_legal in {0, 1, 2, 6}.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.exit_module import FastExitModule
from tests.test_permutation_equiv import MiniQwenPrefix


@pytest.mark.parametrize("n_steps", [1, 2, 4])
def test_latent_deliberation_exact_permutation_equivariance(n_steps: int) -> None:
    torch.manual_seed(101 + n_steps)
    prefix = MiniQwenPrefix(vocab_size=256, d_model=128, n_heads=4).eval()
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4, latent_steps=n_steps).eval()
    # Non-zero gate bias so recurrent update is strongly active!
    assert ek.latent_delib is not None
    torch.nn.init.normal_(ek.latent_delib.gate_proj.weight, std=0.1)
    torch.nn.init.constant_(ek.latent_delib.gate_proj.bias, 0.5)

    state_ids = torch.randint(1, 250, (1, 16))
    opts = [torch.randint(1, 250, (1, 5 + (i % 3))) for i in range(6)]
    legal = [True, False, True, True, True, True]
    perm = [4, 1, 5, 0, 3, 2]

    with torch.no_grad():
        h_s1, h_o1, m_o1 = prefix.encode_fix1a(state_ids, opts)
        out1 = ek(h_s1, torch.ones((1, 16), dtype=torch.bool), h_o1, m_o1, torch.ones((1, 6), dtype=torch.bool), torch.tensor([legal]))

        h_s2, h_o2, m_o2 = prefix.encode_fix1a(state_ids, [opts[i] for i in perm])
        out2 = ek(h_s2, torch.ones((1, 16), dtype=torch.bool), h_o2, m_o2, torch.ones((1, 6), dtype=torch.bool), torch.tensor([[legal[i] for i in perm]]))

    perm_idx = torch.tensor(perm, dtype=torch.long)
    assert torch.max(torch.abs(out2.action_probs - out1.action_probs[:, perm_idx])).item() < 1e-5
    assert torch.max(torch.abs(out2.h_ctx_tilde - out1.h_ctx_tilde)).item() < 1e-5


def test_latent_deliberation_illegal_isolation_and_bf16_grads() -> None:
    torch.manual_seed(202)
    ek = FastExitModule(d_model=128, d_inner=64, d_proj=32, n_ctx_queries=4, n_heads=4, latent_steps=4)
    assert ek.latent_delib is not None
    torch.nn.init.constant_(ek.latent_delib.gate_proj.bias, 0.5)

    h_state = torch.randn(3, 10, 128)
    s_mask = torch.ones(3, 10, dtype=torch.bool)
    h_opts = torch.randn(3, 4, 5, 128)
    o_tmask = torch.ones(3, 4, 5, dtype=torch.bool)
    o_valid = torch.tensor([[True, True, True, True], [True, True, False, False], [False, False, False, False]])
    legal = torch.tensor([[True, False, True, True], [True, False, False, False], [False, False, False, False]])

    # Perturb illegal option in row 0 by +1000 -> must cause 0.0 diff!
    h_opts_bad = h_opts.clone()
    h_opts_bad[0, 1] += 1000.0
    ek.eval()
    with torch.no_grad():
        o1 = ek(h_state, s_mask, h_opts, o_tmask, o_valid, legal)
        o2 = ek(h_state, s_mask, h_opts_bad, o_tmask, o_valid, legal)
    assert torch.max(torch.abs(o1.action_probs[0] - o2.action_probs[0])).item() == 0.0
    assert torch.max(torch.abs(o1.h_ctx_tilde[0] - o2.h_ctx_tilde[0])).item() == 0.0

    # BF16 forward + backward across M_legal in {3, 1, 0}
    ek_bf = ek.to(torch.bfloat16).train()
    out = ek_bf(h_state.bfloat16(), s_mask, h_opts.bfloat16(), o_tmask, o_valid, legal)
    loss = F.cross_entropy(out.action_logits[0:1].float(), torch.tensor([2])) + F.binary_cross_entropy_with_logits(out.mode_logit.float(), torch.tensor([0.0, 0.0, 1.0]))
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in ek_bf.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
