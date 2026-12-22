"""The cheaper Gate 2 training step must be the same training step."""

import torch

from scripts.train_upper_lora import length_batches, sft_loss
from src.fused_model import inject_upper_lora


def test_same_loss_and_gradients_as_the_plain_model_loss():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8))
    m.requires_grad_(False)
    inject_upper_lora(m, split_k=2, r=4, alpha=8.0, dropout=0.0)
    params = [p for p in m.parameters() if p.requires_grad]
    for p in params:
        torch.nn.init.normal_(p, std=0.05)
    ids = torch.randint(1, 120, (3, 20))
    mask, labels = torch.ones_like(ids), ids.clone()
    labels[:, :12] = -100
    mask[1, 15:], labels[1, 15:] = 0, -100
    batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}

    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    a = sft_loss(m, batch)
    ga = torch.autograd.grad(a, params)
    m.enable_input_require_grads()
    b = m(**batch).loss
    gb = torch.autograd.grad(b, params)
    assert torch.allclose(a, b, atol=1e-6)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(ga, gb)) and any(x.abs().sum() > 0 for x in ga)


def test_every_example_is_used_once_and_the_longest_go_first():
    n = torch.randint(10, 4000, (1003,)).tolist()
    got = length_batches(n, 4)
    assert sorted(i for b in got for i in b) == list(range(1003))
    assert min(n[i] for i in got[0]) >= sorted(n)[-4]
