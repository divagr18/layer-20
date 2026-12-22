"""Handing a case from Gate 1 to Gate 2 or 3 must reuse work without changing the result."""

from __future__ import annotations

import pytest
import torch

from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.handoff import continue_from_gate1, gate1_forward, generate_from_gate1
from src.packed_prefix import encode_packed_batch
from src.prompt_format import PretokenizedSample, collate_pretokenized_batch

K, CPU = 2, torch.device("cpu")


@pytest.fixture(scope="module")
def model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=16)).eval()
    for mod in inject_upper_lora(m, split_k=K, r=4, alpha=8.0, dropout=0.0):
        torch.nn.init.normal_(mod.lora_B.weight if hasattr(mod.lora_B, "weight") else mod.lora_B, std=0.05)
    return m.eval()


@pytest.fixture(scope="module")
def head():
    torch.manual_seed(1)
    return FastExitModule(d_model=64, d_inner=32).eval()


STATE, OPTS, REST = list(range(1, 30)), [[40, 41, 42], [50, 51], [60, 61, 62, 63]], [70, 71, 72, 73, 74]


def _batch():
    return collate_pretokenized_batch([PretokenizedSample(STATE, OPTS, [True] * 3, 0, False)], permute_options=False)


def test_gate1_answer_is_the_same_as_the_trained_path(model, head):
    b = _batch()
    out, _ = gate1_forward(model, head, b, K, CPU)
    h_s, h_o = encode_packed_batch(model, b, [K], CPU)[K]
    with torch.no_grad():
        ref = head(h_s, b["state_mask"], h_o, b["opt_tok_mask"], b["opt_valid_mask"], b["legal_mask"])
    assert torch.allclose(out.action_probs, ref.action_probs, atol=1e-5)


@pytest.mark.parametrize("scale", [0.0, 1.0])
@pytest.mark.parametrize("prompt,expect", [(STATE + REST, 29), (STATE[:20] + [99] + REST, 20), ([150] + STATE + REST, 0), (STATE[:12], 11)])
def test_handoff_equals_a_full_prefill(model, head, scale, prompt, expect):
    _, g1 = gate1_forward(model, head, _batch(), K, CPU)
    logits, cache, reused = continue_from_gate1(model, prompt, g1, lora_scale=scale)
    set_upper_lora_scale(model, scale)
    with torch.no_grad():
        ref = model(torch.tensor([prompt]), use_cache=True)
    assert reused == expect
    assert torch.allclose(logits, ref.logits[0, -1], atol=1e-4)
    for i in range(5):
        for a, b in zip((cache.layers[i].keys, cache.layers[i].values), (ref.past_key_values.layers[i].keys, ref.past_key_values.layers[i].values)):
            assert a.shape == b.shape and torch.allclose(a, b, atol=1e-4)


def test_generated_tokens_match_normal_generation(model, head):
    prompt = STATE + REST
    _, g1 = gate1_forward(model, head, _batch(), K, CPU)
    got, _ = generate_from_gate1(model, prompt, g1, lora_scale=1.0, max_new_tokens=12, eos_id=199, pad_id=0)
    set_upper_lora_scale(model, 1.0)
    ids = torch.tensor([prompt])
    ref = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12, eos_token_id=199, pad_token_id=0)
    assert got == ref[0, len(prompt):].tolist()


def test_only_new_tokens_go_through_the_lower_layers(model, head):
    _, g1 = gate1_forward(model, head, _batch(), K, CPU)
    seen = []
    hooks = [l.register_forward_hook(lambda m, a, o: seen.append(a[0].shape[1])) for l in model.model.layers]
    continue_from_gate1(model, STATE + REST, g1, lora_scale=1.0)
    [h.remove() for h in hooks]
    assert seen == [5, 5, 34, 34, 34]
