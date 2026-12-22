"""Packed single-pass Fix 1A: equivalence, batch independence, layer cost, runner parity, fp32 training."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cuda_graph_runner import CudaGraphedGate1
from src.exit_module import FastExitModule
from src.fused_model import ScaledLoraLinear
from src.packed_prefix import encode_packed_batch
from src.prompt_format import PretokenizedSample, collate_pretokenized_batch

K = 3
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def backbone():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _sample(t_s: int, opt_lens: list[int], seed: int) -> PretokenizedSample:
    g = torch.Generator().manual_seed(seed)
    draw = lambda n: torch.randint(1, 200, (n,), generator=g).tolist()
    return PretokenizedSample(draw(t_s), [draw(n) for n in opt_lens], [True] * len(opt_lens), 0 if opt_lens else -100, not opt_lens)


def _hidden(backbone, samples):
    return encode_packed_batch(backbone, collate_pretokenized_batch(samples), [K], CPU)[K]


def test_matches_running_each_option_as_its_own_sequence(backbone) -> None:
    s = _sample(17, [5, 9, 3], 1)
    h_s, h_o = _hidden(backbone, [s])
    for m, opt in enumerate(s.option_ids):
        with torch.no_grad():
            ref = backbone.model(torch.tensor([s.state_ids + opt]), output_hidden_states=True).hidden_states[K][0]
        assert torch.allclose(h_s[0], ref[:17], atol=1e-5)
        assert torch.allclose(h_o[0, m, : len(opt)], ref[17:], atol=1e-5)


def test_batch_mates_do_not_change_a_request(backbone) -> None:
    short, long, normal = _sample(6, [4, 7], 2), _sample(40, [3, 8, 5, 2], 3), _sample(20, [], 4)
    alone_s, alone_o = _hidden(backbone, [short])
    both_s, both_o = _hidden(backbone, [long, short, normal])
    assert torch.allclose(alone_s[0], both_s[1, :6], atol=1e-5)
    for m, opt in enumerate(short.option_ids):
        assert torch.allclose(alone_o[0, m, : len(opt)], both_o[1, m, : len(opt)], atol=1e-5)


def test_uses_k_layer_calls_not_2k(backbone) -> None:
    calls: list[int] = []
    hooks = [l.register_forward_hook(lambda *a: calls.append(1)) for l in backbone.model.layers]
    _hidden(backbone, [_sample(10, [4, 4], 5)])
    for h in hooks:
        h.remove()
    assert len(calls) == K


def test_padded_runner_matches_batch_path(backbone) -> None:
    torch.manual_seed(1)
    ek = FastExitModule(d_model=64, d_inner=32, d_proj=16, n_ctx_queries=2, n_heads=4).eval()
    s = _sample(11, [4, 6, 2], 6)
    batch = collate_pretokenized_batch([s])
    h_s, h_o = encode_packed_batch(backbone, batch, [K], CPU)[K]
    with torch.no_grad():
        ref = ek(h_s, batch["state_mask"], h_o, batch["opt_tok_mask"], batch["opt_valid_mask"], batch["legal_mask"])
    runner = CudaGraphedGate1(backbone, ek, K, max_state_len=32, max_options=5, max_opt_len=8, device="cpu")
    res = runner.run(s.state_ids, s.option_ids, s.legal_mask)
    assert torch.allclose(torch.tensor(res.action_probs), ref.action_probs[0].float(), atol=1e-5)
    empty = runner.run(s.state_ids, [], [])
    assert empty.mode == "NORMAL_LLM"


def test_fp32_head_and_lora_train_on_bf16_inputs() -> None:
    torch.manual_seed(2)
    ek = FastExitModule(d_model=64, d_inner=32, d_proj=16, n_ctx_queries=2, n_heads=4)
    opt = torch.optim.AdamW(ek.parameters(), lr=3e-4)
    before = ek.norm_in.weight.detach().clone()
    for _ in range(5):
        out = ek(torch.randn(2, 6, 64).bfloat16(), torch.ones(2, 6, dtype=torch.bool), torch.randn(2, 3, 4, 64).bfloat16())
        torch.nn.functional.cross_entropy(out.action_logits, torch.tensor([0, 2])).backward()
        opt.step()
        opt.zero_grad()
    assert ek.norm_in.weight.dtype == torch.float32
    assert (ek.norm_in.weight != before).float().mean() > 0.9

    lora = ScaledLoraLinear(torch.nn.Linear(16, 16, bias=False).bfloat16(), r=4, dropout=0.0)
    lora.lora_A.float()
    lora.lora_B.float()
    y = lora(torch.randn(2, 5, 16).bfloat16())
    assert y.dtype == torch.bfloat16
    y.float().sum().backward()
    assert lora.lora_B.weight.grad.dtype == torch.float32


def test_chat_format_shares_prefix_with_gate2_prompt() -> None:
    from src.prompt_format import format_gate1_texts, format_state_prefix

    state = format_state_prefix("s")
    chat_state, opts = format_gate1_texts(state, ["a", "b"], "chat")
    assert f"<|im_start|>user\n{state}\n<OPTIONS>".startswith(chat_state)
    assert len(opts) == 2 and all(o.endswith("</think>\n\n") for o in opts)
    assert format_gate1_texts(state, ["a"], "raw") == (state, ["<OPT>a</OPT>"])
