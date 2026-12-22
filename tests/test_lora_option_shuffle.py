"""Gate 2 SFT must not teach option position, and must keep letter-based traces consistent."""

from __future__ import annotations

import torch

from scripts.train_upper_lora import SlowSFTDataset


class CharTokenizer:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return "".join(f"[{m['role']}]{m['content']}" for m in msgs) + ("[assistant]" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def _targets(trace: str) -> set[str]:
    row = {"state": "s", "options": ["red", "green", "blue"], "legal_mask": [True, True, False], "target_idx": 0, "trace": trace}
    ds = SlowSFTDataset([row], CharTokenizer())
    letters = set()
    for _ in range(40):
        text = "".join(map(chr, ds[0]["input_ids"].tolist()))
        letter = text.split("<action>")[1][0]
        assert f"{letter}: red" in text
        assert "options:\n- blue" in text
        letters.add(letter)
    return letters


def test_correct_option_visits_every_slot() -> None:
    torch.manual_seed(0)
    assert _targets("Red satisfies the rule.") == {"A", "B", "C"}


def test_letter_based_traces_keep_their_order() -> None:
    assert _targets("Option A satisfies the rule.") == {"A"}
