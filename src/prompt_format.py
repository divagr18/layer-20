"""
Style 2 prompt formatting, option permutation, and pre-tokenized batch collation.

Implements Fix 1A from PLAN.md (v2.1):
- Shared <STATE> prefix encoded once per request.
- Index-free <OPT>...</OPT> option spans (zero ordinal slot-ID leakage) encoded
  in parallel against the shared <STATE> KV cache at identical RoPE positions.
- Single-token option letters (A..P) reserved strictly for escalated SLOW_DECISION
  constrained decoding (<action>A</action> .. <action>P</action>).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

OPTION_LETTERS = "ABCDEFGHIJKLMNOP"
MAX_OPTIONS = len(OPTION_LETTERS)


def option_index_to_letter(idx: int) -> str:
    if not (0 <= idx < MAX_OPTIONS):
        raise ValueError(f"Option index {idx} out of range [0, {MAX_OPTIONS - 1}]")
    return OPTION_LETTERS[idx]


def letter_to_option_index(letter: str) -> int:
    clean = letter.strip().upper()
    if len(clean) != 1 or clean not in OPTION_LETTERS:
        raise ValueError(f"Invalid option letter: {letter!r}")
    return OPTION_LETTERS.index(clean)


def format_state_prefix(
    state: str,
    illegal_option_texts: Sequence[str] | None = None,
) -> str:
    """
    Format the shared <STATE> prefix.
    If external illegal options exist, explicitly list them inside <STATE> so
    SLOW_DECISION reasoning respects the exact same legality constraints as E_k.
    """
    body = state.strip()
    if illegal_option_texts:
        disallowed = "\n".join(f"- {opt.strip()}" for opt in illegal_option_texts)
        body = f"{body}\n\nUnavailable / Illegal options:\n{disallowed}"
    return f"<STATE>\n{body}\n</STATE>"


def format_option_span(option_text: str) -> str:
    """Format an index-free option span (no ordinal id='m' leakage)."""
    return f"<OPT>{option_text.strip()}</OPT>"


CHAT_USER = "<|im_start|>user\n"
CHAT_ANSWER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_gate1_texts(state_text: str, options: Sequence[str], prompt_format: str) -> tuple[str, list[str]]:
    """
    Text of the shared state segment and of each option segment.
      raw  : `<STATE>..</STATE>` then `<OPT>..</OPT>`
      chat : Qwen's own chat turns, with each option posed as a question the model is about to answer
    """
    if prompt_format == "raw":
        return state_text, [format_option_span(o) for o in options]
    if prompt_format != "chat":
        raise ValueError(f"Unknown prompt_format {prompt_format!r}")
    if not options:
        return f"{CHAT_USER}{state_text}{CHAT_ANSWER}", []
    return f"{CHAT_USER}{state_text}\n", [
        f"Proposed option: {o.strip()}\nIs this the best option for the state above?{CHAT_ANSWER}" for o in options
    ]


def format_slow_options_block(options: Sequence[str]) -> str:
    """
    Format concatenated options with single-token letters (A..P) for SLOW_DECISION
    escalation and Stage 2 Upper-LoRA SFT.
    """
    if len(options) > MAX_OPTIONS:
        raise ValueError(f"Too many options ({len(options)} > {MAX_OPTIONS})")
    lines = ["<OPTIONS>"]
    for i, opt in enumerate(options):
        lines.append(f"{OPTION_LETTERS[i]}: {opt.strip()}")
    lines.append("</OPTIONS>")
    return "\n".join(lines)


def format_slow_target(trace: str, target_idx: int) -> str:
    """Canonical Stage-2 SFT target: native <think>...</think> + single-token <action>X</action>."""
    letter = option_index_to_letter(target_idx)
    return f"<think>\n{trace.strip()}\n</think>\n<action>{letter}</action>"


@dataclass
class PretokenizedSample:
    """Offline pre-tokenized sample for fast 4-vCPU permutation collation."""

    state_ids: list[int]
    option_ids: list[list[int]]
    legal_mask: list[bool]
    target_idx: int  # -100 for NORMAL_LLM or samples without a valid target
    is_normal_llm: bool
    sample_id: str = ""
    voc_target: float | None = None


def pretokenize_sample(
    encode_fn: Callable[[str], list[int]],
    state: str,
    options: Sequence[str] | None = None,
    *,
    legal_mask: Sequence[bool] | None = None,
    target_idx: int = -100,
    is_normal_llm: bool = False,
    sample_id: str = "",
    voc_target: float | None = None,
    prompt_format: str = "raw",
) -> PretokenizedSample:
    """Tokenize <STATE> and each <OPT> once offline."""
    opts = list(options) if options else []
    if len(opts) > MAX_OPTIONS:
        raise ValueError(f"Too many options ({len(opts)} > {MAX_OPTIONS})")

    if legal_mask is None:
        lmask = [True] * len(opts)
    else:
        if len(legal_mask) != len(opts):
            raise ValueError("legal_mask length must match options length")
        lmask = [bool(x) for x in legal_mask]

    illegal_texts = [o for o, ok in zip(opts, lmask) if not ok]
    state_text = (
        format_state_prefix(state, illegal_texts or None)
        if opts
        else state.strip()
    )
    state_text, option_texts = format_gate1_texts(state_text, opts, prompt_format)
    state_ids = list(encode_fn(state_text))
    option_ids = [list(encode_fn(t)) for t in option_texts]

    if is_normal_llm or sum(lmask) < 2:
        resolved_target = -100
    else:
        if not (0 <= target_idx < len(opts)) or not lmask[target_idx]:
            raise ValueError(
                f"target_idx={target_idx} must point to a legal option (M={len(opts)}, legal={lmask})"
            )
        resolved_target = int(target_idx)

    return PretokenizedSample(
        state_ids=state_ids,
        option_ids=option_ids,
        legal_mask=lmask,
        target_idx=resolved_target,
        is_normal_llm=bool(is_normal_llm),
        sample_id=sample_id,
        voc_target=voc_target,
    )


def permute_sample_tokens(
    sample: PretokenizedSample,
    perm: Sequence[int] | None = None,
    rng: random.Random | None = None,
) -> tuple[PretokenizedSample, list[int]]:
    """
    Permute option order purely on pre-tokenized ID lists (zero BPE overhead).
    Returns (permuted_sample, perm) where new_opt[i] = old_opt[perm[i]].
    """
    m = len(sample.option_ids)
    if m <= 1:
        return sample, list(range(m))

    if perm is None:
        p = list(range(m))
        (rng or random).shuffle(p)
    else:
        p = list(perm)
        if sorted(p) != list(range(m)):
            raise ValueError(f"Invalid permutation {p} for M={m}")

    new_option_ids = [sample.option_ids[old_i] for old_i in p]
    new_legal_mask = [sample.legal_mask[old_i] for old_i in p]
    if sample.target_idx >= 0:
        new_target_idx = p.index(sample.target_idx)
    else:
        new_target_idx = sample.target_idx

    return (
        PretokenizedSample(
            state_ids=sample.state_ids,
            option_ids=new_option_ids,
            legal_mask=new_legal_mask,
            target_idx=new_target_idx,
            is_normal_llm=sample.is_normal_llm,
            sample_id=sample.sample_id,
            voc_target=sample.voc_target,
        ),
        p,
    )


def collate_pretokenized_batch(
    samples: Sequence[PretokenizedSample],
    *,
    pad_token_id: int = 0,
    permute_options: bool = False,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """
    Collate variable-length states and variable-M options into padded tensors.
    Handles mixed batches containing NORMAL_LLM (M=0), M=1, and M>=2 decision samples.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")

    proc: list[PretokenizedSample] = []
    perms: list[list[int]] = []
    for s in samples:
        if permute_options and len(s.option_ids) > 1:
            ps, p = permute_sample_tokens(s, rng=rng)
            proc.append(ps)
            perms.append(p)
        else:
            proc.append(s)
            perms.append(list(range(len(s.option_ids))))

    bsz = len(proc)
    max_ts = max(len(s.state_ids) for s in proc)
    max_m = max((len(s.option_ids) for s in proc), default=0)
    max_lo = max(
        (len(opt) for s in proc for opt in s.option_ids),
        default=0,
    )

    state_ids = torch.full((bsz, max_ts), pad_token_id, dtype=torch.long)
    state_mask = torch.zeros((bsz, max_ts), dtype=torch.bool)

    opt_ids = torch.full((bsz, max_m, max_lo), pad_token_id, dtype=torch.long)
    opt_tok_mask = torch.zeros((bsz, max_m, max_lo), dtype=torch.bool)
    opt_valid_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    legal_mask = torch.zeros((bsz, max_m), dtype=torch.bool)

    target_idx = torch.full((bsz,), -100, dtype=torch.long)
    is_normal_llm = torch.zeros((bsz,), dtype=torch.float32)
    voc_targets = torch.full((bsz,), float("nan"), dtype=torch.float32)

    for b, s in enumerate(proc):
        ts = len(s.state_ids)
        state_ids[b, :ts] = torch.tensor(s.state_ids, dtype=torch.long)
        state_mask[b, :ts] = True

        for m, o_ids in enumerate(s.option_ids):
            lo = len(o_ids)
            if lo > 0:
                opt_ids[b, m, :lo] = torch.tensor(o_ids, dtype=torch.long)
                opt_tok_mask[b, m, :lo] = True
            opt_valid_mask[b, m] = True
            legal_mask[b, m] = bool(s.legal_mask[m])

        target_idx[b] = s.target_idx
        is_normal_llm[b] = 1.0 if s.is_normal_llm else 0.0
        if s.voc_target is not None:
            voc_targets[b] = float(s.voc_target)

    return {
        "state_ids": state_ids,
        "state_mask": state_mask,
        "opt_ids": opt_ids,
        "opt_tok_mask": opt_tok_mask,
        "opt_valid_mask": opt_valid_mask,
        "legal_mask": legal_mask,
        "target_idx": target_idx,
        "is_normal_llm": is_normal_llm,
        "voc_targets": voc_targets,
        "perms": perms,
    }
