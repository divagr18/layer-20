"""
Publication-Grade Rigorous Evaluation Suite (`scripts/eval_rigorous.py`).

Directly answers ALL 6 peer-review criticisms, ALL 3 technical checks, and BOTH extensions:
  1. Zero-decoding vs Early-Exit isolation: E_12, E_20, E_28, E_36, LatentDelib(R=1,2,4),
     Stock Qwen3-4B Non-Thinking 1-Token baseline, and Gate 2 <think>.
  2. 6-Router Head-to-Head at matched compute (5%, 10%, 15%, 25%, 40% esc):
     Random, Top-2 Margin, Normalized Entropy, Mahalanobis, VoC (Ours), and Oracle.
  3. Untouched Public Benchmarks (MMLU-Pro, ARC, OBQA, CSQA, BoolQ, SciQ) vs Synthetic.
  4. Full-split evaluation (all 2,406 val_id + 344 val_ood_traps + 160 val_ood_easy)
     with 10,000-resample Paired Bootstrap 95% CIs and Exact Two-Sided McNemar p-values.
  5. 2x2 Easy/Hard x ID/OOD Disentanglement Matrix (proves VoC != dumb OOD shift detector).
  6. End-to-End 3-Permutation Flip Rate (Gate 1 vs Gate 2 Slow Path vs Full Fusion).
  7. Technical Details:
     - Exact State-Prefix Reuse % vs Option-Prefix Recompute % (tokens & ms).
     - Strict bitwise `torch.equal` verification of `scale=0.0` NORMAL_LLM vs Stock Qwen3-4B
       + normal-prompt latency/TPS overhead vs unmodified stock Qwen3-4B.
  8. Progressive 4-Depth Adaptive Exit Cascade (L12 -> L20 -> L28 -> L36 -> <think>).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.calibrate_voc import parse_action_letter
from scripts.train_layer_sweep import extract_fix1a_multi_layer_hidden
from src.exit_module import FastExitModule
from src.fused_model import DepthSplitFusedEngine, inject_upper_lora, set_upper_lora_scale
from src.prompt_format import (
    OPTION_LETTERS,
    collate_pretokenized_batch,
    format_slow_options_block,
    format_state_prefix,
    pretokenize_sample,
)


# ---------------------------------------------------------------------------
# Exact Statistical Tests (Zero External Dependencies)
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    a_ok: list[int],
    b_ok: list[int],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """10,000-resample paired bootstrap 95% CI on mean(a_ok) - mean(b_ok)."""
    a = np.asarray(a_ok, dtype=np.float64)
    b = np.asarray(b_ok, dtype=np.float64)
    n = len(a)
    if n == 0:
        return {"n": 0, "diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    diff = float(np.mean(a - b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = np.mean(a[idx] - b[idx], axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n": int(n),
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "diff": round(diff, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def mcnemar_exact_p(a_ok: list[int], b_ok: list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test on discordant pairs (a=1,b=0 vs a=0,b=1)."""
    a_only = sum(1 for x, y in zip(a_ok, b_ok) if x == 1 and y == 0)
    b_only = sum(1 for x, y in zip(a_ok, b_ok) if x == 0 and y == 1)
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        # Two-sided exact binomial tail P(Bin(n_disc, 0.5) <= k) * 2
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0**n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "a_wins": a_only,
        "b_wins": b_only,
        "discordant": n_disc,
        "p_value": round(p_val, 6),
    }


def evaluate_six_routers(items: list[dict[str, Any]], budgets: tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.40)) -> dict[str, Any]:
    """
    Compare 6 routers at exact matched escalation rates:
      random, top2_margin, norm_entropy, mahalanobis, voc (ours), oracle.
    """
    n = len(items)
    if n == 0:
        return {}
    rng = np.random.default_rng(42)

    score_fns = {
        "random": [float(x) for x in rng.random(n)],
        "top2_margin": [1.0 - it["margin_12"] for it in items],
        "norm_entropy": [it["norm_entropy"] for it in items],
        "mahalanobis": [it["d_mahal"] for it in items],
        "voc_ours": [it["voc"] for it in items],
        "oracle": [float(it["slow_ok"] - it["fast_ok"]) for it in items],
    }

    fast_ok = [it["fast_ok"] for it in items]
    slow_ok = [it["slow_ok"] for it in items]
    table: dict[str, Any] = {
        "n": n,
        "always_fast": round(float(np.mean(fast_ok)), 4),
        "always_slow": round(float(np.mean(slow_ok)), 4),
        "by_budget": {},
    }

    for frac in budgets:
        k_esc = max(1, int(round(frac * n)))
        row: dict[str, Any] = {}
        router_preds: dict[str, list[int]] = {}
        for rname, scores in score_fns.items():
            order = np.argsort(scores)[::-1]
            esc_set = set(order[:k_esc].tolist())
            preds_ok = [slow_ok[i] if i in esc_set else fast_ok[i] for i in range(n)]
            router_preds[rname] = preds_ok
            row[rname] = round(float(np.mean(preds_ok)), 4)

        row["voc_vs_margin_mcnemar"] = mcnemar_exact_p(router_preds["voc_ours"], router_preds["top2_margin"])
        row["voc_vs_entropy_mcnemar"] = mcnemar_exact_p(router_preds["voc_ours"], router_preds["norm_entropy"])
        row["voc_vs_slow_bootstrap"] = paired_bootstrap_ci(router_preds["voc_ours"], slow_ok)
        row["voc_vs_slow_mcnemar"] = mcnemar_exact_p(router_preds["voc_ours"], slow_ok)
        table["by_budget"][f"{int(frac * 100)}pct"] = row

    return table


# ---------------------------------------------------------------------------
# GPU Evaluators
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_bitwise_stock_equivalence_and_overhead(
    model_id: str,
    lora_ckpt: Path,
    exit_ckpt: Path,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    """
    Technical Detail #2:
    1. Load UNMODIFIED stock Qwen3-4B (zero ScaledLoraLinear wrappers).
    2. Measure exact logits, TTFT, and 128-token decode TPS on normal prompts.
    3. Inject ScaledLoraLinear + load trained stage2_upper_lora.pt, set scale=0.0.
    4. Assert strict `torch.equal(logits_normal_gate, logits_stock)` (bitwise identity!)
       and measure exact overhead vs unmodified stock Qwen3-4B.
    """
    from transformers import AutoModelForCausalLM

    prompts = [
        "Explain the Raft consensus algorithm clearly, covering leader election and log safety.",
        "Write a concise Python function to compute the longest increasing subsequence in O(n log n).",
        "Compare B-trees and LSM-trees for write-heavy time-series workloads.",
    ]
    enc_ids = [
        tokenizer(
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(device)
        for p in prompts
    ]

    stock = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device).eval()

    # Capture unmodified stock logits + timings
    stock_logits = []
    stock_ttft, stock_tps = [], []
    # Warmup
    _ = stock(enc_ids[0])
    torch.cuda.synchronize()
    for ids in enc_ids:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = stock(ids)
        torch.cuda.synchronize()
        ttft = (time.perf_counter() - t0) * 1000.0
        stock_logits.append(out.logits.detach().clone())

        t1 = time.perf_counter()
        gen = stock.generate(ids, do_sample=False, max_new_tokens=64, min_new_tokens=64, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        tot = (time.perf_counter() - t1) * 1000.0
        n_tok = int(gen.shape[1] - ids.shape[1])
        stock_ttft.append(ttft)
        stock_tps.append(max(n_tok - 1, 1) / max((tot - ttft) / 1000.0, 1e-4))

    # Now inject trained Upper LoRA and set scale=0.0 (short-circuit)
    lora_meta = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
    split_k = int(lora_meta["split_k"])
    inject_upper_lora(stock, split_k=split_k, r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    stock.load_state_dict(lora_meta["lora_state"], strict=False)
    set_upper_lora_scale(stock, 0.0)

    exit_meta = torch.load(exit_ckpt, map_location="cpu", weights_only=False)
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16).eval()
    ek.load_state_dict(exit_meta["state_dict"])

    from transformers.cache_utils import DynamicCache

    exact_bitwise = []
    max_diffs = []
    split_exact_bitwise = []
    split_max_diffs = []
    split_ttft = []
    fused_ttft, fused_tps = [], []

    for ids, ref_lg in zip(enc_ids, stock_logits):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # 1) Exact original forward pass with scale=0.0 short-circuit
        out_f = stock(ids)
        torch.cuda.synchronize()
        ttft = (time.perf_counter() - t0) * 1000.0
        exact_bitwise.append(bool(torch.equal(out_f.logits, ref_lg)))
        max_diffs.append(float(torch.max(torch.abs(out_f.logits - ref_lg)).item()))

        # 2) Exact split-prefix continuation (layers 0..k*-1 -> read-only ModeGate -> layers k*..L-1 with scale=0.0)
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        m = stock.model
        t_len = ids.shape[1]
        pos_ids = torch.arange(t_len, device=device).unsqueeze(0)
        cache_pos = torch.arange(t_len, device=device)
        h = m.embed_tokens(ids)
        pos_emb = m.rotary_emb(h, pos_ids)
        kv = DynamicCache()
        for lyr in m.layers[:split_k]:
            out_l = lyr(h, attention_mask=None, position_ids=pos_ids, past_key_values=kv, use_cache=True, cache_position=cache_pos, position_embeddings=pos_emb)
            h = out_l[0] if isinstance(out_l, tuple) else out_l
        _ = ek(h, torch.ones((1, t_len), dtype=torch.bool, device=device))
        set_upper_lora_scale(stock, 0.0)
        for lyr in m.layers[split_k:]:
            out_l = lyr(h, attention_mask=None, position_ids=pos_ids, past_key_values=kv, use_cache=True, cache_position=cache_pos, position_embeddings=pos_emb)
            h = out_l[0] if isinstance(out_l, tuple) else out_l
        split_lg = stock.lm_head(m.norm(h))
        torch.cuda.synchronize()
        split_ttft.append((time.perf_counter() - ts0) * 1000.0)
        split_exact_bitwise.append(bool(torch.equal(split_lg, ref_lg)))
        split_max_diffs.append(float(torch.max(torch.abs(split_lg - ref_lg)).item()))

        t1 = time.perf_counter()
        gen = stock.generate(ids, do_sample=False, max_new_tokens=64, min_new_tokens=64, pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
        tot = (time.perf_counter() - t1) * 1000.0
        n_tok = int(gen.shape[1] - ids.shape[1])
        fused_ttft.append(ttft)
        fused_tps.append(max(n_tok - 1, 1) / max((tot - ttft) / 1000.0, 1e-4))

    del stock, ek
    torch.cuda.empty_cache()

    return {
        "all_bitwise_torch_equal": all(exact_bitwise),
        "per_prompt_torch_equal": exact_bitwise,
        "max_abs_diff": max(max_diffs),
        "split_continuation_all_torch_equal": all(split_exact_bitwise),
        "split_continuation_per_prompt_torch_equal": split_exact_bitwise,
        "split_continuation_max_abs_diff": max(split_max_diffs),
        "stock_mean_ttft_ms": round(float(np.mean(stock_ttft)), 2),
        "fused_scale0_mean_ttft_ms": round(float(np.mean(fused_ttft)), 2),
        "split_plus_modegate_mean_ttft_ms": round(float(np.mean(split_ttft)), 2),
        "ttft_overhead_ms": round(float(np.mean(fused_ttft) - np.mean(stock_ttft)), 2),
        "split_plus_modegate_overhead_ms": round(float(np.mean(split_ttft) - np.mean(stock_ttft)), 2),
        "stock_decode_tps": round(float(np.mean(stock_tps)), 2),
        "fused_scale0_decode_tps": round(float(np.mean(fused_tps)), 2),
    }


@torch.no_grad()
def eval_stock_non_thinking_single_token(
    backbone: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """
    Challenge 1 Baseline: Stock Qwen3-4B (scale=0.0) Non-Thinking Single-Token Decision!
    Forces empty `<think>\n\n</think>\n<action>` prefix and reads exact logits over legal
    option letters A..P in ONE single forward pass (0 thinking tokens).
    """
    set_upper_lora_scale(backbone, 0.0)
    backbone.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in OPTION_LETTERS]
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=device)

    prompts = []
    for r in records:
        opts = r["options"]
        lmask = r.get("legal_mask") or [True] * len(opts)
        illegal = [o for o, ok in zip(opts, lmask) if not ok]
        user_msg = (
            f"{format_state_prefix(r['state'], illegal or None)}\n"
            f"{format_slow_options_block(opts)}\n"
            "Respond with ONLY the single winning option letter inside <action>X</action>."
        )
        p_txt = tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
        prompts.append(p_txt + "<think>\n\n</think>\n<action>")

    correct_flags: list[int] = []
    latencies_b1: list[float] = []

    # Measure B=1 latency on first 20 items (after a warmup call, same as Gate 1)
    _ = backbone(**tokenizer(prompts[0], return_tensors="pt", add_special_tokens=False).to(device))
    for i in range(min(20, len(prompts))):
        enc1 = tokenizer(prompts[i], return_tensors="pt", add_special_tokens=False).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = backbone(**enc1)
        torch.cuda.synchronize()
        latencies_b1.append((time.perf_counter() - t0) * 1000.0)

    for start in range(0, len(records), batch_size):
        chunk_p = prompts[start : start + batch_size]
        chunk_r = records[start : start + batch_size]
        enc = tokenizer(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
        # Compute lm_head ONLY on the final token (avoids [B, T, 152k] 7.6 GB logit OOM!)
        h_last = backbone.model(**enc).last_hidden_state[:, -1, :]
        last_logits = backbone.lm_head(h_last)  # [B, V]
        opt_logits = last_logits.index_select(dim=-1, index=letter_t)  # [B, 16]

        for j, r in enumerate(chunk_r):
            m = len(r["options"])
            lmask = r.get("legal_mask") or [True] * m
            scores = opt_logits[j, :m].float()
            for idx, ok in enumerate(lmask):
                if not ok:
                    scores[idx] = float("-inf")
            pred = int(scores.argmax().item())
            correct_flags.append(1 if pred == int(r["target_idx"]) else 0)

    tokenizer.padding_side = orig_side
    return {
        "n": len(correct_flags),
        "acc": round(float(np.mean(correct_flags)), 4) if correct_flags else 0.0,
        "mean_b1_ms": round(float(np.mean(latencies_b1)), 2) if latencies_b1 else 0.0,
        "correct_flags": correct_flags,
    }


@torch.no_grad()
def run_batched_slow_predictions(
    backbone: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    gen_batch_size: int = 16,
    max_new_tokens: int = 384,
) -> tuple[list[int], list[int], list[int]]:
    """Fast left-padded batched Gate 2 (SLOW_DECISION, scale=1.0) evaluation."""
    set_upper_lora_scale(backbone, 1.0)
    backbone.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = []
    for r in records:
        opts = r["options"]
        lmask = r.get("legal_mask") or [True] * len(opts)
        illegal = [o for o, ok in zip(opts, lmask) if not ok]
        user_msg = f"{format_state_prefix(r['state'], illegal or None)}\n{format_slow_options_block(opts)}"
        prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True))

    slow_preds: list[int] = []
    slow_ok: list[int] = []
    slow_toks: list[int] = []

    for start in range(0, len(records), gen_batch_size):
        chunk_p = prompts[start : start + gen_batch_size]
        chunk_r = records[start : start + gen_batch_size]
        enc = tokenizer(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = backbone.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, use_cache=True)
        torch.cuda.empty_cache()
        for j, r in enumerate(chunk_r):
            comp = gen[j, in_len:]
            toks = int(((comp != tokenizer.eos_token_id) & (comp != tokenizer.pad_token_id)).sum().item())
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            lmask = r.get("legal_mask") or [True] * len(r["options"])
            pred = parse_action_letter(txt, len(r["options"]), lmask)
            slow_preds.append(pred)
            slow_ok.append(1 if pred == int(r["target_idx"]) else 0)
            slow_toks.append(toks)
        done = min(start + gen_batch_size, len(records))
        if done % 320 < gen_batch_size or done == len(records):
            print(f"    [Slow eval {done}/{len(records)}] acc={np.mean(slow_ok):.4f} avg_toks={np.mean(slow_toks):.1f}")

    tokenizer.padding_side = orig_side
    return slow_preds, slow_ok, slow_toks


@torch.no_grad()
def eval_full_split(
    backbone: Any,
    tokenizer: Any,
    ek_main: FastExitModule,
    split_k: int,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    extra_heads: dict[str, tuple[int, FastExitModule, int | None]] | None = None,
    gen_batch_size: int = 16,
    cached_slow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all decision items in a split (fast E_20 + slow + extra depths/latent + prefix reuse)."""
    dec_records = [r for r in records if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0]
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    pretok = [
        pretokenize_sample(
            encode_fn, r["state"], r["options"],
            legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"]), is_normal_llm=False,
        )
        for r in dec_records
    ]

    # Measure exact State-Prefix Reuse % vs Option-Prefix Recompute % (Technical Detail #1)
    state_lens = [len(p.state_ids) for p in pretok]
    opt_tot_lens = [sum(len(o) for o in p.option_ids) for p in pretok]
    reuse_ratios = [s / max(s + o, 1) for s, o in zip(state_lens, opt_tot_lens)]

    k_needed = sorted({split_k, *(k for k, _, _ in (extra_heads or {}).values())})
    items_out: list[dict[str, Any]] = []
    extra_ok: dict[str, list[int]] = {name: [] for name in (extra_heads or {})}
    extra_conf: dict[str, list[float]] = {name: [] for name in (extra_heads or {})}

    bsz = 8
    for start in range(0, len(pretok), bsz):
        chunk_p = pretok[start : start + bsz]
        chunk_r = dec_records[start : start + bsz]
        batch = collate_pretokenized_batch(chunk_p, permute_options=False)
        h_by_k = extract_fix1a_multi_layer_hidden(backbone, batch, k_needed, device)
        s_mask = batch["state_mask"].to(device)
        o_tmask = batch["opt_tok_mask"].to(device)
        o_valid = batch["opt_valid_mask"].to(device)
        legal = batch["legal_mask"].to(device)
        targets = batch["target_idx"].to(device)

        h_s, h_o = h_by_k[split_k]
        out = ek_main(h_s, s_mask, h_o, o_tmask, o_valid, legal)
        preds = out.action_probs.argmax(dim=-1)

        for j, r in enumerate(chunk_r):
            p_idx = int(preds[j].item())
            t_idx = int(targets[j].item())
            items_out.append({
                "bucket": r.get("bucket", "unknown"),
                "domain": r.get("domain", "unknown"),
                "is_trap": bool(r.get("is_trap", False)),
                "fast_pred": p_idx,
                "fast_ok": int(p_idx == t_idx),
                "voc": float(out.voc_pred[j].item()),
                "top1_p": float(out.u_k[j, 0].item()),
                "margin_12": float(out.u_k[j, 1].item()),
                "norm_entropy": float(out.u_k[j, 2].item()),
                "d_mahal": float(out.u_k[j, 6].item()),
            })

        for name, (ek_k, ek_mod, r_steps) in (extra_heads or {}).items():
            hs_e, ho_e = h_by_k[ek_k]
            oe = ek_mod(hs_e, s_mask, ho_e, o_tmask, o_valid, legal, latent_steps_override=r_steps)
            ep = oe.action_probs.argmax(dim=-1)
            for j in range(len(chunk_r)):
                extra_ok[name].append(int(ep[j].item() == targets[j].item()))
                extra_conf[name].append(float(oe.u_k[j, 0].item()))

    # Batched slow predictions + Stock Qwen3-4B 1-token non-thinking baseline (or reuse cached!)
    if cached_slow is not None and len(cached_slow.get("slow_ok", [])) == len(dec_records):
        print(f"  Reusing cached slow & stock-1tok predictions for {len(dec_records)} items!")
        slow_preds = cached_slow["slow_preds"]
        slow_ok = cached_slow["slow_ok"]
        slow_toks = cached_slow["slow_toks"]
        stock_1tok = cached_slow["stock_1tok"]
    else:
        print(f"  Running batched slow predictions on {len(dec_records)} items...")
        slow_preds, slow_ok, slow_toks = run_batched_slow_predictions(backbone, tokenizer, dec_records, device, gen_batch_size=gen_batch_size)
        print(f"  Running Stock Qwen3-4B non-thinking 1-token baseline on {len(dec_records)} items...")
        stock_1tok = eval_stock_non_thinking_single_token(backbone, tokenizer, dec_records, device, batch_size=gen_batch_size)

    for i, it in enumerate(items_out):
        it["slow_pred"] = slow_preds[i]
        it["slow_ok"] = slow_ok[i]
        it["slow_toks"] = slow_toks[i]
        it["stock_1tok_ok"] = stock_1tok["correct_flags"][i]

    # Per-bucket breakdown (Challenge 3: Untouched Public Benchmarks vs Synthetic!)
    by_bucket: dict[str, Any] = {}
    buckets = sorted({it["bucket"] for it in items_out})
    for bkt in buckets:
        sub = [it for it in items_out if it["bucket"] == bkt]
        f_ok = [x["fast_ok"] for x in sub]
        s_ok = [x["slow_ok"] for x in sub]
        st1_ok = [x["stock_1tok_ok"] for x in sub]
        fus_ok = [x["slow_ok"] if x["voc"] > 0.25 else x["fast_ok"] for x in sub]
        by_bucket[bkt] = {
            "n": len(sub),
            "fast_acc": round(float(np.mean(f_ok)), 4),
            "stock_1tok_acc": round(float(np.mean(st1_ok)), 4),
            "slow_acc": round(float(np.mean(s_ok)), 4),
            "fusion_tau025_acc": round(float(np.mean(fus_ok)), 4),
            "fusion_tau025_esc": round(float(np.mean([1 if x["voc"] > 0.25 else 0 for x in sub])), 4),
            "fusion_vs_slow_boot": paired_bootstrap_ci(fus_ok, s_ok),
            "fusion_vs_slow_mcnemar": mcnemar_exact_p(fus_ok, s_ok),
        }

    # Progressive 4-depth adaptive cascade simulation (Extension 1) if k12, k20, k28, k36 available
    cascade_summary = {}
    if all(name in extra_ok for name in ("k12", "k28", "k36")):
        for conf_thr in (0.75, 0.85, 0.90):
            c_ok, exits = [], defaultdict(int)
            for i, it in enumerate(items_out):
                if extra_conf["k12"][i] >= conf_thr:
                    c_ok.append(extra_ok["k12"][i]); exits["L12"] += 1
                elif it["top1_p"] >= conf_thr:
                    c_ok.append(it["fast_ok"]); exits["L20"] += 1
                elif extra_conf["k28"][i] >= conf_thr:
                    c_ok.append(extra_ok["k28"][i]); exits["L28"] += 1
                elif extra_conf["k36"][i] >= conf_thr:
                    c_ok.append(extra_ok["k36"][i]); exits["L36"] += 1
                else:
                    c_ok.append(it["slow_ok"]); exits["SLOW_THINK"] += 1
            cascade_summary[f"conf_{conf_thr}"] = {
                "acc": round(float(np.mean(c_ok)), 4),
                "exit_distribution": {k: round(v / len(items_out), 4) for k, v in exits.items()},
            }

    return {
        "n_decisions": len(items_out),
        "prefix_reuse_accounting": {
            "mean_state_tokens_reused": round(float(np.mean(state_lens)), 1),
            "mean_option_tokens_recomputed": round(float(np.mean(opt_tot_lens)), 1),
            "mean_state_reuse_pct": round(100.0 * float(np.mean(reuse_ratios)), 1),
        },
        "stock_1tok_non_thinking": {
            "acc": stock_1tok["acc"],
            "mean_b1_ms": stock_1tok["mean_b1_ms"],
        },
        "extra_heads_acc": {name: round(float(np.mean(v)), 4) for name, v in extra_ok.items()},
        "six_router_comparison": evaluate_six_routers(items_out),
        "by_bucket": by_bucket,
        "progressive_4depth_cascade": cascade_summary,
        "items": items_out,
        "_slow_cache": {
            "slow_preds": slow_preds,
            "slow_ok": slow_ok,
            "slow_toks": slow_toks,
            "stock_1tok": stock_1tok,
        },
    }


@torch.no_grad()
def test_end_to_end_permutation_invariance(
    backbone: Any,
    tokenizer: Any,
    ek_main: FastExitModule,
    split_k: int,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    n_items: int = 100,
    n_perms: int = 3,
    tau_budget: float = 0.25,
) -> dict[str, Any]:
    """
    Challenge 6: End-to-End Permutation Flip Rate across Gate 1, Gate 2 (Slow <think>), and Full Fusion!
    """
    dec = [r for r in records if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0][:n_items]
    rng = random.Random(2026)
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    g1_flips, g2_flips, fus_flips, total_pairs = 0, 0, 0, 0

    # Prepare all (item, perm) combinations
    perm_records = []
    perm_maps = []
    for i, r in enumerate(dec):
        m = len(r["options"])
        for p_idx in range(n_perms):
            p = list(range(m))
            if p_idx > 0:
                rng.shuffle(p)
            new_r = dict(r)
            new_r["options"] = [r["options"][old] for old in p]
            lmask = r.get("legal_mask") or [True] * m
            new_r["legal_mask"] = [lmask[old] for old in p]
            new_r["target_idx"] = p.index(int(r["target_idx"]))
            perm_records.append(new_r)
            perm_maps.append((i, p_idx, p))

    # Run Gate 1 + Gate 2 across all permuted instances
    pretok = [pretokenize_sample(encode_fn, r["state"], r["options"], legal_mask=r["legal_mask"], target_idx=r["target_idx"]) for r in perm_records]
    g1_orig_preds, vocs = [], []
    for start in range(0, len(pretok), 8):
        batch = collate_pretokenized_batch(pretok[start : start + 8], permute_options=False)
        h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch, [split_k], device)[split_k]
        out = ek_main(h_s, batch["state_mask"].to(device), h_o, batch["opt_tok_mask"].to(device), batch["opt_valid_mask"].to(device), batch["legal_mask"].to(device))
        preds = out.action_probs.argmax(dim=-1).cpu().tolist()
        for j, pred in enumerate(preds):
            _, _, p = perm_maps[start + j]
            g1_orig_preds.append(p[pred])  # map back to canonical original option index!
            vocs.append(float(out.voc_pred[j].item()))

    slow_preds, _, _ = run_batched_slow_predictions(backbone, tokenizer, perm_records, device, gen_batch_size=16)
    g2_orig_preds = [perm_maps[idx][2][sp] if 0 <= sp < len(perm_maps[idx][2]) else -1 for idx, sp in enumerate(slow_preds)]
    fus_orig_preds = [g2_orig_preds[idx] if vocs[idx] > tau_budget else g1_orig_preds[idx] for idx in range(len(perm_records))]

    for i in range(len(dec)):
        base = i * n_perms
        for a in range(n_perms):
            for b in range(a + 1, n_perms):
                total_pairs += 1
                if g1_orig_preds[base + a] != g1_orig_preds[base + b]:
                    g1_flips += 1
                if g2_orig_preds[base + a] != g2_orig_preds[base + b]:
                    g2_flips += 1
                if fus_orig_preds[base + a] != fus_orig_preds[base + b]:
                    fus_flips += 1

    return {
        "n_items": len(dec),
        "n_perms": n_perms,
        "total_pairs": total_pairs,
        "gate1_flip_rate": round(g1_flips / max(total_pairs, 1), 4),
        "gate2_slow_flip_rate": round(g2_flips / max(total_pairs, 1), 4),
        "fusion_end_to_end_flip_rate": round(fus_flips / max(total_pairs, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--exit-ckpt", type=Path, default=ROOT / "checkpoints" / "stage3_calibrated_exit.pt")
    parser.add_argument("--lora-ckpt", type=Path, default=ROOT / "checkpoints" / "stage2_upper_lora.pt")
    parser.add_argument("--ext-dir", type=Path, default=ROOT / "checkpoints" / "extensions")
    parser.add_argument("--sweep-dir", type=Path, default=ROOT / "checkpoints" / "stage1_sweep")
    parser.add_argument("--out-json", type=Path, default=ROOT / "checkpoints" / "rigorous_eval_report.json")
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--save-slow-cache", type=Path, default=None)
    parser.add_argument("--load-slow-cache", type=Path, default=None)
    parser.add_argument("--skip-bitwise", action="store_true")
    parser.add_argument("--skip-perm", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["val_id", "val_ood_traps", "val_ood_easy"])
    parser.add_argument("--skip-b1-lat", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    bitwise_res = None
    if not args.skip_bitwise:
        print("=== 1. Bitwise torch.equal & Stock Qwen3-4B Overhead Check ===")
        bitwise_res = test_bitwise_stock_equivalence_and_overhead(
            args.model, args.lora_ckpt, args.exit_ckpt, tokenizer, device,
        )
        print(json.dumps(bitwise_res, indent=2))

    slow_cache = json.loads(args.load_slow_cache.read_text(encoding="utf-8")) if (args.load_slow_cache and args.load_slow_cache.exists()) else {}

    # Load fused backbone + main E_20 + optional extra heads (k12, k28, k36, k20_latent)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device).eval()
    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    split_k = int(lora_meta["split_k"])
    inject_upper_lora(backbone, split_k=split_k, r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    ek_main = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16).eval()
    ek_main.load_state_dict(exit_meta["state_dict"])

    extra_heads: dict[str, tuple[int, FastExitModule, int | None]] = {}
    for label, path, r_steps in [
        ("k12", args.sweep_dir / "exit_k12.pt", None),
        ("k28", args.ext_dir / "exit_k28.pt", None),
        ("k36", args.ext_dir / "exit_k36.pt", None),
        ("k20_lat_R1", args.ext_dir / "exit_k20_latent.pt", 1),
        ("k20_lat_R2", args.ext_dir / "exit_k20_latent.pt", 2),
        ("k20_lat_R4", args.ext_dir / "exit_k20_latent.pt", 4),
    ]:
        if path.exists():
            m = torch.load(path, map_location="cpu", weights_only=False)
            mod = FastExitModule(d_model=m["d_model"], d_inner=m["d_inner"], latent_steps=m.get("latent_steps", 0)).to(device=device, dtype=torch.bfloat16).eval()
            mod.load_state_dict(m["state_dict"])
            extra_heads[label] = (int(m["k"]), mod, r_steps)
    print(f"Loaded extra comparison heads: {list(extra_heads.keys())}")

    def read_jsonl(p: Path) -> list[dict]:
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.exists() else []

    val_id_rows = read_jsonl(args.data_dir / "val_id.jsonl")
    val_ood_rows = read_jsonl(args.data_dir / "val_ood_traps.jsonl")
    val_ood_easy_rows = read_jsonl(args.data_dir / "val_ood_easy.jsonl")

    want = set(args.splits)
    res_id = None
    if "val_id" in want:
        print(f"\n=== 2. Full val_id Evaluation ({len(val_id_rows)} rows) ===")
        res_id = eval_full_split(backbone, tokenizer, ek_main, split_k, val_id_rows, device, extra_heads=extra_heads, gen_batch_size=args.gen_batch_size, cached_slow=slow_cache.get("val_id"))
        torch.cuda.empty_cache()

    res_ood = None
    if "val_ood_traps" in want:
        print(f"\n=== 3. Full val_ood_traps Evaluation ({len(val_ood_rows)} rows) ===")
        res_ood = eval_full_split(backbone, tokenizer, ek_main, split_k, val_ood_rows, device, extra_heads=extra_heads, gen_batch_size=args.gen_batch_size, cached_slow=slow_cache.get("val_ood_traps"))
        torch.cuda.empty_cache()

    res_ood_easy = None
    if "val_ood_easy" in want and val_ood_easy_rows:
        print(f"\n=== 4. Easy OOD Evaluation ({len(val_ood_easy_rows)} rows) ===")
        res_ood_easy = eval_full_split(backbone, tokenizer, ek_main, split_k, val_ood_easy_rows, device, extra_heads=extra_heads, gen_batch_size=args.gen_batch_size, cached_slow=slow_cache.get("val_ood_easy"))
        torch.cuda.empty_cache()

    if args.save_slow_cache:
        cache_payload = {
            "val_id": res_id.get("_slow_cache") if res_id else None,
            "val_ood_traps": res_ood.get("_slow_cache") if res_ood else None,
            "val_ood_easy": res_ood_easy.get("_slow_cache") if res_ood_easy else None,
        }
        args.save_slow_cache.parent.mkdir(parents=True, exist_ok=True)
        args.save_slow_cache.write_text(json.dumps(cache_payload), encoding="utf-8")
        print(f"Saved slow predictions cache -> {args.save_slow_cache}")

    # Challenge 5: 2x2 Disentanglement Matrix (Easy/Hard x ID/OOD) at tau=0.25 and tau=0.10
    # Split on the dataset's trap label, never on whether Gate 1 was right (that would be circular)
    id_easy = [x for x in (res_id["items"] if res_id else []) if not x["is_trap"]]
    id_hard = [x for x in (res_id["items"] if res_id else []) if x["is_trap"]]
    ood_easy_items = res_ood_easy["items"] if res_ood_easy else []
    ood_hard_items = res_ood["items"] if res_ood else []

    def cell_stats(xs: list[dict]) -> dict[str, Any]:
        if not xs:
            return {"n": 0}
        return {
            "n": len(xs),
            "fast_acc": round(float(np.mean([x["fast_ok"] for x in xs])), 4),
            "slow_acc": round(float(np.mean([x["slow_ok"] for x in xs])), 4),
            "mean_voc": round(float(np.mean([x["voc"] for x in xs])), 4),
            "esc_at_tau025": round(float(np.mean([1 if x["voc"] > 0.25 else 0 for x in xs])), 4),
            "esc_at_tau010": round(float(np.mean([1 if x["voc"] > 0.10 else 0 for x in xs])), 4),
        }

    disentangle_2x2 = {
        "easy_id": cell_stats(id_easy),
        "hard_id": cell_stats(id_hard),
        "easy_ood": cell_stats(ood_easy_items),
        "hard_ood_traps": cell_stats(ood_hard_items),
    }

    perm_res = None
    if not args.skip_perm:
        print("\n=== 5. End-to-End 3-Permutation Flip Rate (n=100 val_id) ===")
        perm_res = test_end_to_end_permutation_invariance(backbone, tokenizer, ek_main, split_k, val_id_rows, device, n_items=100, n_perms=3)
        print(json.dumps(perm_res, indent=2))

    head_lat_ms: dict[str, float] = {}
    if not args.skip_b1_lat:
        print("\n=== 6. B=1 Per-Depth & Latent-Step Wall-Clock Latency (n=20 val_id) ===")
        dec_sample = [r for r in val_id_rows if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0][:20]
        encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
        sample_pt = [pretokenize_sample(encode_fn, r["state"], r["options"], legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"])) for r in dec_sample]
        head_bench: dict[str, tuple[int, FastExitModule, int | None]] = {"k20": (split_k, ek_main, None), **extra_heads}
        for hname, (hk, hmod, r_st) in head_bench.items():
            lats = []
            # Warmup
            b0 = collate_pretokenized_batch([sample_pt[0]], permute_options=False)
            h_w = extract_fix1a_multi_layer_hidden(backbone, b0, [hk], device)[hk]
            _ = hmod(h_w[0], b0["state_mask"].to(device), h_w[1], b0["opt_tok_mask"].to(device), b0["opt_valid_mask"].to(device), b0["legal_mask"].to(device), latent_steps_override=r_st)
            torch.cuda.synchronize()
            for sp in sample_pt:
                b1 = collate_pretokenized_batch([sp], permute_options=False)
                sm = b1["state_mask"].to(device)
                otm = b1["opt_tok_mask"].to(device)
                ovm = b1["opt_valid_mask"].to(device)
                lm = b1["legal_mask"].to(device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                hs, ho = extract_fix1a_multi_layer_hidden(backbone, b1, [hk], device)[hk]
                _ = hmod(hs, sm, ho, otm, ovm, lm, latent_steps_override=r_st)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)
            head_lat_ms[hname] = round(float(np.mean(lats)), 2)
        print(json.dumps(head_lat_ms, indent=2))

    # Strip raw per-item lists & cache blobs from summary JSON so report stays compact & clean
    for res in (res_id, res_ood, res_ood_easy):
        if res is not None:
            res.pop("items", None)
            res.pop("_slow_cache", None)

    final_report = {
        "model": args.model,
        "split_k": split_k,
        "bitwise_and_stock_overhead": bitwise_res,
        "per_head_b1_latency_ms": head_lat_ms,
        "val_id_full": res_id,
        "val_ood_traps_full": res_ood,
        "val_ood_easy": res_ood_easy,
        "disentanglement_2x2": disentangle_2x2,
        "permutation_flip_rate": perm_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"\nSaved full publication-grade report -> {args.out_json}")


if __name__ == "__main__":
    main()
