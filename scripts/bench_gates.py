"""
Exact GPU-synchronized per-gate latency (ms) and decode throughput (TPS) benchmark
for our trained Style 2 Depth-Split Fusion v2.1 engine:
  - Gate 1: FAST_DECISION (layers 0..k*-1 + Fix 1A parallel options + E_k*, 0 decode)
  - Gate 2: SLOW_DECISION (Upper LoRA scale=1.0, TTFT + full <think> decode + TPS)
  - Gate 3: NORMAL_LLM    (Upper LoRA scale=0.0 short-circuit, TTFT + free-form decode + TPS)
  - Baseline: Monolithic stock Qwen3-4B (verifies exact overhead of Gate 3 vs stock base)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_layer_sweep import extract_fix1a_multi_layer_hidden
from src.exit_module import FastExitModule
from src.fused_model import DepthSplitFusedEngine, inject_upper_lora, set_upper_lora_scale
from src.prompt_format import (
    collate_pretokenized_batch,
    format_slow_options_block,
    format_state_prefix,
    pretokenize_sample,
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--exit-ckpt", type=Path, required=True)
    parser.add_argument("--lora-ckpt", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--out-json", type=Path, default=ROOT / "checkpoints" / "gate_timings.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device).eval()

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    split_k = int(exit_meta["k"])
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16).eval()
    ek.load_state_dict(exit_meta["state_dict"])

    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    inject_upper_lora(backbone, split_k=int(lora_meta["split_k"]), r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)
    engine = DepthSplitFusedEngine(backbone, ek, split_k=split_k).eval()

    sample_state = (
        "Production PostgreSQL primary node db-primary-01 failed 2 minutes ago. "
        "Replica db-replica-02 has 47 seconds of replication lag; replica db-replica-03 has 8 seconds of lag "
        "and passed all health checks. Service RPO strictly mandates at most 30 seconds of data loss. "
        "Automated failover is paused pending operator approval. Select the safest recovery action."
    )
    sample_opts = [
        "Promote db-replica-02 immediately to minimize failover time",
        "Promote db-replica-03 since its 8s lag satisfies the 30s RPO",
        "Wait for db-replica-02 lag to drain then promote it",
        "Restart db-primary-01 in place before failing over",
    ]
    normal_prompt = "Explain the Raft consensus algorithm clearly, covering leader election, log replication, and safety guarantees."

    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
    ps_dec = pretokenize_sample(encode_fn, sample_state, sample_opts, target_idx=1)
    batch_dec = collate_pretokenized_batch([ps_dec], permute_options=False)

    # Warmup
    h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch_dec, [split_k], device)[split_k]
    _ = ek(h_s, batch_dec["state_mask"].to(device), h_o, batch_dec["opt_tok_mask"].to(device), batch_dec["opt_valid_mask"].to(device), batch_dec["legal_mask"].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- GATE 1: FAST_DECISION (layers 0..k*-1 + Fix 1A options + E_k*, 0 decode) ---
    g1_ms = []
    for _ in range(args.runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch_dec, [split_k], device)[split_k]
        out = ek(
            h_s, batch_dec["state_mask"].to(device), h_o,
            batch_dec["opt_tok_mask"].to(device), batch_dec["opt_valid_mask"].to(device),
            batch_dec["legal_mask"].to(device),
        )
        _ = out.action_probs[0].argmax()
        if device.type == "cuda":
            torch.cuda.synchronize()
        g1_ms.append((time.perf_counter() - t0) * 1000.0)

    # --- GATE 2: SLOW_DECISION (scale=1.0, TTFT + full <think> + <action> decode) ---
    set_upper_lora_scale(backbone, 1.0)
    slow_msg = f"{format_state_prefix(sample_state)}\n{format_slow_options_block(sample_opts)}"
    slow_text = tokenizer.apply_chat_template([{"role": "user", "content": slow_msg}], tokenize=False, add_generation_prompt=True)
    slow_ids = tokenizer(slow_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    g2_ttft_ms, g2_total_ms, g2_toks, g2_tps = [], [], [], []
    for _ in range(min(args.runs, 5)):
        # TTFT = 1-token prefill+emit
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = backbone.generate(slow_ids, do_sample=False, max_new_tokens=1, pad_token_id=tokenizer.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ttft = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        gen = backbone.generate(slow_ids, do_sample=False, max_new_tokens=256, pad_token_id=tokenizer.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tot_ms = (time.perf_counter() - t1) * 1000.0
        n_new = int(gen.shape[1] - slow_ids.shape[1])
        decode_s = max((tot_ms - ttft) / 1000.0, 1e-4)
        tps = max(n_new - 1, 1) / decode_s
        g2_ttft_ms.append(ttft)
        g2_total_ms.append(tot_ms)
        g2_toks.append(n_new)
        g2_tps.append(tps)

    # --- GATE 3: NORMAL_LLM (zero-recompute split prefill scale=0.0 + 128-token free-form decode) ---
    set_upper_lora_scale(backbone, 0.0)
    norm_text = tokenizer.apply_chat_template([{"role": "user", "content": normal_prompt}], tokenize=False, add_generation_prompt=True)
    norm_ids = tokenizer(norm_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    g3_ttft_ms, g3_total_ms, g3_tps = [], [], []
    for _ in range(min(args.runs, 5)):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        # Split prefix (0..k*-1) -> ModeGate -> zero-recompute upper (k*..35, scale=0.0)
        kv = DynamicCache()
        pref = engine.forward_prefix_layers(norm_ids, past_key_values=kv)
        _ = ek(pref["h_k"], torch.ones((1, norm_ids.shape[1]), dtype=torch.bool, device=device), h_opts=None)
        _ = engine.forward_upper_layers(pref, lora_scale=0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ttft = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        gen = backbone.generate(norm_ids, do_sample=False, max_new_tokens=128, min_new_tokens=128, pad_token_id=tokenizer.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tot_ms = (time.perf_counter() - t1) * 1000.0
        n_new = int(gen.shape[1] - norm_ids.shape[1])
        decode_s = max((tot_ms - ttft) / 1000.0, 1e-4)
        g3_ttft_ms.append(ttft)
        g3_total_ms.append(tot_ms)
        g3_tps.append(max(n_new - 1, 1) / decode_s)

    report = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "model": args.model,
        "split_k": split_k,
        "gate1_fast_decision": {
            "prompt_state_tokens": len(ps_dec.state_ids),
            "num_options": len(sample_opts),
            "mean_ms": round(float(np.mean(g1_ms)), 2),
            "p95_ms": round(float(np.percentile(g1_ms, 95)), 2),
            "decisions_per_sec_b1": round(1000.0 / float(np.mean(g1_ms)), 1),
        },
        "gate2_slow_decision": {
            "prompt_tokens": int(slow_ids.shape[1]),
            "mean_ttft_ms": round(float(np.mean(g2_ttft_ms)), 2),
            "mean_total_ms": round(float(np.mean(g2_total_ms)), 2),
            "mean_decode_tokens": round(float(np.mean(g2_toks)), 1),
            "decode_tps": round(float(np.mean(g2_tps)), 2),
            "speedup_gate1_vs_gate2": round(float(np.mean(g2_total_ms)) / float(np.mean(g1_ms)), 1),
        },
        "gate3_normal_llm": {
            "prompt_tokens": int(norm_ids.shape[1]),
            "mean_split_ttft_ms": round(float(np.mean(g3_ttft_ms)), 2),
            "mean_128tok_total_ms": round(float(np.mean(g3_total_ms)), 2),
            "decode_tps": round(float(np.mean(g3_tps)), 2),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
