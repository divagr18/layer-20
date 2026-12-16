"""
Benchmark Eager vs. CUDA-Graphed Gate 1, Gate 2, and Gate 3 (Qwenputer-style StaticCache + CUDAGraph).

Saves `checkpoints/cuda_graph_timings.json` with clean per-gate latency & TPS comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cuda_graph_runner import CudaGraphedDecoder, CudaGraphedGate1
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.prompt_format import format_slow_options_block, format_state_prefix, pretokenize_sample


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--exit-ckpt", type=Path, default=ROOT / "checkpoints" / "stage3_calibrated_exit.pt")
    parser.add_argument("--lora-ckpt", type=Path, default=ROOT / "checkpoints" / "stage2_upper_lora.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-json", type=Path, default=ROOT / "checkpoints" / "cuda_graph_timings.json")
    parser.add_argument("--n-runs", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device).eval()

    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    split_k = int(lora_meta["split_k"])
    inject_upper_lora(backbone, split_k=split_k, r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16).eval()
    ek.load_state_dict(exit_meta["state_dict"])

    val_rows = [json.loads(ln) for ln in (args.data_dir / "val_id.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dec_rows = [r for r in val_rows if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0 and len(r["options"]) <= 8]
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
    g1_samples = []
    for r in dec_rows:
        pt = pretokenize_sample(encode_fn, r["state"], r["options"], legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"]))
        if len(pt.state_ids) <= 256 and all(len(o) <= 48 for o in pt.option_ids):
            g1_samples.append((r, pt))
        if len(g1_samples) >= args.n_runs:
            break

    # 1. Gate 1: Eager vs CUDA Graph
    g1 = CudaGraphedGate1(backbone, ek, split_k=split_k, max_state_len=256, max_options=8, max_opt_len=48, device=device)
    # Warmup eager
    _ = g1.run(g1_samples[0][1].state_ids, g1_samples[0][1].option_ids, g1_samples[0][1].legal_mask)
    g1_eager_ms = [g1.run(pt.state_ids, pt.option_ids, pt.legal_mask).latency_ms for _, pt in g1_samples]

    g1_cg_ok = False
    g1_cg_ms: list[float] = []
    try:
        g1.capture()
        g1_cg_ok = g1._captured
        # Warmup replay
        _ = g1.run(g1_samples[0][1].state_ids, g1_samples[0][1].option_ids, g1_samples[0][1].legal_mask)
        g1_cg_ms = [g1.run(pt.state_ids, pt.option_ids, pt.legal_mask).latency_ms for _, pt in g1_samples]
    except Exception as exc:
        print(f"[WARN] Gate 1 CUDAGraph capture failed: {exc}")

    # 2. Gate 2 & Gate 3: Eager vs StaticCache CUDA Graph
    trap_rows = [json.loads(ln) for ln in (args.data_dir / "val_ood_traps.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    trap_dec = [r for r in trap_rows if not r.get("is_normal_llm")][:6]
    slow_prompts = []
    for r in trap_dec:
        opts = r["options"]
        lmask = r.get("legal_mask") or [True] * len(opts)
        illegal = [o for o, ok in zip(opts, lmask) if not ok]
        um = f"{format_state_prefix(r['state'], illegal or None)}\n{format_slow_options_block(opts)}"
        txt = tokenizer.apply_chat_template([{"role": "user", "content": um}], tokenize=False, add_generation_prompt=True)
        slow_prompts.append(tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device))

    norm_texts = [
        "Explain the Raft consensus algorithm clearly, covering leader election and log replication.",
        "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq.",
        "Compare B-trees and LSM-trees for write-heavy time-series storage workloads.",
        "Summarize how FlashAttention reduces HBM memory reads during scaled dot-product attention.",
    ]
    norm_prompts = [
        tokenizer(
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(device)
        for p in norm_texts
    ]

    dec = CudaGraphedDecoder(backbone, max_cache_len=1024, device=device)
    # Eager runs (before capture)
    _ = dec.generate_stream(slow_prompts[0], tokenizer.eos_token_id, lora_scale=1.0, max_new_tokens=64)
    g2_eager = [dec.generate_stream(p, tokenizer.eos_token_id, lora_scale=1.0, max_new_tokens=160) for p in slow_prompts]
    g3_eager = [dec.generate_stream(p, tokenizer.eos_token_id, lora_scale=0.0, max_new_tokens=128) for p in norm_prompts]

    dec_cg_ok = False
    g2_cg, g3_cg = [], []
    try:
        dec.capture()
        dec_cg_ok = dec._captured
        _ = dec.generate_stream(slow_prompts[0], tokenizer.eos_token_id, lora_scale=1.0, max_new_tokens=32)
        g2_cg = [dec.generate_stream(p, tokenizer.eos_token_id, lora_scale=1.0, max_new_tokens=160) for p in slow_prompts]
        g3_cg = [dec.generate_stream(p, tokenizer.eos_token_id, lora_scale=0.0, max_new_tokens=128) for p in norm_prompts]
    except Exception as exc:
        print(f"[WARN] Decoder CUDAGraph capture failed: {exc}")

    def agg(runs: list[dict[str, Any]]) -> dict[str, float]:
        if not runs:
            return {}
        return {
            "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in runs])), 2),
            "mean_total_ms": round(float(np.mean([r["total_ms"] for r in runs])), 2),
            "mean_tokens": round(float(np.mean([r["num_tokens"] for r in runs])), 1),
            "mean_decode_tps": round(float(np.mean([r["decode_tps"] for r in runs])), 2),
        }

    report = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gate1_fast_decision": {
            "eager_mean_ms": round(float(np.mean(g1_eager_ms)), 2),
            "eager_p95_ms": round(float(np.percentile(g1_eager_ms, 95)), 2),
            "cuda_graph_captured": g1_cg_ok,
            "cuda_graph_mean_ms": round(float(np.mean(g1_cg_ms)), 2) if g1_cg_ms else None,
            "cuda_graph_p95_ms": round(float(np.percentile(g1_cg_ms, 95)), 2) if g1_cg_ms else None,
            "speedup": round(float(np.mean(g1_eager_ms) / max(np.mean(g1_cg_ms), 1e-3)), 2) if g1_cg_ms else None,
        },
        "gate2_slow_decision": {
            "eager": agg(g2_eager),
            "cuda_graph_captured": dec_cg_ok,
            "cuda_graph": agg(g2_cg),
        },
        "gate3_normal_llm": {
            "eager": agg(g3_eager),
            "cuda_graph_captured": dec_cg_ok,
            "cuda_graph": agg(g3_cg),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
