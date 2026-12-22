"""
Qwenputer-style Live Interactive & Showcase Demo for Qwen3-4B Depth-Split Fusion (v2.1).

Demonstrates all 3 gates on ONE frozen Qwen3-4B checkpoint with optional CUDA Graph acceleration:
  Snap  -> clear choice, answered at layer 20
  Think -> close call, upper LoRA on, short reasoning
  Talk  -> not a choice, LoRA off, original Qwen3-4B

Records full structured transcript (`--save-transcript`) for `scripts/record_demo.py` to render
a crisp Qwenputer-style terminal GIF/video.

Usage:
  python scripts/demo.py --showcase --cuda-graphs --save-transcript assets/demo_transcript.json
  python scripts/demo.py --ask "Explain Raft consensus" --cuda-graphs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cuda_graph_runner import CudaGraphedDecoder, CudaGraphedGate1
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora
from src.prompt_format import (
    format_slow_options_block,
    format_state_prefix,
    pretokenize_sample,
)

# ANSI styling matching clean Qwenputer terminal aesthetics
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[32m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
YELLOW = "\033[33m"
CYAN = "\033[36m"

SHOWCASE_PROMPTS = [
    {
        "title": "Snap",
        "state": "A customer was charged twice for the same order. Both charges have settled, and the order shipped once. What should support do?",
        "options": [
            "Refund the duplicate charge",
            "Refund both charges",
            "Ask the customer to dispute it with their bank",
            "Close the ticket"
        ]
    },
    {
        "title": "Think",
        "state": "Managers can approve expenses up to $500. Anything above that needs a director, unless it is travel, where managers can approve up to $2,000. A manager gets a $1,200 flight. What happens next?",
        "options": [
            "The manager approves it",
            "It goes to a director",
            "It is rejected",
            "It is split into smaller claims"
        ]
    },
    {
        "title": "Talk",
        "state": "Write a two-sentence bedtime story about a robot who is afraid of the dark.",
        "options": []
    }
]


def run_single_turn(
    gate1: CudaGraphedGate1,
    decoder: CudaGraphedDecoder,
    tokenizer: Any,
    state: str,
    options: list[str] | None,
    *,
    tau_mode: float = 0.5,
    tau_budget: float = 0.25,
    prompt_format: str = "raw",
    min_margin: float | None = None,
    max_new_tokens: int = 256,
    stream_stdout: bool = True,
) -> dict[str, Any]:
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
    opts = options or []
    ps = pretokenize_sample(
        encode_fn,
        state,
        opts or None,
        target_idx=0 if opts else -100,
        is_normal_llm=(len(opts) == 0),
        prompt_format=prompt_format,
    )

    g1 = gate1.run(
        ps.state_ids,
        ps.option_ids,
        ps.legal_mask,
        tau_mode=tau_mode,
        tau_budget=tau_budget,
        min_margin=min_margin,
    )

    result: dict[str, Any] = {
        "state": state,
        "options": opts,
        "gate": g1.mode,
        "gate1_ms": round(g1.latency_ms, 2),
        "mode_prob": round(g1.mode_prob, 4),
        "voc_score": round(g1.voc_score, 4),
        "margin_12": round(g1.margin_12, 4),
        "action_probs": [round(p, 4) for p in g1.action_probs],
        "used_cuda_graph_g1": g1.used_cuda_graph,
    }

    if g1.mode == "FAST_DECISION":
        chosen = opts[g1.action_idx]
        result["output_text"] = chosen
        result["chosen_idx"] = g1.action_idx
        result["decode_tokens"] = 0
        result["decode_tps"] = 0.0
        result["total_ms"] = round(g1.latency_ms, 2)
        if stream_stdout:
            print(f"{GREEN}{BOLD}[GATE 1 · FAST EXIT @ L20]{RESET} {chosen}")
            print(
                f"{DIM}[0 decode tok · {g1.latency_ms:.1f} ms · VoC={g1.voc_score:+.3f} · "
                f"ModeGate={g1.mode_prob:.3f} · CUDAGraph={g1.used_cuda_graph}]{RESET}\n"
            )
        return result

    # Escalate to Gate 2 (SLOW_DECISION, scale=1.0) or Gate 3 (NORMAL_LLM, scale=0.0)
    is_slow = g1.mode == "SLOW_DECISION"
    lora_scale = 1.0 if is_slow else 0.0
    if is_slow:
        user_msg = f"{format_state_prefix(state)}\n{format_slow_options_block(opts)}"
        badge = f"{BLUE}{BOLD}[GATE 2 · ESCALATE -> UPPER LORA L20..35 (scale=1.0)]{RESET}"
    else:
        user_msg = f"{state}\n" + ("\n".join(f"- {o}" for o in opts) if opts else "")
        badge = f"{MAGENTA}{BOLD}[GATE 3 · NORMAL LLM -> BASE WEIGHTS (scale=0.0)]{RESET}"

    if stream_stdout:
        print(badge)

    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    chunks: list[str] = []

    def on_tok(tid: int) -> None:
        if tid == tokenizer.eos_token_id:
            return
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        chunks.append(piece)
        if stream_stdout:
            sys.stdout.write(piece)
            sys.stdout.flush()

    dec = decoder.generate_stream(
        prompt_ids,
        eos_token_id=tokenizer.eos_token_id,
        lora_scale=lora_scale,
        max_new_tokens=max_new_tokens,
        on_token=on_tok,
    )
    full_text = "".join(chunks)
    total_ms = g1.latency_ms + dec["total_ms"]
    result["output_text"] = full_text
    result["ttft_ms"] = round(dec["ttft_ms"], 2)
    result["decode_tokens"] = dec["num_tokens"]
    result["decode_tps"] = round(dec["decode_tps"], 2)
    result["total_ms"] = round(total_ms, 2)
    result["used_cuda_graph_dec"] = dec["used_cuda_graph"]

    if stream_stdout:
        print(
            f"\n{DIM}[{dec['num_tokens']} tok @ {dec['decode_tps']:.1f} tok/s · "
            f"TTFT={dec['ttft_ms']:.1f} ms · total={total_ms/1000:.2f}s · "
            f"VoC={g1.voc_score:+.3f} · ModeGate={g1.mode_prob:.3f} · CUDAGraph={dec['used_cuda_graph']}]{RESET}\n"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--exit-ckpt", type=Path, default=ROOT / "checkpoints" / "exit_k20_chat.pt")
    parser.add_argument("--lora-ckpt", type=Path, default=ROOT / "checkpoints" / "stage2_upper_lora.pt")
    parser.add_argument("--cuda-graphs", action="store_true", help="Capture CUDA Graphs for Gate 1 + Gate 2/3 decode")
    parser.add_argument("--showcase", action="store_true", help="Run the 3-gate Qwenputer-style showcase")
    parser.add_argument("--ask", type=str, default=None, help="Single prompt to query")
    parser.add_argument("--options", type=str, nargs="*", default=None, help="Optional candidate options for --ask")
    parser.add_argument("--tau-budget", type=float, default=0.25)
    parser.add_argument("--min-margin", type=float, default=0.3, help="Escalate when the top-2 lead is below this (chat-format heads)")
    parser.add_argument("--prompts", type=Path, default=None, help="JSON list of {title, state, options} to run instead of the showcase")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-state-len", type=int, default=256)
    parser.add_argument("--save-transcript", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"{CYAN}{BOLD}Loading Qwen3-4B Depth-Split Fusion Engine on {device}...{RESET}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device).eval()

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    split_k = int(exit_meta["k"])
    # Chat-format heads never had the VoC score calibrated, so they route on the top-2 lead
    prompt_format = exit_meta.get("prompt_format", "raw")
    routing = {"prompt_format": prompt_format, "tau_budget": args.tau_budget, "min_margin": args.min_margin if prompt_format == "chat" else None, "max_new_tokens": args.max_new_tokens}
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(
        device=device, dtype=backbone.dtype
    ).eval()
    ek.load_state_dict(exit_meta["state_dict"])

    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    inject_upper_lora(backbone, split_k=int(lora_meta["split_k"]), r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)

    gate1 = CudaGraphedGate1(backbone, ek, split_k=split_k, max_state_len=args.max_state_len, max_options=8, max_opt_len=48, device=device)
    decoder = CudaGraphedDecoder(backbone, max_cache_len=max(1024, args.max_new_tokens + 1024), device=device)
    if args.cuda_graphs and device.type == "cuda":
        t_cap = time.perf_counter()
        print(f"{DIM}Capturing CUDA Graphs (Gate 1 + Gate 2 scale=1.0 + Gate 3 scale=0.0)...{RESET}")
        try:
            gate1.capture()
        except Exception as exc:
            print(f"{YELLOW}[WARN] Gate 1 CUDAGraph capture skipped (eager fallback): {exc}{RESET}")
        try:
            decoder.capture()
        except Exception as exc:
            print(f"{YELLOW}[WARN] Decoder CUDAGraph capture skipped (eager fallback): {exc}{RESET}")
        print(f"{DIM}CUDA Graph setup finished in {time.perf_counter() - t_cap:.2f}s (g1={gate1._captured}, dec={decoder._captured}).{RESET}\n")

    transcript: list[dict[str, Any]] = []
    if args.ask:
        rec = run_single_turn(gate1, decoder, tokenizer, args.ask, args.options, **routing)
        transcript.append({"title": "Custom Query", **rec})
    else:
        for item in json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else SHOWCASE_PROMPTS:
            print(f"{YELLOW}{BOLD}━━━ {item['title']} ━━━{RESET}")
            print(f"{DIM}Prompt: {item['state']}{RESET}")
            if item["options"]:
                print(f"{DIM}Options: {item['options']}{RESET}")
            rec = run_single_turn(
                gate1, decoder, tokenizer, item["state"], item["options"], **routing,
            )
            transcript.append({"title": item["title"], **rec})

    if args.save_transcript:
        args.save_transcript.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "model": args.model,
            "split_k": split_k,
            "cuda_graphs": bool(args.cuda_graphs and device.type == "cuda"),
            "turns": transcript,
        }
        args.save_transcript.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved live demo transcript -> {args.save_transcript}")


if __name__ == "__main__":
    main()
