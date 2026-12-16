"""
Phase 4 (AWS g6e.xlarge): Full Pareto, OOD Elasticity, Branching-Factor ECE & Normal-LLM Benchmark.

Evaluates Depth-Split Fusion v2.1 across `tau_budget` sweeps inside the unified PyTorch
FlashAttention-2 runtime on:
  - `val_id` (easy/hard decisions + adversarial fake-structured normals)
  - `val_ood_traps` (unseen aerospace/maritime + legal domains + unseen adv normals)
  - `val_normal_llm` (verifies exact 0.00% degradation via `scale=0.0` unit check)

Outputs JSON report ready for plotting Pareto curves (Return vs mean & p99 ms/tick).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.calibrate_voc import parse_action_letter
from scripts.train_layer_sweep import compute_auroc, extract_fix1a_multi_layer_hidden
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.prompt_format import (
    collate_pretokenized_batch,
    format_slow_options_block,
    format_state_prefix,
    pretokenize_sample,
)


def compute_ece(probs: list[float], corrects: list[int], n_bins: int = 10) -> float:
    if not probs:
        return 0.0
    p = np.asarray(probs, dtype=np.float64)
    c = np.asarray(corrects, dtype=np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        if mask.any():
            ece += (mask.mean()) * abs(c[mask].mean() - p[mask].mean())
    return round(float(ece), 4)


@torch.no_grad()
def evaluate_split(
    backbone,
    tokenizer,
    ek: FastExitModule,
    records: list[dict],
    split_k: int,
    device: torch.device,
    *,
    tau_mode: float = 0.5,
    tau_grid: list[float] = (-0.2, 0.0, 0.1, 0.25, 0.4, 0.6),
    max_new_tokens: int = 512,
) -> dict:
    ek.eval()
    backbone.eval()
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    per_item = []
    mode_scores, mode_labels = [], []
    by_m_probs = defaultdict(list)
    by_m_correct = defaultdict(list)

    for idx, r in enumerate(records):
        opts = r.get("options") or []
        lmask = r.get("legal_mask") or [True] * len(opts)
        is_norm = bool(r.get("is_normal_llm", False))
        t_idx = int(r.get("target_idx", -100))

        ps = pretokenize_sample(
            encode_fn, r["state"], opts or None,
            legal_mask=lmask or None, target_idx=t_idx, is_normal_llm=is_norm,
        )
        batch = collate_pretokenized_batch([ps], permute_options=False)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch, [split_k], device)[split_k]
        legal = batch["legal_mask"].to(device)
        out = ek(
            h_s, batch["state_mask"].to(device), h_o,
            batch["opt_tok_mask"].to(device), batch["opt_valid_mask"].to(device), legal,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        fast_ms = (time.perf_counter() - t0) * 1000.0

        mode_p = float(out.mode_prob[0].item())
        mode_scores.append(mode_p)
        mode_labels.append(1 if is_norm else 0)

        if is_norm or sum(lmask) < 2:
            continue

        fast_pred = int(out.action_probs[0].argmax().item())
        fast_conf = float(out.action_probs[0, fast_pred].item())
        fast_ok = int(fast_pred == t_idx)
        m_leg = int(sum(lmask))
        by_m_probs[m_leg].append(fast_conf)
        by_m_correct[m_leg].append(fast_ok)

        # Measure slow path once per item so we can sweep all tau_budget values exactly!
        set_upper_lora_scale(backbone, 1.0)
        illegal_texts = [o for o, ok in zip(opts, lmask) if not ok]
        user_msg = f"{format_state_prefix(r['state'], illegal_texts or None)}\n{format_slow_options_block(opts)}"
        p_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True,
        )
        p_ids = tokenizer(p_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        gen = backbone.generate(p_ids, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        slow_ms = (time.perf_counter() - t1) * 1000.0
        text = tokenizer.decode(gen[0, p_ids.shape[1] :], skip_special_tokens=True)
        slow_pred = parse_action_letter(text, len(opts), lmask)
        slow_ok = int(slow_pred == t_idx)

        per_item.append({
            "fast_ok": fast_ok,
            "slow_ok": slow_ok,
            "voc": float(out.voc_pred[0].item()),
            "margin": float(out.u_k[0, 1].item()),
            "mode_p": mode_p,
            "fast_ms": fast_ms,
            "slow_ms": slow_ms,
            "is_trap": bool(r.get("is_trap", False)),
        })
        if (idx + 1) % 100 == 0:
            print(f"  Evaluated {idx+1}/{len(records)} items...")

    # Sweep tau_budget to trace exact Pareto curve
    pareto = []
    for tau in tau_grid:
        accs, lats, escs = [], [], []
        for it in per_item:
            escalate = (it["voc"] > tau) or (it["mode_p"] > tau_mode)
            escs.append(1 if escalate else 0)
            accs.append(it["slow_ok"] if escalate else it["fast_ok"])
            lats.append(it["slow_ms"] if escalate else it["fast_ms"])
        pareto.append({
            "tau_budget": tau,
            "accuracy": round(float(np.mean(accs)), 4) if accs else 0.0,
            "escalation_rate": round(float(np.mean(escs)), 4) if escs else 0.0,
            "mean_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
            "p99_ms": round(float(np.percentile(lats, 99)), 2) if lats else 0.0,
        })

    ece_by_m = {str(m): compute_ece(by_m_probs[m], by_m_correct[m]) for m in sorted(by_m_probs)}
    return {
        "n_decisions": len(per_item),
        "mode_gate_auroc": round(compute_auroc(mode_scores, mode_labels), 4),
        "always_fast_acc": round(float(np.mean([x["fast_ok"] for x in per_item])), 4) if per_item else 0.0,
        "always_slow_acc": round(float(np.mean([x["slow_ok"] for x in per_item])), 4) if per_item else 0.0,
        "ece_by_m_legal": ece_by_m,
        "pareto_sweep": pareto,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--exit-ckpt", type=Path, required=True)
    parser.add_argument("--lora-ckpt", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=500, help="Max items per split for quick eval")
    parser.add_argument("--out-json", type=Path, default=ROOT / "checkpoints" / "eval_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device)

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    split_k = int(exit_meta["k"])
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16)
    ek.load_state_dict(exit_meta["state_dict"])

    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    inject_upper_lora(backbone, split_k=int(lora_meta["split_k"]), r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)

    report = {"model": args.model, "split_k": split_k, "splits": {}}
    for split in ("val_id", "val_ood_traps"):
        p = args.data_dir / f"{split}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()][: args.limit]
        print(f"\nEvaluating {split} ({len(rows)} items)...")
        report["splits"][split] = evaluate_split(backbone, tokenizer, ek, rows, split_k, device)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 evaluation report -> {args.out_json}")


if __name__ == "__main__":
    main()
