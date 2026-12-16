"""
Stage 3 (AWS g6e.xlarge, 1x L40S 48GB): Unbiased On-Policy Local VoC Calibration.

Runs strictly on the HELD-OUT `cal_voc` decision split (unseen by Stage 1 & Stage 2!):
1. Generates local on-policy slow rollouts from `Qwen3-4B + Upper LoRA` (`scale=1.0`)
   using the exact same chat template and constrained `<action>A..P</action>` parsing
   as production serving (G=4 rollouts on traps, G=1 on routine).
2. Evaluates frozen `E_{k*}` on `cal_voc` to get realized `R_fast = I[argmax == y*]`.
3. Computes unbiased VoC targets:
     g(s) = R_slow_local(s) - R_fast(s) - lambda_tok * c_bar(s) - lambda_prefill
4. Calls `ek.freeze_for_stage3_voc()` (ModeGateMLP, pointer head, trunk, and Mahalanobis
   stay 100% frozen!) and trains ONLY `VoCHeadMLP` via Huber + MarginRankingLoss.

Usage:
  python scripts/calibrate_voc.py --model Qwen/Qwen3-4B --exit-ckpt checkpoints/stage1_sweep/exit_k16.pt --lora-ckpt checkpoints/stage2_upper_lora.pt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_layer_sweep import extract_fix1a_multi_layer_hidden
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.prompt_format import (
    collate_pretokenized_batch,
    format_slow_options_block,
    format_state_prefix,
    letter_to_option_index,
    pretokenize_sample,
)
from src.voc_losses import compute_unbiased_voc_targets, stage3_voc_loss


def parse_action_letter(text: str, num_options: int, legal_mask: list[bool]) -> int:
    m = re.search(r"<action>\s*([A-P])\s*</action>", text, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"\b([A-P])\b\s*$", text.strip(), flags=re.IGNORECASE)
    if not m:
        return -1
    idx = letter_to_option_index(m.group(1))
    if 0 <= idx < num_options and legal_mask[idx]:
        return idx
    return -1


@torch.no_grad()
def run_local_slow_rollouts(
    model,
    tokenizer,
    records: list[dict],
    device: torch.device,
    *,
    g_trap: int = 2,
    g_routine: int = 1,
    gen_batch_size: int = 16,
    max_new_tokens: int = 384,
    cache_path: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fast left-padded batched local on-policy slow rollouts (resumable cache)."""
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached["slow_returns"]) == len(records):
            print(f"Loaded cached local slow rollouts from {cache_path}")
            return (
                torch.tensor(cached["slow_returns"], dtype=torch.float32),
                torch.tensor(cached["mean_tokens"], dtype=torch.float32),
            )

    set_upper_lora_scale(model, 1.0)
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    slow_returns = [0.0] * len(records)
    mean_tokens = [0.0] * len(records)
    t0 = time.time()

    # Build prompts once
    prompts = []
    for r in records:
        opts = r["options"]
        lmask = r.get("legal_mask") or [True] * len(opts)
        illegal_texts = [o for o, ok in zip(opts, lmask) if not ok]
        user_msg = (
            f"{format_state_prefix(r['state'], illegal_texts or None)}\n"
            f"{format_slow_options_block(opts)}"
        )
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    for start in range(0, len(records), gen_batch_size):
        chunk_recs = records[start : start + gen_batch_size]
        chunk_prompts = prompts[start : start + gen_batch_size]
        enc = tokenizer(
            chunk_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1280,
        ).to(device)
        in_len = enc["input_ids"].shape[1]

        # Run greedy pass (or g_trap passes for trap-heavy chunks)
        has_trap = any(r.get("is_trap") for r in chunk_recs)
        n_passes = g_trap if has_trap else g_routine
        hits_acc = [0.0] * len(chunk_recs)
        toks_acc = [0.0] * len(chunk_recs)

        for _ in range(n_passes):
            gen = model.generate(
                **enc,
                do_sample=(n_passes > 1),
                temperature=0.6 if n_passes > 1 else None,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            for j, r in enumerate(chunk_recs):
                comp = gen[j, in_len:]
                toks = int(((comp != tokenizer.eos_token_id) & (comp != tokenizer.pad_token_id)).sum().item())
                text = tokenizer.decode(comp, skip_special_tokens=True)
                lmask = r.get("legal_mask") or [True] * len(r["options"])
                pred = parse_action_letter(text, len(r["options"]), lmask)
                if pred == int(r["target_idx"]):
                    hits_acc[j] += 1.0
                toks_acc[j] += float(toks)

        for j in range(len(chunk_recs)):
            slow_returns[start + j] = hits_acc[j] / float(n_passes)
            mean_tokens[start + j] = toks_acc[j] / float(n_passes)

        done = min(start + gen_batch_size, len(records))
        if done % 160 < gen_batch_size or done == len(records):
            print(
                f"  [Rollouts {done}/{len(records)}] "
                f"mean_slow_acc={sum(slow_returns[:done])/done:.3f}, "
                f"avg_toks={sum(mean_tokens[:done])/done:.1f} ({time.time()-t0:.1f}s)"
            )

    tokenizer.padding_side = orig_side
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"slow_returns": slow_returns, "mean_tokens": mean_tokens}),
            encoding="utf-8",
        )
    return torch.tensor(slow_returns, dtype=torch.float32), torch.tensor(mean_tokens, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--cal-jsonl", type=Path, default=ROOT / "data" / "processed" / "cal_voc.jsonl")
    parser.add_argument("--exit-ckpt", type=Path, default=None)
    parser.add_argument("--lora-ckpt", type=Path, required=True)
    parser.add_argument("--rollouts-only", action="store_true", help="Only generate & cache cal_voc slow rollouts")
    parser.add_argument("--out-ckpt", type=Path, default=ROOT / "checkpoints" / "stage3_calibrated_exit.pt")
    parser.add_argument("--rollout-cache", type=Path, default=ROOT / "checkpoints" / "cal_voc_rollouts.json")
    parser.add_argument("--lambda-tok", type=float, default=0.0004)
    parser.add_argument("--lambda-prefill", type=float, default=0.02)
    parser.add_argument("--max-cal-items", type=int, default=2000, help="Stratified cap keeping ALL traps + B2")
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = [json.loads(ln) for ln in args.cal_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Enforce decision-only purity on cal_voc, keeping 100% of traps and B2 ops items
    records = [r for r in records if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0]
    if args.max_cal_items > 0 and len(records) > args.max_cal_items:
        priority = [r for r in records if r.get("is_trap") or r.get("bucket") == "b2_ops_decision"]
        rest = [r for r in records if not (r.get("is_trap") or r.get("bucket") == "b2_ops_decision")]
        keep_rest = max(0, args.max_cal_items - len(priority))
        records = priority + rest[:keep_rest]
    print(f"Loaded {len(records)} held-out decision calibration states from {args.cal_jsonl}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)

    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    inject_upper_lora(backbone, split_k=int(lora_meta["split_k"]), r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)

    # 1. On-policy local slow rollouts on held-out cal_voc
    slow_returns, mean_tokens = run_local_slow_rollouts(
        backbone, tokenizer, records, device,
        gen_batch_size=args.gen_batch_size,
        cache_path=args.rollout_cache,
    )
    if args.rollouts_only:
        print(f"Rollouts-only mode complete -> {args.rollout_cache}")
        return

    assert args.exit_ckpt is not None, "--exit-ckpt is required unless --rollouts-only is set"
    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    split_k = int(exit_meta["k"])
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16)
    ek.load_state_dict(exit_meta["state_dict"])
    ek.eval()

    # 2. Extract frozen (h_ctx_tilde, u_k, action_probs) from E_{k*} once
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
    pretok = [
        pretokenize_sample(
            encode_fn, r["state"], r["options"],
            legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"]), is_normal_llm=False,
        )
        for r in records
    ]

    h_tilde_all, uk_all, g_targets_all = [], [], []
    bsz = 16
    with torch.no_grad():
        for start in range(0, len(pretok), bsz):
            chunk = pretok[start : start + bsz]
            batch = collate_pretokenized_batch(chunk, permute_options=False)
            h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch, [split_k], device)[split_k]
            legal = batch["legal_mask"].to(device)
            targets = batch["target_idx"].to(device)
            out = ek(
                h_s,
                batch["state_mask"].to(device),
                h_o,
                batch["opt_tok_mask"].to(device),
                batch["opt_valid_mask"].to(device),
                legal,
            )
            g = compute_unbiased_voc_targets(
                slow_returns[start : start + len(chunk)].to(device),
                out.action_probs,
                legal,
                targets,
                mean_tokens[start : start + len(chunk)].to(device),
                lambda_tok=args.lambda_tok,
                lambda_prefill=args.lambda_prefill,
            )
            h_tilde_all.append(out.h_ctx_tilde.float().cpu())
            uk_all.append(out.u_k.float().cpu())
            g_targets_all.append(g.float().cpu())

    h_tilde_t = torch.cat(h_tilde_all, dim=0)
    uk_t = torch.cat(uk_all, dim=0)
    g_t = torch.cat(g_targets_all, dim=0)
    print(f"Computed VoC targets: mean={g_t.mean():.4f}, std={g_t.std():.4f}, pct_positive={(g_t > 0).float().mean()*100:.1f}%")

    # 3. Freeze everything except VoCHeadMLP and train in FP32/BF16 (<2 minutes!)
    ek.freeze_for_stage3_voc()
    ek.float().to(device)
    trainable = [p for p in ek.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    ds = TensorDataset(h_tilde_t, uk_t, g_t)
    loader = DataLoader(ds, batch_size=128, shuffle=True)

    for epoch in range(1, args.epochs + 1):
        running_h, running_r = 0.0, 0.0
        for hb, ub, gb in loader:
            hb, ub, gb = hb.to(device), ub.to(device), gb.to(device)
            voc_in = torch.cat([hb, ub], dim=-1)
            vh = torch.nn.functional.silu(ek.voc_in(voc_in))
            vh = vh + ek.voc_swiglu(ek.voc_norm(vh))
            pred = ek.voc_out(vh).squeeze(-1)

            losses = stage3_voc_loss(pred, gb, delta=0.25, rank_weight=0.3, min_gap=0.25)
            opt.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            running_h += float(losses["huber_loss"].item())
            running_r += float(losses["rank_loss"].item())
        if epoch in (1, 5, 10, args.epochs):
            print(f"  VoC Epoch {epoch:2d}/{args.epochs} | huber={running_h/len(loader):.4f} | rank={running_r/len(loader):.4f}")

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "k": split_k,
            "d_model": exit_meta["d_model"],
            "d_inner": exit_meta["d_inner"],
            "lambda_tok": args.lambda_tok,
            "lambda_prefill": args.lambda_prefill,
            "state_dict": ek.to(torch.bfloat16).state_dict(),
        },
        args.out_ckpt,
    )
    print(f"Saved Stage-3 VoC-calibrated exit module -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
