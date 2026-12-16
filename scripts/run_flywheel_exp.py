"""
Stage 4 (AWS g6e.xlarge): Clean Self-Supervised System 2 -> System 1 Flywheel Proof.

Audited v2.1 design (zero leakage, zero Mode Gate corruption, zero oracle peeking):
- Splits unseen OOD domain items into `adapt_stream` (70%) + untouched `ood_test` (30%).
- Calls `ek.freeze_for_stage4_flywheel()` (freezes W_down, Q_ctx, ModeGateMLP, and
  Mahalanobis OOD buffers -> ModeGate & OOD space stay BIT-IDENTICAL!).
- Across Rounds 1..3: collects escalated states where SLOW_DECISION emits a pseudo-label
  `y_hat_slow`, mixes 50/50 with `replay_train` (NEVER `val_id`!), fine-tunes ONLY
  `opt_pooler`, `cross_opt_block`, and bilinear pointer head, and logs escalation drop
  vs accuracy on the untouched 30% `ood_test` split.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.calibrate_voc import parse_action_letter
from scripts.train_layer_sweep import PretokDataset, extract_fix1a_multi_layer_hidden
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.prompt_format import (
    collate_pretokenized_batch,
    format_slow_options_block,
    format_state_prefix,
    pretokenize_sample,
)
from src.voc_losses import stage1_loss


@torch.no_grad()
def eval_flywheel_slice(
    backbone,
    ek: FastExitModule,
    samples,
    split_k: int,
    device: torch.device,
    tau_budget: float = 0.0,
) -> dict[str, float]:
    ek.eval()
    loader = DataLoader(samples, batch_size=16, shuffle=False, collate_fn=lambda b: collate_pretokenized_batch(b))
    total = 0
    fast_correct = 0
    escalated = 0
    for batch in loader:
        h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch, [split_k], device)[split_k]
        legal = batch["legal_mask"].to(device)
        targets = batch["target_idx"].to(device)
        out = ek(
            h_s, batch["state_mask"].to(device), h_o,
            batch["opt_tok_mask"].to(device), batch["opt_valid_mask"].to(device), legal,
        )
        preds = out.action_probs.argmax(dim=-1)
        esc = (out.voc_pred > tau_budget) | (out.u_k[:, 1] < 0.08)
        total += targets.shape[0]
        fast_correct += int((preds == targets).sum().item())
        escalated += int(esc.sum().item())
    return {
        "fast_acc": round(fast_correct / max(total, 1), 4),
        "escalation_rate": round(escalated / max(total, 1), 4),
        "n": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--ood-jsonl", type=Path, default=ROOT / "data" / "processed" / "val_ood_traps.jsonl")
    parser.add_argument("--replay-jsonl", type=Path, default=ROOT / "data" / "processed" / "replay_train.jsonl")
    parser.add_argument("--exit-ckpt", type=Path, required=True)
    parser.add_argument("--lora-ckpt", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tau-budget", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=ROOT / "checkpoints" / "flywheel_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)

    ood_all = [
        json.loads(ln)
        for ln in args.ood_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ood_dec = [r for r in ood_all if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0]
    rng.shuffle(ood_dec)
    split_pt = int(len(ood_dec) * 0.7)
    adapt_raw = ood_dec[:split_pt]
    test_raw = ood_dec[split_pt:]

    replay_raw = [
        json.loads(ln)
        for ln in args.replay_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    replay_dec = [r for r in replay_raw if not r.get("is_normal_llm") and int(r.get("target_idx", -1)) >= 0]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)

    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
    ).to(device)
    lora_meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    inject_upper_lora(backbone, split_k=int(lora_meta["split_k"]), r=int(lora_meta["rank"]), alpha=float(lora_meta["alpha"]), dropout=0.0)
    backbone.load_state_dict(lora_meta["lora_state"], strict=False)
    backbone.eval()

    exit_meta = torch.load(args.exit_ckpt, map_location="cpu", weights_only=False)
    split_k = int(exit_meta["k"])
    ek = FastExitModule(d_model=exit_meta["d_model"], d_inner=exit_meta["d_inner"]).to(device=device, dtype=torch.bfloat16)
    ek.load_state_dict(exit_meta["state_dict"])

    test_samples = [
        pretokenize_sample(encode_fn, r["state"], r["options"], legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"]))
        for r in test_raw
    ]
    replay_samples = [
        pretokenize_sample(encode_fn, r["state"], r["options"], legal_mask=r.get("legal_mask"), target_idx=int(r["target_idx"]))
        for r in replay_dec
    ]

    history = []
    r0 = eval_flywheel_slice(backbone, ek, test_samples, split_k, device, tau_budget=args.tau_budget)
    print(f"Round 0 (Before Flywheel) on untouched OOD test: {r0}")
    history.append({"round": 0, **r0})

    # Divide adapt_raw into `rounds` sequential deployment chunks
    chunk_sz = max(1, len(adapt_raw) // args.rounds)
    pseudo_buffer = []

    for rnd in range(1, args.rounds + 1):
        chunk = adapt_raw[(rnd - 1) * chunk_sz : rnd * chunk_sz]
        if not chunk:
            break

        # Generate System-2 pseudo-labels ONLY (zero oracle y* peeking!)
        set_upper_lora_scale(backbone, 1.0)
        for r in chunk:
            opts = r["options"]
            lmask = r.get("legal_mask") or [True] * len(opts)
            illegal_texts = [o for o, ok in zip(opts, lmask) if not ok]
            user_msg = f"{format_state_prefix(r['state'], illegal_texts or None)}\n{format_slow_options_block(opts)}"
            p_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True,
            )
            p_ids = tokenizer(p_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            with torch.no_grad():
                gen = backbone.generate(p_ids, do_sample=False, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(gen[0, p_ids.shape[1] :], skip_special_tokens=True)
            y_hat = parse_action_letter(text, len(opts), lmask)
            if y_hat >= 0:
                pseudo_buffer.append(
                    pretokenize_sample(encode_fn, r["state"], opts, legal_mask=lmask, target_idx=y_hat)
                )

        # Freeze trunk + ModeGate + Mahalanobis; update ONLY option comparison & pointer head!
        ek.freeze_for_stage4_flywheel()
        trainable = [p for p in ek.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)

        # Mix 50/50 with reserved replay_train (NEVER val_id!)
        rep_mix = rng.sample(replay_samples, k=min(len(pseudo_buffer), len(replay_samples)))
        mix_ds = PretokDataset(pseudo_buffer + rep_mix)
        loader = DataLoader(
            mix_ds, batch_size=16, shuffle=True,
            collate_fn=lambda b: collate_pretokenized_batch(b, permute_options=True, rng=rng),
        )
        ek.train()
        for _ in range(2):
            for batch in loader:
                h_s, h_o = extract_fix1a_multi_layer_hidden(backbone, batch, [split_k], device)[split_k]
                legal = batch["legal_mask"].to(device)
                out = ek(
                    h_s, batch["state_mask"].to(device), h_o,
                    batch["opt_tok_mask"].to(device), batch["opt_valid_mask"].to(device), legal,
                )
                losses = stage1_loss(out, batch["target_idx"].to(device), batch["is_normal_llm"].to(device), legal, mode_weight=0.0)
                opt.zero_grad()
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

        metrics = eval_flywheel_slice(backbone, ek, test_samples, split_k, device, tau_budget=args.tau_budget)
        print(f"Round {rnd} (pseudo_buf={len(pseudo_buffer)}) on untouched OOD test: {metrics}")
        history.append({"round": rnd, "pseudo_buffer_size": len(pseudo_buffer), **metrics})

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved flywheel progression -> {args.out_json}")


if __name__ == "__main__":
    main()
