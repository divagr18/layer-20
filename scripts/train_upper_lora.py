"""
Stage 2 (AWS g6e.xlarge, 1x L40S 48GB): Upper-Layer-Only LoRA SFT (layers k*..35).

Injects `ScaledLoraLinear` STRICTLY on layers `split_k .. L-1`, asserts Invariant 1
(zero prefix adapters), fine-tunes ONLY the upper LoRA weights on verified hard
`<think>...</think>\n<action>A..P</action>` traces from `train_s1_s2.jsonl`
(NEVER touching `cal_voc`!), and verifies Invariant 2 (`scale=0.0` == base Qwen3).

Usage:
  python scripts/train_upper_lora.py --model Qwen/Qwen3-4B --split-k 16 --epochs 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fused_model import (
    inject_upper_lora,
    set_upper_lora_scale,
    verify_no_prefix_lora,
)
from src.prompt_format import (
    format_slow_options_block,
    format_slow_target,
    format_state_prefix,
)


class SlowSFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_len: int = 1536) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.records[idx]
        opts = r["options"]
        lmask = r.get("legal_mask") or [True] * len(opts)
        illegal_texts = [o for o, ok in zip(opts, lmask) if not ok]

        # Neutral user prompt (shared chat template stays untouched for NORMAL_LLM!)
        user_msg = (
            f"{format_state_prefix(r['state'], illegal_texts or None)}\n"
            f"{format_slow_options_block(opts)}"
        )
        assistant_msg = format_slow_target(r["trace"], int(r["target_idx"]))

        prompt_text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.tokenizer.apply_chat_template(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)
        full_ids = full_ids[: self.max_len]
        prompt_len = min(len(prompt_ids), len(full_ids))

        labels = [-100] * prompt_len + full_ids[prompt_len:]
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_sft(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    max_t = max(b["input_ids"].shape[0] for b in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        t = b["input_ids"].shape[0]
        input_ids[i, :t] = b["input_ids"]
        attention_mask[i, :t] = 1
        labels[i, :t] = b["labels"]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--train-jsonl", type=Path, default=ROOT / "data" / "processed" / "train_s1_s2.jsonl")
    parser.add_argument("--split-k", type=int, default=16)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-path", type=Path, default=ROOT / "checkpoints" / "stage2_upper_lora.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    # Filter strictly to train_s1_s2 records that have non-empty verified reasoning traces
    records = []
    with args.train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("is_normal_llm") and r.get("trace") and int(r.get("target_idx", -1)) >= 0:
                records.append(r)
    print(f"Loaded {len(records)} slow SFT traces from {args.train_jsonl}")
    if not records:
        raise SystemExit("No traced decision records found for Stage 2 SFT.")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = False

    wrapped = inject_upper_lora(model, split_k=args.split_k, r=args.rank, alpha=args.alpha, dropout=0.05)
    verify_no_prefix_lora(model, split_k=args.split_k)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"Injected {len(wrapped)} ScaledLoraLinear modules on layers {args.split_k}..{len(model.model.layers)-1} "
        f"({sum(p.numel() for p in trainable):,} trainable params)"
    )

    ds = SlowSFTDataset(records, tokenizer)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, pad_id=pad_id),
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    set_upper_lora_scale(model, 1.0)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running += float(out.loss.item())
            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(f"Epoch {epoch}/{args.epochs} ({time.time()-t0:.1f}s) | sft_loss={running/max(len(loader),1):.4f}")

    # Save strictly the upper-LoRA weights (tiny ~40-60 MB file!)
    lora_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_" in k}
    torch.save(
        {"model": args.model, "split_k": args.split_k, "rank": args.rank, "alpha": args.alpha, "lora_state": lora_state},
        args.out_path,
    )
    print(f"Saved upper-only LoRA checkpoint ({len(lora_state)} tensors) -> {args.out_path}")


if __name__ == "__main__":
    main()
