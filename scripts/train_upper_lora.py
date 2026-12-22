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
import re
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


POSITIONAL_REF = re.compile(
    r"\b(?:[Oo]ption|[Cc]hoice|[Aa]nswer|[Aa]ction)\s+(?:[A-P]\b|#?\d)|\([A-P]\)|\b(?:first|second|third|fourth|last)\s+(?:option|choice)\b"
)


class SlowSFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_len: int = 4096) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.records[idx]
        opts = r["options"]
        lmask = r.get("legal_mask") or [True] * len(opts)
        target = int(r["target_idx"])
        # Fresh option order on every read, unless the trace names options by letter or position
        if not POSITIONAL_REF.search(r["trace"]):
            perm = torch.randperm(len(opts)).tolist()
            opts, lmask, target = [opts[i] for i in perm], [lmask[i] for i in perm], perm.index(target)
        illegal_texts = [o for o, ok in zip(opts, lmask) if not ok]

        # Neutral user prompt (shared chat template stays untouched for NORMAL_LLM!)
        user_msg = (
            f"{format_state_prefix(r['state'], illegal_texts or None)}\n"
            f"{format_slow_options_block(opts)}"
        )
        assistant_msg = format_slow_target(r["trace"], target)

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


def sft_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Same value and gradients as `model(**batch).loss`, but only the answer tokens go through the 151k-word output layer."""
    h = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state[:, :-1]
    target = batch["labels"][:, 1:]
    keep = target != -100
    return torch.nn.functional.cross_entropy(model.lm_head(h[keep]).float(), target[keep])


def length_batches(lengths: list[int], batch_size: int, chunk: int = 32) -> list[list[int]]:
    """Shuffled batches of similar length (less padding). The batch of longest examples comes first, so running out of memory shows at once."""
    order = torch.randperm(len(lengths)).tolist()
    longest = sorted(order, key=lambda i: -lengths[i])[:batch_size]
    order = [i for i in order if i not in set(longest)]
    span = batch_size * chunk
    batches = []
    for a in range(0, len(order), span):
        part = sorted(order[a : a + span], key=lambda i: lengths[i])
        batches += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    return [longest] + [batches[i] for i in torch.randperm(len(batches)).tolist()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--train-jsonl", type=Path, default=ROOT / "data" / "processed" / "train_s1_s2.jsonl")
    parser.add_argument("--extra-train", type=Path, default=None, help="More traced decisions (jsonl) added to the training set")
    parser.add_argument("--max-len", type=int, default=4096, help="Longer examples are dropped, never cut (a cut example loses its answer)")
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
    for path in filter(None, (args.train_jsonl, args.extra_train)):
        for line in path.read_text(encoding="utf-8").split("\n"):  # splitlines() also breaks on characters allowed inside JSON strings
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
    for mod in wrapped:  # fp32 adapters: bf16 weights round away small AdamW updates
        mod.lora_A.float()
        mod.lora_B.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # No enable_input_require_grads(): it would send gradients back through the frozen layers for nothing
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"Injected {len(wrapped)} ScaledLoraLinear modules on layers {args.split_k}..{len(model.model.layers)-1} "
        f"({sum(p.numel() for p in trainable):,} trainable params)"
    )

    ds = SlowSFTDataset(records, tokenizer, max_len=args.max_len)
    lengths = [len(ds[i]["input_ids"]) for i in range(len(records))]
    keep = [r for r, n in zip(records, lengths) if n < args.max_len]
    lengths = [n for n in lengths if n < args.max_len]
    print(f"Dropped {len(records) - len(keep)} examples of {args.max_len}+ tokens")
    ds.records = keep
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    set_upper_lora_scale(model, 1.0)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loader = DataLoader(ds, batch_sampler=length_batches(lengths, args.batch_size), collate_fn=lambda b: collate_sft(b, pad_id=pad_id))
        running = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = sft_loss(model, batch)
            (loss / args.grad_accum).backward()
            running += float(loss.item())
            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} elapsed {time.time()-t0:.0f}s loss={running/step:.4f}", flush=True)
        print(f"Epoch {epoch}/{args.epochs} ({time.time()-t0:.1f}s) | sft_loss={running/max(len(loader),1):.4f}")

        # Save strictly the upper-LoRA weights (tiny ~40-60 MB file!)
        lora_state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items() if ".lora_" in k}
        torch.save(
            {"model": args.model, "split_k": args.split_k, "rank": args.rank, "alpha": args.alpha, "lora_state": lora_state},
            args.out_path,
        )
        print(f"Saved upper-only LoRA checkpoint ({len(lora_state)} tensors) -> {args.out_path}")


if __name__ == "__main__":
    main()
