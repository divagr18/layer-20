"""
Offline pre-tokenization for AWS `g6e.xlarge` (4 vCPUs, 32 GiB RAM).

Tokenizes `<STATE>` and every `<OPT>` span ONCE onto disk (`data/pretokenized/{split}.pt`)
so Stage 1 can perform live random option permutations inside `collate_fn` in microseconds
without BPE CPU starvation.

Usage:
  python scripts/pretokenize_dataset.py --model Qwen/Qwen3-4B --in-dir data/processed --out-dir data/pretokenized
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.prompt_format import pretokenize_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--in-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "pretokenized")
    parser.add_argument("--max-state-tokens", type=int, default=4096)
    parser.add_argument("--max-opt-tokens", type=int, default=256)
    parser.add_argument("--prompt-format", choices=["raw", "chat"], default="raw")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def encode_fn(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    splits = [
        "train_s1_s2",
        "replay_train",
        "cal_voc",
        "val_id",
        "val_ood_traps",
        "val_normal_llm",
    ]
    for split in splits:
        in_path = args.in_dir / f"{split}.jsonl"
        if not in_path.exists():
            print(f"Skipping missing split: {in_path}")
            continue
        samples = []
        skipped = 0
        with in_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                try:
                    ps = pretokenize_sample(
                        encode_fn,
                        row["state"],
                        row.get("options") or None,
                        legal_mask=row.get("legal_mask") or None,
                        target_idx=int(row.get("target_idx", -100)),
                        is_normal_llm=bool(row.get("is_normal_llm", False)),
                        sample_id=str(row.get("sample_id", "")),
                        prompt_format=args.prompt_format,
                    )
                except ValueError:
                    skipped += 1
                    continue
                # Truncate overly long states/options cleanly
                ps.state_ids = ps.state_ids[: args.max_state_tokens]
                ps.option_ids = [o[: args.max_opt_tokens] for o in ps.option_ids]
                samples.append(ps)

        out_path = args.out_dir / f"{split}.pt"
        torch.save(samples, out_path)
        print(f"Pre-tokenized {split:16s}: {len(samples):6d} samples (skipped={skipped}) -> {out_path}")


if __name__ == "__main__":
    main()
