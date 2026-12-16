"""
Step 2a: Download and format ~38,000 FREE Hugging Face items (0 API calls):
  - B1 (28,000): Broad knowledge & reasoning decisions from MMLU-Pro, ARC,
    OpenBookQA, CommonsenseQA, BoolQ, and SciQ, with 15% synthetic illegal-option
    masking and ~15% natural "compare/trade-off" positive-decision phrasing.
  - B4a (10,000): Standard open-ended NORMAL_LLM prompts (M=0) from UltraChat,
    OpenHermes/SlimOrca, and GSM8K-open.

Outputs unified JSONL files:
  data/raw/b1_free_decisions.jsonl
  data/raw/b4a_free_normal.jsonl

Usage:
  pip install datasets pyarrow
  python scripts/build_free_datasets.py [--limit 500] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.packing import deduplicate_records
from src.prompt_format import MAX_OPTIONS

COMPARE_PREFIXES = [
    "Compare the candidate choices carefully and select the single best answer:\n",
    "Weigh the trade-offs among the options below and choose the strictly correct one:\n",
    "Critique the distractors mentally and pick the single most accurate option:\n",
]


def maybe_add_illegal_mask(
    options: list[str],
    target_idx: int,
    rng: random.Random,
    illegal_prob: float = 0.15,
) -> list[bool]:
    """
    On 15% of decisions with M >= 4, mark 1-2 non-target distractors as illegal
    so E_k and SLOW_DECISION learn legal-action masking during training.
    """
    m = len(options)
    mask = [True] * m
    if m >= 4 and rng.random() < illegal_prob:
        wrong_idxs = [i for i in range(m) if i != target_idx]
        n_illegal = min(rng.choice([1, 1, 2]), m - 2)
        for idx in rng.sample(wrong_idxs, k=n_illegal):
            mask[idx] = False
    return mask


def maybe_add_compare_wording(state: str, rng: random.Random, prob: float = 0.15) -> str:
    """Inject natural compare/critique phrasing on positive decisions to defeat keyword shortcuts."""
    if rng.random() < prob:
        return rng.choice(COMPARE_PREFIXES) + state
    return state


def make_decision_record(
    sample_id: str,
    domain: str,
    state: str,
    options: list[str],
    target_idx: int,
    source: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    clean_opts = [str(o).strip() for o in options if str(o).strip()]
    if len(clean_opts) != len(options) or not (2 <= len(clean_opts) <= MAX_OPTIONS):
        return None
    if not (0 <= target_idx < len(clean_opts)):
        return None
    state_clean = maybe_add_compare_wording(state.strip(), rng)
    legal_mask = maybe_add_illegal_mask(clean_opts, target_idx, rng)
    return {
        "sample_id": sample_id,
        "bucket": "b1_free_decision",
        "domain": domain,
        "state": state_clean,
        "options": clean_opts,
        "legal_mask": legal_mask,
        "target_idx": int(target_idx),
        "is_normal_llm": False,
        "is_trap": False,
        "trace": "",
        "source": source,
    }


def make_normal_record(sample_id: str, domain: str, prompt: str, source: str) -> dict[str, Any] | None:
    text = prompt.strip()
    if len(text) < 15:
        return None
    return {
        "sample_id": sample_id,
        "bucket": "b4a_free_normal",
        "domain": domain,
        "state": text,
        "options": [],
        "legal_mask": [],
        "target_idx": -100,
        "is_normal_llm": True,
        "is_trap": False,
        "trace": "",
        "source": source,
    }


def load_b1_sources(load_dataset: Any, rng: random.Random, target_total: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Proportional quotas summing to target_total (default 28,000)
    quotas = {
        "mmlu_pro": int(target_total * 0.30),
        "arc": int(target_total * 0.14),
        "openbookqa": int(target_total * 0.14),
        "commonsense_qa": int(target_total * 0.22),
        "boolq": int(target_total * 0.10),
        "sciq": int(target_total * 0.10),
    }

    # 1. MMLU-Pro (up to 10 options — great for variable-M Style 2!)
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        count = 0
        for i in idxs:
            if count >= quotas["mmlu_pro"]:
                break
            row = ds[i]
            rec = make_decision_record(
                f"b1_mmlupro_{i}",
                f"mmlu_pro_{row.get('category', 'general')}",
                row["question"],
                row["options"],
                int(row["answer_index"]),
                "hf:TIGER-Lab/MMLU-Pro",
                rng,
            )
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B1] MMLU-Pro: {count}")
    except Exception as e:
        print(f"  [B1] Skipping MMLU-Pro ({e})")

    # 2. ARC-Challenge + ARC-Easy
    try:
        arc_count = 0
        for subset in ("ARC-Challenge", "ARC-Easy"):
            ds = load_dataset("allenai/ai2_arc", subset, split="train")
            for i, row in enumerate(ds):
                if arc_count >= quotas["arc"]:
                    break
                labels = row["choices"]["label"]
                texts = row["choices"]["text"]
                if row["answerKey"] not in labels:
                    continue
                t_idx = labels.index(row["answerKey"])
                rec = make_decision_record(
                    f"b1_{subset.lower()}_{i}",
                    subset.lower(),
                    row["question"],
                    texts,
                    t_idx,
                    f"hf:allenai/ai2_arc/{subset}",
                    rng,
                )
                if rec:
                    records.append(rec)
                    arc_count += 1
        print(f"  [B1] ARC: {arc_count}")
    except Exception as e:
        print(f"  [B1] Skipping ARC ({e})")

    # 3. OpenBookQA
    try:
        ds = load_dataset("allenai/openbookqa", "main", split="train")
        count = 0
        for i, row in enumerate(ds):
            if count >= quotas["openbookqa"]:
                break
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            if row["answerKey"] not in labels:
                continue
            rec = make_decision_record(
                f"b1_obqa_{i}",
                "openbookqa",
                row["question_stem"],
                texts,
                labels.index(row["answerKey"]),
                "hf:allenai/openbookqa",
                rng,
            )
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B1] OpenBookQA: {count}")
    except Exception as e:
        print(f"  [B1] Skipping OpenBookQA ({e})")

    # 4. CommonsenseQA (5 options)
    try:
        ds = load_dataset("tau/commonsense_qa", split="train")
        count = 0
        for i, row in enumerate(ds):
            if count >= quotas["commonsense_qa"]:
                break
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            if row["answerKey"] not in labels:
                continue
            rec = make_decision_record(
                f"b1_csqa_{i}",
                "commonsense_qa",
                row["question"],
                texts,
                labels.index(row["answerKey"]),
                "hf:tau/commonsense_qa",
                rng,
            )
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B1] CommonsenseQA: {count}")
    except Exception as e:
        print(f"  [B1] Skipping CommonsenseQA ({e})")

    # 5. BoolQ (M=2 binary decisions)
    try:
        ds = load_dataset("google/boolq", split="train")
        count = 0
        for i, row in enumerate(ds):
            if count >= quotas["boolq"]:
                break
            state = f"Context: {row['passage'][:1200]}\nQuestion: {row['question']}"
            rec = make_decision_record(
                f"b1_boolq_{i}",
                "boolq",
                state,
                ["Yes / True", "No / False"],
                0 if bool(row["answer"]) else 1,
                "hf:google/boolq",
                rng,
            )
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B1] BoolQ: {count}")
    except Exception as e:
        print(f"  [B1] Skipping BoolQ ({e})")

    # 6. SciQ (4 options with support passage)
    try:
        ds = load_dataset("allenai/sciq", split="train")
        count = 0
        for i, row in enumerate(ds):
            if count >= quotas["sciq"]:
                break
            opts = [
                row["correct_answer"],
                row["distractor1"],
                row["distractor2"],
                row["distractor3"],
            ]
            perm = list(range(4))
            rng.shuffle(perm)
            shuf_opts = [opts[p] for p in perm]
            t_idx = perm.index(0)
            support = (row.get("support") or "").strip()
            state = f"{support[:800]}\nQuestion: {row['question']}" if support else row["question"]
            rec = make_decision_record(
                f"b1_sciq_{i}",
                "sciq",
                state,
                shuf_opts,
                t_idx,
                "hf:allenai/sciq",
                rng,
            )
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B1] SciQ: {count}")
    except Exception as e:
        print(f"  [B1] Skipping SciQ ({e})")

    return records


def load_b4a_sources(load_dataset: Any, rng: random.Random, target_total: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    q_ultra = int(target_total * 0.65)
    q_gsm = int(target_total * 0.35)

    # 1. UltraChat 200k (streamed so we don't download gigabytes unnecessarily)
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        count = 0
        for i, row in enumerate(ds):
            if count >= q_ultra:
                break
            prompt = row.get("prompt") or ""
            if not prompt and row.get("messages"):
                prompt = row["messages"][0].get("content", "")
            rec = make_normal_record(f"b4a_ultra_{i}", "normal_chat", prompt, "hf:HuggingFaceH4/ultrachat_200k")
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B4a] UltraChat: {count}")
    except Exception as e:
        print(f"  [B4a] Skipping UltraChat ({e})")

    # 2. GSM8K open-ended math reasoning
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        count = 0
        for i in idxs:
            if count >= q_gsm:
                break
            rec = make_normal_record(f"b4a_gsm8k_{i}", "normal_math", ds[i]["question"], "hf:openai/gsm8k")
            if rec:
                records.append(rec)
                count += 1
        print(f"  [B4a] GSM8K: {count}")
    except Exception as e:
        print(f"  [B4a] Skipping GSM8K ({e})")

    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b1-target", type=int, default=28000, help="Target B1 decision count")
    parser.add_argument("--b4a-target", type=int, default=10000, help="Target B4a normal-LLM count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The `datasets` package is required for HF downloads. Install with:\n"
            "  pip install datasets pyarrow"
        ) from exc

    rng = random.Random(args.seed)
    print(f"Building free HF B1 (target={args.b1_target}) and B4a (target={args.b4a_target})...")

    b1 = load_b1_sources(load_dataset, rng, args.b1_target)
    b1, dropped_b1 = deduplicate_records(b1, text_key="state", max_jaccard=0.85)
    write_jsonl(args.out_dir / "b1_free_decisions.jsonl", b1)
    print(f"Saved {len(b1)} B1 items (dropped {dropped_b1} near-dups) -> {args.out_dir / 'b1_free_decisions.jsonl'}")

    b4a = load_b4a_sources(load_dataset, rng, args.b4a_target)
    b4a, dropped_b4a = deduplicate_records(b4a, text_key="state", max_jaccard=0.85)
    write_jsonl(args.out_dir / "b4a_free_normal.jsonl", b4a)
    print(f"Saved {len(b4a)} B4a items (dropped {dropped_b4a} near-dups) -> {args.out_dir / 'b4a_free_normal.jsonl'}")


if __name__ == "__main__":
    main()
