"""
Assemble raw JSONL buckets into the strict zero-leakage 4-way partition (PLAN.md v2.1):

  - train_s1_s2.jsonl    : Stage 1 (E_k) + Stage 2 (Upper LoRA SFT hard subset)
  - replay_train.jsonl   : Reserved ID replay slice for Stage 4 flywheel (NEVER val_id!)
  - cal_voc.jsonl        : Strictly held-out decision states (easy + hard + verified traps)
                           for post-Stage-1 T_cal, Mahalanobis, and Stage 3 VoC calibration
  - val_id.jsonl         : Untouched in-distribution eval (decisions + standard & adversarial normal)
  - val_ood_traps.jsonl  : Unseen OOD domains + unseen adversarial fake-structured normals
  - val_normal_llm.jsonl : Pure open-ended normal LLM eval (verifies 0.00% base degradation)

Enforces zero normalized-text overlap across ALL output splits via exact hash + assertion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.packing import OOD_DOMAINS, deduplicate_records


def norm_hash(text: str) -> str:
    clean = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def assemble_splits(
    raw_dir: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    cal_voc_target: int = 6000,
    val_id_target: int = 3000,
    val_normal_target: int = 500,
    replay_target: int = 2000,
) -> dict[str, int]:
    rng = random.Random(seed)

    # Load all available raw shards
    b1 = load_jsonl(raw_dir / "b1_free_decisions.jsonl")
    b2 = load_jsonl(raw_dir / "b2_ops_decisions.jsonl")
    b3_traps = load_jsonl(raw_dir / "b3_verified_traps.jsonl")
    b3c_sft = load_jsonl(raw_dir / "b3c_sft_traces.jsonl")
    b4a = load_jsonl(raw_dir / "b4a_free_normal.jsonl")
    b4b = load_jsonl(raw_dir / "b4b_adv_normal.jsonl")
    ood_raw = load_jsonl(raw_dir / "ood_traps.jsonl")

    # Separate OOD domain records if any landed in general files
    ood_domain_names = set(OOD_DOMAINS.keys())
    all_id_decisions: list[dict[str, Any]] = []
    ood_pool: list[dict[str, Any]] = list(ood_raw)

    for row in b1 + b2 + b3_traps + b3c_sft:
        if row.get("domain") in ood_domain_names:
            ood_pool.append(row)
        else:
            all_id_decisions.append(row)

    # Global deduplication within each major pool
    all_id_decisions, _ = deduplicate_records(all_id_decisions, text_key="state", max_jaccard=0.85)
    b4a, _ = deduplicate_records(b4a, text_key="state", max_jaccard=0.85)
    b4b, _ = deduplicate_records(b4b, text_key="state", max_jaccard=0.85)
    ood_pool, _ = deduplicate_records(ood_pool, text_key="state", max_jaccard=0.85)

    # Partition ID decisions into easy/standard vs traps for stratified cal_voc & val_id
    id_traps = [r for r in all_id_decisions if r.get("is_trap")]
    id_non_traps = [r for r in all_id_decisions if not r.get("is_trap")]
    rng.shuffle(id_traps)
    rng.shuffle(id_non_traps)
    rng.shuffle(b4a)
    rng.shuffle(b4b)
    rng.shuffle(ood_pool)

    # Scale targets gracefully for small smoke-test runs while keeping exact proportions at full scale
    total_dec = len(all_id_decisions)
    n_cal_traps = min(len(id_traps) // 3, cal_voc_target // 3)
    n_cal_non = min(len(id_non_traps) // 5, cal_voc_target - n_cal_traps)

    n_val_id_dec = min((len(id_non_traps) - n_cal_non) // 8, int(val_id_target * 0.75))
    n_val_id_traps = min((len(id_traps) - n_cal_traps) // 5, int(val_id_target * 0.08))
    n_val_id_b4a = min(len(b4a) // 10, int(val_id_target * 0.12))
    n_val_id_b4b = min(len(b4b) // 8, int(val_id_target * 0.05))

    n_ood_b4b = min((len(b4b) - n_val_id_b4b) // 5, 300)
    n_val_norm = min((len(b4a) - n_val_id_b4a) // 8, val_normal_target)

    # Slice non-overlapping partitions
    cal_voc = id_traps[:n_cal_traps] + id_non_traps[:n_cal_non]
    rem_traps = id_traps[n_cal_traps:]
    rem_non = id_non_traps[n_cal_non:]

    val_id = (
        rem_traps[:n_val_id_traps]
        + rem_non[:n_val_id_dec]
        + b4a[:n_val_id_b4a]
        + b4b[:n_val_id_b4b]
    )
    rem_traps = rem_traps[n_val_id_traps:]
    rem_non = rem_non[n_val_id_dec:]
    rem_b4a = b4a[n_val_id_b4a:]
    rem_b4b = b4b[n_val_id_b4b:]

    val_ood_traps = ood_pool + rem_b4b[:n_ood_b4b]
    rem_b4b = rem_b4b[n_ood_b4b:]

    val_normal_llm = rem_b4a[:n_val_norm]
    rem_b4a = rem_b4a[n_val_norm:]

    train_pool = rem_traps + rem_non + rem_b4a + rem_b4b
    rng.shuffle(train_pool)

    n_replay = min(len(train_pool) // 10, replay_target)
    replay_train = train_pool[:n_replay]
    train_s1_s2 = train_pool[n_replay:]

    splits = {
        "train_s1_s2": train_s1_s2,
        "replay_train": replay_train,
        "cal_voc": cal_voc,
        "val_id": val_id,
        "val_ood_traps": val_ood_traps,
        "val_normal_llm": val_normal_llm,
    }

    # Hard zero-leakage assertion across ALL splits (by normalized text hash)
    seen_hashes: dict[str, str] = {}
    for split_name, rows in splits.items():
        clean_rows: list[dict[str, Any]] = []
        for r in rows:
            h = norm_hash(r["state"])
            if h in seen_hashes:
                # Drop any cross-split collision (prioritizes earlier held-out splits? No, train is first)
                continue
            seen_hashes[h] = split_name
            clean_rows.append(r)
        splits[split_name] = clean_rows

    # Verify zero overlap mathematically
    split_hash_sets = {k: {norm_hash(r["state"]) for r in v} for k, v in splits.items()}
    names = list(split_hash_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_hash_sets[names[i]] & split_hash_sets[names[j]]
            assert not overlap, f"LEAKAGE DETECTED between {names[i]} and {names[j]}: {len(overlap)} items"

    # Verify cal_voc contains ZERO NORMAL_LLM items (PLAN.md v2.1 Patch 3)
    assert all(not r.get("is_normal_llm", False) for r in splits["cal_voc"]), (
        "cal_voc must contain ONLY decision items (no NORMAL_LLM)"
    )

    counts: dict[str, int] = {}
    for split_name, rows in splits.items():
        rng.shuffle(rows)
        write_jsonl(out_dir / f"{split_name}.jsonl", rows)
        counts[split_name] = len(rows)
        buckets = dict(Counter(r.get("bucket", "unknown") for r in rows))
        print(f"  {split_name:16s}: {len(rows):6d} | buckets={buckets}")

    print(f"Zero-leakage check PASSED across all {len(splits)} splits (total={sum(counts.values())}, total_dec={total_dec}).")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    assemble_splits(args.raw_dir, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
